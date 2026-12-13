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
    AstArena, Attribute, ClassField, ConstructorHead, Expr, FunctorParam, InjectivityFlag,
    LocalDeclItem, ModExpr, ModPath, ModType, ModuleBinding, PrivateFlag, RecModuleBinding,
    SigItem, StructItem, Variance, VirtualFlag, WithConstraint,
};
use olang_types::{
    compiler::{ModExprId, ModTypeId, SigItemId, StampId, StructItemId, TypeLevel},
    span::SourceSpan,
};

use crate::{
    checker::{TypeChecker, extract_attr_string_payload},
    classes::{check_class_decls, check_class_type_decls, check_subtype},
    gadts::check_no_scope_escape,
    resolve::{Namespace, mod_type_name_str, value_name_key},
    types::{
        ClassInfo, CtorInfo, CtorPayload, DynamicSlot, FieldInfo, ModuleCoercion, ModuleSigBody,
        PolyTagSpec, PrimTy, SemFunctorParam, SemSig, SemTypeKind, SigId, SigModuleEntry,
        SigOrderedItem, SigValueEntry, SkolemOrigin, Ty, TypeArena, TypeDeclInfo, TypeId,
        TypeScheme, UnboxedFlag,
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
            let pat_depth = tc.scope_depth.saturating_add(1);
            for (name, scheme) in tc.check_let_bindings(rec_flag, &bindings)? {
                check_no_scope_escape(tc.arena, scheme.body, pat_depth, tc.source_map, node.span)?;
                body.item_spans.insert((2, name.clone()), node.span);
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
            body.item_spans.insert((2, name.clone()), ext.span);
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
            for (d, info) in decls.iter().zip(infos.iter()) {
                body.item_spans
                    .insert((1, info.display_name.clone()), d.span);
            }
            export_type_decls_to_body(&infos, body);
        }
        StructItem::TypeExt(ext) => {
            for c in tc.register_type_extension(&ext)? {
                body.ctors.insert(c.name.clone(), c);
            }
        }
        StructItem::Exception(exn) => {
            let c = tc.register_exception_decl(&exn)?;
            body.item_spans.insert((3, c.name.clone()), exn.span);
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
            for (cd, c) in cdecls.iter().zip(check_class_decls(tc, &cdecls, false)?) {
                body.item_spans.insert((6, c.name.clone()), cd.span);
                body.ordered_items
                    .push(SigOrderedItem::Class(c.name.clone()));
                body.dynamic_slots.push(DynamicSlot::Class(c.name.clone()));
                body.classes.insert(c.name.clone(), c);
            }
        }
        StructItem::ClassType(ctdecls) => {
            for (ctd, ct) in ctdecls
                .iter()
                .zip(check_class_type_decls(tc, &ctdecls, false)?)
            {
                body.item_spans.insert((7, ct.name.clone()), ctd.span);
                body.ordered_items
                    .push(SigOrderedItem::ClassType(ct.name.clone()));
                body.class_types.insert(ct.name.clone(), ct);
            }
        }
        StructItem::FloatingAttr(attr) => apply_floating_warning_attr(tc, &attr)?,
        StructItem::Extension { name, payload } => {
            tc.check_item_extension(name.as_str(), &payload, node.span)?;
        }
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
        body.item_spans.insert((4, mname.clone()), mb.span);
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
    body.item_spans.insert((5, key.clone()), span);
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
    body.item_spans.insert((2, key.clone()), span);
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
            body.item_spans.insert((2, key.clone()), ext.span);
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
            for (d, info) in decls.iter().zip(infos.iter()) {
                body.item_spans
                    .insert((1, info.display_name.clone()), d.span);
            }
            export_type_decls_to_body(&infos, body);
        }
        SigItem::TypeExt(ext) => {
            for c in tc.register_type_extension(&ext)? {
                body.ctors.insert(c.name.clone(), c);
            }
        }
        SigItem::Exception(exn) => {
            let c = tc.register_exception_decl(&exn)?;
            body.item_spans.insert((3, c.name.clone()), exn.span);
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
        SigItem::ModuleType { name, sig_ty } => {
            export_sig_mod_type(tc, &name, sig_ty, node.span, body)?;
        }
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
            for (cd, c) in cdecls
                .iter()
                .zip(check_class_type_decls(tc, &cdecls, true)?)
            {
                body.item_spans.insert((6, c.name.clone()), cd.span);
                body.ordered_items
                    .push(SigOrderedItem::Class(c.name.clone()));
                body.dynamic_slots.push(DynamicSlot::Class(c.name.clone()));
                body.classes.insert(c.name.clone(), c);
            }
        }
        SigItem::ClassType(ctdecls) => {
            for (ctd, ct) in ctdecls
                .iter()
                .zip(check_class_type_decls(tc, &ctdecls, false)?)
            {
                body.item_spans.insert((7, ct.name.clone()), ctd.span);
                body.ordered_items
                    .push(SigOrderedItem::ClassType(ct.name.clone()));
                body.class_types.insert(ct.name.clone(), ct);
            }
        }
        SigItem::FloatingAttr(attr) => apply_floating_warning_attr(tc, &attr)?,
        SigItem::Extension { name, payload } => {
            tc.check_item_extension(name.as_str(), &payload, node.span)?;
        }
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
        body.item_spans.insert((4, uname.as_str().to_owned()), span);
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
/// * `span` - Item [`SourceSpan`].
/// * `body` - Mutable [`ModuleSigBody`].
///
/// # Errors
/// Returns [`OlangError`] on invalid module types.
fn export_sig_mod_type(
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
    tc.env.insert_mod_type(key.clone(), sid, None);
    body.item_spans.insert((5, key.clone()), span);
    body.mod_types.insert(key.clone(), sid);
    body.ordered_items
        .push(SigOrderedItem::ModuleType(key, sig_ty.map(|_| sid)));
    Ok(())
}

/// Applies `[@@@warning "..."]` / `[@@@ocaml.warning "..."]` and `[@@@warnerror "..."]` attributes to `tc.warning_filters`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `attr` - Surface [`Attribute`].
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if an explicit warning filter string is syntactically invalid.
fn apply_floating_warning_attr(tc: &mut TypeChecker<'_>, attr: &Attribute) -> OlangResult<()> {
    let aname = attr.name.as_str();
    if matches!(aname, "warning" | "ocaml.warning" | "w") {
        if let Some(spec) = extract_attr_string_payload(tc.ast, &attr.payload) {
            tc.warning_filters.apply_warning_spec(&spec)?;
        }
    } else if matches!(
        aname,
        "warnerror" | "ocaml.warnerror" | "warn_error" | "ocaml.warn_error"
    ) && let Some(spec) = extract_attr_string_payload(tc.ast, &attr.payload)
    {
        tc.warning_filters.apply_warn_error_spec(&spec)?;
    }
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
            let prefix = split_optional_with_prefix(path.module_path.as_ref());
            apply_with_type_at_path(
                tc,
                body,
                &prefix,
                (params, path.name.as_str(), *private_flag, *ty, false),
                stamp_subst,
                span,
            )
        }
        WithConstraint::TypeSubst { params, path, ty } => {
            let prefix = split_optional_with_prefix(path.module_path.as_ref());
            apply_with_type_at_path(
                tc,
                body,
                &prefix,
                (params, path.name.as_str(), PrivateFlag::Public, *ty, true),
                stamp_subst,
                span,
            )
        }
        WithConstraint::ModuleEq { path, target } => {
            let (head, tail) = split_nonempty_with_mod_path(path);
            let (tst, tsig, _) =
                tc.env
                    .resolve_mod_path(tc.arena, target, tc.source_map, span, tc.symbols)?;
            apply_with_module_at_path(
                tc,
                body,
                (&head, &tail),
                (tst, tsig, false),
                stamp_subst,
                span,
            )
        }
        WithConstraint::ModuleSubst { path, target } => {
            let (head, tail) = split_nonempty_with_mod_path(path);
            let (tst, tsig, _) =
                tc.env
                    .resolve_mod_path(tc.arena, target, tc.source_map, span, tc.symbols)?;
            apply_with_module_at_path(
                tc,
                body,
                (&head, &tail),
                (tst, tsig, true),
                stamp_subst,
                span,
            )
        }
    }
}

/// Formats an optional `with type` submodule prefix into ordered segment names.
///
/// # Arguments
/// * `mp_opt` - Optional [`ModPath`] prefix.
///
/// # Returns
/// Ordered uppercase module segment names.
fn split_optional_with_prefix(mp_opt: Option<&ModPath>) -> Vec<String> {
    mp_opt.map_or_else(Vec::new, |mp| {
        crate::resolve::format_mod_path(mp)
            .split('.')
            .map(str::to_owned)
            .collect()
    })
}

/// Splits a `with module` [`ModPath`] into `(first_segment, remaining_segments)`.
///
/// # Arguments
/// * `mp` - Target [`ModPath`].
///
/// # Returns
/// Pair `(head, tail)` of uppercase module segment names.
fn split_nonempty_with_mod_path(mp: &ModPath) -> (String, Vec<String>) {
    let formatted = crate::resolve::format_mod_path(mp);
    let mut parts = formatted.split('.').map(str::to_owned);
    let head = parts.next().unwrap_or_default();
    let tail: Vec<String> = parts.collect();
    (head, tail)
}

/// Descends `prefix` inside `body` to apply a `with type =` or `with type :=` constraint (including parameterized types!).
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `body` - Target [`ModuleSigBody`].
/// * `prefix` - Submodule path prefix (`[]` for top-level `with type t`).
/// * `spec` - `(params, tname, private_flag, rhs_ty_id, destructive)`.
/// * `stamp_subst` - Accumulated `StampId -> TypeId` map.
/// * `span` - [`SourceSpan`].
///
/// # Errors
/// Returns [`OlangError::ModuleSignatureMismatch`] on unbound submodule/type or arity mismatch.
fn apply_with_type_at_path(
    tc: &mut TypeChecker<'_>,
    body: &mut ModuleSigBody,
    prefix: &[String],
    spec: (
        &[olang_syntax::ast::TypeParam],
        &str,
        PrivateFlag,
        olang_types::compiler::TypeExprId,
        bool,
    ),
    stamp_subst: &mut BTreeMap<StampId, TypeId>,
    span: SourceSpan,
) -> OlangResult<()> {
    if let Some((head, tail)) = prefix.split_first() {
        let Some(sub_entry) = body.modules.get(head).cloned() else {
            return Err(sig_err(
                tc,
                span,
                head,
                "unbound submodule in 'with type' path",
            ));
        };
        let SemSig::Structure(mut sub_body) = tc.arena.get_sig(sub_entry.sig_id)?.clone() else {
            return Err(sig_err(
                tc,
                span,
                head,
                "cannot project 'with type' through functor submodule",
            ));
        };
        apply_with_type_at_path(tc, &mut sub_body, tail, spec, stamp_subst, span)?;
        let new_sub_sig = tc.arena.alloc_sig(SemSig::Structure(sub_body));
        body.modules.insert(
            head.clone(),
            SigModuleEntry {
                stamp: sub_entry.stamp,
                sig_id: new_sub_sig,
            },
        );
        return Ok(());
    }
    let (params, tname, private_flag, ty, destructive) = spec;
    let old_stamp = if destructive {
        let Some(st) = body.types.remove(tname) else {
            return Err(sig_err(tc, span, tname, "unbound type in 'with type :='"));
        };
        body.ordered_items
            .retain(|it| !matches!(it, SigOrderedItem::Type(n, _) if n == tname));
        st
    } else {
        let Some(&st) = body.types.get(tname) else {
            return Err(sig_err(tc, span, tname, "unbound type in 'with type'"));
        };
        st
    };
    if tc
        .arena
        .get_type_decl(old_stamp)
        .is_some_and(|old_decl| old_decl.param_vars.len() != params.len())
    {
        return Err(sig_err(
            tc,
            span,
            tname,
            "type parameter arity mismatch in 'with type' constraint",
        ));
    }
    let (new_stamp, rhs_ty) = register_with_type_alias(tc, params, tname, private_flag, ty)?;
    if destructive {
        tc.arena.mark_destructive_alias(new_stamp);
        if params.is_empty() {
            stamp_subst.insert(old_stamp, rhs_ty);
        } else {
            let alias_con = tc.arena.alloc(Ty::Constr {
                stamp: new_stamp,
                display_name: tname.to_owned(),
                args: Vec::new(),
            });
            stamp_subst.insert(old_stamp, alias_con);
        }
    } else {
        body.types.insert(tname.to_owned(), new_stamp);
        for item in &mut body.ordered_items {
            if let SigOrderedItem::Type(n, st) = item
                && n == tname
            {
                *st = new_stamp;
            }
        }
        if params.is_empty() && private_flag == PrivateFlag::Public {
            stamp_subst.insert(old_stamp, rhs_ty);
        } else {
            let alias_con = tc.arena.alloc(Ty::Constr {
                stamp: new_stamp,
                display_name: tname.to_owned(),
                args: Vec::new(),
            });
            stamp_subst.insert(old_stamp, alias_con);
        }
    }
    Ok(())
}

/// Lowers and registers the replacement alias [`TypeDeclInfo`] for `with type`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `params` - Type parameter list.
/// * `tname` - Target type name.
/// * `private_flag` - [`PrivateFlag`].
/// * `ty` - Replacement [`olang_types::compiler::TypeExprId`].
///
/// # Returns
/// Pair `(new_stamp, rhs_ty)` registered in `tc.arena`.
///
/// # Errors
/// Returns [`OlangError`] on type lowering failure.
fn register_with_type_alias(
    tc: &mut TypeChecker<'_>,
    params: &[olang_syntax::ast::TypeParam],
    tname: &str,
    private_flag: PrivateFlag,
    ty: olang_types::compiler::TypeExprId,
) -> OlangResult<(StampId, TypeId)> {
    tc.type_var_env.clear();
    let mut pvars = Vec::with_capacity(params.len());
    for p in params {
        let (v, vty) = tc.arena.fresh_var(TypeLevel::ROOT);
        if let Some(n) = &p.name {
            tc.type_var_env.insert(n.clone(), vty);
        }
        pvars.push(v);
    }
    let rhs_ty = tc.lower_type_expr(ty)?;
    let new_stamp = tc.arena.fresh_stamp();
    tc.arena.register_type_decl(TypeDeclInfo {
        stamp: new_stamp,
        display_name: tname.to_owned(),
        param_vars: pvars,
        variances: params.iter().map(|p| p.variance).collect(),
        injectivities: params.iter().map(|p| p.injectivity).collect(),
        manifest: Some(rhs_ty),
        kind: SemTypeKind::Alias(rhs_ty),
        private_flag,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    Ok((new_stamp, rhs_ty))
}

/// Descends `path_parts` inside `body` to apply `with module M = Target` or `with module M := Target`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `body` - Mutable [`ModuleSigBody`].
/// * `path_parts` - `(head, tail)` submodule path segments.
/// * `target_spec` - `(target_stamp, target_sig_id, destructive)`.
/// * `stamp_subst` - Accumulated `StampId -> TypeId` map.
/// * `span` - [`SourceSpan`].
///
/// # Errors
/// Returns [`OlangError::ModuleSignatureMismatch`] if any module component is missing.
fn apply_with_module_at_path(
    tc: &mut TypeChecker<'_>,
    body: &mut ModuleSigBody,
    path_parts: (&str, &[String]),
    target_spec: (StampId, SigId, bool),
    stamp_subst: &mut BTreeMap<StampId, TypeId>,
    span: SourceSpan,
) -> OlangResult<()> {
    let (head, tail) = path_parts;
    if let Some((next_head, next_tail)) = tail.split_first() {
        let Some(sub_entry) = body.modules.get(head).cloned() else {
            return Err(sig_err(
                tc,
                span,
                head,
                "unbound submodule in 'with module' path",
            ));
        };
        let SemSig::Structure(mut sub_body) = tc.arena.get_sig(sub_entry.sig_id)?.clone() else {
            return Err(sig_err(
                tc,
                span,
                head,
                "cannot project 'with module' through functor submodule",
            ));
        };
        apply_with_module_at_path(
            tc,
            &mut sub_body,
            (next_head, next_tail),
            target_spec,
            stamp_subst,
            span,
        )?;
        let new_sub_sig = tc.arena.alloc_sig(SemSig::Structure(sub_body));
        body.modules.insert(
            head.to_owned(),
            SigModuleEntry {
                stamp: sub_entry.stamp,
                sig_id: new_sub_sig,
            },
        );
        return Ok(());
    }
    let (tst, tsig, destructive) = target_spec;
    let old_entry = if destructive {
        let Some(removed) = body.modules.remove(head) else {
            return Err(sig_err(
                tc,
                span,
                head,
                "unbound module in 'with module :='",
            ));
        };
        body.ordered_items
            .retain(|it| !matches!(it, SigOrderedItem::Module(n) if n == head));
        body.dynamic_slots
            .retain(|s| !matches!(s, DynamicSlot::Module(n) if n == head));
        removed
    } else {
        let Some(existing) = body.modules.get(head).cloned() else {
            return Err(sig_err(tc, span, head, "unbound module in 'with module'"));
        };
        body.modules.insert(
            head.to_owned(),
            SigModuleEntry {
                stamp: tst,
                sig_id: tsig,
            },
        );
        existing
    };
    collect_module_type_sharing_subst(tc.arena, old_entry.sig_id, tsig, stamp_subst)
}

/// Aligns matching nested type stamps from `old_sig` onto `new_sig` when refining `with module`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `old_sig` - Replaced submodule [`SigId`].
/// * `new_sig` - Target submodule [`SigId`].
/// * `stamp_subst` - Destination `StampId -> TypeId` map.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
fn collect_module_type_sharing_subst(
    arena: &mut TypeArena,
    old_sig: SigId,
    new_sig: SigId,
    stamp_subst: &mut BTreeMap<StampId, TypeId>,
) -> OlangResult<()> {
    if let (SemSig::Structure(old_m), SemSig::Structure(new_m)) = (
        arena.get_sig(old_sig)?.clone(),
        arena.get_sig(new_sig)?.clone(),
    ) {
        for (tn, &ost) in &old_m.types {
            if let Some(&nst) = new_m.types.get(tn) {
                let disp = arena
                    .get_type_decl(nst)
                    .map_or(tn.as_str(), |d| d.display_name.as_str())
                    .to_owned();
                let repl = arena.alloc(Ty::Constr {
                    stamp: nst,
                    display_name: disp,
                    args: Vec::new(),
                });
                stamp_subst.insert(ost, repl);
            }
        }
        for (sub_n, old_sub) in &old_m.modules {
            if let Some(new_sub) = new_m.modules.get(sub_n) {
                collect_module_type_sharing_subst(
                    arena,
                    old_sub.sig_id,
                    new_sub.sig_id,
                    stamp_subst,
                )?;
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
    check_sig_subsumption_mode(tc, impl_sig, target_sig, span, false)
}

/// Internal signature subsumption worker parameterized by `in_mod_type_spec` (for `module type` equivalence).
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `impl_sig` - Implementation [`SigId`].
/// * `target_sig` - Target [`SigId`].
/// * `span` - [`SourceSpan`] for error reporting.
/// * `in_mod_type_spec` - Whether comparing nested `module type` specifications.
///
/// # Returns
/// [`ModuleCoercion`].
///
/// # Errors
/// Returns [`OlangError::ModuleSignatureMismatch`] on missing or incompatible components.
fn check_sig_subsumption_mode(
    tc: &mut TypeChecker<'_>,
    impl_sig: SigId,
    target_sig: SigId,
    span: SourceSpan,
    in_mod_type_spec: bool,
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
                    let _ = check_sig_subsumption_mode(tc, s_targ, s_impl, span, in_mod_type_spec)?;
                    let r_impl_aligned = if t_name.is_some() {
                        align_functor_result_param_stamps(tc.arena, r_impl, s_impl, s_targ)?
                    } else {
                        r_impl
                    };
                    return check_sig_subsumption_mode(
                        tc,
                        r_impl_aligned,
                        r_targ,
                        span,
                        in_mod_type_spec,
                    );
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
            check_sig_subsumption_mode(tc, r_impl, r_targ, span, in_mod_type_spec)
        }
        (SemSig::Structure(ibody), SemSig::Structure(tbody)) => {
            check_structure_subsumption(tc, &ibody, &tbody, span, in_mod_type_spec)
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
/// * `in_mod_type_spec` - Whether checking nested `module type` equivalence.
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
    in_mod_type_spec: bool,
) -> OlangResult<ModuleCoercion> {
    let item_sp = |tag: u8, name: &str| -> SourceSpan {
        tbody
            .item_spans
            .get(&(tag, name.to_owned()))
            .copied()
            .unwrap_or(span)
    };
    let mut type_align: BTreeMap<StampId, TypeId> = BTreeMap::new();
    let mut aligned_type_pairs = Vec::with_capacity(tbody.types.len());
    for (tname, &targ_stamp) in &tbody.types {
        let ispan = item_sp(1, tname);
        let Some(&impl_stamp) = ibody.types.get(tname) else {
            return Err(sig_err(
                tc,
                ispan,
                tname,
                "missing required type declaration",
            ));
        };
        if let Some(id) = tc.arena.get_type_decl(impl_stamp).cloned() {
            let impl_con = tc.arena.alloc(Ty::Constr {
                stamp: impl_stamp,
                display_name: id.display_name,
                args: Vec::new(),
            });
            type_align.insert(targ_stamp, impl_con);
        }
        aligned_type_pairs.push((tname.as_str(), impl_stamp, targ_stamp, ispan));
    }

    for (tname, impl_stamp, targ_stamp, ispan) in aligned_type_pairs {
        check_type_decl_subsumption(
            tc,
            tname,
            impl_stamp,
            targ_stamp,
            &type_align,
            (ispan, in_mod_type_spec),
        )?;
    }

    check_exceptions_and_mod_types_subsumption(tc, ibody, tbody, &type_align, span)?;
    check_classes_subsumption(tc, ibody, tbody, &type_align, span)?;

    for (vname, targ_val) in &tbody.values {
        let ispan = item_sp(2, vname);
        let Some(impl_val) = ibody.values.get(vname) else {
            return Err(sig_err(
                tc,
                ispan,
                vname,
                "missing required value component",
            ));
        };
        check_scheme_instance(
            tc,
            &impl_val.scheme,
            &targ_val.scheme,
            &type_align,
            vname,
            ispan,
        )?;
    }

    let mut sub_by_name = BTreeMap::new();
    for (mname, targ_mod) in &tbody.modules {
        let ispan = item_sp(4, mname);
        let Some(impl_mod) = ibody.modules.get(mname) else {
            return Err(sig_err(tc, ispan, mname, "missing required submodule"));
        };
        let is_struct = matches!(tc.arena.get_sig(impl_mod.sig_id), Ok(SemSig::Structure(_)))
            && matches!(tc.arena.get_sig(targ_mod.sig_id), Ok(SemSig::Structure(_)));
        let aligned_targ_sig = rewrite_sig_stamps(tc.arena, targ_mod.sig_id, &type_align)?;
        let sub_c = check_sig_subsumption_mode(
            tc,
            impl_mod.sig_id,
            aligned_targ_sig,
            ispan,
            in_mod_type_spec,
        )?;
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

/// Verifies arity, variance/injectivity, `private`, manifest, variant constructor, and record field conformance for `tname`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `tname` - Type component name.
/// * `impl_stamp` - Implementation [`StampId`].
/// * `targ_stamp` - Target specification [`StampId`].
/// * `type_align` - Sibling stamp alignment map.
/// * `span_mode` - `(span, in_mod_type_spec)`.
///
/// # Errors
/// Returns [`OlangError::ModuleSignatureMismatch`] on representation, variance, injectivity, or manifest mismatch.
fn check_type_decl_subsumption(
    tc: &mut TypeChecker<'_>,
    tname: &str,
    impl_stamp: StampId,
    targ_stamp: StampId,
    type_align: &BTreeMap<StampId, TypeId>,
    span_mode: (SourceSpan, bool),
) -> OlangResult<()> {
    let (span, in_mod_type_spec) = span_mode;
    let (Some(td), Some(id)) = (
        tc.arena.get_type_decl(targ_stamp).cloned(),
        tc.arena.get_type_decl(impl_stamp).cloned(),
    ) else {
        return Ok(());
    };
    if td.param_vars.len() != id.param_vars.len() {
        return Err(sig_err(tc, span, tname, "type constructor arity mismatch"));
    }
    if td.private_flag == PrivateFlag::Public
        && id.private_flag == PrivateFlag::Private
        && !matches!(td.kind, SemTypeKind::Abstract)
    {
        return Err(sig_err(
            tc,
            span,
            tname,
            "private implementation type cannot satisfy public signature specification",
        ));
    }
    if matches!(td.kind, SemTypeKind::Abstract) {
        for (&tv, &iv) in td.variances.iter().zip(id.variances.iter()) {
            if matches!(tv, Variance::Covariant | Variance::Contravariant) && iv != tv {
                return Err(sig_err(tc, span, tname, "type parameter variance mismatch"));
            }
        }
        for (&ti, &ii) in td.injectivities.iter().zip(id.injectivities.iter()) {
            if ti == InjectivityFlag::Injective && ii != InjectivityFlag::Injective {
                return Err(sig_err(
                    tc,
                    span,
                    tname,
                    "type parameter injectivity '!' specification not satisfied",
                ));
            }
        }
    }

    let snap = tc.arena.snapshot();
    let res = check_type_body_and_manifest_subsumption(
        tc,
        tname,
        (&id, impl_stamp),
        &td,
        type_align,
        (span, in_mod_type_spec),
    );
    tc.arena.rollback(snap);
    res
}

/// Returns `true` when `ty` is a single-tag exact `` [ `Witness ... ] `` phantom manifest used in `.mli` module types.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `ty` - Manifest [`TypeId`].
///
/// # Returns
/// `true` if `ty` resolves to a 1-tag [`olang_syntax::ast::PolyVariantKind::Exact`] row.
fn is_single_tag_exact_poly_witness(arena: &TypeArena, ty: TypeId) -> bool {
    arena
        .repr(ty)
        .ok()
        .and_then(|root| match arena.get(root).ok()? {
            Ty::PolyVariant(rid) => arena.repr_poly_row(*rid).ok(),
            Ty::Var(_)
            | Ty::Prim(_)
            | Ty::Tuple(_)
            | Ty::Arrow { .. }
            | Ty::ModArrow { .. }
            | Ty::Constr { .. }
            | Ty::Skolem(_)
            | Ty::Poly(_)
            | Ty::Object(_)
            | Ty::Package { .. } => None,
        })
        .is_some_and(|(_, row)| {
            row.kind == olang_syntax::ast::PolyVariantKind::Exact && row.tags.len() == 1
        })
}

/// Checks manifest equation and concrete `Variant`/`Record`/`Open` representation conformance under parameter skolems.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `tname` - Type component name.
/// * `impl_pair` - `(&impl_decl, impl_stamp)`.
/// * `td` - Target [`TypeDeclInfo`].
/// * `type_align` - Stamp alignment map.
/// * `span_mode` - `(span, in_mod_type_spec)`.
///
/// # Errors
/// Returns [`OlangError::ModuleSignatureMismatch`] on manifest, constructor, or field mismatch.
fn check_type_body_and_manifest_subsumption(
    tc: &mut TypeChecker<'_>,
    tname: &str,
    impl_pair: (&TypeDeclInfo, StampId),
    td: &TypeDeclInfo,
    type_align: &BTreeMap<StampId, TypeId>,
    span_mode: (SourceSpan, bool),
) -> OlangResult<()> {
    let (span, in_mod_type_spec) = span_mode;
    let (id, impl_stamp) = impl_pair;
    let site = span_to_site(tc.source_map, span);
    let mut subst_i = BTreeMap::new();
    let mut subst_t = BTreeMap::new();
    let mut sk_args = Vec::with_capacity(td.param_vars.len());
    for (&iv, &tv) in id.param_vars.iter().zip(td.param_vars.iter()) {
        let (_, sk_ty) = tc
            .arena
            .fresh_skolem("$tparam", u32::MAX, SkolemOrigin::PolyCheck);
        subst_i.insert(iv, sk_ty);
        subst_t.insert(tv, sk_ty);
        sk_args.push(sk_ty);
    }
    let skip_phantom_mod_type_manifest = in_mod_type_spec
        && id.manifest.is_none()
        && matches!(id.kind, SemTypeKind::Abstract)
        && td
            .manifest
            .is_some_and(|tm| is_single_tag_exact_poly_witness(tc.arena, tm));
    if let Some(tman) = td.manifest
        && !skip_phantom_mod_type_manifest
    {
        let raw_impl = if let Some(iman) = id.manifest {
            tc.arena
                .substitute_vars(iman, &subst_i, &mut BTreeMap::new(), &mut BTreeMap::new())?
        } else {
            tc.arena.alloc(Ty::Constr {
                stamp: impl_stamp,
                display_name: id.display_name.clone(),
                args: sk_args,
            })
        };
        let inst_tman =
            tc.arena
                .substitute_vars(tman, &subst_t, &mut BTreeMap::new(), &mut BTreeMap::new())?;
        let aligned_tman = replace_stamps_in_ty(tc.arena, inst_tman, type_align)?;
        unify(tc.arena, raw_impl, aligned_tman, UnifyMode::Standard, &site)
            .map_err(|_| sig_err(tc, span, tname, "manifest type equation mismatch"))?;
    }
    match (&id.kind, &td.kind) {
        (_, SemTypeKind::Abstract | SemTypeKind::Alias(_))
        | (SemTypeKind::Open, SemTypeKind::Open) => Ok(()),
        (SemTypeKind::External(ia), SemTypeKind::External(ta)) if ia == ta => Ok(()),
        (SemTypeKind::Variant(ics), SemTypeKind::Variant(tcs)) => check_variant_ctors_subsumption(
            tc,
            tname,
            ics,
            tcs,
            (&subst_i, &subst_t),
            type_align,
            span,
        ),
        (SemTypeKind::Record(ifs), SemTypeKind::Record(tfs)) => check_record_fields_subsumption(
            tc,
            tname,
            ifs,
            tfs,
            (&subst_i, &subst_t),
            type_align,
            span,
        ),
        _ => Err(sig_err(
            tc,
            span,
            tname,
            "type representation kind does not match signature specification",
        )),
    }
}

/// Checks variant constructor names, arities, payloads, and GADT return indices between `ics` and `tcs`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `tname` - Type component name.
/// * `ics` - Implementation [`CtorInfo`] slice.
/// * `tcs` - Target [`CtorInfo`] slice.
/// * `substs` - `(&impl_param_subst, &targ_param_subst)`.
/// * `type_align` - Stamp alignment map.
/// * `span` - Item [`SourceSpan`].
///
/// # Errors
/// Returns [`OlangError::ModuleSignatureMismatch`] on mismatched constructors.
fn check_variant_ctors_subsumption(
    tc: &mut TypeChecker<'_>,
    tname: &str,
    ics: &[CtorInfo],
    tcs: &[CtorInfo],
    substs: (
        &BTreeMap<olang_types::compiler::TypeVarId, TypeId>,
        &BTreeMap<olang_types::compiler::TypeVarId, TypeId>,
    ),
    type_align: &BTreeMap<StampId, TypeId>,
    span: SourceSpan,
) -> OlangResult<()> {
    if ics.len() != tcs.len() {
        return Err(sig_err(
            tc,
            span,
            tname,
            "variant constructor count mismatch",
        ));
    }
    for (ic, tc_ctor) in ics.iter().zip(tcs.iter()) {
        if ic.name != tc_ctor.name {
            return Err(sig_err(
                tc,
                span,
                &tc_ctor.name,
                "variant constructor name or order mismatch",
            ));
        }
        check_single_ctor_subsumption(tc, ic, tc_ctor, substs, type_align, span)?;
    }
    Ok(())
}

/// Checks payload and GADT return compatibility for a single constructor pair `(ic, tc_ctor)`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `ic` - Implementation [`CtorInfo`].
/// * `tc_ctor` - Target [`CtorInfo`].
/// * `substs` - `(&impl_param_subst, &targ_param_subst)`.
/// * `type_align` - Stamp alignment map.
/// * `span` - Item [`SourceSpan`].
///
/// # Errors
/// Returns [`OlangError::ModuleSignatureMismatch`] on constructor payload or return mismatch.
fn check_single_ctor_subsumption(
    tc: &mut TypeChecker<'_>,
    ic: &CtorInfo,
    tc_ctor: &CtorInfo,
    substs: (
        &BTreeMap<olang_types::compiler::TypeVarId, TypeId>,
        &BTreeMap<olang_types::compiler::TypeVarId, TypeId>,
    ),
    type_align: &BTreeMap<StampId, TypeId>,
    span: SourceSpan,
) -> OlangResult<()> {
    let site = span_to_site(tc.source_map, span);
    let (mut si, mut st) = (substs.0.clone(), substs.1.clone());
    if ic.gadt_flag == crate::types::GadtFlag::GeneralizedGadt
        || tc_ctor.gadt_flag == crate::types::GadtFlag::GeneralizedGadt
    {
        for &uv in &ic.universal_vars {
            si.entry(uv)
                .or_insert_with(|| tc.arena.fresh_var(TypeLevel::new(u32::MAX - 1)).1);
        }
        for (_, ev) in &ic.existential_vars {
            si.entry(*ev)
                .or_insert_with(|| tc.arena.fresh_var(TypeLevel::new(u32::MAX - 1)).1);
        }
        for &uv in &tc_ctor.universal_vars {
            st.entry(uv).or_insert_with(|| {
                tc.arena
                    .fresh_skolem("$gadt_sig", u32::MAX, SkolemOrigin::PolyCheck)
                    .1
            });
        }
        for (_, ev) in &tc_ctor.existential_vars {
            st.entry(*ev).or_insert_with(|| {
                tc.arena
                    .fresh_skolem("$gadt_ex", u32::MAX, SkolemOrigin::PolyCheck)
                    .1
            });
        }
    }
    match (&ic.payload, &tc_ctor.payload) {
        (CtorPayload::Nullary, CtorPayload::Nullary) => {}
        (CtorPayload::Tuple(its), CtorPayload::Tuple(tts)) if its.len() == tts.len() => {
            for (&it, &tt) in its.iter().zip(tts.iter()) {
                let i_inst = tc.arena.substitute_vars(
                    it,
                    &si,
                    &mut BTreeMap::new(),
                    &mut BTreeMap::new(),
                )?;
                let t_inst = tc.arena.substitute_vars(
                    tt,
                    &st,
                    &mut BTreeMap::new(),
                    &mut BTreeMap::new(),
                )?;
                let t_aligned = replace_stamps_in_ty(tc.arena, t_inst, type_align)?;
                unify(tc.arena, i_inst, t_aligned, UnifyMode::Standard, &site).map_err(|_| {
                    sig_err(tc, span, &tc_ctor.name, "constructor payload type mismatch")
                })?;
            }
        }
        (CtorPayload::InlineRecord(ifs), CtorPayload::InlineRecord(tfs)) => {
            check_record_fields_subsumption(
                tc,
                &tc_ctor.name,
                ifs,
                tfs,
                (&si, &st),
                type_align,
                span,
            )?;
        }
        _ => {
            return Err(sig_err(
                tc,
                span,
                &tc_ctor.name,
                "constructor payload arity or inline-record mismatch",
            ));
        }
    }
    for (&ira, &tra) in ic.ret_args.iter().zip(tc_ctor.ret_args.iter()) {
        let i_inst =
            tc.arena
                .substitute_vars(ira, &si, &mut BTreeMap::new(), &mut BTreeMap::new())?;
        let t_inst =
            tc.arena
                .substitute_vars(tra, &st, &mut BTreeMap::new(), &mut BTreeMap::new())?;
        let t_aligned = replace_stamps_in_ty(tc.arena, t_inst, type_align)?;
        unify(tc.arena, i_inst, t_aligned, UnifyMode::Standard, &site)
            .map_err(|_| sig_err(tc, span, &tc_ctor.name, "GADT return type mismatch"))?;
    }
    Ok(())
}

/// Checks record field names, order, mutability, `[@atomic]`, and field types between `ifs` and `tfs`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `owner` - Record or constructor name.
/// * `ifs` - Implementation [`FieldInfo`] slice.
/// * `tfs` - Target [`FieldInfo`] slice.
/// * `substs` - `(&impl_param_subst, &targ_param_subst)`.
/// * `type_align` - Stamp alignment map.
/// * `span` - Item [`SourceSpan`].
///
/// # Errors
/// Returns [`OlangError::ModuleSignatureMismatch`] on field name, mutability, `[@atomic]`, or type mismatch.
fn check_record_fields_subsumption(
    tc: &mut TypeChecker<'_>,
    owner: &str,
    ifs: &[FieldInfo],
    tfs: &[FieldInfo],
    substs: (
        &BTreeMap<olang_types::compiler::TypeVarId, TypeId>,
        &BTreeMap<olang_types::compiler::TypeVarId, TypeId>,
    ),
    type_align: &BTreeMap<StampId, TypeId>,
    span: SourceSpan,
) -> OlangResult<()> {
    if ifs.len() != tfs.len() {
        return Err(sig_err(tc, span, owner, "record field count mismatch"));
    }
    let site = span_to_site(tc.source_map, span);
    for (ifld, tfld) in ifs.iter().zip(tfs.iter()) {
        if ifld.name != tfld.name {
            return Err(sig_err(
                tc,
                span,
                &tfld.name,
                "record field name or order mismatch",
            ));
        }
        if ifld.mutability != tfld.mutability || ifld.atomic != tfld.atomic {
            return Err(sig_err(
                tc,
                span,
                &tfld.name,
                "record field mutability or [@atomic] mismatch",
            ));
        }
        let i_inst = tc.arena.substitute_vars(
            ifld.field_ty,
            substs.0,
            &mut BTreeMap::new(),
            &mut BTreeMap::new(),
        )?;
        let t_inst = tc.arena.substitute_vars(
            tfld.field_ty,
            substs.1,
            &mut BTreeMap::new(),
            &mut BTreeMap::new(),
        )?;
        let t_aligned = replace_stamps_in_ty(tc.arena, t_inst, type_align)?;
        unify(tc.arena, i_inst, t_aligned, UnifyMode::Standard, &site)
            .map_err(|_| sig_err(tc, span, &tfld.name, "record field type mismatch"))?;
    }
    Ok(())
}

/// Verifies `exception` declarations and `module type` specifications in `tbody` against `ibody`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `ibody` - Implementation [`ModuleSigBody`].
/// * `tbody` - Target [`ModuleSigBody`].
/// * `type_align` - Stamp alignment map.
/// * `span` - Fallback [`SourceSpan`].
///
/// # Errors
/// Returns [`OlangError::ModuleSignatureMismatch`] on missing or incompatible `exception` or `module type` items.
fn check_exceptions_and_mod_types_subsumption(
    tc: &mut TypeChecker<'_>,
    ibody: &ModuleSigBody,
    tbody: &ModuleSigBody,
    type_align: &BTreeMap<StampId, TypeId>,
    span: SourceSpan,
) -> OlangResult<()> {
    let empty_s = BTreeMap::new();
    for item in &tbody.ordered_items {
        match item {
            SigOrderedItem::Exception(ename) => {
                let ispan = tbody
                    .item_spans
                    .get(&(3, ename.clone()))
                    .copied()
                    .unwrap_or(span);
                tbody.ctors.get(ename).into_iter().try_for_each(|t_exn| {
                    let Some(i_exn) = ibody
                        .ctors
                        .get(ename)
                        .filter(|c| c.owner_stamp == PrimTy::Exn.builtin_stamp())
                    else {
                        return Err(sig_err(
                            tc,
                            ispan,
                            ename,
                            "missing required exception declaration",
                        ));
                    };
                    let snap = tc.arena.snapshot();
                    let res = check_single_ctor_subsumption(
                        tc,
                        i_exn,
                        t_exn,
                        (&empty_s, &empty_s),
                        type_align,
                        ispan,
                    );
                    tc.arena.rollback(snap);
                    res
                })?;
            }
            SigOrderedItem::ModuleType(mtname, targ_sid_opt) => {
                let ispan = tbody
                    .item_spans
                    .get(&(5, mtname.clone()))
                    .copied()
                    .unwrap_or(span);
                let Some(&impl_mt_sid) = ibody.mod_types.get(mtname) else {
                    return Err(sig_err(
                        tc,
                        ispan,
                        mtname,
                        "missing required module type declaration",
                    ));
                };
                if let Some(targ_mt_sid) = targ_sid_opt {
                    let impl_has_manifest = ibody.ordered_items.iter().any(
                        |it| matches!(it, SigOrderedItem::ModuleType(n, Some(_)) if n == mtname),
                    );
                    if !impl_has_manifest {
                        return Err(sig_err(
                            tc,
                            ispan,
                            mtname,
                            "abstract module type cannot satisfy manifest module type specification",
                        ));
                    }
                    let aligned_targ = rewrite_sig_stamps(tc.arena, *targ_mt_sid, type_align)?;
                    let _ = check_sig_subsumption_mode(tc, impl_mt_sid, aligned_targ, ispan, true)?;
                    let _ = check_sig_subsumption_mode(tc, aligned_targ, impl_mt_sid, ispan, true)?;
                }
            }
            SigOrderedItem::Type(..)
            | SigOrderedItem::Value(_)
            | SigOrderedItem::Module(_)
            | SigOrderedItem::Class(_)
            | SigOrderedItem::ClassType(_) => {}
        }
    }
    Ok(())
}

/// Verifies `class` and `class type` specifications in `tbody` against `ibody`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `ibody` - Implementation [`ModuleSigBody`].
/// * `tbody` - Target [`ModuleSigBody`].
/// * `type_align` - Stamp alignment map.
/// * `span` - Fallback [`SourceSpan`].
///
/// # Errors
/// Returns [`OlangError::ModuleSignatureMismatch`] on missing or incompatible `class` / `class type` specs.
fn check_classes_subsumption(
    tc: &mut TypeChecker<'_>,
    ibody: &ModuleSigBody,
    tbody: &ModuleSigBody,
    type_align: &BTreeMap<StampId, TypeId>,
    span: SourceSpan,
) -> OlangResult<()> {
    for (cname, t_cls) in &tbody.classes {
        let ispan = tbody
            .item_spans
            .get(&(6, cname.clone()))
            .copied()
            .unwrap_or(span);
        let Some(i_cls) = ibody.classes.get(cname) else {
            return Err(sig_err(
                tc,
                ispan,
                cname,
                "missing required class specification",
            ));
        };
        check_single_class_info_subsumption(tc, cname, i_cls, t_cls, type_align, ispan)?;
    }
    for (ctname, t_ct) in &tbody.class_types {
        let ispan = tbody
            .item_spans
            .get(&(7, ctname.clone()))
            .copied()
            .unwrap_or(span);
        let Some(i_ct) = ibody.class_types.get(ctname) else {
            return Err(sig_err(
                tc,
                ispan,
                ctname,
                "missing required class type specification",
            ));
        };
        check_single_class_info_subsumption(tc, ctname, i_ct, t_ct, type_align, ispan)?;
    }
    Ok(())
}

/// Verifies virtuality, parameter arity, and constructor/object type conformance between two [`ClassInfo`]s.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `name` - Class or class-type name.
/// * `i_cls` - Implementation [`ClassInfo`].
/// * `t_cls` - Target [`ClassInfo`].
/// * `type_align` - Stamp alignment map.
/// * `span` - Item [`SourceSpan`].
///
/// # Errors
/// Returns [`OlangError::ModuleSignatureMismatch`] on arity, virtuality, or method/ivar mismatch.
fn check_single_class_info_subsumption(
    tc: &mut TypeChecker<'_>,
    name: &str,
    i_cls: &ClassInfo,
    t_cls: &ClassInfo,
    type_align: &BTreeMap<StampId, TypeId>,
    span: SourceSpan,
) -> OlangResult<()> {
    if i_cls.type_params.len() != t_cls.type_params.len() {
        return Err(sig_err(
            tc,
            span,
            name,
            "class type parameter arity mismatch",
        ));
    }
    if t_cls.virtual_flag == VirtualFlag::Concrete && i_cls.virtual_flag == VirtualFlag::Virtual {
        return Err(sig_err(
            tc,
            span,
            name,
            "virtual class cannot satisfy concrete class specification",
        ));
    }
    let snap = tc.arena.snapshot();
    let res = (|| {
        let mut si = BTreeMap::new();
        let mut st = BTreeMap::new();
        for (&iv, &tv) in i_cls.type_params.iter().zip(t_cls.type_params.iter()) {
            let (_, sk) = tc
                .arena
                .fresh_skolem("$cparam", u32::MAX, SkolemOrigin::PolyCheck);
            si.insert(iv, sk);
            st.insert(tv, sk);
        }
        let i_ty = tc.arena.substitute_vars(
            i_cls.constructor_ty,
            &si,
            &mut BTreeMap::new(),
            &mut BTreeMap::new(),
        )?;
        let t_ty = tc.arena.substitute_vars(
            t_cls.constructor_ty,
            &st,
            &mut BTreeMap::new(),
            &mut BTreeMap::new(),
        )?;
        let t_aligned = replace_stamps_in_ty(tc.arena, t_ty, type_align)?;
        let site = span_to_site(tc.source_map, span);
        check_subtype(tc.arena, i_ty, t_aligned, &site)
            .map_err(|_| sig_err(tc, span, name, "class signature mismatch"))
    })();
    tc.arena.rollback(snap);
    res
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
        let (_, sk_ty) = tc
            .arena
            .fresh_skolem("$sig", u32::MAX, SkolemOrigin::PolyCheck);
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
        if let Some(mut decl) = arena.get_type_decl(old_stamp).cloned()
            && ((decl.manifest.is_none() && matches!(decl.kind, SemTypeKind::Abstract))
                || decl.private_flag == PrivateFlag::Private)
        {
            let fresh = arena.fresh_stamp();
            let disp = mod_prefix.map_or_else(|| tname.clone(), |p| format!("{p}.{tname}"));
            match &mut decl.kind {
                SemTypeKind::Variant(ctors) => {
                    for c in ctors {
                        c.owner_stamp = fresh;
                        c.owner_name.clone_from(&disp);
                    }
                    for bc in body.ctors.values_mut() {
                        if bc.owner_stamp == old_stamp {
                            bc.owner_stamp = fresh;
                            bc.owner_name.clone_from(&disp);
                        }
                    }
                }
                SemTypeKind::Record(fields) => {
                    for f in fields {
                        f.owner_stamp = fresh;
                        f.owner_name.clone_from(&disp);
                    }
                    for bf in body.fields.values_mut() {
                        if bf.owner_stamp == old_stamp {
                            bf.owner_stamp = fresh;
                            bf.owner_name.clone_from(&disp);
                        }
                    }
                }
                SemTypeKind::Abstract
                | SemTypeKind::Alias(_)
                | SemTypeKind::Open
                | SemTypeKind::External(_) => {}
            }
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
    for (sub_name, mentry) in &mut body.modules {
        let sub_prefix = mod_prefix.map_or_else(|| sub_name.clone(), |p| format!("{p}.{sub_name}"));
        mentry.sig_id = seal_ascribed_signature(arena, mentry.sig_id, Some(&sub_prefix))?;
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
    for c in body.ctors.values_mut() {
        rewrite_ctor_payload_stamps(arena, &mut c.payload, &val_subst)?;
        for ra in &mut c.ret_args {
            *ra = replace_stamps_in_ty(arena, *ra, &val_subst)?;
        }
    }
    for f in body.fields.values_mut() {
        f.field_ty = replace_stamps_in_ty(arena, f.field_ty, &val_subst)?;
    }
    for mentry in body.modules.values_mut() {
        mentry.sig_id = rewrite_sig_stamps(arena, mentry.sig_id, &val_subst)?;
    }
    Ok(())
}

/// Rewrites `StampId`s inside a [`CtorPayload`].
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `payload` - Mutable [`CtorPayload`].
/// * `subst` - `StampId -> TypeId` map.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
fn rewrite_ctor_payload_stamps(
    arena: &mut TypeArena,
    payload: &mut CtorPayload,
    subst: &BTreeMap<StampId, TypeId>,
) -> OlangResult<()> {
    match payload {
        CtorPayload::Nullary => {}
        CtorPayload::Tuple(ts) => {
            for t in ts {
                *t = replace_stamps_in_ty(arena, *t, subst)?;
            }
        }
        CtorPayload::InlineRecord(fs) => {
            for f in fs {
                f.field_ty = replace_stamps_in_ty(arena, f.field_ty, subst)?;
            }
        }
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
        Ty::Var(_) | Ty::Prim(_) | Ty::Skolem(_) => Ok(root),
        Ty::Object(oid) => replace_stamps_in_obj_row(arena, oid, subst),
        Ty::Package {
            sig_name,
            sig_id,
            constraints,
        } => {
            let mut ncs = Vec::with_capacity(constraints.len());
            for (k, ct) in constraints {
                ncs.push((k, replace_stamps_in_ty(arena, ct, subst)?));
            }
            Ok(arena.alloc(Ty::Package {
                sig_name,
                sig_id,
                constraints: ncs,
            }))
        }
        Ty::Constr {
            stamp,
            display_name,
            args,
        } => replace_stamps_in_constr(arena, stamp, display_name, args, subst),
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

/// Rewrites `StampId` references inside a [`Ty::Constr`] node, expanding destructive aliases.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `stamp` - Original constructor [`StampId`].
/// * `display_name` - Constructor display name.
/// * `args` - Original constructor argument [`TypeId`]s.
/// * `subst` - Stamp replacement map.
///
/// # Returns
/// Rewritten [`TypeId`].
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn replace_stamps_in_constr(
    arena: &mut TypeArena,
    stamp: StampId,
    display_name: String,
    args: Vec<TypeId>,
    subst: &BTreeMap<StampId, TypeId>,
) -> OlangResult<TypeId> {
    let mut new_args = Vec::with_capacity(args.len());
    for a in args {
        new_args.push(replace_stamps_in_ty(arena, a, subst)?);
    }
    if let Some(&repl) = subst.get(&stamp) {
        if new_args.is_empty() {
            return Ok(repl);
        }
        let (actual_st, actual_disp) = arena.constr_stamp_and_name_or(repl, stamp, &display_name);
        if arena.is_destructive_alias(actual_st) {
            return Ok(arena.expand_manifest(actual_st, &new_args)?.unwrap_or(repl));
        }
        return Ok(arena.alloc(Ty::Constr {
            stamp: actual_st,
            display_name: actual_disp,
            args: new_args,
        }));
    }
    Ok(arena.alloc(Ty::Constr {
        stamp,
        display_name,
        args: new_args,
    }))
}

/// Replaces `StampId`s inside an [`crate::types::ObjRowId`].
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `oid` - [`crate::types::ObjRowId`].
/// * `subst` - `StampId -> TypeId` map.
///
/// # Returns
/// Updated [`TypeId`].
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
fn replace_stamps_in_obj_row(
    arena: &mut TypeArena,
    oid: crate::types::ObjRowId,
    subst: &BTreeMap<StampId, TypeId>,
) -> OlangResult<TypeId> {
    let (_, row) = arena.repr_obj_row(oid)?;
    let row_clone = row.clone();
    let mut new_methods = BTreeMap::new();
    for (mname, mut entry) in row_clone.methods {
        entry.ty = replace_stamps_in_ty(arena, entry.ty, subst)?;
        new_methods.insert(mname, entry);
    }
    Ok(arena
        .alloc_obj_row(crate::types::ObjRowState {
            methods: new_methods,
            ..row_clone
        })
        .1)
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
    let kind = &ast.get(id)?.kind;
    match kind {
        Expr::Function(olang_syntax::ast::FunctionExpr::Fun { body, .. }) | Expr::Lazy(body) => {
            collect_expr_deps(ast, arena, *body, peers, true, edges)
        }
        Expr::Function(olang_syntax::ast::FunctionExpr::Cases(arms)) => {
            collect_match_arm_deps(ast, arena, arms, peers, true, edges)
        }
        Expr::Ident(qv) => {
            if let Some(mp) = &qv.module_path {
                record_mod_path_dep(
                    arena,
                    mp,
                    Some(&value_name_key(&qv.name)),
                    peers,
                    guarded,
                    edges,
                );
            }
            Ok(())
        }
        Expr::Apply { func, args } => {
            collect_expr_deps(ast, arena, *func, peers, guarded, edges)?;
            args.iter()
                .try_for_each(|a| collect_expr_deps(ast, arena, a.expr, peers, guarded, edges))
        }
        Expr::Let { bindings, body, .. } => {
            for b in bindings {
                let b_g = guarded || !b.params.is_empty();
                collect_expr_deps(ast, arena, b.expr, peers, b_g, edges)?;
            }
            collect_expr_deps(ast, arena, *body, peers, guarded, edges)
        }
        Expr::LetOp {
            first, ands, body, ..
        } => collect_let_op_deps(ast, arena, (first, ands, *body), peers, guarded, edges),
        Expr::LetLocalItem { item, body } => {
            collect_local_item_deps(ast, arena, item, peers, guarded, edges)?;
            collect_expr_deps(ast, arena, *body, peers, guarded, edges)
        }
        Expr::Sequence { first, second }
        | Expr::SetField {
            base: first,
            value: second,
            ..
        }
        | Expr::While {
            cond: first,
            body: second,
        } => {
            collect_expr_deps(ast, arena, *first, peers, guarded, edges)?;
            collect_expr_deps(ast, arena, *second, peers, guarded, edges)
        }
        Expr::IfThenElse {
            cond,
            then_br,
            else_br,
        } => {
            collect_expr_deps(ast, arena, *cond, peers, guarded, edges)?;
            collect_expr_deps(ast, arena, *then_br, peers, guarded, edges)?;
            else_br.map_or(Ok(()), |eb| {
                collect_expr_deps(ast, arena, eb, peers, guarded, edges)
            })
        }
        Expr::Match { .. }
        | Expr::Try { .. }
        | Expr::Tuple(_)
        | Expr::Construct { .. }
        | Expr::PolyVariant { .. }
        | Expr::Field { .. }
        | Expr::AtomicLoc { .. }
        | Expr::Constraint { .. }
        | Expr::Coerce { .. }
        | Expr::SendMethod { .. }
        | Expr::SetInstVar { .. }
        | Expr::Assert(_)
        | Expr::Attributed { .. }
        | Expr::Record { .. }
        | Expr::Index { .. }
        | Expr::Array { .. }
        | Expr::For { .. }
        | Expr::CloneObject(_)
        | Expr::ImmediateObject(_)
        | Expr::PackModule { .. }
        | Expr::Constant(_)
        | Expr::NewInstance(_)
        | Expr::Extension { .. } => {
            collect_aggregate_expr_deps(ast, arena, kind, peers, guarded, edges)
        }
    }
}

/// Collects `module rec` peer references inside pattern-matching, data-structure, loop, and OO expressions.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `arena` - Elaborated [`TypeArena`].
/// * `kind` - Surface [`Expr`] node.
/// * `peers` - Peer map.
/// * `guarded` - Whether inside `fun` or `lazy`.
/// * `edges` - Output edge vector.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
fn collect_aggregate_expr_deps(
    ast: &AstArena,
    arena: &TypeArena,
    kind: &Expr,
    peers: &BTreeMap<String, (usize, SigId)>,
    guarded: bool,
    edges: &mut Vec<(usize, InitEdgeKind)>,
) -> OlangResult<()> {
    match kind {
        Expr::Match { scrutinee, arms }
        | Expr::Try {
            body: scrutinee,
            arms,
        } => {
            collect_expr_deps(ast, arena, *scrutinee, peers, guarded, edges)?;
            collect_match_arm_deps(ast, arena, arms, peers, guarded, edges)
        }
        Expr::Tuple(items) => items
            .iter()
            .try_for_each(|(_, e)| collect_expr_deps(ast, arena, *e, peers, guarded, edges)),
        Expr::Construct { ctor, arg } => {
            if let ConstructorHead::Cons(hd, tl) = ctor {
                collect_expr_deps(ast, arena, *hd, peers, guarded, edges)?;
                collect_expr_deps(ast, arena, *tl, peers, guarded, edges)?;
            }
            arg.map_or(Ok(()), |a| {
                collect_expr_deps(ast, arena, a, peers, guarded, edges)
            })
        }
        Expr::PolyVariant { arg: Some(a), .. }
        | Expr::Field { base: a, .. }
        | Expr::AtomicLoc { base: a, .. }
        | Expr::Constraint { expr: a, .. }
        | Expr::Coerce { expr: a, .. }
        | Expr::SendMethod { recv: a, .. }
        | Expr::SetInstVar { value: a, .. }
        | Expr::Assert(a)
        | Expr::Attributed { expr: a, .. } => {
            collect_expr_deps(ast, arena, *a, peers, guarded, edges)
        }
        Expr::Record { base, fields } => {
            if let Some(b) = base {
                collect_expr_deps(ast, arena, *b, peers, guarded, edges)?;
            }
            fields
                .iter()
                .filter_map(|rf| rf.value)
                .try_for_each(|v| collect_expr_deps(ast, arena, v, peers, guarded, edges))
        }
        Expr::Index {
            base,
            indices,
            assign,
            ..
        } => {
            collect_expr_deps(ast, arena, *base, peers, guarded, edges)?;
            for &i in indices {
                collect_expr_deps(ast, arena, i, peers, guarded, edges)?;
            }
            assign.map_or(Ok(()), |a| {
                collect_expr_deps(ast, arena, a, peers, guarded, edges)
            })
        }
        Expr::Array { elems, .. } => elems
            .iter()
            .try_for_each(|e| collect_expr_deps(ast, arena, *e, peers, guarded, edges)),
        Expr::For {
            start,
            finish,
            body,
            ..
        } => {
            collect_expr_deps(ast, arena, *start, peers, guarded, edges)?;
            collect_expr_deps(ast, arena, *finish, peers, guarded, edges)?;
            collect_expr_deps(ast, arena, *body, peers, guarded, edges)
        }
        Expr::CloneObject(updates) => updates
            .iter()
            .try_for_each(|(_, ue)| collect_expr_deps(ast, arena, *ue, peers, guarded, edges)),
        Expr::ImmediateObject(obody) => {
            collect_immediate_obj_deps(ast, arena, obody, peers, guarded, edges)
        }
        Expr::PackModule { expr, .. } => {
            collect_mod_expr_deps(ast, arena, *expr, peers, guarded, edges)
        }
        Expr::Constant(_)
        | Expr::PolyVariant { arg: None, .. }
        | Expr::NewInstance(_)
        | Expr::Extension { .. }
        | Expr::Function(_)
        | Expr::Lazy(_)
        | Expr::Ident(_)
        | Expr::Apply { .. }
        | Expr::Let { .. }
        | Expr::LetOp { .. }
        | Expr::LetLocalItem { .. }
        | Expr::Sequence { .. }
        | Expr::SetField { .. }
        | Expr::While { .. }
        | Expr::IfThenElse { .. } => Ok(()),
    }
}

/// Collects `module rec` peer references inside a `let* ... and+ ... in ...` expression.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `arena` - Elaborated [`TypeArena`].
/// * `let_op` - `(first, ands, body)` components of `Expr::LetOp`.
/// * `peers` - Peer map.
/// * `guarded` - Whether guarded.
/// * `edges` - Output edge vector.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn collect_let_op_deps(
    ast: &AstArena,
    arena: &TypeArena,
    let_op: (
        &olang_syntax::ast::LetOpBinding,
        &[(String, olang_syntax::ast::LetOpBinding)],
        olang_types::compiler::ExprId,
    ),
    peers: &BTreeMap<String, (usize, SigId)>,
    guarded: bool,
    edges: &mut Vec<(usize, InitEdgeKind)>,
) -> OlangResult<()> {
    let (first, ands, body) = let_op;
    let f_g = guarded || !first.params.is_empty();
    collect_expr_deps(ast, arena, first.expr, peers, f_g, edges)?;
    for (_, ab) in ands {
        let a_g = guarded || !ab.params.is_empty();
        collect_expr_deps(ast, arena, ab.expr, peers, a_g, edges)?;
    }
    collect_expr_deps(ast, arena, body, peers, guarded, edges)
}

/// Collects `module rec` peer references inside match/try/cases arms.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `arena` - Elaborated [`TypeArena`].
/// * `arms` - Match arms.
/// * `peers` - Peer map.
/// * `guarded` - Whether guarded.
/// * `edges` - Output edge vector.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn collect_match_arm_deps(
    ast: &AstArena,
    arena: &TypeArena,
    arms: &[olang_syntax::ast::MatchArm],
    peers: &BTreeMap<String, (usize, SigId)>,
    guarded: bool,
    edges: &mut Vec<(usize, InitEdgeKind)>,
) -> OlangResult<()> {
    for arm in arms {
        if let Some(g) = arm.guard {
            collect_expr_deps(ast, arena, g, peers, guarded, edges)?;
        }
        if let olang_syntax::ast::MatchRhs::Expr(e) = arm.rhs {
            collect_expr_deps(ast, arena, e, peers, guarded, edges)?;
        }
    }
    Ok(())
}

/// Collects `module rec` peer references inside a local `let module` / `let open` item.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `arena` - Elaborated [`TypeArena`].
/// * `item` - [`LocalDeclItem`].
/// * `peers` - Peer map.
/// * `guarded` - Whether guarded.
/// * `edges` - Output edge vector.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn collect_local_item_deps(
    ast: &AstArena,
    arena: &TypeArena,
    item: &LocalDeclItem,
    peers: &BTreeMap<String, (usize, SigId)>,
    guarded: bool,
    edges: &mut Vec<(usize, InitEdgeKind)>,
) -> OlangResult<()> {
    match item {
        LocalDeclItem::Module(mb) => collect_mod_expr_deps(
            ast,
            arena,
            mb.expr,
            peers,
            guarded || !mb.params.is_empty(),
            edges,
        ),
        LocalDeclItem::Open { expr, .. } => {
            collect_mod_expr_deps(ast, arena, *expr, peers, guarded, edges)
        }
        LocalDeclItem::Type { .. }
        | LocalDeclItem::ModuleType { .. }
        | LocalDeclItem::Class(_)
        | LocalDeclItem::ClassType(_)
        | LocalDeclItem::Exception(_) => Ok(()),
    }
}

/// Collects `module rec` peer references inside an immediate `object ... end` expression.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `arena` - Elaborated [`TypeArena`].
/// * `obody` - [`olang_syntax::ast::ObjectBody`].
/// * `peers` - Peer map.
/// * `guarded` - Whether guarded.
/// * `edges` - Output edge vector.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn collect_immediate_obj_deps(
    ast: &AstArena,
    arena: &TypeArena,
    obody: &olang_syntax::ast::ObjectBody,
    peers: &BTreeMap<String, (usize, SigId)>,
    guarded: bool,
    edges: &mut Vec<(usize, InitEdgeKind)>,
) -> OlangResult<()> {
    for f in &obody.fields {
        match f {
            ClassField::Val { init: Some(e), .. } | ClassField::Initializer(e) => {
                collect_expr_deps(ast, arena, *e, peers, guarded, edges)?;
            }
            ClassField::Method { body: Some(e), .. } => {
                collect_expr_deps(ast, arena, *e, peers, true, edges)?;
            }
            ClassField::Inherit { .. }
            | ClassField::Val { init: None, .. }
            | ClassField::Method { body: None, .. }
            | ClassField::Constraint(..) => {}
        }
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
    dest.item_spans.extend(inc.item_spans.clone());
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
