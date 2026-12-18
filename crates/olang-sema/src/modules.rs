// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Module calculus, applicative & generative functors, and `module rec` safety.
//!
//! Implements structures (`struct ... end`), signatures (`sig ... end`), signature ascription with
//! runtime slot-thinning [`ModuleCoercion`] witnesses, `include`, `open`, `with type/module =`
//! sharing, `with type/module :=` destructive substitution, `module type of` recovery, applicative
//! vs generative functor applications, Tarjan SCC `module rec` static initialization verification,
//! first-class modules, and OCaml 5.5 module-dependent arrow path substitution.

use std::collections::{BTreeMap, BTreeSet};

use olang_error::{OlangError, OlangResult, warnings::OcamlWarningNumber};
use olang_syntax::ast::{
    AstArena, Attribute, ClassDecl, ClassExpr, ClassField, ConstructorHead, Expr, FuncParam,
    FunctorParam, InjectivityFlag, LocalDeclItem, ModExpr, ModPath, ModType, ModuleBinding,
    PrivateFlag, RecModuleBinding, SigItem, StructItem, Variance, VirtualFlag, WithConstraint,
};
use olang_types::{
    compiler::{ClassExprId, ModExprId, ModTypeId, SigItemId, StampId, StructItemId, TypeLevel},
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
        TypeScheme, UnboxedFlag, builtin_stamps,
    },
    unify::{UnifyMode, UnifySite, generalize, span_to_site, unify},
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
    let mut span_bounds: Option<(SourceSpan, SourceSpan)> = None;
    for &item_id in items {
        let item_span = check_single_struct_item(tc, item_id, &mut body)?;
        match &mut span_bounds {
            Some((_, last_s)) => *last_s = item_span,
            None => span_bounds = Some((item_span, item_span)),
        }
    }
    tc.emit_unused_opens_in_top_scope()?;
    record_scope_snapshot_for_body(tc, span_bounds, &body);
    Ok(body)
}

/// Captures a [`crate::types::LexicalScopeSnapshot`] covering `span_bounds` into `tc.scope_snapshots`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `span_bounds` - Optional `(first_item_span, last_item_span)` of the structure block.
/// * `body` - Elaborated [`ModuleSigBody`].
fn record_scope_snapshot_for_body(
    tc: &mut TypeChecker<'_>,
    span_bounds: Option<(SourceSpan, SourceSpan)>,
    body: &ModuleSigBody,
) {
    let Some((first_s, last_s)) = span_bounds else {
        return;
    };
    let span = SourceSpan::from_ordered(
        first_s.start(),
        last_s.end().get().saturating_sub(first_s.start().get()),
    );
    let mut values = BTreeMap::new();
    for (k, v) in &body.values {
        values.insert(k.clone(), tc.arena.format_scheme(&v.scheme));
    }
    let modules: Vec<String> = body.modules.keys().cloned().collect();
    tc.scope_snapshots.push(crate::types::LexicalScopeSnapshot {
        span,
        values,
        modules,
    });
}

/// Checks a `let [rec] ...` structure item and exports each bound value into `body`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `rec_flag` - Recursive binding flag.
/// * `bindings` - Surface `let` binding slice.
/// * `span` - Enclosing structure item [`SourceSpan`].
/// * `body` - Mutable [`ModuleSigBody`] accumulator.
///
/// # Errors
/// Returns [`OlangError`] on binding type errors or escaping local types.
fn export_struct_values(
    tc: &mut TypeChecker<'_>,
    rec_flag: olang_syntax::ast::RecFlag,
    bindings: &[olang_syntax::ast::LetBinding],
    span: SourceSpan,
    body: &mut ModuleSigBody,
) -> OlangResult<()> {
    let pat_depth = tc.scope_depth.saturating_add(1);
    let (evaluated, sym_records) = tc.check_let_bindings_detailed(rec_flag, bindings)?;
    for (idx, (name, scheme)) in evaluated.into_iter().enumerate() {
        check_no_scope_escape(tc.arena, scheme.body, pat_depth, tc.source_map, span)?;
        let sym_opt = sym_records.get(idx).map(|r| r.sym);
        let item_span = sym_records.get(idx).map_or(span, |r| r.span);
        body.item_spans.insert((2, name.clone()), item_span);
        record_item_alerts_and_docs_from_env(tc, Namespace::Value, &name, body);
        body.values.insert(
            name.clone(),
            SigValueEntry {
                scheme,
                symbol_id: sym_opt,
            },
        );
        body.ordered_items.push(SigOrderedItem::Value(name.clone()));
        body.dynamic_slots.push(DynamicSlot::Value(name));
    }
    Ok(())
}

/// Registers an `external` declaration and exports its metadata and value slot into `body`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `ext` - Surface `external` declaration.
/// * `retain_symbol` - `true` in `.ml` structures to link the lexical `DEF` symbol, `false` in signatures.
/// * `body` - Mutable [`ModuleSigBody`] accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid external type annotations or arity.
fn export_external_item(
    tc: &mut TypeChecker<'_>,
    ext: &olang_syntax::ast::ExternalDecl,
    retain_symbol: bool,
    body: &mut ModuleSigBody,
) -> OlangResult<()> {
    let ext_meta = tc.extract_external_meta(ext)?;
    let (name, scheme) = tc.register_external_decl(ext)?;
    let sym_opt = if retain_symbol {
        tc.env
            .top_mut()
            .values
            .get(&name)
            .and_then(|ev| ev.symbol_id)
    } else {
        None
    };
    body.item_spans.insert((2, name.clone()), ext.span);
    body.external_decls.insert(name.clone(), ext_meta);
    record_item_alerts_and_docs_from_env(tc, Namespace::Value, &name, body);
    body.values.insert(
        name.clone(),
        SigValueEntry {
            scheme,
            symbol_id: sym_opt,
        },
    );
    body.ordered_items.push(SigOrderedItem::Value(name.clone()));
    body.dynamic_slots.push(DynamicSlot::Value(name));
    Ok(())
}

/// Registers a `type ...` declaration group and exports types, constructors, labels, and alerts into `body`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `rec_flag` - Recursive type group flag.
/// * `decls` - Surface type declaration slice.
/// * `body` - Mutable [`ModuleSigBody`] accumulator.
///
/// # Errors
/// Returns [`OlangError`] on cyclic abbreviations, variance/injectivity errors, or invalid types.
fn register_and_export_type_item(
    tc: &mut TypeChecker<'_>,
    rec_flag: olang_syntax::ast::RecFlag,
    decls: &[olang_syntax::ast::TypeDecl],
    body: &mut ModuleSigBody,
) -> OlangResult<()> {
    let infos = tc.register_type_decls(rec_flag, decls, None)?;
    for (d, info) in decls.iter().zip(infos.iter()) {
        body.item_spans
            .insert((1, info.display_name.clone()), d.span);
        record_item_alerts_and_docs_from_env(tc, Namespace::Type, &info.display_name, body);
    }
    export_type_decls_to_body(&infos, body);
    for info in &infos {
        match &info.kind {
            SemTypeKind::Variant(ctors) => {
                for c in ctors {
                    record_item_alerts_and_docs_from_env(tc, Namespace::Constructor, &c.name, body);
                }
            }
            SemTypeKind::Record(fields) => {
                for f in fields {
                    record_item_alerts_and_docs_from_env(tc, Namespace::Label, &f.name, body);
                }
            }
            SemTypeKind::Abstract
            | SemTypeKind::Alias(_)
            | SemTypeKind::Open
            | SemTypeKind::External(_) => {}
        }
    }
    Ok(())
}

/// Registers a `type t += ...` extension and exports its extension constructors into `body`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `ext` - Surface extensible variant extension declaration.
/// * `body` - Mutable [`ModuleSigBody`] accumulator.
///
/// # Errors
/// Returns [`OlangError`] if the target type is not extensible or constructor types are invalid.
fn register_and_export_type_ext_item(
    tc: &mut TypeChecker<'_>,
    ext: &olang_syntax::ast::TypeExtension,
    body: &mut ModuleSigBody,
) -> OlangResult<()> {
    let ext_alerts = tc.collect_item_alerts_and_docs(&ext.attrs, None, ext.span);
    for c in tc.register_type_extension(ext)? {
        body.item_spans.insert((3, c.name.clone()), ext.span);
        if !ext_alerts.is_empty() {
            body.item_alerts
                .insert((3, c.name.clone()), ext_alerts.clone());
            tc.env
                .insert_alerts(Namespace::Constructor, c.name.clone(), ext_alerts.clone());
        }
        record_item_alerts_and_docs_from_env(tc, Namespace::Constructor, &c.name, body);
        body.ext_ctors.push(c.clone());
        body.record_ctor(c);
    }
    Ok(())
}

/// Registers an `exception E ...` declaration and exports its constructor and dynamic slot into `body`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `exn` - Surface exception declaration.
/// * `body` - Mutable [`ModuleSigBody`] accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid exception payload types or rebinding target.
fn register_and_export_exception_item(
    tc: &mut TypeChecker<'_>,
    exn: &olang_syntax::ast::ExceptionDecl,
    body: &mut ModuleSigBody,
) -> OlangResult<()> {
    let c = tc.register_exception_decl(exn)?;
    body.item_spans.insert((3, c.name.clone()), exn.span);
    record_item_alerts_and_docs_from_env(tc, Namespace::Constructor, &c.name, body);
    body.ordered_items
        .push(SigOrderedItem::Exception(c.name.clone()));
    body.dynamic_slots
        .push(DynamicSlot::Exception(c.name.clone()));
    body.record_ctor(c);
    Ok(())
}

/// Checks `class type` (or signature `class`) declarations and exports them into `body`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `decls` - Surface class-type declaration slice.
/// * `as_class` - `true` for signature `class ... : ct` items, `false` for `class type ... = ct`.
/// * `body` - Mutable [`ModuleSigBody`] accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid class signature references or variance violations.
fn export_class_type_items(
    tc: &mut TypeChecker<'_>,
    decls: &[olang_syntax::ast::ClassTypeDecl],
    as_class: bool,
    body: &mut ModuleSigBody,
) -> OlangResult<()> {
    for (decl, info) in decls
        .iter()
        .zip(check_class_type_decls(tc, decls, as_class)?)
    {
        if as_class {
            body.item_spans.insert((6, info.name.clone()), decl.span);
            body.ordered_items
                .push(SigOrderedItem::Class(info.name.clone()));
            body.dynamic_slots
                .push(DynamicSlot::Class(info.name.clone()));
            body.classes.insert(info.name.clone(), info);
        } else {
            body.item_spans.insert((7, info.name.clone()), decl.span);
            body.ordered_items
                .push(SigOrderedItem::ClassType(info.name.clone()));
            body.class_types.insert(info.name.clone(), info);
        }
    }
    Ok(())
}

/// Extracts the primary declaration name of a [`StructItem`] for outer `(** ... *)` docstring attachment.
///
/// # Arguments
/// * `item` - Surface [`StructItem`].
///
/// # Returns
/// Optional primary identifier string.
fn struct_item_primary_name(item: &StructItem) -> Option<&str> {
    match item {
        StructItem::Module(mb) => mb
            .name
            .as_ref()
            .map(olang_types::compiler::UpperIdent::as_str),
        StructItem::RecModule(list) => list.first().map(|mb| mb.name.as_str()),
        StructItem::Type { decls, .. } => decls.first().map(|d| d.name.as_str()),
        StructItem::Exception(exn) => Some(exn.name.as_str()),
        StructItem::Class(cs) => cs.first().map(|c| c.name.as_str()),
        StructItem::ClassType(cts) => cts.first().map(|c| c.name.as_str()),
        StructItem::ModuleType { .. }
        | StructItem::Eval(_)
        | StructItem::Value { .. }
        | StructItem::External(_)
        | StructItem::TypeExt(_)
        | StructItem::Open { .. }
        | StructItem::Include(_)
        | StructItem::FloatingAttr(_)
        | StructItem::Extension { .. } => None,
    }
}

/// Checks one [`StructItemId`] and appends exported components into `body`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `item_id` - Surface [`StructItemId`].
/// * `body` - Mutable [`ModuleSigBody`] accumulator.
///
/// # Returns
/// [`SourceSpan`] of the checked item.
///
/// # Errors
/// Returns [`OlangError`] on item errors.
fn check_single_struct_item(
    tc: &mut TypeChecker<'_>,
    item_id: StructItemId,
    body: &mut ModuleSigBody,
) -> OlangResult<SourceSpan> {
    let node = tc.ast.get(item_id)?.clone();
    let item_span = node.span;
    if !node.attrs.is_empty() && !matches!(node.kind, StructItem::ModuleType { .. }) {
        let primary = struct_item_primary_name(&node.kind);
        let _ = tc.collect_item_alerts_and_docs(&node.attrs, primary, node.span);
    }
    match node.kind {
        StructItem::Eval(expr_id) => {
            let _ = tc.check_expr(expr_id, None)?;
        }
        StructItem::Value { rec_flag, bindings } => {
            export_struct_values(tc, rec_flag, &bindings, node.span, body)?;
        }
        StructItem::External(ext) => export_external_item(tc, &ext, true, body)?,
        StructItem::Type { rec_flag, decls } => {
            register_and_export_type_item(tc, rec_flag, &decls, body)?;
        }
        StructItem::TypeExt(ext) => register_and_export_type_ext_item(tc, &ext, body)?,
        StructItem::Exception(exn) => register_and_export_exception_item(tc, &exn, body)?,
        StructItem::Module(mb) => export_struct_module(tc, &mb, body)?,
        StructItem::RecModule(rec_list) => export_struct_rec_modules(tc, &rec_list, body)?,
        StructItem::ModuleType { name, sig_ty } => {
            let alerts = tc.collect_item_alerts_and_docs(
                &node.attrs,
                Some(mod_type_name_str(&name)),
                node.span,
            );
            export_struct_mod_type(tc, &name, sig_ty, node.span, body)?;
            if !alerts.is_empty() {
                let key = mod_type_name_str(&name).to_owned();
                body.item_alerts.insert((5, key.clone()), alerts.clone());
                tc.env.insert_alerts(Namespace::ModuleType, key, alerts);
            }
        }
        StructItem::Open {
            override_flag,
            expr,
        } => {
            let (_, sig_id, mod_disp) = check_mod_expr(tc, expr)?;
            if let SemSig::Structure(sbody) = tc.arena.get_sig(sig_id)?.clone() {
                tc.open_sig_body_with_warnings(&sbody, &mod_disp, override_flag, node.span)?;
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
        StructItem::ClassType(ctdecls) => export_class_type_items(tc, &ctdecls, false, body)?,
        StructItem::FloatingAttr(attr) => apply_floating_warning_attr(tc, &attr, body)?,
        StructItem::Extension { name, payload } => {
            tc.check_item_extension(name.as_str(), &payload, node.span)?;
        }
    }
    Ok(item_span)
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
                    body.record_ctor(c.clone());
                }
            }
            SemTypeKind::Record(fields) => {
                for f in fields {
                    body.record_field(f.clone());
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
    if tc.alias_deps == crate::SemaAliasDepsMode::NoAliasDeps
        && mb.params.is_empty()
        && mb.sig_ty.is_none()
        && let Some(uname) = &mb.name
        && let ModExpr::Path(ModPath::Ident(target)) = &tc.ast.get(mb.expr)?.kind
        && !tc.env.has_local_user_module(target.as_str())
    {
        let mname = uname.as_str().to_owned();
        let target_s = target.as_str().to_owned();
        let alerts = tc.collect_item_alerts_and_docs(&mb.attrs, Some(&mname), mb.span);
        if !alerts.is_empty() {
            body.item_alerts.insert((4, mname.clone()), alerts.clone());
            tc.env
                .insert_alerts(Namespace::Module, mname.clone(), alerts);
        }
        record_item_alerts_and_docs_from_env(tc, Namespace::Module, &mname, body);
        let mstamp = tc.arena.fresh_stamp();
        let placeholder = tc.arena.alloc_sig(SemSig::Structure(Box::default()));
        if mname != target_s {
            tc.env
                .top_mut()
                .module_aliases
                .insert(mname.clone(), target_s.clone());
        }
        body.item_spans.insert((4, mname.clone()), mb.span);
        body.modules.insert(
            mname.clone(),
            SigModuleEntry {
                stamp: mstamp,
                sig_id: placeholder,
            },
        );
        body.module_aliases.insert(mname.clone(), target_s.clone());
        body.ordered_items
            .push(SigOrderedItem::ModuleAlias(mname, target_s));
        return Ok(());
    }
    if let Some((mname, mstamp, msig)) = check_module_binding(tc, mb)? {
        let alerts = tc.collect_item_alerts_and_docs(&mb.attrs, Some(&mname), mb.span);
        if !alerts.is_empty() {
            body.item_alerts.insert((4, mname.clone()), alerts.clone());
            tc.env
                .insert_alerts(Namespace::Module, mname.clone(), alerts);
        }
        record_item_alerts_and_docs_from_env(tc, Namespace::Module, &mname, body);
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
    let res = (|| -> OlangResult<()> {
        check_sig_items_in_current_scope(tc, items, &mut body)?;
        tc.emit_unused_opens_in_top_scope()
    })();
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
    if !node.attrs.is_empty()
        && !matches!(
            node.kind,
            SigItem::Value { .. } | SigItem::Module { .. } | SigItem::ModuleType { .. }
        )
    {
        let _ = tc.collect_item_alerts_and_docs(&node.attrs, None, node.span);
    }
    match node.kind {
        SigItem::Value { name, ty } => {
            let key = value_name_key(&name);
            let alerts = tc.collect_item_alerts_and_docs(&node.attrs, Some(&key), node.span);
            export_sig_value(tc, &name, ty, node.span, body)?;
            if !alerts.is_empty() {
                body.item_alerts.insert((2, key.clone()), alerts.clone());
                tc.env.insert_alerts(Namespace::Value, key.clone(), alerts);
            }
            record_item_alerts_and_docs_from_env(tc, Namespace::Value, &key, body);
        }
        SigItem::External(ext) => export_external_item(tc, &ext, false, body)?,
        SigItem::Type { rec_flag, decls } => {
            register_and_export_type_item(tc, rec_flag, &decls, body)?;
        }
        SigItem::TypeExt(ext) => register_and_export_type_ext_item(tc, &ext, body)?,
        SigItem::Exception(exn) => register_and_export_exception_item(tc, &exn, body)?,
        SigItem::Module {
            name,
            params,
            sig_ty,
        } => {
            let m_alerts = tc.collect_item_alerts_and_docs(
                &node.attrs,
                name.as_ref().map(olang_types::compiler::UpperIdent::as_str),
                node.span,
            );
            export_sig_module(tc, name.as_ref(), &params, sig_ty, node.span, body)?;
            if let Some(uname) = &name
                && !m_alerts.is_empty()
            {
                body.item_alerts
                    .insert((4, uname.as_str().to_owned()), m_alerts.clone());
                tc.env
                    .insert_alerts(Namespace::Module, uname.as_str(), m_alerts);
            }
        }
        SigItem::RecModule(specs) => check_sig_rec_modules(tc, &specs, body)?,
        SigItem::ModuleType { name, sig_ty } => {
            let mt_alerts = tc.collect_item_alerts_and_docs(
                &node.attrs,
                Some(mod_type_name_str(&name)),
                node.span,
            );
            export_sig_mod_type(tc, &name, sig_ty, node.span, body)?;
            if !mt_alerts.is_empty() {
                let key = mod_type_name_str(&name).to_owned();
                body.item_alerts.insert((5, key.clone()), mt_alerts.clone());
                tc.env.insert_alerts(Namespace::ModuleType, key, mt_alerts);
            }
        }
        SigItem::Open {
            override_flag,
            path,
        } => {
            let (_, sig_id, mod_disp) =
                tc.env
                    .resolve_mod_path(tc.arena, &path, tc.source_map, node.span, tc.symbols)?;
            if let SemSig::Structure(sbody) = tc.arena.get_sig(sig_id)?.clone() {
                tc.open_sig_body_with_warnings(&sbody, &mod_disp, override_flag, node.span)?;
            }
        }
        SigItem::Include(mt_id) => {
            let sid = check_mod_type(tc, mt_id)?;
            if let SemSig::Structure(inc_body) = tc.arena.get_sig(sid)?.clone() {
                tc.env.open_sig_body(&inc_body);
                splice_sig_body(body, &inc_body);
            }
        }
        SigItem::Class(cdecls) => export_class_type_items(tc, &cdecls, true, body)?,
        SigItem::ClassType(ctdecls) => export_class_type_items(tc, &ctdecls, false, body)?,
        SigItem::FloatingAttr(attr) => apply_floating_warning_attr(tc, &attr, body)?,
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
    if tc.alias_deps == crate::SemaAliasDepsMode::NoAliasDeps
        && params.is_empty()
        && let Some(uname) = name
        && let ModType::Alias(ModPath::Ident(target)) = &tc.ast.get(sig_ty)?.kind
        && !tc.env.has_local_user_module(target.as_str())
    {
        let mname = uname.as_str().to_owned();
        let target_s = target.as_str().to_owned();
        let _ = tc.symbols.record_def(
            Namespace::Module,
            &mname,
            Some(tc.source_map.resolve_offset(span.start())),
            None,
        );
        let mstamp = tc.arena.fresh_stamp();
        let placeholder = tc.arena.alloc_sig(SemSig::Structure(Box::default()));
        if mname != target_s {
            tc.env
                .top_mut()
                .module_aliases
                .insert(mname.clone(), target_s.clone());
        }
        body.item_spans.insert((4, mname.clone()), span);
        body.modules.insert(
            mname.clone(),
            SigModuleEntry {
                stamp: mstamp,
                sig_id: placeholder,
            },
        );
        body.module_aliases.insert(mname.clone(), target_s.clone());
        body.ordered_items
            .push(SigOrderedItem::ModuleAlias(mname, target_s));
        return Ok(());
    }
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

/// Copies any active `[@@deprecated]`/`[@@alert]` and latest docstring for `(ns, name)` into `body`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `ns` - Item [`Namespace`].
/// * `name` - Item identifier string.
/// * `body` - Destination [`ModuleSigBody`].
fn record_item_alerts_and_docs_from_env(
    tc: &mut TypeChecker<'_>,
    ns: Namespace,
    name: &str,
    body: &mut ModuleSigBody,
) {
    if let Some(alerts) = tc.env.top_mut().alerts.get(&(ns, name.to_owned())).cloned() {
        body.item_alerts
            .insert((ns.tag_u8(), name.to_owned()), alerts);
    }
    if let Some(doc) = tc
        .docstrings
        .iter()
        .rev()
        .find(|d| d.item_name.as_deref() == Some(name))
    {
        body.item_docs
            .insert((ns.tag_u8(), name.to_owned()), doc.body.clone());
    }
}

/// Applies `[@@@warning "..."]`, `[@@@warnerror "..."]`, `[@@@alert "..."]`, and `[@@@ocaml.text "..."]`
/// floating attributes to `tc` and `body`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `attr` - Surface [`Attribute`].
/// * `body` - Enclosing [`ModuleSigBody`].
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if an explicit warning or alert filter string is syntactically invalid.
fn apply_floating_warning_attr(
    tc: &mut TypeChecker<'_>,
    attr: &Attribute,
    body: &mut ModuleSigBody,
) -> OlangResult<()> {
    let aname = attr.name.as_str();
    if matches!(aname, "warning" | "ocaml.warning" | "w") {
        if let Some(spec) = extract_attr_string_payload(tc.ast, &attr.payload) {
            tc.warning_filters.apply_warning_spec(&spec)?;
        }
    } else if matches!(
        aname,
        "warnerror" | "ocaml.warnerror" | "warn_error" | "ocaml.warn_error"
    ) {
        if let Some(spec) = extract_attr_string_payload(tc.ast, &attr.payload) {
            tc.warning_filters.apply_warn_error_spec(&spec)?;
        }
    } else if matches!(aname, "alert" | "ocaml.alert") {
        if let Some(spec) = extract_attr_string_payload(tc.ast, &attr.payload) {
            tc.alert_filters.apply_alert_spec(&spec)?;
        }
    } else if matches!(aname, "ocaml.text" | "ocaml.doc" | "doc")
        && let Some(doc) = extract_attr_string_payload(tc.ast, &attr.payload)
    {
        body.item_docs.insert((0, String::new()), doc.clone());
        tc.docstrings.push(crate::types::ExtractedDocstring {
            span: attr.span,
            item_name: None,
            body: doc,
        });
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
    for (uname, mt_id) in specs {
        let st = tc.arena.fresh_stamp();
        let sid = prepopulate_rec_sig_type_skeletons(tc, *mt_id, uname.as_str())?;
        tc.env.insert_module(uname.as_str(), st, sid, None);
        placeholders.push((uname.clone(), st, sid));
    }
    for ((uname, mt_id), (_, st, sid)) in specs.iter().zip(placeholders) {
        let actual_sid = check_mod_type(tc, *mt_id)?;
        let rebound_sid = rebind_prepopulated_rec_stamps(tc.arena, sid, actual_sid)?;
        let actual_sem = tc.arena.get_sig(rebound_sid)?.clone();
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

/// Pre-elaborates pass-1 abstract type skeletons for a `module rec` peer signature so mutually
/// recursive peer type references (`A.t` <-> `B.t`) resolve during pass-2 signature elaboration.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `mt_id` - Peer [`ModTypeId`].
/// * `prefix` - Qualified module display prefix (`"A"` or `"A.Sub"`).
///
/// # Returns
/// Placeholder [`SigId`] populated with abstract type skeletons and nested submodule skeletons.
///
/// # Errors
/// Returns [`OlangError`] on invalid AST handles.
fn prepopulate_rec_sig_type_skeletons(
    tc: &mut TypeChecker<'_>,
    mt_id: ModTypeId,
    prefix: &str,
) -> OlangResult<SigId> {
    let mut skel = ModuleSigBody::default();
    if let ModType::Sig(items) = tc.ast.get(mt_id)?.kind.clone() {
        for item_id in items {
            match tc.ast.get(item_id)?.kind.clone() {
                SigItem::Type { decls, .. } => {
                    for d in decls {
                        let stamp = tc.arena.fresh_stamp();
                        let mut param_vars = Vec::with_capacity(d.params.len());
                        for _ in &d.params {
                            let (vid, _) = tc.arena.fresh_var(TypeLevel::ROOT);
                            param_vars.push(vid);
                        }
                        tc.arena.register_type_decl(TypeDeclInfo {
                            stamp,
                            display_name: format!("{prefix}.{}", d.name.as_str()),
                            param_vars,
                            variances: d.params.iter().map(|p| p.variance).collect(),
                            injectivities: d.params.iter().map(|p| p.injectivity).collect(),
                            manifest: None,
                            kind: SemTypeKind::Abstract,
                            private_flag: d.private_flag,
                            unboxed: UnboxedFlag::Boxed,
                            local_scope_depth: None,
                        });
                        skel.types.insert(d.name.as_str().to_owned(), stamp);
                    }
                }
                SigItem::Module {
                    name: Some(sub_name),
                    params,
                    sig_ty,
                } if params.is_empty() => {
                    let sub_prefix = format!("{prefix}.{}", sub_name.as_str());
                    let sub_sid = prepopulate_rec_sig_type_skeletons(tc, sig_ty, &sub_prefix)?;
                    let sub_st = tc.arena.fresh_stamp();
                    skel.modules.insert(
                        sub_name.as_str().to_owned(),
                        SigModuleEntry {
                            stamp: sub_st,
                            sig_id: sub_sid,
                        },
                    );
                }
                SigItem::RecModule(sub_specs) => {
                    for (sub_name, sub_mt) in sub_specs {
                        let sub_prefix = format!("{prefix}.{}", sub_name.as_str());
                        let sub_sid = prepopulate_rec_sig_type_skeletons(tc, sub_mt, &sub_prefix)?;
                        let sub_st = tc.arena.fresh_stamp();
                        skel.modules.insert(
                            sub_name.as_str().to_owned(),
                            SigModuleEntry {
                                stamp: sub_st,
                                sig_id: sub_sid,
                            },
                        );
                    }
                }
                SigItem::Module { .. }
                | SigItem::Value { .. }
                | SigItem::External(_)
                | SigItem::TypeExt(_)
                | SigItem::Exception(_)
                | SigItem::ModuleType { .. }
                | SigItem::Open { .. }
                | SigItem::Include(_)
                | SigItem::Class(_)
                | SigItem::ClassType(_)
                | SigItem::FloatingAttr(_)
                | SigItem::Extension { .. } => {}
            }
        }
    }
    Ok(tc.arena.alloc_sig(SemSig::Structure(Box::new(skel))))
}

/// Rebinds pass-2 elaborated type declarations in `elab_sig` back onto their pass-1 `placeholder_sig`
/// [`StampId`]s so earlier peers referencing `B.t` observe the finalized `TypeDeclInfo`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `placeholder_sig` - Pass-1 skeleton [`SigId`].
/// * `elab_sig` - Pass-2 fully elaborated [`SigId`].
///
/// # Returns
/// Rebound [`SigId`].
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn rebind_prepopulated_rec_stamps(
    arena: &mut TypeArena,
    placeholder_sig: SigId,
    elab_sig: SigId,
) -> OlangResult<SigId> {
    let mut subst = BTreeMap::new();
    let rebound = collect_and_rebind_rec_sig(arena, placeholder_sig, elab_sig, &mut subst)?;
    if subst.is_empty() {
        return Ok(rebound);
    }
    rewrite_sig_stamps(arena, rebound, &subst)
}

/// Recursively aligns elaborated structure and submodule type stamps onto pass-1 skeleton stamps.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `placeholder_sig` - Pass-1 skeleton [`SigId`].
/// * `elab_sig` - Pass-2 elaborated [`SigId`].
/// * `subst` - Accumulated `elab_stamp -> pre_stamp` type replacement map.
///
/// # Returns
/// Structure [`SigId`] with updated stamp map entries.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn collect_and_rebind_rec_sig(
    arena: &mut TypeArena,
    placeholder_sig: SigId,
    elab_sig: SigId,
    subst: &mut BTreeMap<StampId, TypeId>,
) -> OlangResult<SigId> {
    let (SemSig::Structure(pre_body), SemSig::Structure(mut elab_body)) = (
        arena.get_sig(placeholder_sig)?.clone(),
        arena.get_sig(elab_sig)?.clone(),
    ) else {
        return Ok(elab_sig);
    };
    for (tname, elab_st) in elab_body.types.clone() {
        if let Some(&pre_st) = pre_body.types.get(&tname) {
            let _ = arena.get_type_decl(elab_st).cloned().map(|mut decl| {
                let disp = arena
                    .get_type_decl(pre_st)
                    .map_or(&decl.display_name, |d| &d.display_name)
                    .clone();
                retag_decl_owner_stamps(&mut decl, &mut elab_body, elab_st, pre_st, &disp);
                decl.stamp = pre_st;
                decl.display_name.clone_from(&disp);
                arena.register_type_decl(decl);
                elab_body.types.insert(tname.clone(), pre_st);
                for item in &mut elab_body.ordered_items {
                    if let SigOrderedItem::Type(n, st) = item
                        && n == &tname
                    {
                        *st = pre_st;
                    }
                }
                let repl = arena.alloc(Ty::Constr {
                    stamp: pre_st,
                    display_name: disp,
                    args: Vec::new(),
                });
                subst.insert(elab_st, repl);
            });
        }
    }
    for (sub_name, elab_sub) in &mut elab_body.modules {
        if let Some(pre_sub) = pre_body.modules.get(sub_name) {
            elab_sub.sig_id =
                collect_and_rebind_rec_sig(arena, pre_sub.sig_id, elab_sub.sig_id, subst)?;
        }
    }
    Ok(arena.alloc_sig(SemSig::Structure(elab_body)))
}

/// Updates constructor and field `owner_stamp` / `owner_name` references when rebinding `old_st -> new_st`.
///
/// # Arguments
/// * `decl` - Mutable [`TypeDeclInfo`].
/// * `body` - Mutable [`ModuleSigBody`].
/// * `old_st` - Previous [`StampId`].
/// * `new_st` - Replacement [`StampId`].
/// * `disp` - Canonical display name.
fn retag_decl_owner_stamps(
    decl: &mut TypeDeclInfo,
    body: &mut ModuleSigBody,
    old_st: StampId,
    new_st: StampId,
    disp: &str,
) {
    match &mut decl.kind {
        SemTypeKind::Variant(ctors) => {
            for c in ctors {
                c.owner_stamp = new_st;
                disp.clone_into(&mut c.owner_name);
            }
            for bc in body.ctors.values_mut() {
                if bc.owner_stamp == old_st {
                    bc.owner_stamp = new_st;
                    disp.clone_into(&mut bc.owner_name);
                }
            }
            for stack in body.ctor_candidates.values_mut() {
                for bc in stack {
                    if bc.owner_stamp == old_st {
                        bc.owner_stamp = new_st;
                        disp.clone_into(&mut bc.owner_name);
                    }
                }
            }
        }
        SemTypeKind::Record(fields) => {
            for f in fields {
                f.owner_stamp = new_st;
                disp.clone_into(&mut f.owner_name);
            }
            for bf in body.fields.values_mut() {
                if bf.owner_stamp == old_st {
                    bf.owner_stamp = new_st;
                    disp.clone_into(&mut bf.owner_name);
                }
            }
            for stack in body.field_candidates.values_mut() {
                for bf in stack {
                    if bf.owner_stamp == old_st {
                        bf.owner_stamp = new_st;
                        disp.clone_into(&mut bf.owner_name);
                    }
                }
            }
        }
        SemTypeKind::Abstract
        | SemTypeKind::Alias(_)
        | SemTypeKind::Open
        | SemTypeKind::External(_) => {}
    }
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
        let mut param_sym_check = None;
        let sem_param = match first {
            FunctorParam::Unit => SemFunctorParam::Unit,
            FunctorParam::Named { name, sig_ty } => {
                let psid = check_mod_type(tc, *sig_ty)?;
                let pstamp = tc.arena.fresh_stamp();
                let bound_psid = if let Some(uname) = name {
                    let fresh_psid = freshen_functor_param_sig(tc.arena, psid, uname.as_str())?;
                    let psym = tc.symbols.record_def(
                        Namespace::Module,
                        uname.as_str(),
                        Some(tc.source_map.resolve_offset(span.start())),
                        None,
                    );
                    tc.env
                        .insert_module(uname.as_str(), pstamp, fresh_psid, Some(psym));
                    param_sym_check = Some((uname.as_str().to_owned(), psym));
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
        if let Some((pname, psym)) = param_sym_check
            && !tc.symbols.is_referenced(psym)
        {
            tc.emit_warning(
                span,
                OcamlWarningNumber::UNUSED_FUNCTOR_PARAMETER,
                format!("unused functor parameter {pname}."),
            )?;
        }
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
        emit_unexported_struct_unused_warnings(tc, impl_sig, target_sig, span)?;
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
            let res =
                tc.env
                    .resolve_mod_path(tc.arena, &mp, tc.source_map, node.span, tc.symbols)?;
            match &mp {
                ModPath::Ident(u) => {
                    tc.check_and_emit_item_alerts(Namespace::Module, None, u.as_str(), node.span)?;
                }
                ModPath::Dot(parent, sub) => {
                    tc.check_and_emit_item_alerts(
                        Namespace::Module,
                        Some(parent),
                        sub.as_str(),
                        node.span,
                    )?;
                }
                ModPath::Apply(_, _) => {}
            }
            Ok(res)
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
            emit_unexported_struct_unused_warnings(tc, impl_sig, target_sig, node.span)?;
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
        ModExpr::Extension { name, payload } => {
            Err(tc.extension_error(name.as_str(), &payload, node.span))
        }
    }
}

/// Instantiates a generative `functor () -> ...` result signature with fresh stamps.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `f_stamp` - Callee functor [`StampId`].
/// * `f_disp` - Callee functor display name.
/// * `result` - Uninstantiated functor body [`SigId`].
///
/// # Returns
/// Triple `(fresh_app_stamp, gen_sig, formatted_display)`.
///
/// # Errors
/// Returns [`OlangError`] on arena signature substitution errors.
fn instantiate_generative_unit_functor(
    tc: &mut TypeChecker<'_>,
    f_stamp: StampId,
    f_disp: &str,
    result: SigId,
) -> OlangResult<(StampId, SigId, String)> {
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
            display_prefix: f_disp,
            applicative: false,
        },
    )?;
    tc.env.register_module_stamp(fresh_app_stamp, gen_sig);
    Ok((fresh_app_stamp, gen_sig, format!("{f_disp}()")))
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
            instantiate_generative_unit_functor(tc, f_stamp, &f_disp, result)
        }
        (SemFunctorParam::Unit, Some(arg_id)) if matches!(&tc.ast.get(arg_id)?.kind, ModExpr::Struct(items) if items.is_empty()) =>
        {
            tc.emit_warning(
                tc.ast.get(arg_id)?.span,
                OcamlWarningNumber::GENERATIVE_APPLICATION_EXPECTS_UNIT,
                "this generative functor should be applied to '()'; using '(struct end)' is deprecated.",
            )?;
            instantiate_generative_unit_functor(tc, f_stamp, &f_disp, result)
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
            let sid =
                tc.env
                    .resolve_mod_type(tc.arena, &qmt, tc.source_map, node.span, tc.symbols)?;
            tc.check_and_emit_item_alerts(
                Namespace::ModuleType,
                qmt.module_path.as_ref(),
                mod_type_name_str(&qmt.name),
                node.span,
            )?;
            Ok(sid)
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
        ModType::Extension { name, payload } => {
            Err(tc.extension_error(name.as_str(), &payload, node.span))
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
            resolve_and_apply_with_module(tc, body, (path, target), false, stamp_subst, span)
        }
        WithConstraint::ModuleSubst { path, target } => {
            resolve_and_apply_with_module(tc, body, (path, target), true, stamp_subst, span)
        }
        WithConstraint::TypeRebind {
            params,
            path,
            manifest,
            private_flag,
            ..
        } => {
            let prefix = split_optional_with_prefix(path.module_path.as_ref());
            apply_with_type_at_path(
                tc,
                body,
                &prefix,
                (params, path.name.as_str(), *private_flag, *manifest, false),
                stamp_subst,
                span,
            )
        }
        WithConstraint::ModuleTypeEq { path, sig_ty } => {
            let prefix = split_optional_with_prefix(path.module_path.as_ref());
            let target_sig = check_mod_type(tc, *sig_ty)?;
            apply_with_mod_type_at_path(
                tc,
                body,
                &prefix,
                (mod_type_name_str(&path.name), target_sig, false),
                span,
            )
        }
        WithConstraint::ModuleTypeSubst { path, sig_ty } => {
            let prefix = split_optional_with_prefix(path.module_path.as_ref());
            let target_sig = check_mod_type(tc, *sig_ty)?;
            apply_with_mod_type_at_path(
                tc,
                body,
                &prefix,
                (mod_type_name_str(&path.name), target_sig, true),
                span,
            )
        }
    }
}

/// Resolves `target` and applies a `with module path = target` or `:= target` constraint to `body`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `body` - Mutable [`ModuleSigBody`].
/// * `binding` - Pair `(lhs_path, rhs_target)` module paths.
/// * `destructive` - `true` for destructive `:=`, `false` for sharing `=`.
/// * `stamp_subst` - Accumulated `StampId -> TypeId` substitution map.
/// * `span` - Constraint [`SourceSpan`].
///
/// # Errors
/// Returns [`OlangError`] if `target` or `lhs_path` is unbound or incompatible.
fn resolve_and_apply_with_module(
    tc: &mut TypeChecker<'_>,
    body: &mut ModuleSigBody,
    binding: (&ModPath, &ModPath),
    destructive: bool,
    stamp_subst: &mut BTreeMap<StampId, TypeId>,
    span: SourceSpan,
) -> OlangResult<()> {
    let (path, target) = binding;
    let (head, tail) = split_nonempty_with_mod_path(path);
    let (tst, tsig, _) =
        tc.env
            .resolve_mod_path(tc.arena, target, tc.source_map, span, tc.symbols)?;
    apply_with_module_at_path(
        tc,
        body,
        (&head, &tail),
        (tst, tsig, destructive),
        stamp_subst,
        span,
    )
}

/// Applies a `with module type S = MT` or `with module type S := MT` constraint at `prefix`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `body` - Target [`ModuleSigBody`].
/// * `prefix` - Submodule path prefix.
/// * `spec` - `(mt_name, target_sig, destructive)`.
/// * `span` - [`SourceSpan`].
///
/// # Errors
/// Returns [`OlangError::ModuleSignatureMismatch`] on unbound submodule or module type.
fn apply_with_mod_type_at_path(
    tc: &mut TypeChecker<'_>,
    body: &mut ModuleSigBody,
    prefix: &[String],
    spec: (&str, SigId, bool),
    span: SourceSpan,
) -> OlangResult<()> {
    if let Some((head, tail)) = prefix.split_first() {
        let Some(sub_entry) = body.modules.get(head).cloned() else {
            return Err(sig_err(
                tc,
                span,
                head,
                "unbound submodule in 'with module type' path",
            ));
        };
        let SemSig::Structure(mut sub_body) = tc.arena.get_sig(sub_entry.sig_id)?.clone() else {
            return Err(sig_err(
                tc,
                span,
                head,
                "cannot project 'with module type' through functor submodule",
            ));
        };
        apply_with_mod_type_at_path(tc, &mut sub_body, tail, spec, span)?;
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
    let (mt_name, target_sig, destructive) = spec;
    if !body.mod_types.contains_key(mt_name) {
        return Err(sig_err(
            tc,
            span,
            mt_name,
            "unbound module type in 'with module type'",
        ));
    }
    if destructive {
        body.mod_types.remove(mt_name);
        body.ordered_items
            .retain(|it| !matches!(it, SigOrderedItem::ModuleType(n, _) if n == mt_name));
    } else {
        body.mod_types.insert(mt_name.to_owned(), target_sig);
        for it in &mut body.ordered_items {
            if let SigOrderedItem::ModuleType(n, slot) = it
                && n == mt_name
            {
                *slot = Some(target_sig);
            }
        }
    }
    Ok(())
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

/// Diagnostic location context shared by [`TypeChecker`] and pure [`TypeArena`] signature subsumption.
#[derive(Clone, Copy)]
enum SigLocCtx<'a> {
    /// Span-aware [`olang_syntax::source_map::SourceMap`] resolution.
    SourceMap(&'a olang_syntax::source_map::SourceMap),
    /// Pre-resolved [`UnifySite`] (used inside [`unify`] and [`check_subtype`]).
    Site(&'a UnifySite),
}

impl SigLocCtx<'_> {
    /// Resolves `span` into a [`UnifySite`].
    ///
    /// # Arguments
    /// * `span` - Item [`SourceSpan`].
    ///
    /// # Returns
    /// Resolved [`UnifySite`].
    fn site_at(&self, span: SourceSpan) -> UnifySite {
        match self {
            Self::SourceMap(sm) => span_to_site(sm, span),
            Self::Site(site) => (*site).clone(),
        }
    }

    /// Builds an [`OlangError::ModuleSignatureMismatch`] at `span`.
    ///
    /// # Arguments
    /// * `span` - Offending [`SourceSpan`].
    /// * `component` - Mismatched component name.
    /// * `reason` - Detailed mismatch reason.
    ///
    /// # Returns
    /// [`OlangError::ModuleSignatureMismatch`].
    fn err_at(&self, span: SourceSpan, component: &str, reason: &str) -> OlangError {
        let site = self.site_at(span);
        OlangError::ModuleSignatureMismatch {
            file: site.file,
            line: site.line,
            column: site.column,
            component: component.to_owned(),
            reason: reason.to_owned(),
        }
    }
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
    check_arena_sig_subsumption(tc.arena, impl_sig, target_sig, tc.source_map, span)
}

/// Pure [`TypeArena`]-level `impl_sig <: target_sig` signature conformance check resolved via `source_map`.
///
/// Used by functor path applications `F(A).t` in [`crate::resolve`] as well as module expressions.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `impl_sig` - Implementation [`SigId`].
/// * `target_sig` - Expected signature [`SigId`].
/// * `source_map` - [`olang_syntax::source_map::SourceMap`] for diagnostics.
/// * `span` - [`SourceSpan`] for error reporting.
///
/// # Returns
/// [`ModuleCoercion`] witness.
///
/// # Errors
/// Returns [`OlangError::ModuleSignatureMismatch`] on missing or incompatible components.
pub(crate) fn check_arena_sig_subsumption(
    arena: &mut TypeArena,
    impl_sig: SigId,
    target_sig: SigId,
    source_map: &olang_syntax::source_map::SourceMap,
    span: SourceSpan,
) -> OlangResult<ModuleCoercion> {
    let loc = SigLocCtx::SourceMap(source_map);
    check_sig_subsumption_mode(arena, impl_sig, target_sig, span, &loc)
}

/// Pure [`TypeArena`]-level `impl_sig <: target_sig` signature conformance check at a pre-resolved [`UnifySite`].
///
/// Used by [`Ty::ModArrow`] contravariant/equivalence unification and `(module M)` package skolemization.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `impl_sig` - Implementation [`SigId`].
/// * `target_sig` - Expected signature [`SigId`].
/// * `site` - Pre-resolved [`UnifySite`].
///
/// # Returns
/// [`ModuleCoercion`] witness.
///
/// # Errors
/// Returns [`OlangError::ModuleSignatureMismatch`] on missing or incompatible components.
pub(crate) fn check_arena_sig_subsumption_at_site(
    arena: &mut TypeArena,
    impl_sig: SigId,
    target_sig: SigId,
    site: &UnifySite,
) -> OlangResult<ModuleCoercion> {
    let zero_span = SourceSpan::from_ordered(olang_types::span::ByteOffset::new(0), 0);
    let loc = SigLocCtx::Site(site);
    check_sig_subsumption_mode(arena, impl_sig, target_sig, zero_span, &loc)
}

/// Internal signature subsumption worker operating directly on [`TypeArena`].
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `impl_sig` - Implementation [`SigId`].
/// * `target_sig` - Target [`SigId`].
/// * `span` - [`SourceSpan`] for error reporting.
/// * `loc` - [`SigLocCtx`] diagnostic location resolver.
///
/// # Returns
/// [`ModuleCoercion`].
///
/// # Errors
/// Returns [`OlangError::ModuleSignatureMismatch`] on missing or incompatible components.
fn check_sig_subsumption_mode(
    arena: &mut TypeArena,
    impl_sig: SigId,
    target_sig: SigId,
    span: SourceSpan,
    loc: &SigLocCtx<'_>,
) -> OlangResult<ModuleCoercion> {
    let left = arena.get_sig(impl_sig)?.clone();
    let right = arena.get_sig(target_sig)?.clone();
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
                    let _ = check_sig_subsumption_mode(arena, s_targ, s_impl, span, loc)?;
                    let r_impl_aligned = if t_name.is_some() {
                        align_functor_result_param_stamps(arena, r_impl, s_impl, s_targ)?
                    } else {
                        r_impl
                    };
                    return check_sig_subsumption_mode(arena, r_impl_aligned, r_targ, span, loc);
                }
                _ => {
                    return Err(loc.err_at(
                        span,
                        "functor",
                        "functor parameter generativity mismatch",
                    ));
                }
            }
            check_sig_subsumption_mode(arena, r_impl, r_targ, span, loc)
        }
        (SemSig::Structure(ibody), SemSig::Structure(tbody)) => {
            check_structure_subsumption(arena, &ibody, &tbody, span, loc)
        }
        _ => Err(loc.err_at(span, "module", "structure vs functor signature mismatch")),
    }
}

/// Verifies `ibody <: tbody` structure signature conformance and computes [`ModuleCoercion`].
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `ibody` - Implementation [`ModuleSigBody`].
/// * `tbody` - Target [`ModuleSigBody`].
/// * `span` - [`SourceSpan`] for error reporting.
/// * `loc` - [`SigLocCtx`] diagnostic resolver.
///
/// # Returns
/// [`ModuleCoercion`].
///
/// # Errors
/// Returns [`OlangError::ModuleSignatureMismatch`] on missing or incompatible components.
fn check_structure_subsumption(
    arena: &mut TypeArena,
    ibody: &ModuleSigBody,
    tbody: &ModuleSigBody,
    span: SourceSpan,
    loc: &SigLocCtx<'_>,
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
            return Err(loc.err_at(ispan, tname, "missing required type declaration"));
        };
        if let Some(id) = arena.get_type_decl(impl_stamp).cloned() {
            let impl_con = arena.alloc(Ty::Constr {
                stamp: impl_stamp,
                display_name: id.display_name,
                args: Vec::new(),
            });
            type_align.insert(targ_stamp, impl_con);
        }
        aligned_type_pairs.push((tname.as_str(), impl_stamp, targ_stamp, ispan));
    }

    collect_nested_submodule_type_alignments(arena, ibody, tbody, &mut type_align);

    for (tname, impl_stamp, targ_stamp, ispan) in aligned_type_pairs {
        check_type_decl_subsumption(
            arena,
            tname,
            (impl_stamp, targ_stamp),
            &type_align,
            ispan,
            loc,
        )?;
    }

    check_exceptions_and_mod_types_subsumption(arena, ibody, tbody, &type_align, span, loc)?;
    check_classes_subsumption(arena, ibody, tbody, &type_align, span, loc)?;

    for (vname, targ_val) in &tbody.values {
        let ispan = item_sp(2, vname);
        let Some(impl_val) = ibody.values.get(vname) else {
            return Err(loc.err_at(ispan, vname, "missing required value component"));
        };
        check_scheme_instance(
            arena,
            &impl_val.scheme,
            &targ_val.scheme,
            &type_align,
            (vname, ispan),
            loc,
        )?;
    }

    let mut sub_by_name = BTreeMap::new();
    for (mname, targ_mod) in &tbody.modules {
        let ispan = item_sp(4, mname);
        if let Some(targ_alias) = tbody.module_aliases.get(mname) {
            if ibody.module_aliases.get(mname) == Some(targ_alias)
                || ibody.modules.contains_key(mname)
            {
                continue;
            }
            return Err(loc.err_at(ispan, mname, "missing required module alias"));
        }
        let Some(impl_mod) = ibody.modules.get(mname) else {
            return Err(loc.err_at(ispan, mname, "missing required submodule"));
        };
        let is_struct = matches!(arena.get_sig(impl_mod.sig_id), Ok(SemSig::Structure(_)))
            && matches!(arena.get_sig(targ_mod.sig_id), Ok(SemSig::Structure(_)));
        let aligned_targ_sig = rewrite_sig_stamps(arena, targ_mod.sig_id, &type_align)?;
        let sub_c =
            check_sig_subsumption_mode(arena, impl_mod.sig_id, aligned_targ_sig, ispan, loc)?;
        if is_struct {
            sub_by_name.insert(mname.clone(), sub_c);
        }
    }

    Ok(build_structure_coercion(ibody, tbody, &sub_by_name))
}

/// Recursively aligns nested submodule type stamps (`M.Sub.t`) into `type_align` so sibling
/// submodules and enclosing values/types referencing `Sub.t` unify across `.ml` / `.mli` boundaries.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `ibody` - Implementation [`ModuleSigBody`].
/// * `tbody` - Target [`ModuleSigBody`].
/// * `type_align` - Output `target_stamp -> impl_constr_ty` substitution table.
fn collect_nested_submodule_type_alignments(
    arena: &mut TypeArena,
    ibody: &ModuleSigBody,
    tbody: &ModuleSigBody,
    type_align: &mut BTreeMap<StampId, TypeId>,
) {
    for (mname, targ_mod) in &tbody.modules {
        if tbody.module_aliases.contains_key(mname) {
            continue;
        }
        let Some(impl_mod) = ibody.modules.get(mname) else {
            continue;
        };
        let (Ok(SemSig::Structure(sub_i)), Ok(SemSig::Structure(sub_t))) = (
            arena.get_sig(impl_mod.sig_id).cloned(),
            arena.get_sig(targ_mod.sig_id).cloned(),
        ) else {
            continue;
        };
        for (sub_tname, &sub_targ_st) in &sub_t.types {
            if let Some(&sub_impl_st) = sub_i.types.get(sub_tname)
                && let Some(id) = arena.get_type_decl(sub_impl_st).cloned()
            {
                let impl_con = arena.alloc(Ty::Constr {
                    stamp: sub_impl_st,
                    display_name: id.display_name,
                    args: Vec::new(),
                });
                type_align.insert(sub_targ_st, impl_con);
            }
        }
        collect_nested_submodule_type_alignments(arena, &sub_i, &sub_t, type_align);
    }
}

/// Computes runtime dynamic slot remapping ([`ModuleCoercion`]) from `ibody` to `tbody`.
///
/// # Arguments
/// * `ibody` - Implementation [`ModuleSigBody`].
/// * `tbody` - Target [`ModuleSigBody`].
/// * `sub_by_name` - Nested structure coercions keyed by submodule name.
///
/// # Returns
/// Constructed [`ModuleCoercion`].
fn build_structure_coercion(
    ibody: &ModuleSigBody,
    tbody: &ModuleSigBody,
    sub_by_name: &BTreeMap<String, ModuleCoercion>,
) -> ModuleCoercion {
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
    ModuleCoercion {
        exported_to_source_slots: slot_map,
        sub_coercions,
    }
}

/// Verifies arity, variance/injectivity, `private`, manifest, variant constructor, and record field conformance for `tname`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `tname` - Type component name.
/// * `stamps` - `(impl_stamp, targ_stamp)` pair.
/// * `type_align` - Sibling stamp alignment map.
/// * `span` - Item [`SourceSpan`].
/// * `loc` - [`SigLocCtx`] diagnostic resolver.
///
/// # Errors
/// Returns [`OlangError::ModuleSignatureMismatch`] on representation, variance, injectivity, or manifest mismatch.
fn check_type_decl_subsumption(
    arena: &mut TypeArena,
    tname: &str,
    stamps: (StampId, StampId),
    type_align: &BTreeMap<StampId, TypeId>,
    span: SourceSpan,
    loc: &SigLocCtx<'_>,
) -> OlangResult<()> {
    let (impl_stamp, targ_stamp) = stamps;
    let (Some(td), Some(id)) = (
        arena.get_type_decl(targ_stamp).cloned(),
        arena.get_type_decl(impl_stamp).cloned(),
    ) else {
        return Ok(());
    };
    if td.param_vars.len() != id.param_vars.len() {
        return Err(loc.err_at(span, tname, "type constructor arity mismatch"));
    }
    if td.private_flag == PrivateFlag::Public
        && id.private_flag == PrivateFlag::Private
        && !matches!(td.kind, SemTypeKind::Abstract)
    {
        return Err(loc.err_at(
            span,
            tname,
            "private implementation type cannot satisfy public signature specification",
        ));
    }
    if matches!(td.kind, SemTypeKind::Abstract) {
        for (&tv, &iv) in td.variances.iter().zip(id.variances.iter()) {
            if matches!(tv, Variance::Covariant | Variance::Contravariant)
                && iv != tv
                && iv != Variance::Bivariant
            {
                return Err(loc.err_at(span, tname, "type parameter variance mismatch"));
            }
        }
        for (&ti, &ii) in td.injectivities.iter().zip(id.injectivities.iter()) {
            if ti == InjectivityFlag::Injective && ii != InjectivityFlag::Injective {
                return Err(loc.err_at(
                    span,
                    tname,
                    "type parameter injectivity '!' specification not satisfied",
                ));
            }
        }
    }

    let snap = arena.snapshot();
    let res = check_type_body_and_manifest_subsumption(
        arena,
        tname,
        (&id, impl_stamp),
        &td,
        type_align,
        span,
        loc,
    );
    if res.is_err() || !td.param_vars.is_empty() {
        arena.rollback(snap);
    }
    res
}

/// Checks manifest equation and concrete `Variant`/`Record`/`Open` representation conformance under parameter skolems.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `tname` - Type component name.
/// * `impl_pair` - `(&impl_decl, impl_stamp)`.
/// * `td` - Target [`TypeDeclInfo`].
/// * `type_align` - Stamp alignment map.
/// * `span` - Item [`SourceSpan`].
/// * `loc` - [`SigLocCtx`] diagnostic resolver.
///
/// # Errors
/// Returns [`OlangError::ModuleSignatureMismatch`] on manifest, constructor, or field mismatch.
fn check_type_body_and_manifest_subsumption(
    arena: &mut TypeArena,
    tname: &str,
    impl_pair: (&TypeDeclInfo, StampId),
    td: &TypeDeclInfo,
    type_align: &BTreeMap<StampId, TypeId>,
    span: SourceSpan,
    loc: &SigLocCtx<'_>,
) -> OlangResult<()> {
    let (id, impl_stamp) = impl_pair;
    let site = loc.site_at(span);
    let mut subst_i = BTreeMap::new();
    let mut subst_t = BTreeMap::new();
    let mut sk_args = Vec::with_capacity(td.param_vars.len());
    for (&iv, &tv) in id.param_vars.iter().zip(td.param_vars.iter()) {
        let (_, sk_ty) = arena.fresh_skolem("$tparam", u32::MAX, SkolemOrigin::PolyCheck);
        subst_i.insert(iv, sk_ty);
        subst_t.insert(tv, sk_ty);
        sk_args.push(sk_ty);
    }
    if let Some(tman) = td.manifest {
        let raw_impl = if let Some(iman) = id.manifest {
            arena.substitute_vars(iman, &subst_i, &mut BTreeMap::new(), &mut BTreeMap::new())?
        } else {
            arena.alloc(Ty::Constr {
                stamp: impl_stamp,
                display_name: id.display_name.clone(),
                args: sk_args,
            })
        };
        let inst_tman =
            arena.substitute_vars(tman, &subst_t, &mut BTreeMap::new(), &mut BTreeMap::new())?;
        let aligned_tman = replace_stamps_in_ty(arena, inst_tman, type_align)?;
        unify(arena, raw_impl, aligned_tman, UnifyMode::Standard, &site)
            .map_err(|_| loc.err_at(span, tname, "manifest type equation mismatch"))?;
    }
    match (&id.kind, &td.kind) {
        (_, SemTypeKind::Abstract | SemTypeKind::Alias(_))
        | (SemTypeKind::Open, SemTypeKind::Open) => Ok(()),
        (SemTypeKind::External(ia), SemTypeKind::External(ta)) if ia == ta => Ok(()),
        (SemTypeKind::Variant(ics), SemTypeKind::Variant(tcs)) => check_variant_ctors_subsumption(
            arena,
            (tname, span),
            (ics, tcs),
            (&subst_i, &subst_t),
            type_align,
            loc,
        ),
        (SemTypeKind::Record(ifs), SemTypeKind::Record(tfs)) => check_record_fields_subsumption(
            arena,
            (tname, span),
            (ifs, tfs),
            (&subst_i, &subst_t),
            type_align,
            loc,
        ),
        _ => Err(loc.err_at(
            span,
            tname,
            "type representation kind does not match signature specification",
        )),
    }
}

/// Checks variant constructor names, arities, payloads, and GADT return indices between `ics` and `tcs`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `owner_span` - `(tname, span)` pair.
/// * `ctor_slices` - `(&impl_ctors, &targ_ctors)`.
/// * `substs` - `(&impl_param_subst, &targ_param_subst)`.
/// * `type_align` - Stamp alignment map.
/// * `loc` - [`SigLocCtx`] diagnostic resolver.
///
/// # Errors
/// Returns [`OlangError::ModuleSignatureMismatch`] on mismatched constructors.
fn check_variant_ctors_subsumption(
    arena: &mut TypeArena,
    owner_span: (&str, SourceSpan),
    ctor_slices: (&[CtorInfo], &[CtorInfo]),
    substs: (
        &BTreeMap<olang_types::compiler::TypeVarId, TypeId>,
        &BTreeMap<olang_types::compiler::TypeVarId, TypeId>,
    ),
    type_align: &BTreeMap<StampId, TypeId>,
    loc: &SigLocCtx<'_>,
) -> OlangResult<()> {
    let (tname, span) = owner_span;
    let (ics, tcs) = ctor_slices;
    if ics.len() != tcs.len() {
        return Err(loc.err_at(span, tname, "variant constructor count mismatch"));
    }
    for (ic, tc_ctor) in ics.iter().zip(tcs.iter()) {
        if ic.name != tc_ctor.name {
            return Err(loc.err_at(
                span,
                &tc_ctor.name,
                "variant constructor name or order mismatch",
            ));
        }
        check_single_ctor_subsumption(arena, (ic, tc_ctor), substs, type_align, span, loc)?;
    }
    Ok(())
}

/// Checks payload and GADT return compatibility for a single constructor pair `(ic, tc_ctor)`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `ctors` - `(&impl_ctor, &targ_ctor)`.
/// * `substs` - `(&impl_param_subst, &targ_param_subst)`.
/// * `type_align` - Stamp alignment map.
/// * `span` - Item [`SourceSpan`].
/// * `loc` - [`SigLocCtx`] diagnostic resolver.
///
/// # Errors
/// Returns [`OlangError::ModuleSignatureMismatch`] on constructor payload or return mismatch.
fn check_single_ctor_subsumption(
    arena: &mut TypeArena,
    ctors: (&CtorInfo, &CtorInfo),
    substs: (
        &BTreeMap<olang_types::compiler::TypeVarId, TypeId>,
        &BTreeMap<olang_types::compiler::TypeVarId, TypeId>,
    ),
    type_align: &BTreeMap<StampId, TypeId>,
    span: SourceSpan,
    loc: &SigLocCtx<'_>,
) -> OlangResult<()> {
    let (ic, tc_ctor) = ctors;
    let site = loc.site_at(span);
    let (mut si, mut st) = (substs.0.clone(), substs.1.clone());
    if ic.gadt_flag == crate::types::GadtFlag::GeneralizedGadt
        || tc_ctor.gadt_flag == crate::types::GadtFlag::GeneralizedGadt
    {
        for &uv in &ic.universal_vars {
            si.entry(uv)
                .or_insert_with(|| arena.fresh_var(TypeLevel::new(u32::MAX - 1)).1);
        }
        for (_, ev) in &ic.existential_vars {
            si.entry(*ev)
                .or_insert_with(|| arena.fresh_var(TypeLevel::new(u32::MAX - 1)).1);
        }
        for &uv in &tc_ctor.universal_vars {
            st.entry(uv).or_insert_with(|| {
                arena
                    .fresh_skolem("$gadt_sig", u32::MAX, SkolemOrigin::PolyCheck)
                    .1
            });
        }
        for (_, ev) in &tc_ctor.existential_vars {
            st.entry(*ev).or_insert_with(|| {
                arena
                    .fresh_skolem("$gadt_ex", u32::MAX, SkolemOrigin::PolyCheck)
                    .1
            });
        }
    }
    match (&ic.payload, &tc_ctor.payload) {
        (CtorPayload::Nullary, CtorPayload::Nullary) => {}
        (CtorPayload::Tuple(its), CtorPayload::Tuple(tts)) if its.len() == tts.len() => {
            for (&it, &tt) in its.iter().zip(tts.iter()) {
                let i_inst =
                    arena.substitute_vars(it, &si, &mut BTreeMap::new(), &mut BTreeMap::new())?;
                let t_inst =
                    arena.substitute_vars(tt, &st, &mut BTreeMap::new(), &mut BTreeMap::new())?;
                let t_aligned = replace_stamps_in_ty(arena, t_inst, type_align)?;
                unify(arena, i_inst, t_aligned, UnifyMode::Standard, &site).map_err(|_| {
                    loc.err_at(span, &tc_ctor.name, "constructor payload type mismatch")
                })?;
            }
        }
        (CtorPayload::InlineRecord(ifs), CtorPayload::InlineRecord(tfs)) => {
            check_record_fields_subsumption(
                arena,
                (&tc_ctor.name, span),
                (ifs, tfs),
                (&si, &st),
                type_align,
                loc,
            )?;
        }
        _ => {
            return Err(loc.err_at(
                span,
                &tc_ctor.name,
                "constructor payload arity or inline-record mismatch",
            ));
        }
    }
    for (&ira, &tra) in ic.ret_args.iter().zip(tc_ctor.ret_args.iter()) {
        let i_inst = arena.substitute_vars(ira, &si, &mut BTreeMap::new(), &mut BTreeMap::new())?;
        let t_inst = arena.substitute_vars(tra, &st, &mut BTreeMap::new(), &mut BTreeMap::new())?;
        let t_aligned = replace_stamps_in_ty(arena, t_inst, type_align)?;
        unify(arena, i_inst, t_aligned, UnifyMode::Standard, &site)
            .map_err(|_| loc.err_at(span, &tc_ctor.name, "GADT return type mismatch"))?;
    }
    Ok(())
}

/// Checks record field names, order, mutability, `[@atomic]`, and field types between `ifs` and `tfs`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `owner_span` - `(owner_name, span)`.
/// * `field_slices` - `(&impl_fields, &targ_fields)`.
/// * `substs` - `(&impl_param_subst, &targ_param_subst)`.
/// * `type_align` - Stamp alignment map.
/// * `loc` - [`SigLocCtx`] diagnostic resolver.
///
/// # Errors
/// Returns [`OlangError::ModuleSignatureMismatch`] on field name, mutability, `[@atomic]`, or type mismatch.
fn check_record_fields_subsumption(
    arena: &mut TypeArena,
    owner_span: (&str, SourceSpan),
    field_slices: (&[FieldInfo], &[FieldInfo]),
    substs: (
        &BTreeMap<olang_types::compiler::TypeVarId, TypeId>,
        &BTreeMap<olang_types::compiler::TypeVarId, TypeId>,
    ),
    type_align: &BTreeMap<StampId, TypeId>,
    loc: &SigLocCtx<'_>,
) -> OlangResult<()> {
    let (owner, span) = owner_span;
    let (ifs, tfs) = field_slices;
    if ifs.len() != tfs.len() {
        return Err(loc.err_at(span, owner, "record field count mismatch"));
    }
    let site = loc.site_at(span);
    for (ifld, tfld) in ifs.iter().zip(tfs.iter()) {
        if ifld.name != tfld.name {
            return Err(loc.err_at(span, &tfld.name, "record field name or order mismatch"));
        }
        if ifld.mutability != tfld.mutability || ifld.atomic != tfld.atomic {
            return Err(loc.err_at(
                span,
                &tfld.name,
                "record field mutability or [@atomic] mismatch",
            ));
        }
        let i_inst = arena.substitute_vars(
            ifld.field_ty,
            substs.0,
            &mut BTreeMap::new(),
            &mut BTreeMap::new(),
        )?;
        let t_inst = arena.substitute_vars(
            tfld.field_ty,
            substs.1,
            &mut BTreeMap::new(),
            &mut BTreeMap::new(),
        )?;
        let t_aligned = replace_stamps_in_ty(arena, t_inst, type_align)?;
        unify(arena, i_inst, t_aligned, UnifyMode::Standard, &site)
            .map_err(|_| loc.err_at(span, &tfld.name, "record field type mismatch"))?;
    }
    Ok(())
}

/// Verifies `exception` declarations and `module type` specifications in `tbody` against `ibody`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `ibody` - Implementation [`ModuleSigBody`].
/// * `tbody` - Target [`ModuleSigBody`].
/// * `type_align` - Stamp alignment map.
/// * `span` - Fallback [`SourceSpan`].
/// * `loc` - [`SigLocCtx`] diagnostic resolver.
///
/// # Errors
/// Returns [`OlangError::ModuleSignatureMismatch`] on missing or incompatible `exception` or `module type` items.
fn check_exceptions_and_mod_types_subsumption(
    arena: &mut TypeArena,
    ibody: &ModuleSigBody,
    tbody: &ModuleSigBody,
    type_align: &BTreeMap<StampId, TypeId>,
    span: SourceSpan,
    loc: &SigLocCtx<'_>,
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
                        return Err(loc.err_at(
                            ispan,
                            ename,
                            "missing required exception declaration",
                        ));
                    };
                    let snap = arena.snapshot();
                    let res = check_single_ctor_subsumption(
                        arena,
                        (i_exn, t_exn),
                        (&empty_s, &empty_s),
                        type_align,
                        ispan,
                        loc,
                    );
                    arena.rollback(snap);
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
                    return Err(loc.err_at(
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
                        return Err(loc.err_at(
                            ispan,
                            mtname,
                            "abstract module type cannot satisfy manifest module type specification",
                        ));
                    }
                    let aligned_targ = rewrite_sig_stamps(arena, *targ_mt_sid, type_align)?;
                    let _ =
                        check_sig_subsumption_mode(arena, impl_mt_sid, aligned_targ, ispan, loc)?;
                    let _ =
                        check_sig_subsumption_mode(arena, aligned_targ, impl_mt_sid, ispan, loc)?;
                }
            }
            SigOrderedItem::Type(..)
            | SigOrderedItem::Value(_)
            | SigOrderedItem::Module(_)
            | SigOrderedItem::ModuleAlias(..)
            | SigOrderedItem::Class(_)
            | SigOrderedItem::ClassType(_) => {}
        }
    }
    Ok(())
}

/// Verifies `class` and `class type` specifications in `tbody` against `ibody`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `ibody` - Implementation [`ModuleSigBody`].
/// * `tbody` - Target [`ModuleSigBody`].
/// * `type_align` - Stamp alignment map.
/// * `span` - Fallback [`SourceSpan`].
/// * `loc` - [`SigLocCtx`] diagnostic resolver.
///
/// # Errors
/// Returns [`OlangError::ModuleSignatureMismatch`] on missing or incompatible `class` / `class type` specs.
fn check_classes_subsumption(
    arena: &mut TypeArena,
    ibody: &ModuleSigBody,
    tbody: &ModuleSigBody,
    type_align: &BTreeMap<StampId, TypeId>,
    span: SourceSpan,
    loc: &SigLocCtx<'_>,
) -> OlangResult<()> {
    for (cname, t_cls) in &tbody.classes {
        let ispan = tbody
            .item_spans
            .get(&(6, cname.clone()))
            .copied()
            .unwrap_or(span);
        let Some(i_cls) = ibody.classes.get(cname) else {
            return Err(loc.err_at(ispan, cname, "missing required class specification"));
        };
        check_single_class_info_subsumption(
            arena,
            (cname, ispan),
            (i_cls, t_cls),
            type_align,
            loc,
        )?;
    }
    for (ctname, t_ct) in &tbody.class_types {
        let ispan = tbody
            .item_spans
            .get(&(7, ctname.clone()))
            .copied()
            .unwrap_or(span);
        let Some(i_ct) = ibody.class_types.get(ctname) else {
            return Err(loc.err_at(ispan, ctname, "missing required class type specification"));
        };
        check_single_class_info_subsumption(arena, (ctname, ispan), (i_ct, t_ct), type_align, loc)?;
    }
    Ok(())
}

/// Verifies virtuality, parameter arity, and constructor/object type conformance between two [`ClassInfo`]s.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `name_span` - `(name, span)` pair.
/// * `classes` - `(&impl_class, &targ_class)`.
/// * `type_align` - Stamp alignment map.
/// * `loc` - [`SigLocCtx`] diagnostic resolver.
///
/// # Errors
/// Returns [`OlangError::ModuleSignatureMismatch`] on arity, virtuality, or method/ivar mismatch.
fn check_single_class_info_subsumption(
    arena: &mut TypeArena,
    name_span: (&str, SourceSpan),
    classes: (&ClassInfo, &ClassInfo),
    type_align: &BTreeMap<StampId, TypeId>,
    loc: &SigLocCtx<'_>,
) -> OlangResult<()> {
    let (name, span) = name_span;
    let (i_cls, t_cls) = classes;
    if i_cls.type_params.len() != t_cls.type_params.len() {
        return Err(loc.err_at(span, name, "class type parameter arity mismatch"));
    }
    if t_cls.virtual_flag == VirtualFlag::Concrete && i_cls.virtual_flag == VirtualFlag::Virtual {
        return Err(loc.err_at(
            span,
            name,
            "virtual class cannot satisfy concrete class specification",
        ));
    }
    let snap = arena.snapshot();
    let res = (|| {
        let mut si = BTreeMap::new();
        let mut st = BTreeMap::new();
        for (&iv, &tv) in i_cls.type_params.iter().zip(t_cls.type_params.iter()) {
            let (_, sk) = arena.fresh_skolem("$cparam", u32::MAX, SkolemOrigin::PolyCheck);
            si.insert(iv, sk);
            st.insert(tv, sk);
        }
        let i_ty = arena.substitute_vars(
            i_cls.constructor_ty,
            &si,
            &mut BTreeMap::new(),
            &mut BTreeMap::new(),
        )?;
        let t_ty = arena.substitute_vars(
            t_cls.constructor_ty,
            &st,
            &mut BTreeMap::new(),
            &mut BTreeMap::new(),
        )?;
        let t_aligned = replace_stamps_in_ty(arena, t_ty, type_align)?;
        let site = loc.site_at(span);
        check_subtype(arena, i_ty, t_aligned, &site)
            .map_err(|_| loc.err_at(span, name, "class signature mismatch"))
    })();
    arena.rollback(snap);
    res
}

/// Verifies that `impl_scheme` is at least as polymorphic as `targ_scheme` under `type_align`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `impl_scheme` - Implementation [`TypeScheme`].
/// * `targ_scheme` - Target signature [`TypeScheme`].
/// * `type_align` - Abstract-to-implementation stamp substitution map.
/// * `name_span` - `(vname, span)` pair.
/// * `loc` - [`SigLocCtx`] diagnostic resolver.
///
/// # Errors
/// Returns [`OlangError::ModuleSignatureMismatch`] if `impl_scheme` cannot instantiate to `targ_scheme`.
fn check_scheme_instance(
    arena: &mut TypeArena,
    impl_scheme: &TypeScheme,
    targ_scheme: &TypeScheme,
    type_align: &BTreeMap<StampId, TypeId>,
    name_span: (&str, SourceSpan),
    loc: &SigLocCtx<'_>,
) -> OlangResult<()> {
    let (vname, span) = name_span;
    let snap = arena.snapshot();
    let mut impl_vars = impl_scheme.vars.clone();
    let mut impl_body = impl_scheme.body;
    if let Some(Ty::Poly(inner)) = arena
        .repr(impl_body)
        .ok()
        .and_then(|r| arena.get(r).ok())
        .cloned()
    {
        for v in inner.vars {
            if !impl_vars.contains(&v) {
                impl_vars.push(v);
            }
        }
        impl_body = inner.body;
    }
    let eff_impl = TypeScheme {
        vars: impl_vars,
        body: impl_body,
    };
    let inst_impl = arena.instantiate(&eff_impl, TypeLevel::new(u32::MAX - 1))?;
    let skolemized_targ = arena.skolemize_poly_check(targ_scheme)?;
    let aligned_targ = replace_stamps_in_ty(arena, skolemized_targ, type_align)?;
    let site = loc.site_at(span);
    let ok = unify(
        arena,
        inst_impl,
        aligned_targ,
        UnifyMode::SignatureSubsumption,
        &site,
    )
    .is_ok();
    arena.rollback(snap);
    if !ok {
        return Err(loc.err_at(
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
            mint_functor_structure_stamps(
                arena,
                &mut body,
                spec,
                (spec.display_prefix, ""),
                &mut stamp_subst,
            )?;
            if !stamp_subst.is_empty() {
                rewrite_body_stamps(arena, &mut body, &stamp_subst)?;
            }
            Ok(arena.alloc_sig(SemSig::Structure(body)))
        }
    }
}

/// Recursively mints applicative or generative stamps for `body` and all nested structure submodules.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `body` - Mutable [`ModuleSigBody`].
/// * `spec` - [`FunctorSubstSpec`] controlling applicative vs generative stamp minting.
/// * `prefixes` - `(display_prefix, relative_key_prefix)` pair.
/// * `stamp_subst` - Accumulated `old_stamp -> new_ty` map.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn mint_functor_structure_stamps(
    arena: &mut TypeArena,
    body: &mut ModuleSigBody,
    spec: &FunctorSubstSpec<'_>,
    prefixes: (&str, &str),
    stamp_subst: &mut BTreeMap<StampId, TypeId>,
) -> OlangResult<()> {
    let (display_prefix, rel_prefix) = prefixes;
    for (tname, &old_st) in &body.types.clone() {
        if let Some(mut decl) = arena.get_type_decl(old_st).cloned() {
            let rel_key = if rel_prefix.is_empty() {
                tname.clone()
            } else {
                format!("{rel_prefix}.{tname}")
            };
            let new_st = if spec.applicative {
                arena.applicative_stamp(spec.functor_stamp, spec.arg_stamp, &rel_key)
            } else {
                arena.fresh_stamp()
            };
            let disp = format!("{display_prefix}.{tname}");
            let new_manifest = if let Some(m) = decl.manifest {
                Some(replace_stamps_in_ty(arena, m, stamp_subst)?)
            } else {
                None
            };
            if let Some(nm) = new_manifest
                && matches!(decl.kind, SemTypeKind::Alias(_))
            {
                decl.kind = SemTypeKind::Alias(nm);
            }
            retag_decl_owner_stamps(&mut decl, body, old_st, new_st, &disp);
            arena.register_type_decl(TypeDeclInfo {
                stamp: new_st,
                display_name: disp.clone(),
                manifest: new_manifest,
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
    for (sub_name, sub_entry) in &mut body.modules {
        let sub_rel = if rel_prefix.is_empty() {
            sub_name.clone()
        } else {
            format!("{rel_prefix}.{sub_name}")
        };
        let sub_disp = format!("{display_prefix}.{sub_name}");
        sub_entry.stamp = if spec.applicative {
            arena.applicative_stamp(
                spec.functor_stamp,
                spec.arg_stamp,
                &format!("$mod.{sub_rel}"),
            )
        } else {
            arena.fresh_stamp()
        };
        if let SemSig::Structure(mut sub_body) = arena.get_sig(sub_entry.sig_id)?.clone() {
            mint_functor_structure_stamps(
                arena,
                &mut sub_body,
                spec,
                (&sub_disp, &sub_rel),
                stamp_subst,
            )?;
            sub_entry.sig_id = arena.alloc_sig(SemSig::Structure(sub_body));
        }
    }
    Ok(())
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
    let mut subst = BTreeMap::new();
    collect_aligned_param_stamps(arena, s_impl, s_targ, &mut subst);
    if subst.is_empty() {
        return Ok(r_impl);
    }
    let rewritten = rewrite_sig_stamps(arena, r_impl, &subst)?;
    Ok(remap_reexported_functor_param_types(
        arena, rewritten, &subst,
    ))
}

/// Remaps re-exported abstract functor-parameter type declarations (`include M`) inside an
/// implementation functor's result signature `sig_id` onto the target functor parameter's stamps.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `sig_id` - Implementation functor result [`SigId`] after `rewrite_sig_stamps`.
/// * `subst` - `(impl_param_stamp -> targ_param_ty)` map from `collect_aligned_param_stamps`.
///
/// # Returns
/// Updated [`SigId`].
#[must_use]
pub fn remap_reexported_functor_param_types(
    arena: &mut TypeArena,
    sig_id: SigId,
    subst: &BTreeMap<StampId, TypeId>,
) -> SigId {
    let Ok(SemSig::Structure(mut body)) = arena.get_sig(sig_id).cloned() else {
        return sig_id;
    };
    let entries: Vec<(String, StampId)> = body.types.iter().map(|(k, &v)| (k.clone(), v)).collect();
    for (tname, old_st) in entries {
        if let Some(decl) = arena.get_type_decl(old_st).cloned()
            && decl.manifest.is_none()
        {
            try_remap_included_abstract_type(arena, &mut body, &tname, old_st, &decl, subst);
        }
    }
    arena.alloc_sig(SemSig::Structure(body))
}

/// Recursively collects `(impl_param_stamp -> targ_param_ty)` pairs across `s_impl` and `s_targ`
/// including nested submodules.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `s_impl` - Implementation parameter [`SigId`].
/// * `s_targ` - Target parameter [`SigId`].
/// * `subst` - Accumulated substitution map.
fn collect_aligned_param_stamps(
    arena: &mut TypeArena,
    s_impl: SigId,
    s_targ: SigId,
    subst: &mut BTreeMap<StampId, TypeId>,
) {
    let (Ok(SemSig::Structure(ib)), Ok(SemSig::Structure(tb))) = (
        arena.get_sig(s_impl).cloned(),
        arena.get_sig(s_targ).cloned(),
    ) else {
        return;
    };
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
    for (sub_name, targ_sub) in &tb.modules {
        if let Some(impl_sub) = ib.modules.get(sub_name) {
            collect_aligned_param_stamps(arena, impl_sub.sig_id, targ_sub.sig_id, subst);
        }
    }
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
        for (sub_name, fsub) in &fbody.modules {
            if let Some(asub) = arg_body.modules.get(sub_name) {
                collect_param_arg_type_subst(
                    arena,
                    Some(fsub.sig_id),
                    fsub.stamp,
                    asub.sig_id,
                    out,
                )?;
            }
        }
        return Ok(());
    }
    let mut matched = Vec::new();
    collect_nested_arg_types(arena, &arg_body, "", &mut matched)?;
    for (rel_tname, actual_st, actual_disp) in matched {
        let suffix = format!(".{rel_tname}");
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

/// Recursively collects `(relative_path, stamp, display_name)` for all types inside `arg_body` and its submodules.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `arg_body` - Argument [`ModuleSigBody`].
/// * `prefix` - Relative submodule path (`""` or `"Sub"`).
/// * `out` - Output vector.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn collect_nested_arg_types(
    arena: &TypeArena,
    arg_body: &ModuleSigBody,
    prefix: &str,
    out: &mut Vec<(String, StampId, String)>,
) -> OlangResult<()> {
    for (tname, &actual_st) in &arg_body.types {
        let rel = if prefix.is_empty() {
            tname.clone()
        } else {
            format!("{prefix}.{tname}")
        };
        let actual_disp = arena
            .get_type_decl(actual_st)
            .map_or(tname.as_str(), |d| d.display_name.as_str())
            .to_owned();
        out.push((rel, actual_st, actual_disp));
    }
    for (sub_name, sub_entry) in &arg_body.modules {
        if let SemSig::Structure(sub_body) = arena.get_sig(sub_entry.sig_id)? {
            let sub_prefix = if prefix.is_empty() {
                sub_name.clone()
            } else {
                format!("{prefix}.{sub_name}")
            };
            collect_nested_arg_types(arena, sub_body, &sub_prefix, out)?;
        }
    }
    Ok(())
}

/// Rewrites `StampId`s inside all types, values, classes, module types, and submodules of `body`.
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
        if let Some(mut decl) = arena.get_type_decl(old_st).cloned() {
            if let Some(old_man) = decl.manifest {
                let new_man = replace_stamps_in_ty(arena, old_man, subst)?;
                if new_man != old_man {
                    let fresh_st = arena.fresh_stamp();
                    let disp = decl.display_name.clone();
                    decl.stamp = fresh_st;
                    decl.manifest = Some(new_man);
                    if matches!(decl.kind, SemTypeKind::Alias(_)) {
                        decl.kind = SemTypeKind::Alias(new_man);
                    }
                    retag_decl_owner_stamps(&mut decl, body, old_st, fresh_st, &disp);
                    rewrite_decl_kind_stamps(arena, &mut decl.kind, subst)?;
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
                    continue;
                }
            }
            if matches!(decl.kind, SemTypeKind::Variant(_) | SemTypeKind::Record(_)) {
                rewrite_decl_kind_stamps(arena, &mut decl.kind, &val_subst)?;
                arena.register_type_decl(decl);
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
    for cls in body
        .classes
        .values_mut()
        .chain(body.class_types.values_mut())
    {
        cls.constructor_ty = replace_stamps_in_ty(arena, cls.constructor_ty, &val_subst)?;
        for mty in cls
            .public_methods
            .values_mut()
            .chain(cls.private_methods.values_mut())
        {
            *mty = replace_stamps_in_ty(arena, *mty, &val_subst)?;
        }
        for (vty, _) in cls.inst_vars.values_mut() {
            *vty = replace_stamps_in_ty(arena, *vty, &val_subst)?;
        }
    }
    for mentry in body.modules.values_mut() {
        mentry.sig_id = rewrite_sig_stamps(arena, mentry.sig_id, &val_subst)?;
    }
    for mt_sid in body.mod_types.values_mut() {
        *mt_sid = rewrite_sig_stamps(arena, *mt_sid, &val_subst)?;
    }
    Ok(())
}

/// Remaps an abstract `body.types[tname]` entry (`include M`) when `subst` directly replaces `old_st`
/// with an arity-matching constructor stamp (e.g. aligning functor parameter stamps on `Extend (M : S)`).
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `body` - Mutable [`ModuleSigBody`].
/// * `tname` - Type declaration name.
/// * `old_st` - Original abstract [`StampId`].
/// * `decl` - Original [`TypeDeclInfo`].
/// * `subst` - Stamp replacement map.
fn try_remap_included_abstract_type(
    arena: &TypeArena,
    body: &mut ModuleSigBody,
    tname: &str,
    old_st: StampId,
    decl: &TypeDeclInfo,
    subst: &BTreeMap<StampId, TypeId>,
) {
    if let Some(&repl) = subst.get(&old_st)
        && let Some(Ty::Constr {
            stamp: repl_st,
            args,
            ..
        }) = arena.repr(repl).ok().and_then(|r| arena.get(r).ok())
        && args.is_empty()
        && arena
            .get_type_decl(*repl_st)
            .is_some_and(|rd| rd.param_vars.len() == decl.param_vars.len())
    {
        let target_st = *repl_st;
        body.types.insert(tname.to_owned(), target_st);
        for item in &mut body.ordered_items {
            if let SigOrderedItem::Type(n, st) = item
                && n == tname
            {
                *st = target_st;
            }
        }
    }
}

/// Maps `f_ty` across all type declaration manifests and value schemes inside `sig_id`,
/// cloning `sig_id` and propagating fresh manifest stamps only when at least one type changes.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `sig_id` - Input [`SigId`].
/// * `f_ty` - Transformation applied to each manifest [`TypeId`] and value scheme body.
///
/// # Returns
/// Updated [`SigId`] (or unchanged `sig_id` when `f_ty` is an identity on all members).
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
pub fn map_mod_arrow_sig_types(
    arena: &mut TypeArena,
    sig_id: SigId,
    f_ty: &mut dyn FnMut(&mut TypeArena, TypeId) -> OlangResult<TypeId>,
) -> OlangResult<SigId> {
    let SemSig::Structure(mut body) = arena.get_sig(sig_id)?.clone() else {
        return Ok(sig_id);
    };
    let mut changed = false;
    let mut stamp_subst = BTreeMap::new();
    let type_entries: Vec<(String, StampId)> =
        body.types.iter().map(|(k, &v)| (k.clone(), v)).collect();
    for (tname, old_st) in type_entries {
        if let Some(mut decl) = arena.get_type_decl(old_st).cloned()
            && let Some(old_man) = decl.manifest
        {
            let new_man = f_ty(arena, old_man)?;
            if new_man != old_man {
                changed = true;
                let fresh_st = arena.fresh_stamp();
                let disp = decl.display_name.clone();
                decl.stamp = fresh_st;
                decl.manifest = Some(new_man);
                if matches!(decl.kind, SemTypeKind::Alias(_)) {
                    decl.kind = SemTypeKind::Alias(new_man);
                }
                retag_decl_owner_stamps(&mut decl, &mut body, old_st, fresh_st, &disp);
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
                stamp_subst.insert(old_st, fresh_con);
            }
        }
    }
    for v in body.values.values_mut() {
        let new_body = f_ty(arena, v.scheme.body)?;
        if new_body != v.scheme.body {
            changed = true;
            v.scheme.body = new_body;
        }
    }
    if changed {
        rewrite_body_stamps(arena, &mut body, &stamp_subst)?;
        Ok(arena.alloc_sig(SemSig::Structure(body)))
    } else {
        Ok(sig_id)
    }
}

/// Rewrites `StampId`s inside a [`SemTypeKind::Variant`] or [`SemTypeKind::Record`] declaration body.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `kind` - Mutable [`SemTypeKind`].
/// * `subst` - `StampId -> TypeId` map.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn rewrite_decl_kind_stamps(
    arena: &mut TypeArena,
    kind: &mut SemTypeKind,
    subst: &BTreeMap<StampId, TypeId>,
) -> OlangResult<()> {
    match kind {
        SemTypeKind::Variant(ctors) => {
            for c in ctors {
                rewrite_ctor_payload_stamps(arena, &mut c.payload, subst)?;
                for ra in &mut c.ret_args {
                    *ra = replace_stamps_in_ty(arena, *ra, subst)?;
                }
            }
        }
        SemTypeKind::Record(fields) => {
            for f in fields {
                f.field_ty = replace_stamps_in_ty(arena, f.field_ty, subst)?;
            }
        }
        SemTypeKind::Abstract
        | SemTypeKind::Alias(_)
        | SemTypeKind::Open
        | SemTypeKind::External(_) => {}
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
        let sid = prepopulate_rec_sig_type_skeletons(tc, rb.sig_ty, rb.name.as_str())?;
        tc.env.insert_module(rb.name.as_str(), st, sid, None);
        placeholders.push((rb.name.as_str().to_owned(), st, sid));
    }

    for (rb, (mname, _, sid)) in rec_list.iter().zip(placeholders.iter()) {
        let elab_sig = check_mod_type(tc, rb.sig_ty)?;
        let sealed = seal_ascribed_signature(tc.arena, elab_sig, Some(mname))?;
        let rebound = rebind_prepopulated_rec_stamps(tc.arena, *sid, sealed)?;
        let sem = tc.arena.get_sig(rebound)?.clone();
        tc.arena.replace_sig(*sid, sem)?;
    }

    verify_rec_module_tarjan_safety(tc.ast, tc.arena, rec_list, &placeholders, tc.source_map)?;

    for (rb, (_, _, sid)) in rec_list.iter().zip(placeholders.iter()) {
        let (_, impl_sig, _) = check_mod_expr(tc, rb.expr)?;
        let _ = check_sig_subsumption(tc, impl_sig, *sid, rb.span)?;
    }

    Ok(placeholders)
}

/// Static access degree lattice (`Rec_check`) for runtime references between `module rec` peers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum RecAccessDegree {
    /// Guarded reference inside a `fun`, `function`, `lazy`, `functor`, or `method` body.
    Delayed,
    /// Value/module reference evaluated eagerly during module initialization (`let x = B.f 1`).
    Dereferenced,
    /// Unguarded class construction or inheritance reference (`class c = B.c`, `inherit B.c`, `new B.c`).
    DereferencedClass,
}

impl RecAccessDegree {
    /// Returns the active runtime access degree when entering a delaying abstraction (`fun`/`lazy`/`functor`/`method`).
    ///
    /// # Returns
    /// [`Self::Delayed`].
    const fn enter_delay(self) -> Self {
        let _ = self;
        Self::Delayed
    }

    /// Promotes a class reference degree to [`Self::DereferencedClass`] when not delayed.
    ///
    /// # Returns
    /// [`Self::Delayed`] when already delayed, otherwise [`Self::DereferencedClass`].
    const fn as_class_access(self) -> Self {
        match self {
            Self::Delayed => Self::Delayed,
            Self::Dereferenced | Self::DereferencedClass => Self::DereferencedClass,
        }
    }
}

/// Checks whether a recursive module signature `sig_id` has a backpatchable dummy shape
/// (`CamlinternalMod` safe module: functions, `lazy_t`, exceptions, and safe submodules, with no classes or eager values).
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `sig_id` - Recursive peer [`SigId`].
///
/// # Returns
/// `true` iff `sig_id` can be pre-allocated as a safe dummy block before evaluation.
fn is_safe_rec_module_sig(arena: &TypeArena, sig_id: SigId) -> bool {
    arena.get_sig(sig_id).is_ok_and(|sem| match sem {
        SemSig::Functor { .. } => true,
        SemSig::Structure(body) => {
            body.classes.is_empty()
                && body
                    .values
                    .values()
                    .all(|v| is_safe_rec_value_ty(arena, v.scheme.body))
                && body
                    .modules
                    .values()
                    .all(|m| is_safe_rec_module_sig(arena, m.sig_id))
        }
    })
}

/// Checks whether `ty` has a backpatchable `CamlinternalMod` value shape (`Arrow`, `ModArrow`, or `lazy_t`).
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `ty` - Value [`TypeId`].
///
/// # Returns
/// `true` iff `ty` unfolds to a function or `lazy_t` block.
fn is_safe_rec_value_ty(arena: &TypeArena, ty: TypeId) -> bool {
    let peeled = arena.peel_head_type(ty);
    arena.get(peeled).is_ok_and(|node| match node {
        Ty::Arrow { .. } | Ty::ModArrow { .. } => true,
        Ty::Constr { stamp, .. } => *stamp == builtin_stamps::LAZY_T,
        Ty::Var(_)
        | Ty::Prim(_)
        | Ty::Tuple(_)
        | Ty::Skolem(_)
        | Ty::Poly(_)
        | Ty::PolyVariant(_)
        | Ty::Object(_)
        | Ty::Package { .. } => false,
    })
}

/// Runs Tarjan's strongly connected components algorithm over `module rec` runtime dependency edges!
///
/// Rejects any runtime cycle that contains no safe dummy-allocatable module (`!is_safe_rec_module_sig`)
/// or contains an unguarded class/inheritance cycle.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `arena` - Elaborated [`TypeArena`].
/// * `rec_list` - [`RecModuleBinding`] slice.
/// * `sigs` - Elaborated `(name, stamp, sig_id)` triples.
/// * `source_map` - [`olang_syntax::source_map::SourceMap`].
///
/// # Errors
/// Returns [`OlangError::RecursiveModuleUnsafe`] if an unsafe initialization cycle exists.
fn verify_rec_module_tarjan_safety(
    ast: &AstArena,
    arena: &TypeArena,
    rec_list: &[RecModuleBinding],
    sigs: &[(String, StampId, SigId)],
    source_map: &olang_syntax::source_map::SourceMap,
) -> OlangResult<()> {
    let mut name_to_idx: BTreeMap<String, (usize, SigId)> = BTreeMap::new();
    let mut is_safe_sig = Vec::with_capacity(sigs.len());
    for (idx, (mname, _, sid)) in sigs.iter().enumerate() {
        name_to_idx.insert(mname.clone(), (idx, *sid));
        is_safe_sig.push(is_safe_rec_module_sig(arena, *sid));
    }

    let n = rec_list.len();
    let mut adj: Vec<Vec<(usize, RecAccessDegree)>> = Vec::with_capacity(n);
    for rb in rec_list {
        let mut walker = RecDepWalker {
            ast,
            arena,
            peers: &name_to_idx,
            opened_peers: Vec::new(),
            shadowed_values: BTreeSet::new(),
            edges: Vec::new(),
        };
        walker.collect_mod_expr(rb.expr, RecAccessDegree::Dereferenced)?;
        adj.push(walker.edges);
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
        let all_unsafe = scc
            .iter()
            .all(|&idx| !is_safe_sig.get(idx).copied().unwrap_or(false));
        let mut has_internal_runtime_edge = false;
        let mut has_eager_class_edge = false;
        let mut culprit = None;
        for &u in scc {
            for edges in adj.iter().skip(u).take(1) {
                for &(v, deg) in edges {
                    if in_scc.contains(&v) {
                        has_internal_runtime_edge = true;
                        if culprit.is_none() {
                            culprit = Some(u);
                        }
                        if deg == RecAccessDegree::DereferencedClass {
                            has_eager_class_edge = true;
                        }
                    }
                }
            }
        }
        if has_internal_runtime_edge && (all_unsafe || has_eager_class_edge) {
            let u = culprit.unwrap_or(0);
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

/// Recursive Tarjan SCC DFS visitor over runtime (`!= Ignore`) dependency edges.
///
/// # Arguments
/// * `v` - Current vertex index.
/// * `adj` - Adjacency list.
/// * `st` - Mutable [`TarjanState`].
fn tarjan_dfs(v: usize, adj: &[Vec<(usize, RecAccessDegree)>], st: &mut TarjanState) {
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

/// Scoped `Rec_check` dependency collector tracking `open Peer` and local value shadowing.
struct RecDepWalker<'a> {
    /// Surface [`AstArena`].
    ast: &'a AstArena,
    /// Elaborated [`TypeArena`].
    arena: &'a TypeArena,
    /// Recursive peers `name -> (vertex_idx, sig_id)`.
    peers: &'a BTreeMap<String, (usize, SigId)>,
    /// Stack of lexically opened recursive peers `(vertex_idx, sig_id)`.
    opened_peers: Vec<(usize, SigId)>,
    /// Locally bound value names shadowing opened peer values.
    shadowed_values: BTreeSet<String>,
    /// Recorded `(target_peer_idx, access_degree)` runtime edges.
    edges: Vec<(usize, RecAccessDegree)>,
}

impl RecDepWalker<'_> {
    /// Records an edge to `mp`'s root module if it names a `module rec` peer, plus functor argument paths.
    ///
    /// # Arguments
    /// * `mp` - [`ModPath`].
    /// * `deg` - Active [`RecAccessDegree`].
    fn record_mod_path(&mut self, mp: &ModPath, deg: RecAccessDegree) {
        match mp {
            ModPath::Ident(u) => {
                if let Some(&(idx, _)) = self.peers.get(u.as_str()) {
                    self.edges.push((idx, deg));
                } else {
                    for &(idx, sid) in self.opened_peers.iter().rev() {
                        if let Ok(SemSig::Structure(b)) = self.arena.get_sig(sid)
                            && b.modules.contains_key(u.as_str())
                        {
                            self.edges.push((idx, deg));
                            break;
                        }
                    }
                }
            }
            ModPath::Dot(parent, _) => self.record_mod_path(parent, deg),
            ModPath::Apply(f, a) => {
                self.record_mod_path(f, deg);
                self.record_mod_path(a, deg);
            }
        }
    }

    /// Resolves an unqualified value name against lexically `open`ed peers when not locally shadowed.
    ///
    /// # Arguments
    /// * `vname` - Canonical value name.
    /// * `deg` - Active [`RecAccessDegree`].
    fn record_unqualified_value(&mut self, vname: &str, deg: RecAccessDegree) {
        if self.shadowed_values.contains(vname) {
            return;
        }
        for &(idx, sid) in self.opened_peers.iter().rev() {
            if let Ok(SemSig::Structure(b)) = self.arena.get_sig(sid)
                && b.values.contains_key(vname)
            {
                self.edges.push((idx, deg));
                break;
            }
        }
    }

    /// Resolves a qualified or `open`ed class path against `module rec` peers.
    ///
    /// # Arguments
    /// * `qcls` - Qualified class identifier.
    /// * `deg` - Active [`RecAccessDegree`].
    fn record_class_path(
        &mut self,
        qcls: &olang_syntax::ast::QualIdent<olang_types::compiler::LowerIdent>,
        deg: RecAccessDegree,
    ) {
        let cls_deg = deg.as_class_access();
        if let Some(mp) = &qcls.module_path {
            self.record_mod_path(mp, cls_deg);
            return;
        }
        for &(idx, sid) in self.opened_peers.iter().rev() {
            if let Ok(SemSig::Structure(b)) = self.arena.get_sig(sid)
                && b.classes.contains_key(qcls.name.as_str())
            {
                self.edges.push((idx, cls_deg));
                break;
            }
        }
    }

    /// Records a runtime dependency when a constructor expression refers to a generative `exception` of a peer.
    ///
    /// # Arguments
    /// * `qctor` - Qualified uppercase constructor identifier.
    /// * `deg` - Active [`RecAccessDegree`].
    fn record_ctor_if_exception(
        &mut self,
        qctor: &olang_syntax::ast::QualIdent<olang_types::compiler::UpperIdent>,
        deg: RecAccessDegree,
    ) {
        if let Some(mp) = &qctor.module_path {
            let root = root_mod_name(mp);
            if let Some(&(idx, sid)) = self.peers.get(root) {
                let is_pure_adt_ctor = self.arena.get_sig(sid).is_ok_and(|s| {
                    matches!(s, SemSig::Structure(b) if b.ctors.get(qctor.name.as_str()).is_some_and(|c| c.owner_stamp != PrimTy::Exn.builtin_stamp()))
                });
                if !is_pure_adt_ctor {
                    self.edges.push((idx, deg));
                }
            }
            return;
        }
        for &(idx, sid) in self.opened_peers.iter().rev() {
            if let Ok(SemSig::Structure(b)) = self.arena.get_sig(sid)
                && b.ctors
                    .get(qctor.name.as_str())
                    .is_some_and(|c| c.owner_stamp == PrimTy::Exn.builtin_stamp())
            {
                self.edges.push((idx, deg));
                break;
            }
        }
    }

    /// Handles `open ModExpr`: pure peer paths extend `opened_peers` statically; dynamic expressions evaluate.
    ///
    /// # Arguments
    /// * `me_id` - Opened [`ModExprId`].
    /// * `deg` - Active [`RecAccessDegree`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid AST handles.
    fn collect_open_mod_expr(&mut self, me_id: ModExprId, deg: RecAccessDegree) -> OlangResult<()> {
        if let ModExpr::Path(ModPath::Ident(u)) = &self.ast.get(me_id)?.kind
            && let Some(&entry) = self.peers.get(u.as_str())
        {
            self.opened_peers.push(entry);
            return Ok(());
        }
        self.collect_mod_expr(me_id, deg)
    }

    /// Collects `module rec` peer references inside `ModExprId`.
    ///
    /// # Arguments
    /// * `id` - [`ModExprId`].
    /// * `deg` - Active [`RecAccessDegree`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid AST handles.
    fn collect_mod_expr(&mut self, id: ModExprId, deg: RecAccessDegree) -> OlangResult<()> {
        match &self.ast.get(id)?.kind {
            ModExpr::Path(mp) => self.record_mod_path(mp, deg),
            ModExpr::Functor { body, .. } => {
                self.collect_mod_expr(*body, deg.enter_delay())?;
            }
            ModExpr::Apply { functor, arg } => {
                self.collect_mod_expr(*functor, deg)?;
                if let Some(a) = arg {
                    self.collect_mod_expr(*a, deg)?;
                }
            }
            ModExpr::Constraint { expr, .. } => self.collect_mod_expr(*expr, deg)?,
            ModExpr::Unpack { expr, .. } => self.collect_expr(*expr, deg)?,
            ModExpr::Extension { .. } => {}
            ModExpr::Struct(items) => self.collect_struct_items(items, deg)?,
        }
        Ok(())
    }

    /// Collects `module rec` peer references across a structure item sequence, scoping `open` and local bindings.
    ///
    /// # Arguments
    /// * `items` - Slice of [`StructItemId`]s.
    /// * `deg` - Active [`RecAccessDegree`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid AST handles.
    fn collect_struct_items(
        &mut self,
        items: &[StructItemId],
        deg: RecAccessDegree,
    ) -> OlangResult<()> {
        let saved_opens = self.opened_peers.len();
        let saved_shadows = self.shadowed_values.clone();
        for &it in items {
            match &self.ast.get(it)?.kind {
                StructItem::Eval(e) => self.collect_expr(*e, deg)?,
                StructItem::Value {
                    rec_flag, bindings, ..
                } => {
                    if *rec_flag == olang_syntax::ast::RecFlag::Recursive {
                        for b in bindings {
                            record_pat_shadows(self.ast, b.pat, &mut self.shadowed_values)?;
                        }
                    }
                    for b in bindings {
                        let b_deg = if b.params.is_empty() {
                            deg
                        } else {
                            deg.enter_delay()
                        };
                        self.collect_expr(b.expr, b_deg)?;
                    }
                    if *rec_flag == olang_syntax::ast::RecFlag::NonRecursive {
                        for b in bindings {
                            record_pat_shadows(self.ast, b.pat, &mut self.shadowed_values)?;
                        }
                    }
                }
                StructItem::Module(mb) => {
                    let m_deg = if mb.params.is_empty() {
                        deg
                    } else {
                        deg.enter_delay()
                    };
                    self.collect_mod_expr(mb.expr, m_deg)?;
                }
                StructItem::RecModule(rbs) => {
                    for rb in rbs {
                        self.collect_mod_expr(rb.expr, deg)?;
                    }
                }
                StructItem::Include(me) => self.collect_mod_expr(*me, deg)?,
                StructItem::Open { expr: me, .. } => self.collect_open_mod_expr(*me, deg)?,
                StructItem::Class(cdecls) => {
                    for cd in cdecls {
                        self.collect_class_decl(cd, deg)?;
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
        self.opened_peers.truncate(saved_opens);
        self.shadowed_values = saved_shadows;
        Ok(())
    }

    /// Collects `module rec` peer references inside a [`ClassDecl`].
    ///
    /// # Arguments
    /// * `cd` - [`ClassDecl`].
    /// * `deg` - Active [`RecAccessDegree`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid AST handles.
    fn collect_class_decl(&mut self, cd: &ClassDecl, deg: RecAccessDegree) -> OlangResult<()> {
        let body_deg = if cd.term_params.is_empty() {
            deg
        } else {
            deg.enter_delay()
        };
        self.collect_class_expr(cd.body, body_deg)
    }

    /// Collects `module rec` peer references inside a [`ClassExprId`].
    ///
    /// # Arguments
    /// * `ce_id` - [`ClassExprId`].
    /// * `deg` - Active [`RecAccessDegree`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid AST handles.
    fn collect_class_expr(&mut self, ce_id: ClassExprId, deg: RecAccessDegree) -> OlangResult<()> {
        match &self.ast.get(ce_id)?.kind {
            ClassExpr::Path { path, .. } => self.record_class_path(path, deg),
            ClassExpr::Structure(obody) => self.collect_immediate_obj(obody, deg)?,
            ClassExpr::Fun { body, .. } => self.collect_class_expr(*body, deg.enter_delay())?,
            ClassExpr::Apply { class_expr, args } => {
                self.collect_class_expr(*class_expr, deg)?;
                for a in args {
                    self.collect_expr(a.expr, deg)?;
                }
            }
            ClassExpr::Let { bindings, body, .. } => {
                for b in bindings {
                    let b_deg = if b.params.is_empty() {
                        deg
                    } else {
                        deg.enter_delay()
                    };
                    self.collect_expr(b.expr, b_deg)?;
                }
                self.collect_class_expr(*body, deg)?;
            }
            ClassExpr::Constraint { class_expr, .. } => {
                self.collect_class_expr(*class_expr, deg)?;
            }
            ClassExpr::Extension { .. } => {}
        }
        Ok(())
    }

    /// Collects `module rec` peer references inside `fun params -> body` under delayed access.
    ///
    /// # Arguments
    /// * `params` - Formal [`FuncParam`] slice.
    /// * `body` - Body [`olang_types::compiler::ExprId`].
    /// * `deg` - Enclosing [`RecAccessDegree`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid AST handles.
    fn collect_fun_expr(
        &mut self,
        params: &[FuncParam],
        body: olang_types::compiler::ExprId,
        deg: RecAccessDegree,
    ) -> OlangResult<()> {
        let saved = self.shadowed_values.clone();
        for fp in params {
            if let FuncParam::Val { pat, default, .. } = fp {
                if let Some(def_e) = default {
                    self.collect_expr(*def_e, deg.enter_delay())?;
                }
                record_pat_shadows(self.ast, *pat, &mut self.shadowed_values)?;
            }
        }
        let res = self.collect_expr(body, deg.enter_delay());
        self.shadowed_values = saved;
        res
    }

    /// Collects `module rec` peer references inside `let [rec] bindings in body`.
    ///
    /// # Arguments
    /// * `rec_flag` - Recursive binding flag.
    /// * `bindings` - Surface `let` binding slice.
    /// * `body` - Body [`olang_types::compiler::ExprId`].
    /// * `deg` - Active [`RecAccessDegree`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid AST handles.
    fn collect_let_expr(
        &mut self,
        rec_flag: olang_syntax::ast::RecFlag,
        bindings: &[olang_syntax::ast::LetBinding],
        body: olang_types::compiler::ExprId,
        deg: RecAccessDegree,
    ) -> OlangResult<()> {
        let saved = self.shadowed_values.clone();
        if rec_flag == olang_syntax::ast::RecFlag::Recursive {
            for b in bindings {
                record_pat_shadows(self.ast, b.pat, &mut self.shadowed_values)?;
            }
        }
        for b in bindings {
            let b_deg = if b.params.is_empty() {
                deg
            } else {
                deg.enter_delay()
            };
            self.collect_expr(b.expr, b_deg)?;
        }
        if rec_flag == olang_syntax::ast::RecFlag::NonRecursive {
            for b in bindings {
                record_pat_shadows(self.ast, b.pat, &mut self.shadowed_values)?;
            }
        }
        let res = self.collect_expr(body, deg);
        self.shadowed_values = saved;
        res
    }

    /// Collects `module rec` peer references inside `ExprId`.
    ///
    /// # Arguments
    /// * `id` - [`olang_types::compiler::ExprId`].
    /// * `deg` - Active [`RecAccessDegree`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
    fn collect_expr(
        &mut self,
        id: olang_types::compiler::ExprId,
        deg: RecAccessDegree,
    ) -> OlangResult<()> {
        let kind = &self.ast.get(id)?.kind;
        match kind {
            Expr::Function(olang_syntax::ast::FunctionExpr::Fun { params, body, .. }) => {
                self.collect_fun_expr(params, *body, deg)
            }
            Expr::Lazy(body) => self.collect_expr(*body, deg.enter_delay()),
            Expr::Function(olang_syntax::ast::FunctionExpr::Cases(arms)) => {
                self.collect_match_arms(arms, deg.enter_delay())
            }
            Expr::Ident(qv) => {
                if let Some(mp) = &qv.module_path {
                    self.record_mod_path(mp, deg);
                } else {
                    self.record_unqualified_value(&value_name_key(&qv.name), deg);
                }
                Ok(())
            }
            Expr::NewInstance(qcls) => {
                self.record_class_path(qcls, deg);
                Ok(())
            }
            Expr::Apply { func, args } => {
                self.collect_expr(*func, deg)?;
                args.iter().try_for_each(|a| self.collect_expr(a.expr, deg))
            }
            Expr::Let {
                rec_flag,
                bindings,
                body,
            } => self.collect_let_expr(*rec_flag, bindings, *body, deg),
            Expr::LetOp {
                first, ands, body, ..
            } => self.collect_let_op((first, ands, *body), deg),
            Expr::LetLocalItem { item, body } => {
                let saved_opens = self.opened_peers.len();
                self.collect_local_item(item, deg)?;
                let res = self.collect_expr(*body, deg);
                self.opened_peers.truncate(saved_opens);
                res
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
                self.collect_expr(*first, deg)?;
                self.collect_expr(*second, deg)
            }
            Expr::IfThenElse {
                cond,
                then_br,
                else_br,
            } => {
                self.collect_expr(*cond, deg)?;
                self.collect_expr(*then_br, deg)?;
                else_br.map_or(Ok(()), |eb| self.collect_expr(eb, deg))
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
            | Expr::Extension { .. } => self.collect_aggregate_expr(kind, deg),
        }
    }

    /// Collects `module rec` peer references inside aggregate, loop, constructor, and OO expressions.
    ///
    /// # Arguments
    /// * `kind` - Surface [`Expr`] node.
    /// * `deg` - Active [`RecAccessDegree`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid AST handles.
    fn collect_aggregate_expr(&mut self, kind: &Expr, deg: RecAccessDegree) -> OlangResult<()> {
        match kind {
            Expr::Match { scrutinee, arms }
            | Expr::Try {
                body: scrutinee,
                arms,
            } => {
                self.collect_expr(*scrutinee, deg)?;
                self.collect_match_arms(arms, deg)
            }
            Expr::Tuple(items) => items
                .iter()
                .try_for_each(|(_, e)| self.collect_expr(*e, deg)),
            Expr::Construct { ctor, arg } => {
                match ctor {
                    ConstructorHead::Cons(hd, tl) => {
                        self.collect_expr(*hd, deg)?;
                        self.collect_expr(*tl, deg)?;
                    }
                    ConstructorHead::Named(qctor) => self.record_ctor_if_exception(qctor, deg),
                    ConstructorHead::Nil => {}
                }
                arg.map_or(Ok(()), |a| self.collect_expr(a, deg))
            }
            Expr::PolyVariant { arg: Some(a), .. }
            | Expr::Field { base: a, .. }
            | Expr::AtomicLoc { base: a, .. }
            | Expr::Constraint { expr: a, .. }
            | Expr::Coerce { expr: a, .. }
            | Expr::SendMethod { recv: a, .. }
            | Expr::SetInstVar { value: a, .. }
            | Expr::Assert(a)
            | Expr::Attributed { expr: a, .. } => self.collect_expr(*a, deg),
            Expr::Record { base, fields } => {
                if let Some(b) = base {
                    self.collect_expr(*b, deg)?;
                }
                for rf in fields {
                    if let Some(v) = rf.value {
                        self.collect_expr(v, deg)?;
                    } else if rf.field.module_path.is_none() {
                        self.record_unqualified_value(rf.field.name.as_str(), deg);
                    }
                }
                Ok(())
            }
            Expr::Index {
                op_module_path,
                base,
                indices,
                assign,
                ..
            } => {
                if let Some(mp) = op_module_path {
                    self.record_mod_path(mp, deg);
                }
                self.collect_expr(*base, deg)?;
                for &i in indices {
                    self.collect_expr(i, deg)?;
                }
                assign.map_or(Ok(()), |a| self.collect_expr(a, deg))
            }
            Expr::Array { elems, .. } => elems.iter().try_for_each(|e| self.collect_expr(*e, deg)),
            Expr::For {
                var,
                start,
                finish,
                body,
                ..
            } => self.collect_for_expr(var.as_ref(), (*start, *finish, *body), deg),
            Expr::CloneObject(updates) => updates
                .iter()
                .try_for_each(|(_, ue)| self.collect_expr(*ue, deg)),
            Expr::ImmediateObject(obody) => self.collect_immediate_obj(obody, deg),
            Expr::PackModule { expr, .. } => self.collect_mod_expr(*expr, deg),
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

    /// Collects `module rec` peer references across a `for var = start to/downto finish do body done` loop.
    ///
    /// # Arguments
    /// * `var` - Optional loop binder identifier.
    /// * `bounds_and_body` - Triple `(start_expr, finish_expr, body_expr)`.
    /// * `deg` - Active [`RecAccessDegree`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid AST handles.
    fn collect_for_expr(
        &mut self,
        var: Option<&olang_types::compiler::LowerIdent>,
        bounds_and_body: (
            olang_types::compiler::ExprId,
            olang_types::compiler::ExprId,
            olang_types::compiler::ExprId,
        ),
        deg: RecAccessDegree,
    ) -> OlangResult<()> {
        let (start, finish, body) = bounds_and_body;
        self.collect_expr(start, deg)?;
        self.collect_expr(finish, deg)?;
        let saved = self.shadowed_values.clone();
        if let Some(v) = var {
            self.shadowed_values.insert(v.as_str().to_owned());
        }
        let res = self.collect_expr(body, deg);
        self.shadowed_values = saved;
        res
    }

    /// Collects `module rec` peer references inside a `let* ... and+ ... in ...` expression.
    ///
    /// # Arguments
    /// * `let_op` - `(first, ands, body)` components.
    /// * `deg` - Active [`RecAccessDegree`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid AST handles.
    fn collect_let_op(
        &mut self,
        let_op: (
            &olang_syntax::ast::LetOpBinding,
            &[(String, olang_syntax::ast::LetOpBinding)],
            olang_types::compiler::ExprId,
        ),
        deg: RecAccessDegree,
    ) -> OlangResult<()> {
        let (first, ands, body) = let_op;
        let saved = self.shadowed_values.clone();
        let f_deg = if first.params.is_empty() {
            deg
        } else {
            deg.enter_delay()
        };
        self.collect_expr(first.expr, f_deg)?;
        for (_, ab) in ands {
            let a_deg = if ab.params.is_empty() {
                deg
            } else {
                deg.enter_delay()
            };
            self.collect_expr(ab.expr, a_deg)?;
        }
        record_pat_shadows(self.ast, first.pat, &mut self.shadowed_values)?;
        for (_, ab) in ands {
            record_pat_shadows(self.ast, ab.pat, &mut self.shadowed_values)?;
        }
        let res = self.collect_expr(body, deg);
        self.shadowed_values = saved;
        res
    }

    /// Collects `module rec` peer references inside match/try/cases arms.
    ///
    /// # Arguments
    /// * `arms` - Slice of [`olang_syntax::ast::MatchArm`]s.
    /// * `deg` - Active [`RecAccessDegree`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid AST handles.
    fn collect_match_arms(
        &mut self,
        arms: &[olang_syntax::ast::MatchArm],
        deg: RecAccessDegree,
    ) -> OlangResult<()> {
        for arm in arms {
            let saved = self.shadowed_values.clone();
            record_pat_shadows(self.ast, arm.pat, &mut self.shadowed_values)?;
            if let Some(g) = arm.guard {
                self.collect_expr(g, deg)?;
            }
            if let olang_syntax::ast::MatchRhs::Expr(e) = arm.rhs {
                self.collect_expr(e, deg)?;
            }
            self.shadowed_values = saved;
        }
        Ok(())
    }

    /// Collects `module rec` peer references inside a local `let module` / `let open` / `let class` item.
    ///
    /// # Arguments
    /// * `item` - [`LocalDeclItem`].
    /// * `deg` - Active [`RecAccessDegree`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid AST handles.
    fn collect_local_item(
        &mut self,
        item: &LocalDeclItem,
        deg: RecAccessDegree,
    ) -> OlangResult<()> {
        match item {
            LocalDeclItem::Module(mb) => {
                let m_deg = if mb.params.is_empty() {
                    deg
                } else {
                    deg.enter_delay()
                };
                self.collect_mod_expr(mb.expr, m_deg)
            }
            LocalDeclItem::Open { expr, .. } => self.collect_open_mod_expr(*expr, deg),
            LocalDeclItem::Class(cdecls) => {
                for cd in cdecls {
                    self.collect_class_decl(cd, deg)?;
                }
                Ok(())
            }
            LocalDeclItem::Type { .. }
            | LocalDeclItem::ModuleType { .. }
            | LocalDeclItem::ClassType(_)
            | LocalDeclItem::Exception(_) => Ok(()),
        }
    }

    /// Collects `module rec` peer references inside an immediate `object ... end` body.
    ///
    /// # Arguments
    /// * `obody` - [`olang_syntax::ast::ObjectBody`].
    /// * `deg` - Active [`RecAccessDegree`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid AST handles.
    fn collect_immediate_obj(
        &mut self,
        obody: &olang_syntax::ast::ObjectBody,
        deg: RecAccessDegree,
    ) -> OlangResult<()> {
        let saved = self.shadowed_values.clone();
        if let Some(sp) = obody.self_pat {
            record_pat_shadows(self.ast, sp, &mut self.shadowed_values)?;
        }
        for f in &obody.fields {
            self.collect_class_field(f, deg)?;
        }
        self.shadowed_values = saved;
        Ok(())
    }

    /// Collects `module rec` peer references inside a single [`ClassField`].
    ///
    /// # Arguments
    /// * `field` - [`ClassField`].
    /// * `deg` - Active [`RecAccessDegree`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid AST handles.
    fn collect_class_field(&mut self, field: &ClassField, deg: RecAccessDegree) -> OlangResult<()> {
        match field {
            ClassField::Inherit { class_expr, .. } => {
                self.collect_class_expr(*class_expr, deg.as_class_access())?;
            }
            ClassField::Val { init: Some(e), .. } | ClassField::Initializer(e) => {
                self.collect_expr(*e, deg)?;
            }
            ClassField::Method { body: Some(e), .. } => {
                self.collect_expr(*e, deg.enter_delay())?;
            }
            ClassField::Attributed { field: sub, .. } => {
                self.collect_class_field(sub, deg)?;
            }
            ClassField::Val { init: None, .. }
            | ClassField::Method { body: None, .. }
            | ClassField::Constraint(..)
            | ClassField::FloatingAttr(_)
            | ClassField::Extension { .. } => {}
        }
        Ok(())
    }
}

/// Records all value variable names bound inside `pat_id` into `shadows`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `pat_id` - Root [`olang_types::compiler::PatId`].
/// * `shadows` - Mutable set of shadowed value names.
///
/// # Errors
/// Returns [`OlangError`] on invalid AST handles.
fn record_pat_shadows(
    ast: &AstArena,
    pat_id: olang_types::compiler::PatId,
    shadows: &mut BTreeSet<String>,
) -> OlangResult<()> {
    use olang_syntax::ast::Pattern;
    match &ast.get(pat_id)?.kind {
        Pattern::Var(vname) => {
            shadows.insert(value_name_key(vname));
        }
        Pattern::Alias { pat, alias } => {
            shadows.insert(alias.as_str().to_owned());
            record_pat_shadows(ast, *pat, shadows)?;
        }
        Pattern::Tuple { items, .. } => {
            for (_, p) in items {
                record_pat_shadows(ast, *p, shadows)?;
            }
        }
        Pattern::Construct { ctor, arg, .. } => {
            if let ConstructorHead::Cons(hd, tl) = ctor {
                record_pat_shadows(ast, *hd, shadows)?;
                record_pat_shadows(ast, *tl, shadows)?;
            }
            if let Some(a) = arg {
                record_pat_shadows(ast, *a, shadows)?;
            }
        }
        Pattern::PolyVariant { arg: Some(a), .. }
        | Pattern::Constraint { pat: a, .. }
        | Pattern::Attributed { pat: a, .. }
        | Pattern::Lazy(a)
        | Pattern::Exception(a)
        | Pattern::Open { pat: a, .. } => record_pat_shadows(ast, *a, shadows)?,
        Pattern::Record { fields, .. } => {
            for rf in fields {
                if let Some(sub) = rf.pat {
                    record_pat_shadows(ast, sub, shadows)?;
                } else {
                    shadows.insert(rf.field.name.as_str().to_owned());
                }
            }
        }
        Pattern::Array { elems, .. } => {
            for e in elems {
                record_pat_shadows(ast, *e, shadows)?;
            }
        }
        Pattern::Or { left, right }
        | Pattern::Effect {
            eff_pat: left,
            cont_pat: right,
        } => {
            record_pat_shadows(ast, *left, shadows)?;
            record_pat_shadows(ast, *right, shadows)?;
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

/// Emits unused-declaration warnings for unexported structure members sealed by `target_sig`.
///
/// Checks `W32` (`unused-value-declaration`), `W34` (`unused-type-declaration`),
/// `W37` (`unused-constructor`), `W38` (`unused-extension`), `W60` (`unused-module`),
/// and `W69` (`unused-field`) for unexported structure members sealed by `target_sig`
/// that were never referenced inside the implementation.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `impl_sig` - Implementation [`SigId`].
/// * `target_sig` - Sealing interface [`SigId`].
/// * `fallback_span` - Fallback [`SourceSpan`].
///
/// # Errors
/// Returns [`OlangError`] if any triggered unused-item warning is promoted to fatal.
pub fn emit_unexported_struct_unused_warnings(
    tc: &mut TypeChecker<'_>,
    impl_sig: SigId,
    target_sig: SigId,
    fallback_span: SourceSpan,
) -> OlangResult<()> {
    let (SemSig::Structure(impl_body), SemSig::Structure(target_body)) = (
        tc.arena.get_sig(impl_sig)?.clone(),
        tc.arena.get_sig(target_sig)?.clone(),
    ) else {
        return Ok(());
    };
    let exported_ctors: BTreeSet<&str> = target_body
        .ctors
        .keys()
        .map(String::as_str)
        .chain(target_body.ext_ctors.iter().map(|c| c.name.as_str()))
        .collect();
    let exported_fields: BTreeSet<&str> = target_body.fields.keys().map(String::as_str).collect();

    for (vname, ventry) in &impl_body.values {
        if !vname.starts_with('_')
            && !target_body.values.contains_key(vname)
            && ventry
                .symbol_id
                .is_some_and(|sym| !tc.symbols.is_referenced(sym))
        {
            let vspan = impl_body
                .item_spans
                .get(&(2, vname.clone()))
                .copied()
                .unwrap_or(fallback_span);
            tc.emit_warning(
                vspan,
                OcamlWarningNumber::UNUSED_VALUE_DECLARATION,
                format!("unused value {vname}."),
            )?;
        }
    }

    for mname in impl_body.modules.keys() {
        if !mname.starts_with('_') && !target_body.modules.contains_key(mname) {
            let mspan = impl_body
                .item_spans
                .get(&(4, mname.clone()))
                .copied()
                .unwrap_or(fallback_span);
            if find_def_sym_at(tc, Namespace::Module, mname, mspan)
                .is_some_and(|sym| !tc.symbols.is_referenced(sym))
            {
                tc.emit_warning(
                    mspan,
                    OcamlWarningNumber::UNUSED_MODULE,
                    format!("unused module {mname}."),
                )?;
            }
        }
    }

    emit_unexported_ext_and_exn_unused_warnings(tc, &impl_body, &exported_ctors, fallback_span)?;
    emit_unexported_type_unused_warnings(
        tc,
        &impl_body,
        &target_body,
        (&exported_ctors, &exported_fields),
        fallback_span,
    )
}

/// Emits `W38` (`unused-extension`) warnings for unexported extension constructors and exceptions.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `impl_body` - Elaborated implementation [`ModuleSigBody`].
/// * `exported_ctors` - Constructor and exception names exported by the target signature.
/// * `fallback_span` - Fallback [`SourceSpan`].
///
/// # Errors
/// Returns [`OlangError`] if any triggered `W38` warning is promoted to fatal.
fn emit_unexported_ext_and_exn_unused_warnings(
    tc: &mut TypeChecker<'_>,
    impl_body: &ModuleSigBody,
    exported_ctors: &BTreeSet<&str>,
    fallback_span: SourceSpan,
) -> OlangResult<()> {
    for ext_c in &impl_body.ext_ctors {
        if !ext_c.name.starts_with('_') && !exported_ctors.contains(ext_c.name.as_str()) {
            let cspan = impl_body
                .item_spans
                .get(&(3, ext_c.name.clone()))
                .copied()
                .unwrap_or(fallback_span);
            if find_def_sym_by_name(tc, Namespace::Constructor, &ext_c.name)
                .is_some_and(|sym| !tc.symbols.is_referenced(sym))
            {
                tc.emit_warning(
                    cspan,
                    OcamlWarningNumber::UNUSED_EXTENSION,
                    format!("unused extension constructor {}.", ext_c.name),
                )?;
            }
        }
    }

    for item in &impl_body.ordered_items {
        if let SigOrderedItem::Exception(ename) = item
            && !ename.starts_with('_')
            && !exported_ctors.contains(ename.as_str())
        {
            let espan = impl_body
                .item_spans
                .get(&(3, ename.clone()))
                .copied()
                .unwrap_or(fallback_span);
            if find_def_sym_at(tc, Namespace::Constructor, ename, espan)
                .is_some_and(|sym| !tc.symbols.is_referenced(sym))
            {
                tc.emit_warning(
                    espan,
                    OcamlWarningNumber::UNUSED_EXTENSION,
                    format!("unused exception {ename}."),
                )?;
            }
        }
    }
    Ok(())
}

/// Emits `W34`, `W37`, and `W69` unused warnings for unexported types, constructors, and fields.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `impl_body` - Elaborated implementation [`ModuleSigBody`].
/// * `target_body` - Sealing interface [`ModuleSigBody`].
/// * `exported_members` - Pair `(&exported_ctors, &exported_fields)` exported by `target_body`.
/// * `fallback_span` - Fallback [`SourceSpan`].
///
/// # Errors
/// Returns [`OlangError`] if any triggered unused-item warning is promoted to fatal.
fn emit_unexported_type_unused_warnings(
    tc: &mut TypeChecker<'_>,
    impl_body: &ModuleSigBody,
    target_body: &ModuleSigBody,
    exported_members: (&BTreeSet<&str>, &BTreeSet<&str>),
    fallback_span: SourceSpan,
) -> OlangResult<()> {
    for (tname, &tstamp) in &impl_body.types {
        let tspan = impl_body
            .item_spans
            .get(&(1, tname.clone()))
            .copied()
            .unwrap_or(fallback_span);
        let type_exported = target_body.types.contains_key(tname);
        let any_member_used = if let Some(decl) = tc.arena.get_type_decl(tstamp).cloned() {
            check_type_decl_member_usage(tc, &decl.kind, exported_members, tspan)?
        } else {
            false
        };
        if !type_exported
            && !tname.starts_with('_')
            && !any_member_used
            && find_def_sym_at(tc, Namespace::Type, tname, tspan)
                .is_some_and(|sym| !tc.symbols.is_referenced(sym))
        {
            tc.emit_warning(
                tspan,
                OcamlWarningNumber::UNUSED_TYPE_DECLARATION,
                format!("unused type {tname}."),
            )?;
        }
    }
    Ok(())
}

/// Checks constructor (`W37`) and record-field (`W69`) usage for a single type declaration.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `kind` - Semantic [`SemTypeKind`] of the declaration.
/// * `exported_members` - Pair `(&exported_ctors, &exported_fields)` exported by the target signature.
/// * `tspan` - Declaration [`SourceSpan`].
///
/// # Returns
/// `true` if at least one constructor or field is exported or referenced.
///
/// # Errors
/// Returns [`OlangError`] if `W37` or `W69` is promoted to a fatal error.
fn check_type_decl_member_usage(
    tc: &mut TypeChecker<'_>,
    kind: &SemTypeKind,
    exported_members: (&BTreeSet<&str>, &BTreeSet<&str>),
    tspan: SourceSpan,
) -> OlangResult<bool> {
    let (exported_ctors, exported_fields) = exported_members;
    let mut any_member_used = false;
    match kind {
        SemTypeKind::Variant(ctors) => {
            for c in ctors {
                if exported_ctors.contains(c.name.as_str()) {
                    any_member_used = true;
                    continue;
                }
                if let Some(csym) = find_def_sym_by_name(tc, Namespace::Constructor, &c.name) {
                    if tc.symbols.is_referenced(csym) {
                        any_member_used = true;
                    } else if !c.name.starts_with('_') {
                        tc.emit_warning(
                            tspan,
                            OcamlWarningNumber::UNUSED_CONSTRUCTOR,
                            format!("unused constructor {}.", c.name),
                        )?;
                    }
                }
            }
        }
        SemTypeKind::Record(fields) => {
            for f in fields {
                if exported_fields.contains(f.name.as_str()) {
                    any_member_used = true;
                    continue;
                }
                if let Some(fsym) = find_def_sym_at(tc, Namespace::Label, &f.name, tspan) {
                    if tc.symbols.is_referenced(fsym) {
                        any_member_used = true;
                    } else if !f.name.starts_with('_') {
                        tc.emit_warning(
                            tspan,
                            OcamlWarningNumber::UNUSED_FIELD,
                            format!("unused record field {}.", f.name),
                        )?;
                    }
                }
            }
        }
        SemTypeKind::Abstract
        | SemTypeKind::Alias(_)
        | SemTypeKind::Open
        | SemTypeKind::External(_) => {}
    }
    Ok(any_member_used)
}

/// Finds the [`olang_types::compiler::SymbolId`] defined at `span` in `(ns, name)`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `ns` - Target [`Namespace`].
/// * `name` - Identifier string.
/// * `span` - Definition [`SourceSpan`].
///
/// # Returns
/// Matching [`olang_types::compiler::SymbolId`] if found.
fn find_def_sym_at(
    tc: &TypeChecker<'_>,
    ns: Namespace,
    name: &str,
    span: SourceSpan,
) -> Option<olang_types::compiler::SymbolId> {
    let loc = tc.source_map.resolve_offset(span.start());
    tc.symbols
        .defs()
        .iter()
        .rev()
        .find(|d| d.namespace == ns && d.name == name && d.loc.as_ref() == Some(&loc))
        .map(|d| d.id)
}

/// Finds the most recent [`olang_types::compiler::SymbolId`] defined in `(ns, name)`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `ns` - Target [`Namespace`].
/// * `name` - Identifier string.
///
/// # Returns
/// Matching [`olang_types::compiler::SymbolId`] if found.
fn find_def_sym_by_name(
    tc: &TypeChecker<'_>,
    ns: Namespace,
    name: &str,
) -> Option<olang_types::compiler::SymbolId> {
    tc.symbols
        .defs()
        .iter()
        .rev()
        .find(|d| d.namespace == ns && d.name == name)
        .map(|d| d.id)
}

/// Splices all components of `inc` into `dest` (`include M`).
///
/// # Arguments
/// * `dest` - Target [`ModuleSigBody`].
/// * `inc` - Included [`ModuleSigBody`].
fn splice_sig_body(dest: &mut ModuleSigBody, inc: &ModuleSigBody) {
    dest.values.extend(inc.values.clone());
    dest.types.extend(inc.types.clone());
    let mut spliced_ctors = BTreeSet::new();
    for (cname, stack) in &inc.ctor_candidates {
        spliced_ctors.insert(cname.clone());
        for c in stack {
            dest.record_ctor(c.clone());
        }
        if let Some(top_c) = inc.ctors.get(cname) {
            dest.record_ctor(top_c.clone());
        }
    }
    for (cname, c) in &inc.ctors {
        if !spliced_ctors.contains(cname) {
            dest.record_ctor(c.clone());
        }
    }
    let mut spliced_fields = BTreeSet::new();
    for (fname, stack) in &inc.field_candidates {
        spliced_fields.insert(fname.clone());
        for f in stack {
            dest.record_field(f.clone());
        }
        if let Some(top_f) = inc.fields.get(fname) {
            dest.record_field(top_f.clone());
        }
    }
    for (fname, f) in &inc.fields {
        if !spliced_fields.contains(fname) {
            dest.record_field(f.clone());
        }
    }
    dest.ext_ctors.extend(inc.ext_ctors.clone());
    dest.external_decls.extend(inc.external_decls.clone());
    dest.modules.extend(inc.modules.clone());
    dest.mod_types.extend(inc.mod_types.clone());
    dest.classes.extend(inc.classes.clone());
    dest.class_types.extend(inc.class_types.clone());
    dest.ordered_items.extend(inc.ordered_items.clone());
    dest.dynamic_slots.extend(inc.dynamic_slots.clone());
    dest.item_spans.extend(inc.item_spans.clone());
    dest.item_alerts.extend(inc.item_alerts.clone());
    dest.item_docs.extend(inc.item_docs.clone());
    dest.module_aliases.extend(inc.module_aliases.clone());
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
