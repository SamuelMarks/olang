// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Module calculus, applicative & generative functors, and `module rec` safety.
//!
//! Implements structures (`struct ... end`), signatures (`sig ... end`), signature ascription with
//! runtime slot-thinning [`crate::types::ModuleCoercion`] witnesses, `include`, `open`, `with type/module =`
//! sharing, `with type/module :=` destructive substitution, `module type of` recovery, applicative
//! vs generative functor applications, Tarjan SCC `module rec` static initialization verification,
//! first-class modules, and OCaml 5.5 module-dependent arrow path substitution.

/// Applicative/generative functor stamp substitution and first-class package type refinement.
mod functor_subst;
/// Module expressions, recursive signature skeletons, functor applications, and unused-item warnings.
mod mod_exprs;
/// Module type elaboration and `with type` / `with module` (`=` and `:=`) constraints.
mod mod_types_with;
/// Tarjan SCC `module rec` static initialization degree analysis and AST dependency walker.
mod rec_modules;
/// Signature subsumption, structure thinning coercions, and ascribed signature sealing.
pub mod sig_matching;

use crate::checker::TypeChecker;
use crate::checker::extract_attr_string_payload;
use crate::classes::check_class_decls;
use crate::classes::check_class_type_decls;
use crate::gadts::check_no_scope_escape;
use crate::resolve::Namespace;
use crate::resolve::mod_type_name_str;
use crate::resolve::value_name_key;
use crate::types::DynamicSlot;
use crate::types::ModuleSigBody;
use crate::types::SemSig;
use crate::types::SemTypeKind;
use crate::types::SigId;
use crate::types::SigModuleEntry;
use crate::types::SigOrderedItem;
use crate::types::SigValueEntry;
use crate::types::TypeDeclInfo;
use crate::unify::generalize;
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_syntax::ast::Attribute;
use olang_syntax::ast::FunctorParam;
use olang_syntax::ast::ModExpr;
use olang_syntax::ast::ModPath;
use olang_syntax::ast::ModType;
use olang_syntax::ast::ModuleBinding;
use olang_syntax::ast::RecModuleBinding;
use olang_syntax::ast::SigItem;
use olang_syntax::ast::StructItem;
use olang_syntax::ast::Variance;
use olang_types::compiler::ModExprId;
use olang_types::compiler::ModTypeId;
use olang_types::compiler::SigItemId;
use olang_types::compiler::StampId;
use olang_types::compiler::StructItemId;
use olang_types::span::SourceSpan;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

use self::functor_subst::prefix_abstract_types_in_sig;
pub use self::functor_subst::{
    apply_package_constraints_to_sig, map_mod_arrow_sig_types, refine_unpacked_package_sig,
    remap_reexported_functor_param_types, substitute_functor_result_sig,
    substitute_mod_arrow_sig_in_ty, substitute_stamp_in_ty,
};
use self::mod_exprs::check_sig_rec_modules;
pub use self::mod_exprs::{
    check_mod_expr, check_module_binding, emit_unexported_struct_unused_warnings, terminal_mod_name,
};
pub use self::mod_types_with::check_mod_type;
use self::mod_types_with::wrap_functor_sig_params;
pub use self::rec_modules::check_rec_modules;
pub use self::sig_matching::check_sig_subsumption;
pub(crate) use self::sig_matching::{
    check_arena_sig_subsumption, check_arena_sig_subsumption_at_site,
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
