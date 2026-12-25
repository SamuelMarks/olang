// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Module expressions, recursive signature skeletons, functor applications, and unused-item warnings.

use super::functor_subst::{
    freshen_functor_param_sig, prefix_abstract_types_in_sig, refine_unpacked_package_sig,
    rewrite_sig_stamps, substitute_functor_result_sig,
};
use super::mod_types_with::check_mod_type;
use super::sig_matching::{check_sig_subsumption, seal_ascribed_signature};
use super::{FunctorSubstSpec, check_struct_items, sig_err};
use crate::checker::TypeChecker;
use crate::resolve::Namespace;
use crate::types::DynamicSlot;
use crate::types::ModuleSigBody;
use crate::types::SemFunctorParam;
use crate::types::SemSig;
use crate::types::SemTypeKind;
use crate::types::SigId;
use crate::types::SigModuleEntry;
use crate::types::SigOrderedItem;
use crate::types::Ty;
use crate::types::TypeArena;
use crate::types::TypeDeclInfo;
use crate::types::TypeId;
use crate::types::UnboxedFlag;
use crate::unify::UnifyMode;
use crate::unify::span_to_site;
use crate::unify::unify;
use olang_error::OlangResult;
use olang_error::warnings::OcamlWarningNumber;
use olang_syntax::ast::FunctorParam;
use olang_syntax::ast::ModExpr;
use olang_syntax::ast::ModPath;
use olang_syntax::ast::ModType;
use olang_syntax::ast::ModuleBinding;
use olang_syntax::ast::SigItem;
use olang_types::compiler::ModExprId;
use olang_types::compiler::ModTypeId;
use olang_types::compiler::StampId;
use olang_types::compiler::TypeLevel;
use olang_types::span::SourceSpan;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

/// Checks `module rec M1 : S1 and M2 : S2` mutually recursive signature specifications.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `specs` - Slice of `(UpperIdent, ModTypeId)` pairs.
/// * `body` - Mutable [`ModuleSigBody`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid recursive module types.
pub(super) fn check_sig_rec_modules(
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
/// Returns [`olang_error::OlangError`] on invalid AST handles.
pub(super) fn prepopulate_rec_sig_type_skeletons(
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
/// Returns [`olang_error::OlangError`] on invalid arena handles.
pub(super) fn rebind_prepopulated_rec_stamps(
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
/// Returns [`olang_error::OlangError`] on invalid arena handles.
pub(super) fn collect_and_rebind_rec_sig(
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
pub(super) fn retag_decl_owner_stamps(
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
/// Returns [`olang_error::OlangError`] on functor, body, or signature ascription errors.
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
/// Returns [`olang_error::OlangError`] on body or signature subsumption mismatch.
pub(super) fn check_functor_params_and_body(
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
/// Returns [`olang_error::OlangError`] on unbound modules, functor arity/signature mismatch, or ill-typed structures.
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
/// Returns [`olang_error::OlangError`] on arena signature substitution errors.
pub(super) fn instantiate_generative_unit_functor(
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
/// Returns [`olang_error::OlangError`] on non-functor callee, unit/named mismatch, or argument signature mismatch.
pub(super) fn check_functor_apply(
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
/// Returns [`olang_error::OlangError`] if any triggered unused-item warning is promoted to fatal.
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
/// Returns [`olang_error::OlangError`] if any triggered `W38` warning is promoted to fatal.
pub(super) fn emit_unexported_ext_and_exn_unused_warnings(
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
/// Returns [`olang_error::OlangError`] if any triggered unused-item warning is promoted to fatal.
pub(super) fn emit_unexported_type_unused_warnings(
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
/// Returns [`olang_error::OlangError`] if `W37` or `W69` is promoted to a fatal error.
pub(super) fn check_type_decl_member_usage(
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
pub(super) fn find_def_sym_at(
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
pub(super) fn find_def_sym_by_name(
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
