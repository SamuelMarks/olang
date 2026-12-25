// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Applicative/generative functor stamp substitution and first-class package type refinement.

use super::FunctorSubstSpec;
use super::mod_exprs::retag_decl_owner_stamps;
use super::sig_matching::seal_ascribed_signature;
use crate::types::CtorPayload;
use crate::types::ModuleSigBody;
use crate::types::PolyTagSpec;
use crate::types::SemSig;
use crate::types::SemTypeKind;
use crate::types::SigId;
use crate::types::SigOrderedItem;
use crate::types::Ty;
use crate::types::TypeArena;
use crate::types::TypeDeclInfo;
use crate::types::TypeId;
use crate::types::TypeScheme;
use crate::types::UnboxedFlag;
use olang_error::OlangResult;
use olang_syntax::ast::PrivateFlag;
use olang_types::compiler::StampId;
use std::collections::BTreeMap;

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
/// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
pub(super) fn freshen_functor_param_sig(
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
/// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
pub(super) fn prefix_abstract_types_in_sig(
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
/// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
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
/// Returns [`olang_error::OlangError`] on invalid arena handles.
pub(super) fn mint_functor_structure_stamps(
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
pub(super) fn align_functor_result_param_stamps(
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
pub(super) fn collect_aligned_param_stamps(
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
pub(super) fn rewrite_sig_stamps(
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
/// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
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
/// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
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
/// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
pub(super) fn collect_param_arg_type_subst(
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
/// Returns [`olang_error::OlangError`] on invalid arena handles.
pub(super) fn collect_nested_arg_types(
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
/// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
pub(super) fn rewrite_body_stamps(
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
pub(super) fn try_remap_included_abstract_type(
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
/// Returns [`olang_error::OlangError`] on invalid arena handles.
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
/// Returns [`olang_error::OlangError`] on invalid arena handles.
pub(super) fn rewrite_decl_kind_stamps(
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
/// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
pub(super) fn rewrite_ctor_payload_stamps(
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
/// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
pub(super) fn replace_stamps_in_ty(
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
/// Returns [`olang_error::OlangError`] on invalid arena handles.
pub(super) fn replace_stamps_in_constr(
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
/// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
pub(super) fn replace_stamps_in_obj_row(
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
/// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
pub(super) fn replace_stamps_in_poly_row(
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
/// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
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
/// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
pub fn refine_unpacked_package_sig(
    arena: &mut TypeArena,
    sig_id: SigId,
    constraints: &[(String, TypeId)],
) -> OlangResult<SigId> {
    let constrained = apply_package_constraints_to_sig(arena, sig_id, constraints)?;
    seal_ascribed_signature(arena, constrained, None)
}
