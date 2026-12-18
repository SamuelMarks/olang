// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Objects, classes, diamond multiple inheritance, functional cloning, and `(e :> t)` subtyping.
//!
//! Implements OCaml 5.5.2 immediate objects (`object (self) ... end`), class declarations,
//! multiple-inheritance method/ivar linearization, `private` vs `public` method sealing,
//! `virtual` class instantiation guards, `{< f = v >}` functional updates, and width/depth
//! subtyping coercions `(expr :> target)`.

use std::collections::{BTreeMap, BTreeSet};

use olang_error::{OlangError, OlangResult, warnings::OcamlWarningNumber};
use olang_syntax::ast::{
    ClassDecl, ClassExpr, ClassField, ClassSigField, ClassType, ClassTypeDecl, ClosedFlag,
    MutableFlag, ObjectBody, OverrideFlag, ParamLabel, PresenceFlag, PrivateFlag, TypeParam,
    Variance, VirtualFlag,
};
use olang_types::{
    compiler::{ClassExprId, ClassTypeId, StampId, TypeVarId},
    span::SourceSpan,
};

use crate::{
    checker::TypeChecker,
    resolve::Namespace,
    types::{
        ClassInfo, ObjMethodEntry, ObjRowId, ObjRowState, Polarity, PolyTagSpec, PrimTy, Ty,
        TypeArena, TypeId, TypeScheme,
    },
    unify::{UnifyMode, UnifySite, constructor_param_variance, labels_equal, span_to_site, unify},
};

/// Accumulated state while elaborating an `object (self) ... end` body.
#[derive(Clone, Debug)]
struct ElaboratedObject {
    /// Closed external public object [`TypeId`] (containing `Public` methods only).
    public_ty: TypeId,
    /// Public method map.
    public_methods: BTreeMap<String, TypeId>,
    /// Private method map.
    private_methods: BTreeMap<String, TypeId>,
    /// Unimplemented virtual method/ivar names.
    virtual_members: BTreeSet<String>,
    /// Instance variables `(name -> (ty, mutability))`.
    inst_vars: BTreeMap<String, (TypeId, MutableFlag)>,
}

/// Checks an immediate `object (self) ... end` expression, returning its sealed public `< ... >` type.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `body` - Surface [`ObjectBody`].
/// * `span` - Enclosing [`SourceSpan`].
///
/// # Returns
/// Public closed [`TypeId`] of the constructed object.
///
/// # Errors
/// Returns [`OlangError`] if virtual members remain unimplemented or field/method types mismatch.
pub fn check_immediate_object(
    tc: &mut TypeChecker<'_>,
    body: &ObjectBody,
    span: SourceSpan,
) -> OlangResult<TypeId> {
    let elab = elaborate_object_body(tc, body, span, false)?;
    if let Some(virt) = elab.virtual_members.iter().next() {
        let loc = tc.source_map.resolve_offset(span.start());
        return Err(OlangError::TypeMismatch {
            file: loc.file,
            line: loc.line.get(),
            column: loc.column.get(),
            expected_ty: String::from("concrete object"),
            actual_ty: format!("virtual member '{virt}'"),
            detail: format!("immediate object cannot leave virtual member '{virt}' unimplemented"),
        });
    }
    Ok(elab.public_ty)
}

/// Pre-registers the recursive object-type alias placeholder for a `class` declaration.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `name` - Class name.
/// * `param_vars` - Class type parameter [`TypeVarId`]s.
///
/// # Returns
/// Pair `(alias_decl, placeholder_obj_row)`.
fn register_class_obj_placeholder(
    tc: &mut TypeChecker<'_>,
    name: &str,
    param_vars: &[TypeVarId],
) -> (crate::types::TypeDeclInfo, ObjRowId) {
    let obj_alias_stamp = tc.arena.fresh_stamp();
    let (placeholder_row, placeholder_obj_ty) = tc.arena.alloc_obj_row(ObjRowState {
        methods: BTreeMap::new(),
        open_flag: ClosedFlag::Open,
        row_tail: None,
        link: None,
        level: tc.level,
    });
    let alias_decl = crate::types::TypeDeclInfo {
        stamp: obj_alias_stamp,
        display_name: name.to_owned(),
        param_vars: param_vars.to_vec(),
        variances: vec![Variance::Invariant; param_vars.len()],
        injectivities: vec![olang_syntax::ast::InjectivityFlag::NonInjective; param_vars.len()],
        manifest: Some(placeholder_obj_ty),
        kind: crate::types::SemTypeKind::Alias(placeholder_obj_ty),
        private_flag: PrivateFlag::Public,
        unboxed: crate::types::UnboxedFlag::Boxed,
        local_scope_depth: None,
    };
    tc.arena.register_type_decl(alias_decl.clone());
    tc.env.insert_type(name, obj_alias_stamp, None);
    (alias_decl, placeholder_row)
}

/// Pre-registered peer header for two-pass `class ... and ...` / `class type ... and ...` knot-tying.
struct PreRegisteredClassPeer {
    /// Class or class-type [`StampId`].
    class_stamp: StampId,
    /// Companion object-type alias [`crate::types::TypeDeclInfo`] in the `Types` namespace.
    obj_alias_decl: crate::types::TypeDeclInfo,
    /// Open placeholder [`ObjRowId`] linked once the class body is elaborated.
    placeholder_row: ObjRowId,
    /// Placeholder constructor [`TypeId`] unified once `constructor_ty` is finalized.
    placeholder_ctor_ty: TypeId,
    /// Formal bracketed `[ 'a ]` [`TypeVarId`]s paired with surface names and [`TypeId`]s.
    param_bindings: Vec<(Option<String>, TypeVarId, TypeId)>,
}

/// Pre-registers a class or class-type header placeholder for mutual recursion.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `name` - Declared class or class-type name.
/// * `params` - Formal bracketed [`TypeParam`] slice.
/// * `virtual_flag` - Declared [`VirtualFlag`].
/// * `register_as_class` - `true` to also bind the `Class` namespace.
///
/// # Returns
/// [`PreRegisteredClassPeer`] holding placeholder stamps, object row, and parameter bindings.
fn preregister_class_peer(
    tc: &mut TypeChecker<'_>,
    name: &str,
    params: &[TypeParam],
    virtual_flag: VirtualFlag,
    register_as_class: bool,
) -> PreRegisteredClassPeer {
    let mut param_bindings = Vec::with_capacity(params.len());
    let mut param_vars = Vec::with_capacity(params.len());
    for p in params {
        let (v, ty) = tc.arena.fresh_var(tc.level);
        param_bindings.push((p.name.clone(), v, ty));
        param_vars.push(v);
    }
    let (obj_alias_decl, placeholder_row) = register_class_obj_placeholder(tc, name, &param_vars);
    let class_stamp = tc.arena.fresh_stamp();
    let (_, placeholder_ctor_ty) = tc.arena.fresh_var(tc.level);
    let pre_info = ClassInfo {
        stamp: class_stamp,
        name: name.to_owned(),
        type_params: param_vars,
        virtual_flag,
        constructor_ty: placeholder_ctor_ty,
        public_methods: BTreeMap::new(),
        private_methods: BTreeMap::new(),
        virtual_members: BTreeSet::new(),
        inst_vars: BTreeMap::new(),
    };
    tc.env.insert_class_type(pre_info.clone(), None);
    if register_as_class {
        tc.env.insert_class(pre_info, None);
    }
    PreRegisteredClassPeer {
        class_stamp,
        obj_alias_decl,
        placeholder_row,
        placeholder_ctor_ty,
        param_bindings,
    }
}

/// Populates `tc.type_var_env` with a pre-registered peer's formal type parameter bindings.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `peer` - Pre-registered [`PreRegisteredClassPeer`].
///
/// # Returns
/// Ordered [`TypeVarId`] vector for the peer's type parameters.
fn activate_peer_type_params(
    tc: &mut TypeChecker<'_>,
    peer: &PreRegisteredClassPeer,
) -> Vec<TypeVarId> {
    tc.type_var_env.clear();
    let mut param_vars = Vec::with_capacity(peer.param_bindings.len());
    for (name_opt, v, ty) in &peer.param_bindings {
        if let Some(name) = name_opt {
            tc.type_var_env.insert(name.clone(), *ty);
        }
        param_vars.push(*v);
    }
    param_vars
}

/// Resolves pre-registered class parameter bindings to their live canonical [`TypeVarId`]s after unification.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `bindings` - Pre-registered `(name_opt, orig_var, var_ty)` slice.
///
/// # Returns
/// Canonical [`TypeVarId`] vector aligned with `bindings`.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn canonicalize_peer_param_vars(
    arena: &TypeArena,
    bindings: &[(Option<String>, TypeVarId, TypeId)],
) -> OlangResult<Vec<TypeVarId>> {
    let mut out = Vec::with_capacity(bindings.len());
    for &(_, orig_v, v_ty) in bindings {
        let root = arena.repr(v_ty)?;
        if let Ty::Var(canon_v) = arena.get(root)? {
            out.push(*canon_v);
        } else {
            out.push(orig_v);
        }
    }
    Ok(out)
}

/// Links a pre-registered open object row placeholder to the finalized object row of `ctor_obj_ty`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `placeholder_row` - Pre-registered [`ObjRowId`] to redirect.
/// * `ctor_obj_ty` - Elaborated object [`TypeId`] (when `Ty::Object`).
///
/// # Errors
/// Returns [`OlangError`] if `ctor_obj_ty` or `placeholder_row` is invalid in `tc.arena`.
fn link_peer_placeholder_obj_row(
    tc: &mut TypeChecker<'_>,
    placeholder_row: ObjRowId,
    ctor_obj_ty: TypeId,
) -> OlangResult<()> {
    if let Ty::Object(target_row) = tc.arena.get(ctor_obj_ty)?.clone() {
        tc.arena.set_obj_row(
            placeholder_row,
            ObjRowState {
                methods: BTreeMap::new(),
                open_flag: ClosedFlag::Open,
                row_tail: None,
                link: Some(target_row),
                level: tc.level,
            },
        )?;
    }
    Ok(())
}

/// Elaborates a group of mutually recursive `class ... and ...` declarations in two passes.
///
/// Pass 1 pre-registers every peer's object type alias and constructor placeholder so mutually
/// recursive `new peer` and `(x : peer)` references resolve cleanly; Pass 2 elaborates bodies,
/// checks/infers `[+'a, -'b]` parameter variances, and seals ascribed `class c : ct` signatures.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `decls` - Slice of [`ClassDecl`]s.
/// * `local_scope` - Whether declared via OCaml 5.5 `let class ... in`.
///
/// # Returns
/// Elaborated [`ClassInfo`] descriptors for all declared classes.
///
/// # Errors
/// Returns [`OlangError`] on unimplemented virtual methods, variance violations, or type errors.
pub(crate) fn check_class_decls(
    tc: &mut TypeChecker<'_>,
    decls: &[ClassDecl],
    local_scope: bool,
) -> OlangResult<Vec<ClassInfo>> {
    let _ = local_scope;
    let peers: Vec<PreRegisteredClassPeer> = decls
        .iter()
        .map(|decl| {
            preregister_class_peer(
                tc,
                decl.name.as_str(),
                &decl.params,
                decl.virtual_flag,
                true,
            )
        })
        .collect();

    let mut out = Vec::with_capacity(decls.len());
    for (decl, peer) in decls.iter().zip(peers) {
        tc.env.push_scope();
        let param_vars = activate_peer_type_params(tc, &peer);
        let mut term_domains: Vec<(ParamLabel, TypeId)> = Vec::new();
        for param in &decl.term_params {
            if let Some((lbl, dom_ty)) = tc.bind_func_param(param)? {
                term_domains.push((lbl, dom_ty));
            }
        }

        let mut info = elaborate_class_expr(
            tc,
            decl.body,
            decl.name.as_str(),
            decl.virtual_flag,
            &param_vars,
        )?;
        let ascribed_sig_info = if let Some(sig_ct_id) = decl.sig_ty {
            Some(elaborate_class_type(
                tc,
                sig_ct_id,
                decl.name.as_str(),
                decl.virtual_flag,
                &param_vars,
            )?)
        } else {
            None
        };
        tc.env.pop_scope();
        tc.env
            .insert_type(decl.name.as_str(), peer.obj_alias_decl.stamp, None);

        validate_concrete_and_ascribed_class(tc, decl, &mut info, ascribed_sig_info)?;
        link_peer_placeholder_obj_row(tc, peer.placeholder_row, info.constructor_ty)?;

        let mut ctor_ty = info.constructor_ty;
        for (lbl, dom) in term_domains.into_iter().rev() {
            ctor_ty = tc.arena.alloc(Ty::Arrow {
                label: lbl,
                domain: dom,
                codomain: ctor_ty,
            });
        }
        let site = span_to_site(tc.source_map, decl.span);
        unify(
            tc.arena,
            peer.placeholder_ctor_ty,
            ctor_ty,
            UnifyMode::Standard,
            &site,
        )?;

        let canon_params = canonicalize_peer_param_vars(tc.arena, &peer.param_bindings)?;
        let final_info = ClassInfo {
            stamp: peer.class_stamp,
            type_params: canon_params,
            constructor_ty: ctor_ty,
            ..info
        };
        infer_and_check_class_variances(
            tc,
            &decl.params,
            &final_info,
            peer.obj_alias_decl,
            decl.span,
        )?;

        let sym = tc.symbols.record_def(
            Namespace::Class,
            decl.name.as_str(),
            Some(tc.source_map.resolve_offset(decl.span.start())),
            Some(TypeScheme {
                vars: final_info.type_params.clone(),
                body: final_info.constructor_ty,
            }),
        );
        tc.env.insert_class(final_info.clone(), Some(sym));
        tc.env.insert_class_type(final_info.clone(), Some(sym));
        out.push(final_info);
    }
    Ok(out)
}

/// Validates concrete virtual-member checks and `class c : ct = ...` signature conformance/sealing.
///
/// # Arguments
/// * `tc` - Mutable [`TypeChecker`].
/// * `decl` - Surface [`ClassDecl`].
/// * `info` - Mutable elaborated [`ClassInfo`].
/// * `ascribed_sig_info` - Optional elaborated `decl.sig_ty` [`ClassInfo`].
///
/// # Errors
/// Returns [`OlangError::TypeMismatch`] on unimplemented virtual members or incompatible signature.
fn validate_concrete_and_ascribed_class(
    tc: &mut TypeChecker<'_>,
    decl: &ClassDecl,
    info: &mut ClassInfo,
    ascribed_sig_info: Option<ClassInfo>,
) -> OlangResult<()> {
    if decl.virtual_flag == VirtualFlag::Concrete
        && let Some(vname) = info.virtual_members.iter().next()
    {
        let loc = tc.source_map.resolve_offset(decl.span.start());
        return Err(OlangError::TypeMismatch {
            file: loc.file,
            line: loc.line.get(),
            column: loc.column.get(),
            expected_ty: String::from("concrete class"),
            actual_ty: format!("virtual member '{vname}'"),
            detail: format!(
                "non-virtual class '{}' has virtual member '{vname}'",
                decl.name.as_str()
            ),
        });
    }
    if let Some(sig_info) = ascribed_sig_info {
        let site = span_to_site(tc.source_map, decl.span);
        check_subtype(
            tc.arena,
            info.constructor_ty,
            sig_info.constructor_ty,
            &site,
        )?;
        *info = sig_info;
    }
    Ok(())
}

/// Elaborates `class type ... and ...` or `.mli` `class ... : ct` declarations in two passes.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `decls` - Slice of [`ClassTypeDecl`]s.
/// * `register_as_class` - `true` for `.mli` `SigItem::Class` (also binds `Classes` namespace).
///
/// # Returns
/// Vector of elaborated [`ClassInfo`]s.
///
/// # Errors
/// Returns [`OlangError`] on invalid class signature references or variance errors.
pub(crate) fn check_class_type_decls(
    tc: &mut TypeChecker<'_>,
    decls: &[ClassTypeDecl],
    register_as_class: bool,
) -> OlangResult<Vec<ClassInfo>> {
    let peers: Vec<PreRegisteredClassPeer> = decls
        .iter()
        .map(|decl| {
            preregister_class_peer(
                tc,
                decl.name.as_str(),
                &decl.params,
                decl.virtual_flag,
                register_as_class,
            )
        })
        .collect();

    let mut out = Vec::with_capacity(decls.len());
    for (decl, peer) in decls.iter().zip(peers) {
        let param_vars = activate_peer_type_params(tc, &peer);
        let raw_info = elaborate_class_type(
            tc,
            decl.body,
            decl.name.as_str(),
            decl.virtual_flag,
            &param_vars,
        )?;
        let canon_params = canonicalize_peer_param_vars(tc.arena, &peer.param_bindings)?;
        let info = ClassInfo {
            stamp: peer.class_stamp,
            type_params: canon_params,
            ..raw_info
        };
        link_peer_placeholder_obj_row(tc, peer.placeholder_row, info.constructor_ty)?;
        let site = span_to_site(tc.source_map, decl.span);
        unify(
            tc.arena,
            peer.placeholder_ctor_ty,
            info.constructor_ty,
            UnifyMode::Standard,
            &site,
        )?;
        infer_and_check_class_variances(tc, &decl.params, &info, peer.obj_alias_decl, decl.span)?;

        let ns = if register_as_class {
            Namespace::Class
        } else {
            Namespace::ClassType
        };
        let sym = tc.symbols.record_def(
            ns,
            decl.name.as_str(),
            Some(tc.source_map.resolve_offset(decl.span.start())),
            None,
        );
        tc.env.insert_class_type(info.clone(), Some(sym));
        if register_as_class {
            tc.env.insert_class(info.clone(), Some(sym));
        }
        out.push(info);
    }
    Ok(out)
}

/// Infers parameter [`Variance`]s across a class/class-type and verifies explicit `[+'a, -'b]` annotations.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `surface_params` - Declared surface [`TypeParam`] slice.
/// * `info` - Elaborated [`ClassInfo`].
/// * `alias_decl` - Companion object alias [`crate::types::TypeDeclInfo`] to update in `tc.arena`.
/// * `span` - Declaration [`SourceSpan`] for diagnostics.
///
/// # Errors
/// Returns [`OlangError::InvalidVarianceOrInjectivity`] if an explicit `+`/`-`/`+-` variance is violated.
fn infer_and_check_class_variances(
    tc: &mut TypeChecker<'_>,
    surface_params: &[TypeParam],
    info: &ClassInfo,
    mut alias_decl: crate::types::TypeDeclInfo,
    span: SourceSpan,
) -> OlangResult<()> {
    let mut pols: BTreeMap<TypeVarId, (bool, bool)> = info
        .type_params
        .iter()
        .map(|&v| (v, (false, false)))
        .collect();
    for &m_ty in info.public_methods.values() {
        acc_class_ty_polarities(
            tc.arena,
            m_ty,
            Polarity::Covariant,
            &mut pols,
            &mut BTreeSet::new(),
        )?;
    }

    let mut inferred = Vec::with_capacity(info.type_params.len());
    for (idx, (&pv, sp)) in info
        .type_params
        .iter()
        .zip(surface_params.iter())
        .enumerate()
    {
        let (has_pos, has_neg) = pols.get(&pv).copied().unwrap_or((false, false));
        check_declared_class_param_variance(
            tc,
            &info.name,
            idx,
            sp.variance,
            (has_pos, has_neg),
            span,
        )?;
        inferred.push(match (has_pos, has_neg) {
            (false, false) => Variance::Bivariant,
            (true, false) => Variance::Covariant,
            (false, true) => Variance::Contravariant,
            (true, true) => Variance::Invariant,
        });
    }

    tc.arena.set_class_variances(info.stamp, inferred.clone());
    alias_decl.param_vars.clone_from(&info.type_params);
    alias_decl.variances = inferred;
    tc.arena.register_type_decl(alias_decl);
    Ok(())
}

/// Validates a single explicit `[+'a, -'b, +-'c]` class parameter variance against inferred polarities.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `class_name` - Declared class or class-type name.
/// * `idx` - Zero-based parameter index.
/// * `declared` - Declared surface [`Variance`].
/// * `occurrences` - Pair `(has_pos, has_neg)` of polarity occurrences in the class body.
/// * `span` - Declaration [`SourceSpan`] for diagnostics.
///
/// # Errors
/// Returns [`OlangError::InvalidVarianceOrInjectivity`] if `declared` is contradicted by `occurrences`.
fn check_declared_class_param_variance(
    tc: &TypeChecker<'_>,
    class_name: &str,
    idx: usize,
    declared: Variance,
    occurrences: (bool, bool),
    span: SourceSpan,
) -> OlangResult<()> {
    let (has_pos, has_neg) = occurrences;
    match declared {
        Variance::Covariant if has_neg => {
            let loc = tc.source_map.resolve_offset(span.start());
            Err(OlangError::InvalidVarianceOrInjectivity {
                file: loc.file,
                line: loc.line.get(),
                column: loc.column.get(),
                type_name: class_name.to_owned(),
                reason: format!(
                    "covariant '+' class parameter {} occurs in contravariant or invariant position",
                    idx.saturating_add(1)
                ),
            })
        }
        Variance::Contravariant if has_pos => {
            let loc = tc.source_map.resolve_offset(span.start());
            Err(OlangError::InvalidVarianceOrInjectivity {
                file: loc.file,
                line: loc.line.get(),
                column: loc.column.get(),
                type_name: class_name.to_owned(),
                reason: format!(
                    "contravariant '-' class parameter {} occurs in covariant or invariant position",
                    idx.saturating_add(1)
                ),
            })
        }
        Variance::Bivariant if has_pos || has_neg => {
            let loc = tc.source_map.resolve_offset(span.start());
            Err(OlangError::InvalidVarianceOrInjectivity {
                file: loc.file,
                line: loc.line.get(),
                column: loc.column.get(),
                type_name: class_name.to_owned(),
                reason: format!(
                    "bivariant '+-' class parameter {} occurs in class body",
                    idx.saturating_add(1)
                ),
            })
        }
        Variance::Invariant
        | Variance::Covariant
        | Variance::Contravariant
        | Variance::Bivariant => Ok(()),
    }
}

/// Accumulates `(has_pos, has_neg)` occurrences of class type parameters across `ty`.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `ty` - Current [`TypeId`].
/// * `pol` - Enclosing [`Polarity`].
/// * `pols` - Mutable parameter polarity accumulator.
/// * `visited` - Coinductive `(TypeId, u8)` cycle guard.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
fn acc_class_ty_polarities(
    arena: &TypeArena,
    ty: TypeId,
    pol: Polarity,
    pols: &mut BTreeMap<TypeVarId, (bool, bool)>,
    visited: &mut BTreeSet<(TypeId, u8)>,
) -> OlangResult<()> {
    let pol_key = match pol {
        Polarity::Covariant => 0,
        Polarity::Contravariant => 1,
        Polarity::Invariant => 2,
    };
    let root = arena.repr(ty)?;
    if !visited.insert((root, pol_key)) {
        return Ok(());
    }
    match arena.get(root)? {
        Ty::Var(v) => {
            if let Some(entry) = pols.get_mut(v) {
                match pol {
                    Polarity::Covariant => entry.0 = true,
                    Polarity::Contravariant => entry.1 = true,
                    Polarity::Invariant => {
                        entry.0 = true;
                        entry.1 = true;
                    }
                }
            }
            Ok(())
        }
        Ty::Prim(_) | Ty::Skolem(_) => Ok(()),
        Ty::Tuple(items) => {
            for (_, sub) in items {
                acc_class_ty_polarities(arena, *sub, pol, pols, visited)?;
            }
            Ok(())
        }
        Ty::Arrow {
            domain, codomain, ..
        } => {
            acc_class_ty_polarities(arena, *domain, pol.flip(), pols, visited)?;
            acc_class_ty_polarities(arena, *codomain, pol, pols, visited)
        }
        Ty::ModArrow { codomain, .. } => {
            acc_class_ty_polarities(arena, *codomain, pol, pols, visited)
        }
        Ty::Poly(scheme) => acc_class_ty_polarities(arena, scheme.body, pol, pols, visited),
        Ty::Constr { stamp, args, .. } => {
            for (idx, arg) in args.iter().enumerate() {
                let pv = constructor_param_variance(arena, *stamp, idx);
                if pv == Variance::Bivariant {
                    continue;
                }
                let next_pol = match pv {
                    Variance::Covariant | Variance::Bivariant => pol,
                    Variance::Contravariant => pol.flip(),
                    Variance::Invariant => Polarity::Invariant,
                };
                acc_class_ty_polarities(arena, *arg, next_pol, pols, visited)?;
            }
            Ok(())
        }
        Ty::PolyVariant(rid) => {
            let (_, row) = arena.repr_poly_row(*rid)?;
            for spec in row.tags.values() {
                match spec {
                    PolyTagSpec::Nullary => {}
                    PolyTagSpec::Single(p) => {
                        acc_class_ty_polarities(arena, *p, pol, pols, visited)?;
                    }
                    PolyTagSpec::Conjunctive { payloads, .. } => {
                        for p in payloads {
                            acc_class_ty_polarities(arena, *p, pol, pols, visited)?;
                        }
                    }
                }
            }
            Ok(())
        }
        Ty::Object(oid) => {
            let (_, row) = arena.repr_obj_row(*oid)?;
            for entry in row.methods.values() {
                acc_class_ty_polarities(arena, entry.ty, pol, pols, visited)?;
            }
            Ok(())
        }
        Ty::Package { constraints, .. } => {
            for (_, cty) in constraints {
                acc_class_ty_polarities(arena, *cty, Polarity::Invariant, pols, visited)?;
            }
            Ok(())
        }
    }
}

/// Elaborates a [`ClassExprId`] into a [`ClassInfo`].
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `id` - Surface [`ClassExprId`].
/// * `name` - Class name.
/// * `virtual_flag` - Declared [`VirtualFlag`].
/// * `param_vars` - Class type parameter [`TypeVarId`]s.
///
/// # Returns
/// Elaborated [`ClassInfo`].
///
/// # Errors
/// Returns [`OlangError`] on unbound superclasses or body typing errors.
fn elaborate_class_expr(
    tc: &mut TypeChecker<'_>,
    id: ClassExprId,
    name: &str,
    virtual_flag: VirtualFlag,
    param_vars: &[TypeVarId],
) -> OlangResult<ClassInfo> {
    let node = tc.ast.get(id)?.clone();
    match node.kind {
        ClassExpr::Path { args, path } => {
            let base = tc.env.resolve_class(
                tc.arena,
                &path,
                false,
                tc.source_map,
                node.span,
                tc.symbols,
            )?;
            instantiate_class_info(tc, &base, &args, name, virtual_flag, param_vars)
        }
        ClassExpr::Structure(body) => {
            let elab = elaborate_object_body(tc, &body, node.span, true)?;
            Ok(ClassInfo {
                stamp: tc.arena.fresh_stamp(),
                name: name.to_owned(),
                type_params: param_vars.to_vec(),
                virtual_flag,
                constructor_ty: elab.public_ty,
                public_methods: elab.public_methods,
                private_methods: elab.private_methods,
                virtual_members: elab.virtual_members,
                inst_vars: elab.inst_vars,
            })
        }
        ClassExpr::Fun { param, body } => {
            tc.env.push_scope();
            let param_opt = tc.bind_func_param(&param)?;
            let inner = elaborate_class_expr(tc, body, name, virtual_flag, param_vars)?;
            tc.env.pop_scope();
            let ctor_ty = if let Some((lbl, dom)) = param_opt {
                tc.arena.alloc(Ty::Arrow {
                    label: lbl,
                    domain: dom,
                    codomain: inner.constructor_ty,
                })
            } else {
                inner.constructor_ty
            };
            Ok(ClassInfo {
                constructor_ty: ctor_ty,
                ..inner
            })
        }
        ClassExpr::Apply { class_expr, args } => elaborate_class_apply(
            tc,
            class_expr,
            &args,
            (name, virtual_flag, param_vars),
            node.span,
        ),
        ClassExpr::Let {
            rec_flag,
            bindings,
            body,
        } => {
            tc.env.push_scope();
            tc.check_let_bindings(rec_flag, &bindings)?;
            let inner = elaborate_class_expr(tc, body, name, virtual_flag, param_vars)?;
            tc.env.pop_scope();
            Ok(inner)
        }
        ClassExpr::Constraint {
            class_expr,
            class_ty,
        } => {
            let impl_info = elaborate_class_expr(tc, class_expr, name, virtual_flag, param_vars)?;
            let sig_info = elaborate_class_type(tc, class_ty, name, virtual_flag, param_vars)?;
            let site = span_to_site(tc.source_map, node.span);
            check_subtype(
                tc.arena,
                impl_info.constructor_ty,
                sig_info.constructor_ty,
                &site,
            )?;
            Ok(sig_info)
        }
        ClassExpr::Extension {
            name: ext_name,
            payload,
        } => Err(tc.extension_error(ext_name.as_str(), &payload, node.span)),
    }
}

/// Elaborates a term-level class application `ClassExpr::Apply` by peeling constructor arrow arguments.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `class_expr` - Applied [`ClassExprId`].
/// * `args` - Supplied call arguments.
/// * `owner` - Enclosing `(name, virtual_flag, param_vars)` triple.
/// * `span` - Application [`SourceSpan`].
///
/// # Returns
/// Elaborated [`ClassInfo`] with residual `constructor_ty`.
///
/// # Errors
/// Returns [`OlangError`] if `class_expr` is not a class function matching `args`.
fn elaborate_class_apply(
    tc: &mut TypeChecker<'_>,
    class_expr: ClassExprId,
    args: &[olang_syntax::ast::CallArg],
    owner: (&str, VirtualFlag, &[TypeVarId]),
    span: SourceSpan,
) -> OlangResult<ClassInfo> {
    let (name, virtual_flag, param_vars) = owner;
    let mut inner = elaborate_class_expr(tc, class_expr, name, virtual_flag, param_vars)?;
    for call_arg in args {
        let arg_ty = tc.check_expr(call_arg.expr, None)?;
        let (_, res_ty) = tc.arena.fresh_var(tc.level);
        let expected_fn = tc.arena.alloc(Ty::Arrow {
            label: call_arg.label.clone(),
            domain: arg_ty,
            codomain: res_ty,
        });
        let site = span_to_site(tc.source_map, span);
        unify(
            tc.arena,
            inner.constructor_ty,
            expected_fn,
            UnifyMode::Standard,
            &site,
        )?;
        inner.constructor_ty = res_ty;
    }
    Ok(inner)
}

/// Elaborates a [`ClassTypeId`] signature into a [`ClassInfo`].
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `id` - Surface [`ClassTypeId`].
/// * `name` - Class-type name.
/// * `virtual_flag` - Declared [`VirtualFlag`].
/// * `param_vars` - Class type parameters.
///
/// # Returns
/// Elaborated [`ClassInfo`].
///
/// # Errors
/// Returns [`OlangError`] on invalid types or unbound inherited class types.
fn elaborate_class_type(
    tc: &mut TypeChecker<'_>,
    id: ClassTypeId,
    name: &str,
    virtual_flag: VirtualFlag,
    param_vars: &[TypeVarId],
) -> OlangResult<ClassInfo> {
    let node = tc.ast.get(id)?.clone();
    match node.kind {
        ClassType::Path { args, path } => {
            let base = tc.env.resolve_class(
                tc.arena,
                &path,
                true,
                tc.source_map,
                node.span,
                tc.symbols,
            )?;
            instantiate_class_info(tc, &base, &args, name, virtual_flag, param_vars)
        }
        ClassType::Arrow {
            label,
            domain,
            codomain,
        } => {
            let dom_ty = tc.lower_type_expr(domain)?;
            let inner = elaborate_class_type(tc, codomain, name, virtual_flag, param_vars)?;
            let ctor_ty = tc.arena.alloc(Ty::Arrow {
                label,
                domain: dom_ty,
                codomain: inner.constructor_ty,
            });
            Ok(ClassInfo {
                constructor_ty: ctor_ty,
                ..inner
            })
        }
        ClassType::Signature { self_ty, fields } => elaborate_class_sig_body(
            tc,
            self_ty,
            &fields,
            name,
            virtual_flag,
            param_vars,
            node.span,
        ),
        ClassType::Extension {
            name: ext_name,
            payload,
        } => Err(tc.extension_error(ext_name.as_str(), &payload, node.span)),
    }
}

/// Mutable member accumulator while elaborating a `class type` `object ... end` signature body.
#[derive(Default)]
struct ClassSigBodyState {
    /// Public method map `(name -> ty)`.
    public_methods: BTreeMap<String, TypeId>,
    /// Private method map `(name -> ty)`.
    private_methods: BTreeMap<String, TypeId>,
    /// Declared virtual member names not yet made concrete.
    virtual_members: BTreeSet<String>,
    /// Instance variable map `(name -> (ty, mutability))`.
    inst_vars: BTreeMap<String, (TypeId, MutableFlag)>,
}

/// Incorporates a single [`ClassSigField`] into [`ClassSigBodyState`].
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `field` - Surface [`ClassSigField`] to elaborate.
/// * `owner` - Enclosing `(name, virtual_flag, param_vars)` triple.
/// * `span` - Enclosing signature [`SourceSpan`].
/// * `st` - Mutable [`ClassSigBodyState`] accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid inherited class types, type expressions, or constraints.
fn collect_class_sig_field(
    tc: &mut TypeChecker<'_>,
    mut field: &ClassSigField,
    owner: (&str, VirtualFlag, &[TypeVarId]),
    span: SourceSpan,
    st: &mut ClassSigBodyState,
) -> OlangResult<()> {
    let (name, virtual_flag, param_vars) = owner;
    while let ClassSigField::Attributed { field: inner, .. } = field {
        field = inner;
    }
    match field {
        ClassSigField::Inherit(parent_id) => {
            let parent = elaborate_class_type(tc, *parent_id, name, virtual_flag, param_vars)?;
            st.public_methods.extend(parent.public_methods);
            st.private_methods.extend(parent.private_methods);
            st.virtual_members.extend(parent.virtual_members);
            st.inst_vars.extend(parent.inst_vars);
        }
        ClassSigField::Val {
            mutable_flag,
            virtual_flag: vf,
            name: vname,
            ty,
        } => {
            let vty = tc.lower_type_expr(*ty)?;
            st.inst_vars
                .insert(vname.as_str().to_owned(), (vty, *mutable_flag));
            if *vf == VirtualFlag::Virtual {
                st.virtual_members.insert(vname.as_str().to_owned());
            } else {
                st.virtual_members.remove(vname.as_str());
            }
        }
        ClassSigField::Method {
            private_flag,
            virtual_flag: vf,
            name: mname,
            ty,
        } => {
            let mty = tc.lower_type_expr(*ty)?;
            if *private_flag == PrivateFlag::Public {
                st.public_methods.insert(mname.as_str().to_owned(), mty);
            } else {
                st.private_methods.insert(mname.as_str().to_owned(), mty);
            }
            if *vf == VirtualFlag::Virtual {
                st.virtual_members.insert(mname.as_str().to_owned());
            } else {
                st.virtual_members.remove(mname.as_str());
            }
        }
        ClassSigField::Constraint(t1, t2) => {
            let lt1 = tc.lower_type_expr(*t1)?;
            let lt2 = tc.lower_type_expr(*t2)?;
            let site = span_to_site(tc.source_map, span);
            unify(tc.arena, lt1, lt2, UnifyMode::Standard, &site)?;
        }
        ClassSigField::FloatingAttr(_) | ClassSigField::Attributed { .. } => {}
        ClassSigField::Extension {
            name: ext_name,
            payload,
        } => {
            return Err(tc.extension_error(ext_name.as_str(), payload, span));
        }
    }
    Ok(())
}

/// Elaborates a structural `object ... end` [`ClassType::Signature`] body into a [`ClassInfo`].
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `self_ty` - Optional self [`olang_types::compiler::TypeExprId`].
/// * `fields` - [`ClassSigField`] slice.
/// * `name` - Class-type name.
/// * `virtual_flag` - Declared [`VirtualFlag`].
/// * `param_vars` - Class type parameters.
/// * `span` - Signature [`SourceSpan`].
///
/// # Returns
/// Elaborated [`ClassInfo`].
///
/// # Errors
/// Returns [`OlangError`] on invalid inherited class types or constraints.
fn elaborate_class_sig_body(
    tc: &mut TypeChecker<'_>,
    self_ty: Option<olang_types::compiler::TypeExprId>,
    fields: &[ClassSigField],
    name: &str,
    virtual_flag: VirtualFlag,
    param_vars: &[TypeVarId],
    span: SourceSpan,
) -> OlangResult<ClassInfo> {
    let mut st = ClassSigBodyState::default();
    let (self_row, self_open_ty) = tc.arena.alloc_obj_row(ObjRowState {
        methods: BTreeMap::new(),
        open_flag: ClosedFlag::Open,
        row_tail: None,
        link: None,
        level: tc.level,
    });
    if let Some(self_type_id) = self_ty {
        let self_annot = tc.lower_type_expr(self_type_id)?;
        let site = span_to_site(tc.source_map, span);
        unify(
            tc.arena,
            self_annot,
            self_open_ty,
            UnifyMode::Standard,
            &site,
        )?;
    }
    for f in fields {
        collect_class_sig_field(tc, f, (name, virtual_flag, param_vars), span, &mut st)?;
    }
    let row_methods: BTreeMap<String, ObjMethodEntry> = st
        .public_methods
        .iter()
        .map(|(k, &ty)| {
            (
                k.clone(),
                ObjMethodEntry {
                    ty,
                    visibility: PrivateFlag::Public,
                },
            )
        })
        .collect();
    if self_ty.is_some() {
        let (populated_self_row, _) = tc.arena.alloc_obj_row(ObjRowState {
            methods: row_methods.clone(),
            open_flag: ClosedFlag::Open,
            row_tail: None,
            link: None,
            level: tc.level,
        });
        tc.arena.set_obj_row(
            self_row,
            ObjRowState {
                methods: BTreeMap::new(),
                open_flag: ClosedFlag::Open,
                row_tail: None,
                link: Some(populated_self_row),
                level: tc.level,
            },
        )?;
    }
    let (_, public_obj_ty) = tc.arena.alloc_obj_row(ObjRowState {
        methods: row_methods,
        open_flag: ClosedFlag::Closed,
        row_tail: None,
        link: None,
        level: tc.level,
    });
    Ok(ClassInfo {
        stamp: tc.arena.fresh_stamp(),
        name: name.to_owned(),
        type_params: param_vars.to_vec(),
        virtual_flag,
        constructor_ty: public_obj_ty,
        public_methods: st.public_methods,
        private_methods: st.private_methods,
        virtual_members: st.virtual_members,
        inst_vars: st.inst_vars,
    })
}

/// Substitutes bracketed class type arguments `[t1, ...]` into `base`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `base` - Referenced [`ClassInfo`].
/// * `args` - Applied surface type argument IDs.
/// * `name` - Resulting class name.
/// * `virtual_flag` - Resulting [`VirtualFlag`].
/// * `param_vars` - Enclosing parameter [`TypeVarId`]s.
///
/// # Returns
/// Instantiated [`ClassInfo`].
///
/// # Errors
/// Returns [`OlangError`] on type argument lowering errors.
fn instantiate_class_info(
    tc: &mut TypeChecker<'_>,
    base: &ClassInfo,
    args: &[olang_types::compiler::TypeExprId],
    name: &str,
    virtual_flag: VirtualFlag,
    param_vars: &[TypeVarId],
) -> OlangResult<ClassInfo> {
    let mut subst = BTreeMap::new();
    for (&pv, &arg_id) in base.type_params.iter().zip(args.iter()) {
        let arg_ty = tc.lower_type_expr(arg_id)?;
        subst.insert(pv, arg_ty);
    }
    let mut pm = BTreeMap::new();
    let mut om = BTreeMap::new();
    let ctor_ty = tc
        .arena
        .substitute_vars(base.constructor_ty, &subst, &mut pm, &mut om)?;
    let mut pub_m = BTreeMap::new();
    for (k, &mt) in &base.public_methods {
        pub_m.insert(
            k.clone(),
            tc.arena.substitute_vars(mt, &subst, &mut pm, &mut om)?,
        );
    }
    let mut priv_m = BTreeMap::new();
    for (k, &mt) in &base.private_methods {
        priv_m.insert(
            k.clone(),
            tc.arena.substitute_vars(mt, &subst, &mut pm, &mut om)?,
        );
    }
    let mut ivars = BTreeMap::new();
    for (k, &(vt, mf)) in &base.inst_vars {
        ivars.insert(
            k.clone(),
            (tc.arena.substitute_vars(vt, &subst, &mut pm, &mut om)?, mf),
        );
    }
    Ok(ClassInfo {
        stamp: tc.arena.fresh_stamp(),
        name: name.to_owned(),
        type_params: param_vars.to_vec(),
        virtual_flag,
        constructor_ty: ctor_ty,
        public_methods: pub_m,
        private_methods: priv_m,
        virtual_members: base.virtual_members.clone(),
        inst_vars: ivars,
    })
}

/// Mutable accumulator used during Pass 1 of [`elaborate_object_body`].
#[derive(Default)]
struct ObjectPass1State {
    /// Public methods `(name -> ty)`.
    public_methods: BTreeMap<String, TypeId>,
    /// Private methods `(name -> ty)`.
    private_methods: BTreeMap<String, TypeId>,
    /// Still-unimplemented virtual member names.
    virtual_members: BTreeSet<String>,
    /// Instance variables `(name -> (ty, mutability))`.
    inst_vars: BTreeMap<String, (TypeId, MutableFlag)>,
    /// Pre-allocated method slots `(field_idx, name, priv, virt, slot_ty)`.
    method_slots: Vec<(usize, String, PrivateFlag, VirtualFlag, TypeId)>,
    /// Inherited `as super_name` bindings `(name, SymbolId, span)` checked for `W36` (`unused-ancestor`).
    ancestor_binders: Vec<(String, olang_types::compiler::SymbolId, SourceSpan)>,
}

/// Merges inherited instance variables from `parent` into `st`, unifying shared types and emitting `W13`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `override_flag` - `Fresh` (`inherit`) vs `Override` (`inherit!`).
/// * `parent` - Elaborated parent [`ClassInfo`].
/// * `span` - Enclosing [`SourceSpan`].
/// * `st` - Mutable [`ObjectPass1State`].
///
/// # Errors
/// Returns [`OlangError`] if an inherited instance variable type conflicts with a prior definition or `W13` is fatal.
fn merge_inherited_inst_vars_pass1(
    tc: &mut TypeChecker<'_>,
    override_flag: OverrideFlag,
    parent: &ClassInfo,
    span: SourceSpan,
    st: &mut ObjectPass1State,
) -> OlangResult<()> {
    let site = span_to_site(tc.source_map, span);
    for (k, &(vt, mf)) in &parent.inst_vars {
        let was_concrete = st.inst_vars.contains_key(k) && !st.virtual_members.contains(k);
        let parent_concrete = !parent.virtual_members.contains(k);
        if let Some(&(prev_vt, _)) = st.inst_vars.get(k) {
            unify(tc.arena, vt, prev_vt, UnifyMode::Standard, &site)?;
        }
        if override_flag == OverrideFlag::Fresh && was_concrete && parent_concrete {
            tc.emit_warning(
                span,
                OcamlWarningNumber::INSTANCE_VARIABLE_OVERRIDE,
                format!("the instance variable {k} is overridden"),
            )?;
        }
        st.inst_vars.insert(k.clone(), (vt, mf));
        tc.env.insert_inst_var(k.clone(), vt, mf, None);
        tc.env.insert_value(k.clone(), TypeScheme::mono(vt), None);
    }
    Ok(())
}

/// Binds an `inherit ... as super_name` ancestor variable into the object scope and tracks `W36`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `super_name` - Bound ancestor variable identifier.
/// * `parent` - Elaborated parent [`ClassInfo`].
/// * `span` - Enclosing [`SourceSpan`].
/// * `st` - Mutable [`ObjectPass1State`].
fn bind_inherited_ancestor_alias(
    tc: &mut TypeChecker<'_>,
    super_name: &str,
    parent: &ClassInfo,
    span: SourceSpan,
    st: &mut ObjectPass1State,
) {
    let super_entries = merge_internal_methods(&parent.public_methods, &parent.private_methods);
    let (_, super_obj_ty) = tc.arena.alloc_obj_row(ObjRowState {
        methods: super_entries,
        open_flag: ClosedFlag::Open,
        row_tail: None,
        link: None,
        level: tc.level,
    });
    let super_scheme = TypeScheme::mono(super_obj_ty);
    let super_sym = tc.symbols.record_def(
        Namespace::Value,
        super_name,
        Some(tc.source_map.resolve_offset(span.start())),
        Some(super_scheme.clone()),
    );
    tc.env
        .insert_value(super_name, super_scheme, Some(super_sym));
    st.ancestor_binders
        .push((super_name.to_owned(), super_sym, span));
}

/// Incorporates an `inherit [!] class_expr [as super]` field into [`ObjectPass1State`] during Pass 1.
///
/// Enforces `inherit!` override existence, emits `W7` (`method-override`) / `W13` (`instance-variable-override`)
/// on unflagged concrete overrides, and unifies shared instance variable types.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `override_flag` - `Fresh` (`inherit`) vs `Override` (`inherit!`).
/// * `class_expr` - Inherited [`ClassExprId`].
/// * `alias` - Optional `as super_name` binding identifier.
/// * `span` - Enclosing [`SourceSpan`].
/// * `st` - Mutable [`ObjectPass1State`].
///
/// # Errors
/// Returns [`OlangError`] on invalid inherited class elaboration, vacuous `inherit!`, or incompatible `val` types.
fn collect_inherit_field_pass1(
    tc: &mut TypeChecker<'_>,
    override_flag: OverrideFlag,
    class_expr: ClassExprId,
    alias: Option<&str>,
    span: SourceSpan,
    st: &mut ObjectPass1State,
) -> OlangResult<()> {
    let parent = elaborate_class_expr(tc, class_expr, "$super", VirtualFlag::Virtual, &[])?;
    let overrides_method = parent
        .public_methods
        .keys()
        .chain(parent.private_methods.keys())
        .any(|m| st.public_methods.contains_key(m) || st.private_methods.contains_key(m));
    let overrides_val = parent
        .inst_vars
        .keys()
        .any(|v| st.inst_vars.contains_key(v));
    if override_flag == OverrideFlag::Override && !overrides_method && !overrides_val {
        let loc = tc.source_map.resolve_offset(span.start());
        return Err(OlangError::TypeMismatch {
            file: loc.file,
            line: loc.line.get(),
            column: loc.column.get(),
            expected_ty: String::from("inherited class overriding at least one member"),
            actual_ty: String::from("disjoint inherited class"),
            detail: String::from(
                "this inheritance ('inherit!') does not override any method or instance variable",
            ),
        });
    }
    let prior_concrete_members: BTreeSet<String> = st
        .public_methods
        .keys()
        .chain(st.private_methods.keys())
        .chain(st.inst_vars.keys())
        .filter(|m| !st.virtual_members.contains(*m))
        .cloned()
        .collect();
    merge_inherited_inst_vars_pass1(tc, override_flag, &parent, span, st)?;
    let site = span_to_site(tc.source_map, span);
    for (m, &mty) in parent.public_methods.iter().chain(&parent.private_methods) {
        let prev_opt = st
            .public_methods
            .get(m)
            .or_else(|| st.private_methods.get(m))
            .copied();
        let was_concrete = prev_opt.is_some() && !st.virtual_members.contains(m);
        let parent_concrete = !parent.virtual_members.contains(m);
        if let Some(prev_mty) = prev_opt {
            unify(tc.arena, mty, prev_mty, UnifyMode::Standard, &site)?;
        }
        if override_flag == OverrideFlag::Fresh && was_concrete && parent_concrete {
            tc.emit_warning(
                span,
                OcamlWarningNumber::METHOD_OVERRIDE,
                format!("the method {m} is overridden"),
            )?;
        }
    }
    st.public_methods.extend(parent.public_methods.clone());
    st.private_methods.extend(parent.private_methods.clone());
    for m in parent
        .public_methods
        .keys()
        .chain(parent.private_methods.keys())
    {
        if !parent.virtual_members.contains(m) {
            st.virtual_members.remove(m);
        }
    }
    for k in parent.inst_vars.keys() {
        if !parent.virtual_members.contains(k) {
            st.virtual_members.remove(k);
        }
    }
    for vm in &parent.virtual_members {
        if !prior_concrete_members.contains(vm) {
            st.virtual_members.insert(vm.clone());
        }
    }
    if let Some(super_name) = alias {
        bind_inherited_ancestor_alias(tc, super_name, &parent, span, st);
    }
    Ok(())
}

/// Collects a `val [!] [mutable] [virtual] name [: ty] [= init]` field during Pass 1.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `flags` - `(override_flag, mutable_flag, virtual_flag)` modifiers.
/// * `name` - Instance variable identifier.
/// * `ty_and_init` - Optional `(type_annotation, initializer_expr)` pair.
/// * `span` - Enclosing [`SourceSpan`].
/// * `st` - Mutable [`ObjectPass1State`].
///
/// # Errors
/// Returns [`OlangError`] on vacuous `val!`, override type mismatch, or initializer typing error.
fn collect_val_field_pass1(
    tc: &mut TypeChecker<'_>,
    flags: (OverrideFlag, MutableFlag, VirtualFlag),
    name: &str,
    ty_and_init: (
        Option<olang_types::compiler::TypeExprId>,
        Option<olang_types::compiler::ExprId>,
    ),
    span: SourceSpan,
    st: &mut ObjectPass1State,
) -> OlangResult<()> {
    let (override_flag, mutable_flag, virtual_flag) = flags;
    let (ty, init) = ty_and_init;
    let prev_ivar = st.inst_vars.get(name).copied();
    let was_concrete = prev_ivar.is_some() && !st.virtual_members.contains(name);
    if prev_ivar.is_none() && override_flag == OverrideFlag::Override {
        let loc = tc.source_map.resolve_offset(span.start());
        return Err(OlangError::TypeMismatch {
            file: loc.file,
            line: loc.line.get(),
            column: loc.column.get(),
            expected_ty: format!("inherited instance variable '{name}'"),
            actual_ty: format!("fresh 'val! {name}'"),
            detail: format!(
                "the instance variable '{name}' has no previous definition to override ('val!')"
            ),
        });
    }
    if was_concrete && override_flag == OverrideFlag::Fresh && virtual_flag == VirtualFlag::Concrete
    {
        tc.emit_warning(
            span,
            OcamlWarningNumber::INSTANCE_VARIABLE_OVERRIDE,
            format!("the instance variable {name} is overridden"),
        )?;
    }
    let val_ty = if let Some(tid) = ty {
        tc.lower_type_expr(tid)?
    } else if let Some((prev_ty, _)) = prev_ivar {
        prev_ty
    } else {
        tc.arena.fresh_var(tc.level).1
    };
    let site = span_to_site(tc.source_map, span);
    if let Some((prev_ty, _)) = prev_ivar {
        unify(tc.arena, val_ty, prev_ty, UnifyMode::Standard, &site)?;
    }
    if let Some(init_expr) = init {
        let inferred = tc.check_expr(init_expr, Some(val_ty))?;
        unify(tc.arena, inferred, val_ty, UnifyMode::Standard, &site)?;
    }
    if virtual_flag == VirtualFlag::Virtual {
        if !was_concrete {
            st.virtual_members.insert(name.to_owned());
        }
    } else {
        st.virtual_members.remove(name);
    }
    st.inst_vars.insert(name.to_owned(), (val_ty, mutable_flag));
    tc.env.insert_inst_var(name, val_ty, mutable_flag, None);
    tc.env.insert_value(name, TypeScheme::mono(val_ty), None);
    Ok(())
}

/// Pre-allocates a `method [!] [private] [virtual] name` slot during Pass 1.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `idx` - Field index in `body.fields`.
/// * `flags` - `(override_flag, private_flag, virtual_flag)` modifiers.
/// * `name` - Method identifier.
/// * `span` - Enclosing [`SourceSpan`].
/// * `st` - Mutable [`ObjectPass1State`].
///
/// # Errors
/// Returns [`OlangError`] on vacuous `method!` or if `W7` (`method-override`) is promoted to fatal.
fn collect_method_field_pass1(
    tc: &mut TypeChecker<'_>,
    idx: usize,
    flags: (OverrideFlag, PrivateFlag, VirtualFlag),
    name: &str,
    span: SourceSpan,
    st: &mut ObjectPass1State,
) -> OlangResult<()> {
    let (override_flag, private_flag, virtual_flag) = flags;
    let prev_mty = st
        .public_methods
        .get(name)
        .or_else(|| st.private_methods.get(name))
        .copied();
    let was_concrete = prev_mty.is_some() && !st.virtual_members.contains(name);
    if prev_mty.is_none() && override_flag == OverrideFlag::Override {
        let loc = tc.source_map.resolve_offset(span.start());
        return Err(OlangError::TypeMismatch {
            file: loc.file,
            line: loc.line.get(),
            column: loc.column.get(),
            expected_ty: format!("inherited method '{name}'"),
            actual_ty: format!("fresh 'method! {name}'"),
            detail: format!(
                "the method '{name}' has no previous definition to override ('method!')"
            ),
        });
    }
    if was_concrete && override_flag == OverrideFlag::Fresh && virtual_flag == VirtualFlag::Concrete
    {
        tc.emit_warning(
            span,
            OcamlWarningNumber::METHOD_OVERRIDE,
            format!("the method {name} overrides an inherited method"),
        )?;
    }
    let m_ty = prev_mty.unwrap_or_else(|| tc.arena.fresh_var(tc.level).1);
    if private_flag == PrivateFlag::Public {
        st.private_methods.remove(name);
        st.public_methods.insert(name.to_owned(), m_ty);
    } else if !st.public_methods.contains_key(name) {
        st.private_methods.insert(name.to_owned(), m_ty);
    }
    if virtual_flag == VirtualFlag::Virtual {
        st.virtual_members.insert(name.to_owned());
    } else {
        st.virtual_members.remove(name);
    }
    st.method_slots
        .push((idx, name.to_owned(), private_flag, virtual_flag, m_ty));
    Ok(())
}

/// Collects a single [`ClassField`] into [`ObjectPass1State`] during Pass 1.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `idx` - Field index in `body.fields`.
/// * `field` - Surface [`ClassField`].
/// * `span` - Enclosing [`SourceSpan`].
/// * `st` - Mutable [`ObjectPass1State`].
///
/// # Errors
/// Returns [`OlangError`] on invalid inherited class, vacuous `!` override, `val` override type mismatch, or constraint errors.
fn collect_object_field_pass1(
    tc: &mut TypeChecker<'_>,
    idx: usize,
    field: &ClassField,
    span: SourceSpan,
    st: &mut ObjectPass1State,
) -> OlangResult<()> {
    match field {
        ClassField::Inherit {
            override_flag,
            class_expr,
            alias,
        } => collect_inherit_field_pass1(
            tc,
            *override_flag,
            *class_expr,
            alias
                .as_ref()
                .map(olang_types::compiler::LowerIdent::as_str),
            span,
            st,
        ),
        ClassField::Val {
            override_flag,
            mutable_flag,
            virtual_flag,
            name,
            ty,
            init,
        } => collect_val_field_pass1(
            tc,
            (*override_flag, *mutable_flag, *virtual_flag),
            name.as_str(),
            (*ty, *init),
            span,
            st,
        ),
        ClassField::Method {
            override_flag,
            private_flag,
            virtual_flag,
            name,
            ..
        } => collect_method_field_pass1(
            tc,
            idx,
            (*override_flag, *private_flag, *virtual_flag),
            name.as_str(),
            span,
            st,
        ),
        ClassField::Constraint(t1, t2) => {
            let lt1 = tc.lower_type_expr(*t1)?;
            let lt2 = tc.lower_type_expr(*t2)?;
            let site = span_to_site(tc.source_map, span);
            unify(tc.arena, lt1, lt2, UnifyMode::Standard, &site)
        }
        ClassField::Initializer(_) | ClassField::FloatingAttr(_) => Ok(()),
        ClassField::Attributed { field: sub, .. } => {
            collect_object_field_pass1(tc, idx, sub, span, st)
        }
        ClassField::Extension {
            name: ext_name,
            payload,
        } => Err(tc.extension_error(ext_name.as_str(), payload, span)),
    }
}

/// Builds an internal `self`/`super` method table where both public and private methods are accessible.
///
/// # Arguments
/// * `public_methods` - Public method map.
/// * `private_methods` - Private method map.
///
/// # Returns
/// Combined [`ObjMethodEntry`] map.
fn merge_internal_methods(
    public_methods: &BTreeMap<String, TypeId>,
    private_methods: &BTreeMap<String, TypeId>,
) -> BTreeMap<String, ObjMethodEntry> {
    let mut entries = BTreeMap::new();
    for (k, &mt) in public_methods {
        entries.insert(
            k.clone(),
            ObjMethodEntry {
                ty: mt,
                visibility: PrivateFlag::Public,
            },
        );
    }
    for (k, &mt) in private_methods {
        entries.insert(
            k.clone(),
            ObjMethodEntry {
                ty: mt,
                visibility: PrivateFlag::Public,
            },
        );
    }
    entries
}

/// Elaborates an `object (self) ... end` body with two-pass self-recursion & diamond inheritance.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `body` - Surface [`ObjectBody`].
/// * `span` - Enclosing [`SourceSpan`].
/// * `is_class_body` - `true` for extensible `class` bodies (`'self` stays `Open` until `new`), `false` for immediate objects.
///
/// # Returns
/// [`ElaboratedObject`] containing external `public_ty` and member tables.
///
/// # Errors
/// Returns [`OlangError`] on method/ivar typing mismatches.
fn elaborate_object_body(
    tc: &mut TypeChecker<'_>,
    body: &ObjectBody,
    span: SourceSpan,
    is_class_body: bool,
) -> OlangResult<ElaboratedObject> {
    let mut st = ObjectPass1State::default();
    tc.env.push_scope();
    for (idx, field) in body.fields.iter().enumerate() {
        collect_object_field_pass1(tc, idx, field, span, &mut st)?;
    }

    let self_entries = merge_internal_methods(&st.public_methods, &st.private_methods);
    let (_, internal_self_ty) = tc.arena.alloc_obj_row(ObjRowState {
        methods: self_entries,
        open_flag: ClosedFlag::Open,
        row_tail: None,
        link: None,
        level: tc.level,
    });

    let pub_entries: BTreeMap<String, ObjMethodEntry> = st
        .public_methods
        .iter()
        .map(|(k, &mt)| {
            (
                k.clone(),
                ObjMethodEntry {
                    ty: mt,
                    visibility: PrivateFlag::Public,
                },
            )
        })
        .collect();
    let (_, public_ty) = tc.arena.alloc_obj_row(ObjRowState {
        methods: pub_entries.clone(),
        open_flag: ClosedFlag::Closed,
        row_tail: None,
        link: None,
        level: tc.level,
    });
    let public_self_ty = if is_class_body {
        tc.arena
            .alloc_obj_row(ObjRowState {
                methods: pub_entries,
                open_flag: ClosedFlag::Open,
                row_tail: None,
                link: None,
                level: olang_types::compiler::TypeLevel::new(u32::MAX),
            })
            .1
    } else {
        public_ty
    };

    let prev_obj = tc.active_self_ty.replace(public_self_ty);
    let mut self_binder_names = BTreeSet::new();
    let mut self_syms = Vec::new();
    if let Some(self_pat) = body.self_pat {
        let self_span = tc.ast.get(self_pat)?.span;
        let pb = tc.check_pattern(self_pat, public_self_ty, None)?;
        self_binder_names.extend(pb.vars.keys().cloned());
        for (bname, &(_, bsym)) in &pb.vars {
            self_syms.push((bname.clone(), bsym, self_span));
        }
        tc.commit_pat_bindings(&pb);
    }
    let prev_internal = tc
        .active_internal_self
        .replace((self_binder_names, internal_self_ty));

    let methods_res = check_object_methods_and_initializers(tc, body, &st.method_slots, span);
    tc.active_internal_self = prev_internal;
    tc.active_self_ty = prev_obj;
    tc.env.pop_scope();
    methods_res?;

    for (super_name, super_sym, anc_span) in &st.ancestor_binders {
        if !super_name.starts_with('_') && !tc.symbols.is_referenced(*super_sym) {
            tc.emit_warning(
                *anc_span,
                OcamlWarningNumber::UNUSED_ANCESTOR,
                format!("unused ancestor variable {super_name}."),
            )?;
        }
    }
    for (self_name, self_sym, self_span) in &self_syms {
        if !self_name.starts_with('_') && !tc.symbols.is_referenced(*self_sym) {
            tc.emit_warning(
                *self_span,
                OcamlWarningNumber::UNUSED_VAR_STRICT,
                format!("unused variable {self_name}."),
            )?;
        }
    }

    Ok(ElaboratedObject {
        public_ty,
        public_methods: st.public_methods,
        private_methods: st.private_methods,
        virtual_members: st.virtual_members,
        inst_vars: st.inst_vars,
    })
}

/// Checks method signatures/bodies and `initializer` expressions on Pass 2 of [`elaborate_object_body`].
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `body` - Surface [`ObjectBody`].
/// * `method_slots` - Pre-allocated `(field_idx, name, priv, virt, slot_ty)` entries.
/// * `span` - Enclosing [`SourceSpan`].
///
/// # Errors
/// Returns [`OlangError`] on method body or initializer type mismatch.
fn check_object_methods_and_initializers(
    tc: &mut TypeChecker<'_>,
    body: &ObjectBody,
    method_slots: &[(usize, String, PrivateFlag, VirtualFlag, TypeId)],
    span: SourceSpan,
) -> OlangResult<()> {
    let mut slot_iter = method_slots.iter();
    for mut field in &body.fields {
        while let ClassField::Attributed { field: sub, .. } = field {
            field = sub;
        }
        match field {
            ClassField::Method {
                params,
                ty: ty_annot,
                body: mbody,
                ..
            } => {
                let fallback_ty = tc.arena.fresh_var(tc.level).1;
                let slot_ty = slot_iter.next().map_or(fallback_ty, |s| s.4);
                tc.env.push_scope();
                let mut param_tys = Vec::new();
                for p in params {
                    if let Some((lbl, dom)) = tc.bind_func_param(p)? {
                        param_tys.push((lbl, dom));
                    }
                }
                let expected_ret = if let Some(annot) = ty_annot {
                    Some(tc.lower_let_constraint_ty(annot)?)
                } else {
                    None
                };
                let ret_ty = if let Some(expr_id) = mbody {
                    if let Some(exp_ty) = expected_ret {
                        let eroot = tc.arena.repr(exp_ty)?;
                        if let Ty::Poly(pscheme) = tc.arena.get(eroot)?.clone() {
                            crate::ocaml55_typing::check_poly_argument(
                                tc, *expr_id, &pscheme, span,
                            )?;
                        } else {
                            let inferred = tc.check_expr(*expr_id, Some(exp_ty))?;
                            let site = span_to_site(tc.source_map, span);
                            unify(tc.arena, inferred, exp_ty, UnifyMode::Standard, &site)?;
                        }
                        exp_ty
                    } else {
                        tc.check_expr(*expr_id, None)?
                    }
                } else {
                    expected_ret.unwrap_or(fallback_ty)
                };
                tc.env.pop_scope();
                let mut full_m_ty = ret_ty;
                for (lbl, dom) in param_tys.into_iter().rev() {
                    full_m_ty = tc.arena.alloc(Ty::Arrow {
                        label: lbl,
                        domain: dom,
                        codomain: full_m_ty,
                    });
                }
                let site = span_to_site(tc.source_map, span);
                unify(tc.arena, full_m_ty, slot_ty, UnifyMode::Standard, &site)?;
            }
            ClassField::Initializer(init_expr) => {
                let unit_ty = tc.arena.alloc(Ty::Prim(PrimTy::Unit));
                let init_ty = tc.check_expr(*init_expr, Some(unit_ty))?;
                let site = span_to_site(tc.source_map, span);
                unify(tc.arena, init_ty, unit_ty, UnifyMode::Standard, &site)?;
            }
            ClassField::Inherit { .. }
            | ClassField::Val { .. }
            | ClassField::Constraint(_, _)
            | ClassField::FloatingAttr(_)
            | ClassField::Extension { .. }
            | ClassField::Attributed { .. } => {}
        }
    }
    Ok(())
}

/// Checks `new class_path` instantiation, forbidding `virtual` classes!
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `path` - Qualified class path.
/// * `span` - [`SourceSpan`] of `new ...`.
///
/// # Returns
/// Instantiated class constructor [`TypeId`].
///
/// # Errors
/// Returns [`OlangError`] if the class is unbound or `virtual`.
pub fn check_new_instance(
    tc: &mut TypeChecker<'_>,
    path: &olang_syntax::ast::QualIdent<olang_types::compiler::LowerIdent>,
    span: SourceSpan,
) -> OlangResult<TypeId> {
    let info = tc
        .env
        .resolve_class(tc.arena, path, false, tc.source_map, span, tc.symbols)?;
    if info.virtual_flag == VirtualFlag::Virtual || !info.virtual_members.is_empty() {
        let loc = tc.source_map.resolve_offset(span.start());
        return Err(OlangError::TypeMismatch {
            file: loc.file,
            line: loc.line.get(),
            column: loc.column.get(),
            expected_ty: String::from("concrete class"),
            actual_ty: format!("virtual class {}", info.name),
            detail: format!("cannot instantiate virtual class '{}'", info.name),
        });
    }
    let scheme = TypeScheme {
        vars: info.type_params,
        body: info.constructor_ty,
    };
    let inst = tc.arena.instantiate(&scheme, tc.level)?;
    close_self_walk(tc.arena, inst, &info.public_methods, &mut BTreeSet::new())?;
    Ok(inst)
}

/// Recursively seals cloned open `'self` [`crate::types::ObjRowId`]s matching `public_methods` inside `ty`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `ty` - Inspected [`TypeId`].
/// * `public_methods` - Public method table of the instantiated class.
/// * `visited` - Cycle guard set.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
fn close_self_walk(
    arena: &mut TypeArena,
    ty: TypeId,
    public_methods: &BTreeMap<String, TypeId>,
    visited: &mut BTreeSet<TypeId>,
) -> OlangResult<()> {
    let r = arena.repr(ty)?;
    if !visited.insert(r) {
        return Ok(());
    }
    match arena.get(r)?.clone() {
        Ty::Arrow {
            domain, codomain, ..
        } => {
            close_self_walk(arena, domain, public_methods, visited)?;
            close_self_walk(arena, codomain, public_methods, visited)
        }
        Ty::Tuple(items) => {
            for (_, sub) in items {
                close_self_walk(arena, sub, public_methods, visited)?;
            }
            Ok(())
        }
        Ty::Constr { args, .. } => {
            for a in args {
                close_self_walk(arena, a, public_methods, visited)?;
            }
            Ok(())
        }
        Ty::Poly(scheme) => close_self_walk(arena, scheme.body, public_methods, visited),
        Ty::Object(oid) => {
            let (canon, row) = arena.repr_obj_row(oid)?;
            let row_cloned = row.clone();
            if row_cloned.open_flag == ClosedFlag::Open
                && row_cloned.methods.keys().eq(public_methods.keys())
            {
                arena.set_obj_row(
                    canon,
                    ObjRowState {
                        open_flag: ClosedFlag::Closed,
                        ..row_cloned.clone()
                    },
                )?;
            }
            for entry in row_cloned.methods.values() {
                close_self_walk(arena, entry.ty, public_methods, visited)?;
            }
            Ok(())
        }
        Ty::Var(_)
        | Ty::Prim(_)
        | Ty::Skolem(_)
        | Ty::ModArrow { .. }
        | Ty::PolyVariant(_)
        | Ty::Package { .. } => Ok(()),
    }
}

/// Checks structural width and depth subtyping `sub <: sup` for `(expr :> target)` coercions!
///
/// Supports:
/// * Object width & covariant method depth subtyping (`< m1 : sub1; m2 : t2 > <: < m1 : sup1 >`).
/// * Polymorphic variant subset & covariant payload depth subtyping (`` [ `A ] <: [ `A | `B ] ``).
/// * Covariant container depth subtyping (`sub list <: sup list`, `sub option <: sup option`, `sub iarray <: sup iarray`).
/// * Tuple depth subtyping and function arrow contravariant-domain / covariant-codomain subtyping.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `sub` - Subtype [`TypeId`].
/// * `sup` - Supertype [`TypeId`].
/// * `site` - Diagnostic [`UnifySite`].
///
/// # Errors
/// Returns [`OlangError::TypeMismatch`] if `sub` cannot be coerced to `sup`.
pub fn check_subtype(
    arena: &mut TypeArena,
    sub: TypeId,
    sup: TypeId,
    site: &UnifySite,
) -> OlangResult<()> {
    let snap = arena.snapshot();
    let mut visited = BTreeSet::new();
    let res = subtype_inner(arena, sub, sup, site, &mut visited);
    if res.is_err() {
        arena.rollback(snap);
    }
    res
}

/// Coinductive structural subtyping worker.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `sub` - Subtype [`TypeId`].
/// * `sup` - Supertype [`TypeId`].
/// * `site` - Diagnostic [`UnifySite`].
/// * `visited` - Cycle guard set.
///
/// # Errors
/// Returns [`OlangError::TypeMismatch`] if `sub` is not a subtype of `sup`.
fn subtype_inner(
    arena: &mut TypeArena,
    sub: TypeId,
    sup: TypeId,
    site: &UnifySite,
    visited: &mut BTreeSet<(TypeId, TypeId)>,
) -> OlangResult<()> {
    let a = arena.repr(sub)?;
    let b = arena.repr(sup)?;
    if a == b || !visited.insert((a, b)) {
        return Ok(());
    }

    let left = arena.get(a)?.clone();
    let right = arena.get(b)?.clone();

    if let Ty::Constr {
        stamp: sa,
        args: ref aa,
        ..
    } = left
    {
        let same_head = matches!(&right, Ty::Constr { stamp: sb, .. } if *sb == sa);
        if !same_head && let Some(exp_a) = arena.expand_manifest_including_private(sa, aa)? {
            return subtype_inner(arena, exp_a, b, site, visited);
        }
    }
    if let Ty::Constr {
        stamp: sb,
        args: ref ab,
        ..
    } = right
        && let Some(exp_b) = arena.expand_manifest(sb, ab)?
    {
        return subtype_inner(arena, a, exp_b, site, visited);
    }

    if let (Ty::Var(va), Ty::Object(ob)) = (&left, &right) {
        return coerce_unknown_var_to_open_object(arena, a, *va, *ob, site);
    }
    if matches!(left, Ty::Var(_)) || matches!(right, Ty::Var(_)) {
        return unify(arena, a, b, UnifyMode::Standard, site);
    }

    match (left, right) {
        (Ty::Object(oa), Ty::Object(ob)) => subtype_obj_rows(arena, a, b, oa, ob, site, visited),
        (Ty::PolyVariant(ra), Ty::PolyVariant(rb)) => {
            subtype_poly_rows(arena, a, b, ra, rb, site, visited)
        }
        (Ty::Tuple(ia), Ty::Tuple(ib)) if ia.len() == ib.len() => {
            for ((la, ta), (lb, tb)) in ia.iter().zip(ib.iter()) {
                if la != lb {
                    return Err(site.mismatch(arena, a, b, "tuple label mismatch in coercion"));
                }
                subtype_inner(arena, *ta, *tb, site, visited)?;
            }
            Ok(())
        }
        (
            Ty::Arrow {
                label: la,
                domain: da,
                codomain: ca,
            },
            Ty::Arrow {
                label: lb,
                domain: db,
                codomain: cb,
            },
        ) if labels_equal(&la, &lb) => {
            subtype_inner(arena, db, da, site, visited)?;
            subtype_inner(arena, ca, cb, site, visited)
        }
        (
            Ty::ModArrow {
                param_stamp: pa,
                sig_id: sa,
                codomain: ca,
                ..
            },
            Ty::ModArrow {
                sig_id: sb,
                codomain: cb,
                ..
            },
        ) => subtype_mod_arrows(arena, (a, b), (pa, sa, ca), (sb, cb), site, visited),
        (
            Ty::Constr {
                stamp: sa,
                args: aa,
                ..
            },
            Ty::Constr {
                stamp: sb,
                args: ab,
                ..
            },
        ) if sa == sb && aa.len() == ab.len() => {
            subtype_same_head_constr(arena, sa, (&aa, &ab), site, visited)
        }
        _ => unify(arena, a, b, UnifyMode::Standard, site),
    }
}

/// Checks contravariant signature subsumption and dependent codomain subtyping for `Ty::ModArrow`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `ab` - `(sub_ty, sup_ty)` [`TypeId`] pair for diagnostics.
/// * `lhs_arrow` - `(param_stamp, sig_id, codomain)` of the subtype arrow.
/// * `rhs_arrow` - `(sig_id, codomain)` of the supertype arrow.
/// * `site` - Diagnostic [`UnifySite`].
/// * `visited` - Coinductive cycle guard set.
///
/// # Errors
/// Returns [`OlangError`] if `sup_sig` does not subsume `sub_sig` or substituted codomains fail subtyping.
fn subtype_mod_arrows(
    arena: &mut TypeArena,
    ab: (TypeId, TypeId),
    lhs_arrow: (StampId, crate::types::SigId, TypeId),
    rhs_arrow: (crate::types::SigId, TypeId),
    site: &UnifySite,
    visited: &mut BTreeSet<(TypeId, TypeId)>,
) -> OlangResult<()> {
    let (a, b) = ab;
    let (pa, sa, ca) = lhs_arrow;
    let (sb, cb) = rhs_arrow;
    let _ = crate::modules::check_arena_sig_subsumption_at_site(arena, sb, sa, site)
        .map_err(|_| site.mismatch(arena, a, b, "module-dependent parameter signature mismatch"))?;
    let ca_subst = crate::modules::substitute_mod_arrow_sig_in_ty(arena, ca, Some(sa), pa, sb)?;
    subtype_inner(arena, ca_subst, cb, site, visited)
}

/// Checks variance-aware parameter subtyping between two applications of the same type constructor `stamp`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `stamp` - Shared type constructor [`StampId`].
/// * `args` - Pair `(&sub_args, &sup_args)` of equal-length argument slices.
/// * `site` - Diagnostic [`UnifySite`].
/// * `visited` - Coinductive cycle guard set.
///
/// # Errors
/// Returns [`OlangError`] if any parameter violates variance-directed subtyping or unification.
fn subtype_same_head_constr(
    arena: &mut TypeArena,
    stamp: StampId,
    args: (&[TypeId], &[TypeId]),
    site: &UnifySite,
    visited: &mut BTreeSet<(TypeId, TypeId)>,
) -> OlangResult<()> {
    let (aa, ab) = args;
    for (idx, (ta, tb)) in aa.iter().zip(ab.iter()).enumerate() {
        match constructor_param_variance(arena, stamp, idx) {
            Variance::Covariant => subtype_inner(arena, *ta, *tb, site, visited)?,
            Variance::Contravariant => subtype_inner(arena, *tb, *ta, site, visited)?,
            Variance::Invariant => unify(arena, *ta, *tb, UnifyMode::Standard, site)?,
            Variance::Bivariant => {}
        }
    }
    Ok(())
}

/// Coerces an uninstantiated type variable `'a` in `(x :> < m : t >)` into an open object row `< m : t; .. >`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `var_ty` - Source [`TypeId`] wrapping `va`.
/// * `va` - Unbound [`TypeVarId`].
/// * `ob` - Target [`crate::types::ObjRowId`].
/// * `site` - Diagnostic [`UnifySite`].
///
/// # Errors
/// Returns [`OlangError`] on occurs-check or unification failure.
fn coerce_unknown_var_to_open_object(
    arena: &mut TypeArena,
    var_ty: TypeId,
    va: TypeVarId,
    ob: ObjRowId,
    site: &UnifySite,
) -> OlangResult<()> {
    let (lvl, _) = arena.unbound_info(va)?;
    let (_, row_b) = arena.repr_obj_row(ob)?;
    let mut open_methods = BTreeMap::new();
    for (mname, entry_b) in &row_b.methods {
        if entry_b.visibility == PrivateFlag::Public {
            open_methods.insert(
                mname.clone(),
                ObjMethodEntry {
                    ty: entry_b.ty,
                    visibility: PrivateFlag::Public,
                },
            );
        }
    }
    let (_, open_obj_ty) = arena.alloc_obj_row(ObjRowState {
        methods: open_methods,
        open_flag: ClosedFlag::Open,
        row_tail: None,
        link: None,
        level: lvl,
    });
    unify(arena, var_ty, open_obj_ty, UnifyMode::Standard, site)
}

/// Checks object width & depth subtyping `oa <: ob`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `a` - Subtype [`TypeId`].
/// * `b` - Supertype [`TypeId`].
/// * `oa` - Subtype [`crate::types::ObjRowId`].
/// * `ob` - Supertype [`crate::types::ObjRowId`].
/// * `site` - Diagnostic [`UnifySite`].
/// * `visited` - Cycle guard set.
///
/// # Errors
/// Returns [`OlangError::TypeMismatch`] if `oa` lacks a public method of `ob`.
fn subtype_obj_rows(
    arena: &mut TypeArena,
    a: TypeId,
    b: TypeId,
    oa: ObjRowId,
    ob: ObjRowId,
    site: &UnifySite,
    visited: &mut BTreeSet<(TypeId, TypeId)>,
) -> OlangResult<()> {
    let (_, row_a) = arena.repr_obj_row(oa)?;
    let (_, row_b) = arena.repr_obj_row(ob)?;
    let methods_a = row_a.methods.clone();
    let methods_b = row_b.methods.clone();
    for (mname, entry_b) in &methods_b {
        if entry_b.visibility == PrivateFlag::Public {
            let Some(entry_a) = methods_a
                .get(mname)
                .filter(|e| e.visibility == PrivateFlag::Public)
            else {
                return Err(site.mismatch(
                    arena,
                    a,
                    b,
                    format!("subtype object has no method {mname}"),
                ));
            };
            subtype_inner(arena, entry_a.ty, entry_b.ty, site, visited)?;
        }
    }
    Ok(())
}

/// Checks polymorphic variant subset & depth subtyping `ra <: rb`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `a` - Subtype [`TypeId`].
/// * `b` - Supertype [`TypeId`].
/// * `ra` - Subtype [`crate::types::PolyRowId`].
/// * `rb` - Supertype [`crate::types::PolyRowId`].
/// * `site` - Diagnostic [`UnifySite`].
/// * `visited` - Cycle guard set.
///
/// # Errors
/// Returns [`OlangError::TypeMismatch`] if `ra` contains a tag forbidden by `rb`.
fn subtype_poly_rows(
    arena: &mut TypeArena,
    a: TypeId,
    b: TypeId,
    ra: crate::types::PolyRowId,
    rb: crate::types::PolyRowId,
    site: &UnifySite,
    visited: &mut BTreeSet<(TypeId, TypeId)>,
) -> OlangResult<()> {
    let (_, row_a) = arena.repr_poly_row(ra)?;
    let (_, row_b) = arena.repr_poly_row(rb)?;
    let kind_a = row_a.kind;
    let kind_b = row_b.kind;
    let tags_a = row_a.tags.clone();
    let tags_b = row_b.tags.clone();
    let b_closed = matches!(
        kind_b,
        olang_syntax::ast::PolyVariantKind::Exact | olang_syntax::ast::PolyVariantKind::Closed
    );
    if kind_a == olang_syntax::ast::PolyVariantKind::Open && b_closed {
        return Err(site.mismatch(
            arena,
            a,
            b,
            "cannot coerce an open '[> ...]' polymorphic variant into a closed target row",
        ));
    }
    for (tag, spec_a) in &tags_a {
        if let Some(spec_b) = tags_b.get(tag) {
            subtype_poly_tag_specs(arena, (a, b), tag, (spec_a, spec_b), site, visited)?;
        } else if b_closed {
            return Err(site.mismatch(
                arena,
                a,
                b,
                format!("target row does not allow tag(s) `{tag}"),
            ));
        }
    }
    Ok(())
}

/// Checks payload arity and depth subtyping `spec_a <: spec_b` for a shared polymorphic variant tag.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `ab` - `(subtype_ty, supertype_ty)` pair for error reporting.
/// * `tag` - Shared tag name.
/// * `specs` - `(&spec_a, &spec_b)` tag payload specs.
/// * `site` - Diagnostic [`UnifySite`].
/// * `visited` - Coinductive cycle guard set.
///
/// # Errors
/// Returns [`OlangError::TypeMismatch`] on payload arity or payload subtyping mismatch.
fn subtype_poly_tag_specs(
    arena: &mut TypeArena,
    ab: (TypeId, TypeId),
    tag: &str,
    specs: (&PolyTagSpec, &PolyTagSpec),
    site: &UnifySite,
    visited: &mut BTreeSet<(TypeId, TypeId)>,
) -> OlangResult<()> {
    let (a, b) = ab;
    match specs {
        (
            PolyTagSpec::Nullary,
            PolyTagSpec::Nullary
            | PolyTagSpec::Conjunctive {
                empty_present: PresenceFlag::Present,
                ..
            },
        ) => Ok(()),
        (PolyTagSpec::Single(pa), PolyTagSpec::Single(pb)) => {
            subtype_inner(arena, *pa, *pb, site, visited)
        }
        (PolyTagSpec::Single(pa), PolyTagSpec::Conjunctive { payloads: pbs, .. }) => {
            for &pb in pbs {
                subtype_inner(arena, *pa, pb, site, visited)?;
            }
            Ok(())
        }
        (
            PolyTagSpec::Conjunctive {
                empty_present: PresenceFlag::Absent,
                payloads: pas,
            },
            PolyTagSpec::Single(pb),
        ) if pas.len() == 1 => {
            for &pa in pas {
                subtype_inner(arena, pa, *pb, site, visited)?;
            }
            Ok(())
        }
        (
            PolyTagSpec::Conjunctive {
                empty_present: ea,
                payloads: pas,
            },
            PolyTagSpec::Conjunctive {
                empty_present: eb,
                payloads: pbs,
            },
        ) if (*ea == PresenceFlag::Absent || *eb == PresenceFlag::Present)
            && pas.len() == pbs.len() =>
        {
            for (&pa, &pb) in pas.iter().zip(pbs.iter()) {
                subtype_inner(arena, pa, pb, site, visited)?;
            }
            Ok(())
        }
        (
            PolyTagSpec::Nullary,
            PolyTagSpec::Single(_)
            | PolyTagSpec::Conjunctive {
                empty_present: PresenceFlag::Absent,
                ..
            },
        )
        | (PolyTagSpec::Single(_), PolyTagSpec::Nullary)
        | (
            PolyTagSpec::Conjunctive { .. },
            PolyTagSpec::Nullary | PolyTagSpec::Single(_) | PolyTagSpec::Conjunctive { .. },
        ) => Err(site.mismatch(
            arena,
            a,
            b,
            format!("polymorphic variant tag `{tag} payload arity mismatch in coercion"),
        )),
    }
}
