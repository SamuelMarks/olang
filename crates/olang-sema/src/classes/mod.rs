// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Objects, classes, diamond multiple inheritance, functional cloning, and `(e :> t)` subtyping.
//!
//! Implements OCaml 5.5.2 immediate objects (`object (self) ... end`), class declarations,
//! multiple-inheritance method/ivar linearization, `private` vs `public` method sealing,
//! `virtual` class instantiation guards, `{< f = v >}` functional updates, and width/depth
//! subtyping coercions `(expr :> target)`.

/// Class expression/signature elaboration, diamond inheritance pass, and object method checking.
mod elaborate;
/// Class `new` instantiation and structural object / polymorphic-variant `:>` subtyping.
mod subtyping;

use crate::checker::TypeChecker;
use crate::resolve::Namespace;
use crate::types::ClassInfo;
use crate::types::ObjRowId;
use crate::types::ObjRowState;
use crate::types::Polarity;
use crate::types::PolyTagSpec;
use crate::types::Ty;
use crate::types::TypeArena;
use crate::types::TypeId;
use crate::types::TypeScheme;
use crate::unify::UnifyMode;
use crate::unify::constructor_param_variance;
use crate::unify::span_to_site;
use crate::unify::unify;
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_syntax::ast::ClassDecl;
use olang_syntax::ast::ClassExpr;
use olang_syntax::ast::ClassTypeDecl;
use olang_syntax::ast::ClosedFlag;
use olang_syntax::ast::MutableFlag;
use olang_syntax::ast::ObjectBody;
use olang_syntax::ast::ParamLabel;
use olang_syntax::ast::PrivateFlag;
use olang_syntax::ast::TypeParam;
use olang_syntax::ast::Variance;
use olang_syntax::ast::VirtualFlag;
use olang_types::compiler::ClassExprId;
use olang_types::compiler::StampId;
use olang_types::compiler::TypeVarId;
use olang_types::span::SourceSpan;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

use self::elaborate::{
    elaborate_class_apply, elaborate_class_type, elaborate_object_body, instantiate_class_info,
};
pub use self::subtyping::{check_new_instance, check_subtype};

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
