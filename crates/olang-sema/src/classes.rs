// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Objects, classes, diamond multiple inheritance, functional cloning, and `(e :> t)` subtyping.
//!
//! Implements OCaml 5.5.2 immediate objects (`object (self) ... end`), class declarations,
//! multiple-inheritance method/ivar linearization, `private` vs `public` method sealing,
//! `virtual` class instantiation guards, `{< f = v >}` functional updates, and width/depth
//! subtyping coercions `(expr :> target)`.

use std::collections::{BTreeMap, BTreeSet};

use olang_error::{OlangError, OlangResult};
use olang_syntax::ast::{
    ClassDecl, ClassExpr, ClassField, ClassSigField, ClassType, ClassTypeDecl, ClosedFlag,
    MutableFlag, ObjectBody, ParamLabel, PrivateFlag, Variance, VirtualFlag,
};
use olang_types::{
    compiler::{ClassExprId, ClassTypeId, TypeVarId},
    span::SourceSpan,
};

use crate::{
    checker::TypeChecker,
    resolve::Namespace,
    types::{
        ClassInfo, ObjMethodEntry, ObjRowState, PolyTagSpec, PrimTy, Ty, TypeArena, TypeId,
        TypeScheme,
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
/// Pair `(alias_stamp, placeholder_obj_row)`.
fn register_class_obj_placeholder(
    tc: &mut TypeChecker<'_>,
    name: &str,
    param_vars: &[TypeVarId],
) -> (olang_types::compiler::StampId, crate::types::ObjRowId) {
    let obj_alias_stamp = tc.arena.fresh_stamp();
    let (placeholder_row, placeholder_obj_ty) = tc.arena.alloc_obj_row(ObjRowState {
        methods: BTreeMap::new(),
        open_flag: ClosedFlag::Open,
        link: None,
        level: tc.level,
    });
    tc.arena.register_type_decl(crate::types::TypeDeclInfo {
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
    });
    tc.env.insert_type(name, obj_alias_stamp, None);
    (obj_alias_stamp, placeholder_row)
}

/// Elaborates a group of mutually recursive `class ... and ...` declarations.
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
/// Returns [`OlangError`] on unimplemented virtual methods in non-virtual classes or type errors.
pub fn check_class_decls(
    tc: &mut TypeChecker<'_>,
    decls: &[ClassDecl],
    local_scope: bool,
) -> OlangResult<Vec<ClassInfo>> {
    let _ = local_scope;
    let mut out = Vec::with_capacity(decls.len());
    for decl in decls {
        tc.env.push_scope();
        tc.type_var_env.clear();
        let mut param_vars = Vec::with_capacity(decl.params.len());
        for p in &decl.params {
            let (v, ty) = tc.arena.fresh_var(tc.level);
            if let Some(name) = &p.name {
                tc.type_var_env.insert(name.clone(), ty);
            }
            param_vars.push(v);
        }

        let mut term_domains: Vec<(ParamLabel, TypeId)> = Vec::new();
        for param in &decl.term_params {
            if let Some((lbl, dom_ty)) = tc.bind_func_param(param)? {
                term_domains.push((lbl, dom_ty));
            }
        }

        let (obj_alias_stamp, placeholder_row) =
            register_class_obj_placeholder(tc, decl.name.as_str(), &param_vars);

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
            .insert_type(decl.name.as_str(), obj_alias_stamp, None);

        validate_concrete_and_ascribed_class(tc, decl, &mut info, ascribed_sig_info)?;

        if let Ty::Object(target_row) = tc.arena.get(info.constructor_ty)?.clone() {
            tc.arena.set_obj_row(
                placeholder_row,
                ObjRowState {
                    methods: BTreeMap::new(),
                    open_flag: ClosedFlag::Open,
                    link: Some(target_row),
                    level: tc.level,
                },
            )?;
        }

        let mut ctor_ty = info.constructor_ty;
        for (lbl, dom) in term_domains.into_iter().rev() {
            ctor_ty = tc.arena.alloc(Ty::Arrow {
                label: lbl,
                domain: dom,
                codomain: ctor_ty,
            });
        }

        let final_info = ClassInfo {
            constructor_ty: ctor_ty,
            ..info
        };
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

/// Elaborates `class type ...` or `.mli` `class ... : ct` declarations.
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
/// Returns [`OlangError`] on invalid class signature references.
pub fn check_class_type_decls(
    tc: &mut TypeChecker<'_>,
    decls: &[ClassTypeDecl],
    register_as_class: bool,
) -> OlangResult<Vec<ClassInfo>> {
    let mut out = Vec::with_capacity(decls.len());
    for decl in decls {
        tc.type_var_env.clear();
        let mut param_vars = Vec::with_capacity(decl.params.len());
        for p in &decl.params {
            let (v, ty) = tc.arena.fresh_var(tc.level);
            if let Some(name) = &p.name {
                tc.type_var_env.insert(name.clone(), ty);
            }
            param_vars.push(v);
        }
        let obj_alias_stamp = tc.arena.fresh_stamp();
        let (placeholder_row, placeholder_obj_ty) = tc.arena.alloc_obj_row(ObjRowState {
            methods: BTreeMap::new(),
            open_flag: ClosedFlag::Open,
            link: None,
            level: tc.level,
        });
        tc.arena.register_type_decl(crate::types::TypeDeclInfo {
            stamp: obj_alias_stamp,
            display_name: decl.name.as_str().to_owned(),
            param_vars: param_vars.clone(),
            variances: vec![Variance::Invariant; param_vars.len()],
            injectivities: vec![olang_syntax::ast::InjectivityFlag::NonInjective; param_vars.len()],
            manifest: Some(placeholder_obj_ty),
            kind: crate::types::SemTypeKind::Alias(placeholder_obj_ty),
            private_flag: PrivateFlag::Public,
            unboxed: crate::types::UnboxedFlag::Boxed,
            local_scope_depth: None,
        });
        tc.env
            .insert_type(decl.name.as_str(), obj_alias_stamp, None);

        let info = elaborate_class_type(
            tc,
            decl.body,
            decl.name.as_str(),
            decl.virtual_flag,
            &param_vars,
        )?;
        if let Ty::Object(target_row) = tc.arena.get(info.constructor_ty)?.clone() {
            tc.arena.set_obj_row(
                placeholder_row,
                ObjRowState {
                    methods: BTreeMap::new(),
                    open_flag: ClosedFlag::Open,
                    link: Some(target_row),
                    level: tc.level,
                },
            )?;
        }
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
        ClassExpr::Apply { class_expr, args } => {
            let mut inner = elaborate_class_expr(tc, class_expr, name, virtual_flag, param_vars)?;
            for call_arg in &args {
                let arg_ty = tc.check_expr(call_arg.expr, None)?;
                let (_, res_ty) = tc.arena.fresh_var(tc.level);
                let expected_fn = tc.arena.alloc(Ty::Arrow {
                    label: call_arg.label.clone(),
                    domain: arg_ty,
                    codomain: res_ty,
                });
                let site = span_to_site(tc.source_map, node.span);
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
    }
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
    }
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
    let mut public_methods = BTreeMap::new();
    let mut private_methods = BTreeMap::new();
    let mut virtual_members = BTreeSet::new();
    let mut inst_vars = BTreeMap::new();
    if let Some(st) = self_ty {
        let _ = tc.lower_type_expr(st)?;
    }
    for f in fields {
        match f {
            ClassSigField::Inherit(parent_id) => {
                let parent = elaborate_class_type(tc, *parent_id, name, virtual_flag, param_vars)?;
                public_methods.extend(parent.public_methods);
                private_methods.extend(parent.private_methods);
                virtual_members.extend(parent.virtual_members);
                inst_vars.extend(parent.inst_vars);
            }
            ClassSigField::Val {
                mutable_flag,
                virtual_flag: vf,
                name: vname,
                ty,
            } => {
                let vty = tc.lower_type_expr(*ty)?;
                inst_vars.insert(vname.as_str().to_owned(), (vty, *mutable_flag));
                if *vf == VirtualFlag::Virtual {
                    virtual_members.insert(vname.as_str().to_owned());
                } else {
                    virtual_members.remove(vname.as_str());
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
                    public_methods.insert(mname.as_str().to_owned(), mty);
                } else {
                    private_methods.insert(mname.as_str().to_owned(), mty);
                }
                if *vf == VirtualFlag::Virtual {
                    virtual_members.insert(mname.as_str().to_owned());
                } else {
                    virtual_members.remove(mname.as_str());
                }
            }
            ClassSigField::Constraint(t1, t2) => {
                let lt1 = tc.lower_type_expr(*t1)?;
                let lt2 = tc.lower_type_expr(*t2)?;
                let site = span_to_site(tc.source_map, span);
                unify(tc.arena, lt1, lt2, UnifyMode::Standard, &site)?;
            }
        }
    }
    let row_methods: BTreeMap<String, ObjMethodEntry> = public_methods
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
    let (_, public_obj_ty) = tc.arena.alloc_obj_row(ObjRowState {
        methods: row_methods,
        open_flag: ClosedFlag::Closed,
        link: None,
        level: tc.level,
    });
    Ok(ClassInfo {
        stamp: tc.arena.fresh_stamp(),
        name: name.to_owned(),
        type_params: param_vars.to_vec(),
        virtual_flag,
        constructor_ty: public_obj_ty,
        public_methods,
        private_methods,
        virtual_members,
        inst_vars,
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
}

/// Processes a single [`ClassField`] during Pass 1 of object elaboration.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `idx` - Field index in `body.fields`.
/// * `field` - Surface [`ClassField`].
/// * `span` - Enclosing [`SourceSpan`].
/// * `st` - Mutable [`ObjectPass1State`].
///
/// # Errors
/// Returns [`OlangError`] on invalid inherited class, val initializer, or constraint types.
fn collect_object_field_pass1(
    tc: &mut TypeChecker<'_>,
    idx: usize,
    field: &ClassField,
    span: SourceSpan,
    st: &mut ObjectPass1State,
) -> OlangResult<()> {
    match field {
        ClassField::Inherit {
            class_expr, alias, ..
        } => {
            let parent =
                elaborate_class_expr(tc, *class_expr, "$super", VirtualFlag::Virtual, &[])?;
            for (k, &(vt, mf)) in &parent.inst_vars {
                st.inst_vars.insert(k.clone(), (vt, mf));
                tc.env.insert_inst_var(k.clone(), vt, mf, None);
                tc.env.insert_value(k.clone(), TypeScheme::mono(vt), None);
            }
            st.public_methods.extend(parent.public_methods.clone());
            st.private_methods.extend(parent.private_methods.clone());
            st.virtual_members.extend(parent.virtual_members);
            if let Some(super_name) = alias {
                let super_entries =
                    merge_internal_methods(&parent.public_methods, &parent.private_methods);
                let (_, super_obj_ty) = tc.arena.alloc_obj_row(ObjRowState {
                    methods: super_entries,
                    open_flag: ClosedFlag::Open,
                    link: None,
                    level: tc.level,
                });
                tc.env
                    .insert_value(super_name.as_str(), TypeScheme::mono(super_obj_ty), None);
            }
        }
        ClassField::Val {
            mutable_flag,
            virtual_flag,
            name,
            ty,
            init,
            ..
        } => {
            let val_ty = if let Some(tid) = ty {
                tc.lower_type_expr(*tid)?
            } else {
                tc.arena.fresh_var(tc.level).1
            };
            if let Some(init_expr) = init {
                let inferred = tc.check_expr(*init_expr, Some(val_ty))?;
                let site = span_to_site(tc.source_map, span);
                unify(tc.arena, inferred, val_ty, UnifyMode::Standard, &site)?;
            }
            if *virtual_flag == VirtualFlag::Virtual {
                st.virtual_members.insert(name.as_str().to_owned());
            } else {
                st.virtual_members.remove(name.as_str());
            }
            st.inst_vars
                .insert(name.as_str().to_owned(), (val_ty, *mutable_flag));
            tc.env
                .insert_inst_var(name.as_str(), val_ty, *mutable_flag, None);
            tc.env
                .insert_value(name.as_str(), TypeScheme::mono(val_ty), None);
        }
        ClassField::Method {
            private_flag,
            virtual_flag,
            name,
            ..
        } => {
            let m_ty = st
                .public_methods
                .get(name.as_str())
                .or_else(|| st.private_methods.get(name.as_str()))
                .copied()
                .unwrap_or_else(|| tc.arena.fresh_var(tc.level).1);
            if *private_flag == PrivateFlag::Public {
                st.private_methods.remove(name.as_str());
                st.public_methods.insert(name.as_str().to_owned(), m_ty);
            } else if !st.public_methods.contains_key(name.as_str()) {
                st.private_methods.insert(name.as_str().to_owned(), m_ty);
            }
            if *virtual_flag == VirtualFlag::Virtual {
                st.virtual_members.insert(name.as_str().to_owned());
            } else {
                st.virtual_members.remove(name.as_str());
            }
            st.method_slots.push((
                idx,
                name.as_str().to_owned(),
                *private_flag,
                *virtual_flag,
                m_ty,
            ));
        }
        ClassField::Constraint(t1, t2) => {
            let lt1 = tc.lower_type_expr(*t1)?;
            let lt2 = tc.lower_type_expr(*t2)?;
            let site = span_to_site(tc.source_map, span);
            unify(tc.arena, lt1, lt2, UnifyMode::Standard, &site)?;
        }
        ClassField::Initializer(_) => {}
    }
    Ok(())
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
        link: None,
        level: tc.level,
    });
    let public_self_ty = if is_class_body {
        tc.arena
            .alloc_obj_row(ObjRowState {
                methods: pub_entries,
                open_flag: ClosedFlag::Open,
                link: None,
                level: olang_types::compiler::TypeLevel::new(u32::MAX),
            })
            .1
    } else {
        public_ty
    };

    let prev_obj = tc.active_self_ty.replace(public_self_ty);
    let mut self_binder_names = BTreeSet::new();
    if let Some(self_pat) = body.self_pat {
        let pb = tc.check_pattern(self_pat, public_self_ty, None)?;
        self_binder_names.extend(pb.vars.keys().cloned());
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
    for field in &body.fields {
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
            ClassField::Inherit { .. } | ClassField::Val { .. } | ClassField::Constraint(_, _) => {}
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

    if matches!(left, Ty::Var(_)) || matches!(right, Ty::Var(_)) {
        return unify(arena, a, b, UnifyMode::Standard, site);
    }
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
            for (idx, (ta, tb)) in aa.iter().zip(ab.iter()).enumerate() {
                match constructor_param_variance(arena, sa, idx) {
                    Variance::Covariant => subtype_inner(arena, *ta, *tb, site, visited)?,
                    Variance::Contravariant => subtype_inner(arena, *tb, *ta, site, visited)?,
                    Variance::Invariant => unify(arena, *ta, *tb, UnifyMode::Standard, site)?,
                }
            }
            Ok(())
        }
        _ => unify(arena, a, b, UnifyMode::Standard, site),
    }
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
    oa: crate::types::ObjRowId,
    ob: crate::types::ObjRowId,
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
    let tags_a = row_a.tags.clone();
    let tags_b = row_b.tags.clone();
    let b_closed = matches!(
        row_b.kind,
        olang_syntax::ast::PolyVariantKind::Exact | olang_syntax::ast::PolyVariantKind::Closed
    );
    for (tag, spec_a) in &tags_a {
        if let Some(spec_b) = tags_b.get(tag) {
            if let (PolyTagSpec::Single(pa), PolyTagSpec::Single(pb)) = (spec_a, spec_b) {
                subtype_inner(arena, *pa, *pb, site, visited)?;
            }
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
