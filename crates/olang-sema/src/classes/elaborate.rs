// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Class expression/signature elaboration, diamond inheritance pass, and object method checking.

use super::{ElaboratedObject, elaborate_class_expr};
use crate::checker::TypeChecker;
use crate::resolve::Namespace;
use crate::types::ClassInfo;
use crate::types::ObjMethodEntry;
use crate::types::ObjRowState;
use crate::types::PrimTy;
use crate::types::Ty;
use crate::types::TypeId;
use crate::types::TypeScheme;
use crate::unify::UnifyMode;
use crate::unify::span_to_site;
use crate::unify::unify;
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_error::warnings::OcamlWarningNumber;
use olang_syntax::ast::ClassField;
use olang_syntax::ast::ClassSigField;
use olang_syntax::ast::ClassType;
use olang_syntax::ast::ClosedFlag;
use olang_syntax::ast::MutableFlag;
use olang_syntax::ast::ObjectBody;
use olang_syntax::ast::OverrideFlag;
use olang_syntax::ast::PrivateFlag;
use olang_syntax::ast::VirtualFlag;
use olang_types::compiler::ClassExprId;
use olang_types::compiler::ClassTypeId;
use olang_types::compiler::TypeVarId;
use olang_types::span::SourceSpan;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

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
pub(super) fn elaborate_class_apply(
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
pub(super) fn elaborate_class_type(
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
pub(super) struct ClassSigBodyState {
    /// Public method map `(name -> ty)`.
    pub(super) public_methods: BTreeMap<String, TypeId>,
    /// Private method map `(name -> ty)`.
    pub(super) private_methods: BTreeMap<String, TypeId>,
    /// Declared virtual member names not yet made concrete.
    pub(super) virtual_members: BTreeSet<String>,
    /// Instance variable map `(name -> (ty, mutability))`.
    pub(super) inst_vars: BTreeMap<String, (TypeId, MutableFlag)>,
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
pub(super) fn collect_class_sig_field(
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
pub(super) fn elaborate_class_sig_body(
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
pub(super) fn instantiate_class_info(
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
pub(super) struct ObjectPass1State {
    /// Public methods `(name -> ty)`.
    pub(super) public_methods: BTreeMap<String, TypeId>,
    /// Private methods `(name -> ty)`.
    pub(super) private_methods: BTreeMap<String, TypeId>,
    /// Still-unimplemented virtual member names.
    pub(super) virtual_members: BTreeSet<String>,
    /// Instance variables `(name -> (ty, mutability))`.
    pub(super) inst_vars: BTreeMap<String, (TypeId, MutableFlag)>,
    /// Pre-allocated method slots `(field_idx, name, priv, virt, slot_ty)`.
    pub(super) method_slots: Vec<(usize, String, PrivateFlag, VirtualFlag, TypeId)>,
    /// Inherited `as super_name` bindings `(name, SymbolId, span)` checked for `W36` (`unused-ancestor`).
    pub(super) ancestor_binders: Vec<(String, olang_types::compiler::SymbolId, SourceSpan)>,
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
pub(super) fn merge_inherited_inst_vars_pass1(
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
pub(super) fn bind_inherited_ancestor_alias(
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
pub(super) fn collect_inherit_field_pass1(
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
pub(super) fn collect_val_field_pass1(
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
pub(super) fn collect_method_field_pass1(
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
pub(super) fn collect_object_field_pass1(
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
pub(super) fn merge_internal_methods(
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
pub(super) fn elaborate_object_body(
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
pub(super) fn check_object_methods_and_initializers(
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
