// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Surface TypeExpr lowering, type/extension/exception/external registration, and PPX error extensions.

use super::TypeChecker;
use super::standards_and_diag::extract_attr_string_payload;
use super::type_decls::validate_and_infer_type_decl_group;
use crate::gadts::bind_locally_abstract_types_at_level;
use crate::modules::check_mod_type;
use crate::ocaml55_typing::has_attr_named;
use crate::resolve::Namespace;
use crate::resolve::value_name_key;
use crate::rows::PolyTagHashTable;
use crate::types::CtorInfo;
use crate::types::ExternalAllocMode;
use crate::types::ExternalDeclMeta;
use crate::types::GadtFlag;
use crate::types::ObjMethodEntry;
use crate::types::ObjRowState;
use crate::types::PolyRowState;
use crate::types::PolyTagSpec;
use crate::types::PrimTy;
use crate::types::SemTypeKind;
use crate::types::Ty;
use crate::types::TypeDeclInfo;
use crate::types::TypeId;
use crate::types::TypeScheme;
use crate::types::UnboxedFlag;
use crate::types::builtin_stamps;
use crate::unify::UnifyMode;
use crate::unify::generalize;
use crate::unify::span_to_site;
use crate::unify::unify;
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_error::warnings::OcamlWarningNumber;
use olang_syntax::ast::AttrPayload;
use olang_syntax::ast::ClosedFlag;
use olang_syntax::ast::ExceptionDecl;
use olang_syntax::ast::ExceptionDeclKind;
use olang_syntax::ast::ExternalDecl;
use olang_syntax::ast::LetTypeConstraint;
use olang_syntax::ast::ObjectTypeField;
use olang_syntax::ast::PackageType;
use olang_syntax::ast::ParamLabel;
use olang_syntax::ast::PolyVariantField;
use olang_syntax::ast::PolyVariantKind;
use olang_syntax::ast::PresenceFlag;
use olang_syntax::ast::PrivateFlag;
use olang_syntax::ast::QualIdent;
use olang_syntax::ast::RecFlag;
use olang_syntax::ast::TypeDecl;
use olang_syntax::ast::TypeDeclKind;
use olang_syntax::ast::TypeExpr;
use olang_syntax::ast::TypeExtension;
use olang_types::compiler::LowerIdent;
use olang_types::compiler::StampId;
use olang_types::compiler::TypeExprId;
use olang_types::compiler::TypeLevel;
use olang_types::compiler::TypeVarId;
use olang_types::compiler::UpperIdent;
use olang_types::span::SourceSpan;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

impl TypeChecker<'_> {
    /// Lowers a surface [`TypeExprId`] into a semantic [`TypeId`].
    ///
    /// # Arguments
    /// * `id` - Surface [`TypeExprId`].
    ///
    /// # Returns
    /// Lowered [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on unbound type constructors, arity mismatches, or hash collisions.
    pub fn lower_type_expr(&mut self, id: TypeExprId) -> OlangResult<TypeId> {
        let node = self.ast.get(id)?.clone();
        match node.kind {
            TypeExpr::Any => Ok(self.arena.fresh_var(self.level).1),
            TypeExpr::Var(name) => {
                if let Some(&existing) = self.type_var_env.get(&name) {
                    return Ok(existing);
                }
                let (_, fresh) = self.arena.fresh_var(self.level);
                self.type_var_env.insert(name, fresh);
                Ok(fresh)
            }
            TypeExpr::Tuple(items) => {
                if items.iter().any(|(lbl, _)| lbl.is_some()) {
                    self.require_standard(
                        olang_types::OcamlStandard::V5_4,
                        "labeled tuple types",
                        node.span,
                    )?;
                }
                let mut out = Vec::with_capacity(items.len());
                for (lbl, sub) in items {
                    out.push((lbl, self.lower_type_expr(sub)?));
                }
                Ok(self.arena.alloc(Ty::Tuple(out)))
            }
            TypeExpr::Arrow {
                label,
                domain,
                codomain,
            } => self.lower_arrow_type_expr(label, domain, codomain, node.span),
            TypeExpr::ModArrow { name, sig_ty, body } => {
                self.lower_mod_arrow_type_expr(name, sig_ty, body, node.span)
            }
            TypeExpr::Constr { args, path } => self.lower_type_constr(&args, &path, node.span),
            TypeExpr::Object { fields, open_row } => {
                self.lower_object_type(&fields, open_row, node.span)
            }
            TypeExpr::ClassPath { args, path } => {
                self.lower_class_path_type(&args, &path, node.span)
            }
            TypeExpr::Alias { ty, alias } => {
                let placeholder = self.type_var_env.get(&alias).copied().unwrap_or_else(|| {
                    let (_, v) = self.arena.fresh_var(self.level);
                    self.type_var_env.insert(alias.clone(), v);
                    v
                });
                let lowered = self.lower_type_expr(ty)?;
                let site = span_to_site(self.source_map, node.span);
                unify(self.arena, lowered, placeholder, UnifyMode::Standard, &site)?;
                Ok(lowered)
            }
            TypeExpr::Poly { vars, body } => self.lower_poly_type(&vars, body),
            TypeExpr::PolyVariant {
                kind,
                fields,
                gt_tags,
            } => self.lower_poly_variant_type(kind, &fields, &gt_tags, node.span),
            TypeExpr::Package(pkg) => self.lower_package_type(&pkg, node.span),
            TypeExpr::Extension { name, payload } => {
                Err(self.extension_error(name.as_str(), &payload, node.span))
            }
        }
    }

    /// Lowers a value arrow type `label:domain -> codomain` (enforcing OCaml `5.5` on polymorphic parameters).
    ///
    /// # Arguments
    /// * `label` - Parameter label (`Nolabel`, `Labelled`, or `Optional`).
    /// * `domain` - Domain [`TypeExprId`].
    /// * `codomain` - Codomain [`TypeExprId`].
    /// * `span` - Enclosing [`SourceSpan`].
    ///
    /// # Returns
    /// Lowered [`Ty::Arrow`] [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on sub-expression lowering or OCaml `< 5.5` polymorphic parameter rejection.
    pub(super) fn lower_arrow_type_expr(
        &mut self,
        label: ParamLabel,
        domain: TypeExprId,
        codomain: TypeExprId,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let dom_ty = self.lower_type_expr(domain)?;
        if self
            .arena
            .repr(dom_ty)
            .ok()
            .and_then(|r| self.arena.get(r).ok())
            .is_some_and(|t| matches!(t, Ty::Poly(_)))
        {
            self.require_standard(
                olang_types::OcamlStandard::V5_5,
                "polymorphic function parameters",
                span,
            )?;
        }
        let cod_ty = self.lower_type_expr(codomain)?;
        let final_dom = if let ParamLabel::Optional(_) = &label {
            self.arena.alloc(Ty::Constr {
                stamp: builtin_stamps::OPTION,
                display_name: String::from("option"),
                args: vec![dom_ty],
            })
        } else {
            dom_ty
        };
        Ok(self.arena.alloc(Ty::Arrow {
            label,
            domain: final_dom,
            codomain: cod_ty,
        }))
    }

    /// Lowers an OCaml `5.5` modular explicit arrow `(module M : S) -> body`.
    ///
    /// # Arguments
    /// * `name` - Bound module parameter [`UpperIdent`].
    /// * `sig_ty` - Parameter signature [`olang_types::compiler::ModTypeId`].
    /// * `body` - Result [`TypeExprId`].
    /// * `span` - Enclosing [`SourceSpan`].
    ///
    /// # Returns
    /// Lowered [`Ty::ModArrow`] [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on OCaml `< 5.5` standard rejection or signature error.
    pub(super) fn lower_mod_arrow_type_expr(
        &mut self,
        name: UpperIdent,
        sig_ty: olang_types::compiler::ModTypeId,
        body: TypeExprId,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        self.require_standard(
            olang_types::OcamlStandard::V5_5,
            "modular explicits `(module M : S) -> ...`",
            span,
        )?;
        let sig_id = check_mod_type(self, sig_ty)?;
        let p_stamp = self.arena.fresh_stamp();
        self.env.push_scope();
        self.env.insert_module(name.as_str(), p_stamp, sig_id, None);
        let cod_ty = self.lower_type_expr(body)?;
        self.env.pop_scope();
        Ok(self.arena.alloc(Ty::ModArrow {
            param_name: Some(name),
            param_stamp: p_stamp,
            sig_id,
            codomain: cod_ty,
        }))
    }

    /// Lowers a `#cls` class-row abbreviation [`TypeExpr::ClassPath`].
    ///
    /// # Arguments
    /// * `args` - Applied [`TypeExprId`] slice.
    /// * `path` - Qualified class-type path.
    /// * `span` - [`SourceSpan`].
    ///
    /// # Returns
    /// Open [`Ty::Object`] [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if the class type is unbound.
    pub(super) fn lower_class_path_type(
        &mut self,
        args: &[TypeExprId],
        path: &QualIdent<LowerIdent>,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let cls =
            self.env
                .resolve_class(self.arena, path, true, self.source_map, span, self.symbols)?;
        if args.len() != cls.type_params.len() {
            let loc = self.source_map.resolve_offset(span.start());
            return Err(OlangError::TypeMismatch {
                file: loc.file,
                line: loc.line.get(),
                column: loc.column.get(),
                expected_ty: format!(
                    "{} type argument(s) for #{}",
                    cls.type_params.len(),
                    cls.name
                ),
                actual_ty: format!("{} type argument(s)", args.len()),
                detail: format!(
                    "class type #{} expects {} argument(s), applied to {}",
                    cls.name,
                    cls.type_params.len(),
                    args.len()
                ),
            });
        }
        let mut subst = BTreeMap::new();
        for (&pv, &aid) in cls.type_params.iter().zip(args.iter()) {
            subst.insert(pv, self.lower_type_expr(aid)?);
        }
        let mut pm = BTreeMap::new();
        let mut om = BTreeMap::new();
        let mut entries = BTreeMap::new();
        for (k, &mt) in &cls.public_methods {
            let inst_mty = self.arena.substitute_vars(mt, &subst, &mut pm, &mut om)?;
            entries.insert(
                k.clone(),
                ObjMethodEntry {
                    ty: inst_mty,
                    visibility: PrivateFlag::Public,
                },
            );
        }
        Ok(self
            .arena
            .alloc_obj_row(ObjRowState {
                methods: entries,
                open_flag: ClosedFlag::Open,
                row_tail: None,
                link: None,
                level: self.level,
            })
            .1)
    }

    /// Lowers a `TypeExpr::Constr` node (`int`, `a`, `'a list`, `F(A).t`).
    ///
    /// # Arguments
    /// * `args` - Prefix [`TypeExprId`] slice.
    /// * `path` - Qualified type name.
    /// * `span` - [`SourceSpan`].
    ///
    /// # Returns
    /// Semantic [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if unbound or arity mismatches.
    pub(super) fn lower_type_constr(
        &mut self,
        args: &[TypeExprId],
        path: &QualIdent<LowerIdent>,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        if path.module_path.is_none()
            && args.is_empty()
            && let Some(rigid) = self.env.lookup_rigid_type(path.name.as_str())
        {
            return Ok(rigid);
        }
        let mut lowered_args = Vec::with_capacity(args.len());
        for &a in args {
            lowered_args.push(self.lower_type_expr(a)?);
        }
        let (stamp, raw_disp) =
            self.env
                .resolve_type_stamp(self.arena, path, self.source_map, span, self.symbols)?;
        if stamp == builtin_stamps::IARRAY {
            self.require_standard(
                olang_types::OcamlStandard::V5_4,
                "immutable `'a iarray` type",
                span,
            )?;
        }
        self.check_and_emit_item_alerts(
            Namespace::Type,
            path.module_path.as_ref(),
            path.name.as_str(),
            span,
        )?;
        let disp = match &path.module_path {
            Some(mp) => {
                let mp_str = crate::resolve::format_mod_path(mp);
                let qualified = format!("{mp_str}.{}", path.name.as_str());
                if !raw_disp.contains('.') || qualified.ends_with(&format!(".{raw_disp}")) {
                    qualified
                } else {
                    raw_disp
                }
            }
            None => raw_disp,
        };
        if lowered_args.is_empty() {
            for p in [
                PrimTy::Unit,
                PrimTy::Bool,
                PrimTy::Char,
                PrimTy::Int,
                PrimTy::Int32,
                PrimTy::Int64,
                PrimTy::Nativeint,
                PrimTy::Float,
                PrimTy::String,
                PrimTy::Bytes,
                PrimTy::Exn,
            ] {
                if stamp == p.builtin_stamp() {
                    return Ok(self.arena.alloc(Ty::Prim(p)));
                }
            }
        } else {
            let constraints = self.arena.type_param_constraints(stamp).to_vec();
            if !constraints.is_empty() {
                let param_vars = self
                    .arena
                    .get_type_decl(stamp)
                    .map_or_else(Vec::new, |d| d.param_vars.clone());
                if param_vars.len() == lowered_args.len() {
                    let mut subst = BTreeMap::new();
                    for (&pv, &arg_ty) in param_vars.iter().zip(lowered_args.iter()) {
                        subst.insert(pv, arg_ty);
                    }
                    let mut pm = BTreeMap::new();
                    let mut om = BTreeMap::new();
                    let site = span_to_site(self.source_map, span);
                    for (pidx, &arg_ty) in lowered_args.iter().enumerate() {
                        for &(c_idx, c_template) in &constraints {
                            if c_idx == pidx {
                                let inst_c = self
                                    .arena
                                    .substitute_vars(c_template, &subst, &mut pm, &mut om)?;
                                unify(self.arena, arg_ty, inst_c, UnifyMode::Standard, &site)?;
                            }
                        }
                    }
                }
            }
        }
        Ok(self.arena.alloc(Ty::Constr {
            stamp,
            display_name: disp,
            args: lowered_args,
        }))
    }

    /// Lowers an `< m : t; .. >` structural object type.
    ///
    /// # Arguments
    /// * `fields` - [`ObjectTypeField`] slice.
    /// * `open_row` - [`ClosedFlag`].
    /// * `span` - [`SourceSpan`].
    ///
    /// # Returns
    /// Object [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid inherited object types.
    pub(super) fn lower_object_type(
        &mut self,
        fields: &[ObjectTypeField],
        open_row: ClosedFlag,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let _ = span;
        let mut methods = BTreeMap::new();
        for f in fields {
            match f {
                ObjectTypeField::Method { name, ty } => {
                    let mty = self.lower_type_expr(*ty)?;
                    methods.insert(
                        name.as_str().to_owned(),
                        ObjMethodEntry {
                            ty: mty,
                            visibility: PrivateFlag::Public,
                        },
                    );
                }
                ObjectTypeField::Inherit(inh_id) => {
                    let ity = self.lower_type_expr(*inh_id)?;
                    let root = self.arena.repr(ity)?;
                    if let Ty::Object(oid) = self.arena.get(root)?.clone() {
                        let (_, row) = self.arena.repr_obj_row(oid)?;
                        methods.extend(row.methods.clone());
                    }
                }
            }
        }
        Ok(self
            .arena
            .alloc_obj_row(ObjRowState {
                methods,
                open_flag: open_row,
                row_tail: None,
                link: None,
                level: self.level,
            })
            .1)
    }

    /// Lowers an explicit universal `'a 'b. body` [`TypeExpr::Poly`] into [`Ty::Poly`].
    ///
    /// # Arguments
    /// * `vars` - Quantified variable names.
    /// * `body` - Body [`TypeExprId`].
    ///
    /// # Returns
    /// [`Ty::Poly`] [`TypeId`].
    ///
    /// Lowers a `'a 'b. body` universal [`TypeScheme`].
    ///
    /// # Arguments
    /// * `vars` - Quantified variable names.
    /// * `body` - Body [`TypeExprId`].
    ///
    /// # Returns
    /// Lowered [`TypeScheme`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid body type expressions.
    pub(super) fn lower_poly_scheme(
        &mut self,
        vars: &[String],
        body: TypeExprId,
    ) -> OlangResult<TypeScheme> {
        let mut saved = Vec::new();
        let mut qvars = Vec::with_capacity(vars.len());
        for vname in vars {
            let (vid, vty) = self.arena.fresh_var(self.level.next_nested());
            let prev = self.type_var_env.insert(vname.clone(), vty);
            saved.push((vname.clone(), prev));
            qvars.push(vid);
        }
        let body_ty = self.lower_type_expr(body)?;
        for (vname, prev_opt) in saved {
            if let Some(prev) = prev_opt {
                self.type_var_env.insert(vname, prev);
            } else {
                self.type_var_env.remove(&vname);
            }
        }
        Ok(TypeScheme {
            vars: qvars,
            body: body_ty,
        })
    }

    /// Lowers a `'a 'b. body` universal polytype [`Ty::Poly`].
    ///
    /// # Arguments
    /// * `vars` - Quantified variable names.
    /// * `body` - Body [`TypeExprId`].
    ///
    /// # Returns
    /// Allocated [`Ty::Poly`] [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid body type expressions.
    pub(super) fn lower_poly_type(
        &mut self,
        vars: &[String],
        body: TypeExprId,
    ) -> OlangResult<TypeId> {
        let scheme = self.lower_poly_scheme(vars, body)?;
        Ok(self.arena.alloc(Ty::Poly(scheme)))
    }

    /// Lowers a `[ ... ]` / `[> ... ]` / `[< ... ]` polymorphic variant type.
    ///
    /// # Arguments
    /// * `kind` - [`PolyVariantKind`].
    /// * `fields` - [`PolyVariantField`] slice.
    /// * `gt_tags` - Required lower-bound tags.
    /// * `span` - [`SourceSpan`].
    ///
    /// # Returns
    /// [`Ty::PolyVariant`] [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on 31-bit tag hash collision or bad inherited row.
    pub(super) fn lower_poly_variant_type(
        &mut self,
        kind: PolyVariantKind,
        fields: &[PolyVariantField],
        gt_tags: &[olang_types::compiler::PolyVarName],
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let mut row_hashes = PolyTagHashTable::new();
        let mut tags = BTreeMap::new();
        for f in fields {
            match f {
                PolyVariantField::Tag {
                    name,
                    empty_conjunct,
                    payloads,
                } => {
                    let _ = row_hashes.register_tag(name.as_str(), self.source_map, span)?;
                    let spec = if payloads.is_empty() {
                        PolyTagSpec::Nullary
                    } else if let [single] = payloads.as_slice()
                        && *empty_conjunct == PresenceFlag::Absent
                    {
                        PolyTagSpec::Single(self.lower_type_expr(*single)?)
                    } else {
                        let mut ps = Vec::with_capacity(payloads.len());
                        for &p in payloads {
                            ps.push(self.lower_type_expr(p)?);
                        }
                        PolyTagSpec::Conjunctive {
                            empty_present: *empty_conjunct,
                            payloads: ps,
                        }
                    };
                    tags.insert(name.as_str().to_owned(), spec);
                }
                PolyVariantField::Inherit(inh_id) => {
                    let ity = self.lower_type_expr(*inh_id)?;
                    let root = self.arena.repr(ity)?;
                    if let Ty::PolyVariant(rid) = self.arena.get(root)?.clone() {
                        let (_, r) = self.arena.repr_poly_row(rid)?;
                        for inh_tag in r.tags.keys() {
                            let _ = row_hashes.register_tag(inh_tag, self.source_map, span)?;
                        }
                        tags.extend(r.tags.clone());
                    }
                }
            }
        }
        let mut gt_set = BTreeSet::new();
        for t in gt_tags {
            let _ = row_hashes.register_tag(t.as_str(), self.source_map, span)?;
            gt_set.insert(t.as_str().to_owned());
        }
        Ok(self
            .arena
            .alloc_poly_row(PolyRowState {
                kind,
                tags,
                gt_tags: gt_set,
                row_tail: None,
                link: None,
                level: self.level,
            })
            .1)
    }

    /// Lowers a `(module S with type t = int)` first-class module [`PackageType`], returning `(pkg_ty, sig_id)`.
    ///
    /// # Arguments
    /// * `pkg` - Surface [`PackageType`].
    /// * `span` - [`SourceSpan`].
    ///
    /// # Returns
    /// Pair `(pkg_ty, sig_id)`.
    ///
    /// # Errors
    /// Returns [`OlangError`] if module type `S` is unbound.
    pub(super) fn lower_package_type_with_sig(
        &mut self,
        pkg: &PackageType,
        span: SourceSpan,
    ) -> OlangResult<(TypeId, crate::types::SigId)> {
        let sig_id = self.env.resolve_mod_type(
            self.arena,
            &pkg.path,
            self.source_map,
            span,
            self.symbols,
        )?;
        let mut cs = Vec::with_capacity(pkg.constraints.len());
        for (qpath, ty_id) in &pkg.constraints {
            cs.push((
                qpath.name.as_str().to_owned(),
                self.lower_type_expr(*ty_id)?,
            ));
        }
        cs.sort_by(|a, b| a.0.cmp(&b.0));
        let refined_sig =
            crate::modules::apply_package_constraints_to_sig(self.arena, sig_id, &cs)?;
        let sig_name = crate::resolve::mod_type_name_str(&pkg.path.name).to_owned();
        let pkg_ty = self.arena.alloc(Ty::Package {
            sig_name,
            sig_id,
            constraints: cs,
        });
        Ok((pkg_ty, refined_sig))
    }

    /// Lowers a `(module S with type t = int)` first-class module [`PackageType`].
    ///
    /// # Arguments
    /// * `pkg` - Surface [`PackageType`].
    /// * `span` - [`SourceSpan`].
    ///
    /// # Returns
    /// [`Ty::Package`] [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if module type `S` is unbound.
    pub fn lower_package_type(
        &mut self,
        pkg: &PackageType,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let (pkg_ty, _) = self.lower_package_type_with_sig(pkg, span)?;
        Ok(pkg_ty)
    }

    /// Lowers the target [`TypeId`] of a [`LetTypeConstraint`].
    ///
    /// # Arguments
    /// * `annot` - Surface [`LetTypeConstraint`].
    ///
    /// # Returns
    /// Lowered [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid type expressions.
    pub fn lower_let_constraint_ty(&mut self, annot: &LetTypeConstraint) -> OlangResult<TypeId> {
        match annot {
            LetTypeConstraint::Simple(ty) => self.lower_type_expr(*ty),
            LetTypeConstraint::Poly { vars, ty } => self.lower_poly_type(vars, *ty),
            LetTypeConstraint::LocallyAbstract { types, ty } => {
                self.env.push_scope();
                let _ = bind_locally_abstract_types_at_level(
                    self.arena,
                    self.env,
                    types,
                    self.scope_depth.saturating_add(1),
                    self.level,
                );
                let lowered = self.lower_type_expr(*ty)?;
                self.env.pop_scope();
                Ok(lowered)
            }
            LetTypeConstraint::Coerce { target, .. } => self.lower_type_expr(*target),
        }
    }

    /// Registers a mutually recursive or `nonrec` `type` declaration group in `arena` and `env`.
    ///
    /// # Arguments
    /// * `rec_flag` - `Recursive` vs `NonRecursive`.
    /// * `decls` - Slice of [`TypeDecl`]s.
    /// * `local_scope_depth` - `Some(depth)` for OCaml 5.5 `let type ... in`, `None` otherwise.
    ///
    /// # Returns
    /// Elaborated [`TypeDeclInfo`] descriptors in declaration order.
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid `[@atomic]` / `[@@unboxed]` attributes or ill-typed bodies.
    pub fn register_type_decls(
        &mut self,
        rec_flag: RecFlag,
        decls: &[TypeDecl],
        local_scope_depth: Option<u32>,
    ) -> OlangResult<Vec<TypeDeclInfo>> {
        let mut stamps = Vec::with_capacity(decls.len());
        for d in decls {
            let stamp = self.arena.fresh_stamp();
            if local_scope_depth.is_some() {
                self.arena.set_local_stamp_level(stamp, self.level);
            }
            let variances: Vec<_> = d.params.iter().map(|p| p.variance).collect();
            let injectivities: Vec<_> = d.params.iter().map(|p| p.injectivity).collect();
            let placeholder_vars: Vec<TypeVarId> = d
                .params
                .iter()
                .map(|_| self.arena.fresh_var(TypeLevel::ROOT).0)
                .collect();
            self.arena.register_type_decl(TypeDeclInfo {
                stamp,
                display_name: d.name.as_str().to_owned(),
                param_vars: placeholder_vars,
                variances,
                injectivities,
                manifest: None,
                kind: SemTypeKind::Abstract,
                private_flag: d.private_flag,
                unboxed: if has_attr_named(&d.attrs, "unboxed") {
                    UnboxedFlag::Unboxed
                } else {
                    UnboxedFlag::Boxed
                },
                local_scope_depth,
            });
            stamps.push(stamp);
            if rec_flag == RecFlag::Recursive {
                let sym = self.symbols.record_def(
                    Namespace::Type,
                    d.name.as_str(),
                    Some(self.source_map.resolve_offset(d.span.start())),
                    None,
                );
                self.env.insert_type(d.name.as_str(), stamp, Some(sym));
            }
        }

        let mut elaborated = Vec::with_capacity(decls.len());
        let mut group_ctors: BTreeSet<String> = BTreeSet::new();
        let mut group_fields: BTreeSet<String> = BTreeSet::new();
        for (d, &stamp) in decls.iter().zip(stamps.iter()) {
            self.validate_builtin_attributes(&d.attrs, &["unboxed", "immediate", "immediate64"])?;
            let t_alerts =
                self.collect_item_alerts_and_docs(&d.attrs, Some(d.name.as_str()), d.span);
            let info = self.elaborate_single_type_decl(d, stamp, local_scope_depth)?;
            if decls.len() > 1 {
                self.check_duplicate_type_group_members(
                    &info.kind,
                    &mut group_ctors,
                    &mut group_fields,
                    d.span,
                )?;
            }
            elaborated.push(info);
            if rec_flag == RecFlag::NonRecursive {
                let sym = self.symbols.record_def(
                    Namespace::Type,
                    d.name.as_str(),
                    Some(self.source_map.resolve_offset(d.span.start())),
                    None,
                );
                self.env.insert_type(d.name.as_str(), stamp, Some(sym));
            }
            if !t_alerts.is_empty() {
                self.env
                    .insert_alerts(Namespace::Type, d.name.as_str(), t_alerts);
            }
        }
        validate_and_infer_type_decl_group(self.arena, decls, &mut elaborated, self.source_map)?;
        Ok(elaborated)
    }

    /// Emits `W30` (`duplicate-definitions`) when two mutually recursive types define the same constructor or label.
    ///
    /// # Arguments
    /// * `kind` - Elaborated [`SemTypeKind`] of the current declaration.
    /// * `group_ctors` - Constructor names already defined earlier in the recursive type group.
    /// * `group_fields` - Record field names already defined earlier in the recursive type group.
    /// * `span` - Current type declaration [`SourceSpan`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if `W30` is promoted to a fatal warning-error.
    pub(super) fn check_duplicate_type_group_members(
        &mut self,
        kind: &SemTypeKind,
        group_ctors: &mut BTreeSet<String>,
        group_fields: &mut BTreeSet<String>,
        span: SourceSpan,
    ) -> OlangResult<()> {
        match kind {
            SemTypeKind::Variant(ctors) => {
                for c in ctors {
                    if !group_ctors.insert(c.name.clone()) {
                        self.emit_warning(
                            span,
                            OcamlWarningNumber::DUPLICATE_DEFINITIONS,
                            format!(
                                "the constructor {} is defined in two mutually recursive types",
                                c.name
                            ),
                        )?;
                    }
                }
            }
            SemTypeKind::Record(fields) => {
                for f in fields {
                    if !group_fields.insert(f.name.clone()) {
                        self.emit_warning(
                            span,
                            OcamlWarningNumber::DUPLICATE_DEFINITIONS,
                            format!(
                                "the label {} is defined in two mutually recursive types",
                                f.name
                            ),
                        )?;
                    }
                }
            }
            SemTypeKind::Abstract
            | SemTypeKind::Alias(_)
            | SemTypeKind::Open
            | SemTypeKind::External(_) => {}
        }
        Ok(())
    }

    /// Elaborates the manifest and representation body of one [`TypeDecl`].
    ///
    /// # Arguments
    /// * `d` - Surface [`TypeDecl`].
    /// * `stamp` - Assigned [`StampId`].
    /// * `local_scope_depth` - Optional OCaml 5.5 local type depth.
    ///
    /// # Returns
    /// Registered [`TypeDeclInfo`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid constructor/field types or constraints.
    pub(super) fn elaborate_single_type_decl(
        &mut self,
        d: &TypeDecl,
        stamp: StampId,
        local_scope_depth: Option<u32>,
    ) -> OlangResult<TypeDeclInfo> {
        self.type_var_env.clear();
        let mut param_vars = Vec::with_capacity(d.params.len());
        let mut param_tys = Vec::with_capacity(d.params.len());
        for p in &d.params {
            let (v, ty) = self.arena.fresh_var(TypeLevel::ROOT);
            if let Some(name) = &p.name {
                self.type_var_env.insert(name.clone(), ty);
            }
            param_vars.push(v);
            param_tys.push(ty);
        }

        let manifest = if let Some(mid) = d.manifest {
            Some(self.lower_type_expr(mid)?)
        } else {
            None
        };

        let kind = match &d.kind {
            TypeDeclKind::Abstract => manifest.map_or(SemTypeKind::Abstract, SemTypeKind::Alias),
            TypeDeclKind::Open => SemTypeKind::Open,
            TypeDeclKind::External(ext_tag) => SemTypeKind::External(ext_tag.clone()),
            TypeDeclKind::Record(rfields) => SemTypeKind::Record(
                self.elaborate_record_decl_fields(d, rfields, stamp, &param_vars, &param_tys)?,
            ),
            TypeDeclKind::Variant(cdecls) => {
                if !d.constraints.is_empty() && cdecls.iter().any(|cd| cd.gadt_ret.is_some()) {
                    self.emit_warning(
                        d.span,
                        OcamlWarningNumber::CONSTRAINT_ON_GADT,
                        "type constraints do not apply to GADT cases of variant types.",
                    )?;
                }
                let ctors = self.elaborate_variant_ctors(
                    cdecls,
                    stamp,
                    d.name.as_str(),
                    &param_vars,
                    &param_tys,
                )?;
                SemTypeKind::Variant(ctors)
            }
        };

        let (final_manifest, final_kind) =
            self.apply_type_decl_constraints(d, stamp, (&param_vars, &param_tys), manifest, kind)?;
        let imm_flag = if has_attr_named(&d.attrs, "immediate") {
            crate::types::ImmediateFlag::Immediate
        } else if has_attr_named(&d.attrs, "immediate64") {
            crate::types::ImmediateFlag::Immediate64
        } else {
            crate::types::ImmediateFlag::Standard
        };
        self.arena.set_type_immediate(stamp, imm_flag);

        let info = TypeDeclInfo {
            stamp,
            display_name: d.name.as_str().to_owned(),
            param_vars,
            variances: d.params.iter().map(|p| p.variance).collect(),
            injectivities: d.params.iter().map(|p| p.injectivity).collect(),
            manifest: final_manifest,
            kind: final_kind,
            private_flag: d.private_flag,
            unboxed: if has_attr_named(&d.attrs, "unboxed") {
                UnboxedFlag::Unboxed
            } else {
                UnboxedFlag::Boxed
            },
            local_scope_depth,
        };
        self.arena.register_type_decl(info.clone());
        Ok(info)
    }
}

impl TypeChecker<'_> {
    /// Registers a `type ... += ...` extensible type extension (e.g. `type _ Effect.t += AskInt : int Effect.t`).
    ///
    /// # Arguments
    /// * `ext` - Surface [`TypeExtension`].
    ///
    /// # Returns
    /// Elaborated [`CtorInfo`] list.
    ///
    /// # Errors
    /// Returns [`OlangError`] if the target type is not extensible (`SemTypeKind::Open`).
    pub fn register_type_extension(&mut self, ext: &TypeExtension) -> OlangResult<Vec<CtorInfo>> {
        let (stamp, disp) = self.env.resolve_type_stamp(
            self.arena,
            &ext.path,
            self.source_map,
            ext.span,
            self.symbols,
        )?;
        if let Some(decl) = self.arena.get_type_decl(stamp)
            && !matches!(decl.kind, SemTypeKind::Open)
        {
            let loc = self.source_map.resolve_offset(ext.span.start());
            return Err(OlangError::TypeMismatch {
                file: loc.file,
                line: loc.line.get(),
                column: loc.column.get(),
                expected_ty: String::from("extensible type '..'"),
                actual_ty: disp,
                detail: String::from("type extension '+=' requires an open extensible type"),
            });
        }
        self.type_var_env.clear();
        let mut pvars = Vec::with_capacity(ext.params.len());
        let mut ptys = Vec::with_capacity(ext.params.len());
        for p in &ext.params {
            let (v, ty) = self.arena.fresh_var(TypeLevel::ROOT);
            if let Some(name) = &p.name {
                self.type_var_env.insert(name.clone(), ty);
            }
            pvars.push(v);
            ptys.push(ty);
        }
        let ctors = self.elaborate_variant_ctors(&ext.constructors, stamp, &disp, &pvars, &ptys)?;
        if ext.private_flag == PrivateFlag::Private {
            for c in &ctors {
                self.arena.mark_private_ext_ctor(stamp, &c.name);
            }
        }
        Ok(ctors)
    }

    /// Registers a generative or aliased `exception E ...` declaration.
    ///
    /// # Arguments
    /// * `exn` - Surface [`ExceptionDecl`].
    ///
    /// # Returns
    /// Registered [`CtorInfo`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on unbound rebound exceptions or invalid payload types.
    pub fn register_exception_decl(&mut self, exn: &ExceptionDecl) -> OlangResult<CtorInfo> {
        let info = match &exn.kind {
            ExceptionDeclKind::Rebind(target) => {
                let base = self.env.resolve_ctor(
                    self.arena,
                    target,
                    self.source_map,
                    exn.span,
                    self.symbols,
                )?;
                CtorInfo {
                    name: exn.name.as_str().to_owned(),
                    ..base
                }
            }
            ExceptionDeclKind::Constructor { args, .. } => {
                self.type_var_env.clear();
                let payload = self.lower_ctor_args(
                    args,
                    PrimTy::Exn.builtin_stamp(),
                    "exn",
                    &[],
                    &[],
                    exn.span,
                )?;
                CtorInfo {
                    name: exn.name.as_str().to_owned(),
                    owner_stamp: PrimTy::Exn.builtin_stamp(),
                    owner_name: String::from("exn"),
                    universal_vars: Vec::new(),
                    existential_vars: Vec::new(),
                    payload,
                    ret_args: Vec::new(),
                    gadt_flag: GadtFlag::StandardAdt,
                    runtime_tag: 0,
                }
            }
        };
        let exn_alerts =
            self.collect_item_alerts_and_docs(&exn.attrs, Some(exn.name.as_str()), exn.span);
        let sym = self.symbols.record_def(
            Namespace::Constructor,
            exn.name.as_str(),
            Some(self.source_map.resolve_offset(exn.span.start())),
            None,
        );
        self.env.insert_ctor(info.clone(), Some(sym));
        if !exn_alerts.is_empty() {
            self.env
                .insert_alerts(Namespace::Constructor, exn.name.as_str(), exn_alerts);
        }
        Ok(info)
    }

    /// Extracts C ABI [`ExternalDeclMeta`] (`[@@noalloc]`, `[@unboxed]` / `[@untagged]`) from `ext`.
    ///
    /// # Arguments
    /// * `ext` - Surface [`ExternalDecl`].
    ///
    /// # Returns
    /// Populated [`ExternalDeclMeta`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid AST handles.
    pub fn extract_external_meta(&self, ext: &ExternalDecl) -> OlangResult<ExternalDeclMeta> {
        let alloc_mode = if has_attr_named(&ext.attrs, "noalloc") {
            ExternalAllocMode::Noalloc
        } else {
            ExternalAllocMode::MayAllocate
        };
        let top_unboxed =
            has_attr_named(&ext.attrs, "unboxed") || has_attr_named(&ext.attrs, "untagged");
        let mut unboxed_args = Vec::new();
        let mut cur = ext.ty;
        loop {
            let tnode = self.ast.get(cur)?;
            if let TypeExpr::Arrow {
                domain, codomain, ..
            } = &tnode.kind
            {
                let dnode = self.ast.get(*domain)?;
                let arg_u = if top_unboxed
                    || has_attr_named(&dnode.attrs, "unboxed")
                    || has_attr_named(&dnode.attrs, "untagged")
                {
                    UnboxedFlag::Unboxed
                } else {
                    UnboxedFlag::Boxed
                };
                unboxed_args.push(arg_u);
                cur = *codomain;
            } else {
                let unboxed_return = if top_unboxed
                    || has_attr_named(&tnode.attrs, "unboxed")
                    || has_attr_named(&tnode.attrs, "untagged")
                {
                    UnboxedFlag::Unboxed
                } else {
                    UnboxedFlag::Boxed
                };
                return Ok(ExternalDeclMeta {
                    prim_names: ext.primitives.clone(),
                    alloc_mode,
                    unboxed_return,
                    unboxed_args,
                });
            }
        }
    }

    /// Registers an `external f : ty = "..."` C FFI declaration.
    ///
    /// # Arguments
    /// * `ext` - Surface [`ExternalDecl`].
    ///
    /// # Returns
    /// Pair `(name_key, TypeScheme)`.
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid FFI signature types.
    pub fn register_external_decl(
        &mut self,
        ext: &ExternalDecl,
    ) -> OlangResult<(String, TypeScheme)> {
        self.validate_builtin_attributes(&ext.attrs, &["noalloc", "unboxed", "untagged"])?;
        self.type_var_env.clear();
        let inner_lvl = self.level.next_nested();
        let saved_lvl = self.level;
        self.level = inner_lvl;
        let ty = self.lower_type_expr(ext.ty)?;
        self.level = saved_lvl;
        let scheme = generalize(
            self.arena,
            ty,
            self.level,
            crate::types::Expansiveness::NonExpansive,
        )?;
        let key = value_name_key(&ext.name);
        let ext_alerts = self.collect_item_alerts_and_docs(&ext.attrs, Some(&key), ext.span);
        let sym = self.symbols.record_def(
            Namespace::Value,
            &key,
            Some(self.source_map.resolve_offset(ext.span.start())),
            Some(scheme.clone()),
        );
        self.env
            .insert_value(key.clone(), scheme.clone(), Some(sym));
        if !ext_alerts.is_empty() {
            self.env.insert_alerts(Namespace::Value, &key, ext_alerts);
        }
        Ok((key, scheme))
    }
}

impl TypeChecker<'_> {
    /// Evaluates built-in `[%atomic.loc e.f]` / `[%ocaml.error "msg"]` extensions or rejects unexpanded `[%ext]`.
    ///
    /// # Arguments
    /// * `ext_name` - Dotted extension name.
    /// * `payload` - [`AttrPayload`].
    /// * `span` - Extension [`SourceSpan`].
    ///
    /// # Returns
    /// Inferred [`TypeId`] for built-in expression extensions.
    ///
    /// # Errors
    /// Returns [`OlangError::Preprocess`] on `[%ocaml.error]` or [`OlangError::UninterpretedExtension`] on unknown `[%ext]`.
    pub(super) fn check_extension_expr(
        &self,
        ext_name: &str,
        payload: &AttrPayload,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        Err(self.extension_error(ext_name, payload, span))
    }

    /// Evaluates `[%%ocaml.error "msg"]` or rejects unexpanded `[%%ext]` item extensions.
    ///
    /// # Arguments
    /// * `ext_name` - Dotted extension name.
    /// * `payload` - [`AttrPayload`].
    /// * `span` - Extension [`SourceSpan`].
    ///
    /// # Errors
    /// Returns [`OlangError::Preprocess`] on `ocaml.error` or [`OlangError::UninterpretedExtension`] otherwise.
    pub fn check_item_extension(
        &self,
        ext_name: &str,
        payload: &AttrPayload,
        span: SourceSpan,
    ) -> OlangResult<()> {
        Err(self.extension_error(ext_name, payload, span))
    }

    /// Builds [`OlangError::Preprocess`] for `[%ocaml.error]` or [`OlangError::UninterpretedExtension`] otherwise.
    ///
    /// # Arguments
    /// * `ext_name` - Dotted extension name.
    /// * `payload` - [`AttrPayload`].
    /// * `span` - Extension [`SourceSpan`].
    ///
    /// # Returns
    /// Constructed [`OlangError`].
    pub(crate) fn extension_error(
        &self,
        ext_name: &str,
        payload: &AttrPayload,
        span: SourceSpan,
    ) -> OlangError {
        let loc = self.source_map.resolve_offset(span.start());
        if ext_name == "ocaml.error" || ext_name == "error" {
            let msg = extract_attr_string_payload(self.ast, payload)
                .unwrap_or_else(|| String::from("explicit [%ocaml.error] directive"));
            return OlangError::Preprocess {
                file: loc.file,
                line: loc.line.get(),
                message: msg,
            };
        }
        OlangError::UninterpretedExtension {
            file: loc.file,
            line: loc.line.get(),
            column: loc.column.get(),
            ext_name: ext_name.to_owned(),
        }
    }
}
