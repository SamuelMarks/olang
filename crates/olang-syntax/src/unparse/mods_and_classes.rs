// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Type/exception/external declarations, modules, functors, classes, and structure/signature items.

use super::Unparser;
use crate::ast::{
    ClassDecl, ClassExpr, ClassSigField, ClassType, ClassTypeDecl, ConstructorArgs,
    ConstructorDecl, ExceptionDecl, ExceptionDeclKind, ExternalDecl, FunctorParam, InjectivityFlag,
    ModExpr, ModType, ModuleBinding, MutableFlag, OverrideFlag, ParamLabel, PrivateFlag, RecFlag,
    RecordFieldDecl, SigItem, StructItem, TypeDecl, TypeDeclKind, TypeExtension, TypeParam,
    Variance, VirtualFlag, WithConstraint,
};
use olang_error::OlangResult;
use olang_types::compiler::{
    ClassExprId, ClassTypeId, ModExprId, ModTypeId, SigItemId, StructItemId,
};

impl Unparser<'_> {
    /// Emits formal [`TypeParam`]s (`'a ` or `('a, +'b) `).
    ///
    /// # Arguments
    /// * `params` - Slice of [`TypeParam`]s.
    /// * `bracketed` - `true` for `[ 'a, 'b ] ` class parameters, `false` for `('a, 'b) ` type parameters.
    pub(super) fn emit_type_params(&mut self, params: &[TypeParam], bracketed: bool) {
        if params.is_empty() {
            return;
        }
        if bracketed {
            self.out.push('[');
            for (idx, tp) in params.iter().enumerate() {
                if idx > 0 {
                    self.out.push_str(", ");
                }
                self.emit_single_type_param(tp);
            }
            self.out.push_str("] ");
        } else if let [only] = params {
            self.emit_single_type_param(only);
            self.out.push(' ');
        } else {
            self.out.push('(');
            for (idx, tp) in params.iter().enumerate() {
                if idx > 0 {
                    self.out.push_str(", ");
                }
                self.emit_single_type_param(tp);
            }
            self.out.push_str(") ");
        }
    }

    /// Emits one [`TypeParam`].
    ///
    /// # Arguments
    /// * `tp` - [`TypeParam`] to format.
    pub(super) fn emit_single_type_param(&mut self, tp: &TypeParam) {
        match tp.variance {
            Variance::Invariant => {}
            Variance::Covariant => self.out.push('+'),
            Variance::Contravariant => self.out.push('-'),
            Variance::Bivariant => self.out.push_str("+-"),
        }
        if tp.injectivity == InjectivityFlag::Injective {
            self.out.push('!');
        }
        match &tp.name {
            Some(tv) => {
                self.out.push('\'');
                self.out.push_str(tv);
            }
            None => self.out.push('_'),
        }
    }

    /// Emits `and`-separated [`TypeDecl`]s after `type [nonrec] `.
    ///
    /// # Arguments
    /// * `decls` - Slice of [`TypeDecl`]s.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid type IDs.
    pub(super) fn emit_type_decls_body(&mut self, decls: &[TypeDecl]) -> OlangResult<()> {
        for (idx, d) in decls.iter().enumerate() {
            if idx > 0 {
                self.out.push_str(" and ");
            }
            self.emit_type_params(&d.params, false);
            self.out.push_str(d.name.as_str());
            if let Some(m) = d.manifest {
                self.out.push_str(" = ");
                if d.private_flag == PrivateFlag::Private
                    && matches!(d.kind, TypeDeclKind::Abstract)
                {
                    self.out.push_str("private ");
                }
                self.emit_type(m, false)?;
            }
            self.emit_type_repr_suffix(d.private_flag, &d.kind)?;
            for &(lhs, rhs) in &d.constraints {
                self.out.push_str(" constraint ");
                self.emit_type(lhs, false)?;
                self.out.push_str(" = ");
                self.emit_type(rhs, false)?;
            }
            self.emit_attrs(&d.attrs)?;
        }
        Ok(())
    }

    /// Emits the `= [private] kind` representation suffix of a [`TypeDecl`] or [`WithConstraint::TypeRebind`].
    ///
    /// # Arguments
    /// * `private_flag` - [`PrivateFlag`] on the representation.
    /// * `kind` - [`TypeDeclKind`] body.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid type IDs.
    pub(super) fn emit_type_repr_suffix(
        &mut self,
        private_flag: PrivateFlag,
        kind: &TypeDeclKind,
    ) -> OlangResult<()> {
        match kind {
            TypeDeclKind::Abstract => {}
            TypeDeclKind::Open => {
                self.out.push_str(" = ");
                if private_flag == PrivateFlag::Private {
                    self.out.push_str("private ");
                }
                self.out.push_str("..");
            }
            TypeDeclKind::External(tag) => {
                self.out.push_str(" = external \"");
                for b in tag.as_str().bytes() {
                    self.emit_escaped_byte(b, false);
                }
                self.out.push('"');
            }
            TypeDeclKind::Record(fields) => {
                self.out.push_str(" = ");
                if private_flag == PrivateFlag::Private {
                    self.out.push_str("private ");
                }
                self.emit_record_field_decls(fields)?;
            }
            TypeDeclKind::Variant(ctors) => {
                self.out.push_str(" = ");
                if private_flag == PrivateFlag::Private {
                    self.out.push_str("private ");
                }
                for c in ctors {
                    self.out.push_str("| ");
                    self.emit_constructor_decl(c)?;
                    self.out.push(' ');
                }
            }
        }
        Ok(())
    }

    /// Emits `{ [mutable] f : ty [@atomic]; ... }` record field declarations.
    ///
    /// # Arguments
    /// * `fields` - Slice of [`RecordFieldDecl`]s.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid type IDs.
    pub(super) fn emit_record_field_decls(
        &mut self,
        fields: &[RecordFieldDecl],
    ) -> OlangResult<()> {
        self.out.push_str("{ ");
        for (idx, rf) in fields.iter().enumerate() {
            if idx > 0 {
                self.out.push_str("; ");
            }
            if rf.mutable_flag == MutableFlag::Mutable {
                self.out.push_str("mutable ");
            }
            self.out.push_str(rf.name.as_str());
            self.out.push_str(" : ");
            self.emit_type(rf.ty, false)?;
            self.emit_attrs(&rf.attrs)?;
        }
        self.out.push_str(" }");
        Ok(())
    }

    /// Emits a single [`ConstructorDecl`].
    ///
    /// # Arguments
    /// * `c` - [`ConstructorDecl`] to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid type IDs.
    pub(super) fn emit_constructor_decl(&mut self, c: &ConstructorDecl) -> OlangResult<()> {
        self.out.push_str(c.name.as_str());
        if let Some(ret) = c.gadt_ret {
            self.out.push_str(" : ");
            if !c.explicit_type_vars.is_empty() {
                self.out.push_str("type ");
                for (idx, tv) in c.explicit_type_vars.iter().enumerate() {
                    if idx > 0 {
                        self.out.push(' ');
                    }
                    self.out.push_str(tv.as_str());
                }
                self.out.push_str(". ");
            } else if !c.vars.is_empty() {
                for (idx, v) in c.vars.iter().enumerate() {
                    if idx > 0 {
                        self.out.push(' ');
                    }
                    self.out.push('\'');
                    self.out.push_str(v);
                }
                self.out.push_str(". ");
            }
            match &c.args {
                ConstructorArgs::Tuple(ts) if ts.is_empty() => {}
                ConstructorArgs::Tuple(ts) => {
                    for (idx, &t) in ts.iter().enumerate() {
                        if idx > 0 {
                            self.out.push_str(" * ");
                        }
                        self.emit_type(t, true)?;
                    }
                    self.out.push_str(" -> ");
                }
                ConstructorArgs::InlineRecord(fields) => {
                    self.emit_record_field_decls(fields)?;
                    self.out.push_str(" -> ");
                }
            }
            self.emit_type(ret, true)?;
        } else {
            match &c.args {
                ConstructorArgs::Tuple(ts) if ts.is_empty() => {}
                ConstructorArgs::Tuple(ts) => {
                    self.out.push_str(" of ");
                    for (idx, &t) in ts.iter().enumerate() {
                        if idx > 0 {
                            self.out.push_str(" * ");
                        }
                        self.emit_type(t, true)?;
                    }
                }
                ConstructorArgs::InlineRecord(fields) => {
                    self.out.push_str(" of ");
                    self.emit_record_field_decls(fields)?;
                }
            }
        }
        self.emit_attrs(&c.attrs)?;
        Ok(())
    }

    /// Emits a [`TypeExtension`] (`type _ Effect.t += ...`) after `type `.
    ///
    /// # Arguments
    /// * `ext` - [`TypeExtension`] to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid type IDs.
    pub(super) fn emit_type_extension(&mut self, ext: &TypeExtension) -> OlangResult<()> {
        self.emit_type_params(&ext.params, false);
        self.emit_qual_lower(&ext.path);
        self.out.push_str(" += ");
        if ext.private_flag == PrivateFlag::Private {
            self.out.push_str("private ");
        }
        for c in &ext.constructors {
            self.out.push_str("| ");
            self.emit_constructor_decl(c)?;
            self.out.push(' ');
        }
        self.emit_attrs(&ext.attrs)?;
        Ok(())
    }

    /// Emits an [`ExceptionDecl`] after `exception `.
    ///
    /// # Arguments
    /// * `exn` - [`ExceptionDecl`] to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid type IDs.
    pub(super) fn emit_exception_decl(&mut self, exn: &ExceptionDecl) -> OlangResult<()> {
        match &exn.kind {
            ExceptionDeclKind::Rebind(target) => {
                self.out.push_str(exn.name.as_str());
                self.out.push_str(" = ");
                self.emit_qual_upper(target);
            }
            ExceptionDeclKind::Constructor { args, gadt_ret } => {
                let synth = ConstructorDecl {
                    name: exn.name.clone(),
                    vars: Vec::new(),
                    explicit_type_vars: Vec::new(),
                    args: args.clone(),
                    gadt_ret: *gadt_ret,
                    attrs: Vec::new(),
                    span: exn.span,
                };
                self.emit_constructor_decl(&synth)?;
            }
        }
        self.emit_attrs(&exn.attrs)?;
        Ok(())
    }

    /// Emits an [`ExternalDecl`] after `external `.
    ///
    /// # Arguments
    /// * `ext` - [`ExternalDecl`] to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid type IDs.
    pub(super) fn emit_external_decl(&mut self, ext: &ExternalDecl) -> OlangResult<()> {
        self.emit_value_name(&ext.name);
        self.out.push_str(" : ");
        self.emit_type(ext.ty, false)?;
        self.out.push_str(" =");
        for sym in &ext.primitives {
            self.out.push_str(" \"");
            for b in sym.bytes() {
                self.emit_escaped_byte(b, false);
            }
            self.out.push('"');
        }
        self.emit_attrs(&ext.attrs)?;
        Ok(())
    }

    /// Emits a [`FunctorParam`].
    ///
    /// # Arguments
    /// * `fp` - [`FunctorParam`] to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid module-type IDs.
    pub(super) fn emit_functor_param(&mut self, fp: &FunctorParam) -> OlangResult<()> {
        match fp {
            FunctorParam::Unit => self.out.push_str("()"),
            FunctorParam::Named { name, sig_ty } => {
                self.out.push('(');
                match name {
                    Some(u) => self.out.push_str(u.as_str()),
                    None => self.out.push('_'),
                }
                self.out.push_str(" : ");
                self.emit_mod_type(*sig_ty)?;
                self.out.push(')');
            }
        }
        Ok(())
    }

    /// Emits a [`ModExprId`].
    ///
    /// # Arguments
    /// * `id` - [`ModExprId`] handle.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    pub(super) fn emit_mod_expr(&mut self, id: ModExprId) -> OlangResult<()> {
        let node = self.arena.get(id)?;
        match &node.kind {
            ModExpr::Path(mp) => self.emit_mod_path(mp),
            ModExpr::Struct(items) => {
                self.out.push_str("struct\n");
                self.emit_struct_items(items, true)?;
                self.out.push_str("end");
            }
            ModExpr::Functor { param, body } => {
                self.out.push_str("functor ");
                self.emit_functor_param(param)?;
                self.out.push_str(" -> ");
                self.emit_mod_expr(*body)?;
            }
            ModExpr::Apply { functor, arg } => {
                self.emit_mod_expr(*functor)?;
                self.out.push('(');
                if let Some(a) = arg {
                    self.emit_mod_expr(*a)?;
                }
                self.out.push(')');
            }
            ModExpr::Constraint { expr, sig_ty } => {
                self.out.push('(');
                self.emit_mod_expr(*expr)?;
                self.out.push_str(" : ");
                self.emit_mod_type(*sig_ty)?;
                self.out.push(')');
            }
            ModExpr::Unpack { expr, sig_ty } => {
                self.out.push_str("(val ");
                self.emit_expr(*expr, false)?;
                if let Some(pkg) = sig_ty {
                    self.out.push_str(" : ");
                    self.emit_package_type(pkg)?;
                }
                self.out.push(')');
            }
            ModExpr::Extension { name, payload } => {
                self.out.push_str("[%");
                self.out.push_str(name.as_str());
                self.emit_attr_payload(payload)?;
                self.out.push(']');
            }
        }
        Ok(())
    }

    /// Emits a [`ModTypeId`].
    ///
    /// # Arguments
    /// * `id` - [`ModTypeId`] handle.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    pub(super) fn emit_mod_type(&mut self, id: ModTypeId) -> OlangResult<()> {
        let node = self.arena.get(id)?;
        match &node.kind {
            ModType::Path(p) => self.emit_qual_mod_type(p),
            ModType::Sig(items) => {
                self.out.push_str("sig\n");
                self.emit_sig_items(items, true)?;
                self.out.push_str("end");
            }
            ModType::Functor { param, result } => {
                self.out.push_str("functor ");
                self.emit_functor_param(param)?;
                self.out.push_str(" -> ");
                self.emit_mod_type(*result)?;
            }
            ModType::With { base, constraints } => {
                self.out.push('(');
                self.emit_mod_type(*base)?;
                self.out.push_str(" with ");
                for (idx, wc) in constraints.iter().enumerate() {
                    if idx > 0 {
                        self.out.push_str(" and ");
                    }
                    self.emit_with_constraint(wc)?;
                }
                self.out.push(')');
            }
            ModType::ModuleTypeOf(me) => {
                self.out.push_str("(module type of ");
                self.emit_mod_expr(*me)?;
                self.out.push(')');
            }
            ModType::Alias(mp) => self.emit_mod_path(mp),
            ModType::Extension { name, payload } => {
                self.out.push_str("[%");
                self.out.push_str(name.as_str());
                self.emit_attr_payload(payload)?;
                self.out.push(']');
            }
        }
        Ok(())
    }

    /// Emits one [`WithConstraint`].
    ///
    /// # Arguments
    /// * `wc` - [`WithConstraint`] to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid type IDs.
    pub(super) fn emit_with_constraint(&mut self, wc: &WithConstraint) -> OlangResult<()> {
        match wc {
            WithConstraint::TypeEq {
                params,
                path,
                private_flag,
                ty,
            } => {
                self.out.push_str("type ");
                self.emit_type_params(params, false);
                self.emit_qual_lower(path);
                self.out.push_str(" = ");
                if *private_flag == PrivateFlag::Private {
                    self.out.push_str("private ");
                }
                self.emit_type(*ty, false)?;
            }
            WithConstraint::TypeSubst { params, path, ty } => {
                self.out.push_str("type ");
                self.emit_type_params(params, false);
                self.emit_qual_lower(path);
                self.out.push_str(" := ");
                self.emit_type(*ty, false)?;
            }
            WithConstraint::ModuleEq { path, target } => {
                self.out.push_str("module ");
                self.emit_mod_path(path);
                self.out.push_str(" = ");
                self.emit_mod_path(target);
            }
            WithConstraint::ModuleSubst { path, target } => {
                self.out.push_str("module ");
                self.emit_mod_path(path);
                self.out.push_str(" := ");
                self.emit_mod_path(target);
            }
            WithConstraint::TypeRebind {
                params,
                path,
                manifest,
                private_flag,
                kind,
            } => {
                self.out.push_str("type ");
                self.emit_type_params(params, false);
                self.emit_qual_lower(path);
                self.out.push_str(" = ");
                self.emit_type(*manifest, false)?;
                self.emit_type_repr_suffix(*private_flag, kind)?;
            }
            WithConstraint::ModuleTypeEq { path, sig_ty } => {
                self.out.push_str("module type ");
                self.emit_qual_mod_type(path);
                self.out.push_str(" = ");
                self.emit_mod_type(*sig_ty)?;
            }
            WithConstraint::ModuleTypeSubst { path, sig_ty } => {
                self.out.push_str("module type ");
                self.emit_qual_mod_type(path);
                self.out.push_str(" := ");
                self.emit_mod_type(*sig_ty)?;
            }
        }
        Ok(())
    }

    /// Emits a [`ModuleBinding`] after `module `.
    ///
    /// # Arguments
    /// * `mb` - [`ModuleBinding`] to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    pub(super) fn emit_module_binding_body(&mut self, mb: &ModuleBinding) -> OlangResult<()> {
        match &mb.name {
            Some(u) => self.out.push_str(u.as_str()),
            None => self.out.push('_'),
        }
        for fp in &mb.params {
            self.out.push(' ');
            self.emit_functor_param(fp)?;
        }
        if let Some(st) = mb.sig_ty {
            self.out.push_str(" : ");
            self.emit_mod_type(st)?;
        }
        self.out.push_str(" = ");
        self.emit_mod_expr(mb.expr)?;
        self.emit_attrs(&mb.attrs)?;
        Ok(())
    }

    /// Emits a [`ClassExprId`].
    ///
    /// # Arguments
    /// * `id` - [`ClassExprId`] handle.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    pub(super) fn emit_class_expr(&mut self, id: ClassExprId) -> OlangResult<()> {
        let node = self.arena.get(id)?;
        match &node.kind {
            ClassExpr::Path { args, path } => {
                if !args.is_empty() {
                    self.out.push('[');
                    for (idx, &a) in args.iter().enumerate() {
                        if idx > 0 {
                            self.out.push_str(", ");
                        }
                        self.emit_type(a, false)?;
                    }
                    self.out.push_str("] ");
                }
                self.emit_qual_lower(path);
            }
            ClassExpr::Structure(body) => {
                self.out.push_str("object");
                self.emit_object_body(body)?;
                self.out.push_str(" end");
            }
            ClassExpr::Fun { param, body } => {
                self.out.push_str("fun ");
                self.emit_func_param(param)?;
                self.out.push_str(" -> ");
                self.emit_class_expr(*body)?;
            }
            ClassExpr::Apply { class_expr, args } => {
                self.emit_class_expr(*class_expr)?;
                for arg in args {
                    self.out.push(' ');
                    match &arg.label {
                        ParamLabel::Nolabel => self.emit_expr(arg.expr, true)?,
                        ParamLabel::Labeled(l) => {
                            self.out.push('~');
                            self.out.push_str(l.as_str());
                            self.out.push(':');
                            self.emit_expr(arg.expr, true)?;
                        }
                        ParamLabel::Optional(l) => {
                            self.out.push('?');
                            self.out.push_str(l.as_str());
                            self.out.push(':');
                            self.emit_expr(arg.expr, true)?;
                        }
                    }
                }
            }
            ClassExpr::Let {
                rec_flag,
                bindings,
                body,
            } => {
                self.out.push_str(match rec_flag {
                    RecFlag::NonRecursive => "let ",
                    RecFlag::Recursive => "let rec ",
                });
                for (idx, lb) in bindings.iter().enumerate() {
                    if idx > 0 {
                        self.out.push_str(" and ");
                    }
                    self.emit_let_binding(lb)?;
                }
                self.out.push_str(" in ");
                self.emit_class_expr(*body)?;
            }
            ClassExpr::Constraint {
                class_expr,
                class_ty,
            } => {
                self.out.push('(');
                self.emit_class_expr(*class_expr)?;
                self.out.push_str(" : ");
                self.emit_class_type(*class_ty)?;
                self.out.push(')');
            }
            ClassExpr::Extension { name, payload } => {
                self.out.push_str("[%");
                self.out.push_str(name.as_str());
                self.emit_attr_payload(payload)?;
                self.out.push(']');
            }
        }
        Ok(())
    }

    /// Emits a [`ClassTypeId`].
    ///
    /// # Arguments
    /// * `id` - [`ClassTypeId`] handle.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    pub(super) fn emit_class_type(&mut self, id: ClassTypeId) -> OlangResult<()> {
        let node = self.arena.get(id)?;
        match &node.kind {
            ClassType::Path { args, path } => {
                if !args.is_empty() {
                    self.out.push('[');
                    for (idx, &a) in args.iter().enumerate() {
                        if idx > 0 {
                            self.out.push_str(", ");
                        }
                        self.emit_type(a, false)?;
                    }
                    self.out.push_str("] ");
                }
                self.emit_qual_lower(path);
            }
            ClassType::Signature { self_ty, fields } => {
                self.out.push_str("object");
                if let Some(st) = self_ty {
                    self.out.push_str(" (");
                    self.emit_type(*st, false)?;
                    self.out.push(')');
                }
                for f in fields {
                    self.out.push(' ');
                    self.emit_class_sig_field(f)?;
                }
                self.out.push_str(" end");
            }
            ClassType::Arrow {
                label,
                domain,
                codomain,
            } => {
                match label {
                    ParamLabel::Nolabel => {}
                    ParamLabel::Labeled(l) => {
                        self.out.push_str(l.as_str());
                        self.out.push(':');
                    }
                    ParamLabel::Optional(l) => {
                        self.out.push('?');
                        self.out.push_str(l.as_str());
                        self.out.push(':');
                    }
                }
                self.emit_type(*domain, true)?;
                self.out.push_str(" -> ");
                self.emit_class_type(*codomain)?;
            }
            ClassType::Extension { name, payload } => {
                self.out.push_str("[%");
                self.out.push_str(name.as_str());
                self.emit_attr_payload(payload)?;
                self.out.push(']');
            }
        }
        Ok(())
    }

    /// Emits a single [`ClassSigField`].
    ///
    /// # Arguments
    /// * `f` - [`ClassSigField`] to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    pub(super) fn emit_class_sig_field(&mut self, f: &ClassSigField) -> OlangResult<()> {
        match f {
            ClassSigField::Inherit(ct) => {
                self.out.push_str("inherit ");
                self.emit_class_type(*ct)?;
            }
            ClassSigField::Val {
                mutable_flag,
                virtual_flag,
                name,
                ty,
            } => {
                self.out.push_str("val ");
                if *mutable_flag == MutableFlag::Mutable {
                    self.out.push_str("mutable ");
                }
                if *virtual_flag == VirtualFlag::Virtual {
                    self.out.push_str("virtual ");
                }
                self.out.push_str(name.as_str());
                self.out.push_str(" : ");
                self.emit_type(*ty, false)?;
            }
            ClassSigField::Method {
                private_flag,
                virtual_flag,
                name,
                ty,
            } => {
                self.out.push_str("method ");
                if *private_flag == PrivateFlag::Private {
                    self.out.push_str("private ");
                }
                if *virtual_flag == VirtualFlag::Virtual {
                    self.out.push_str("virtual ");
                }
                self.out.push_str(name.as_str());
                self.out.push_str(" : ");
                self.emit_type(*ty, false)?;
            }
            ClassSigField::Constraint(t1, t2) => {
                self.out.push_str("constraint ");
                self.emit_type(*t1, false)?;
                self.out.push_str(" = ");
                self.emit_type(*t2, false)?;
            }
            ClassSigField::FloatingAttr(attr) => self.emit_attribute(attr)?,
            ClassSigField::Extension { name, payload } => {
                self.out.push_str("[%%");
                self.out.push_str(name.as_str());
                self.emit_attr_payload(payload)?;
                self.out.push(']');
            }
            ClassSigField::Attributed { field, attrs } => {
                self.emit_class_sig_field(field)?;
                self.emit_attrs(attrs)?;
            }
        }
        Ok(())
    }

    /// Emits `and`-separated [`ClassDecl`]s after `class `.
    ///
    /// # Arguments
    /// * `cds` - Slice of [`ClassDecl`]s.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    pub(super) fn emit_class_decls(&mut self, cds: &[ClassDecl]) -> OlangResult<()> {
        for (idx, cd) in cds.iter().enumerate() {
            if idx > 0 {
                self.out.push_str(" and ");
            }
            if cd.virtual_flag == VirtualFlag::Virtual {
                self.out.push_str("virtual ");
            }
            self.emit_type_params(&cd.params, true);
            self.out.push_str(cd.name.as_str());
            for tp in &cd.term_params {
                self.out.push(' ');
                self.emit_func_param(tp)?;
            }
            if let Some(st) = cd.sig_ty {
                self.out.push_str(" : ");
                self.emit_class_type(st)?;
            }
            self.out.push_str(" = ");
            self.emit_class_expr(cd.body)?;
            self.emit_attrs(&cd.attrs)?;
        }
        Ok(())
    }

    /// Emits `and`-separated [`ClassTypeDecl`]s with `sep` (`" = "` or `" : "`).
    ///
    /// # Arguments
    /// * `cts` - Slice of [`ClassTypeDecl`]s.
    /// * `sep` - `" = "` for `class type`, `" : "` for `.mli` `class`.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    pub(super) fn emit_class_type_decls(
        &mut self,
        cts: &[ClassTypeDecl],
        sep: &str,
    ) -> OlangResult<()> {
        for (idx, ct) in cts.iter().enumerate() {
            if idx > 0 {
                self.out.push_str(" and ");
            }
            if ct.virtual_flag == VirtualFlag::Virtual {
                self.out.push_str("virtual ");
            }
            self.emit_type_params(&ct.params, true);
            self.out.push_str(ct.name.as_str());
            self.out.push_str(sep);
            self.emit_class_type(ct.body)?;
            self.emit_attrs(&ct.attrs)?;
        }
        Ok(())
    }

    /// Emits a list of [`StructItemId`]s terminated by `;;\n` so adjacent items never merge on re-parse.
    ///
    /// # Arguments
    /// * `items` - Slice of [`StructItemId`]s.
    /// * `indent` - Whether to indent lines inside `struct ... end`.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    pub(super) fn emit_struct_items(
        &mut self,
        items: &[StructItemId],
        indent: bool,
    ) -> OlangResult<()> {
        for &id in items {
            if indent {
                self.out.push_str("  ");
            }
            let node = self.arena.get(id)?;
            self.emit_struct_item_kind(&node.kind)?;
            self.emit_attrs(&node.attrs)?;
            self.out.push_str(";;\n");
        }
        Ok(())
    }

    /// Emits the body of a single [`StructItem`].
    ///
    /// # Arguments
    /// * `kind` - [`StructItem`] variant to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    pub(super) fn emit_struct_item_kind(&mut self, kind: &StructItem) -> OlangResult<()> {
        match kind {
            StructItem::Eval(e) => self.emit_expr(*e, false)?,
            StructItem::Value { rec_flag, bindings } => {
                self.out.push_str(match rec_flag {
                    RecFlag::NonRecursive => "let ",
                    RecFlag::Recursive => "let rec ",
                });
                for (idx, lb) in bindings.iter().enumerate() {
                    if idx > 0 {
                        self.out.push_str(" and ");
                    }
                    self.emit_let_binding(lb)?;
                }
            }
            StructItem::External(ext) => {
                self.out.push_str("external ");
                self.emit_external_decl(ext)?;
            }
            StructItem::Type { rec_flag, decls } => {
                self.out.push_str(match rec_flag {
                    RecFlag::Recursive => "type ",
                    RecFlag::NonRecursive => "type nonrec ",
                });
                self.emit_type_decls_body(decls)?;
            }
            StructItem::TypeExt(ext) => {
                self.out.push_str("type ");
                self.emit_type_extension(ext)?;
            }
            StructItem::Exception(exn) => {
                self.out.push_str("exception ");
                self.emit_exception_decl(exn)?;
            }
            StructItem::Module(mb) => {
                self.out.push_str("module ");
                self.emit_module_binding_body(mb)?;
            }
            StructItem::RecModule(recs) => {
                self.out.push_str("module rec ");
                for (idx, rm) in recs.iter().enumerate() {
                    if idx > 0 {
                        self.out.push_str(" and ");
                    }
                    self.out.push_str(rm.name.as_str());
                    self.out.push_str(" : ");
                    self.emit_mod_type(rm.sig_ty)?;
                    self.out.push_str(" = ");
                    self.emit_mod_expr(rm.expr)?;
                    self.emit_attrs(&rm.attrs)?;
                }
            }
            StructItem::ModuleType { name, sig_ty } => {
                self.out.push_str("module type ");
                self.emit_mod_type_name(name);
                if let Some(mt) = sig_ty {
                    self.out.push_str(" = ");
                    self.emit_mod_type(*mt)?;
                }
            }
            StructItem::Open {
                override_flag,
                expr,
            } => {
                self.out.push_str(match override_flag {
                    OverrideFlag::Fresh => "open ",
                    OverrideFlag::Override => "open! ",
                });
                self.emit_mod_expr(*expr)?;
            }
            StructItem::Include(me) => {
                self.out.push_str("include ");
                self.emit_mod_expr(*me)?;
            }
            StructItem::Class(cds) => {
                self.out.push_str("class ");
                self.emit_class_decls(cds)?;
            }
            StructItem::ClassType(cts) => {
                self.out.push_str("class type ");
                self.emit_class_type_decls(cts, " = ")?;
            }
            StructItem::FloatingAttr(attr) => self.emit_attribute(attr)?,
            StructItem::Extension { name, payload } => {
                self.out.push_str("[%%");
                self.out.push_str(name.as_str());
                self.emit_attr_payload(payload)?;
                self.out.push(']');
            }
        }
        Ok(())
    }

    /// Emits a list of [`SigItemId`]s terminated by `;;\n`.
    ///
    /// # Arguments
    /// * `items` - Slice of [`SigItemId`]s.
    /// * `indent` - Whether to indent lines inside `sig ... end`.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    pub(super) fn emit_sig_items(&mut self, items: &[SigItemId], indent: bool) -> OlangResult<()> {
        for &id in items {
            if indent {
                self.out.push_str("  ");
            }
            let node = self.arena.get(id)?;
            self.emit_sig_item_kind(&node.kind)?;
            self.emit_attrs(&node.attrs)?;
            self.out.push_str(";;\n");
        }
        Ok(())
    }

    /// Emits the body of a single [`SigItem`].
    ///
    /// # Arguments
    /// * `kind` - [`SigItem`] variant to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    pub(super) fn emit_sig_item_kind(&mut self, kind: &SigItem) -> OlangResult<()> {
        match kind {
            SigItem::Value { name, ty } => {
                self.out.push_str("val ");
                self.emit_value_name(name);
                self.out.push_str(" : ");
                self.emit_type(*ty, false)?;
            }
            SigItem::External(ext) => {
                self.out.push_str("external ");
                self.emit_external_decl(ext)?;
            }
            SigItem::Type { rec_flag, decls } => {
                self.out.push_str(match rec_flag {
                    RecFlag::Recursive => "type ",
                    RecFlag::NonRecursive => "type nonrec ",
                });
                self.emit_type_decls_body(decls)?;
            }
            SigItem::TypeExt(ext) => {
                self.out.push_str("type ");
                self.emit_type_extension(ext)?;
            }
            SigItem::Exception(exn) => {
                self.out.push_str("exception ");
                self.emit_exception_decl(exn)?;
            }
            SigItem::Module {
                name,
                params,
                sig_ty,
            } => {
                self.out.push_str("module ");
                match name {
                    Some(u) => self.out.push_str(u.as_str()),
                    None => self.out.push('_'),
                }
                for fp in params {
                    self.out.push(' ');
                    self.emit_functor_param(fp)?;
                }
                if matches!(self.arena.get(*sig_ty)?.kind, ModType::Alias(_)) {
                    self.out.push_str(" = ");
                } else {
                    self.out.push_str(" : ");
                }
                self.emit_mod_type(*sig_ty)?;
            }
            SigItem::RecModule(recs) => {
                self.out.push_str("module rec ");
                for (idx, (u, mt)) in recs.iter().enumerate() {
                    if idx > 0 {
                        self.out.push_str(" and ");
                    }
                    self.out.push_str(u.as_str());
                    self.out.push_str(" : ");
                    self.emit_mod_type(*mt)?;
                }
            }
            SigItem::ModuleType { name, sig_ty } => {
                self.out.push_str("module type ");
                self.emit_mod_type_name(name);
                if let Some(mt) = sig_ty {
                    self.out.push_str(" = ");
                    self.emit_mod_type(*mt)?;
                }
            }
            SigItem::Open {
                override_flag,
                path,
            } => {
                self.out.push_str(match override_flag {
                    OverrideFlag::Fresh => "open ",
                    OverrideFlag::Override => "open! ",
                });
                self.emit_mod_path(path);
            }
            SigItem::Include(mt) => {
                self.out.push_str("include ");
                self.emit_mod_type(*mt)?;
            }
            SigItem::Class(cs) => {
                self.out.push_str("class ");
                self.emit_class_type_decls(cs, " : ")?;
            }
            SigItem::ClassType(cts) => {
                self.out.push_str("class type ");
                self.emit_class_type_decls(cts, " = ")?;
            }
            SigItem::FloatingAttr(attr) => self.emit_attribute(attr)?,
            SigItem::Extension { name, payload } => {
                self.out.push_str("[%%");
                self.out.push_str(name.as_str());
                self.emit_attr_payload(payload)?;
                self.out.push(']');
            }
        }
        Ok(())
    }
}
