// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Core type expression, pattern, function parameter, and `let` constraint unparsing.

use super::{Unparser, pat_needs_parens};
use crate::ast::{
    ArrayKind, ClosedFlag, ConstructorHead, FuncParam, LetBinding, LetOpBinding, LetTypeConstraint,
    ObjectTypeField, PackageType, ParamLabel, Pattern, PolyVariantField, PolyVariantKind,
    PresenceFlag, RecordPatField, TypeExpr,
};
use olang_error::OlangResult;
use olang_types::compiler::{PatId, TypeExprId};

impl Unparser<'_> {
    /// Emits a [`PackageType`] (`S` or `S with type a = int and ...`).
    ///
    /// # Arguments
    /// * `pkg` - [`PackageType`] to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid type IDs.
    pub(super) fn emit_package_type(&mut self, pkg: &PackageType) -> OlangResult<()> {
        self.emit_qual_mod_type(&pkg.path);
        if !pkg.constraints.is_empty() {
            self.out.push_str(" with ");
            for (idx, (path, ty)) in pkg.constraints.iter().enumerate() {
                if idx > 0 {
                    self.out.push_str(" and ");
                }
                self.out.push_str("type ");
                self.emit_qual_lower(path);
                self.out.push_str(" = ");
                self.emit_type(*ty, false)?;
            }
        }
        Ok(())
    }

    /// Emits a [`TypeExprId`], wrapping non-atomic types in `(...)` when `wrap_compound` is `true`.
    ///
    /// # Arguments
    /// * `id` - [`TypeExprId`] handle.
    /// * `wrap_compound` - Whether arrows, tuples, aliases, and polytypes require outer parentheses.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if `id` is out of bounds.
    pub(super) fn emit_type(&mut self, id: TypeExprId, wrap_compound: bool) -> OlangResult<()> {
        let node = self.arena.get(id)?;
        let has_attrs = !node.attrs.is_empty();
        let needs_parens = has_attrs
            || matches!(node.kind, TypeExpr::Poly { .. })
            || (wrap_compound
                && matches!(
                    node.kind,
                    TypeExpr::Tuple(_)
                        | TypeExpr::Arrow { .. }
                        | TypeExpr::ModArrow { .. }
                        | TypeExpr::Alias { .. }
                ));
        if needs_parens {
            self.out.push('(');
        }
        self.emit_type_kind(&node.kind)?;
        self.emit_attrs(&node.attrs)?;
        if needs_parens {
            self.out.push(')');
        }
        Ok(())
    }

    /// Emits the inner surface syntax of a [`TypeExpr`].
    ///
    /// # Arguments
    /// * `kind` - [`TypeExpr`] variant to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    pub(super) fn emit_type_kind(&mut self, kind: &TypeExpr) -> OlangResult<()> {
        match kind {
            TypeExpr::Any => self.out.push('_'),
            TypeExpr::Var(tv) => {
                self.out.push('\'');
                self.out.push_str(tv);
            }
            TypeExpr::Tuple(slots) => {
                for (idx, (lbl, sub)) in slots.iter().enumerate() {
                    if idx > 0 {
                        self.out.push_str(" * ");
                    }
                    if let Some(l) = lbl {
                        self.out.push_str(l.as_str());
                        self.out.push(':');
                    }
                    self.emit_type(*sub, true)?;
                }
            }
            TypeExpr::Arrow {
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
                self.emit_type(*codomain, false)?;
            }
            TypeExpr::ModArrow { name, sig_ty, body } => {
                self.out.push_str("(module ");
                self.out.push_str(name.as_str());
                self.out.push_str(" : ");
                self.emit_mod_type(*sig_ty)?;
                self.out.push_str(") -> ");
                self.emit_type(*body, false)?;
            }
            TypeExpr::Constr { args, path } => {
                self.emit_type_arg_prefix(args)?;
                self.emit_qual_lower(path);
            }
            TypeExpr::ClassPath { args, path } => {
                self.emit_type_arg_prefix(args)?;
                self.out.push('#');
                self.emit_qual_lower(path);
            }
            TypeExpr::Object { fields, open_row } => self.emit_object_type(fields, *open_row)?,
            TypeExpr::Alias { ty, alias } => {
                self.emit_type(*ty, true)?;
                self.out.push_str(" as '");
                self.out.push_str(alias);
            }
            TypeExpr::Poly { vars, body } => {
                for (idx, v) in vars.iter().enumerate() {
                    if idx > 0 {
                        self.out.push(' ');
                    }
                    self.out.push('\'');
                    self.out.push_str(v);
                }
                self.out.push_str(". ");
                self.emit_type(*body, false)?;
            }
            TypeExpr::PolyVariant {
                kind: pv_kind,
                fields,
                gt_tags,
            } => self.emit_poly_variant_type(*pv_kind, fields, gt_tags)?,
            TypeExpr::Package(pkg) => {
                self.out.push_str("(module ");
                self.emit_package_type(pkg)?;
                self.out.push(')');
            }
            TypeExpr::Extension { name, payload } => {
                self.out.push_str("[%");
                self.out.push_str(name.as_str());
                self.emit_attr_payload(payload)?;
                self.out.push(']');
            }
        }
        Ok(())
    }

    /// Emits `< ... >` structural object types.
    ///
    /// # Arguments
    /// * `fields` - Object method and inherited fields.
    /// * `open_row` - Closed vs `..` open row flag.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid type IDs.
    pub(super) fn emit_object_type(
        &mut self,
        fields: &[ObjectTypeField],
        open_row: ClosedFlag,
    ) -> OlangResult<()> {
        self.out.push_str("< ");
        for (idx, f) in fields.iter().enumerate() {
            if idx > 0 {
                self.out.push_str("; ");
            }
            match f {
                ObjectTypeField::Method { name, ty } => {
                    self.out.push_str(name.as_str());
                    self.out.push_str(" : ");
                    self.emit_type(*ty, false)?;
                }
                ObjectTypeField::Inherit(ty) => self.emit_type(*ty, false)?,
            }
        }
        if open_row == ClosedFlag::Open {
            if !fields.is_empty() {
                self.out.push_str("; ");
            }
            self.out.push_str("..");
        }
        self.out.push_str(" >");
        Ok(())
    }

    /// Emits `[ ... ]`, `[> ... ]`, or ``[< ... > `Tag ]`` polymorphic variant types.
    ///
    /// # Arguments
    /// * `kind` - [`PolyVariantKind`].
    /// * `fields` - Row fields.
    /// * `gt_tags` - Required lower-bound tags after `>`.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid type IDs.
    pub(super) fn emit_poly_variant_type(
        &mut self,
        kind: PolyVariantKind,
        fields: &[PolyVariantField],
        gt_tags: &[olang_types::compiler::PolyVarName],
    ) -> OlangResult<()> {
        self.out.push_str(match kind {
            PolyVariantKind::Exact => "[ ",
            PolyVariantKind::Open => "[> ",
            PolyVariantKind::Closed => "[< ",
        });
        for (idx, f) in fields.iter().enumerate() {
            if idx > 0 {
                self.out.push_str(" | ");
            }
            match f {
                PolyVariantField::Tag {
                    name,
                    empty_conjunct,
                    payloads,
                } => {
                    self.out.push('`');
                    self.out.push_str(name.as_str());
                    if !payloads.is_empty() {
                        self.out.push_str(" of ");
                        if *empty_conjunct == PresenceFlag::Present {
                            self.out.push_str("& ");
                        }
                        for (p_idx, &pty) in payloads.iter().enumerate() {
                            if p_idx > 0 {
                                self.out.push_str(" & ");
                            }
                            self.emit_type(pty, true)?;
                        }
                    }
                }
                PolyVariantField::Inherit(ty) => self.emit_type(*ty, false)?,
            }
        }
        if !gt_tags.is_empty() {
            self.out.push_str(" >");
            for tag in gt_tags {
                self.out.push_str(" `");
                self.out.push_str(tag.as_str());
            }
        }
        self.out.push_str(" ]");
        Ok(())
    }

    /// Emits `t ` or `(t1, t2) ` prefix arguments before a type or `#class` path.
    ///
    /// # Arguments
    /// * `args` - Prefix type arguments.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid type IDs.
    pub(super) fn emit_type_arg_prefix(&mut self, args: &[TypeExprId]) -> OlangResult<()> {
        if let [single] = args {
            self.emit_type(*single, true)?;
            self.out.push(' ');
        } else if !args.is_empty() {
            self.out.push('(');
            for (idx, &a) in args.iter().enumerate() {
                if idx > 0 {
                    self.out.push_str(", ");
                }
                self.emit_type(a, false)?;
            }
            self.out.push_str(") ");
        }
        Ok(())
    }

    /// Emits a [`PatId`], wrapping compound patterns in `(...)` when `wrap_compound` is `true`.
    ///
    /// # Arguments
    /// * `id` - [`PatId`] handle.
    /// * `wrap_compound` - `true` when emitting a `simple_pattern` (constructor arg or `let f p` param).
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if `id` is out of bounds.
    pub(super) fn emit_pat(&mut self, id: PatId, wrap_compound: bool) -> OlangResult<()> {
        let node = self.arena.get(id)?;
        let needs_parens = wrap_compound && pat_needs_parens(&node.kind);
        if needs_parens {
            self.out.push('(');
        }
        self.emit_pat_kind(&node.kind)?;
        if needs_parens {
            self.out.push(')');
        }
        Ok(())
    }

    /// Emits the inner surface syntax of a [`Pattern`].
    ///
    /// # Arguments
    /// * `kind` - [`Pattern`] variant to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    pub(super) fn emit_pat_kind(&mut self, kind: &Pattern) -> OlangResult<()> {
        match kind {
            Pattern::Any => self.out.push('_'),
            Pattern::Var(vn) => self.emit_value_name(vn),
            Pattern::Alias { pat, alias } => {
                self.emit_pat(*pat, true)?;
                self.out.push_str(" as ");
                self.out.push_str(alias.as_str());
            }
            Pattern::Constant(c) => self.emit_constant(c),
            Pattern::Interval { lo, hi } => {
                self.emit_constant(lo);
                self.out.push_str(" .. ");
                self.emit_constant(hi);
            }
            Pattern::Tuple { items, closed } => self.emit_tuple_pat(items, *closed)?,
            Pattern::Construct {
                ctor,
                type_vars,
                arg,
            } => self.emit_construct_pat(ctor, type_vars, *arg)?,
            Pattern::PolyVariant { tag, arg } => {
                self.out.push('`');
                self.out.push_str(tag.as_str());
                if let Some(sub) = arg {
                    self.out.push(' ');
                    self.emit_pat(*sub, true)?;
                }
            }
            Pattern::Record { fields, closed } => self.emit_record_pat(fields, *closed)?,
            Pattern::Array { kind: arr_k, elems } => self.emit_array_pat(*arr_k, elems)?,
            Pattern::Or { left, right } => {
                self.emit_pat(*left, true)?;
                self.out.push_str(" | ");
                self.emit_pat(*right, true)?;
            }
            Pattern::Constraint { pat, ty } => {
                self.out.push('(');
                self.emit_pat(*pat, false)?;
                self.out.push_str(" : ");
                self.emit_type(*ty, false)?;
                self.out.push(')');
            }
            Pattern::TypeDispatch(path) => {
                self.out.push('#');
                self.emit_qual_lower(path);
            }
            Pattern::Lazy(sub) => {
                self.out.push_str("lazy ");
                self.emit_pat(*sub, true)?;
            }
            Pattern::UnpackModule { name, sig_ty } => {
                self.emit_unpack_pat(name.as_ref(), sig_ty.as_ref())?;
            }
            Pattern::Exception(sub) => {
                self.out.push_str("exception ");
                self.emit_pat(*sub, true)?;
            }
            Pattern::Effect { eff_pat, cont_pat } => {
                self.out.push_str("effect ");
                self.emit_pat(*eff_pat, true)?;
                self.out.push_str(", ");
                self.emit_pat(*cont_pat, true)?;
            }
            Pattern::Open { module_path, pat } => {
                self.emit_mod_path(module_path);
                self.out.push_str(".(");
                self.emit_pat(*pat, false)?;
                self.out.push(')');
            }
            Pattern::Attributed { pat, attrs } => {
                self.out.push('(');
                self.emit_pat(*pat, false)?;
                self.emit_attrs(attrs)?;
                self.out.push(')');
            }
            Pattern::Extension { name, payload } => {
                self.out.push_str("[%");
                self.out.push_str(name.as_str());
                self.emit_attr_payload(payload)?;
                self.out.push(']');
            }
        }
        Ok(())
    }

    /// Emits an unlabeled, labeled, or `..` open tuple pattern.
    ///
    /// # Arguments
    /// * `items` - Tuple pattern slots.
    /// * `closed` - Closed vs `..` open tuple flag.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    pub(super) fn emit_tuple_pat(
        &mut self,
        items: &[(Option<olang_types::compiler::LabelIdent>, PatId)],
        closed: ClosedFlag,
    ) -> OlangResult<()> {
        for (idx, (lbl, sub)) in items.iter().enumerate() {
            if idx > 0 {
                self.out.push_str(", ");
            }
            if let Some(l) = lbl {
                self.out.push('~');
                self.out.push_str(l.as_str());
                self.out.push(':');
            }
            self.emit_pat(*sub, true)?;
        }
        if closed == ClosedFlag::Open {
            self.out.push_str(", ..");
        }
        Ok(())
    }

    /// Emits `{ f1 = p1; _ }` record patterns.
    ///
    /// # Arguments
    /// * `fields` - Record pattern fields.
    /// * `closed` - Closed vs `_` open flag.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    pub(super) fn emit_record_pat(
        &mut self,
        fields: &[RecordPatField],
        closed: ClosedFlag,
    ) -> OlangResult<()> {
        self.out.push_str("{ ");
        for (idx, rf) in fields.iter().enumerate() {
            if idx > 0 {
                self.out.push_str("; ");
            }
            self.emit_record_pat_field(rf)?;
        }
        if closed == ClosedFlag::Open {
            if !fields.is_empty() {
                self.out.push_str("; ");
            }
            self.out.push('_');
        }
        self.out.push_str(" }");
        Ok(())
    }

    /// Emits `[| ... |]` or `[|: ... :|]` array patterns.
    ///
    /// # Arguments
    /// * `arr_k` - [`ArrayKind`].
    /// * `elems` - Element [`PatId`]s.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    pub(super) fn emit_array_pat(&mut self, arr_k: ArrayKind, elems: &[PatId]) -> OlangResult<()> {
        self.emit_array_delim_open(arr_k, elems.is_empty());
        for (idx, &el) in elems.iter().enumerate() {
            if idx > 0 {
                self.out.push_str("; ");
            }
            self.emit_pat(el, false)?;
        }
        self.emit_array_delim_close(arr_k, elems.is_empty());
        Ok(())
    }

    /// Emits `(module M [: S])` unpack patterns.
    ///
    /// # Arguments
    /// * `name` - Optional module binder.
    /// * `sig_ty` - Optional [`PackageType`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    pub(super) fn emit_unpack_pat(
        &mut self,
        name: Option<&olang_types::compiler::UpperIdent>,
        sig_ty: Option<&PackageType>,
    ) -> OlangResult<()> {
        self.out.push_str("(module ");
        match name {
            Some(u) => self.out.push_str(u.as_str()),
            None => self.out.push('_'),
        }
        if let Some(pkg) = sig_ty {
            self.out.push_str(" : ");
            self.emit_package_type(pkg)?;
        }
        self.out.push(')');
        Ok(())
    }

    /// Emits `[]`, `h :: t`, or `Ctor (type a) arg` constructor patterns.
    ///
    /// # Arguments
    /// * `ctor` - [`ConstructorHead`].
    /// * `type_vars` - Existential GADT binders.
    /// * `arg` - Optional payload [`PatId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    pub(super) fn emit_construct_pat(
        &mut self,
        ctor: &ConstructorHead<PatId>,
        type_vars: &[olang_types::compiler::LowerIdent],
        arg: Option<PatId>,
    ) -> OlangResult<()> {
        match ctor {
            ConstructorHead::Nil => self.out.push_str("[]"),
            ConstructorHead::Cons(hd, tl) => {
                self.emit_pat(*hd, true)?;
                self.out.push_str(" :: ");
                self.emit_pat(*tl, true)?;
            }
            ConstructorHead::Named(path) => {
                self.emit_qual_upper(path);
                if !type_vars.is_empty() {
                    self.out.push_str(" (type");
                    for tv in type_vars {
                        self.out.push(' ');
                        self.out.push_str(tv.as_str());
                    }
                    self.out.push(')');
                }
                if let Some(sub) = arg {
                    self.out.push(' ');
                    self.emit_pat(sub, true)?;
                }
            }
        }
        Ok(())
    }

    /// Emits one [`RecordPatField`].
    ///
    /// # Arguments
    /// * `rf` - [`RecordPatField`] to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid pattern IDs.
    pub(super) fn emit_record_pat_field(&mut self, rf: &RecordPatField) -> OlangResult<()> {
        self.emit_qual_lower(&rf.field);
        if let Some(sub) = rf.pat {
            self.out.push_str(" = ");
            self.emit_pat(sub, false)?;
        }
        Ok(())
    }

    /// Emits `[|` / `[|:` / `[||]` / `[|::|]` opening array delimiters.
    ///
    /// # Arguments
    /// * `kind` - [`ArrayKind`].
    /// * `is_empty` - Whether the array has 0 elements.
    pub(super) fn emit_array_delim_open(&mut self, kind: ArrayKind, is_empty: bool) {
        match (kind, is_empty) {
            (ArrayKind::MutableOrInferred, true) => self.out.push_str("[||]"),
            (ArrayKind::MutableOrInferred, false) => self.out.push_str("[| "),
            (ArrayKind::ImmutableIarray, true) => self.out.push_str("[|::|]"),
            (ArrayKind::ImmutableIarray, false) => self.out.push_str("[|: "),
        }
    }

    /// Emits ` |]` or ` :|]` closing array delimiters when non-empty.
    ///
    /// # Arguments
    /// * `kind` - [`ArrayKind`].
    /// * `is_empty` - Whether the array has 0 elements (already closed by [`Self::emit_array_delim_open`]).
    pub(super) fn emit_array_delim_close(&mut self, kind: ArrayKind, is_empty: bool) {
        if !is_empty {
            match kind {
                ArrayKind::MutableOrInferred => self.out.push_str(" |]"),
                ArrayKind::ImmutableIarray => self.out.push_str(" :|]"),
            }
        }
    }

    /// Emits a formal [`FuncParam`].
    ///
    /// # Arguments
    /// * `param` - [`FuncParam`] to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    pub(super) fn emit_func_param(&mut self, param: &FuncParam) -> OlangResult<()> {
        match param {
            FuncParam::NewType(types) => {
                self.out.push_str("(type");
                for t in types {
                    self.out.push(' ');
                    self.out.push_str(t.as_str());
                }
                self.out.push(')');
            }
            FuncParam::Module { name, sig_ty } => {
                self.out.push_str("(module ");
                match name {
                    Some(u) => self.out.push_str(u.as_str()),
                    None => self.out.push('_'),
                }
                self.out.push_str(" : ");
                self.emit_mod_type(*sig_ty)?;
                self.out.push(')');
            }
            FuncParam::Val {
                label,
                default,
                pat,
            } => match label {
                ParamLabel::Nolabel => self.emit_pat(*pat, true)?,
                ParamLabel::Labeled(lbl) => {
                    self.out.push('~');
                    self.out.push_str(lbl.as_str());
                    self.out.push(':');
                    self.emit_pat(*pat, true)?;
                }
                ParamLabel::Optional(lbl) => {
                    self.out.push('?');
                    self.out.push_str(lbl.as_str());
                    self.out.push(':');
                    if let Some(def_e) = default {
                        self.out.push('(');
                        self.emit_pat(*pat, false)?;
                        self.out.push_str(" = ");
                        self.emit_expr(*def_e, false)?;
                        self.out.push(')');
                    } else {
                        self.emit_pat(*pat, true)?;
                    }
                }
            },
        }
        Ok(())
    }

    /// Emits an optional [`LetTypeConstraint`].
    ///
    /// # Arguments
    /// * `tc` - [`LetTypeConstraint`] to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid type IDs.
    pub(super) fn emit_let_constraint(&mut self, tc: &LetTypeConstraint) -> OlangResult<()> {
        match tc {
            LetTypeConstraint::Simple(ty) => {
                self.out.push_str(" : ");
                self.emit_type(*ty, false)?;
            }
            LetTypeConstraint::Poly { vars, ty } => {
                self.out.push_str(" : ");
                for (idx, v) in vars.iter().enumerate() {
                    if idx > 0 {
                        self.out.push(' ');
                    }
                    self.out.push('\'');
                    self.out.push_str(v);
                }
                self.out.push_str(". ");
                self.emit_type(*ty, false)?;
            }
            LetTypeConstraint::LocallyAbstract { types, ty } => {
                self.out.push_str(" : type");
                for t in types {
                    self.out.push(' ');
                    self.out.push_str(t.as_str());
                }
                self.out.push_str(". ");
                self.emit_type(*ty, false)?;
            }
            LetTypeConstraint::Coerce { ground, target } => {
                if let Some(g) = ground {
                    self.out.push_str(" : ");
                    self.emit_type(*g, false)?;
                }
                self.out.push_str(" :> ");
                self.emit_type(*target, false)?;
            }
        }
        Ok(())
    }

    /// Emits the left-hand side (`pat params [: constraint]`) of a [`LetBinding`].
    ///
    /// # Arguments
    /// * `lb` - [`LetBinding`] whose LHS is formatted.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    pub(super) fn emit_let_binding_lhs(&mut self, lb: &LetBinding) -> OlangResult<()> {
        self.emit_pat(lb.pat, !lb.params.is_empty())?;
        for param in &lb.params {
            self.out.push(' ');
            self.emit_func_param(param)?;
        }
        if let Some(tc) = &lb.ty_constraint {
            self.emit_let_constraint(tc)?;
        }
        Ok(())
    }

    /// Emits a single [`LetBinding`].
    ///
    /// # Arguments
    /// * `lb` - [`LetBinding`] to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    pub(super) fn emit_let_binding(&mut self, lb: &LetBinding) -> OlangResult<()> {
        self.emit_let_binding_lhs(lb)?;
        self.out.push_str(" = ");
        self.emit_expr(lb.expr, false)?;
        self.emit_attrs(&lb.attrs)?;
        Ok(())
    }

    /// Emits a single [`LetOpBinding`].
    ///
    /// # Arguments
    /// * `lob` - [`LetOpBinding`] to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    pub(super) fn emit_letop_binding(&mut self, lob: &LetOpBinding) -> OlangResult<()> {
        self.emit_pat(lob.pat, !lob.params.is_empty())?;
        for param in &lob.params {
            self.out.push(' ');
            self.emit_func_param(param)?;
        }
        if let Some(ty) = lob.ty {
            self.out.push_str(" : ");
            self.emit_type(ty, false)?;
        }
        self.out.push_str(" = ");
        self.emit_expr(lob.expr, false)?;
        Ok(())
    }
}
