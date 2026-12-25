// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Expression, operator, control-flow, container, and object body unparsing.

use super::{Unparser, expr_needs_parens};
use crate::ast::{
    ArrayKind, AttrPayload, Attribute, CallArg, ClassField, ConstructorHead, DirectionFlag, Expr,
    FunctionExpr, IndexBracket, LetBinding, LetOpBinding, LocalDeclItem, MatchArm, MatchRhs,
    ModPath, MutableFlag, ObjectBody, OverrideFlag, PackageType, ParamLabel, Pattern, PrivateFlag,
    QualIdent, RecFlag, RecordExprField, ValueName, VirtualFlag,
};
use olang_error::OlangResult;
use olang_types::compiler::{ExprId, ModExprId, TypeExprId};

impl Unparser<'_> {
    /// Emits an [`ExprId`], wrapping non-atomic expressions in `(...)` when `wrap_atom` is `true`.
    ///
    /// # Arguments
    /// * `id` - [`ExprId`] handle.
    /// * `wrap_atom` - `true` when rendering a `simple_expr` or operand requiring atomic precedence.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if `id` is out of bounds.
    pub(super) fn emit_expr(&mut self, id: ExprId, wrap_atom: bool) -> OlangResult<()> {
        let node = self.arena.get(id)?;
        let needs_parens = wrap_atom && expr_needs_parens(&node.kind);
        if needs_parens {
            self.out.push('(');
        }
        self.emit_expr_kind(&node.kind)?;
        if needs_parens {
            self.out.push(')');
        }
        Ok(())
    }

    /// Dispatches surface emission across [`Expr`] variants.
    ///
    /// # Arguments
    /// * `kind` - [`Expr`] variant to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    pub(super) fn emit_expr_kind(&mut self, kind: &Expr) -> OlangResult<()> {
        match kind {
            Expr::Ident(qi) => self.emit_ident_expr(qi),
            Expr::Constant(c) => self.emit_constant(c),
            Expr::Let {
                rec_flag,
                bindings,
                body,
            } => self.emit_let_expr(*rec_flag, bindings, *body)?,
            Expr::LetOp {
                let_op,
                first,
                ands,
                body,
            } => self.emit_letop_expr(let_op, first, ands, *body)?,
            Expr::LetLocalItem { item, body } => self.emit_let_local_expr(item, *body)?,
            Expr::Function(fn_e) => self.emit_function_expr(fn_e)?,
            Expr::Apply { func, args } => self.emit_apply(*func, args)?,
            Expr::Match { scrutinee, arms } => {
                self.emit_match_or_try("match ", *scrutinee, arms)?;
            }
            Expr::Try { body, arms } => self.emit_match_or_try("try ", *body, arms)?,
            Expr::IfThenElse {
                cond,
                then_br,
                else_br,
            } => self.emit_if_expr(*cond, *then_br, *else_br)?,
            Expr::Sequence { first, second } => self.emit_seq_expr(*first, *second)?,
            Expr::While { cond, body } => self.emit_while_expr(*cond, *body)?,
            Expr::For {
                var,
                start,
                dir,
                finish,
                body,
            } => {
                self.emit_for_expr(var.as_ref(), *start, *dir, *finish, *body)?;
            }
            Expr::Tuple(slots) => self.emit_tuple_expr(slots)?,
            Expr::Construct { ctor, arg } => self.emit_construct_expr(ctor, *arg)?,
            Expr::PolyVariant { tag, arg } => self.emit_poly_variant_expr(tag, *arg)?,
            Expr::Record { base, fields } => self.emit_record_expr(*base, fields)?,
            Expr::Field { base, field } => self.emit_field_expr(*base, field)?,
            Expr::SetField { base, field, value } => {
                self.emit_set_field_expr(*base, field, *value)?;
            }
            Expr::Index {
                bracket,
                op_module_path,
                custom_op,
                base,
                indices,
                assign,
            } => {
                self.emit_index_expr(
                    *bracket,
                    op_module_path.as_ref(),
                    custom_op.as_ref(),
                    *base,
                    indices,
                    *assign,
                )?;
            }
            Expr::AtomicLoc { base, field } => self.emit_atomic_loc_expr(*base, field)?,
            Expr::Array { kind: arr_k, elems } => self.emit_array_expr(*arr_k, elems)?,
            Expr::Constraint { expr, ty } => self.emit_constraint_expr(*expr, *ty)?,
            Expr::Coerce {
                expr,
                ground,
                target,
            } => self.emit_coerce_expr(*expr, *ground, *target)?,
            Expr::SendMethod { recv, method_name } => self.emit_send_expr(*recv, method_name)?,
            Expr::NewInstance(path) => self.emit_new_expr(path),
            Expr::SetInstVar { name, value } => self.emit_set_ivar_expr(name, *value)?,
            Expr::CloneObject(updates) => self.emit_clone_object_expr(updates)?,
            Expr::ImmediateObject(body) => self.emit_imm_object_expr(body)?,
            Expr::PackModule { expr, sig_ty } => {
                self.emit_pack_module_expr(*expr, sig_ty.as_ref())?;
            }
            Expr::Assert(sub) => self.emit_prefix_kw_expr("assert ", *sub)?,
            Expr::Lazy(sub) => self.emit_prefix_kw_expr("lazy ", *sub)?,
            Expr::Extension { name, payload } => self.emit_ext_expr(name, payload)?,
            Expr::Attributed { expr, attr } => self.emit_attr_expr(*expr, attr)?,
        }
        Ok(())
    }

    /// Emits `let <local_item> in body`.
    ///
    /// # Arguments
    /// * `item` - [`LocalDeclItem`].
    /// * `body` - Body [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    pub(super) fn emit_let_local_expr(
        &mut self,
        item: &LocalDeclItem,
        body: ExprId,
    ) -> OlangResult<()> {
        self.emit_local_decl_item(item)?;
        self.out.push_str(" in ");
        self.emit_expr(body, false)
    }

    /// Emits `first; second`.
    ///
    /// # Arguments
    /// * `first` - First [`ExprId`].
    /// * `second` - Second [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    pub(super) fn emit_seq_expr(&mut self, first: ExprId, second: ExprId) -> OlangResult<()> {
        self.emit_expr(first, true)?;
        self.out.push_str("; ");
        self.emit_expr(second, false)
    }

    /// Emits `base.field`.
    ///
    /// # Arguments
    /// * `base` - Receiver [`ExprId`].
    /// * `field` - Qualified field name.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    pub(super) fn emit_field_expr(
        &mut self,
        base: ExprId,
        field: &QualIdent<olang_types::compiler::LowerIdent>,
    ) -> OlangResult<()> {
        self.emit_expr(base, true)?;
        self.out.push('.');
        self.emit_qual_lower(field);
        Ok(())
    }

    /// Emits `base.field <- value`.
    ///
    /// # Arguments
    /// * `base` - Receiver [`ExprId`].
    /// * `field` - Qualified field name.
    /// * `value` - Assigned [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    pub(super) fn emit_set_field_expr(
        &mut self,
        base: ExprId,
        field: &QualIdent<olang_types::compiler::LowerIdent>,
        value: ExprId,
    ) -> OlangResult<()> {
        self.emit_expr(base, true)?;
        self.out.push('.');
        self.emit_qual_lower(field);
        self.out.push_str(" <- ");
        self.emit_expr(value, true)
    }

    /// Emits `[%atomic.loc base.field]`.
    ///
    /// # Arguments
    /// * `base` - Receiver [`ExprId`].
    /// * `field` - Qualified field name.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    pub(super) fn emit_atomic_loc_expr(
        &mut self,
        base: ExprId,
        field: &QualIdent<olang_types::compiler::LowerIdent>,
    ) -> OlangResult<()> {
        self.out.push_str("[%atomic.loc ");
        self.emit_expr(base, true)?;
        self.out.push('.');
        self.emit_qual_lower(field);
        self.out.push(']');
        Ok(())
    }

    /// Emits `recv#method_name`.
    ///
    /// # Arguments
    /// * `recv` - Receiver [`ExprId`].
    /// * `method_name` - Method identifier.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    pub(super) fn emit_send_expr(
        &mut self,
        recv: ExprId,
        method_name: &olang_types::compiler::LowerIdent,
    ) -> OlangResult<()> {
        self.emit_expr(recv, true)?;
        self.out.push('#');
        self.out.push_str(method_name.as_str());
        Ok(())
    }

    /// Emits `new class_path`.
    ///
    /// # Arguments
    /// * `path` - Qualified class path.
    pub(super) fn emit_new_expr(&mut self, path: &QualIdent<olang_types::compiler::LowerIdent>) {
        self.out.push_str("new ");
        self.emit_qual_lower(path);
    }

    /// Emits `ivar <- value`.
    ///
    /// # Arguments
    /// * `name` - Instance variable identifier.
    /// * `value` - Assigned [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    pub(super) fn emit_set_ivar_expr(
        &mut self,
        name: &olang_types::compiler::LowerIdent,
        value: ExprId,
    ) -> OlangResult<()> {
        self.out.push_str(name.as_str());
        self.out.push_str(" <- ");
        self.emit_expr(value, true)
    }

    /// Emits `object ... end`.
    ///
    /// # Arguments
    /// * `body` - [`ObjectBody`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    pub(super) fn emit_imm_object_expr(&mut self, body: &ObjectBody) -> OlangResult<()> {
        self.out.push_str("object");
        self.emit_object_body(body)?;
        self.out.push_str(" end");
        Ok(())
    }

    /// Emits `assert e` or `lazy e`.
    ///
    /// # Arguments
    /// * `kw` - `"assert "` or `"lazy "`.
    /// * `sub` - Operand [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    pub(super) fn emit_prefix_kw_expr(&mut self, kw: &str, sub: ExprId) -> OlangResult<()> {
        self.out.push_str(kw);
        self.emit_expr(sub, true)
    }

    /// Emits `[%name payload]`.
    ///
    /// # Arguments
    /// * `name` - Extension name.
    /// * `payload` - [`AttrPayload`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    pub(super) fn emit_ext_expr(
        &mut self,
        name: &olang_types::compiler::AttrName,
        payload: &AttrPayload,
    ) -> OlangResult<()> {
        self.out.push_str("[%");
        self.out.push_str(name.as_str());
        self.emit_attr_payload(payload)?;
        self.out.push(']');
        Ok(())
    }

    /// Emits `expr [@attr]`.
    ///
    /// # Arguments
    /// * `expr` - Annotated [`ExprId`].
    /// * `attr` - [`Attribute`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    pub(super) fn emit_attr_expr(&mut self, expr: ExprId, attr: &Attribute) -> OlangResult<()> {
        self.emit_expr(expr, true)?;
        self.out.push(' ');
        self.emit_attribute(attr)
    }

    /// Emits a qualified value or operator identifier expression.
    ///
    /// # Arguments
    /// * `qi` - Qualified [`ValueName`].
    pub(super) fn emit_ident_expr(&mut self, qi: &QualIdent<ValueName>) {
        if let Some(mp) = &qi.module_path {
            self.emit_mod_path(mp);
            self.out.push('.');
        }
        self.emit_value_name(&qi.name);
    }

    /// Emits `let [rec] b1 and b2 in body`.
    ///
    /// # Arguments
    /// * `rec_flag` - [`RecFlag`].
    /// * `bindings` - [`LetBinding`] slice.
    /// * `body` - Body [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    pub(super) fn emit_let_expr(
        &mut self,
        rec_flag: RecFlag,
        bindings: &[LetBinding],
        body: ExprId,
    ) -> OlangResult<()> {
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
        self.emit_expr(body, false)
    }

    /// Emits `let* b1 and+ b2 in body`.
    ///
    /// # Arguments
    /// * `let_op` - Leading operator name.
    /// * `first` - First [`LetOpBinding`].
    /// * `ands` - Additional `(op, LetOpBinding)` pairs.
    /// * `body` - Body [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    pub(super) fn emit_letop_expr(
        &mut self,
        let_op: &str,
        first: &LetOpBinding,
        ands: &[(String, LetOpBinding)],
        body: ExprId,
    ) -> OlangResult<()> {
        self.out.push_str(let_op);
        self.out.push(' ');
        self.emit_letop_binding(first)?;
        for (and_op, clause) in ands {
            self.out.push(' ');
            self.out.push_str(and_op);
            self.out.push(' ');
            self.emit_letop_binding(clause)?;
        }
        self.out.push_str(" in ");
        self.emit_expr(body, false)
    }

    /// Emits `fun ... -> ...` or `function | ...`.
    ///
    /// # Arguments
    /// * `fn_e` - [`FunctionExpr`] to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    pub(super) fn emit_function_expr(&mut self, fn_e: &FunctionExpr) -> OlangResult<()> {
        match fn_e {
            FunctionExpr::Fun {
                params,
                ret_ty,
                body,
            } => {
                self.out.push_str("fun");
                for p in params {
                    self.out.push(' ');
                    self.emit_func_param(p)?;
                }
                if let Some(rt) = ret_ty {
                    self.out.push_str(" : ");
                    self.emit_type(*rt, true)?;
                }
                self.out.push_str(" -> ");
                self.emit_expr(*body, false)
            }
            FunctionExpr::Cases(arms) => {
                self.out.push_str("function");
                self.emit_match_arms(arms)
            }
        }
    }

    /// Emits `match e with ...` or `try e with ...`.
    ///
    /// # Arguments
    /// * `kw` - `"match "` or `"try "`.
    /// * `head` - Scrutinee or `try` body [`ExprId`].
    /// * `arms` - [`MatchArm`] slice.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    pub(super) fn emit_match_or_try(
        &mut self,
        kw: &str,
        head: ExprId,
        arms: &[MatchArm],
    ) -> OlangResult<()> {
        self.out.push_str(kw);
        self.emit_expr(head, false)?;
        self.out.push_str(" with");
        self.emit_match_arms(arms)
    }

    /// Emits `if cond then t [else e]`.
    ///
    /// # Arguments
    /// * `cond` - Condition [`ExprId`].
    /// * `then_br` - Then-branch [`ExprId`].
    /// * `else_br` - Optional else-branch [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    pub(super) fn emit_if_expr(
        &mut self,
        cond: ExprId,
        then_br: ExprId,
        else_br: Option<ExprId>,
    ) -> OlangResult<()> {
        self.out.push_str("if ");
        self.emit_expr(cond, false)?;
        self.out.push_str(" then ");
        self.emit_expr(then_br, true)?;
        if let Some(eb) = else_br {
            self.out.push_str(" else ");
            self.emit_expr(eb, true)?;
        }
        Ok(())
    }

    /// Emits `while cond do body done`.
    ///
    /// # Arguments
    /// * `cond` - Loop condition [`ExprId`].
    /// * `body` - Loop body [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    pub(super) fn emit_while_expr(&mut self, cond: ExprId, body: ExprId) -> OlangResult<()> {
        self.out.push_str("while ");
        self.emit_expr(cond, false)?;
        self.out.push_str(" do ");
        self.emit_expr(body, false)?;
        self.out.push_str(" done");
        Ok(())
    }

    /// Emits `for var = start (to | downto) finish do body done`.
    ///
    /// # Arguments
    /// * `var` - Optional loop binder.
    /// * `start` - Lower/initial bound [`ExprId`].
    /// * `dir` - [`DirectionFlag`].
    /// * `finish` - Final bound [`ExprId`].
    /// * `body` - Loop body [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    pub(super) fn emit_for_expr(
        &mut self,
        var: Option<&olang_types::compiler::LowerIdent>,
        start: ExprId,
        dir: DirectionFlag,
        finish: ExprId,
        body: ExprId,
    ) -> OlangResult<()> {
        self.out.push_str("for ");
        match var {
            Some(v) => self.out.push_str(v.as_str()),
            None => self.out.push('_'),
        }
        self.out.push_str(" = ");
        self.emit_expr(start, false)?;
        self.out.push_str(match dir {
            DirectionFlag::Upto => " to ",
            DirectionFlag::Downto => " downto ",
        });
        self.emit_expr(finish, false)?;
        self.out.push_str(" do ");
        self.emit_expr(body, false)?;
        self.out.push_str(" done");
        Ok(())
    }

    /// Emits `(e1, ~lbl:e2, ...)` tuple expressions.
    ///
    /// # Arguments
    /// * `slots` - Tuple slot slice.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    pub(super) fn emit_tuple_expr(
        &mut self,
        slots: &[(Option<olang_types::compiler::LabelIdent>, ExprId)],
    ) -> OlangResult<()> {
        self.out.push('(');
        for (idx, (lbl, sub)) in slots.iter().enumerate() {
            if idx > 0 {
                self.out.push_str(", ");
            }
            if let Some(l) = lbl {
                self.out.push('~');
                self.out.push_str(l.as_str());
                self.out.push(':');
            }
            self.emit_expr(*sub, true)?;
        }
        self.out.push(')');
        Ok(())
    }

    /// Emits `` `Tag [arg] `` polymorphic variant expressions.
    ///
    /// # Arguments
    /// * `tag` - Variant tag name.
    /// * `arg` - Optional payload [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    pub(super) fn emit_poly_variant_expr(
        &mut self,
        tag: &olang_types::compiler::PolyVarName,
        arg: Option<ExprId>,
    ) -> OlangResult<()> {
        self.out.push('`');
        self.out.push_str(tag.as_str());
        if let Some(sub) = arg {
            self.out.push(' ');
            self.emit_expr(sub, true)?;
        }
        Ok(())
    }

    /// Emits `{ [base with] f1 = e1; ... }` record expressions.
    ///
    /// # Arguments
    /// * `base` - Optional functional-update base [`ExprId`].
    /// * `fields` - Record field initializers.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    pub(super) fn emit_record_expr(
        &mut self,
        base: Option<ExprId>,
        fields: &[RecordExprField],
    ) -> OlangResult<()> {
        self.out.push_str("{ ");
        if let Some(b) = base {
            self.emit_expr(b, true)?;
            self.out.push_str(" with ");
        }
        for (idx, rf) in fields.iter().enumerate() {
            if idx > 0 {
                self.out.push_str("; ");
            }
            self.emit_record_expr_field(rf)?;
        }
        self.out.push_str(" }");
        Ok(())
    }

    /// Emits `[| ... |]` or `[|: ... :|]` array expressions.
    ///
    /// # Arguments
    /// * `arr_k` - [`ArrayKind`].
    /// * `elems` - Element [`ExprId`]s.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    pub(super) fn emit_array_expr(
        &mut self,
        arr_k: ArrayKind,
        elems: &[ExprId],
    ) -> OlangResult<()> {
        self.emit_array_delim_open(arr_k, elems.is_empty());
        for (idx, &el) in elems.iter().enumerate() {
            if idx > 0 {
                self.out.push_str("; ");
            }
            self.emit_expr(el, true)?;
        }
        self.emit_array_delim_close(arr_k, elems.is_empty());
        Ok(())
    }

    /// Emits `[]`, `h :: t`, or `Ctor arg` constructor expressions.
    ///
    /// # Arguments
    /// * `ctor` - [`ConstructorHead`].
    /// * `arg` - Optional payload [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    pub(super) fn emit_construct_expr(
        &mut self,
        ctor: &ConstructorHead<ExprId>,
        arg: Option<ExprId>,
    ) -> OlangResult<()> {
        match ctor {
            ConstructorHead::Nil => self.out.push_str("[]"),
            ConstructorHead::Cons(hd, tl) => {
                self.emit_expr(*hd, true)?;
                self.out.push_str(" :: ");
                self.emit_expr(*tl, true)?;
            }
            ConstructorHead::Named(path) => {
                self.emit_qual_upper(path);
                if let Some(sub) = arg {
                    self.out.push(' ');
                    self.emit_expr(sub, true)?;
                }
            }
        }
        Ok(())
    }

    /// Emits `base.(i)` / `base.M.%(i1; i2) <- rhs` indexing expressions.
    ///
    /// # Arguments
    /// * `bracket` - [`IndexBracket`].
    /// * `op_module_path` - Optional module path qualifying the indexing operator.
    /// * `custom_op` - Optional custom indexing symbol.
    /// * `base` - Indexed container [`ExprId`].
    /// * `indices` - Index [`ExprId`]s.
    /// * `assign` - Optional assigned [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    pub(super) fn emit_index_expr(
        &mut self,
        bracket: IndexBracket,
        op_module_path: Option<&ModPath>,
        custom_op: Option<&olang_types::compiler::OperatorIdent>,
        base: ExprId,
        indices: &[ExprId],
        assign: Option<ExprId>,
    ) -> OlangResult<()> {
        self.emit_expr(base, true)?;
        self.out.push('.');
        if let Some(mp) = op_module_path {
            self.emit_mod_path(mp);
            self.out.push('.');
        }
        if let Some(op) = custom_op {
            self.out.push_str(op.as_str());
        }
        let (l_br, r_br) = match bracket {
            IndexBracket::Paren => ('(', ')'),
            IndexBracket::Bracket => ('[', ']'),
            IndexBracket::Brace => ('{', '}'),
        };
        let idx_sep = if custom_op.is_some() || op_module_path.is_some() {
            "; "
        } else {
            ", "
        };
        self.out.push(l_br);
        for (idx, &ix) in indices.iter().enumerate() {
            if idx > 0 {
                self.out.push_str(idx_sep);
            }
            self.emit_expr(ix, false)?;
        }
        self.out.push(r_br);
        if let Some(rhs) = assign {
            self.out.push_str(" <- ");
            self.emit_expr(rhs, true)?;
        }
        Ok(())
    }

    /// Emits `(expr : ty)` type-constraint expressions.
    ///
    /// # Arguments
    /// * `expr` - Constrained [`ExprId`].
    /// * `ty` - Target [`TypeExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    pub(super) fn emit_constraint_expr(&mut self, expr: ExprId, ty: TypeExprId) -> OlangResult<()> {
        self.out.push('(');
        self.emit_expr(expr, false)?;
        self.out.push_str(" : ");
        self.emit_type(ty, false)?;
        self.out.push(')');
        Ok(())
    }

    /// Emits `(expr [: ground] :> target)` coercion expressions.
    ///
    /// # Arguments
    /// * `expr` - Coerced [`ExprId`].
    /// * `ground` - Optional ground [`TypeExprId`].
    /// * `target` - Target supertype [`TypeExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    pub(super) fn emit_coerce_expr(
        &mut self,
        expr: ExprId,
        ground: Option<TypeExprId>,
        target: TypeExprId,
    ) -> OlangResult<()> {
        self.out.push('(');
        self.emit_expr(expr, false)?;
        if let Some(g) = ground {
            self.out.push_str(" : ");
            self.emit_type(g, false)?;
        }
        self.out.push_str(" :> ");
        self.emit_type(target, false)?;
        self.out.push(')');
        Ok(())
    }

    /// Emits `{< x = e1; ... >}` functional object-clone expressions.
    ///
    /// # Arguments
    /// * `updates` - Instance-variable update pairs.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    pub(super) fn emit_clone_object_expr(
        &mut self,
        updates: &[(olang_types::compiler::LowerIdent, ExprId)],
    ) -> OlangResult<()> {
        self.out.push_str("{< ");
        for (idx, (name, val)) in updates.iter().enumerate() {
            if idx > 0 {
                self.out.push_str("; ");
            }
            self.out.push_str(name.as_str());
            self.out.push_str(" = ");
            self.emit_expr(*val, true)?;
        }
        self.out.push_str(" >}");
        Ok(())
    }

    /// Emits `(module M [: S])` packed-module expressions.
    ///
    /// # Arguments
    /// * `expr` - Packed [`ModExprId`].
    /// * `sig_ty` - Optional [`PackageType`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    pub(super) fn emit_pack_module_expr(
        &mut self,
        expr: ModExprId,
        sig_ty: Option<&PackageType>,
    ) -> OlangResult<()> {
        self.out.push_str("(module ");
        self.emit_mod_expr(expr)?;
        if let Some(pkg) = sig_ty {
            self.out.push_str(" : ");
            self.emit_package_type(pkg)?;
        }
        self.out.push(')');
        Ok(())
    }

    /// Emits function or operator application (`func arg1 ...`).
    ///
    /// # Arguments
    /// * `func` - Callee [`ExprId`].
    /// * `args` - Applied [`CallArg`] slice.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid expression IDs.
    pub(super) fn emit_apply(&mut self, func: ExprId, args: &[CallArg]) -> OlangResult<()> {
        self.emit_expr(func, true)?;
        for arg in args {
            self.out.push(' ');
            match &arg.label {
                ParamLabel::Nolabel => self.emit_expr(arg.expr, true)?,
                ParamLabel::Labeled(lbl) => {
                    self.out.push('~');
                    self.out.push_str(lbl.as_str());
                    self.out.push(':');
                    self.emit_expr(arg.expr, true)?;
                }
                ParamLabel::Optional(lbl) => {
                    self.out.push('?');
                    self.out.push_str(lbl.as_str());
                    self.out.push(':');
                    self.emit_expr(arg.expr, true)?;
                }
            }
        }
        Ok(())
    }

    /// Emits `| pat [when guard] -> rhs` match arms, parenthesizing nested `match`/`function`/`try` RHS arms so outer `|` never attaches inside.
    ///
    /// # Arguments
    /// * `arms` - Slice of [`MatchArm`]s.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    pub(super) fn emit_match_arms(&mut self, arms: &[MatchArm]) -> OlangResult<()> {
        for arm in arms {
            self.out.push_str(" | ");
            self.emit_pat(arm.pat, false)?;
            if let Some(g) = arm.guard {
                self.out.push_str(" when ");
                self.emit_expr(g, true)?;
            }
            self.out.push_str(" -> ");
            match arm.rhs {
                MatchRhs::RefutationDot => self.out.push('.'),
                MatchRhs::Expr(rhs_e) => self.emit_expr(rhs_e, true)?,
            }
        }
        Ok(())
    }

    /// Emits one [`RecordExprField`].
    ///
    /// # Arguments
    /// * `rf` - [`RecordExprField`] to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid expression IDs.
    pub(super) fn emit_record_expr_field(&mut self, rf: &RecordExprField) -> OlangResult<()> {
        self.emit_qual_lower(&rf.field);
        if let Some(val) = rf.value {
            self.out.push_str(" = ");
            self.emit_expr(val, true)?;
        }
        Ok(())
    }

    /// Emits an OCaml 5.5 [`LocalDeclItem`] (`let type ...`, `let module ...`, `let open ...`, etc.) without trailing ` in `.
    ///
    /// # Arguments
    /// * `item` - [`LocalDeclItem`] to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    pub(super) fn emit_local_decl_item(&mut self, item: &LocalDeclItem) -> OlangResult<()> {
        match item {
            LocalDeclItem::Type { rec_flag, decls } => {
                self.out.push_str(match rec_flag {
                    RecFlag::Recursive => "let type ",
                    RecFlag::NonRecursive => "let nonrec type ",
                });
                self.emit_type_decls_body(decls)?;
            }
            LocalDeclItem::Module(mb) => {
                self.out.push_str("let module ");
                self.emit_module_binding_body(mb)?;
            }
            LocalDeclItem::ModuleType { name, sig_ty } => {
                self.out.push_str("let module type ");
                self.emit_mod_type_name(name);
                if let Some(mt) = sig_ty {
                    self.out.push_str(" = ");
                    self.emit_mod_type(*mt)?;
                }
            }
            LocalDeclItem::Class(cds) => {
                self.out.push_str("let class ");
                self.emit_class_decls(cds)?;
            }
            LocalDeclItem::ClassType(cts) => {
                self.out.push_str("let class type ");
                self.emit_class_type_decls(cts, " = ")?;
            }
            LocalDeclItem::Exception(exn) => {
                self.out.push_str("let exception ");
                self.emit_exception_decl(exn)?;
            }
            LocalDeclItem::Open {
                override_flag,
                expr,
            } => {
                self.out.push_str(match override_flag {
                    OverrideFlag::Fresh => "let open ",
                    OverrideFlag::Override => "let open! ",
                });
                self.emit_mod_expr(*expr)?;
            }
        }
        Ok(())
    }

    /// Emits an [`ObjectBody`] (`(self) val ... method ...`).
    ///
    /// # Arguments
    /// * `body` - [`ObjectBody`] to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    pub(super) fn emit_object_body(&mut self, body: &ObjectBody) -> OlangResult<()> {
        if let Some(sp) = body.self_pat {
            self.out.push(' ');
            let is_constraint = matches!(self.arena.get(sp)?.kind, Pattern::Constraint { .. });
            if !is_constraint {
                self.out.push('(');
            }
            self.emit_pat(sp, false)?;
            if !is_constraint {
                self.out.push(')');
            }
        }
        for f in &body.fields {
            self.out.push(' ');
            self.emit_class_field(f)?;
        }
        Ok(())
    }

    /// Emits a single [`ClassField`].
    ///
    /// # Arguments
    /// * `f` - [`ClassField`] to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    pub(super) fn emit_class_field(&mut self, f: &ClassField) -> OlangResult<()> {
        match f {
            ClassField::Inherit {
                override_flag,
                class_expr,
                alias,
            } => {
                self.out.push_str(match override_flag {
                    OverrideFlag::Fresh => "inherit ",
                    OverrideFlag::Override => "inherit! ",
                });
                self.emit_class_expr(*class_expr)?;
                if let Some(a) = alias {
                    self.out.push_str(" as ");
                    self.out.push_str(a.as_str());
                }
            }
            ClassField::Val {
                override_flag,
                mutable_flag,
                virtual_flag,
                name,
                ty,
                init,
            } => {
                self.out.push_str(match override_flag {
                    OverrideFlag::Fresh => "val ",
                    OverrideFlag::Override => "val! ",
                });
                if *mutable_flag == MutableFlag::Mutable {
                    self.out.push_str("mutable ");
                }
                if *virtual_flag == VirtualFlag::Virtual {
                    self.out.push_str("virtual ");
                }
                self.out.push_str(name.as_str());
                if let Some(t) = ty {
                    self.out.push_str(" : ");
                    self.emit_type(*t, false)?;
                }
                if let Some(e) = init {
                    self.out.push_str(" = ");
                    self.emit_expr(*e, false)?;
                }
            }
            ClassField::Method {
                override_flag,
                private_flag,
                virtual_flag,
                name,
                params,
                ty,
                body: mbody,
            } => {
                self.out.push_str(match override_flag {
                    OverrideFlag::Fresh => "method ",
                    OverrideFlag::Override => "method! ",
                });
                if *private_flag == PrivateFlag::Private {
                    self.out.push_str("private ");
                }
                if *virtual_flag == VirtualFlag::Virtual {
                    self.out.push_str("virtual ");
                }
                self.out.push_str(name.as_str());
                for p in params {
                    self.out.push(' ');
                    self.emit_func_param(p)?;
                }
                if let Some(tc) = ty {
                    self.emit_let_constraint(tc)?;
                }
                if let Some(e) = mbody {
                    self.out.push_str(" = ");
                    self.emit_expr(*e, false)?;
                }
            }
            ClassField::Initializer(e) => {
                self.out.push_str("initializer ");
                self.emit_expr(*e, false)?;
            }
            ClassField::Constraint(t1, t2) => {
                self.out.push_str("constraint ");
                self.emit_type(*t1, false)?;
                self.out.push_str(" = ");
                self.emit_type(*t2, false)?;
            }
            ClassField::FloatingAttr(attr) => self.emit_attribute(attr)?,
            ClassField::Extension { name, payload } => {
                self.out.push_str("[%%");
                self.out.push_str(name.as_str());
                self.emit_attr_payload(payload)?;
                self.out.push(']');
            }
            ClassField::Attributed { field, attrs } => {
                self.emit_class_field(field)?;
                self.emit_attrs(attrs)?;
            }
        }
        Ok(())
    }
}
