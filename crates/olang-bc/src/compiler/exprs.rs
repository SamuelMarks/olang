// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Expression, tail-call application, labeled-argument reordering, and loop bytecode emission.

use std::collections::BTreeMap;

use olang_error::OlangResult;
use olang_sema::{
    resolve::value_name_key,
    types::{PrimTy, Ty},
};
use olang_syntax::ast::{
    CallArg, DirectionFlag, Expr, FunctionExpr, ParamLabel, QualIdent, ValueName,
};
use olang_types::compiler::ExprId;

use crate::bytecode::{BcConst, BinaryOp, Instr, UnaryOp, bc_err};

use super::{TailPos, UnitCompiler, VarFlavor, pats_and_effects::lower_constant};

/// Outcome of matching one formal parameter during call-site argument reordering.
enum ArgStepOutcome {
    /// One runtime argument was emitted, advancing to the optional remaining codomain type.
    Emitted(Option<olang_sema::types::TypeId>),
    /// Partial application paused before an unconsumed optional parameter.
    Paused,
}

impl UnitCompiler<'_> {
    /// Compiles an [`ExprId`] in non-tail position leaving exactly one [`crate::vm::VmValue`] on the operand stack.
    ///
    /// # Arguments
    /// * `expr_id` - Surface expression handle.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on AST lookup or lowering errors.
    pub(super) fn compile_expr(&mut self, expr_id: ExprId) -> OlangResult<()> {
        self.compile_expr_pos(expr_id, TailPos::NonTail)
    }

    /// Compiles an [`ExprId`] at syntactic tail position `pos`.
    ///
    /// # Arguments
    /// * `expr_id` - Surface expression handle.
    /// * `pos` - [`TailPos::Tail`] vs [`TailPos::NonTail`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on AST lookup or lowering errors.
    pub(crate) fn compile_expr_pos(&mut self, expr_id: ExprId, pos: TailPos) -> OlangResult<()> {
        let Some(&erased) = self.typed.erased_optional_args.get(&expr_id) else {
            return self.compile_expr_pos_inner(expr_id, pos);
        };
        let none_idx = self.add_str("None");
        let argc = u16::try_from(erased).unwrap_or(1);
        let call_op = if pos == TailPos::Tail {
            Instr::TailCall(argc)
        } else {
            Instr::Call(argc)
        };
        self.compile_expr_pos_inner(expr_id, TailPos::NonTail)
            .map(|()| {
                let _ = self.fn_stack.last_mut().map(|(_, b)| {
                    for _ in 0..erased {
                        b.emit(Instr::MakeVariantNullary(none_idx));
                    }
                    b.emit(call_op);
                });
            })
    }

    /// Compiles the raw AST body of `expr_id` prior to any optional-parameter erasure wrapper.
    ///
    /// # Arguments
    /// * `expr_id` - Surface expression handle.
    /// * `pos` - [`TailPos::Tail`] vs [`TailPos::NonTail`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on AST lookup or lowering errors.
    fn compile_expr_pos_inner(&mut self, expr_id: ExprId, pos: TailPos) -> OlangResult<()> {
        let node = self.arena.get(expr_id)?;
        self.set_span(node.span);
        match &node.kind {
            Expr::Ident(qid) => self.compile_ident_expr(qid),
            Expr::Constant(c) => {
                let idx = self.add_const(lower_constant(c));
                self.cur()?.emit(Instr::Const(idx));
                Ok(())
            }
            Expr::Let {
                rec_flag,
                bindings,
                body,
            } => {
                self.cur()?.scopes.push(BTreeMap::new());
                let _ = self.compile_let_group(*rec_flag, bindings)?;
                self.compile_expr_pos(*body, pos)?;
                let _ = self.cur()?.scopes.pop();
                Ok(())
            }
            Expr::LetOp {
                let_op,
                first,
                ands,
                body,
            } => self.compile_let_op(let_op, first, ands, *body, pos),
            Expr::LetLocalItem { item, body } => self.compile_let_local_item(item, *body, pos),
            Expr::Function(fexpr) => self.compile_function_expr(fexpr),
            Expr::Apply { func, args } => self.compile_apply(*func, args, pos),
            Expr::Match { scrutinee, arms } => self.compile_match(*scrutinee, arms, pos),
            Expr::Try { body, arms } => self.compile_try(*body, arms, pos),
            Expr::Tuple(items) => self.compile_tuple_expr(items),
            Expr::Construct { ctor, arg } => self.compile_construct(expr_id, ctor, *arg),
            Expr::PolyVariant { tag, arg } => self.compile_poly_variant_expr(tag.as_str(), *arg),
            Expr::Record { base, fields } => self.compile_record_expr(*base, fields),
            Expr::Field { base, field } => self.compile_field_get(*base, field.name.as_str()),
            Expr::SetField { base, field, value } => {
                self.compile_field_set(*base, field.name.as_str(), *value)
            }
            Expr::Index {
                base,
                indices,
                assign,
                ..
            } => self.compile_resolved_or_builtin_index(expr_id, *base, indices, *assign, pos),
            Expr::Array { elems, .. } => self.compile_array_expr(elems),
            Expr::IfThenElse {
                cond,
                then_br,
                else_br,
            } => self.compile_if(*cond, *then_br, *else_br, pos),
            Expr::Sequence { first, second } => {
                self.compile_expr(*first)?;
                self.cur()?.emit(Instr::Pop);
                self.compile_expr_pos(*second, pos)
            }
            Expr::While { cond, body } => self.compile_while(*cond, *body),
            Expr::For {
                var,
                start,
                dir,
                finish,
                body,
            } => self.compile_for(var.as_ref(), *start, *dir, *finish, *body),
            Expr::Constraint { expr, .. }
            | Expr::Coerce { expr, .. }
            | Expr::Attributed { expr, .. } => self.compile_expr_pos(*expr, pos),
            Expr::PackModule { expr, .. } => self.compile_mod_expr(*expr),
            Expr::Assert(cond) => self.compile_assert(*cond),
            Expr::Lazy(inner) => self.compile_lazy(*inner),
            Expr::AtomicLoc { base, field } => self.compile_atomic_loc(*base, field.name.as_str()),
            Expr::ImmediateObject(obj_body) => self.compile_object_body(obj_body, true),
            Expr::SendMethod { recv, method_name } => {
                self.compile_method_send(*recv, method_name.as_str(), &[], pos)
            }
            Expr::NewInstance(path) => self.emit_load_class_path(path, true),
            Expr::SetInstVar { name, value } => self.compile_set_inst_var(name.as_str(), *value),
            Expr::CloneObject(updates) => self.compile_clone_object(updates),
            Expr::Extension { name, .. } => Err(bc_err(
                &self.source_file,
                format!("uninterpreted expression extension '[%{}]'", name.as_str()),
            )),
        }
    }

    /// Compiles a tuple expression `(e1, ..., eN)`.
    ///
    /// # Arguments
    /// * `items` - Tuple element slice.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_tuple_expr(
        &mut self,
        items: &[(Option<olang_types::compiler::LabelIdent>, ExprId)],
    ) -> OlangResult<()> {
        for (_, eid) in items {
            self.compile_expr(*eid)?;
        }
        let n = u16::try_from(items.len()).unwrap_or(u16::MAX);
        self.cur()?.emit(Instr::MakeTuple(n));
        Ok(())
    }

    /// Compiles a polymorphic variant `` `Tag `` or `` `Tag arg ``.
    ///
    /// # Arguments
    /// * `tag` - Variant tag identifier.
    /// * `arg` - Optional payload [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_poly_variant_expr(&mut self, tag: &str, arg: Option<ExprId>) -> OlangResult<()> {
        let t_idx = self.add_str(&format!("`{tag}"));
        if let Some(a) = arg {
            self.compile_expr(a)?;
            self.cur()?.emit(Instr::MakeVariantUnary(t_idx));
        } else {
            self.cur()?.emit(Instr::MakeVariantNullary(t_idx));
        }
        Ok(())
    }

    /// Compiles field or method access `base.field` / `recv#method`.
    ///
    /// # Arguments
    /// * `base` - Record or object expression.
    /// * `field_name` - Field or method identifier.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_field_get(&mut self, base: ExprId, field_name: &str) -> OlangResult<()> {
        self.compile_expr(base)?;
        let fidx = self.add_str(field_name);
        self.cur()?.emit(Instr::GetField(fidx));
        Ok(())
    }

    /// Compiles mutable record field assignment `base.field <- value`.
    ///
    /// # Arguments
    /// * `base` - Record expression.
    /// * `field_name` - Field identifier.
    /// * `value` - Assigned value expression.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_field_set(
        &mut self,
        base: ExprId,
        field_name: &str,
        value: ExprId,
    ) -> OlangResult<()> {
        self.compile_expr(base)?;
        self.compile_expr(value)?;
        let fidx = self.add_str(field_name);
        self.cur()?.emit(Instr::SetField(fidx));
        Ok(())
    }

    /// Compiles array literal `[| e1; ...; eN |]`.
    ///
    /// # Arguments
    /// * `elems` - Element expression slice.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_array_expr(&mut self, elems: &[ExprId]) -> OlangResult<()> {
        for &eid in elems {
            self.compile_expr(eid)?;
        }
        let n = u16::try_from(elems.len()).unwrap_or(u16::MAX);
        self.cur()?.emit(Instr::MakeArray(n));
        Ok(())
    }

    /// Compiles OCaml 5.5 `[%atomic.loc base.field]`.
    ///
    /// # Arguments
    /// * `base` - Record expression.
    /// * `field_name` - Atomic field name.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_atomic_loc(&mut self, base: ExprId, field_name: &str) -> OlangResult<()> {
        self.compile_expr(base)?;
        let f_c = self.add_str(field_name);
        self.cur()?.emit(Instr::Const(f_c));
        self.cur()?.emit(Instr::MakeTuple(2));
        Ok(())
    }

    /// Compiles an identifier expression (`x` or `M.N.x`).
    ///
    /// # Arguments
    /// * `qid` - Qualified value identifier.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_ident_expr(&mut self, qid: &QualIdent<ValueName>) -> OlangResult<()> {
        let name = value_name_key(&qid.name);
        if let Some(mp) = &qid.module_path {
            self.compile_mod_path(mp)?;
            let fidx = self.add_str(&name);
            self.cur()?.emit(Instr::GetField(fidx));
            Ok(())
        } else {
            self.emit_load_var(&name)
        }
    }

    /// Compiles `fun params -> body` or `function | arms`.
    ///
    /// # Arguments
    /// * `fexpr` - Surface [`FunctionExpr`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_function_expr(&mut self, fexpr: &FunctionExpr) -> OlangResult<()> {
        match fexpr {
            FunctionExpr::Fun { params, body, .. } => self.compile_binding_rhs(None, params, *body),
            FunctionExpr::Cases(arms) => {
                let line = self.cur()?.current_line;
                let fid = self.begin_function("<function>", 1, line);
                let arg_slot = self.cur()?.alloc_local(None);
                self.compile_value_match_arms(arg_slot, arms, None, TailPos::Tail)?;
                self.cur()?.emit(Instr::Return);
                let (_, caps) = self.end_function();
                self.emit_closure_creation(fid, &caps)
            }
        }
    }

    /// Compiles function/operator/method application `func arg1 ... argN`.
    ///
    /// Emits [`Instr::TailCall`] / [`Instr::TailCallMethod`] when `pos == TailPos::Tail`.
    ///
    /// # Arguments
    /// * `func_id` - Callee [`ExprId`].
    /// * `args` - Non-empty [`CallArg`] slice.
    /// * `pos` - Syntactic [`TailPos`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_apply(
        &mut self,
        func_id: ExprId,
        args: &[CallArg],
        pos: TailPos,
    ) -> OlangResult<()> {
        let fnode_kind = self.arena.get(func_id)?.kind.clone();
        if let Expr::SendMethod { recv, method_name } = &fnode_kind
            && args.iter().all(|a| matches!(a.label, ParamLabel::Nolabel))
            && !self.callee_has_labeled_or_optional_param(func_id)
        {
            return self.compile_method_send(*recv, method_name.as_str(), args, pos);
        }
        let prim_name = if let Expr::Ident(qid) = &fnode_kind
            && qid.module_path.is_none()
        {
            Some(value_name_key(&qid.name))
        } else {
            None
        };
        if let Some(op_name) = prim_name
            && !self.is_lexically_bound(&op_name)
            && self.try_compile_prim_apply(&op_name, args, pos)?
        {
            return Ok(());
        }
        self.compile_expr(func_id)?;
        let callee_slot = self.cur()?.alloc_local(None);
        self.cur()?.emit(Instr::StoreLocal(callee_slot));

        let mut eval_args: Vec<(ParamLabel, u16)> = Vec::with_capacity(args.len());
        for arg in args {
            self.compile_expr(arg.expr)?;
            let s = self.cur()?.alloc_local(None);
            self.cur()?.emit(Instr::StoreLocal(s));
            eval_args.push((arg.label.clone(), s));
        }

        self.cur()?.emit(Instr::LoadLocal(callee_slot));
        let pushed_count = self.emit_reordered_call_args(func_id, eval_args)?;
        let arg_count = u16::try_from(pushed_count).unwrap_or(1);
        let call_op = if pos == TailPos::Tail {
            Instr::TailCall(arg_count)
        } else {
            Instr::Call(arg_count)
        };
        self.cur()?.emit(call_op);
        Ok(())
    }

    /// Checks whether `func_id`'s inferred arrow type includes any labeled or optional parameter.
    ///
    /// # Arguments
    /// * `func_id` - Callee [`ExprId`].
    ///
    /// # Returns
    /// `true` if any formal arrow parameter of `func_id` carries `~lbl` or `?lbl`.
    fn callee_has_labeled_or_optional_param(&self, func_id: ExprId) -> bool {
        let mut cur_opt = self.typed.expr_types.get(&func_id).copied();
        while let Some((label, codomain)) = cur_opt.and_then(|t| {
            let p = self.typed.arena.peel_aliases_and_links(t);
            if let Ok(Ty::Arrow {
                label, codomain, ..
            }) = self.typed.arena.get(p)
            {
                Some((label.clone(), *codomain))
            } else {
                None
            }
        }) {
            if !matches!(label, ParamLabel::Nolabel) {
                return true;
            }
            cur_opt = Some(codomain);
        }
        false
    }

    /// Pushes evaluated call-site arguments in formal parameter order, inserting `Some` / `None`
    /// for OCaml optional parameters (`?lbl`) according to `func_id`'s inferred [`Ty`].
    ///
    /// # Arguments
    /// * `func_id` - Callee [`ExprId`].
    /// * `remaining` - Evaluated `(ParamLabel, local_slot)` arguments in source order.
    ///
    /// # Returns
    /// Total runtime argument count pushed onto the stack.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if the active function stack is empty.
    fn emit_reordered_call_args(
        &mut self,
        func_id: ExprId,
        mut remaining: Vec<(ParamLabel, u16)>,
    ) -> OlangResult<usize> {
        let had_nolabel = remaining
            .iter()
            .any(|(l, _)| matches!(l, ParamLabel::Nolabel));
        let mut cur_ty = self.typed.expr_types.get(&func_id).copied();
        let mut pushed: usize = 0;
        let some_idx = self.add_str("Some");
        let none_idx = self.add_str("None");

        while !remaining.is_empty() {
            let ArgStepOutcome::Emitted(next) =
                self.step_reordered_arg(cur_ty, &mut remaining, some_idx, none_idx)?
            else {
                break;
            };
            pushed = pushed.saturating_add(1);
            cur_ty = next;
        }
        for (_, slot) in remaining {
            self.cur()?.emit(Instr::LoadLocal(slot));
            pushed = pushed.saturating_add(1);
        }
        if had_nolabel {
            while let Some(t) = cur_ty {
                let p = self.typed.arena.peel_aliases_and_links(t);
                if let Ok(Ty::Arrow {
                    label: ParamLabel::Optional(_),
                    codomain,
                    ..
                }) = self.typed.arena.get(p)
                {
                    let next_cod = *codomain;
                    self.cur()?.emit(Instr::MakeVariantNullary(none_idx));
                    pushed = pushed.saturating_add(1);
                    cur_ty = Some(next_cod);
                } else {
                    break;
                }
            }
        }
        Ok(pushed)
    }

    /// Consumes and emits one argument step in formal parameter order against `cur_ty`.
    ///
    /// # Arguments
    /// * `cur_ty` - Optional active arrow [`olang_sema::types::TypeId`].
    /// * `remaining` - Unconsumed `(ParamLabel, local_slot)` arguments.
    /// * `some_idx` - Constant pool index for `"Some"`.
    /// * `none_idx` - Constant pool index for `"None"`.
    ///
    /// # Returns
    /// `Ok(Some(next_ty))` if one runtime argument was emitted, or `Ok(None)` when partial application pauses.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if the active function stack is empty.
    fn step_reordered_arg(
        &mut self,
        cur_ty: Option<olang_sema::types::TypeId>,
        remaining: &mut Vec<(ParamLabel, u16)>,
        some_idx: u32,
        none_idx: u32,
    ) -> OlangResult<ArgStepOutcome> {
        let peeled = cur_ty.map(|t| self.typed.arena.peel_aliases_and_links(t));
        let ty_node = peeled.and_then(|t| self.typed.arena.get(t).ok().cloned());
        if let Some(Ty::Arrow {
            label: ParamLabel::Optional(opt_lbl),
            codomain,
            ..
        }) = ty_node
        {
            if let Some(pos) = remaining.iter().position(|(l, _)| match l {
                ParamLabel::Labeled(k) | ParamLabel::Optional(k) => k == &opt_lbl,
                ParamLabel::Nolabel => false,
            }) {
                let (lbl, slot) = remaining.remove(pos);
                self.cur()?.emit(Instr::LoadLocal(slot));
                if matches!(lbl, ParamLabel::Labeled(_)) {
                    self.cur()?.emit(Instr::MakeVariantUnary(some_idx));
                }
                return Ok(ArgStepOutcome::Emitted(Some(codomain)));
            }
            if remaining
                .iter()
                .any(|(l, _)| matches!(l, ParamLabel::Nolabel))
            {
                self.cur()?.emit(Instr::MakeVariantNullary(none_idx));
                return Ok(ArgStepOutcome::Emitted(Some(codomain)));
            }
            return Ok(ArgStepOutcome::Paused);
        }
        if let Some(Ty::Arrow {
            label: ParamLabel::Labeled(req_lbl),
            codomain,
            ..
        }) = ty_node
        {
            let pos = remaining
                .iter()
                .position(|(l, _)| matches!(l, ParamLabel::Labeled(k) if k == &req_lbl))
                .unwrap_or(0);
            let (_, slot) = remaining.remove(pos);
            self.cur()?.emit(Instr::LoadLocal(slot));
            return Ok(ArgStepOutcome::Emitted(Some(codomain)));
        }
        if let Some(Ty::Arrow {
            label: ParamLabel::Nolabel,
            codomain,
            ..
        }) = ty_node
        {
            let pos = remaining
                .iter()
                .position(|(l, _)| matches!(l, ParamLabel::Nolabel))
                .unwrap_or(0);
            let (_, slot) = remaining.remove(pos);
            self.cur()?.emit(Instr::LoadLocal(slot));
            return Ok(ArgStepOutcome::Emitted(Some(codomain)));
        }
        let next_cod = if let Some(Ty::ModArrow { codomain, .. }) = ty_node {
            Some(codomain)
        } else {
            None
        };
        let (_, slot) = remaining.remove(0);
        self.cur()?.emit(Instr::LoadLocal(slot));
        Ok(ArgStepOutcome::Emitted(next_cod))
    }

    /// Attempts inline instruction emission for unshadowed unary/binary stdlib operators.
    ///
    /// # Arguments
    /// * `op_name` - Unqualified operator or primitive name.
    /// * `args` - Call arguments.
    /// * `pos` - Syntactic [`TailPos`] of the operator expression.
    ///
    /// # Returns
    /// `Ok(true)` if handled inline, `Ok(false)` to fall back to general [`Instr::Call`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on operand compilation failure.
    fn try_compile_prim_apply(
        &mut self,
        op_name: &str,
        args: &[CallArg],
        pos: TailPos,
    ) -> OlangResult<bool> {
        if let [only] = args
            && matches!(only.label, ParamLabel::Nolabel)
        {
            return self.try_compile_unary_prim(op_name, only.expr);
        }
        if let [lhs, rhs] = args
            && matches!(lhs.label, ParamLabel::Nolabel)
            && matches!(rhs.label, ParamLabel::Nolabel)
        {
            return self.try_compile_binary_prim(op_name, lhs.expr, rhs.expr, pos);
        }
        Ok(false)
    }

    /// Attempts inline lowering for unary operators (`~-`, `~-.`, `~+`, `~+.`, `not`, `!`, `ref`, `raise`).
    ///
    /// # Arguments
    /// * `op_name` - Operator name.
    /// * `arg` - Operand [`ExprId`].
    ///
    /// # Returns
    /// `Ok(true)` if lowered inline.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on operand lowering failure.
    fn try_compile_unary_prim(&mut self, op_name: &str, arg: ExprId) -> OlangResult<bool> {
        match op_name {
            "~-" => {
                let is_float = self
                    .typed
                    .expr_types
                    .get(&arg)
                    .map(|&t| self.typed.arena.peel_aliases_and_links(t))
                    .and_then(|p| self.typed.arena.get(p).ok())
                    .is_some_and(|ty| matches!(ty, Ty::Prim(PrimTy::Float)));
                self.compile_expr(arg)?;
                let op = if is_float {
                    UnaryOp::NegFloat
                } else {
                    UnaryOp::NegInt
                };
                self.cur()?.emit(Instr::UnaryOp(op));
            }
            "~-." => {
                self.compile_expr(arg)?;
                self.cur()?.emit(Instr::UnaryOp(UnaryOp::NegFloat));
            }
            "~+" | "~+." => {
                self.compile_expr(arg)?;
            }
            "not" => {
                self.compile_expr(arg)?;
                self.cur()?.emit(Instr::UnaryOp(UnaryOp::BoolNot));
            }
            "!" => {
                let c_idx = self.add_str("contents");
                self.compile_expr(arg)?;
                self.cur()?.emit(Instr::GetField(c_idx));
            }
            "ref" => {
                let c_idx = self.add_str("contents");
                self.cur()?.emit(Instr::Const(c_idx));
                self.compile_expr(arg)?;
                self.cur()?.emit(Instr::MakeRecord(1));
            }
            "raise" | "raise_notrace" => {
                self.compile_expr(arg)?;
                self.cur()?.emit(Instr::Raise);
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// Attempts inline lowering for short-circuiting `&&` / `||` and binary primitive operators.
    ///
    /// # Arguments
    /// * `op_name` - Binary operator key.
    /// * `lhs` - Left operand [`ExprId`].
    /// * `rhs` - Right operand [`ExprId`].
    /// * `pos` - Syntactic [`TailPos`] for short-circuiting `&&` / `||` tail branches.
    ///
    /// # Returns
    /// `Ok(true)` if lowered inline.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on operand lowering failure.
    fn try_compile_binary_prim(
        &mut self,
        op_name: &str,
        lhs: ExprId,
        rhs: ExprId,
        pos: TailPos,
    ) -> OlangResult<bool> {
        if op_name == "&&" {
            self.compile_expr(lhs)?;
            let jf = self.cur()?.emit(Instr::JumpIfFalse(0));
            self.compile_expr_pos(rhs, pos)?;
            let jend = self.cur()?.emit(Instr::Jump(0));
            let false_pc = self.cur()?.next_pc();
            self.cur()?.patch_jump(jf, false_pc);
            let fc = self.add_const(BcConst::Bool(false));
            self.cur()?.emit(Instr::Const(fc));
            let end_pc = self.cur()?.next_pc();
            self.cur()?.patch_jump(jend, end_pc);
            return Ok(true);
        }
        if op_name == "||" {
            self.compile_expr(lhs)?;
            let jf = self.cur()?.emit(Instr::JumpIfFalse(0));
            let tc = self.add_const(BcConst::Bool(true));
            self.cur()?.emit(Instr::Const(tc));
            let jend = self.cur()?.emit(Instr::Jump(0));
            let rhs_pc = self.cur()?.next_pc();
            self.cur()?.patch_jump(jf, rhs_pc);
            self.compile_expr_pos(rhs, pos)?;
            let end_pc = self.cur()?.next_pc();
            self.cur()?.patch_jump(jend, end_pc);
            return Ok(true);
        }
        if op_name == ":=" {
            let c_idx = self.add_str("contents");
            self.compile_expr(lhs)?;
            self.compile_expr(rhs)?;
            self.cur()?.emit(Instr::SetField(c_idx));
            return Ok(true);
        }
        let call_1 = if pos == TailPos::Tail {
            Instr::TailCall(1)
        } else {
            Instr::Call(1)
        };
        if op_name == "|>" {
            self.compile_expr(rhs)?;
            self.compile_expr(lhs)?;
            self.cur()?.emit(call_1);
            return Ok(true);
        }
        if op_name == "@@" {
            self.compile_expr(lhs)?;
            self.compile_expr(rhs)?;
            self.cur()?.emit(call_1);
            return Ok(true);
        }
        let Some(bop) = map_binary_op(op_name) else {
            return Ok(false);
        };
        self.compile_expr(lhs)?;
        self.compile_expr(rhs)?;
        self.cur()?.emit(Instr::BinaryOp(bop));
        Ok(true)
    }

    /// Compiles `if cond then then_br [else else_br]`.
    ///
    /// # Arguments
    /// * `cond` - Condition [`ExprId`].
    /// * `then_br` - `then` branch [`ExprId`].
    /// * `else_br` - Optional `else` branch [`ExprId`].
    /// * `pos` - Syntactic [`TailPos`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_if(
        &mut self,
        cond: ExprId,
        then_br: ExprId,
        else_br: Option<ExprId>,
        pos: TailPos,
    ) -> OlangResult<()> {
        self.compile_expr(cond)?;
        let jf = self.cur()?.emit(Instr::JumpIfFalse(0));
        self.compile_expr_pos(then_br, pos)?;
        let jend = self.cur()?.emit(Instr::Jump(0));
        let else_pc = self.cur()?.next_pc();
        self.cur()?.patch_jump(jf, else_pc);
        if let Some(eb) = else_br {
            self.compile_expr_pos(eb, pos)?;
        } else {
            let uc = self.add_const(BcConst::Unit);
            self.cur()?.emit(Instr::Const(uc));
        }
        let end_pc = self.cur()?.next_pc();
        self.cur()?.patch_jump(jend, end_pc);
        Ok(())
    }

    /// Compiles `while cond do body done`.
    ///
    /// # Arguments
    /// * `cond` - Loop condition [`ExprId`].
    /// * `body` - Loop body [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_while(&mut self, cond: ExprId, body: ExprId) -> OlangResult<()> {
        let loop_pc = self.cur()?.next_pc();
        self.compile_expr(cond)?;
        let jf = self.cur()?.emit(Instr::JumpIfFalse(0));
        self.compile_expr(body)?;
        self.cur()?.emit(Instr::Pop);
        self.cur()?.emit(Instr::Jump(loop_pc));
        let end_pc = self.cur()?.next_pc();
        self.cur()?.patch_jump(jf, end_pc);
        let uc = self.add_const(BcConst::Unit);
        self.cur()?.emit(Instr::Const(uc));
        Ok(())
    }

    /// Compiles `for var = start to|downto finish do body done`.
    ///
    /// # Arguments
    /// * `var` - Optional loop index binder.
    /// * `start` - Start bound [`ExprId`].
    /// * `dir` - [`DirectionFlag`] (`Upto` vs `Downto`).
    /// * `finish` - End bound [`ExprId`].
    /// * `body` - Loop body [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_for(
        &mut self,
        var: Option<&olang_types::compiler::LowerIdent>,
        start: ExprId,
        dir: DirectionFlag,
        finish: ExprId,
        body: ExprId,
    ) -> OlangResult<()> {
        let vname = var.map(olang_types::compiler::LowerIdent::as_str);
        self.compile_expr(start)?;
        let idx_slot = self.cur()?.alloc_local(vname);
        self.cur()?.emit(Instr::StoreLocal(idx_slot));
        self.compile_expr(finish)?;
        let end_slot = self.cur()?.alloc_local(None);
        self.cur()?.emit(Instr::StoreLocal(end_slot));

        self.cur()?.scopes.push(BTreeMap::new());
        if let Some(vn) = vname {
            self.cur()?
                .bind_in_scope(vn.to_owned(), idx_slot, VarFlavor::Direct);
        }
        let loop_pc = self.cur()?.next_pc();
        self.cur()?.emit(Instr::LoadLocal(idx_slot));
        self.cur()?.emit(Instr::LoadLocal(end_slot));
        let cmp_op = match dir {
            DirectionFlag::Upto => BinaryOp::Le,
            DirectionFlag::Downto => BinaryOp::Ge,
        };
        self.cur()?.emit(Instr::BinaryOp(cmp_op));
        let jf = self.cur()?.emit(Instr::JumpIfFalse(0));

        self.compile_expr(body)?;
        self.cur()?.emit(Instr::Pop);

        let one_c = self.add_const(BcConst::Int(1));
        self.cur()?.emit(Instr::LoadLocal(idx_slot));
        self.cur()?.emit(Instr::Const(one_c));
        let step_op = match dir {
            DirectionFlag::Upto => BinaryOp::AddInt,
            DirectionFlag::Downto => BinaryOp::SubInt,
        };
        self.cur()?.emit(Instr::BinaryOp(step_op));
        self.cur()?.emit(Instr::StoreLocal(idx_slot));
        self.cur()?.emit(Instr::Jump(loop_pc));

        let done_pc = self.cur()?.next_pc();
        self.cur()?.patch_jump(jf, done_pc);
        let _ = self.cur()?.scopes.pop();
        let uc = self.add_const(BcConst::Unit);
        self.cur()?.emit(Instr::Const(uc));
        Ok(())
    }
}

/// Maps an OCaml infix operator string to its inline [`BinaryOp`], if direct.
///
/// # Arguments
/// * `op` - Unqualified operator identifier.
///
/// # Returns
/// `Some(BinaryOp)` for direct binary primitives, else `None`.
fn map_binary_op(op: &str) -> Option<BinaryOp> {
    match op {
        "+" => Some(BinaryOp::AddInt),
        "-" => Some(BinaryOp::SubInt),
        "*" => Some(BinaryOp::MulInt),
        "/" => Some(BinaryOp::DivInt),
        "mod" => Some(BinaryOp::ModInt),
        "land" => Some(BinaryOp::BitAnd),
        "lor" => Some(BinaryOp::BitOr),
        "lxor" => Some(BinaryOp::BitXor),
        "lsl" => Some(BinaryOp::Shl),
        "lsr" => Some(BinaryOp::Lshr),
        "asr" => Some(BinaryOp::Ashr),
        "+." => Some(BinaryOp::AddFloat),
        "-." => Some(BinaryOp::SubFloat),
        "*." => Some(BinaryOp::MulFloat),
        "/." => Some(BinaryOp::DivFloat),
        "**" => Some(BinaryOp::PowFloat),
        "^" => Some(BinaryOp::ConcatStr),
        "=" => Some(BinaryOp::Eq),
        "<>" => Some(BinaryOp::Ne),
        "<" => Some(BinaryOp::Lt),
        "<=" => Some(BinaryOp::Le),
        ">" => Some(BinaryOp::Gt),
        ">=" => Some(BinaryOp::Ge),
        "==" => Some(BinaryOp::PhysEq),
        "!=" => Some(BinaryOp::PhysNe),
        "compare" => Some(BinaryOp::Compare),
        _ => None,
    }
}
