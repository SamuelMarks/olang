// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Structure item, module, functor, `let` / `let rec`, and binding-operator bytecode lowering.

use std::collections::BTreeMap;

use olang_error::OlangResult;
use olang_sema::resolve::value_name_key;
use olang_syntax::ast::{
    FuncParam, LetBinding, LocalDeclItem, ModExpr, ModPath, ModTypeName, ModuleBinding, ParamLabel,
    Pattern, RecFlag, RecModuleBinding, StructItem,
};
use olang_types::compiler::{ExprId, ModExprId, PatId, StructItemId, UpperIdent};

use crate::bytecode::{BcConst, BcPattern, Instr, bc_err};

use super::{StructTarget, TailPos, UnitCompiler, VarFlavor};

/// Erased runtime parameter representation (after compile-time `(type a)` removal).
enum RuntimeParam<'a> {
    /// Value parameter (`x`, `~lbl:p`, `?(opt = def)`).
    Val {
        /// Positional, labeled, or optional marker.
        label: &'a ParamLabel,
        /// Optional default value expression.
        default: Option<ExprId>,
        /// Parameter binding pattern.
        pat: PatId,
    },
    /// First-class module parameter `(module M : S)`.
    Module(Option<&'a UpperIdent>),
}

impl UnitCompiler<'_> {
    /// Compiles a single [`StructItemId`], leaving its resulting value (`()` for declarations) on the stack.
    ///
    /// # Arguments
    /// * `item_id` - Structure item handle.
    /// * `target` - [`StructTarget`] (`TopLevelUnit`, `NestedModule`, or `LocalScopeOnly`).
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on AST or lowering errors.
    pub(super) fn compile_struct_item(
        &mut self,
        item_id: StructItemId,
        target: StructTarget,
    ) -> OlangResult<()> {
        let node = self.arena.get(item_id)?;
        self.set_span(node.span);
        let unit_c = self.add_const(BcConst::Unit);
        match &node.kind {
            StructItem::Eval(expr_id) => {
                self.compile_expr(*expr_id)?;
            }
            StructItem::Value { rec_flag, bindings } => {
                let bound = self.compile_let_group(*rec_flag, bindings)?;
                self.export_struct_bindings(&bound, target)?;
                self.cur()?.emit(Instr::Const(unit_c));
            }
            StructItem::External(ext) => {
                let name = value_name_key(&ext.name);
                let prim = ext.primitives.first().cloned().unwrap_or_default();
                self.compile_external_decl(name, ext.ty, &prim, target)?;
                self.cur()?.emit(Instr::Const(unit_c));
            }
            StructItem::Module(mb) => {
                self.compile_module_binding(mb, target)?;
                self.cur()?.emit(Instr::Const(unit_c));
            }
            StructItem::RecModule(recs) => {
                self.compile_rec_modules(recs, target)?;
                self.cur()?.emit(Instr::Const(unit_c));
            }
            StructItem::Open { expr, .. } => {
                self.compile_open_mod_expr(*expr, target)?;
                self.cur()?.emit(Instr::Const(unit_c));
            }
            StructItem::Include(expr) => {
                self.compile_include_mod_expr(*expr, target)?;
                self.cur()?.emit(Instr::Const(unit_c));
            }
            StructItem::Exception(ed) => {
                self.compile_exception_decl(ed, target)?;
                self.cur()?.emit(Instr::Const(unit_c));
            }
            StructItem::TypeExt(te) => {
                self.compile_type_extension(te, target)?;
                self.cur()?.emit(Instr::Const(unit_c));
            }
            StructItem::Class(decls) => {
                self.compile_class_group(decls, target)?;
                self.cur()?.emit(Instr::Const(unit_c));
            }
            StructItem::ModuleType { name, sig_ty, .. } => {
                let mname = match name {
                    ModTypeName::Upper(u) => u.as_str(),
                    ModTypeName::Lower(l) => l.as_str(),
                };
                self.record_mod_type_decl(mname, *sig_ty);
                self.cur()?.emit(Instr::Const(unit_c));
            }
            StructItem::Type { .. } | StructItem::ClassType(_) | StructItem::FloatingAttr(_) => {
                self.cur()?.emit(Instr::Const(unit_c));
            }
            StructItem::Extension { name, .. } => {
                return Err(bc_err(
                    &self.source_file,
                    format!("uninterpreted item extension '[%%{}]'", name.as_str()),
                ));
            }
        }
        Ok(())
    }

    /// Merges a module on top of the stack into the local `"__open_env"` lexical overlay slot.
    ///
    /// # Arguments
    /// * `mod_slot` - Local slot holding the evaluated [`crate::vm::VmValue::Module`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if the active function stack is empty.
    fn merge_into_local_open_overlay(&mut self, mod_slot: u16) -> OlangResult<()> {
        if self.is_lexically_bound("__open_env") {
            self.emit_load_var_raw("__open_env")?;
            self.cur()?.emit(Instr::LoadLocal(mod_slot));
            self.cur()?.emit(Instr::MergeModules);
        } else {
            self.cur()?.emit(Instr::LoadLocal(mod_slot));
        }
        let env_slot = self.cur()?.alloc_local(None);
        self.cur()?.emit(Instr::StoreLocal(env_slot));
        self.cur()?
            .bind_in_scope(String::from("__open_env"), env_slot, VarFlavor::Direct);
        Ok(())
    }

    /// Compiles `open ModExpr` for top-level units, nested structures, and local `let open` blocks.
    ///
    /// # Arguments
    /// * `expr` - Opened [`ModExprId`].
    /// * `target` - Enclosing [`StructTarget`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_open_mod_expr(&mut self, expr: ModExprId, target: StructTarget) -> OlangResult<()> {
        self.compile_mod_expr(expr)?;
        if target == StructTarget::TopLevelUnit {
            self.cur()?.emit(Instr::OpenModule);
        } else {
            let mslot = self.cur()?.alloc_local(None);
            self.cur()?.emit(Instr::StoreLocal(mslot));
            self.merge_into_local_open_overlay(mslot)?;
        }
        Ok(())
    }

    /// Compiles `include ModExpr`, merging all runtime bindings into both the local scope and any enclosing `struct ... end`.
    ///
    /// # Arguments
    /// * `expr` - Included [`ModExprId`].
    /// * `target` - Enclosing [`StructTarget`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_include_mod_expr(
        &mut self,
        expr: ModExprId,
        target: StructTarget,
    ) -> OlangResult<()> {
        self.compile_mod_expr(expr)?;
        let inc_slot = self.cur()?.alloc_local(None);
        self.cur()?.emit(Instr::StoreLocal(inc_slot));
        match target {
            StructTarget::TopLevelUnit | StructTarget::LocalScopeOnly => {
                self.cur()?.emit(Instr::LoadLocal(inc_slot));
                self.cur()?.emit(Instr::OpenModule);
            }
            StructTarget::NestedModule(acc_slot) => {
                self.cur()?.emit(Instr::LoadLocal(acc_slot));
                self.cur()?.emit(Instr::LoadLocal(inc_slot));
                self.cur()?.emit(Instr::MergeModules);
                self.cur()?.emit(Instr::StoreLocal(acc_slot));
                self.merge_into_local_open_overlay(inc_slot)?;
            }
        }
        Ok(())
    }

    /// Publishes `(name, slot)` bindings to unit globals or merges them into a nested `struct ... end` accumulator.
    ///
    /// # Arguments
    /// * `bound` - Newly bound `(ident, local_slot)` pairs.
    /// * `target` - [`StructTarget`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if the active function stack is empty.
    pub(crate) fn export_struct_bindings(
        &mut self,
        bound: &[(String, u16)],
        target: StructTarget,
    ) -> OlangResult<()> {
        if bound.is_empty() {
            return Ok(());
        }
        match target {
            StructTarget::TopLevelUnit => {
                for (name, slot) in bound {
                    let g_idx = self.add_str(name);
                    self.cur()?.emit(Instr::LoadLocal(*slot));
                    self.cur()?.emit(Instr::StoreGlobal(g_idx));
                }
            }
            StructTarget::NestedModule(acc_slot) => {
                self.cur()?.emit(Instr::LoadLocal(acc_slot));
                for (name, slot) in bound {
                    let k = self.add_str(name);
                    self.cur()?.emit(Instr::Const(k));
                    self.cur()?.emit(Instr::LoadLocal(*slot));
                }
                let count = u16::try_from(bound.len()).unwrap_or(u16::MAX);
                self.cur()?.emit(Instr::MakeModule(count));
                self.cur()?.emit(Instr::MergeModules);
                self.cur()?.emit(Instr::StoreLocal(acc_slot));
            }
            StructTarget::LocalScopeOnly => {}
        }
        Ok(())
    }

    /// Compiles a [`ModuleBinding`] (`module M (P) [: S] = me`).
    ///
    /// # Arguments
    /// * `mb` - Surface [`ModuleBinding`].
    /// * `target` - [`StructTarget`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_module_binding(
        &mut self,
        mb: &ModuleBinding,
        target: StructTarget,
    ) -> OlangResult<()> {
        let label = mb
            .name
            .as_ref()
            .map_or_else(|| String::from("_mod"), |u| u.as_str().to_owned());
        self.compile_functor_chain(&label, &mb.params, mb.expr, mb.sig_ty)?;
        if let Some(u) = &mb.name {
            let mname = u.as_str().to_owned();
            let slot = self.cur()?.alloc_local(Some(&mname));
            self.cur()?.emit(Instr::StoreLocal(slot));
            self.cur()?
                .bind_in_scope(mname.clone(), slot, VarFlavor::Direct);
            self.export_struct_bindings(&[(mname, slot)], target)?;
        } else {
            self.cur()?.emit(Instr::Pop);
        }
        Ok(())
    }

    /// Compiles `module rec A : SA = EA and B : SB = EB`.
    ///
    /// # Arguments
    /// * `recs` - Mutually recursive module bindings.
    /// * `target` - [`StructTarget`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_rec_modules(
        &mut self,
        recs: &[RecModuleBinding],
        target: StructTarget,
    ) -> OlangResult<()> {
        let contents_idx = self.add_str("contents");
        let unit_c = self.add_const(BcConst::Unit);
        let mut cells = Vec::with_capacity(recs.len());
        for r in recs {
            let mname = r.name.as_str().to_owned();
            let cell_slot = self.cur()?.alloc_local(None);
            self.cur()?.emit(Instr::Const(contents_idx));
            self.cur()?.emit(Instr::Const(unit_c));
            self.cur()?.emit(Instr::MakeRecord(1));
            self.cur()?.emit(Instr::StoreLocal(cell_slot));
            self.cur()?
                .bind_in_scope(mname.clone(), cell_slot, VarFlavor::RecCell);
            cells.push((mname, cell_slot, r.sig_ty, r.expr));
        }
        let mut direct_bindings = Vec::with_capacity(cells.len());
        for (mname, cell_slot, sig_ty, expr_id) in cells {
            self.cur()?.emit(Instr::LoadLocal(cell_slot));
            self.compile_mod_expr(expr_id)?;
            self.maybe_emit_seal_module(sig_ty)?;
            self.cur()?.emit(Instr::SetField(contents_idx));
            self.cur()?.emit(Instr::Pop);
            self.cur()?.emit(Instr::LoadLocal(cell_slot));
            self.cur()?.emit(Instr::GetField(contents_idx));
            let val_slot = self.cur()?.alloc_local(Some(&mname));
            self.cur()?.emit(Instr::StoreLocal(val_slot));
            self.cur()?
                .bind_in_scope(mname.clone(), val_slot, VarFlavor::Direct);
            direct_bindings.push((mname, val_slot));
        }
        self.export_struct_bindings(&direct_bindings, target)
    }

    /// Wraps `body_me` in zero or more curried functor closures for `params`, sealing result with `ret_sig`.
    ///
    /// # Arguments
    /// * `label` - Base functor name.
    /// * `params` - Functor parameter list.
    /// * `body_me` - Innermost [`ModExprId`].
    /// * `ret_sig` - Optional return signature constraint [`olang_types::compiler::ModTypeId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_functor_chain(
        &mut self,
        label: &str,
        params: &[olang_syntax::ast::FunctorParam],
        body_me: ModExprId,
        ret_sig: Option<olang_types::compiler::ModTypeId>,
    ) -> OlangResult<()> {
        let Some((first, rest)) = params.split_first() else {
            self.compile_mod_expr(body_me)?;
            if let Some(mt) = ret_sig {
                self.maybe_emit_seal_module(mt)?;
            }
            return Ok(());
        };
        let line = self.cur()?.current_line;
        let fid = self.begin_function(label, 1, line);
        let p_slot = self.cur()?.alloc_local(None);
        if let olang_syntax::ast::FunctorParam::Named {
            name: Some(uname), ..
        } = first
        {
            self.cur()?
                .bind_in_scope(uname.as_str().to_owned(), p_slot, VarFlavor::Direct);
        }
        self.compile_functor_chain(label, rest, body_me, ret_sig)?;
        self.cur()?.emit(Instr::Return);
        let (_, caps) = self.end_function();
        self.emit_closure_creation(fid, &caps)
    }

    /// Compiles a [`ModExprId`] leaving a `VmValue::Module` (or functor `Closure`) on the stack.
    ///
    /// # Arguments
    /// * `me_id` - Module expression handle.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on AST or lowering failure.
    pub(super) fn compile_mod_expr(&mut self, me_id: ModExprId) -> OlangResult<()> {
        let node = self.arena.get(me_id)?;
        self.set_span(node.span);
        match &node.kind {
            ModExpr::Path(mp) => self.compile_mod_path(mp),
            ModExpr::Struct(items) => {
                self.cur()?.scopes.push(BTreeMap::new());
                let acc_slot = self.cur()?.alloc_local(None);
                self.cur()?.emit(Instr::MakeModule(0));
                self.cur()?.emit(Instr::StoreLocal(acc_slot));
                for &item_id in items {
                    self.compile_struct_item(item_id, StructTarget::NestedModule(acc_slot))?;
                    self.cur()?.emit(Instr::Pop);
                }
                let _ = self.cur()?.scopes.pop();
                self.cur()?.emit(Instr::LoadLocal(acc_slot));
                Ok(())
            }
            ModExpr::Functor { param, body } => {
                self.compile_functor_chain("functor", std::slice::from_ref(param), *body, None)
            }
            ModExpr::Apply { functor, arg } => {
                self.compile_mod_expr(*functor)?;
                if let Some(arg_me) = arg {
                    self.compile_mod_expr(*arg_me)?;
                } else {
                    let uc = self.add_const(BcConst::Unit);
                    self.cur()?.emit(Instr::Const(uc));
                }
                self.cur()?.emit(Instr::Call(1));
                Ok(())
            }
            ModExpr::Constraint { expr, sig_ty } => {
                self.compile_mod_expr(*expr)?;
                self.maybe_emit_seal_module(*sig_ty)
            }
            ModExpr::Unpack { expr, .. } => self.compile_expr(*expr),
            ModExpr::Extension { .. } => Err(bc_err(
                &self.source_file,
                "unexpanded module extension '[%ext]' in bytecode compiler",
            )),
        }
    }

    /// Compiles a [`ModPath`] leaving its module/functor value on the stack.
    ///
    /// # Arguments
    /// * `mp` - Structured [`ModPath`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    pub(crate) fn compile_mod_path(&mut self, mp: &ModPath) -> OlangResult<()> {
        match mp {
            ModPath::Ident(u) => self.emit_load_var(u.as_str()),
            ModPath::Dot(base, sub) => {
                self.compile_mod_path(base)?;
                let fidx = self.add_str(sub.as_str());
                self.cur()?.emit(Instr::GetField(fidx));
                Ok(())
            }
            ModPath::Apply(func, arg) => {
                self.compile_mod_path(func)?;
                self.compile_mod_path(arg)?;
                self.cur()?.emit(Instr::Call(1));
                Ok(())
            }
        }
    }

    /// Compiles a `let` or `let rec` binding group and binds variables in the current lexical scope.
    ///
    /// # Arguments
    /// * `rec_flag` - [`RecFlag::NonRecursive`] vs [`RecFlag::Recursive`].
    /// * `bindings` - Slice of [`LetBinding`]s.
    ///
    /// # Returns
    /// Ordered `(ident_name, local_slot)` pairs bound by this group.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    pub(crate) fn compile_let_group(
        &mut self,
        rec_flag: RecFlag,
        bindings: &[LetBinding],
    ) -> OlangResult<Vec<(String, u16)>> {
        match rec_flag {
            RecFlag::NonRecursive => {
                let mut evaluated = Vec::with_capacity(bindings.len());
                for b in bindings {
                    self.set_span(b.span);
                    let hint = self.pattern_single_var_name(b.pat);
                    self.compile_binding_rhs(hint.as_deref(), &b.params, b.expr)?;
                    let tmp = self.cur()?.alloc_local(None);
                    self.cur()?.emit(Instr::StoreLocal(tmp));
                    evaluated.push((b.pat, tmp));
                }
                let mut all_bound = Vec::new();
                for (pat_id, tmp_slot) in evaluated {
                    self.cur()?.emit(Instr::LoadLocal(tmp_slot));
                    let names = self.bind_irrefutable_or_checked_pat(pat_id)?;
                    all_bound.extend(names);
                }
                Ok(all_bound)
            }
            RecFlag::Recursive => self.compile_let_rec_group(bindings),
        }
    }

    /// Compiles a mutually recursive `let rec` binding group using `{ contents = ... }` cells.
    ///
    /// # Arguments
    /// * `bindings` - Mutually recursive [`LetBinding`]s.
    ///
    /// # Returns
    /// Bound `(ident_name, direct_local_slot)` pairs.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_let_rec_group(
        &mut self,
        bindings: &[LetBinding],
    ) -> OlangResult<Vec<(String, u16)>> {
        let contents_idx = self.add_str("contents");
        let unit_c = self.add_const(BcConst::Unit);
        let mut rec_entries = Vec::with_capacity(bindings.len());
        for b in bindings {
            let name = self
                .pattern_single_var_name(b.pat)
                .as_deref()
                .unwrap_or("_rec")
                .to_owned();
            let cell_slot = self.cur()?.alloc_local(None);
            self.cur()?.emit(Instr::Const(contents_idx));
            self.cur()?.emit(Instr::Const(unit_c));
            self.cur()?.emit(Instr::MakeRecord(1));
            self.cur()?.emit(Instr::StoreLocal(cell_slot));
            self.cur()?
                .bind_in_scope(name.clone(), cell_slot, VarFlavor::RecCell);
            rec_entries.push((name, cell_slot, b));
        }
        let mut out = Vec::with_capacity(rec_entries.len());
        for (name, cell_slot, b) in rec_entries {
            self.set_span(b.span);
            self.cur()?.emit(Instr::LoadLocal(cell_slot));
            self.compile_binding_rhs(Some(&name), &b.params, b.expr)?;
            self.cur()?.emit(Instr::SetField(contents_idx));
            self.cur()?.emit(Instr::Pop);
            self.cur()?.emit(Instr::LoadLocal(cell_slot));
            self.cur()?.emit(Instr::GetField(contents_idx));
            let val_slot = self.cur()?.alloc_local(Some(&name));
            self.cur()?.emit(Instr::StoreLocal(val_slot));
            self.cur()?
                .bind_in_scope(name.clone(), val_slot, VarFlavor::Direct);
            out.push((name, val_slot));
        }
        Ok(out)
    }

    /// Extracts a simple variable name if `pat_id` is `Pattern::Var` (or `Pattern::Constraint` around `Var`).
    ///
    /// # Arguments
    /// * `pat_id` - Pattern handle.
    ///
    /// # Returns
    /// `Some(var_name)` for simple variable patterns, else `None`.
    pub(crate) fn pattern_single_var_name(&self, pat_id: PatId) -> Option<String> {
        let node = self.arena.get(pat_id).ok()?;
        match &node.kind {
            Pattern::Var(vn) => Some(value_name_key(vn)),
            Pattern::Constraint { pat, .. } | Pattern::Attributed { pat, .. } => {
                self.pattern_single_var_name(*pat)
            }
            Pattern::Any
            | Pattern::Alias { .. }
            | Pattern::Constant(_)
            | Pattern::Interval { .. }
            | Pattern::Tuple { .. }
            | Pattern::Construct { .. }
            | Pattern::PolyVariant { .. }
            | Pattern::Record { .. }
            | Pattern::Array { .. }
            | Pattern::Or { .. }
            | Pattern::TypeDispatch(_)
            | Pattern::Lazy(_)
            | Pattern::UnpackModule { .. }
            | Pattern::Exception(_)
            | Pattern::Effect { .. }
            | Pattern::Open { .. }
            | Pattern::Extension { .. } => None,
        }
    }

    /// Compiles a `let` or `fun` parameter list + body expression.
    ///
    /// Erases compile-time `(type a)` parameters so runtime arity matches actual value/module args.
    ///
    /// # Arguments
    /// * `fn_name` - Optional debug function name.
    /// * `params` - Surface [`FuncParam`] slice.
    /// * `body_expr` - Body [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    pub(super) fn compile_binding_rhs(
        &mut self,
        fn_name: Option<&str>,
        params: &[FuncParam],
        body_expr: ExprId,
    ) -> OlangResult<()> {
        let runtime_params: Vec<RuntimeParam<'_>> = params
            .iter()
            .filter_map(|p| match p {
                FuncParam::Val {
                    label,
                    default,
                    pat,
                } => Some(RuntimeParam::Val {
                    label,
                    default: *default,
                    pat: *pat,
                }),
                FuncParam::Module { name, .. } => Some(RuntimeParam::Module(name.as_ref())),
                FuncParam::NewType(_) => None,
            })
            .collect();
        if runtime_params.is_empty() {
            return self.compile_expr(body_expr);
        }
        let arity = u16::try_from(runtime_params.len()).unwrap_or(1);
        let line = self.cur()?.current_line;
        let label = fn_name.unwrap_or("<fun>");
        let fid = self.begin_function(label, arity, line);

        let mut param_slots = Vec::with_capacity(runtime_params.len());
        for p in &runtime_params {
            let hint = match p {
                RuntimeParam::Val { pat, .. } => self.pattern_single_var_name(*pat),
                RuntimeParam::Module(name) => name.map(|u| u.as_str().to_owned()),
            };
            let slot = self.cur()?.alloc_local(hint.as_deref());
            param_slots.push((p, slot));
        }
        for (param, slot) in param_slots {
            self.bind_runtime_param(param, slot)?;
        }
        self.compile_expr_pos(body_expr, TailPos::Tail)?;
        self.cur()?.emit(Instr::Return);
        let (_, caps) = self.end_function();
        self.emit_closure_creation(fid, &caps)
    }

    /// Binds one runtime [`RuntimeParam`] stored in `arg_slot` at function entry.
    ///
    /// Handles `?(opt = default_expr)` optional-argument defaulting as well as destructuring patterns.
    ///
    /// # Arguments
    /// * `param` - Runtime [`RuntimeParam`].
    /// * `arg_slot` - Incoming argument slot (`0..arity`).
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn bind_runtime_param(&mut self, param: &RuntimeParam<'_>, arg_slot: u16) -> OlangResult<()> {
        match param {
            RuntimeParam::Val {
                label: ParamLabel::Optional(_),
                default: Some(def_expr),
                pat,
            } => {
                let inner_slot = self.cur()?.alloc_local(None);
                let some_pat = BcPattern::Variant {
                    tag: String::from("Some"),
                    payload: Some(Box::new(BcPattern::Bind(inner_slot))),
                };
                let pidx = self.alloc_bc_pattern(some_pat)?;
                self.cur()?.emit(Instr::LoadLocal(arg_slot));
                let try_pc = self.cur()?.emit(Instr::TryMatch {
                    pat_idx: pidx,
                    fail_pc: 0,
                });
                self.cur()?.emit(Instr::LoadLocal(inner_slot));
                let jmp_done = self.cur()?.emit(Instr::Jump(0));
                let none_pc = self.cur()?.next_pc();
                self.cur()?.patch_jump(try_pc, none_pc);
                self.compile_expr(*def_expr)?;
                let done_pc = self.cur()?.next_pc();
                self.cur()?.patch_jump(jmp_done, done_pc);
                let _ = self.bind_irrefutable_or_checked_pat(*pat)?;
            }
            RuntimeParam::Val { pat, .. } => {
                if let Some(vname) = self.pattern_single_var_name(*pat) {
                    self.cur()?
                        .bind_in_scope(vname, arg_slot, VarFlavor::Direct);
                } else {
                    self.cur()?.emit(Instr::LoadLocal(arg_slot));
                    let _ = self.bind_irrefutable_or_checked_pat(*pat)?;
                }
            }
            RuntimeParam::Module(name) => {
                if let Some(u) = name {
                    self.cur()?
                        .bind_in_scope(u.as_str().to_owned(), arg_slot, VarFlavor::Direct);
                }
            }
        }
        Ok(())
    }

    /// Compiles `let* p1 = e1 and* p2 = e2 in body` via binding-operator desugaring.
    ///
    /// # Arguments
    /// * `let_op` - Primary binding operator (`"let*"`).
    /// * `first` - First binding clause.
    /// * `ands` - Additional `(and_op, clause)` pairs.
    /// * `body` - Continuation body [`ExprId`].
    /// * `pos` - Syntactic [`TailPos`] of `let*` application.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    pub(super) fn compile_let_op(
        &mut self,
        let_op: &str,
        first: &olang_syntax::ast::LetOpBinding,
        ands: &[(String, olang_syntax::ast::LetOpBinding)],
        body: ExprId,
        pos: TailPos,
    ) -> OlangResult<()> {
        self.emit_load_var(let_op)?;
        self.compile_binding_rhs(None, &first.params, first.expr)?;
        for (and_op, ab) in ands {
            let tmp_lhs = self.cur()?.alloc_local(None);
            self.cur()?.emit(Instr::StoreLocal(tmp_lhs));
            self.emit_load_var(and_op)?;
            self.cur()?.emit(Instr::LoadLocal(tmp_lhs));
            self.compile_binding_rhs(None, &ab.params, ab.expr)?;
            self.cur()?.emit(Instr::Call(2));
        }
        let line = self.cur()?.current_line;
        let fid = self.begin_function("<letop>", 1, line);
        let arg_slot = self.cur()?.alloc_local(None);
        self.cur()?.emit(Instr::LoadLocal(arg_slot));
        if ands.is_empty() {
            let _ = self.bind_irrefutable_or_checked_pat(first.pat)?;
        } else {
            let mut cur_pats = vec![first.pat];
            for (_, ab) in ands {
                cur_pats.push(ab.pat);
            }
            let mut var_slots = BTreeMap::new();
            let mut nested = self.lower_pattern(first.pat, &mut var_slots)?;
            for &p in cur_pats.get(1..).unwrap_or(&[]) {
                let rhs_p = self.lower_pattern(p, &mut var_slots)?;
                nested = BcPattern::Tuple(vec![nested, rhs_p]);
            }
            let pidx = self.alloc_bc_pattern(nested)?;
            let try_pc = self.cur()?.emit(Instr::TryMatch {
                pat_idx: pidx,
                fail_pc: 0,
            });
            let ok_j = self.cur()?.emit(Instr::Jump(0));
            let f_pc = self.cur()?.next_pc();
            self.cur()?.patch_jump(try_pc, f_pc);
            self.emit_raise_match_failure()?;
            let d_pc = self.cur()?.next_pc();
            self.cur()?.patch_jump(ok_j, d_pc);
            for (vname, slot) in var_slots {
                self.cur()?.bind_in_scope(vname, slot, VarFlavor::Direct);
            }
        }
        self.compile_expr_pos(body, TailPos::Tail)?;
        self.cur()?.emit(Instr::Return);
        let (_, caps) = self.end_function();
        self.emit_closure_creation(fid, &caps)?;
        let call_op = if pos == TailPos::Tail {
            Instr::TailCall(2)
        } else {
            Instr::Call(2)
        };
        self.cur()?.emit(call_op);
        Ok(())
    }

    /// Compiles OCaml 5.5 `let <local_item> in body`.
    ///
    /// # Arguments
    /// * `item` - Local declaration item.
    /// * `body` - Continuation expression.
    /// * `pos` - Syntactic [`TailPos`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    pub(super) fn compile_let_local_item(
        &mut self,
        item: &LocalDeclItem,
        body: ExprId,
        pos: TailPos,
    ) -> OlangResult<()> {
        self.cur()?.scopes.push(BTreeMap::new());
        match item {
            LocalDeclItem::Module(mb) => {
                self.compile_module_binding(mb, StructTarget::LocalScopeOnly)?;
            }
            LocalDeclItem::Open { expr, .. } => {
                self.compile_open_mod_expr(*expr, StructTarget::LocalScopeOnly)?;
            }
            LocalDeclItem::Exception(ed) => {
                self.compile_exception_decl(ed, StructTarget::LocalScopeOnly)?;
            }
            LocalDeclItem::Class(decls) => {
                self.compile_class_group(decls, StructTarget::LocalScopeOnly)?;
            }
            LocalDeclItem::ModuleType { name, sig_ty } => {
                let mname = match name {
                    ModTypeName::Upper(u) => u.as_str(),
                    ModTypeName::Lower(l) => l.as_str(),
                };
                self.record_mod_type_decl(mname, *sig_ty);
            }
            LocalDeclItem::Type { .. } | LocalDeclItem::ClassType(_) => {}
        }
        self.compile_expr_pos(body, pos)?;
        let _ = self.cur()?.scopes.pop();
        Ok(())
    }
}
