// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! OCaml 5.5 OOP, extensible-constructor, custom indexing, and signature-sealing compiler helpers.
//!
//! Supports [`crate::compiler::UnitCompiler`] lowering for classes, objects, generative exceptions,
//! custom/Bigarray multi-dimensional indexing, and runtime module sealing.

use std::collections::{BTreeMap, BTreeSet};

use olang_error::OlangResult;
use olang_sema::{
    resolve::value_name_key,
    types::{PrimTy, SemTypeKind, Ty},
};
use olang_syntax::ast::{
    CallArg, ClassDecl, ClassExpr, ClassField, ConstructorArgs, ConstructorDecl, ExceptionDecl,
    ExceptionDeclKind, Expr, FuncParam, IndexOpArity, ModType, ObjectBody, ParamLabel, QualIdent,
    SigItem, TypeExpr, TypeExtension,
};
use olang_types::compiler::{
    ClassExprId, ExprId, LowerIdent, ModTypeId, PatId, TypeExprId, UpperIdent,
};

use crate::{
    bytecode::{BcConst, BcPattern, Instr, bc_err},
    compiler::{StructTarget, TailPos, UnitCompiler, VarFlavor},
};

/// Lexical object context pushed while compiling an `object ... end` or `class` body.
#[derive(Clone, Debug)]
pub(super) struct ActiveObjScope {
    /// `fn_stack.len()` at the point where `"__self"` was bound as a local slot.
    pub owner_fn_depth: usize,
    /// Optional explicit `object (self_name)` binder variable name.
    pub self_pat_name: Option<String>,
    /// Known instance variable names declared via `val [mutable] x = ...`.
    pub inst_vars: BTreeSet<String>,
    /// Whether an `inherit` clause was present (enabling runtime field-or-global fallback).
    pub has_inherit: bool,
    /// Superclass alias identifiers bound via `inherit ... as super_id`.
    pub super_aliases: BTreeSet<String>,
}

impl UnitCompiler<'_> {
    /// Checks whether `ty_opt` denotes `exn` or an open extensible variant (`type t = ..` / `Effect.t`).
    ///
    /// # Arguments
    /// * `ty_opt` - Optional inferred [`olang_sema::types::TypeId`].
    ///
    /// # Returns
    /// `true` when `ty_opt` is `exn` or [`SemTypeKind::Open`].
    pub(crate) fn is_extensible_ty(&self, ty_opt: Option<olang_sema::types::TypeId>) -> bool {
        ty_opt
            .map(|t| self.typed.arena.peel_aliases_and_links(t))
            .and_then(|p| self.typed.arena.get(p).ok())
            .is_some_and(|ty_node| {
                matches!(ty_node, Ty::Prim(PrimTy::Exn))
                    || matches!(
                        ty_node,
                        Ty::Constr { stamp, .. }
                            if self
                                .typed
                                .arena
                                .get_type_decl(*stamp)
                                .is_some_and(|d| matches!(d.kind, SemTypeKind::Open))
                    )
            })
    }

    /// Compiles a top-level or module-level `exception E ...` declaration, minting or aliasing an `ExtCtorId`.
    ///
    /// # Arguments
    /// * `ed` - Surface [`ExceptionDecl`].
    /// * `target` - Enclosing [`StructTarget`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    pub(crate) fn compile_exception_decl(
        &mut self,
        ed: &ExceptionDecl,
        target: StructTarget,
    ) -> OlangResult<()> {
        let key = format!("ext#{}", ed.name.as_str());
        match &ed.kind {
            ExceptionDeclKind::Constructor { .. } => {
                let tag_c = self.add_str(ed.name.as_str());
                self.cur()?.emit(Instr::AllocExtCtor(tag_c));
            }
            ExceptionDeclKind::Rebind(target_qid) => {
                self.emit_load_ext_ctor_qid(target_qid)?;
            }
        }
        let slot = self.cur()?.alloc_local(None);
        self.cur()?.emit(Instr::StoreLocal(slot));
        self.cur()?
            .bind_in_scope(key.clone(), slot, VarFlavor::Direct);
        self.export_struct_bindings(&[(key, slot)], target)
    }

    /// Compiles `type t += C1 ... | C2 ...`, minting a fresh generative `ExtCtorId` per added constructor.
    ///
    /// # Arguments
    /// * `te` - Surface [`TypeExtension`].
    /// * `target` - Enclosing [`StructTarget`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    pub(crate) fn compile_type_extension(
        &mut self,
        te: &TypeExtension,
        target: StructTarget,
    ) -> OlangResult<()> {
        let mut bound = Vec::with_capacity(te.constructors.len());
        for ctor in &te.constructors {
            bound.push(self.alloc_ext_ctor_binding(ctor)?);
        }
        self.export_struct_bindings(&bound, target)
    }

    /// Allocates and binds one generative extensible constructor [`ConstructorDecl`] in the current scope.
    ///
    /// # Arguments
    /// * `ctor` - Surface [`ConstructorDecl`].
    ///
    /// # Returns
    /// Pair `("ext#<Name>", local_slot)`.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if the function stack is empty.
    fn alloc_ext_ctor_binding(&mut self, ctor: &ConstructorDecl) -> OlangResult<(String, u16)> {
        let key = format!("ext#{}", ctor.name.as_str());
        let tag_c = self.add_str(ctor.name.as_str());
        self.cur()?.emit(Instr::AllocExtCtor(tag_c));
        let slot = self.cur()?.alloc_local(None);
        self.cur()?.emit(Instr::StoreLocal(slot));
        self.cur()?
            .bind_in_scope(key.clone(), slot, VarFlavor::Direct);
        Ok((key, slot))
    }

    /// Emits instructions pushing the [`crate::vm::VmValue::ExtCtor`] descriptor for `qid`.
    ///
    /// # Arguments
    /// * `qid` - Qualified constructor name (`E` or `M.E`).
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    pub(crate) fn emit_load_ext_ctor_qid(
        &mut self,
        qid: &QualIdent<UpperIdent>,
    ) -> OlangResult<()> {
        if let Some(mp) = &qid.module_path {
            self.compile_mod_path(mp)?;
            let tag_c = self.add_str(qid.name.as_str());
            self.cur()?.emit(Instr::LoadExtCtorFromModule(tag_c));
            return Ok(());
        }
        let key = format!("ext#{}", qid.name.as_str());
        if self.is_lexically_bound(&key) {
            return self.emit_load_var_raw(&key);
        }
        let tag_c = self.add_str(qid.name.as_str());
        if self.is_lexically_bound("__open_env") {
            self.emit_load_var_raw("__open_env")?;
            self.cur()?.emit(Instr::LoadScopedExtCtor(tag_c));
        } else {
            self.cur()?.emit(Instr::LoadExtCtor(tag_c));
        }
        Ok(())
    }

    /// Lowers a generative extensible constructor pattern into [`BcPattern::ExtVariant`].
    ///
    /// Populates a dedicated local `ctor_slot` with the expected [`crate::vm::VmValue::ExtCtor`]
    /// at net stack delta `0` so pattern matching compares exact generative [`crate::gc::ExtCtorId`]s.
    ///
    /// # Arguments
    /// * `qid` - Constructor identifier.
    /// * `arg` - Optional payload [`PatId`].
    /// * `var_slots` - Shared variable slot map across `Or` branches.
    ///
    /// # Returns
    /// Compiled [`BcPattern::ExtVariant`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    pub(crate) fn lower_ext_ctor_pattern(
        &mut self,
        qid: &QualIdent<UpperIdent>,
        arg: Option<PatId>,
        var_slots: &mut BTreeMap<String, u16>,
    ) -> OlangResult<BcPattern> {
        self.emit_load_ext_ctor_qid(qid)?;
        let ctor_slot = self.cur()?.alloc_local(None);
        self.cur()?.emit(Instr::StoreLocal(ctor_slot));
        let payload = match arg {
            Some(a) => Some(Box::new(self.lower_pattern(a, var_slots)?)),
            None => None,
        };
        Ok(BcPattern::ExtVariant {
            tag: qid.name.as_str().to_owned(),
            ctor_slot,
            payload,
        })
    }

    /// Compiles `external f : ty = "c_sym"` via [`Instr::ResolveExternal`].
    ///
    /// # Arguments
    /// * `name` - Bound OCaml identifier.
    /// * `ty_id` - Declared [`TypeExprId`].
    /// * `c_sym` - Target C symbol name.
    /// * `target` - Enclosing [`StructTarget`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    pub(crate) fn compile_external_decl(
        &mut self,
        name: String,
        ty_id: TypeExprId,
        c_sym: &str,
        target: StructTarget,
    ) -> OlangResult<()> {
        let arity = self.count_syntactic_arrow_arity(ty_id);
        let sym_const = self.add_str(c_sym);
        self.cur()?
            .emit(Instr::ResolveExternal { sym_const, arity });
        let slot = self.cur()?.alloc_local(Some(&name));
        self.cur()?.emit(Instr::StoreLocal(slot));
        self.cur()?
            .bind_in_scope(name.clone(), slot, VarFlavor::Direct);
        self.export_struct_bindings(&[(name, slot)], target)
    }

    /// Counts syntactic `->` parameters on a surface [`TypeExprId`] for `external` arity inference.
    ///
    /// # Arguments
    /// * `ty_id` - Surface [`TypeExprId`].
    ///
    /// # Returns
    /// Arrow parameter count (`0` for non-function values).
    fn count_syntactic_arrow_arity(&self, mut ty_id: TypeExprId) -> u16 {
        let mut arity: u16 = 0;
        while let Some(next_id) = self
            .arena
            .get(ty_id)
            .ok()
            .and_then(|node| match &node.kind {
                TypeExpr::Arrow { codomain, .. } | TypeExpr::ModArrow { body: codomain, .. } => {
                    arity = arity.saturating_add(1);
                    Some(*codomain)
                }
                TypeExpr::Poly { body, .. } | TypeExpr::Alias { ty: body, .. } => Some(*body),
                TypeExpr::Any
                | TypeExpr::Var(_)
                | TypeExpr::Tuple(_)
                | TypeExpr::Constr { .. }
                | TypeExpr::Object { .. }
                | TypeExpr::ClassPath { .. }
                | TypeExpr::PolyVariant { .. }
                | TypeExpr::Package(_)
                | TypeExpr::Extension { .. } => None,
            })
        {
            ty_id = next_id;
        }
        arity
    }

    /// Compiles multi-dimensional `Bigarray` `.{i, j, ...}` and custom `.%()`/`.%[]`/`.%{}` indexing.
    ///
    /// # Arguments
    /// * `expr_id` - Enclosing [`ExprId`] for `typed.resolved_index_ops` lookup.
    /// * `base` - Container [`ExprId`].
    /// * `indices` - Index [`ExprId`] slice.
    /// * `assign` - Optional assigned RHS [`ExprId`].
    /// * `pos` - Syntactic [`TailPos`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on operand lowering failure.
    pub(crate) fn compile_resolved_or_builtin_index(
        &mut self,
        expr_id: ExprId,
        base: ExprId,
        indices: &[ExprId],
        assign: Option<ExprId>,
        pos: TailPos,
    ) -> OlangResult<()> {
        if let Some(resolved) = self.typed.resolved_index_ops.get(&expr_id).cloned() {
            if let Some(mp_str) = &resolved.module_path {
                let mut segs = mp_str.split('.');
                let first = segs.next().unwrap_or(mp_str.as_str());
                self.emit_load_var(first)?;
                for seg in segs {
                    let fidx = self.add_str(seg);
                    self.cur()?.emit(Instr::GetField(fidx));
                }
                let op_idx = self.add_str(&resolved.operator_name);
                self.cur()?.emit(Instr::GetField(op_idx));
            } else {
                self.emit_load_var(&resolved.operator_name)?;
            }
            self.compile_expr_pos(base, TailPos::NonTail)?;
            let mpath = resolved.module_path.as_deref();
            let idx_arg_count = self.emit_resolved_index_args(mpath, resolved.arity, indices)?;
            let mut total_args = 1_u16.saturating_add(idx_arg_count);
            if let Some(rhs) = assign {
                self.compile_expr_pos(rhs, TailPos::NonTail)?;
                total_args = total_args.saturating_add(1);
            }
            let call_op = if pos == TailPos::Tail {
                Instr::TailCall(total_args)
            } else {
                Instr::Call(total_args)
            };
            self.cur()?.emit(call_op);
            return Ok(());
        }
        self.compile_expr_pos(base, TailPos::NonTail)?;
        for &idx_e in indices {
            self.compile_expr_pos(idx_e, TailPos::NonTail)?;
        }
        if let Some(rhs) = assign {
            self.compile_expr_pos(rhs, TailPos::NonTail)?;
            self.cur()?.emit(Instr::ArraySet);
        } else {
            self.cur()?.emit(Instr::ArrayGet);
        }
        Ok(())
    }

    /// Emits index arguments for a [`olang_sema::types::ResolvedIndexOp`] call and returns pushed argument count.
    ///
    /// # Arguments
    /// * `mod_path` - Optional qualifying module path (`"Bigarray.Array2"`, `"Bigarray.Genarray"`, ...).
    /// * `arity` - [`IndexOpArity`] (`Single` vs `MultiIndex`).
    /// * `indices` - Index [`ExprId`] slice.
    ///
    /// # Returns
    /// Number of runtime arguments pushed for the index portion (`1..=3`).
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn emit_resolved_index_args(
        &mut self,
        mod_path: Option<&str>,
        arity: IndexOpArity,
        indices: &[ExprId],
    ) -> OlangResult<u16> {
        if matches!(
            mod_path,
            Some("Bigarray.Array1" | "Bigarray.Array2" | "Bigarray.Array3")
        ) {
            for &ie in indices {
                self.compile_expr_pos(ie, TailPos::NonTail)?;
            }
            return Ok(u16::try_from(indices.len()).unwrap_or(1));
        }
        if let (IndexOpArity::Single, [only]) = (arity, indices) {
            self.compile_expr_pos(*only, TailPos::NonTail)?;
        } else {
            for &ie in indices {
                self.compile_expr_pos(ie, TailPos::NonTail)?;
            }
            let n = u16::try_from(indices.len()).unwrap_or(0);
            self.cur()?.emit(Instr::MakeArray(n));
        }
        Ok(1)
    }

    /// Records the exported member names of `module type S = sig ... end` for runtime [`Instr::SealModule`].
    ///
    /// # Arguments
    /// * `name` - Declared module-type name.
    /// * `sig_ty` - Optional manifest [`ModTypeId`].
    pub(crate) fn record_mod_type_decl(&mut self, name: &str, sig_ty: Option<ModTypeId>) {
        if let Some(mt) = sig_ty
            && let Some(keys) = self.collect_mod_type_exports(mt)
        {
            self.mod_type_exports.insert(name.to_owned(), keys);
        }
    }

    /// Emits [`Instr::SealModule`] if `mod_ty` statically enumerates a closed signature export list.
    ///
    /// # Arguments
    /// * `mod_ty` - constraining [`ModTypeId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if the active function stack is empty.
    pub(crate) fn maybe_emit_seal_module(&mut self, mod_ty: ModTypeId) -> OlangResult<()> {
        let Some(keys) = self.collect_mod_type_exports(mod_ty) else {
            return Ok(());
        };
        for k in &keys {
            let k_c = self.add_str(k);
            self.cur()?.emit(Instr::Const(k_c));
        }
        let n = u16::try_from(keys.len()).unwrap_or(u16::MAX);
        self.cur()?.emit(Instr::SealModule(n));
        Ok(())
    }

    /// Extracts exported runtime member names from `mod_ty` when statically known (`sig ... end` or local `S`).
    ///
    /// # Arguments
    /// * `mod_ty` - Surface [`ModTypeId`].
    ///
    /// # Returns
    /// `Some(keys)` for structure signatures, `None` for functors or opaque external module types.
    fn collect_mod_type_exports(&self, mod_ty: ModTypeId) -> Option<Vec<String>> {
        let node = self.arena.get(mod_ty).ok()?;
        match &node.kind {
            ModType::Sig(items) => {
                let mut out = Vec::new();
                for &sid in items {
                    self.collect_sig_item_exports(sid, &mut out)?;
                }
                Some(out)
            }
            ModType::With { base, .. } => self.collect_mod_type_exports(*base),
            ModType::Path(q) if q.module_path.is_none() => {
                let key = match &q.name {
                    olang_syntax::ast::ModTypeName::Upper(u) => u.as_str(),
                    olang_syntax::ast::ModTypeName::Lower(l) => l.as_str(),
                };
                self.mod_type_exports.get(key).cloned()
            }
            ModType::Path(_)
            | ModType::Functor { .. }
            | ModType::ModuleTypeOf(_)
            | ModType::Alias(_)
            | ModType::Extension { .. } => None,
        }
    }

    /// Appends exported value, module, exception, and class identifiers from `sig_item_id` into `out`.
    ///
    /// # Arguments
    /// * `sig_item_id` - Surface signature item handle.
    /// * `out` - Exported identifier collector.
    ///
    /// # Returns
    /// `Some(())` if `sig_item_id` is statically enumerable, `None` on opaque `include`.
    fn collect_sig_item_exports(
        &self,
        sig_item_id: olang_types::compiler::SigItemId,
        out: &mut Vec<String>,
    ) -> Option<()> {
        let node = self.arena.get(sig_item_id).ok()?;
        match &node.kind {
            SigItem::Value { name, .. } => out.push(value_name_key(name)),
            SigItem::External(ext) => out.push(value_name_key(&ext.name)),
            SigItem::Exception(ed) => out.push(ed.name.as_str().to_owned()),
            SigItem::TypeExt(te) => {
                for c in &te.constructors {
                    out.push(c.name.as_str().to_owned());
                }
            }
            SigItem::Module { name: Some(u), .. } => out.push(u.as_str().to_owned()),
            SigItem::RecModule(recs) => {
                for (u, _) in recs {
                    out.push(u.as_str().to_owned());
                }
            }
            SigItem::Class(cdecls) => {
                for cd in cdecls {
                    out.push(cd.name.as_str().to_owned());
                }
            }
            SigItem::Include(sub_mt) => {
                let sub = self.collect_mod_type_exports(*sub_mt)?;
                out.extend(sub);
            }
            SigItem::Module { name: None, .. }
            | SigItem::Type { .. }
            | SigItem::ModuleType { .. }
            | SigItem::Open { .. }
            | SigItem::ClassType(_)
            | SigItem::FloatingAttr(_)
            | SigItem::Extension { .. } => {}
        }
        Some(())
    }

    /// Compiles a mutually recursive `class c1 = ... and c2 = ...` declaration group.
    ///
    /// Binds `"cls#<name>"` (running `initializer`s for `new <name>`) and `"inh#<name>"`
    /// (preserving `"__init#*"` entries for `inherit <name>`) via recursive cells.
    ///
    /// # Arguments
    /// * `decls` - Slice of [`ClassDecl`]s.
    /// * `target` - Enclosing [`StructTarget`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    pub(crate) fn compile_class_group(
        &mut self,
        decls: &[ClassDecl],
        target: StructTarget,
    ) -> OlangResult<()> {
        let contents_idx = self.add_str("contents");
        let unit_c = self.add_const(BcConst::Unit);
        let mut cells = Vec::with_capacity(decls.len());
        for cd in decls {
            let cls_key = format!("cls#{}", cd.name.as_str());
            let inh_key = format!("inh#{}", cd.name.as_str());
            let cls_cell = self.alloc_rec_placeholder_cell(&cls_key, contents_idx, unit_c)?;
            let inh_cell = self.alloc_rec_placeholder_cell(&inh_key, contents_idx, unit_c)?;
            let is_zero_arg = !cd
                .term_params
                .iter()
                .any(|p| !matches!(p, FuncParam::NewType(_)));
            if is_zero_arg {
                self.zero_arg_classes.insert(cls_key.clone());
            }
            cells.push((cd, cls_key, cls_cell, inh_key, inh_cell, is_zero_arg));
        }

        let mut exported = Vec::with_capacity(cells.len().saturating_mul(2));
        for (cd, cls_key, cls_cell, inh_key, inh_cell, is_zero_arg) in cells {
            self.set_span(cd.span);
            let inh_res = self.populate_class_builder_cell(
                cd,
                &inh_key,
                inh_cell,
                is_zero_arg,
                false,
                contents_idx,
            );
            let inh_slot = inh_res?;
            let cls_res = self.populate_class_builder_cell(
                cd,
                &cls_key,
                cls_cell,
                is_zero_arg,
                true,
                contents_idx,
            );
            let cls_slot = cls_res?;
            exported.push((inh_key, inh_slot));
            exported.push((cls_key, cls_slot));
        }
        self.export_struct_bindings(&exported, target)
    }

    /// Allocates an empty `{ contents = () }` recursive cell and binds `key` as [`VarFlavor::RecCell`].
    ///
    /// # Arguments
    /// * `key` - Internal symbol key.
    /// * `contents_idx` - Constant index of `"contents"`.
    /// * `unit_c` - Constant index of `Unit`.
    ///
    /// # Returns
    /// Allocated cell local slot.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if the active function stack is empty.
    fn alloc_rec_placeholder_cell(
        &mut self,
        key: &str,
        contents_idx: u32,
        unit_c: u32,
    ) -> OlangResult<u16> {
        let cell = self.cur()?.alloc_local(None);
        self.cur()?.emit(Instr::Const(contents_idx));
        self.cur()?.emit(Instr::Const(unit_c));
        self.cur()?.emit(Instr::MakeRecord(1));
        self.cur()?.emit(Instr::StoreLocal(cell));
        self.cur()?
            .bind_in_scope(key.to_owned(), cell, VarFlavor::RecCell);
        Ok(cell)
    }

    /// Compiles one class builder closure (`run_inits == true` for `new`, `false` for `inherit`) into `cell_slot`.
    ///
    /// # Arguments
    /// * `cd` - Surface [`ClassDecl`].
    /// * `key` - Binding key (`"cls#<name>"` or `"inh#<name>"`).
    /// * `cell_slot` - Recursive `{ contents }` slot.
    /// * `is_zero_arg` - Whether `cd` takes zero runtime constructor parameters.
    /// * `run_inits` - Whether to emit [`Instr::InstantiateClass`] on the built object.
    /// * `contents_idx` - Constant index of `"contents"`.
    ///
    /// # Returns
    /// Direct local slot holding the finalized builder closure.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn populate_class_builder_cell(
        &mut self,
        cd: &ClassDecl,
        key: &str,
        cell_slot: u16,
        is_zero_arg: bool,
        run_inits: bool,
        contents_idx: u32,
    ) -> OlangResult<u16> {
        self.cur()?.emit(Instr::LoadLocal(cell_slot));
        let line = self.cur()?.current_line;
        if is_zero_arg {
            let fid = self.begin_function(key, 1, line);
            let _ = self.cur()?.alloc_local(None);
            self.compile_class_expr(cd.body, run_inits)?;
            self.cur()?.emit(Instr::Return);
            let (_, caps) = self.end_function();
            self.emit_closure_creation(fid, &caps)?;
        } else {
            self.compile_class_fun_chain(key, &cd.term_params, cd.body, run_inits)?;
        }
        self.cur()?.emit(Instr::SetField(contents_idx));
        self.cur()?.emit(Instr::Pop);
        self.cur()?.emit(Instr::LoadLocal(cell_slot));
        self.cur()?.emit(Instr::GetField(contents_idx));
        let val_slot = self.cur()?.alloc_local(None);
        self.cur()?.emit(Instr::StoreLocal(val_slot));
        self.cur()?
            .bind_in_scope(key.to_owned(), val_slot, VarFlavor::Direct);
        Ok(val_slot)
    }

    /// Compiles curried `term_params` wrapping a [`ClassExprId`] builder.
    ///
    /// # Arguments
    /// * `label` - Builder function name.
    /// * `params` - Constructor [`FuncParam`] slice.
    /// * `body_ce` - Target [`ClassExprId`].
    /// * `run_inits` - Whether the innermost object runs [`Instr::InstantiateClass`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_class_fun_chain(
        &mut self,
        label: &str,
        params: &[FuncParam],
        body_ce: ClassExprId,
        run_inits: bool,
    ) -> OlangResult<()> {
        let non_type_params: Vec<&FuncParam> = params
            .iter()
            .filter(|p| !matches!(p, FuncParam::NewType(_)))
            .collect();
        let Some((&first, rest)) = non_type_params.split_first() else {
            return self.compile_class_expr(body_ce, run_inits);
        };
        let line = self.cur()?.current_line;
        let fid = self.begin_function(label, 1, line);
        let arg_slot = self.cur()?.alloc_local(None);
        self.bind_single_func_param(first, arg_slot)?;
        let owned_rest: Vec<FuncParam> = rest.iter().map(|&p| p.clone()).collect();
        self.compile_class_fun_chain(label, &owned_rest, body_ce, run_inits)?;
        self.cur()?.emit(Instr::Return);
        let (_, caps) = self.end_function();
        self.emit_closure_creation(fid, &caps)
    }

    /// Compiles a [`ClassExprId`], leaving either an initialized object (`run_inits == true`),
    /// an un-initialized parent object (`run_inits == false`), or a curried class builder closure on the stack.
    ///
    /// # Arguments
    /// * `ce_id` - Surface [`ClassExprId`].
    /// * `run_inits` - Whether [`ClassExpr::Structure`] runs [`Instr::InstantiateClass`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_class_expr(&mut self, ce_id: ClassExprId, run_inits: bool) -> OlangResult<()> {
        let node = self.arena.get(ce_id)?;
        self.set_span(node.span);
        match &node.kind {
            ClassExpr::Structure(obj_body) => self.compile_object_body(obj_body, run_inits),
            ClassExpr::Path { path, .. } => self.emit_load_class_path(path, run_inits),
            ClassExpr::Fun { param, body } => self.compile_class_fun_chain(
                "<class_fun>",
                std::slice::from_ref(param),
                *body,
                run_inits,
            ),
            ClassExpr::Apply { class_expr, args } => {
                self.compile_class_expr(*class_expr, run_inits)?;
                for arg in args {
                    self.compile_expr_pos(arg.expr, TailPos::NonTail)?;
                }
                let n = u16::try_from(args.len()).unwrap_or(1);
                self.cur()?.emit(Instr::Call(n));
                Ok(())
            }
            ClassExpr::Let {
                rec_flag,
                bindings,
                body,
            } => {
                self.cur()?.scopes.push(BTreeMap::new());
                let _ = self.compile_let_group(*rec_flag, bindings)?;
                self.compile_class_expr(*body, run_inits)?;
                let _ = self.cur()?.scopes.pop();
                Ok(())
            }
            ClassExpr::Constraint { class_expr, .. } => {
                self.compile_class_expr(*class_expr, run_inits)
            }
            ClassExpr::Extension { name, .. } => Err(bc_err(
                &self.source_file,
                format!("uninterpreted class extension '[%{}]'", name.as_str()),
            )),
        }
    }

    /// Loads a class reference `c` or `M.c` (auto-invoking 0-arg class thunks when referenced directly!).
    ///
    /// # Arguments
    /// * `path` - Qualified class identifier.
    /// * `run_inits` - `true` for `new c` (`"cls#"`), `false` for `inherit c` (`"inh#"`).
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    pub(crate) fn emit_load_class_path(
        &mut self,
        path: &QualIdent<LowerIdent>,
        run_inits: bool,
    ) -> OlangResult<()> {
        let prefix = if run_inits { "cls#" } else { "inh#" };
        let key = format!("{prefix}{}", path.name.as_str());
        let cls_lookup_key = format!("cls#{}", path.name.as_str());
        let is_zero_arg = if path.module_path.is_none() {
            self.zero_arg_classes.contains(&cls_lookup_key)
                || self.class_path_is_zero_arg_in_sema(path)
        } else {
            self.class_path_is_zero_arg_in_sema(path)
        };
        if let Some(mp) = &path.module_path {
            self.compile_mod_path(mp)?;
            let fidx = self.add_str(&key);
            self.cur()?.emit(Instr::GetField(fidx));
        } else {
            self.emit_load_var(&key)?;
        }
        if is_zero_arg {
            let uc = self.add_const(BcConst::Unit);
            self.cur()?.emit(Instr::Const(uc));
            self.cur()?.emit(Instr::Call(1));
        }
        Ok(())
    }

    /// Resolves `mp` to its static [`olang_sema::types::ModuleSigBody`] across in-unit submodules and external units.
    ///
    /// # Arguments
    /// * `mp` - Structured [`olang_syntax::ast::ModPath`].
    ///
    /// # Returns
    /// `Some(&ModuleSigBody)` when `mp` statically resolves to a structure signature.
    fn resolve_mod_path_sig_body(
        &self,
        mp: &olang_syntax::ast::ModPath,
    ) -> Option<&olang_sema::types::ModuleSigBody> {
        let sid_opt = match mp {
            olang_syntax::ast::ModPath::Ident(u) => self
                .typed
                .sig_body
                .modules
                .get(u.as_str())
                .map(|e| e.sig_id)
                .or_else(|| self.typed.external_modules.get(u.as_str()).copied()),
            olang_syntax::ast::ModPath::Dot(base, sub) => self
                .resolve_mod_path_sig_body(base)
                .and_then(|b| b.modules.get(sub.as_str()))
                .map(|e| e.sig_id),
            olang_syntax::ast::ModPath::Apply(_, _) => None,
        };
        sid_opt
            .and_then(|sid| self.typed.arena.get_sig(sid).ok())
            .and_then(super::structure_sig_body)
    }

    /// Checks via `typed` whether `new path` has an object type directly (0 term params) rather than an arrow type.
    ///
    /// # Arguments
    /// * `path` - Qualified class path.
    ///
    /// # Returns
    /// `true` if `path` is a 0-argument class in `typed.sig_body`, nested submodules, or external modules.
    fn class_path_is_zero_arg_in_sema(&self, path: &QualIdent<LowerIdent>) -> bool {
        let cname = path.name.as_str();
        let cinfo_opt = path.module_path.as_ref().map_or_else(
            || self.typed.sig_body.classes.get(cname),
            |mp| {
                self.resolve_mod_path_sig_body(mp)
                    .and_then(|sbody| sbody.classes.get(cname))
            },
        );
        cinfo_opt.is_some_and(|cinfo| {
            let head = self.typed.arena.peel_head_type(cinfo.constructor_ty);
            !matches!(
                self.typed.arena.get(head),
                Ok(Ty::Arrow { .. } | Ty::ModArrow { .. })
            )
        })
    }

    /// Compiles an `object (self) ... end` body for `ImmediateObject` (`run_inits == true`) or `ClassExpr::Structure`.
    ///
    /// Allocates a mutable `"__self"` cell so methods, `inherit ... as super`, `val mutable`, and
    /// `initializer` all share the exact final object value and `fields` [`crate::vm::HeapId`].
    ///
    /// # Arguments
    /// * `obj_body` - Surface [`ObjectBody`].
    /// * `run_inits` - Whether to emit [`Instr::InstantiateClass`] upon finishing field/method attachment.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    pub(crate) fn compile_object_body(
        &mut self,
        obj_body: &ObjectBody,
        run_inits: bool,
    ) -> OlangResult<()> {
        self.cur()?.scopes.push(BTreeMap::new());
        let contents_idx = self.add_str("contents");
        let class_id = self.fresh_class_id();
        self.cur()?.emit(Instr::Const(contents_idx));
        self.cur()?.emit(Instr::MakeObject(class_id));
        self.cur()?.emit(Instr::MakeRecord(1));
        let self_cell = self.cur()?.alloc_local(Some("__self"));
        self.cur()?.emit(Instr::StoreLocal(self_cell));
        self.cur()?
            .bind_in_scope(String::from("__self"), self_cell, VarFlavor::RecCell);
        let self_pat_name = obj_body
            .self_pat
            .and_then(|p| self.pattern_single_var_name(p));
        if let Some(sname) = &self_pat_name {
            self.cur()?
                .bind_in_scope(sname.clone(), self_cell, VarFlavor::RecCell);
        }

        let mut scope_meta = ActiveObjScope {
            owner_fn_depth: self.fn_stack.len(),
            self_pat_name,
            inst_vars: BTreeSet::new(),
            has_inherit: false,
            super_aliases: BTreeSet::new(),
        };
        collect_object_field_metadata(&obj_body.fields, &mut scope_meta);
        self.obj_stack.push(scope_meta);

        for field in &obj_body.fields {
            self.compile_class_field(field, self_cell, contents_idx)?;
        }

        let _ = self.obj_stack.pop();
        let _ = self.cur()?.scopes.pop();
        self.cur()?.emit(Instr::LoadLocal(self_cell));
        self.cur()?.emit(Instr::GetField(contents_idx));
        if run_inits {
            self.cur()?.emit(Instr::InstantiateClass);
        }
        Ok(())
    }

    /// Compiles a single [`ClassField`] (`inherit`, `val`, `method`, `initializer`) into `self_cell`.
    ///
    /// # Arguments
    /// * `field` - Surface [`ClassField`].
    /// * `self_cell` - Local slot holding `{ contents = self_obj }`.
    /// * `contents_idx` - Constant index of `"contents"`.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_class_field(
        &mut self,
        field: &ClassField,
        self_cell: u16,
        contents_idx: u32,
    ) -> OlangResult<()> {
        match field {
            ClassField::Attributed { field: inner, .. } => {
                self.compile_class_field(inner, self_cell, contents_idx)
            }
            ClassField::Inherit {
                class_expr, alias, ..
            } => {
                self.compile_class_expr(*class_expr, false)?;
                let parent_slot = self.cur()?.alloc_local(None);
                self.cur()?.emit(Instr::StoreLocal(parent_slot));
                if let Some(super_id) = alias {
                    self.cur()?.emit(Instr::LoadLocal(self_cell));
                    self.cur()?.emit(Instr::GetField(contents_idx));
                    self.cur()?.emit(Instr::LoadLocal(parent_slot));
                    self.cur()?.emit(Instr::MakeSuperView);
                    let s_slot = self.cur()?.alloc_local(Some(super_id.as_str()));
                    self.cur()?.emit(Instr::StoreLocal(s_slot));
                    self.cur()?.bind_in_scope(
                        super_id.as_str().to_owned(),
                        s_slot,
                        VarFlavor::Direct,
                    );
                }
                self.cur()?.emit(Instr::LoadLocal(self_cell));
                self.cur()?.emit(Instr::LoadLocal(self_cell));
                self.cur()?.emit(Instr::GetField(contents_idx));
                self.cur()?.emit(Instr::LoadLocal(parent_slot));
                self.cur()?.emit(Instr::MergeParentObject);
                self.cur()?.emit(Instr::SetField(contents_idx));
                self.cur()?.emit(Instr::Pop);
                Ok(())
            }
            ClassField::Val {
                name,
                init: Some(init_e),
                ..
            } => {
                self.cur()?.emit(Instr::LoadLocal(self_cell));
                self.cur()?.emit(Instr::GetField(contents_idx));
                self.compile_expr_pos(*init_e, TailPos::NonTail)?;
                let fidx = self.add_str(name.as_str());
                self.cur()?.emit(Instr::SetObjField(fidx));
                self.cur()?.emit(Instr::Pop);
                Ok(())
            }
            ClassField::Method {
                name,
                params,
                body: Some(mbody),
                ..
            } => self.attach_object_method(
                self_cell,
                contents_idx,
                name.as_str(),
                params,
                *mbody,
                false,
            ),
            ClassField::Initializer(init_e) => {
                self.attach_object_method(self_cell, contents_idx, "__init#", &[], *init_e, true)
            }
            ClassField::Val { init: None, .. }
            | ClassField::Method { body: None, .. }
            | ClassField::Constraint(_, _)
            | ClassField::FloatingAttr(_) => Ok(()),
            ClassField::Extension { name, .. } => Err(bc_err(
                &self.source_file,
                format!(
                    "uninterpreted class field extension '[%%{}]'",
                    name.as_str()
                ),
            )),
        }
    }

    /// Compiles a method or `initializer` closure with `"__self"` as parameter `0` and attaches it via [`Instr::SetObjMethod`].
    ///
    /// # Arguments
    /// * `self_cell` - Local slot holding `{ contents = self_obj }`.
    /// * `contents_idx` - Constant index of `"contents"`.
    /// * `method_name` - Method name (`"__init#"` for initializers).
    /// * `params` - Explicit method [`FuncParam`]s.
    /// * `mbody` - Method body [`ExprId`].
    /// * `force_unit` - `true` for `initializer` closures returning `()`.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn attach_object_method(
        &mut self,
        self_cell: u16,
        contents_idx: u32,
        method_name: &str,
        params: &[FuncParam],
        mbody: ExprId,
        force_unit: bool,
    ) -> OlangResult<()> {
        let non_type_params: Vec<&FuncParam> = params
            .iter()
            .filter(|p| !matches!(p, FuncParam::NewType(_)))
            .collect();
        let arity = u16::try_from(non_type_params.len())
            .unwrap_or(0)
            .saturating_add(1);
        let line = self.cur()?.current_line;
        let fid = self.begin_function(method_name, arity, line);
        let self_param_slot = self.cur()?.alloc_local(Some("self"));
        self.cur()?
            .bind_in_scope(String::from("__self"), self_param_slot, VarFlavor::Direct);
        if let Some(sname) = self.obj_stack.last().and_then(|o| o.self_pat_name.clone()) {
            self.cur()?
                .bind_in_scope(sname, self_param_slot, VarFlavor::Direct);
        }
        let mut pslots = Vec::with_capacity(non_type_params.len());
        for &p in &non_type_params {
            let s = self.cur()?.alloc_local(None);
            pslots.push((p, s));
        }
        for (p, s) in pslots {
            self.bind_single_func_param(p, s)?;
        }
        if force_unit {
            self.compile_expr_pos(mbody, TailPos::NonTail)?;
            self.cur()?.emit(Instr::Pop);
            let uc = self.add_const(BcConst::Unit);
            self.cur()?.emit(Instr::Const(uc));
        } else {
            self.compile_expr_pos(mbody, TailPos::Tail)?;
        }
        self.cur()?.emit(Instr::Return);
        let (_, caps) = self.end_function();

        self.cur()?.emit(Instr::LoadLocal(self_cell));
        self.cur()?.emit(Instr::LoadLocal(self_cell));
        self.cur()?.emit(Instr::GetField(contents_idx));
        self.emit_closure_creation(fid, &caps)?;
        let m_c = self.add_str(method_name);
        self.cur()?.emit(Instr::SetObjMethod(m_c));
        self.cur()?.emit(Instr::SetField(contents_idx));
        self.cur()?.emit(Instr::Pop);
        Ok(())
    }

    /// Compiles `recv#method` or `recv#method a1 ... aN` (dispatching `super#method` via [`Instr::SuperSendMethod`]).
    ///
    /// # Arguments
    /// * `recv` - Receiver [`ExprId`].
    /// * `method_name` - Target method name.
    /// * `args` - Explicit call arguments (empty for 0-arg method send).
    /// * `pos` - Syntactic [`TailPos`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    pub(crate) fn compile_method_send(
        &mut self,
        recv: ExprId,
        method_name: &str,
        args: &[CallArg],
        pos: TailPos,
    ) -> OlangResult<()> {
        let super_alias = self.arena.get(recv).ok().and_then(|n| {
            if let Expr::Ident(qid) = &n.kind
                && qid.module_path.is_none()
            {
                let vname = value_name_key(&qid.name);
                if self
                    .obj_stack
                    .last()
                    .is_some_and(|o| o.super_aliases.contains(&vname))
                {
                    return Some(vname);
                }
            }
            None
        });
        let method_const = self.add_str(method_name);
        let arg_count = u16::try_from(args.len()).unwrap_or(0);
        if let Some(sname) = super_alias {
            self.emit_load_var_raw("__self")?;
            self.emit_load_var_raw(&sname)?;
            for a in args {
                self.compile_expr_pos(a.expr, TailPos::NonTail)?;
            }
            self.cur()?.emit(Instr::SuperSendMethod {
                method_const,
                arg_count,
            });
            return Ok(());
        }
        self.compile_expr_pos(recv, TailPos::NonTail)?;
        for a in args {
            self.compile_expr_pos(a.expr, TailPos::NonTail)?;
        }
        let op = if pos == TailPos::Tail {
            Instr::TailCallMethod {
                method_const,
                arg_count,
            }
        } else {
            Instr::SendMethod {
                method_const,
                arg_count,
            }
        };
        self.cur()?.emit(op);
        Ok(())
    }

    /// Compiles `inst_var <- value` inside an object/class method.
    ///
    /// # Arguments
    /// * `name` - Instance variable name.
    /// * `value` - New value [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    pub(crate) fn compile_set_inst_var(&mut self, name: &str, value: ExprId) -> OlangResult<()> {
        self.emit_load_var_raw("__self")?;
        self.compile_expr_pos(value, TailPos::NonTail)?;
        let fidx = self.add_str(name);
        self.cur()?.emit(Instr::SetObjField(fidx));
        Ok(())
    }

    /// Compiles `{< f1 = e1; ... >}` functional object shallow copy via [`Instr::CloneObject`].
    ///
    /// # Arguments
    /// * `updates` - `(field_name, value_expr)` slice.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    pub(crate) fn compile_clone_object(
        &mut self,
        updates: &[(LowerIdent, ExprId)],
    ) -> OlangResult<()> {
        self.emit_load_var_raw("__self")?;
        for (fname, val_e) in updates {
            let f_c = self.add_str(fname.as_str());
            self.cur()?.emit(Instr::Const(f_c));
            self.compile_expr_pos(*val_e, TailPos::NonTail)?;
        }
        let n = u16::try_from(updates.len()).unwrap_or(0);
        self.cur()?.emit(Instr::CloneObject(n));
        Ok(())
    }

    /// Binds a single runtime [`FuncParam`] stored in `arg_slot`.
    ///
    /// # Arguments
    /// * `param` - Surface [`FuncParam`].
    /// * `arg_slot` - Incoming argument slot.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn bind_single_func_param(&mut self, param: &FuncParam, arg_slot: u16) -> OlangResult<()> {
        match param {
            FuncParam::Val {
                label: ParamLabel::Optional(_),
                default: Some(def_e),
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
                self.compile_expr_pos(*def_e, TailPos::NonTail)?;
                let done_pc = self.cur()?.next_pc();
                self.cur()?.patch_jump(jmp_done, done_pc);
                let _ = self.bind_irrefutable_or_checked_pat(*pat)?;
            }
            FuncParam::Val { pat, .. } => {
                if let Some(vname) = self.pattern_single_var_name(*pat) {
                    self.cur()?
                        .bind_in_scope(vname, arg_slot, VarFlavor::Direct);
                } else {
                    self.cur()?.emit(Instr::LoadLocal(arg_slot));
                    let _ = self.bind_irrefutable_or_checked_pat(*pat)?;
                }
            }
            FuncParam::Module { name: Some(u), .. } => {
                self.cur()?
                    .bind_in_scope(u.as_str().to_owned(), arg_slot, VarFlavor::Direct);
            }
            FuncParam::Module { name: None, .. } | FuncParam::NewType(_) => {}
        }
        Ok(())
    }
}

/// Scans `fields` to populate static `inst_vars`, `has_inherit`, and `super_aliases` on `meta`.
///
/// # Arguments
/// * `fields` - Object/class field slice.
/// * `meta` - Output [`ActiveObjScope`].
fn collect_object_field_metadata(fields: &[ClassField], meta: &mut ActiveObjScope) {
    let _ = ConstructorArgs::Tuple;
    for f in fields {
        match f {
            ClassField::Attributed { field: inner, .. } => {
                collect_object_field_metadata(std::slice::from_ref(inner), meta);
            }
            ClassField::Val { name, .. } => {
                meta.inst_vars.insert(name.as_str().to_owned());
            }
            ClassField::Inherit { alias, .. } => {
                meta.has_inherit = true;
                if let Some(s) = alias {
                    meta.super_aliases.insert(s.as_str().to_owned());
                }
            }
            ClassField::Method { .. }
            | ClassField::Initializer(_)
            | ClassField::Constraint(_, _)
            | ClassField::FloatingAttr(_)
            | ClassField::Extension { .. } => {}
        }
    }
}
