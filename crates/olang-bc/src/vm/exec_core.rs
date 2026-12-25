// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Core stack, local, global, capture, record, variant, array, object, closure, and call dispatch.

use std::collections::BTreeMap;

use olang_error::OlangResult;

use crate::bytecode::{Instr, bc_err};

use super::{
    HandlerEntry, HeapCell, LazyState, Vm, VmValue,
    exec_arith_and_cmp::{const_to_value, eval_unary_op},
    pattern_and_builtins::vm_err,
};

impl Vm {
    /// Dispatches a single fetched [`Instr`].
    ///
    /// # Arguments
    /// * `unit_idx` - Active frame's unit index.
    /// * `func_id` - Active frame's function index.
    /// * `instr` - Fetched instruction.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on VM invariant violation.
    pub(super) fn dispatch_instr(
        &mut self,
        unit_idx: usize,
        func_id: usize,
        instr: Instr,
    ) -> OlangResult<()> {
        match instr {
            Instr::Const(idx) => self.exec_const(unit_idx, idx)?,
            Instr::Pop => {
                let _ = self.pop_val()?;
            }
            Instr::Dup => self.exec_dup()?,
            Instr::LoadLocal(slot) => self.exec_load_local(slot)?,
            Instr::StoreLocal(slot) => self.exec_store_local(slot)?,
            Instr::LoadCapture(idx) => self.exec_load_capture(idx)?,
            Instr::LoadGlobal(c_idx) => self.exec_load_global(unit_idx, c_idx)?,
            Instr::StoreGlobal(c_idx) => self.exec_store_global(unit_idx, c_idx)?,
            Instr::MakeClosure {
                func_id: child_fid,
                capture_count,
            } => self.exec_make_closure(unit_idx, child_fid, capture_count)?,
            Instr::Call(arg_count) => self.exec_call(arg_count)?,
            Instr::Return => self.exec_return()?,
            Instr::Jump(target_pc) => self.exec_jump(target_pc),
            Instr::JumpIfFalse(target_pc) => self.exec_jump_if_false(target_pc)?,
            Instr::UnaryOp(uop) => {
                let v = self.pop_val()?;
                self.state.stack.push(eval_unary_op(uop, &v)?);
            }
            Instr::BinaryOp(bop) => {
                let rhs = self.pop_val()?;
                let lhs = self.pop_val()?;
                self.exec_binary_op(bop, &lhs, &rhs)?;
            }
            Instr::MakeTuple(n) => {
                let items = self.pop_n_ordered(usize::from(n))?;
                self.state.stack.push(VmValue::Tuple(items));
            }
            Instr::MakeVariantNullary(c_idx) => self.exec_make_variant_nullary(unit_idx, c_idx)?,
            Instr::MakeVariantUnary(c_idx) => self.exec_make_variant_unary(unit_idx, c_idx)?,
            Instr::MakeRecord(n) => self.exec_make_record(n)?,
            Instr::UpdateRecord(n) => self.exec_update_record(n)?,
            Instr::GetField(c_idx) => self.exec_get_field(unit_idx, c_idx)?,
            Instr::SetField(c_idx) => self.exec_set_field(unit_idx, c_idx)?,
            Instr::MakeArray(n) => self.exec_make_array(n)?,
            Instr::ArrayGet => self.exec_array_get()?,
            Instr::ArraySet => self.exec_array_set()?,
            Instr::MakeModule(_)
            | Instr::OpenModule
            | Instr::MakeLazy
            | Instr::ForceLazy
            | Instr::TryMatch { .. }
            | Instr::PushTrap(_)
            | Instr::PopTrap
            | Instr::Raise
            | Instr::HandleEffects
            | Instr::PerformEffect => {
                self.dispatch_control_or_effect_instr(unit_idx, func_id, instr)?;
            }
            Instr::TailCall(_)
            | Instr::TailCallMethod { .. }
            | Instr::SendMethod { .. }
            | Instr::SuperSendMethod { .. }
            | Instr::MakeObject(_)
            | Instr::MergeParentObject
            | Instr::MakeSuperView
            | Instr::SetObjMethod(_)
            | Instr::GetObjField(_)
            | Instr::SetObjField(_)
            | Instr::LoadObjFieldOrGlobal(_)
            | Instr::CloneObject(_)
            | Instr::InstantiateClass
            | Instr::AllocExtCtor(_)
            | Instr::LoadExtCtor(_)
            | Instr::LoadExtCtorFromModule(_)
            | Instr::LoadScopedExtCtor(_)
            | Instr::MakeExtVariantNullary
            | Instr::MakeExtVariantUnary
            | Instr::MergeModules
            | Instr::SealModule(_)
            | Instr::LoadScopedGlobal(_)
            | Instr::ResolveExternal { .. } => {
                self.dispatch_phase4b_instr(unit_idx, instr)?;
            }
        }
        Ok(())
    }

    /// Dispatches module, `Lazy`, pattern-match, exception-trap, and effect opcodes (`24..=34`).
    ///
    /// # Arguments
    /// * `unit_idx` - Active frame's unit index.
    /// * `func_id` - Active frame's function index.
    /// * `instr` - Fetched instruction.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on VM invariant violation.
    fn dispatch_control_or_effect_instr(
        &mut self,
        unit_idx: usize,
        func_id: usize,
        instr: Instr,
    ) -> OlangResult<()> {
        if let Instr::MakeModule(n) = instr {
            let entries = self.pop_name_value_map(usize::from(n))?;
            self.state.stack.push(VmValue::Module(entries));
        } else if matches!(instr, Instr::OpenModule) {
            self.exec_open_module(unit_idx)?;
        } else if matches!(instr, Instr::MakeLazy) {
            let thunk = self.pop_val()?;
            let hid = self.alloc_heap(HeapCell::Lazy(LazyState::Unevaluated(thunk)));
            self.state.stack.push(VmValue::Lazy(hid));
        } else if matches!(instr, Instr::ForceLazy) {
            self.exec_force_lazy()?;
        } else if let Instr::TryMatch { pat_idx, fail_pc } = instr {
            self.exec_try_match(unit_idx, func_id, pat_idx, fail_pc)?;
        } else if let Instr::PushTrap(handler_pc) = instr {
            self.exec_push_trap(handler_pc);
        } else if matches!(instr, Instr::PopTrap) {
            self.exec_pop_trap();
        } else if matches!(instr, Instr::Raise) {
            let exn = self.pop_val()?;
            self.raise_exception(exn)?;
        } else if matches!(instr, Instr::HandleEffects) {
            self.exec_handle_effects()?;
        } else {
            let eff = self.pop_val()?;
            self.perform_effect(eff, None)?;
        }
        Ok(())
    }

    /// Dispatches Phase 4B tail-call and object/class opcodes (`35..=47`), delegating `48..=57`.
    ///
    /// # Arguments
    /// * `unit_idx` - Active frame's unit index.
    /// * `instr` - Fetched Phase 4B [`Instr`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on stack/type invariant violation.
    fn dispatch_phase4b_instr(&mut self, unit_idx: usize, instr: Instr) -> OlangResult<()> {
        if let Instr::TailCall(arg_count) = instr {
            self.exec_tail_call(arg_count)?;
        } else if let Instr::TailCallMethod {
            method_const,
            arg_count,
        } = instr
        {
            self.exec_send_method(unit_idx, method_const, arg_count, true)?;
        } else if let Instr::SendMethod {
            method_const,
            arg_count,
        } = instr
        {
            self.exec_send_method(unit_idx, method_const, arg_count, false)?;
        } else if let Instr::SuperSendMethod {
            method_const,
            arg_count,
        } = instr
        {
            self.exec_super_send_method(unit_idx, method_const, arg_count)?;
        } else if let Instr::MakeObject(class_id) = instr {
            let fields = self.alloc_heap(HeapCell::Record(BTreeMap::new()));
            let oid = self.fresh_object_id();
            self.state.stack.push(VmValue::Object {
                class_id,
                oid,
                fields,
                methods: BTreeMap::new(),
            });
        } else if matches!(instr, Instr::MergeParentObject) {
            self.exec_merge_parent_object()?;
        } else if matches!(instr, Instr::MakeSuperView) {
            self.exec_make_super_view()?;
        } else if let Instr::SetObjMethod(c_idx) = instr {
            self.exec_set_obj_method(unit_idx, c_idx)?;
        } else if let Instr::GetObjField(c_idx) = instr {
            self.exec_get_obj_field(unit_idx, c_idx)?;
        } else if let Instr::SetObjField(c_idx) = instr {
            self.exec_set_obj_field(unit_idx, c_idx)?;
        } else if let Instr::LoadObjFieldOrGlobal(c_idx) = instr {
            self.exec_load_obj_field_or_global(unit_idx, c_idx)?;
        } else if let Instr::CloneObject(n) = instr {
            self.exec_clone_object(n)?;
        } else if matches!(instr, Instr::InstantiateClass) {
            self.exec_instantiate_class()?;
        } else {
            self.dispatch_phase4b_ext_or_mod_instr(unit_idx, instr)?;
        }
        Ok(())
    }

    /// Dispatches Phase 4B extensible-constructor, module-sealing/merging, and FFI opcodes (`48..=57`).
    ///
    /// # Arguments
    /// * `unit_idx` - Active frame's unit index.
    /// * `instr` - Fetched Phase 4B [`Instr`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on stack/type invariant violation.
    fn dispatch_phase4b_ext_or_mod_instr(
        &mut self,
        unit_idx: usize,
        instr: Instr,
    ) -> OlangResult<()> {
        if let Instr::AllocExtCtor(c_idx) = instr {
            let tag = self.const_str(unit_idx, c_idx)?;
            let id = self.fresh_ext_ctor_id();
            self.state.stack.push(VmValue::ExtCtor { tag, id });
        } else if let Instr::LoadExtCtor(c_idx) = instr {
            self.exec_load_ext_ctor(unit_idx, c_idx)?;
        } else if let Instr::LoadExtCtorFromModule(c_idx) = instr {
            self.exec_load_ext_ctor_from_module(unit_idx, c_idx)?;
        } else if let Instr::LoadScopedExtCtor(c_idx) = instr {
            self.exec_load_scoped_ext_ctor(unit_idx, c_idx)?;
        } else if matches!(instr, Instr::MakeExtVariantNullary) {
            self.exec_make_ext_variant(false)?;
        } else if matches!(instr, Instr::MakeExtVariantUnary) {
            self.exec_make_ext_variant(true)?;
        } else if let Instr::SealModule(keep_count) = instr {
            self.exec_seal_module(keep_count)?;
        } else if let Instr::LoadScopedGlobal(c_idx) = instr {
            self.exec_load_scoped_global(unit_idx, c_idx)?;
        } else if let Instr::ResolveExternal { sym_const, arity } = instr {
            self.exec_resolve_external(unit_idx, sym_const, arity)?;
        } else {
            self.exec_merge_modules()?;
        }
        Ok(())
    }

    /// Executes [`Instr::MakeClosure`], capturing `capture_count` values from the stack.
    ///
    /// # Arguments
    /// * `unit_idx` - Active unit index.
    /// * `child_fid` - Function index.
    /// * `capture_count` - Number of upvalues.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on stack underflow.
    fn exec_make_closure(
        &mut self,
        unit_idx: usize,
        child_fid: u32,
        capture_count: u16,
    ) -> OlangResult<()> {
        let captures = self.pop_n_ordered(usize::from(capture_count))?;
        self.state.stack.push(VmValue::Closure {
            unit_idx,
            func_id: child_fid,
            captures,
            applied_args: Vec::new(),
        });
        Ok(())
    }

    /// Executes [`Instr::Call`], popping `arg_count` arguments and applying the callee.
    ///
    /// # Arguments
    /// * `arg_count` - Number of arguments supplied at the call site.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on stack underflow or non-callable target.
    fn exec_call(&mut self, arg_count: u16) -> OlangResult<()> {
        let call_args = self.pop_n_ordered(usize::from(arg_count))?;
        let callee = self.pop_val()?;
        self.apply_callable(callee, call_args)
    }

    /// Executes [`Instr::Jump`], updating the active frame's program counter to `target_pc`.
    ///
    /// # Arguments
    /// * `target_pc` - Destination instruction index.
    fn exec_jump(&mut self, target_pc: u32) {
        let _ = self
            .state
            .frames
            .last_mut()
            .map(|f| f.pc = usize::try_from(target_pc).unwrap_or(0));
    }

    /// Executes [`Instr::MakeVariantNullary`].
    ///
    /// # Arguments
    /// * `unit_idx` - Active unit index.
    /// * `c_idx` - Constant-pool tag index.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if `c_idx` is not a string constant.
    fn exec_make_variant_nullary(&mut self, unit_idx: usize, c_idx: u32) -> OlangResult<()> {
        let tag = self.const_str(unit_idx, c_idx)?;
        self.state
            .stack
            .push(VmValue::Variant { tag, payload: None });
        Ok(())
    }

    /// Executes [`Instr::MakeRecord`], allocating a mutable heap record with `n` fields.
    ///
    /// # Arguments
    /// * `n` - Field `(name, value)` pair count.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on stack underflow or non-string field keys.
    fn exec_make_record(&mut self, n: u16) -> OlangResult<()> {
        let fields = self.pop_name_value_map(usize::from(n))?;
        let hid = self.alloc_heap(HeapCell::Record(fields));
        self.state.stack.push(VmValue::Record(hid));
        Ok(())
    }

    /// Executes [`Instr::MakeArray`], allocating a mutable heap array with `n` elements.
    ///
    /// # Arguments
    /// * `n` - Element count.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on stack underflow.
    fn exec_make_array(&mut self, n: u16) -> OlangResult<()> {
        let elems = self.pop_n_ordered(usize::from(n))?;
        let hid = self.alloc_heap(HeapCell::Array(elems));
        self.state.stack.push(VmValue::Array(hid));
        Ok(())
    }

    /// Executes [`Instr::JumpIfFalse`].
    ///
    /// # Arguments
    /// * `target_pc` - Branch PC when top of stack is `Bool(false)`.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on stack underflow.
    fn exec_jump_if_false(&mut self, target_pc: u32) -> OlangResult<()> {
        if self.pop_val()? == VmValue::Bool(false) {
            let _ = self
                .state
                .frames
                .last_mut()
                .map(|f| f.pc = usize::try_from(target_pc).unwrap_or(0));
        }
        Ok(())
    }

    /// Executes [`Instr::MakeVariantUnary`].
    ///
    /// # Arguments
    /// * `unit_idx` - Active unit index.
    /// * `c_idx` - Constructor name constant index.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on stack underflow or invalid constant.
    fn exec_make_variant_unary(&mut self, unit_idx: usize, c_idx: u32) -> OlangResult<()> {
        let tag = self.const_str(unit_idx, c_idx)?;
        let payload = self.pop_val()?;
        self.state.stack.push(VmValue::Variant {
            tag,
            payload: Some(Box::new(payload)),
        });
        Ok(())
    }

    /// Executes [`Instr::PushTrap`], installing an exception handler frame.
    ///
    /// # Arguments
    /// * `handler_pc` - Handler PC in active frame.
    fn exec_push_trap(&mut self, handler_pc: u32) {
        self.state.handlers.push(HandlerEntry::Exception {
            frame_depth: self.state.frames.len(),
            stack_depth: self.state.stack.len(),
            handler_pc: usize::try_from(handler_pc).unwrap_or(0),
        });
    }

    /// Executes [`Instr::Const`], pushing `units[unit_idx].constants[idx]`.
    ///
    /// # Arguments
    /// * `unit_idx` - Active unit index.
    /// * `idx` - Constant pool index.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if `idx` is out of bounds.
    fn exec_const(&mut self, unit_idx: usize, idx: u32) -> OlangResult<()> {
        let ci = usize::try_from(idx).unwrap_or(usize::MAX);
        let c = self
            .units
            .get(unit_idx)
            .and_then(|u| u.constants.get(ci))
            .ok_or("constant index out of bounds")
            .map_err(vm_err)?;
        self.state.stack.push(const_to_value(c));
        Ok(())
    }

    /// Executes [`Instr::Dup`], duplicating the top operand stack entry.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on empty stack.
    fn exec_dup(&mut self) -> OlangResult<()> {
        let v = self
            .state
            .stack
            .last()
            .cloned()
            .ok_or("Dup on empty stack")
            .map_err(vm_err)?;
        self.state.stack.push(v);
        Ok(())
    }

    /// Executes [`Instr::LoadCapture`], pushing `frame.captures[idx]`.
    ///
    /// # Arguments
    /// * `idx` - Capture slot index.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if `idx` is out of bounds.
    fn exec_load_capture(&mut self, idx: u16) -> OlangResult<()> {
        let ci = usize::from(idx);
        let val = self
            .state
            .frames
            .last()
            .and_then(|f| f.captures.get(ci))
            .cloned()
            .ok_or("capture index out of bounds")
            .map_err(vm_err)?;
        self.state.stack.push(val);
        Ok(())
    }

    /// Pushes `frame.locals[slot]` onto the operand stack.
    ///
    /// # Arguments
    /// * `slot` - Local slot index.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if `slot` is uninitialized.
    fn exec_load_local(&mut self, slot: u16) -> OlangResult<()> {
        let si = usize::from(slot);
        let val = self
            .state
            .frames
            .last()
            .and_then(|f| f.locals.get(si))
            .cloned()
            .ok_or("uninitialized local slot")
            .map_err(vm_err)?;
        self.state.stack.push(val);
        Ok(())
    }

    /// Pops top of stack into `frame.locals[slot]`.
    ///
    /// # Arguments
    /// * `slot` - Local slot index.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on stack underflow.
    fn exec_store_local(&mut self, slot: u16) -> OlangResult<()> {
        let val = self.pop_val()?;
        let si = usize::from(slot);
        let _ = self.state.frames.last_mut().map(|frame| {
            if frame.locals.len() <= si {
                frame.locals.resize(si.saturating_add(1), VmValue::Unit);
            }
            let _ = frame.locals.get_mut(si).map(|dst| *dst = val);
        });
        Ok(())
    }

    /// Loads a global binding from unit globals or `shared_globals`.
    ///
    /// # Arguments
    /// * `unit_idx` - Active unit index.
    /// * `c_idx` - String constant index.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if unbound.
    pub(super) fn exec_load_global(&mut self, unit_idx: usize, c_idx: u32) -> OlangResult<()> {
        let name = self.const_str(unit_idx, c_idx)?;
        let val = self
            .state
            .unit_globals
            .get(unit_idx)
            .and_then(|ug| ug.get(&name))
            .or_else(|| self.state.shared_globals.get(&name))
            .cloned()
            .ok_or("unbound global")
            .map_err(vm_err)?;
        self.state.stack.push(val);
        Ok(())
    }

    /// Stores top of stack into unit globals (and `shared_globals` when REPL mirror is enabled).
    ///
    /// # Arguments
    /// * `unit_idx` - Active unit index.
    /// * `c_idx` - String constant index.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on stack underflow.
    fn exec_store_global(&mut self, unit_idx: usize, c_idx: u32) -> OlangResult<()> {
        let name = self.const_str(unit_idx, c_idx)?;
        let val = self.pop_val()?;
        let _ = self
            .state
            .unit_globals
            .get_mut(unit_idx)
            .map(|ug| ug.insert(name.clone(), val.clone()));
        if self.mirror_globals_to_shared {
            self.state.shared_globals.insert(name, val);
        }
        Ok(())
    }

    /// Executes [`Instr::UpdateRecord`], cloning a base record and applying `n` field updates.
    ///
    /// # Arguments
    /// * `n` - Field update count.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if base is not a valid record.
    fn exec_update_record(&mut self, n: u16) -> OlangResult<()> {
        let updates = self.pop_name_value_map(usize::from(n))?;
        let base_val = self.pop_val()?;
        let VmValue::Record(base_id) = base_val else {
            return Err(bc_err("olangrun", "UpdateRecord expected Record"));
        };
        let mut merged = self
            .heap_record(base_id)
            .cloned()
            .ok_or("dangling record HeapId")
            .map_err(vm_err)?;
        merged.extend(updates);
        let hid = self.alloc_heap(HeapCell::Record(merged));
        self.state.stack.push(VmValue::Record(hid));
        Ok(())
    }

    /// Executes [`Instr::GetField`] on a record or module value.
    ///
    /// # Arguments
    /// * `unit_idx` - Active unit index.
    /// * `c_idx` - Field name constant index.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if the field is missing.
    fn exec_get_field(&mut self, unit_idx: usize, c_idx: u32) -> OlangResult<()> {
        let fname = self.const_str(unit_idx, c_idx)?;
        let base = self.pop_val()?;
        let found = match base {
            VmValue::Record(hid) => self.heap_record(hid).and_then(|m| m.get(&fname).cloned()),
            VmValue::Object { fields, .. } => self
                .heap_record(fields)
                .and_then(|m| m.get(&fname).cloned()),
            VmValue::Module(m) => m.get(&fname).cloned(),
            VmValue::Unit
            | VmValue::Bool(_)
            | VmValue::Int(_)
            | VmValue::Int32(_)
            | VmValue::Int64(_)
            | VmValue::Nativeint(_)
            | VmValue::Float(_)
            | VmValue::Char(_)
            | VmValue::String(_)
            | VmValue::Tuple(_)
            | VmValue::Variant { .. }
            | VmValue::ExtCtor { .. }
            | VmValue::ExtVariant { .. }
            | VmValue::Array(_)
            | VmValue::Bytes(_)
            | VmValue::Lazy(_)
            | VmValue::Continuation(_)
            | VmValue::ShallowCont(_)
            | VmValue::Closure { .. }
            | VmValue::Builtin { .. }
            | VmValue::PrintfAccum { .. } => None,
        };
        let val = found.ok_or("missing field").map_err(vm_err)?;
        self.state.stack.push(val);
        Ok(())
    }

    /// Executes [`Instr::SetField`] on a mutable record cell.
    ///
    /// # Arguments
    /// * `unit_idx` - Active unit index.
    /// * `c_idx` - Field name constant index.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if target is not a record.
    fn exec_set_field(&mut self, unit_idx: usize, c_idx: u32) -> OlangResult<()> {
        let fname = self.const_str(unit_idx, c_idx)?;
        let new_val = self.pop_val()?;
        let base = self.pop_val()?;
        let VmValue::Record(hid) = base else {
            return Err(bc_err("olangrun", "SetField expected Record"));
        };
        let _ = self.heap_record_mut(hid).map(|m| m.insert(fname, new_val));
        self.state.stack.push(VmValue::Unit);
        Ok(())
    }

    /// Executes [`Instr::OpenModule`], merging module bindings into `unit_globals` (and `shared_globals` in REPL mode).
    ///
    /// # Arguments
    /// * `unit_idx` - Active unit index.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on stack underflow.
    fn exec_open_module(&mut self, unit_idx: usize) -> OlangResult<()> {
        if let VmValue::Module(entries) = self.pop_val()? {
            let _ = self.state.unit_globals.get_mut(unit_idx).map(|ug| {
                for (k, v) in &entries {
                    ug.insert(k.clone(), v.clone());
                }
            });
            if self.mirror_globals_to_shared {
                self.state.shared_globals.extend(entries);
            }
        }
        Ok(())
    }

    /// Executes [`Instr::PopTrap`], removing the innermost exception trap handler.
    fn exec_pop_trap(&mut self) {
        let pos_opt = self
            .state
            .handlers
            .iter()
            .rposition(|h| matches!(h, HandlerEntry::Exception { .. }));
        let _ = pos_opt.map(|pos| self.state.handlers.remove(pos));
    }

    /// Pops `n` values preserving push order (`[first_pushed, ..., last_pushed]`).
    ///
    /// # Arguments
    /// * `n` - Count of items to pop.
    ///
    /// # Returns
    /// Ordered `Vec<VmValue>`.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::BytecodeExecution`] on stack underflow.
    pub(super) fn pop_n_ordered(&mut self, n: usize) -> OlangResult<Vec<VmValue>> {
        let len = self.state.stack.len();
        let start = len
            .checked_sub(n)
            .ok_or("operand stack underflow")
            .map_err(vm_err)?;
        Ok(self.state.stack.drain(start..).collect())
    }

    /// Pops `pair_count` `(String, VmValue)` pairs from the operand stack into a [`BTreeMap`].
    ///
    /// # Arguments
    /// * `pair_count` - Number of `(key, val)` pairs.
    ///
    /// # Returns
    /// Populated [`BTreeMap`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::BytecodeExecution`] on stack underflow or non-string keys.
    fn pop_name_value_map(&mut self, pair_count: usize) -> OlangResult<BTreeMap<String, VmValue>> {
        let mut pairs = Vec::with_capacity(pair_count);
        for _ in 0..pair_count {
            let val = self.pop_val()?;
            let VmValue::String(k) = self.pop_val()? else {
                return Err(bc_err("olangrun", "expected string field/module key"));
            };
            pairs.push((k, val));
        }
        pairs.reverse();
        Ok(pairs.into_iter().collect())
    }

    /// Executes [`Instr::Return`], processing all [`super::PostReturnHook`]s on the completed frame.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on stack/hook errors.
    fn exec_return(&mut self) -> OlangResult<()> {
        let ret_val = self.pop_val()?;
        let (stack_base, post_return) = self
            .state
            .frames
            .pop()
            .map_or((0, Vec::new()), |f| (f.stack_base, f.post_return));
        self.state.stack.truncate(stack_base);
        self.process_post_return_hooks(ret_val, &post_return)
    }

    /// Executes [`Instr::TailCall`], reusing the top [`super::CallFrame`] in `O(1)` stack space when eligible.
    ///
    /// # Arguments
    /// * `arg_count` - Number of call arguments on top of the stack.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on stack underflow or non-callable target.
    fn exec_tail_call(&mut self, arg_count: u16) -> OlangResult<()> {
        let call_args = self.pop_n_ordered(usize::from(arg_count))?;
        let callee = self.pop_val()?;
        self.apply_tail_callable(callee, call_args)
    }

    /// Applies `callee` to `call_args` in tail position, reusing the active [`super::CallFrame`] in-place whenever safe.
    ///
    /// # Arguments
    /// * `callee` - Callable [`VmValue`].
    /// * `call_args` - Ordered arguments.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on non-callable value or runtime fault.
    fn apply_tail_callable(&mut self, callee: VmValue, call_args: Vec<VmValue>) -> OlangResult<()> {
        let cur_depth = self.state.frames.len();
        let has_local_trap = self.state.handlers.iter().any(|h| {
            matches!(
                h,
                HandlerEntry::Exception { frame_depth, .. } if *frame_depth >= cur_depth
            )
        });
        if has_local_trap {
            return self.apply_callable(callee, call_args);
        }
        let hooks_empty = self
            .state
            .frames
            .last()
            .is_some_and(|f| f.post_return.is_empty());
        if hooks_empty
            && let VmValue::Closure {
                unit_idx,
                func_id,
                captures,
                mut applied_args,
            } = callee.clone()
        {
            let fi = usize::try_from(func_id).unwrap_or(usize::MAX);
            if let Some((arity, fname)) = self
                .units
                .get(unit_idx)
                .and_then(|u| u.functions.get(fi))
                .map(|f| (usize::from(f.arity), f.name.clone()))
                && !self.traced_functions.contains(&fname)
                && applied_args.len().saturating_add(call_args.len()) == arity
            {
                applied_args.extend(call_args);
                let mut sb_opt = None;
                let _ = self.state.frames.last_mut().map(|top| {
                    sb_opt = Some(top.stack_base);
                    top.unit_idx = unit_idx;
                    top.func_id = func_id;
                    top.pc = 0;
                    top.locals = applied_args;
                    top.captures = captures;
                });
                let _ = sb_opt.map(|sb| self.state.stack.truncate(sb));
                return Ok(());
            }
        }
        let (stack_base, post_return) = self
            .state
            .frames
            .pop()
            .map_or((0, Vec::new()), |f| (f.stack_base, f.post_return));
        self.state.stack.truncate(stack_base);
        self.apply_callable_with_hooks(callee, call_args, post_return)
    }

    /// Dispatches [`Instr::SendMethod`] or [`Instr::TailCallMethod`] on an object receiver.
    ///
    /// # Arguments
    /// * `unit_idx` - Active unit index.
    /// * `method_const` - Method name constant index.
    /// * `arg_count` - Number of explicit arguments following `obj` on the stack.
    /// * `is_tail` - `true` for [`Instr::TailCallMethod`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if receiver is not an object or method is missing.
    fn exec_send_method(
        &mut self,
        unit_idx: usize,
        method_const: u32,
        arg_count: u16,
        is_tail: bool,
    ) -> OlangResult<()> {
        let mname = self.const_str(unit_idx, method_const)?;
        let extra_args = self.pop_n_ordered(usize::from(arg_count))?;
        let obj = self.pop_val()?;
        let VmValue::Object { methods, .. } = &obj else {
            return Err(bc_err("olangrun", "SendMethod expected Object"));
        };
        let m_clos = methods
            .get(&mname)
            .cloned()
            .ok_or("unknown object method")
            .map_err(vm_err)?;
        let mut full_args = Vec::with_capacity(extra_args.len().saturating_add(1));
        full_args.push(obj);
        full_args.extend(extra_args);
        if is_tail {
            self.apply_tail_callable(m_clos, full_args)
        } else {
            self.apply_callable(m_clos, full_args)
        }
    }

    /// Dispatches [`Instr::SuperSendMethod`] looking up the method in `super_view` while passing `self_obj` as `self`.
    ///
    /// # Arguments
    /// * `unit_idx` - Active unit index.
    /// * `method_const` - Method name constant index.
    /// * `arg_count` - Number of explicit arguments.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on missing method or non-object operands.
    fn exec_super_send_method(
        &mut self,
        unit_idx: usize,
        method_const: u32,
        arg_count: u16,
    ) -> OlangResult<()> {
        let mname = self.const_str(unit_idx, method_const)?;
        let extra_args = self.pop_n_ordered(usize::from(arg_count))?;
        let super_view = self.pop_val()?;
        let self_obj = self.pop_val()?;
        let VmValue::Object { methods, .. } = &super_view else {
            return Err(bc_err("olangrun", "SuperSendMethod expected super Object"));
        };
        let m_clos = methods
            .get(&mname)
            .cloned()
            .ok_or("unknown super method")
            .map_err(vm_err)?;
        let mut full_args = Vec::with_capacity(extra_args.len().saturating_add(1));
        full_args.push(self_obj);
        full_args.extend(extra_args);
        self.apply_callable(m_clos, full_args)
    }

    /// Executes [`Instr::MergeParentObject`], copying `parent`'s instance fields and methods into `self_obj`.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if top two stack entries are not objects.
    fn exec_merge_parent_object(&mut self) -> OlangResult<()> {
        let parent = self.pop_val()?;
        let child = self.pop_val()?;
        let (
            VmValue::Object {
                fields: p_fields,
                methods: p_methods,
                ..
            },
            VmValue::Object {
                class_id,
                oid,
                fields: c_fields,
                mut methods,
            },
        ) = (parent, child)
        else {
            return Err(bc_err("olangrun", "MergeParentObject expected two Objects"));
        };
        let pf = self.heap_record(p_fields).cloned().unwrap_or_default();
        let _ = self.heap_record_mut(c_fields).map(|cf| cf.extend(pf));
        let mut init_seq = methods.keys().filter(|k| k.starts_with("__init#")).count();
        for (mk, mv) in p_methods {
            if mk.starts_with("__init#") {
                methods.insert(format!("__init#{init_seq:04}"), mv);
                init_seq = init_seq.saturating_add(1);
            } else {
                methods.insert(mk, mv);
            }
        }
        self.state.stack.push(VmValue::Object {
            class_id,
            oid,
            fields: c_fields,
            methods,
        });
        Ok(())
    }

    /// Executes [`Instr::MakeSuperView`], building a parent-method view sharing `self_obj`'s `fields` [`super::HeapId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if stack operands are not objects.
    fn exec_make_super_view(&mut self) -> OlangResult<()> {
        let parent = self.pop_val()?;
        let self_obj = self.pop_val()?;
        let (
            VmValue::Object {
                class_id: p_cid,
                methods: p_methods,
                ..
            },
            VmValue::Object {
                oid,
                fields: s_fields,
                ..
            },
        ) = (parent, &self_obj)
        else {
            return Err(bc_err("olangrun", "MakeSuperView expected two Objects"));
        };
        let clean_methods: BTreeMap<String, VmValue> = p_methods
            .into_iter()
            .filter(|(k, _)| !k.starts_with("__init#"))
            .collect();
        self.state.stack.push(VmValue::Object {
            class_id: p_cid,
            oid: *oid,
            fields: *s_fields,
            methods: clean_methods,
        });
        Ok(())
    }

    /// Executes [`Instr::SetObjMethod`], attaching `(method_name, closure)` onto an object and pushing it back.
    ///
    /// # Arguments
    /// * `unit_idx` - Active unit index.
    /// * `c_idx` - Method name constant index.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if target is not an object.
    fn exec_set_obj_method(&mut self, unit_idx: usize, c_idx: u32) -> OlangResult<()> {
        let mut mname = self.const_str(unit_idx, c_idx)?;
        let clos = self.pop_val()?;
        let obj = self.pop_val()?;
        let VmValue::Object {
            class_id,
            oid,
            fields,
            mut methods,
        } = obj
        else {
            return Err(bc_err("olangrun", "SetObjMethod expected Object"));
        };
        if mname == "__init#" {
            let seq = methods.keys().filter(|k| k.starts_with("__init#")).count();
            mname = format!("__init#{seq:04}");
        }
        methods.insert(mname, clos);
        self.state.stack.push(VmValue::Object {
            class_id,
            oid,
            fields,
            methods,
        });
        Ok(())
    }

    /// Executes [`Instr::GetObjField`], reading an instance variable from an object's `fields` cell.
    ///
    /// # Arguments
    /// * `unit_idx` - Active unit index.
    /// * `c_idx` - Field name constant index.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if receiver is not an object or field is missing.
    fn exec_get_obj_field(&mut self, unit_idx: usize, c_idx: u32) -> OlangResult<()> {
        let fname = self.const_str(unit_idx, c_idx)?;
        let obj = self.pop_val()?;
        let VmValue::Object { fields, .. } = obj else {
            return Err(bc_err("olangrun", "GetObjField expected Object"));
        };
        let val = self
            .heap_record(fields)
            .and_then(|m| m.get(&fname).cloned())
            .ok_or("missing object instance variable")
            .map_err(vm_err)?;
        self.state.stack.push(val);
        Ok(())
    }

    /// Executes [`Instr::SetObjField`], mutating an instance variable in an object's `fields` cell and pushing `Unit`.
    ///
    /// # Arguments
    /// * `unit_idx` - Active unit index.
    /// * `c_idx` - Field name constant index.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if receiver is not an object.
    fn exec_set_obj_field(&mut self, unit_idx: usize, c_idx: u32) -> OlangResult<()> {
        let fname = self.const_str(unit_idx, c_idx)?;
        let new_val = self.pop_val()?;
        let obj = self.pop_val()?;
        let VmValue::Object { fields, .. } = obj else {
            return Err(bc_err("olangrun", "SetObjField expected Object"));
        };
        let _ = self
            .heap_record_mut(fields)
            .map(|m| m.insert(fname, new_val));
        self.state.stack.push(VmValue::Unit);
        Ok(())
    }

    /// Executes [`Instr::LoadObjFieldOrGlobal`]: pops `self_obj`, pushes `self_obj.fields[name]` if present, else global `name`.
    ///
    /// # Arguments
    /// * `unit_idx` - Active unit index.
    /// * `c_idx` - Variable name constant index.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if neither an instance field nor a global exists.
    fn exec_load_obj_field_or_global(&mut self, unit_idx: usize, c_idx: u32) -> OlangResult<()> {
        let name = self.const_str(unit_idx, c_idx)?;
        let obj = self.pop_val()?;
        if let VmValue::Object { fields, .. } = obj
            && let Some(v) = self.heap_record(fields).and_then(|m| m.get(&name).cloned())
        {
            self.state.stack.push(v);
            return Ok(());
        }
        self.exec_load_global(unit_idx, c_idx)
    }

    /// Executes [`Instr::CloneObject`] (`{< x = v; ... >}`), allocating a cloned `fields` cell and fresh `oid`.
    ///
    /// # Arguments
    /// * `n` - Number of `(field_name, new_value)` pairs on the stack.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if base value is not an object.
    fn exec_clone_object(&mut self, n: u16) -> OlangResult<()> {
        let updates = self.pop_name_value_map(usize::from(n))?;
        let obj = self.pop_val()?;
        let VmValue::Object {
            class_id,
            fields,
            methods,
            ..
        } = obj
        else {
            return Err(bc_err("olangrun", "CloneObject expected Object"));
        };
        let mut cloned_map = self.heap_record(fields).cloned().unwrap_or_default();
        cloned_map.extend(updates);
        let new_fields = self.alloc_heap(HeapCell::Record(cloned_map));
        let oid = self.fresh_object_id();
        self.state.stack.push(VmValue::Object {
            class_id,
            oid,
            fields: new_fields,
            methods,
        });
        Ok(())
    }

    /// Executes [`Instr::InstantiateClass`], running all accumulated `"__init#*"` initializer methods on the built object.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if top of stack is not an object or an initializer fails.
    fn exec_instantiate_class(&mut self) -> OlangResult<()> {
        let obj = self.pop_val()?;
        let VmValue::Object {
            class_id,
            oid,
            fields,
            methods,
        } = obj
        else {
            return Err(bc_err("olangrun", "InstantiateClass expected Object"));
        };
        let mut clean_methods = BTreeMap::new();
        let mut inits = Vec::new();
        for (k, v) in methods {
            if k.starts_with("__init#") {
                inits.push(v);
            } else {
                clean_methods.insert(k, v);
            }
        }
        let clean_obj = VmValue::Object {
            class_id,
            oid,
            fields,
            methods: clean_methods,
        };
        if inits.is_empty() {
            self.state.stack.push(clean_obj);
            Ok(())
        } else {
            self.step_object_initializers(clean_obj, &inits, Vec::new())
        }
    }
}
