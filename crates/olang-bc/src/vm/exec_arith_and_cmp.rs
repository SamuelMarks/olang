// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! 63-bit integer, boxed-int, float, string/bytes, module, callable, and comparison execution.

use std::collections::BTreeSet;
use std::fmt::Write as _;

use olang_error::{OlangError, OlangResult};
use olang_rt::compare::{FloatNanPolicy, StructuralOrdering};

use crate::{
    bytecode::{BcConst, BinaryOp, UnaryOp, bc_err},
    gc::{
        CowHeap, lossless_i64_to_f64, phys_equal_values, structural_compare, truncate_f64_to_i64,
    },
    stdlib_bc::resolve_standard_c_primitive,
};

use super::{
    CallFrame, HeapCell, PostReturnHook, Vm, VmStatus, VmValue,
    pattern_and_builtins::{
        collect_list_elements, extract_char, extract_float, extract_int, extract_str,
        make_nullary_exn, make_unary_exn, vm_err,
    },
    printf_and_format::format_ocaml_float,
};

impl Vm {
    /// Evaluates IEEE-754 structural equality (`=`) between `a` and `b`, raising on functional values.
    ///
    /// # Arguments
    /// * `a` - Left [`VmValue`].
    /// * `b` - Right [`VmValue`].
    ///
    /// # Returns
    /// `Ok(true)` if structurally equal (with `NaN = NaN -> false`), `Ok(false)` if unequal.
    ///
    /// # Errors
    /// Raises `Invalid_argument "compare: functional value"` (or returns error if uncaught) on closures.
    pub(crate) fn values_ieee_equal(&self, a: &VmValue, b: &VmValue) -> OlangResult<bool> {
        structural_compare(a, b, &self.state.heap, FloatNanPolicy::Ieee754).map_or_else(
            |_| {
                Err(bc_err(
                    "olangrun",
                    "Invalid_argument(\"compare: functional value\")",
                ))
            },
            |ord| Ok(ord == StructuralOrdering::Equal),
        )
    }

    /// Pops one value from the operand stack.
    ///
    /// # Returns
    /// Popped [`VmValue`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::BytecodeExecution`] on stack underflow.
    pub(super) fn pop_val(&mut self) -> OlangResult<VmValue> {
        self.state
            .stack
            .pop()
            .ok_or("VM operand stack underflow")
            .map_err(vm_err)
    }

    /// Reads a string entry from `units[unit_idx].constants[c_idx]`.
    ///
    /// # Arguments
    /// * `unit_idx` - Defining unit index.
    /// * `c_idx` - Constant pool index.
    ///
    /// # Returns
    /// Owned string constant.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::BytecodeExecution`] if missing or non-string.
    pub(super) fn const_str(&self, unit_idx: usize, c_idx: u32) -> OlangResult<String> {
        let idx = usize::try_from(c_idx).unwrap_or(usize::MAX);
        if let Some(BcConst::String(s)) =
            self.units.get(unit_idx).and_then(|u| u.constants.get(idx))
        {
            Ok(s.clone())
        } else {
            Err(bc_err("olangrun", "expected string constant in pool"))
        }
    }

    /// Executes [`crate::bytecode::Instr::MergeModules`], merging an included [`VmValue::Module`] into a base [`VmValue::Module`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if either operand is not a module.
    pub(super) fn exec_merge_modules(&mut self) -> OlangResult<()> {
        let inc = self.pop_val()?;
        let base = self.pop_val()?;
        let (VmValue::Module(mut m1), VmValue::Module(m2)) = (base, inc) else {
            return Err(bc_err("olangrun", "MergeModules expected two Modules"));
        };
        m1.extend(m2);
        self.state.stack.push(VmValue::Module(m1));
        Ok(())
    }

    /// Executes [`crate::bytecode::Instr::SealModule`], filtering a [`VmValue::Module`] down to `keep_count` exported signature keys.
    ///
    /// Preserves companion `"ext#<Name>"` and `"cls#<Name>"` entries whenever `<Name>` is exported.
    ///
    /// # Arguments
    /// * `keep_count` - Number of allowed string keys on top of the stack.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if target is not a module or keys are not strings.
    pub(super) fn exec_seal_module(&mut self, keep_count: u16) -> OlangResult<()> {
        let raw_keys = self.pop_n_ordered(usize::from(keep_count))?;
        let mut allowed = BTreeSet::new();
        for rk in raw_keys {
            let VmValue::String(k) = rk else {
                return Err(bc_err("olangrun", "SealModule expected string export key"));
            };
            allowed.insert(k);
        }
        let mod_val = self.pop_val()?;
        let VmValue::Module(mut m) = mod_val else {
            return Err(bc_err("olangrun", "SealModule expected Module"));
        };
        m.retain(|k, _| {
            allowed.contains(k)
                || k.strip_prefix("ext#").is_some_and(|e| allowed.contains(e))
                || k.strip_prefix("cls#").is_some_and(|c| allowed.contains(c))
        });
        self.state.stack.push(VmValue::Module(m));
        Ok(())
    }

    /// Executes [`crate::bytecode::Instr::LoadScopedGlobal`], checking a local `open`/`include` module overlay before unit/shared globals.
    ///
    /// # Arguments
    /// * `unit_idx` - Active unit index.
    /// * `c_idx` - Symbol name constant index.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if unbound.
    pub(super) fn exec_load_scoped_global(
        &mut self,
        unit_idx: usize,
        c_idx: u32,
    ) -> OlangResult<()> {
        let name = self.const_str(unit_idx, c_idx)?;
        let overlay = self.pop_val()?;
        if let VmValue::Module(m) = overlay
            && let Some(v) = m.get(&name).cloned()
        {
            self.state.stack.push(v);
            return Ok(());
        }
        self.exec_load_global(unit_idx, c_idx)
    }

    /// Executes [`crate::bytecode::Instr::ResolveExternal`], resolving C `external` primitives across `shared_globals`,
    /// `olang-rt` / `Stdlib` C primitive table, registered `ffi_callbacks`, and loaded `-dllib` libraries.
    ///
    /// # Arguments
    /// * `unit_idx` - Active unit index.
    /// * `sym_const` - C symbol name constant index.
    /// * `arity` - Declared curried parameter arity.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if `c_sym` cannot be resolved by any provider.
    pub(super) fn exec_resolve_external(
        &mut self,
        unit_idx: usize,
        sym_const: u32,
        arity: u16,
    ) -> OlangResult<()> {
        let c_sym = self.const_str(unit_idx, sym_const)?;
        if let Some(v) = self.state.shared_globals.get(&c_sym).cloned() {
            self.state.stack.push(v);
            return Ok(());
        }
        if let Some(v) = resolve_standard_c_primitive(&c_sym, arity) {
            self.state.stack.push(v);
            return Ok(());
        }
        if let Some(&(reg_arity, _)) = self.ffi_callbacks.get(&c_sym) {
            self.state.stack.push(VmValue::Builtin {
                name: format!("ffi:{c_sym}"),
                arity: if arity > 0 { arity } else { reg_arity },
                applied_args: Vec::new(),
            });
            return Ok(());
        }
        if let Some(holder) = &self.dynlib_port {
            for &handle in &self.loaded_dllibs {
                if let Ok(addr) = holder.0.lookup_symbol(handle, &c_sym) {
                    self.state.stack.push(VmValue::Builtin {
                        name: format!("dllib:{c_sym}:{addr}"),
                        arity: arity.max(1),
                        applied_args: Vec::new(),
                    });
                    return Ok(());
                }
            }
        }
        Err(bc_err(
            "olangrun",
            format!("unresolved external C primitive '{c_sym}'"),
        ))
    }

    /// Applies `callee` to `new_args` (supporting curried partial, exact, and over-application).
    ///
    /// # Arguments
    /// * `callee` - Callable [`VmValue`] (`Closure`, `Builtin`, or `PrintfAccum`).
    /// * `new_args` - Non-empty or empty argument vector.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if `callee` is non-callable or raises an error.
    pub(crate) fn apply_callable(
        &mut self,
        callee: VmValue,
        new_args: Vec<VmValue>,
    ) -> OlangResult<()> {
        self.apply_callable_with_hooks(callee, new_args, Vec::new())
    }

    /// Applies `callee` to `new_args`, chaining `inherited_hooks` onto the resulting frame or value.
    ///
    /// # Arguments
    /// * `callee` - Callable [`VmValue`].
    /// * `new_args` - Arguments to apply.
    /// * `inherited_hooks` - Post-return hooks to run once the application completes.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid callable or runtime failure.
    pub(crate) fn apply_callable_with_hooks(
        &mut self,
        callee: VmValue,
        new_args: Vec<VmValue>,
        inherited_hooks: Vec<PostReturnHook>,
    ) -> OlangResult<()> {
        match callee {
            VmValue::Closure {
                unit_idx,
                func_id,
                captures,
                applied_args,
            } => self.apply_closure_with_hooks(
                unit_idx,
                func_id,
                captures,
                applied_args,
                new_args,
                inherited_hooks,
            ),
            VmValue::Builtin {
                name,
                arity,
                mut applied_args,
            } => {
                let req = usize::from(arity);
                applied_args.extend(new_args);
                if applied_args.len() < req {
                    let partial = VmValue::Builtin {
                        name,
                        arity,
                        applied_args,
                    };
                    return self.process_post_return_hooks(partial, &inherited_hooks);
                }
                let extra: Vec<VmValue> = applied_args.get(req..).unwrap_or(&[]).to_vec();
                applied_args.truncate(req);
                let mut hooks = Vec::new();
                if !extra.is_empty() {
                    hooks.push(PostReturnHook::ApplyRemaining(extra));
                }
                hooks.extend(inherited_hooks);
                self.invoke_builtin(&name, applied_args, hooks)
            }
            VmValue::PrintfAccum {
                dest,
                remaining,
                rendered,
            } => self.advance_printf(dest, &remaining, rendered, &new_args, &inherited_hooks),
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
            | VmValue::Record(_)
            | VmValue::Array(_)
            | VmValue::Bytes(_)
            | VmValue::Lazy(_)
            | VmValue::Object { .. }
            | VmValue::Continuation(_)
            | VmValue::ShallowCont(_)
            | VmValue::Module(_) => Err(bc_err("olangrun", "attempted to call non-function value")),
        }
    }

    /// Applies a bytecode closure `(unit_idx, func_id)` with curried partial/over-application and `#trace`.
    ///
    /// # Arguments
    /// * `unit_idx` - Defining unit index.
    /// * `func_id` - Target function index.
    /// * `captures` - Captured lexical upvalues.
    /// * `applied_args` - Previously accumulated partial arguments.
    /// * `new_args` - Newly supplied arguments.
    /// * `inherited_hooks` - Inherited post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if `func_id` is out of bounds.
    fn apply_closure_with_hooks(
        &mut self,
        unit_idx: usize,
        func_id: u32,
        captures: Vec<VmValue>,
        mut applied_args: Vec<VmValue>,
        new_args: Vec<VmValue>,
        inherited_hooks: Vec<PostReturnHook>,
    ) -> OlangResult<()> {
        let fi = usize::try_from(func_id).unwrap_or(usize::MAX);
        let (arity, fname) = self
            .units
            .get(unit_idx)
            .and_then(|u| u.functions.get(fi))
            .map(|f| (usize::from(f.arity), f.name.clone()))
            .ok_or("closure targets invalid function")
            .map_err(vm_err)?;
        applied_args.extend(new_args);
        if arity > 0 && applied_args.len() < arity {
            let partial = VmValue::Closure {
                unit_idx,
                func_id,
                captures,
                applied_args,
            };
            return self.process_post_return_hooks(partial, &inherited_hooks);
        }
        let extra: Vec<VmValue> = applied_args.get(arity..).unwrap_or(&[]).to_vec();
        applied_args.truncate(arity);

        let mut hooks = Vec::new();
        if self.traced_functions.contains(&fname) {
            let args_str: Vec<String> = applied_args.iter().map(|a| self.format_value(a)).collect();
            let _ = writeln!(self.state.trace_log, "{fname} <-- {}", args_str.join(", "));
            hooks.push(PostReturnHook::TraceExit(fname));
        }
        if !extra.is_empty() {
            hooks.push(PostReturnHook::ApplyRemaining(extra));
        }
        hooks.extend(inherited_hooks);

        self.state.frames.push(CallFrame {
            unit_idx,
            func_id,
            pc: 0,
            stack_base: self.state.stack.len(),
            locals: applied_args,
            captures,
            post_return: hooks,
        });
        Ok(())
    }

    /// Evaluates a [`BinaryOp`], raising OCaml `Division_by_zero` on `/ 0` or `mod 0` and
    /// `Invalid_argument "compare: functional value"` when comparing closures or continuations.
    ///
    /// # Arguments
    /// * `bop` - Binary operator.
    /// * `lhs` - Left operand.
    /// * `rhs` - Right operand.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on type error.
    pub(super) fn exec_binary_op(
        &mut self,
        bop: BinaryOp,
        lhs: &VmValue,
        rhs: &VmValue,
    ) -> OlangResult<()> {
        if matches!(bop, BinaryOp::DivInt | BinaryOp::ModInt) && matches!(rhs, VmValue::Int(0)) {
            return self.raise_exception(make_nullary_exn("Division_by_zero"));
        }
        match eval_binary_op_checked(bop, lhs, rhs, &self.state.heap) {
            Ok(res) => {
                self.state.stack.push(res);
                Ok(())
            }
            Err(OlangError::VmFunctionalCompare { detail }) => self.raise_invalid_arg(detail),
            Err(e) => Err(e),
        }
    }

    /// Executes [`crate::bytecode::Instr::ArrayGet`] on `Array`, `String`, or `Bytes` (raising `Invalid_argument` on OOB).
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on non-indexable container.
    pub(super) fn exec_array_get(&mut self) -> OlangResult<()> {
        let VmValue::Int(raw_idx) = self.pop_val()? else {
            return Err(bc_err("olangrun", "ArrayGet expected int index"));
        };
        let container = self.pop_val()?;
        let Ok(idx) = usize::try_from(raw_idx) else {
            return self.raise_invalid_arg("index out of bounds");
        };
        if let VmValue::Array(hid) = container {
            if let Some(v) = self.heap_array(hid).and_then(|a| a.get(idx)).cloned() {
                self.state.stack.push(v);
            } else {
                self.raise_invalid_arg("index out of bounds")?;
            }
        } else if let VmValue::String(s) = container {
            if let Some(&b) = s.as_bytes().get(idx) {
                self.state.stack.push(VmValue::Char(b));
            } else {
                self.raise_invalid_arg("index out of bounds")?;
            }
        } else if let VmValue::Bytes(hid) = container {
            if let Some(b) = self.heap_bytes(hid).and_then(|bs| bs.get(idx)).copied() {
                self.state.stack.push(VmValue::Char(b));
            } else {
                self.raise_invalid_arg("index out of bounds")?;
            }
        } else {
            return Err(bc_err(
                "olangrun",
                "ArrayGet expected array, string, or bytes",
            ));
        }
        Ok(())
    }

    /// Executes [`crate::bytecode::Instr::ArraySet`] on `Array` or `Bytes` (raising `Invalid_argument` on OOB).
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on non-mutable container.
    pub(super) fn exec_array_set(&mut self) -> OlangResult<()> {
        let new_val = self.pop_val()?;
        let VmValue::Int(raw_idx) = self.pop_val()? else {
            return Err(bc_err("olangrun", "ArraySet expected int index"));
        };
        let container = self.pop_val()?;
        let Ok(idx) = usize::try_from(raw_idx) else {
            return self.raise_invalid_arg("index out of bounds");
        };
        if let VmValue::Array(hid) = container {
            if let Some(slot) = self.heap_array_mut(hid).and_then(|v| v.get_mut(idx)) {
                *slot = new_val;
                self.state.stack.push(VmValue::Unit);
                return Ok(());
            }
            self.raise_invalid_arg("index out of bounds")
        } else if let VmValue::Bytes(hid) = container {
            let VmValue::Char(ch) = new_val else {
                return Err(bc_err("olangrun", "Bytes.set expected char"));
            };
            if let Some(slot) = self.heap_bytes_mut(hid).and_then(|b| b.get_mut(idx)) {
                *slot = ch;
                self.state.stack.push(VmValue::Unit);
                return Ok(());
            }
            self.raise_invalid_arg("index out of bounds")
        } else {
            Err(bc_err("olangrun", "ArraySet expected array or bytes"))
        }
    }

    /// Invokes a first-class binary operator builtin (`+`, `/`, `=`, `compare`, ...).
    ///
    /// # Arguments
    /// * `bop` - [`BinaryOp`].
    /// * `args` - `[lhs, rhs]`.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Propagates type mismatch errors.
    pub(super) fn invoke_binary_op_builtin(
        &mut self,
        bop: BinaryOp,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        let lhs = args.first().unwrap_or(&VmValue::Unit);
        let rhs = args.get(1).unwrap_or(&VmValue::Unit);
        if matches!(bop, BinaryOp::DivInt | BinaryOp::ModInt) && matches!(rhs, VmValue::Int(0)) {
            return self.raise_exception(make_nullary_exn("Division_by_zero"));
        }
        match eval_binary_op_checked(bop, lhs, rhs, &self.state.heap) {
            Ok(v) => self.process_post_return_hooks(v, hooks),
            Err(OlangError::VmFunctionalCompare { detail }) => self.raise_invalid_arg(detail),
            Err(e) => Err(e),
        }
    }

    /// Invokes `@` (`Stdlib.(@)` list concatenation).
    ///
    /// # Arguments
    /// * `args` - `[left_list, right_list]`.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Propagates post-return hook errors.
    pub(super) fn invoke_list_append_builtin(
        &mut self,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        let mut left =
            collect_list_elements(args.first().unwrap_or(&VmValue::Unit)).unwrap_or_default();
        let right = args.get(1).cloned().unwrap_or_else(|| VmValue::Variant {
            tag: String::from("[]"),
            payload: None,
        });
        let mut acc = right;
        while let Some(elem) = left.pop() {
            acc = VmValue::Variant {
                tag: String::from("::"),
                payload: Some(Box::new(VmValue::Tuple(vec![elem, acc]))),
            };
        }
        self.process_post_return_hooks(acc, hooks)
    }

    /// Executes synchronous leaf `Stdlib` builtins (I/O, conversions, `String`, `Array`, `Bytes`, `Atomic`).
    ///
    /// # Arguments
    /// * `name` - Builtin identifier.
    /// * `args` - Exact arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arguments or bounds failure.
    pub(super) fn invoke_leaf_stdlib_builtin(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        let res = match name {
            "print_string" => {
                self.state.stdout.push_str(&extract_str(args.first())?);
                VmValue::Unit
            }
            "print_endline" => {
                self.state.stdout.push_str(&extract_str(args.first())?);
                self.state.stdout.push('\n');
                VmValue::Unit
            }
            "print_int" => {
                let n = extract_int(args.first())?;
                let _ = write!(self.state.stdout, "{n}");
                VmValue::Unit
            }
            "print_float" => {
                let f = extract_float(args.first())?;
                self.state.stdout.push_str(&format_ocaml_float(f));
                VmValue::Unit
            }
            "print_char" => {
                let ch = extract_char(args.first())?;
                self.state.stdout.push(char::from(ch));
                VmValue::Unit
            }
            "print_newline" => {
                self.state.stdout.push('\n');
                VmValue::Unit
            }
            "prerr_string" => {
                self.state.stderr.push_str(&extract_str(args.first())?);
                VmValue::Unit
            }
            "prerr_endline" => {
                self.state.stderr.push_str(&extract_str(args.first())?);
                self.state.stderr.push('\n');
                VmValue::Unit
            }
            "string_of_int" => VmValue::String(extract_int(args.first())?.to_string()),
            "int_of_string" => {
                let s = extract_str(args.first())?;
                let Ok(n) = s.trim().parse::<i64>() else {
                    return self.raise_exception(make_unary_exn(
                        "Failure",
                        VmValue::String(String::from("int_of_string")),
                    ));
                };
                VmValue::Int(n)
            }
            "int_of_string_opt" => {
                let s = extract_str(args.first())?;
                s.trim().parse::<i64>().map_or_else(
                    |_| VmValue::Variant {
                        tag: String::from("None"),
                        payload: None,
                    },
                    |n| VmValue::Variant {
                        tag: String::from("Some"),
                        payload: Some(Box::new(VmValue::Int(n))),
                    },
                )
            }
            "string_of_float" => VmValue::String(format_ocaml_float(extract_float(args.first())?)),
            "float_of_int" => {
                let n = extract_int(args.first())?;
                VmValue::Float(lossless_i64_to_f64(n))
            }
            "int_of_float" => {
                let f = extract_float(args.first())?;
                VmValue::Int(truncate_f64_to_i64(f))
            }
            "string_of_bool" => {
                let b = matches!(args.first(), Some(VmValue::Bool(true)));
                VmValue::String(b.to_string())
            }
            "int_of_char" => VmValue::Int(i64::from(extract_char(args.first())?)),
            "char_of_int" => {
                let n = extract_int(args.first())?;
                let Ok(b) = u8::try_from(n) else {
                    return self.raise_invalid_arg("Char.chr");
                };
                VmValue::Char(b)
            }
            _ => return self.invoke_ref_scalar_builtin(name, args, hooks),
        };
        self.process_post_return_hooks(res, hooks)
    }

    /// Executes `ref`, `Atomic`, and scalar utility builtins.
    ///
    /// # Arguments
    /// * `name` - Builtin identifier.
    /// * `args` - Exact arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arguments.
    fn invoke_ref_scalar_builtin(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        let res = match name {
            "not" => VmValue::Bool(args.first() == Some(&VmValue::Bool(false))),
            "succ" => VmValue::Int(extract_int(args.first())?.wrapping_add(1)),
            "pred" => VmValue::Int(extract_int(args.first())?.wrapping_sub(1)),
            "abs" => VmValue::Int(extract_int(args.first())?.wrapping_abs()),
            "min" => {
                let a = args.first().cloned().unwrap_or(VmValue::Unit);
                let b = args.get(1).cloned().unwrap_or(VmValue::Unit);
                let Ok(ord) = structural_compare(&a, &b, &self.state.heap, FloatNanPolicy::Ieee754)
                else {
                    return self.raise_invalid_arg("compare: functional value");
                };
                if matches!(ord, StructuralOrdering::Less | StructuralOrdering::Equal) {
                    a
                } else {
                    b
                }
            }
            "max" => {
                let a = args.first().cloned().unwrap_or(VmValue::Unit);
                let b = args.get(1).cloned().unwrap_or(VmValue::Unit);
                let Ok(ord) = structural_compare(&a, &b, &self.state.heap, FloatNanPolicy::Ieee754)
                else {
                    return self.raise_invalid_arg("compare: functional value");
                };
                if matches!(ord, StructuralOrdering::Greater | StructuralOrdering::Equal) {
                    a
                } else {
                    b
                }
            }
            "fst" => {
                if let Some(VmValue::Tuple(t)) = args.first() {
                    t.first().cloned().unwrap_or(VmValue::Unit)
                } else {
                    VmValue::Unit
                }
            }
            "snd" => {
                if let Some(VmValue::Tuple(t)) = args.first() {
                    t.get(1).cloned().unwrap_or(VmValue::Unit)
                } else {
                    VmValue::Unit
                }
            }
            "ignore" => VmValue::Unit,
            _ => return self.invoke_ref_and_atomic_cell_builtin(name, args, hooks),
        };
        self.process_post_return_hooks(res, hooks)
    }

    /// Executes `String`, `Array`, and `Bytes` container builtins.
    ///
    /// # Arguments
    /// * `name` - Builtin identifier.
    /// * `args` - Exact arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arguments or out-of-bounds indices.
    pub(super) fn invoke_seq_builtin(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        let res = match name {
            "String.length" => {
                VmValue::Int(i64::try_from(extract_str(args.first())?.len()).unwrap_or(0))
            }
            "String.sub" => {
                let s = extract_str(args.first())?;
                let pos = usize::try_from(extract_int(args.get(1))?).ok();
                let len = usize::try_from(extract_int(args.get(2))?).ok();
                let sub = pos
                    .and_then(|p| len.and_then(|l| p.checked_add(l).map(|e| (p, e))))
                    .and_then(|(p, e)| s.get(p..e));
                let Some(slice) = sub else {
                    return self.raise_invalid_arg("String.sub");
                };
                VmValue::String(slice.to_owned())
            }
            "String.make" => {
                let Ok(n) = usize::try_from(extract_int(args.first())?) else {
                    return self.raise_invalid_arg("String.make");
                };
                let ch = char::from(extract_char(args.get(1))?);
                VmValue::String(std::iter::repeat_n(ch, n).collect())
            }
            "String.concat" => {
                let sep = extract_str(args.first())?;
                let elems = collect_list_elements(args.get(1).unwrap_or(&VmValue::Unit))
                    .unwrap_or_default();
                let mut parts = Vec::with_capacity(elems.len());
                for e in elems {
                    parts.push(extract_str(Some(&e))?);
                }
                VmValue::String(parts.join(&sep))
            }
            "String.trim" => VmValue::String(extract_str(args.first())?.trim().to_owned()),
            "String.uppercase_ascii" => {
                VmValue::String(extract_str(args.first())?.to_ascii_uppercase())
            }
            "String.lowercase_ascii" => {
                VmValue::String(extract_str(args.first())?.to_ascii_lowercase())
            }
            _ => return self.invoke_array_bytes_builtin(name, args, hooks),
        };
        self.process_post_return_hooks(res, hooks)
    }

    /// Executes `Array` and `Bytes` container builtins.
    ///
    /// # Arguments
    /// * `name` - Builtin identifier.
    /// * `args` - Exact arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arguments or bounds failure.
    fn invoke_array_bytes_builtin(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        let res = match name {
            "Array.length" => {
                let Some(&VmValue::Array(hid)) = args.first() else {
                    return Err(bc_err("olangrun", "Array.length expected array"));
                };
                let len = self
                    .heap_array(hid)
                    .map_or(0, |v| i64::try_from(v.len()).unwrap_or(0));
                VmValue::Int(len)
            }
            "Array.make" => {
                let Ok(n) = usize::try_from(extract_int(args.first())?) else {
                    return self.raise_invalid_arg("Array.make");
                };
                let init = args.get(1).cloned().unwrap_or(VmValue::Unit);
                VmValue::Array(self.alloc_heap(HeapCell::Array(vec![init; n])))
            }
            "Array.get" => {
                self.state
                    .stack
                    .push(args.first().cloned().unwrap_or(VmValue::Unit));
                self.state
                    .stack
                    .push(args.get(1).cloned().unwrap_or(VmValue::Int(0)));
                self.exec_array_get()?;
                if self.state.status != VmStatus::Running {
                    return Ok(());
                }
                self.pop_val()?
            }
            "Array.set" => {
                self.state
                    .stack
                    .push(args.first().cloned().unwrap_or(VmValue::Unit));
                self.state
                    .stack
                    .push(args.get(1).cloned().unwrap_or(VmValue::Int(0)));
                self.state
                    .stack
                    .push(args.get(2).cloned().unwrap_or(VmValue::Unit));
                self.exec_array_set()?;
                if self.state.status != VmStatus::Running {
                    return Ok(());
                }
                self.pop_val()?
            }
            "Bytes.create" => {
                let Ok(n) = usize::try_from(extract_int(args.first())?) else {
                    return self.raise_invalid_arg("Bytes.create");
                };
                VmValue::Bytes(self.alloc_heap(HeapCell::Bytes(vec![0_u8; n])))
            }
            "Bytes.length" => {
                let Some(&VmValue::Bytes(hid)) = args.first() else {
                    return Err(bc_err("olangrun", "Bytes.length expected bytes"));
                };
                let len = self
                    .heap_bytes(hid)
                    .map_or(0, |b| i64::try_from(b.len()).unwrap_or(0));
                VmValue::Int(len)
            }
            "Bytes.to_string" => {
                let Some(&VmValue::Bytes(hid)) = args.first() else {
                    return Err(bc_err("olangrun", "Bytes.to_string expected bytes"));
                };
                let s = self
                    .heap_bytes(hid)
                    .map_or_else(String::new, |b| String::from_utf8_lossy(b).into_owned());
                VmValue::String(s)
            }
            "Bytes.of_string" => {
                let s = extract_str(args.first())?;
                VmValue::Bytes(self.alloc_heap(HeapCell::Bytes(s.into_bytes())))
            }
            _ => {
                if self.try_invoke_extra_seq_builtin(name, args, hooks)? {
                    return Ok(());
                }
                return self.invoke_extended_stdlib_builtin(name, args, hooks);
            }
        };
        self.process_post_return_hooks(res, hooks)
    }
}

/// Maps a first-class operator builtin name (`"+"`, `"mod"`, `"@"`) to [`BinaryOp`] if direct.
///
/// # Arguments
/// * `name` - Builtin operator name.
///
/// # Returns
/// `Some(BinaryOp)` for direct binary primitives.
pub(super) fn builtin_binary_op(name: &str) -> Option<BinaryOp> {
    match name {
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

/// Converts a [`BcConst`] into a runtime [`VmValue`].
///
/// # Arguments
/// * `c` - Constant pool entry.
///
/// # Returns
/// Runtime [`VmValue`].
pub(super) fn const_to_value(c: &BcConst) -> VmValue {
    match c {
        BcConst::Unit => VmValue::Unit,
        BcConst::Bool(b) => VmValue::Bool(*b),
        BcConst::Int(n) => VmValue::Int(*n),
        BcConst::Int32(n) => VmValue::Int32(*n),
        BcConst::Int64(n) => VmValue::Int64(*n),
        BcConst::Nativeint(n) => VmValue::Nativeint(*n),
        BcConst::FloatBits(bits) => VmValue::Float(f64::from_bits(*bits)),
        BcConst::Char(ch) => VmValue::Char(*ch),
        BcConst::String(s) => VmValue::String(s.clone()),
    }
}

/// Evaluates a [`UnaryOp`] over `v`.
///
/// # Arguments
/// * `op` - [`UnaryOp`].
/// * `v` - Operand [`VmValue`].
///
/// # Returns
/// Resulting [`VmValue`].
///
/// # Errors
/// Returns [`olang_error::OlangError::BytecodeExecution`] on type mismatch.
pub(super) fn eval_unary_op(op: UnaryOp, v: &VmValue) -> OlangResult<VmValue> {
    match (op, v) {
        (UnaryOp::NegInt, VmValue::Int(n)) => Ok(VmValue::Int(n.wrapping_neg())),
        (UnaryOp::NegInt, VmValue::Int32(n)) => Ok(VmValue::Int32(n.wrapping_neg())),
        (UnaryOp::NegInt, VmValue::Int64(n)) => Ok(VmValue::Int64(n.wrapping_neg())),
        (UnaryOp::NegInt, VmValue::Nativeint(n)) => Ok(VmValue::Nativeint(n.wrapping_neg())),
        (UnaryOp::NegFloat, VmValue::Float(f)) => Ok(VmValue::Float(-*f)),
        (UnaryOp::BoolNot, VmValue::Bool(b)) => Ok(VmValue::Bool(!*b)),
        _ => Err(bc_err("olangrun", "type mismatch in UnaryOp")),
    }
}

/// Evaluates a non-zero-checked [`BinaryOp`] over `(lhs, rhs)` using IEEE-754 `NaN` semantics for
/// `=`, `<>`, `<`, `<=`, `>`, `>=` and OCaml total ordering (`NaN == NaN`, `NaN < -infinity`) for `compare`,
/// returning [`OlangError::VmFunctionalCompare`] when structural comparison encounters a functional value.
///
/// # Arguments
/// * `op` - [`BinaryOp`].
/// * `lhs` - Left operand.
/// * `rhs` - Right operand.
/// * `heap` - VM [`CowHeap`] for structural comparison of records/arrays.
///
/// # Returns
/// Evaluated [`VmValue`].
///
/// # Errors
/// Returns [`OlangError::BytecodeExecution`] on primitive type mismatch or
/// [`OlangError::VmFunctionalCompare`] on functional comparison.
fn eval_binary_op_checked(
    op: BinaryOp,
    lhs: &VmValue,
    rhs: &VmValue,
    heap: &CowHeap,
) -> OlangResult<VmValue> {
    let val = match op {
        BinaryOp::AddInt => {
            VmValue::Int(extract_int(Some(lhs))?.wrapping_add(extract_int(Some(rhs))?))
        }
        BinaryOp::SubInt => {
            VmValue::Int(extract_int(Some(lhs))?.wrapping_sub(extract_int(Some(rhs))?))
        }
        BinaryOp::MulInt => {
            VmValue::Int(extract_int(Some(lhs))?.wrapping_mul(extract_int(Some(rhs))?))
        }
        BinaryOp::DivInt => VmValue::Int(
            extract_int(Some(lhs))?
                .checked_div(extract_int(Some(rhs))?)
                .unwrap_or(0),
        ),
        BinaryOp::ModInt => VmValue::Int(
            extract_int(Some(lhs))?
                .checked_rem(extract_int(Some(rhs))?)
                .unwrap_or(0),
        ),
        BinaryOp::BitAnd => VmValue::Int(extract_int(Some(lhs))? & extract_int(Some(rhs))?),
        BinaryOp::BitOr => VmValue::Int(extract_int(Some(lhs))? | extract_int(Some(rhs))?),
        BinaryOp::BitXor => VmValue::Int(extract_int(Some(lhs))? ^ extract_int(Some(rhs))?),
        BinaryOp::Shl => {
            let a = extract_int(Some(lhs))?;
            let shift = u32::try_from(extract_int(Some(rhs))? & 63).unwrap_or(0);
            VmValue::Int(a.wrapping_shl(shift))
        }
        BinaryOp::Lshr => {
            let ua = u64::from_ne_bytes(extract_int(Some(lhs))?.to_ne_bytes());
            let shift = u32::try_from(extract_int(Some(rhs))? & 63).unwrap_or(0);
            VmValue::Int(i64::from_ne_bytes(ua.wrapping_shr(shift).to_ne_bytes()))
        }
        BinaryOp::Ashr => {
            let a = extract_int(Some(lhs))?;
            let shift = u32::try_from(extract_int(Some(rhs))? & 63).unwrap_or(0);
            VmValue::Int(a.wrapping_shr(shift))
        }
        BinaryOp::AddFloat => VmValue::Float(extract_float(Some(lhs))? + extract_float(Some(rhs))?),
        BinaryOp::SubFloat => VmValue::Float(extract_float(Some(lhs))? - extract_float(Some(rhs))?),
        BinaryOp::MulFloat => VmValue::Float(extract_float(Some(lhs))? * extract_float(Some(rhs))?),
        BinaryOp::DivFloat => VmValue::Float(extract_float(Some(lhs))? / extract_float(Some(rhs))?),
        BinaryOp::PowFloat => {
            VmValue::Float(extract_float(Some(lhs))?.powf(extract_float(Some(rhs))?))
        }
        BinaryOp::ConcatStr => {
            let mut s = extract_str(Some(lhs))?;
            s.push_str(&extract_str(Some(rhs))?);
            VmValue::String(s)
        }
        BinaryOp::PhysEq => VmValue::Bool(phys_equal_values(lhs, rhs)),
        BinaryOp::PhysNe => VmValue::Bool(!phys_equal_values(lhs, rhs)),
        BinaryOp::Compare => return eval_total_compare_op(lhs, rhs, heap),
        BinaryOp::Eq => return eval_ieee_rel_op(IeeeRelOp::Eq, lhs, rhs, heap),
        BinaryOp::Ne => return eval_ieee_rel_op(IeeeRelOp::Ne, lhs, rhs, heap),
        BinaryOp::Lt => return eval_ieee_rel_op(IeeeRelOp::Lt, lhs, rhs, heap),
        BinaryOp::Le => return eval_ieee_rel_op(IeeeRelOp::Le, lhs, rhs, heap),
        BinaryOp::Gt => return eval_ieee_rel_op(IeeeRelOp::Gt, lhs, rhs, heap),
        BinaryOp::Ge => return eval_ieee_rel_op(IeeeRelOp::Ge, lhs, rhs, heap),
    };
    Ok(val)
}

/// Strongly typed IEEE-754 structural relational operator kind.
#[derive(Clone, Copy)]
enum IeeeRelOp {
    /// Structural `=` (`NaN = NaN -> false`).
    Eq,
    /// Structural `<>` (`NaN <> NaN -> true`).
    Ne,
    /// Structural `<`.
    Lt,
    /// Structural `<=`.
    Le,
    /// Structural `>`.
    Gt,
    /// Structural `>=`.
    Ge,
}

/// Evaluates `Stdlib.compare` under [`FloatNanPolicy::TotalOrder`] (`NaN == NaN`, `NaN < -infinity`).
///
/// # Arguments
/// * `lhs` - Left operand.
/// * `rhs` - Right operand.
/// * `heap` - VM [`CowHeap`].
///
/// # Returns
/// `Ok(VmValue::Int(-1 | 0 | 1))` on comparable values.
///
/// # Errors
/// Returns [`OlangError::VmFunctionalCompare`] when comparing closures, builtins, or continuations.
fn eval_total_compare_op(lhs: &VmValue, rhs: &VmValue, heap: &CowHeap) -> OlangResult<VmValue> {
    let ord = structural_compare(lhs, rhs, heap, FloatNanPolicy::TotalOrder)?;
    let code: i64 = match ord {
        StructuralOrdering::Less | StructuralOrdering::Unordered => -1,
        StructuralOrdering::Equal => 0,
        StructuralOrdering::Greater => 1,
    };
    Ok(VmValue::Int(code))
}

/// Evaluates structural relational operators under [`FloatNanPolicy::Ieee754`].
///
/// # Arguments
/// * `op` - [`IeeeRelOp`].
/// * `lhs` - Left operand.
/// * `rhs` - Right operand.
/// * `heap` - VM [`CowHeap`].
///
/// # Returns
/// `Ok(VmValue::Bool)` on comparable values.
///
/// # Errors
/// Returns [`OlangError::VmFunctionalCompare`] when comparing closures, builtins, or continuations.
fn eval_ieee_rel_op(
    op: IeeeRelOp,
    lhs: &VmValue,
    rhs: &VmValue,
    heap: &CowHeap,
) -> OlangResult<VmValue> {
    let ord = structural_compare(lhs, rhs, heap, FloatNanPolicy::Ieee754)?;
    let b = match op {
        IeeeRelOp::Eq => ord == StructuralOrdering::Equal,
        IeeeRelOp::Ne => ord != StructuralOrdering::Equal,
        IeeeRelOp::Lt => ord == StructuralOrdering::Less,
        IeeeRelOp::Le => matches!(ord, StructuralOrdering::Less | StructuralOrdering::Equal),
        IeeeRelOp::Gt => ord == StructuralOrdering::Greater,
        IeeeRelOp::Ge => matches!(ord, StructuralOrdering::Greater | StructuralOrdering::Equal),
    };
    Ok(VmValue::Bool(b))
}
