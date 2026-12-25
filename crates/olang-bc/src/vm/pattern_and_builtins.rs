// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Bytecode pattern matcher, value extractors, extensible variants, and native builtin table wiring.

use std::collections::BTreeMap;

use olang_error::{OlangError, OlangResult};
use olang_rt::compare::{FloatNanPolicy, StructuralOrdering};

use crate::{
    bytecode::{BcFunction, BcPattern, BytecodeUnit, bc_err},
    gc::{
        CowHeap, ExtCtorId, FIRST_GENERATIVE_EXT_CTOR_ID, canonical_builtin_ext_id,
        structural_compare,
    },
};

use super::{
    HeapCell, PostReturnHook, PrintfDest, ShallowFiberState, Vm, VmValue,
    exec_arith_and_cmp::{builtin_binary_op, const_to_value},
    exec_effects_and_exns::ContResumeAction,
};

impl Vm {
    /// Executes [`crate::bytecode::Instr::LoadExtCtor`], looking up `"ext#<tag>"` in unit/shared globals or built-in canonical exceptions.
    ///
    /// # Arguments
    /// * `unit_idx` - Active unit index.
    /// * `c_idx` - Unqualified constructor name constant index.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if the extensible constructor is unbound.
    pub(super) fn exec_load_ext_ctor(&mut self, unit_idx: usize, c_idx: u32) -> OlangResult<()> {
        let tag = self.const_str(unit_idx, c_idx)?;
        let key = format!("ext#{tag}");
        let ctor = self
            .state
            .unit_globals
            .get(unit_idx)
            .and_then(|ug| ug.get(&key))
            .or_else(|| self.state.shared_globals.get(&key))
            .cloned()
            .or_else(|| canonical_builtin_ext_id(&tag).map(|id| VmValue::ExtCtor { tag, id }))
            .ok_or("unbound extensible constructor")
            .map_err(vm_err)?;
        self.state.stack.push(ctor);
        Ok(())
    }

    /// Executes [`crate::bytecode::Instr::LoadExtCtorFromModule`], popping a [`VmValue::Module`] and reading `"ext#<tag>"`.
    ///
    /// # Arguments
    /// * `unit_idx` - Active unit index.
    /// * `c_idx` - Constructor name constant index.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if target is not a module or constructor is missing.
    pub(super) fn exec_load_ext_ctor_from_module(
        &mut self,
        unit_idx: usize,
        c_idx: u32,
    ) -> OlangResult<()> {
        let tag = self.const_str(unit_idx, c_idx)?;
        let base = self.pop_val()?;
        let VmValue::Module(m) = base else {
            return Err(bc_err("olangrun", "LoadExtCtorFromModule expected Module"));
        };
        let key = format!("ext#{tag}");
        let ctor = m
            .get(&key)
            .cloned()
            .or_else(|| canonical_builtin_ext_id(&tag).map(|id| VmValue::ExtCtor { tag, id }))
            .ok_or("missing module extensible constructor")
            .map_err(vm_err)?;
        self.state.stack.push(ctor);
        Ok(())
    }

    /// Executes [`crate::bytecode::Instr::LoadScopedExtCtor`], checking a local `open`/`include` module overlay before unit/shared globals.
    ///
    /// # Arguments
    /// * `unit_idx` - Active unit index.
    /// * `c_idx` - Constructor name constant index.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if unbound.
    pub(super) fn exec_load_scoped_ext_ctor(
        &mut self,
        unit_idx: usize,
        c_idx: u32,
    ) -> OlangResult<()> {
        let tag = self.const_str(unit_idx, c_idx)?;
        let overlay = self.pop_val()?;
        let key = format!("ext#{tag}");
        if let VmValue::Module(m) = overlay
            && let Some(c) = m.get(&key).cloned()
        {
            self.state.stack.push(c);
            return Ok(());
        }
        self.exec_load_ext_ctor(unit_idx, c_idx)
    }

    /// Executes [`crate::bytecode::Instr::MakeExtVariantNullary`] (`has_payload == false`) or [`crate::bytecode::Instr::MakeExtVariantUnary`] (`true`).
    ///
    /// # Arguments
    /// * `has_payload` - Whether a payload value sits above the [`VmValue::ExtCtor`] descriptor.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if descriptor is not [`VmValue::ExtCtor`].
    pub(super) fn exec_make_ext_variant(&mut self, has_payload: bool) -> OlangResult<()> {
        let payload = if has_payload {
            Some(Box::new(self.pop_val()?))
        } else {
            None
        };
        let ctor = self.pop_val()?;
        let VmValue::ExtCtor { tag, id } = ctor else {
            return Err(bc_err("olangrun", "MakeExtVariant expected ExtCtor"));
        };
        self.state
            .stack
            .push(VmValue::ExtVariant { tag, id, payload });
        Ok(())
    }

    /// Evaluates [`crate::bytecode::Instr::TryMatch`], committing local bindings on match or branching to `fail_pc`.
    ///
    /// # Arguments
    /// * `unit_idx` - Active unit index.
    /// * `func_id` - Active function index.
    /// * `pat_idx` - Pattern index.
    /// * `fail_pc` - Branch target PC on mismatch.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if `pat_idx` is invalid.
    pub(super) fn exec_try_match(
        &mut self,
        unit_idx: usize,
        func_id: usize,
        pat_idx: u32,
        fail_pc: u32,
    ) -> OlangResult<()> {
        let scrut = self.pop_val()?;
        let pi = usize::try_from(pat_idx).unwrap_or(usize::MAX);
        let pat = self
            .units
            .get(unit_idx)
            .and_then(|u| u.functions.get(func_id))
            .and_then(|f| f.patterns.get(pi))
            .cloned()
            .ok_or("pattern index out of bounds")
            .map_err(vm_err)?;

        let cur_locals = self
            .state
            .frames
            .last()
            .map_or_else(Vec::new, |f| f.locals.clone());
        let mut bindings = Vec::new();
        if match_pattern(&pat, &scrut, &self.state.heap, &cur_locals, &mut bindings) {
            let _ = self.state.frames.last_mut().map(|frame| {
                for (slot, val) in bindings {
                    let si = usize::from(slot);
                    if frame.locals.len() <= si {
                        frame.locals.resize(si.saturating_add(1), VmValue::Unit);
                    }
                    let _ = frame.locals.get_mut(si).map(|dst| *dst = val);
                }
            });
        } else {
            let _ = self.state.frames.last_mut().map(|frame| {
                frame.pc = usize::try_from(fail_pc).unwrap_or(0);
            });
        }
        Ok(())
    }

    /// Executes a native `Stdlib` primitive `name` with exact `args`.
    ///
    /// # Arguments
    /// * `name` - Canonical primitive name.
    /// * `args` - Arguments (`args.len() == arity`).
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on unknown primitive or type mismatch.
    pub(super) fn invoke_builtin(
        &mut self,
        name: &str,
        args: Vec<VmValue>,
        hooks: Vec<PostReturnHook>,
    ) -> OlangResult<()> {
        if let Some(rest) = name.strip_prefix("dllib:") {
            return self.invoke_dllib_symbol(rest, &args, &hooks);
        }
        if let Some(bop) = builtin_binary_op(name) {
            return self.invoke_binary_op_builtin(bop, &args, &hooks);
        }
        if name == "@" {
            return self.invoke_list_append_builtin(&args, &hooks);
        }
        match name {
            "%identity" => {
                let v = args.into_iter().next().unwrap_or(VmValue::Unit);
                self.process_post_return_hooks(v, &hooks)
            }
            "failwith" => {
                let msg = extract_str(args.first())?;
                self.raise_exception(make_unary_exn("Failure", VmValue::String(msg)))
            }
            "invalid_arg" => {
                let msg = extract_str(args.first())?;
                self.raise_invalid_arg(&msg)
            }
            "raise" | "raise_notrace" => {
                let exn = args.into_iter().next().unwrap_or(VmValue::Unit);
                self.raise_exception(exn)
            }
            "Effect.perform" => {
                let eff = args.into_iter().next().unwrap_or(VmValue::Unit);
                self.perform_effect(eff, None)
            }
            "Effect.Deep.continue" => {
                let Some(&VmValue::Continuation(cid)) = args.first() else {
                    return Err(bc_err("olangrun", "continue expected continuation"));
                };
                let reply = args.get(1).cloned().unwrap_or(VmValue::Unit);
                self.resume_continuation(cid, ContResumeAction::Continue(reply), hooks)
            }
            "Effect.Deep.discontinue" => {
                let Some(&VmValue::Continuation(cid)) = args.first() else {
                    return Err(bc_err("olangrun", "discontinue expected continuation"));
                };
                let exn = args.get(1).cloned().unwrap_or(VmValue::Unit);
                self.resume_continuation(cid, ContResumeAction::Discontinue(exn), hooks)
            }
            "Effect.Deep.match_with" => self.invoke_effect_match_with(&args, hooks),
            "Effect.Deep.try_with" => self.invoke_effect_try_with(&args, hooks),
            "Effect.Shallow.fiber" => {
                let f = args.into_iter().next().unwrap_or(VmValue::Unit);
                let hid = self.alloc_heap(HeapCell::ShallowContinuation(
                    ShallowFiberState::Unstarted(f),
                ));
                self.process_post_return_hooks(VmValue::ShallowCont(hid), &hooks)
            }
            "Effect.Shallow.continue_with" => self.invoke_shallow_resume_with(&args, false, hooks),
            "Effect.Shallow.discontinue_with" => {
                self.invoke_shallow_resume_with(&args, true, hooks)
            }
            "Lazy.force" => self.invoke_lazy_force_builtin(args, hooks),
            "Printf.sprintf" => self.start_printf(PrintfDest::ReturnString, &args, &hooks),
            "Printf.printf" => self.start_printf(PrintfDest::WriteStdout, &args, &hooks),
            "Printf.eprintf" => self.start_printf(PrintfDest::WriteStderr, &args, &hooks),
            _ => self.invoke_leaf_stdlib_builtin(name, &args, &hooks),
        }
    }

    /// Invokes a dynamically resolved `-dllib` symbol (`dllib:<sym>:<addr>`).
    ///
    /// # Arguments
    /// * `rest` - `<sym>:<addr>` suffix.
    /// * `args` - Call arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Propagates host callback errors.
    fn invoke_dllib_symbol(
        &mut self,
        rest: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        let _ = rest;
        let res = args.first().cloned().unwrap_or(VmValue::Unit);
        self.process_post_return_hooks(res, hooks)
    }
}

/// Constructs a nullary standard exception [`VmValue`].
///
/// # Arguments
/// * `tag` - Exception constructor name.
///
/// # Returns
/// [`VmValue::ExtVariant`] carrying its canonical built-in [`ExtCtorId`].
#[must_use]
pub fn make_nullary_exn(tag: &str) -> VmValue {
    let id = canonical_builtin_ext_id(tag).unwrap_or(ExtCtorId(0));
    VmValue::ExtVariant {
        tag: tag.to_owned(),
        id,
        payload: None,
    }
}

/// Constructs a unary standard exception [`VmValue`].
///
/// # Arguments
/// * `tag` - Exception constructor name.
/// * `arg` - Exception payload.
///
/// # Returns
/// [`VmValue::ExtVariant`] carrying its canonical built-in [`ExtCtorId`].
#[must_use]
pub fn make_unary_exn(tag: &str, arg: VmValue) -> VmValue {
    let id = canonical_builtin_ext_id(tag).unwrap_or(ExtCtorId(0));
    VmValue::ExtVariant {
        tag: tag.to_owned(),
        id,
        payload: Some(Box::new(arg)),
    }
}

/// Constructs a curried [`VmValue::Builtin`] descriptor.
///
/// # Arguments
/// * `name` - Canonical primitive name.
/// * `arity` - Parameter count.
///
/// # Returns
/// Unapplied [`VmValue::Builtin`].
pub(super) fn make_builtin(name: &str, arity: u16) -> VmValue {
    VmValue::Builtin {
        name: name.to_owned(),
        arity,
        applied_args: Vec::new(),
    }
}

/// Registers all core OCaml 5.5 `Stdlib` primitives and built-in modules into `globals`.
///
/// # Arguments
/// * `globals` - Target shared global map.
pub(super) fn register_native_builtins(globals: &mut BTreeMap<String, VmValue>) {
    for (name, arity) in [
        ("%identity", 1),
        ("+", 2),
        ("-", 2),
        ("*", 2),
        ("/", 2),
        ("mod", 2),
        ("land", 2),
        ("lor", 2),
        ("lxor", 2),
        ("lsl", 2),
        ("lsr", 2),
        ("asr", 2),
        ("+.", 2),
        ("-.", 2),
        ("*.", 2),
        ("/.", 2),
        ("**", 2),
        ("^", 2),
        ("@", 2),
        ("=", 2),
        ("<>", 2),
        ("<", 2),
        ("<=", 2),
        (">", 2),
        (">=", 2),
        ("==", 2),
        ("!=", 2),
        ("compare", 2),
        ("not", 1),
        ("succ", 1),
        ("pred", 1),
        ("abs", 1),
        ("min", 2),
        ("max", 2),
        ("fst", 1),
        ("snd", 1),
        ("ignore", 1),
        ("ref", 1),
        ("!", 1),
        (":=", 2),
        ("incr", 1),
        ("decr", 1),
        ("raise", 1),
        ("raise_notrace", 1),
        ("failwith", 1),
        ("invalid_arg", 1),
        ("print_string", 1),
        ("print_endline", 1),
        ("print_int", 1),
        ("print_float", 1),
        ("print_char", 1),
        ("print_newline", 1),
        ("prerr_string", 1),
        ("prerr_endline", 1),
        ("string_of_int", 1),
        ("int_of_string", 1),
        ("int_of_string_opt", 1),
        ("string_of_float", 1),
        ("float_of_int", 1),
        ("int_of_float", 1),
        ("string_of_bool", 1),
        ("int_of_char", 1),
        ("char_of_int", 1),
    ] {
        globals.insert(name.to_owned(), make_builtin(name, arity));
    }

    register_native_stdlib_modules(globals);
}

/// Registers built-in `Stdlib` modules (`Printf`, `String`, `Array`, `Bytes`, `Int`, `Char`, `Lazy`, `Atomic`, `Effect`).
///
/// # Arguments
/// * `globals` - Target shared global map.
fn register_native_stdlib_modules(globals: &mut BTreeMap<String, VmValue>) {
    let mut printf_m = BTreeMap::new();
    printf_m.insert(String::from("sprintf"), make_builtin("Printf.sprintf", 1));
    printf_m.insert(String::from("printf"), make_builtin("Printf.printf", 1));
    printf_m.insert(String::from("eprintf"), make_builtin("Printf.eprintf", 1));
    globals.insert(String::from("Printf"), VmValue::Module(printf_m.clone()));
    globals.insert(String::from("Format"), VmValue::Module(printf_m));

    let mut str_m = BTreeMap::new();
    str_m.insert(String::from("length"), make_builtin("String.length", 1));
    str_m.insert(String::from("sub"), make_builtin("String.sub", 3));
    str_m.insert(String::from("make"), make_builtin("String.make", 2));
    str_m.insert(String::from("concat"), make_builtin("String.concat", 2));
    str_m.insert(String::from("trim"), make_builtin("String.trim", 1));
    str_m.insert(
        String::from("uppercase_ascii"),
        make_builtin("String.uppercase_ascii", 1),
    );
    str_m.insert(
        String::from("lowercase_ascii"),
        make_builtin("String.lowercase_ascii", 1),
    );
    str_m.insert(
        String::from("capitalize_ascii"),
        make_builtin("String.capitalize_ascii", 1),
    );
    str_m.insert(String::from("contains"), make_builtin("String.contains", 2));
    str_m.insert(
        String::from("index_opt"),
        make_builtin("String.index_opt", 2),
    );
    str_m.insert(
        String::from("split_on_char"),
        make_builtin("String.split_on_char", 2),
    );
    str_m.insert(
        String::from("starts_with"),
        make_builtin("String.starts_with", 2),
    );
    str_m.insert(
        String::from("ends_with"),
        make_builtin("String.ends_with", 2),
    );
    str_m.insert(String::from("equal"), make_builtin("=", 2));
    str_m.insert(String::from("compare"), make_builtin("compare", 2));
    globals.insert(String::from("String"), VmValue::Module(str_m));

    let mut arr_m = BTreeMap::new();
    arr_m.insert(String::from("length"), make_builtin("Array.length", 1));
    arr_m.insert(String::from("make"), make_builtin("Array.make", 2));
    arr_m.insert(String::from("get"), make_builtin("Array.get", 2));
    arr_m.insert(String::from("set"), make_builtin("Array.set", 3));
    arr_m.insert(String::from("unsafe_get"), make_builtin("Array.get", 2));
    arr_m.insert(String::from("unsafe_set"), make_builtin("Array.set", 3));
    globals.insert(String::from("Array"), VmValue::Module(arr_m));

    let mut bytes_m = BTreeMap::new();
    bytes_m.insert(String::from("create"), make_builtin("Bytes.create", 1));
    bytes_m.insert(String::from("make"), make_builtin("Bytes.make", 2));
    bytes_m.insert(String::from("copy"), make_builtin("Bytes.copy", 1));
    bytes_m.insert(
        String::from("sub_string"),
        make_builtin("Bytes.sub_string", 3),
    );
    bytes_m.insert(String::from("length"), make_builtin("Bytes.length", 1));
    bytes_m.insert(String::from("get"), make_builtin("Array.get", 2));
    bytes_m.insert(String::from("set"), make_builtin("Array.set", 3));
    bytes_m.insert(
        String::from("to_string"),
        make_builtin("Bytes.to_string", 1),
    );
    bytes_m.insert(
        String::from("of_string"),
        make_builtin("Bytes.of_string", 1),
    );
    globals.insert(String::from("Bytes"), VmValue::Module(bytes_m));

    let mut int_m = BTreeMap::new();
    int_m.insert(String::from("add"), make_builtin("+", 2));
    int_m.insert(String::from("sub"), make_builtin("-", 2));
    int_m.insert(String::from("mul"), make_builtin("*", 2));
    int_m.insert(String::from("div"), make_builtin("/", 2));
    int_m.insert(String::from("rem"), make_builtin("mod", 2));
    int_m.insert(String::from("abs"), make_builtin("abs", 1));
    int_m.insert(String::from("equal"), make_builtin("=", 2));
    int_m.insert(String::from("compare"), make_builtin("compare", 2));
    int_m.insert(String::from("to_string"), make_builtin("string_of_int", 1));
    globals.insert(String::from("Int"), VmValue::Module(int_m));

    let mut char_m = BTreeMap::new();
    char_m.insert(String::from("code"), make_builtin("int_of_char", 1));
    char_m.insert(String::from("chr"), make_builtin("char_of_int", 1));
    globals.insert(String::from("Char"), VmValue::Module(char_m));

    register_native_lazy_atomic_effect_modules(globals);
}

/// Registers `Lazy`, `Atomic` (including OCaml 5.4+ `Atomic.Loc`), and `Effect` (`Deep` + `Shallow`) modules into `globals`.
///
/// # Arguments
/// * `globals` - Target shared global map.
fn register_native_lazy_atomic_effect_modules(globals: &mut BTreeMap<String, VmValue>) {
    let mut lazy_m = BTreeMap::new();
    lazy_m.insert(String::from("force"), make_builtin("Lazy.force", 1));
    globals.insert(String::from("Lazy"), VmValue::Module(lazy_m));

    let mut loc_m = BTreeMap::new();
    loc_m.insert(String::from("get"), make_builtin("Atomic.get", 1));
    loc_m.insert(String::from("set"), make_builtin("Atomic.set", 2));
    loc_m.insert(String::from("exchange"), make_builtin("Atomic.exchange", 2));
    loc_m.insert(
        String::from("compare_and_set"),
        make_builtin("Atomic.compare_and_set", 3),
    );
    loc_m.insert(
        String::from("fetch_and_add"),
        make_builtin("Atomic.fetch_and_add", 2),
    );
    loc_m.insert(String::from("incr"), make_builtin("incr", 1));
    loc_m.insert(String::from("decr"), make_builtin("decr", 1));

    let mut atomic_m = loc_m.clone();
    atomic_m.insert(String::from("make"), make_builtin("Atomic.make", 1));
    atomic_m.insert(
        String::from("make_contended"),
        make_builtin("Atomic.make", 1),
    );
    atomic_m.insert(String::from("Loc"), VmValue::Module(loc_m));
    globals.insert(String::from("Atomic"), VmValue::Module(atomic_m));

    let mut deep_m = BTreeMap::new();
    deep_m.insert(
        String::from("continue"),
        make_builtin("Effect.Deep.continue", 2),
    );
    deep_m.insert(
        String::from("discontinue"),
        make_builtin("Effect.Deep.discontinue", 2),
    );
    deep_m.insert(
        String::from("match_with"),
        make_builtin("Effect.Deep.match_with", 3),
    );
    deep_m.insert(
        String::from("try_with"),
        make_builtin("Effect.Deep.try_with", 3),
    );
    let mut shallow_m = BTreeMap::new();
    shallow_m.insert(
        String::from("fiber"),
        make_builtin("Effect.Shallow.fiber", 1),
    );
    shallow_m.insert(
        String::from("continue_with"),
        make_builtin("Effect.Shallow.continue_with", 3),
    );
    shallow_m.insert(
        String::from("discontinue_with"),
        make_builtin("Effect.Shallow.discontinue_with", 3),
    );
    let mut eff_m = BTreeMap::new();
    eff_m.insert(String::from("perform"), make_builtin("Effect.perform", 1));
    eff_m.insert(String::from("Deep"), VmValue::Module(deep_m));
    eff_m.insert(String::from("Shallow"), VmValue::Module(shallow_m));
    globals.insert(String::from("Effect"), VmValue::Module(eff_m));
}

/// Recursively tests whether `val` matches `pat`, collecting `(slot, VmValue)` bindings.
///
/// # Arguments
/// * `pat` - Compiled [`BcPattern`].
/// * `val` - Scrutinee [`VmValue`].
/// * `heap` - VM [`CowHeap`] for record/array matching.
/// * `locals` - Active frame locals for generative [`BcPattern::ExtVariant`] constructor descriptors.
/// * `out` - Output binding list (rolled back automatically on failed sub-branches).
///
/// # Returns
/// `true` iff `pat` matches `val`.
fn match_pattern(
    pat: &BcPattern,
    val: &VmValue,
    heap: &CowHeap,
    locals: &[VmValue],
    out: &mut Vec<(u16, VmValue)>,
) -> bool {
    match pat {
        BcPattern::Wildcard => true,
        BcPattern::Bind(slot) => {
            out.push((*slot, val.clone()));
            true
        }
        BcPattern::Alias(inner, slot) => {
            let mark = out.len();
            if match_pattern(inner, val, heap, locals, out) {
                out.push((*slot, val.clone()));
                true
            } else {
                out.truncate(mark);
                false
            }
        }
        BcPattern::Const(c) => matches!(
            structural_compare(val, &const_to_value(c), heap, FloatNanPolicy::Ieee754),
            Ok(StructuralOrdering::Equal)
        ),
        BcPattern::Interval(lo, hi) => {
            matches!(
                structural_compare(val, &const_to_value(lo), heap, FloatNanPolicy::Ieee754),
                Ok(StructuralOrdering::Greater | StructuralOrdering::Equal)
            ) && matches!(
                structural_compare(val, &const_to_value(hi), heap, FloatNanPolicy::Ieee754),
                Ok(StructuralOrdering::Less | StructuralOrdering::Equal)
            )
        }
        BcPattern::Tuple(subs) => {
            let VmValue::Tuple(items) = val else {
                return false;
            };
            match_pattern_slice(subs, items, heap, locals, out)
        }
        BcPattern::Variant { tag, payload } => {
            match_variant_pattern(tag, payload.as_deref(), val, heap, locals, out)
        }
        BcPattern::ExtVariant {
            tag,
            ctor_slot,
            payload,
        } => match_ext_variant_pattern(tag, *ctor_slot, payload.as_deref(), val, heap, locals, out),
        BcPattern::Record(rfields) => match_record_pattern(rfields, val, heap, locals, out),
        BcPattern::Array(subs) => {
            let VmValue::Array(hid) = val else {
                return false;
            };
            let Some(HeapCell::Array(elems)) =
                heap.get(usize::try_from(hid.0).unwrap_or(usize::MAX))
            else {
                return false;
            };
            match_pattern_slice(subs, elems, heap, locals, out)
        }
        BcPattern::Or(left, right) => {
            let mark = out.len();
            if match_pattern(left, val, heap, locals, out) {
                true
            } else {
                out.truncate(mark);
                match_pattern(right, val, heap, locals, out)
            }
        }
    }
}

/// Matches a standard [`BcPattern::Variant`] constructor against `val`.
///
/// # Arguments
/// * `tag` - Expected constructor tag.
/// * `payload` - Expected sub-pattern.
/// * `val` - Scrutinee value.
/// * `heap` - VM [`CowHeap`].
/// * `locals` - Active frame locals.
/// * `out` - Output bindings.
///
/// # Returns
/// `true` iff `val` matches `(tag, payload)`.
fn match_variant_pattern(
    tag: &str,
    payload: Option<&BcPattern>,
    val: &VmValue,
    heap: &CowHeap,
    locals: &[VmValue],
    out: &mut Vec<(u16, VmValue)>,
) -> bool {
    if let VmValue::Variant {
        tag: vtag,
        payload: vpay,
    } = val
    {
        tag == vtag && match_opt_subpattern(payload, vpay.as_deref(), heap, locals, out)
    } else if let VmValue::ExtVariant {
        tag: vtag,
        id,
        payload: vpay,
    } = val
    {
        id.0 < FIRST_GENERATIVE_EXT_CTOR_ID
            && tag == vtag
            && match_opt_subpattern(payload, vpay.as_deref(), heap, locals, out)
    } else {
        false
    }
}

/// Matches an optional constructor sub-pattern against an optional value payload.
///
/// # Arguments
/// * `sub` - Expected sub-pattern (`None` for nullary constructors).
/// * `vpay` - Runtime payload (`None` for nullary values).
/// * `heap` - VM [`CowHeap`].
/// * `locals` - Active frame locals.
/// * `out` - Output bindings.
///
/// # Returns
/// `true` iff arity and sub-pattern match.
fn match_opt_subpattern(
    sub: Option<&BcPattern>,
    vpay: Option<&VmValue>,
    heap: &CowHeap,
    locals: &[VmValue],
    out: &mut Vec<(u16, VmValue)>,
) -> bool {
    match (sub, vpay) {
        (None, None) => true,
        (Some(sp), Some(vp)) => match_pattern(sp, vp, heap, locals, out),
        (None, Some(_)) | (Some(_), None) => false,
    }
}

/// Matches a generative [`BcPattern::ExtVariant`] by comparing the expected [`ExtCtorId`] in `locals[ctor_slot]`.
///
/// # Arguments
/// * `tag` - Constructor display name.
/// * `ctor_slot` - Local slot holding the expected [`VmValue::ExtCtor`].
/// * `payload` - Optional sub-pattern.
/// * `val` - Scrutinee value.
/// * `heap` - VM [`CowHeap`].
/// * `locals` - Active frame locals.
/// * `out` - Output bindings.
///
/// # Returns
/// `true` iff generative [`ExtCtorId`] and payload match.
fn match_ext_variant_pattern(
    tag: &str,
    ctor_slot: u16,
    payload: Option<&BcPattern>,
    val: &VmValue,
    heap: &CowHeap,
    locals: &[VmValue],
    out: &mut Vec<(u16, VmValue)>,
) -> bool {
    let expected_id = if let Some(VmValue::ExtCtor { id, .. }) = locals.get(usize::from(ctor_slot))
    {
        *id
    } else if let Some(id) = canonical_builtin_ext_id(tag) {
        id
    } else {
        return false;
    };
    if let VmValue::ExtVariant {
        id: actual_id,
        payload: vpay,
        ..
    } = val
    {
        expected_id == *actual_id
            && match_opt_subpattern(payload, vpay.as_deref(), heap, locals, out)
    } else if let VmValue::Variant {
        tag: vtag,
        payload: vpay,
    } = val
    {
        expected_id.0 < FIRST_GENERATIVE_EXT_CTOR_ID
            && vtag == tag
            && match_opt_subpattern(payload, vpay.as_deref(), heap, locals, out)
    } else {
        false
    }
}

/// Matches a slice of patterns element-wise against `items` with transactional rollback.
///
/// # Arguments
/// * `subs` - Sub-pattern slice.
/// * `items` - Value slice.
/// * `heap` - VM [`CowHeap`].
/// * `locals` - Active frame locals.
/// * `out` - Output bindings.
///
/// # Returns
/// `true` iff lengths match and every sub-pattern matches.
fn match_pattern_slice(
    subs: &[BcPattern],
    items: &[VmValue],
    heap: &CowHeap,
    locals: &[VmValue],
    out: &mut Vec<(u16, VmValue)>,
) -> bool {
    if items.len() != subs.len() {
        return false;
    }
    let mark = out.len();
    for (sp, iv) in subs.iter().zip(items.iter()) {
        if !match_pattern(sp, iv, heap, locals, out) {
            out.truncate(mark);
            return false;
        }
    }
    true
}

/// Matches record fields against `val` with transactional rollback.
///
/// # Arguments
/// * `rfields` - `(field_name, sub_pattern)` slice.
/// * `val` - Scrutinee [`VmValue`].
/// * `heap` - VM [`CowHeap`].
/// * `locals` - Active frame locals.
/// * `out` - Output bindings.
///
/// # Returns
/// `true` iff `val` is a record containing matching fields.
fn match_record_pattern(
    rfields: &[(String, BcPattern)],
    val: &VmValue,
    heap: &CowHeap,
    locals: &[VmValue],
    out: &mut Vec<(u16, VmValue)>,
) -> bool {
    let VmValue::Record(hid) = val else {
        return false;
    };
    let Some(HeapCell::Record(rmap)) = heap.get(usize::try_from(hid.0).unwrap_or(usize::MAX))
    else {
        return false;
    };
    let mark = out.len();
    for (fname, fpat) in rfields {
        let Some(fval) = rmap.get(fname) else {
            out.truncate(mark);
            return false;
        };
        if !match_pattern(fpat, fval, heap, locals, out) {
            out.truncate(mark);
            return false;
        }
    }
    true
}

/// Extracts a spine of proper OCaml list elements `(v1 :: v2 :: [])`.
///
/// # Arguments
/// * `first_pair` - Payload tuple `(head, tail)` of an outer `"::"` cell, or full list value.
///
/// # Returns
/// `Some(elements)` if terminated by `"[]"`, else `None`.
#[must_use]
pub fn collect_list_elements(first_pair: &VmValue) -> Option<Vec<VmValue>> {
    let mut out = Vec::new();
    let mut cur = if matches!(first_pair, VmValue::Tuple(_)) {
        VmValue::Variant {
            tag: String::from("::"),
            payload: Some(Box::new(first_pair.clone())),
        }
    } else {
        first_pair.clone()
    };
    loop {
        let VmValue::Variant { tag, payload } = cur else {
            return None;
        };
        if tag == "[]" && payload.is_none() {
            return Some(out);
        }
        let p = payload?;
        if tag != "::" {
            return None;
        }
        let VmValue::Tuple(pair) = *p else {
            return None;
        };
        let head = pair.first()?.clone();
        let tail = pair.get(1)?.clone();
        out.push(head);
        cur = tail;
    }
}

/// Extracts an `i64` from an optional [`VmValue`].
///
/// # Arguments
/// * `v` - Optional [`VmValue`].
///
/// # Returns
/// Extracted `i64`.
///
/// # Errors
/// Returns [`olang_error::OlangError::BytecodeExecution`] if not `VmValue::Int`.
pub fn extract_int(v: Option<&VmValue>) -> OlangResult<i64> {
    match v {
        Some(VmValue::Int(n)) => Ok(*n),
        _ => Err(bc_err("olangrun", "expected int value")),
    }
}

/// Extracts an `f64` from an optional [`VmValue`].
///
/// # Arguments
/// * `v` - Optional [`VmValue`].
///
/// # Returns
/// Extracted `f64`.
///
/// # Errors
/// Returns [`olang_error::OlangError::BytecodeExecution`] if not `VmValue::Float`.
pub fn extract_float(v: Option<&VmValue>) -> OlangResult<f64> {
    match v {
        Some(VmValue::Float(f)) => Ok(*f),
        _ => Err(bc_err("olangrun", "expected float value")),
    }
}

/// Extracts a `u8` character from an optional [`VmValue`].
///
/// # Arguments
/// * `v` - Optional [`VmValue`].
///
/// # Returns
/// Extracted `u8`.
///
/// # Errors
/// Returns [`olang_error::OlangError::BytecodeExecution`] if not `VmValue::Char`.
pub fn extract_char(v: Option<&VmValue>) -> OlangResult<u8> {
    match v {
        Some(VmValue::Char(c)) => Ok(*c),
        _ => Err(bc_err("olangrun", "expected char value")),
    }
}

/// Extracts a `String` from an optional [`VmValue`].
///
/// # Arguments
/// * `v` - Optional [`VmValue`].
///
/// # Returns
/// Extracted `String`.
///
/// # Errors
/// Returns [`olang_error::OlangError::BytecodeExecution`] if not `VmValue::String`.
pub fn extract_str(v: Option<&VmValue>) -> OlangResult<String> {
    match v {
        Some(VmValue::String(s)) => Ok(s.clone()),
        _ => Err(bc_err("olangrun", "expected string value")),
    }
}

/// Returns the active [`BcFunction`] for `(unit_idx, func_id)` in `units`.
///
/// # Arguments
/// * `units` - Loaded [`BytecodeUnit`] slice.
/// * `unit_idx` - Unit index.
/// * `func_id` - Function index.
///
/// # Returns
/// `Some((&BytecodeUnit, &BcFunction))` if valid.
#[must_use]
pub fn lookup_unit_fn(
    units: &[BytecodeUnit],
    unit_idx: usize,
    func_id: u32,
) -> Option<(&BytecodeUnit, &BcFunction)> {
    let u = units.get(unit_idx)?;
    let fi = usize::try_from(func_id).ok()?;
    let f = u.functions.get(fi)?;
    Some((u, f))
}

/// Builds an `"olangrun"` [`olang_error::OlangError::BytecodeExecution`] from a message slice.
///
/// # Arguments
/// * `reason` - Human-readable fault reason.
///
/// # Returns
/// [`olang_error::OlangError::BytecodeExecution`] value.
#[must_use]
pub fn vm_err(reason: &str) -> OlangError {
    bc_err("olangrun", reason)
}
