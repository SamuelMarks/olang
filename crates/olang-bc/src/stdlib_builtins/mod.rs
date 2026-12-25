// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Runtime execution of OCaml 5.5 scalar, boxed-int, float, `Gc`, `Oo`, `Obj`, and array/bytes builtins.

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use std::collections::BTreeMap;

use olang_error::OlangResult;
use olang_rt::compare::{FloatNanPolicy, StructuralOrdering, compare_f64};

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use crate::gc::{
    ExtCtorId, GcControl, GcCycleKind, canonical_builtin_ext_id,
    collect_post_return_hooks_heap_refs, collect_value_heap_refs,
};
use crate::{
    bytecode::bc_err,
    gc::{lossless_i64_to_f64, truncate_f64_to_i32, truncate_f64_to_i64},
    vm::{
        HeapCell, PostReturnHook, Vm, VmValue, collect_list_elements, extract_char, extract_float,
        extract_int, extract_str, make_nullary_exn, make_unary_exn,
    },
};

/// `Bigarray`, `Hashtbl`, `Queue`, `Stack`, `Dynarray`, `Buffer`, `Weak`, `Format`, `Lexing`, and `Seq` builtins.
mod containers_and_seq;
/// Buffered I/O channels, `Filename`, `Marshal` wire codec, `Sys`, `Unix`, `Domain`, and `Dynlink` builtins.
mod io_marshal_sys_unix;

/// Wraps `Some(v)` as an OCaml `'a option` [`VmValue::Variant`].
///
/// # Arguments
/// * `v` - Inner payload value.
///
/// # Returns
/// `Some v` variant value.
fn make_some(v: VmValue) -> VmValue {
    VmValue::Variant {
        tag: String::from("Some"),
        payload: Some(Box::new(v)),
    }
}

/// Constructs `None` as an OCaml `'a option` [`VmValue::Variant`].
///
/// # Returns
/// `None` variant value.
fn make_none() -> VmValue {
    VmValue::Variant {
        tag: String::from("None"),
        payload: None,
    }
}

/// Converts a slice of [`VmValue`]s into a proper OCaml list (`v1 :: v2 :: []`).
///
/// # Arguments
/// * `items` - Ordered list elements.
///
/// # Returns
/// Linked OCaml list [`VmValue`].
fn slice_to_ocaml_list(items: &[VmValue]) -> VmValue {
    let mut acc = VmValue::Variant {
        tag: String::from("[]"),
        payload: None,
    };
    for elem in items.iter().rev() {
        acc = VmValue::Variant {
            tag: String::from("::"),
            payload: Some(Box::new(VmValue::Tuple(vec![elem.clone(), acc]))),
        };
    }
    acc
}

/// Extracts an `i32` from an optional [`VmValue::Int32`].
///
/// # Arguments
/// * `v` - Candidate value.
///
/// # Returns
/// Extracted `i32`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if `v` is not `VmValue::Int32`.
fn extract_i32(v: Option<&VmValue>) -> OlangResult<i32> {
    if let Some(VmValue::Int32(n)) = v {
        Ok(*n)
    } else {
        Err(bc_err("olangrun", "expected int32 value"))
    }
}

/// Extracts an `i64` from `VmValue::Int64`, `VmValue::Nativeint`, or `VmValue::Int`.
///
/// # Arguments
/// * `v` - Candidate value.
///
/// # Returns
/// Extracted `i64`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on non-integer value.
fn extract_boxed_i64(v: Option<&VmValue>) -> OlangResult<i64> {
    if let Some(VmValue::Int64(n) | VmValue::Nativeint(n) | VmValue::Int(n)) = v {
        Ok(*n)
    } else {
        Err(bc_err("olangrun", "expected int64/nativeint value"))
    }
}

impl Vm {
    /// Dispatches extended Phase 4B standard and companion library builtins.
    ///
    /// # Arguments
    /// * `name` - Canonical builtin identifier.
    /// * `args` - Applied arguments.
    /// * `hooks` - Post-return continuation hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on unknown builtin, I/O failure, or type mismatch.
    pub(crate) fn invoke_extended_stdlib_builtin(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        if let Some(ffi_sym) = name.strip_prefix("ffi:") {
            return self.invoke_registered_ffi(ffi_sym, args, hooks);
        }
        if name.starts_with("Int32.") {
            return self.invoke_int32_builtin(name, args, hooks);
        }
        if name.starts_with("Int64.") || name.starts_with("Nativeint.") {
            return self.invoke_int64_nativeint_builtin(name, args, hooks);
        }
        if name.starts_with("Float.") {
            return self.invoke_float_builtin(name, args, hooks);
        }
        if name.starts_with("Gc.") {
            #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
            {
                return self.invoke_gc_builtin(name, hooks, args);
            }
            #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
            {
                return self.process_post_return_hooks(VmValue::Unit, hooks);
            }
        }
        if name.starts_with("Bigarray.") {
            #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
            {
                return self.invoke_bigarray_builtin(name, args, hooks);
            }
            #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
            {
                return Err(bc_err(
                    "olangrun",
                    format!("Bigarray op '{name}' unsupported on freestanding WASM"),
                ));
            }
        }
        if name.starts_with("Hashtbl.") {
            return self.invoke_hashtbl_builtin(name, args, hooks);
        }
        if name.starts_with("Buffer.")
            || name.starts_with("Dynarray.")
            || name.starts_with("Queue.")
            || name.starts_with("Stack.")
            || name.starts_with("Weak.")
        {
            return self.invoke_mutable_container_builtin(name, args, hooks);
        }
        if name.starts_with("In_channel.")
            || name.starts_with("Out_channel.")
            || name == "Stdlib.input_line"
            || name == "read_line"
            || name.starts_with("Format.")
            || name.starts_with("Printf.")
        {
            return self.invoke_channel_and_format_builtin(name, args, hooks);
        }
        self.invoke_system_and_rt_builtin(name, args, hooks)
    }

    /// Invokes a user-registered C FFI callback (`vm.register_ffi_primitive`).
    ///
    /// # Arguments
    /// * `sym` - C symbol name.
    /// * `args` - Call arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if `sym` has no callable handler or the callback fails.
    fn invoke_registered_ffi(
        &mut self,
        sym: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        let Some(&(_, cb)) = self.ffi_callbacks.get(sym) else {
            return Err(bc_err(
                "olangrun",
                format!("C FFI symbol '{sym}' has no registered host callback"),
            ));
        };
        let out = cb(args)?;
        self.process_post_return_hooks(out, hooks)
    }

    /// Executes `Int32.*` 32-bit two's-complement builtins.
    ///
    /// # Arguments
    /// * `name` - `Int32.*` builtin key.
    /// * `args` - Arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on type error.
    fn invoke_int32_builtin(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        let res = match name {
            "Int32.add" => {
                VmValue::Int32(extract_i32(args.first())?.wrapping_add(extract_i32(args.get(1))?))
            }
            "Int32.sub" => {
                VmValue::Int32(extract_i32(args.first())?.wrapping_sub(extract_i32(args.get(1))?))
            }
            "Int32.mul" => {
                VmValue::Int32(extract_i32(args.first())?.wrapping_mul(extract_i32(args.get(1))?))
            }
            "Int32.div" | "Int32.rem" => {
                let a = extract_i32(args.first())?;
                let b = extract_i32(args.get(1))?;
                if b == 0 {
                    return self.raise_exception(make_nullary_exn("Division_by_zero"));
                }
                let out = if name == "Int32.div" {
                    a.checked_div(b).unwrap_or(a)
                } else {
                    a.checked_rem(b).unwrap_or(0)
                };
                VmValue::Int32(out)
            }
            "Int32.neg" => VmValue::Int32(extract_i32(args.first())?.wrapping_neg()),
            "Int32.abs" => VmValue::Int32(extract_i32(args.first())?.wrapping_abs()),
            "Int32.succ" => VmValue::Int32(extract_i32(args.first())?.wrapping_add(1)),
            "Int32.pred" => VmValue::Int32(extract_i32(args.first())?.wrapping_sub(1)),
            "Int32.logand" => {
                VmValue::Int32(extract_i32(args.first())? & extract_i32(args.get(1))?)
            }
            "Int32.logor" => VmValue::Int32(extract_i32(args.first())? | extract_i32(args.get(1))?),
            "Int32.logxor" => {
                VmValue::Int32(extract_i32(args.first())? ^ extract_i32(args.get(1))?)
            }
            "Int32.shift_left" => {
                let sh = u32::try_from(extract_int(args.get(1))? & 31).unwrap_or(0);
                VmValue::Int32(extract_i32(args.first())?.wrapping_shl(sh))
            }
            "Int32.shift_right" => {
                let sh = u32::try_from(extract_int(args.get(1))? & 31).unwrap_or(0);
                VmValue::Int32(extract_i32(args.first())?.wrapping_shr(sh))
            }
            "Int32.shift_right_logical" => {
                let ua = u32::from_ne_bytes(extract_i32(args.first())?.to_ne_bytes());
                let sh = u32::try_from(extract_int(args.get(1))? & 31).unwrap_or(0);
                VmValue::Int32(i32::from_ne_bytes(ua.wrapping_shr(sh).to_ne_bytes()))
            }
            "Int32.of_int" => {
                let low = u32::try_from(
                    u64::from_ne_bytes(extract_int(args.first())?.to_ne_bytes()) & 0xFFFF_FFFF,
                )
                .unwrap_or(0);
                VmValue::Int32(i32::from_ne_bytes(low.to_ne_bytes()))
            }
            "Int32.to_int" => VmValue::Int(i64::from(extract_i32(args.first())?)),
            "Int32.of_float" => VmValue::Int32(truncate_f64_to_i32(extract_float(args.first())?)),
            "Int32.to_float" => VmValue::Float(f64::from(extract_i32(args.first())?)),
            "Int32.of_string" => {
                let s = extract_str(args.first())?;
                let Ok(v) = s.trim().replace('_', "").parse::<i32>() else {
                    return self.raise_exception(make_unary_exn(
                        "Failure",
                        VmValue::String(String::from("Int32.of_string")),
                    ));
                };
                VmValue::Int32(v)
            }
            "Int32.of_string_opt" => extract_str(args.first())?
                .trim()
                .replace('_', "")
                .parse::<i32>()
                .map_or_else(|_| make_none(), |v| make_some(VmValue::Int32(v))),
            "Int32.to_string" => VmValue::String(extract_i32(args.first())?.to_string()),
            _ => {
                return Err(bc_err(
                    "olangrun",
                    format!("unknown Int32 builtin '{name}'"),
                ));
            }
        };
        self.process_post_return_hooks(res, hooks)
    }

    /// Executes `Int64.*` and `Nativeint.*` 64-bit signed integer builtins.
    ///
    /// # Arguments
    /// * `name` - `Int64.*` or `Nativeint.*` builtin key.
    /// * `args` - Arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on type error.
    fn invoke_int64_nativeint_builtin(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        let is_native = name.starts_with("Nativeint.");
        let wrap = |v: i64| {
            if is_native {
                VmValue::Nativeint(v)
            } else {
                VmValue::Int64(v)
            }
        };
        let op = name.split_once('.').map_or(name, |(_, suffix)| suffix);
        let res = match op {
            "add" => {
                wrap(extract_boxed_i64(args.first())?.wrapping_add(extract_boxed_i64(args.get(1))?))
            }
            "sub" => {
                wrap(extract_boxed_i64(args.first())?.wrapping_sub(extract_boxed_i64(args.get(1))?))
            }
            "mul" => {
                wrap(extract_boxed_i64(args.first())?.wrapping_mul(extract_boxed_i64(args.get(1))?))
            }
            "div" | "rem" => {
                let a = extract_boxed_i64(args.first())?;
                let b = extract_boxed_i64(args.get(1))?;
                if b == 0 {
                    return self.raise_exception(make_nullary_exn("Division_by_zero"));
                }
                wrap(if op == "div" {
                    a.checked_div(b).unwrap_or(a)
                } else {
                    a.checked_rem(b).unwrap_or(0)
                })
            }
            "neg" => wrap(extract_boxed_i64(args.first())?.wrapping_neg()),
            "abs" => wrap(extract_boxed_i64(args.first())?.wrapping_abs()),
            "succ" => wrap(extract_boxed_i64(args.first())?.wrapping_add(1)),
            "pred" => wrap(extract_boxed_i64(args.first())?.wrapping_sub(1)),
            "logand" => wrap(extract_boxed_i64(args.first())? & extract_boxed_i64(args.get(1))?),
            "logor" => wrap(extract_boxed_i64(args.first())? | extract_boxed_i64(args.get(1))?),
            "logxor" => wrap(extract_boxed_i64(args.first())? ^ extract_boxed_i64(args.get(1))?),
            "shift_left" => {
                let sh = u32::try_from(extract_int(args.get(1))? & 63).unwrap_or(0);
                wrap(extract_boxed_i64(args.first())?.wrapping_shl(sh))
            }
            "shift_right" => {
                let sh = u32::try_from(extract_int(args.get(1))? & 63).unwrap_or(0);
                wrap(extract_boxed_i64(args.first())?.wrapping_shr(sh))
            }
            "shift_right_logical" => {
                let ua = u64::from_ne_bytes(extract_boxed_i64(args.first())?.to_ne_bytes());
                let sh = u32::try_from(extract_int(args.get(1))? & 63).unwrap_or(0);
                wrap(i64::from_ne_bytes(ua.wrapping_shr(sh).to_ne_bytes()))
            }
            "of_int" => wrap(extract_int(args.first())?),
            "to_int" => VmValue::Int(extract_boxed_i64(args.first())?),
            "of_int32" => wrap(i64::from(extract_i32(args.first())?)),
            "to_int32" => {
                let low = u32::try_from(
                    u64::from_ne_bytes(extract_boxed_i64(args.first())?.to_ne_bytes())
                        & 0xFFFF_FFFF,
                )
                .unwrap_or(0);
                VmValue::Int32(i32::from_ne_bytes(low.to_ne_bytes()))
            }
            "of_float" => wrap(truncate_f64_to_i64(extract_float(args.first())?)),
            "to_float" => VmValue::Float(lossless_i64_to_f64(extract_boxed_i64(args.first())?)),
            "of_string" => {
                let s = extract_str(args.first())?;
                let Ok(v) = s.trim().replace('_', "").parse::<i64>() else {
                    let lbl = if is_native {
                        "Nativeint.of_string"
                    } else {
                        "Int64.of_string"
                    };
                    return self.raise_exception(make_unary_exn(
                        "Failure",
                        VmValue::String(String::from(lbl)),
                    ));
                };
                wrap(v)
            }
            "of_string_opt" => extract_str(args.first())?
                .trim()
                .replace('_', "")
                .parse::<i64>()
                .map_or_else(|_| make_none(), |v| make_some(wrap(v))),
            "to_string" => VmValue::String(extract_boxed_i64(args.first())?.to_string()),
            _ => {
                return Err(bc_err(
                    "olangrun",
                    format!("unknown 64-bit builtin '{name}'"),
                ));
            }
        };
        self.process_post_return_hooks(res, hooks)
    }

    /// Executes `Float.*` builtins.
    ///
    /// # Arguments
    /// * `name` - `Float.*` builtin key.
    /// * `args` - Arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid argument types.
    fn invoke_float_builtin(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        let res = match name {
            "Float.neg" => VmValue::Float(-extract_float(args.first())?),
            "Float.abs" => VmValue::Float(extract_float(args.first())?.abs()),
            "Float.sin" => VmValue::Float(extract_float(args.first())?.sin()),
            "Float.cos" => VmValue::Float(extract_float(args.first())?.cos()),
            "Float.sqrt" => VmValue::Float(extract_float(args.first())?.sqrt()),
            "Float.floor" => VmValue::Float(extract_float(args.first())?.floor()),
            "Float.ceil" => VmValue::Float(extract_float(args.first())?.ceil()),
            "Float.trunc" => VmValue::Float(extract_float(args.first())?.trunc()),
            "Float.round" => VmValue::Float(extract_float(args.first())?.round()),
            "Float.is_nan" => VmValue::Bool(extract_float(args.first())?.is_nan()),
            "Float.is_infinite" => VmValue::Bool(extract_float(args.first())?.is_infinite()),
            "Float.is_finite" => VmValue::Bool(extract_float(args.first())?.is_finite()),
            "Float.equal" => {
                let a = extract_float(args.first())?;
                let b = extract_float(args.get(1))?;
                VmValue::Bool(
                    compare_f64(a, b, FloatNanPolicy::TotalOrder) == StructuralOrdering::Equal,
                )
            }
            "Float.Array.create" => {
                let Ok(n) = usize::try_from(extract_int(args.first())?) else {
                    return self.raise_invalid_arg("Float.Array.create");
                };
                VmValue::Array(self.alloc_heap(HeapCell::Array(vec![VmValue::Float(0.0); n])))
            }
            _ => {
                return Err(bc_err(
                    "olangrun",
                    format!("unknown Float builtin '{name}'"),
                ));
            }
        };
        self.process_post_return_hooks(res, hooks)
    }

    /// Executes `Gc.{minor, major, full_major, compact, stat, quick_stat, counters, minor_words, allocated_bytes, get, set}`.
    ///
    /// # Arguments
    /// * `name` - `Gc.*` builtin key.
    /// * `hooks` - Post-return hooks.
    /// * `args` - Arguments.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid `Gc.set` record.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    fn invoke_gc_builtin(
        &mut self,
        name: &str,
        hooks: &[PostReturnHook],
        args: &[VmValue],
    ) -> OlangResult<()> {
        let base_roots = self.transient_gc_roots.len();
        for v in args {
            collect_value_heap_refs(v, &mut self.transient_gc_roots);
        }
        collect_post_return_hooks_heap_refs(hooks, &mut self.transient_gc_roots);
        let res = match name {
            "Gc.minor" => {
                self.collect_garbage(GcCycleKind::Minor);
                VmValue::Unit
            }
            "Gc.major" => {
                self.collect_garbage(GcCycleKind::Major);
                VmValue::Unit
            }
            "Gc.major_slice" => {
                self.collect_garbage(GcCycleKind::Major);
                VmValue::Int(0)
            }
            "Gc.full_major" => {
                self.collect_garbage(GcCycleKind::FullMajor);
                VmValue::Unit
            }
            "Gc.compact" => {
                self.collect_garbage(GcCycleKind::Compact);
                VmValue::Unit
            }
            "Gc.stat" => {
                self.collect_garbage(GcCycleKind::Major);
                self.build_gc_stat_record()
            }
            "Gc.quick_stat" => self.build_gc_stat_record(),
            "Gc.counters" => {
                let st = self.state.heap.stats();
                VmValue::Tuple(vec![
                    VmValue::Float(lossless_i64_to_f64(
                        i64::try_from(st.minor_words).unwrap_or(i64::MAX),
                    )),
                    VmValue::Float(lossless_i64_to_f64(
                        i64::try_from(st.promoted_words).unwrap_or(i64::MAX),
                    )),
                    VmValue::Float(lossless_i64_to_f64(
                        i64::try_from(st.major_words).unwrap_or(i64::MAX),
                    )),
                ])
            }
            "Gc.minor_words" => {
                let mw = i64::try_from(self.state.heap.stats().minor_words).unwrap_or(i64::MAX);
                VmValue::Float(lossless_i64_to_f64(mw))
            }
            "Gc.allocated_bytes" => {
                let bytes = self.state.heap.stats().minor_words.saturating_mul(8);
                let signed = i64::try_from(bytes).unwrap_or(i64::MAX);
                VmValue::Float(lossless_i64_to_f64(signed))
            }
            "Gc.get" => self.build_gc_control_record(),
            "Gc.set" => {
                self.apply_gc_set_arg(args.first());
                VmValue::Unit
            }
            _ => {
                self.transient_gc_roots.truncate(base_roots);
                return Err(bc_err("olangrun", format!("unknown Gc builtin '{name}'")));
            }
        };
        self.transient_gc_roots.truncate(base_roots);
        self.process_post_return_hooks(res, hooks)
    }

    /// Applies a `Gc.control` record argument (if valid) to `self.state.heap`.
    ///
    /// # Arguments
    /// * `arg0` - First argument passed to `Gc.set`.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    fn apply_gc_set_arg(&mut self, arg0: Option<&VmValue>) {
        if let Some(&VmValue::Record(hid)) = arg0
            && let Some(m) = self.heap_record(hid).cloned()
        {
            let rd = |k: &str, d: i64| {
                if let Some(VmValue::Int(v)) = m.get(k) {
                    *v
                } else {
                    d
                }
            };
            let cur = *self.state.heap.control();
            self.state.heap.set_control(GcControl {
                minor_heap_size: rd("minor_heap_size", cur.minor_heap_size),
                major_heap_increment: rd("major_heap_increment", cur.major_heap_increment),
                space_overhead: rd("space_overhead", cur.space_overhead),
                verbose: rd("verbose", cur.verbose),
                max_overhead: rd("max_overhead", cur.max_overhead),
                stack_limit: rd("stack_limit", cur.stack_limit),
                allocation_policy: rd("allocation_policy", cur.allocation_policy),
                ..cur
            });
        }
    }

    /// Allocates a `Gc.stat` record reflecting `self.state.heap.stats()`.
    ///
    /// # Returns
    /// `VmValue::Record` matching `stdlib/gc.mli`'s 18-field `Gc.stat`.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    fn build_gc_stat_record(&mut self) -> VmValue {
        let st = *self.state.heap.stats();
        let to_i = |u: usize| VmValue::Int(i64::try_from(u).unwrap_or(i64::MAX));
        let to_i64 = |u: u64| VmValue::Int(i64::try_from(u).unwrap_or(i64::MAX));
        let to_f =
            |u: u64| VmValue::Float(lossless_i64_to_f64(i64::try_from(u).unwrap_or(i64::MAX)));
        let mut m = BTreeMap::new();
        m.insert(String::from("minor_words"), to_f(st.minor_words));
        m.insert(String::from("promoted_words"), to_f(st.promoted_words));
        m.insert(String::from("major_words"), to_f(st.major_words));
        m.insert(
            String::from("minor_collections"),
            to_i64(st.minor_collections),
        );
        m.insert(
            String::from("major_collections"),
            to_i64(st.major_collections),
        );
        m.insert(String::from("heap_words"), to_i(st.heap_words));
        m.insert(String::from("heap_chunks"), to_i(st.heap_chunks));
        m.insert(String::from("live_words"), to_i(st.live_words));
        m.insert(String::from("live_blocks"), to_i(st.live_blocks));
        m.insert(String::from("free_words"), to_i(st.free_words));
        m.insert(String::from("free_blocks"), to_i(st.free_blocks));
        m.insert(String::from("largest_free"), to_i(st.free_words));
        m.insert(String::from("fragments"), VmValue::Int(0));
        m.insert(String::from("compactions"), to_i64(st.compactions));
        m.insert(String::from("top_heap_words"), to_i(st.top_heap_words));
        m.insert(
            String::from("stack_size"),
            to_i(
                self.state
                    .frames
                    .len()
                    .saturating_add(self.state.stack.len()),
            ),
        );
        m.insert(
            String::from("forced_major_collections"),
            to_i64(st.forced_major_collections),
        );
        m.insert(String::from("live_stacks_words"), VmValue::Int(0));
        VmValue::Record(self.alloc_heap(HeapCell::Record(m)))
    }

    /// Allocates a `Gc.control` record reflecting `self.state.heap.control()`.
    ///
    /// # Returns
    /// `VmValue::Record` matching `Gc.control`.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    fn build_gc_control_record(&mut self) -> VmValue {
        let c = *self.state.heap.control();
        let mut m = BTreeMap::new();
        for (k, v) in [
            ("minor_heap_size", c.minor_heap_size),
            ("major_heap_increment", c.major_heap_increment),
            ("space_overhead", c.space_overhead),
            ("verbose", c.verbose),
            ("max_overhead", c.max_overhead),
            ("stack_limit", c.stack_limit),
            ("allocation_policy", c.allocation_policy),
            ("window_size", c.window_size),
            ("custom_major_ratio", c.custom_major_ratio),
            ("custom_minor_ratio", c.custom_minor_ratio),
            ("custom_minor_max_size", c.custom_minor_max_size),
        ] {
            m.insert(k.to_owned(), VmValue::Int(v));
        }
        VmValue::Record(self.alloc_heap(HeapCell::Record(m)))
    }

    /// Dispatches `Oo`, `Obj`, `Sys`, `Filename`, `Lexing`, `Marshal`, `Domain`, `Unix`, `Digest`, `Printexc`, `Str`, `Dynlink`, and `olang-rt` builtins.
    ///
    /// # Arguments
    /// * `name` - Builtin key.
    /// * `args` - Arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on unknown primitive or invalid arguments.
    fn invoke_system_and_rt_builtin(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        if name.starts_with("Filename.") {
            #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
            {
                return self.invoke_filename_builtin(name, args, hooks);
            }
            #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
            {
                return Err(bc_err(
                    "olangrun",
                    format!("Filename op '{name}' unsupported on freestanding WASM"),
                ));
            }
        }
        if name.starts_with("Lexing.") {
            #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
            {
                return self.invoke_lexing_builtin(name, args, hooks);
            }
            #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
            {
                return Err(bc_err(
                    "olangrun",
                    format!("Lexing op '{name}' unsupported on freestanding WASM"),
                ));
            }
        }
        if name.starts_with("Marshal.") {
            #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
            {
                return self.invoke_marshal_builtin(name, args, hooks);
            }
            #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
            {
                return Err(bc_err(
                    "olangrun",
                    format!("Marshal op '{name}' unsupported on freestanding WASM"),
                ));
            }
        }
        if name.starts_with("Oo.") || name.starts_with("Obj.") {
            #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
            {
                return self.invoke_oo_obj_builtin(name, args, hooks);
            }
            #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
            {
                return Err(bc_err(
                    "olangrun",
                    format!("Obj op '{name}' unsupported on freestanding WASM"),
                ));
            }
        }
        self.invoke_sys_unix_domain_misc_builtin(name, args, hooks)
    }

    /// Executes `Oo.{id, copy}` and `Obj.*` reflection builtins.
    ///
    /// # Arguments
    /// * `name` - `Oo.*` or `Obj.*` builtin key.
    /// * `args` - Arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid object value.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    fn invoke_oo_obj_builtin(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        let v = args.first().cloned().unwrap_or(VmValue::Unit);
        let res = match name {
            "Oo.id" => {
                let VmValue::Object { oid, .. } = v else {
                    return Err(bc_err("olangrun", "Oo.id expected object"));
                };
                VmValue::Int(i64::try_from(oid).unwrap_or(i64::MAX))
            }
            "Oo.copy" => {
                let VmValue::Object {
                    class_id,
                    fields,
                    methods,
                    ..
                } = v
                else {
                    return Err(bc_err("olangrun", "Oo.copy expected object"));
                };
                let cloned_fields = self.heap_record(fields).cloned().unwrap_or_default();
                let new_fields = self.alloc_heap(HeapCell::Record(cloned_fields));
                let oid = self.fresh_object_id();
                VmValue::Object {
                    class_id,
                    oid,
                    fields: new_fields,
                    methods,
                }
            }
            _ => return self.invoke_obj_reflection_builtin(name, v, hooks),
        };
        self.process_post_return_hooks(res, hooks)
    }

    /// Executes `Obj.*` and `Obj.Extension_constructor.*` reflection builtins.
    ///
    /// # Arguments
    /// * `name` - `Obj.*` builtin key.
    /// * `v` - First argument value.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on unknown `Obj` builtin.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    fn invoke_obj_reflection_builtin(
        &mut self,
        name: &str,
        v: VmValue,
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        let is_imm = matches!(
            v,
            VmValue::Unit
                | VmValue::Bool(_)
                | VmValue::Int(_)
                | VmValue::Char(_)
                | VmValue::Variant { payload: None, .. }
        );
        let res = match name {
            "Obj.field0" => self.extract_obj_field0(v),
            "Obj.is_int" => VmValue::Bool(is_imm),
            "Obj.is_block" => VmValue::Bool(!is_imm),
            "Obj.tag" => VmValue::Int(classify_obj_tag(&v)),
            "Obj.size" => VmValue::Int(i64::try_from(self.classify_obj_size(&v)).unwrap_or(0)),
            "Obj.ext_of_val" => {
                if let VmValue::ExtCtor { tag, id } | VmValue::ExtVariant { tag, id, .. } = v {
                    VmValue::ExtCtor { tag, id }
                } else if let VmValue::Variant { tag, .. } = v {
                    let id = canonical_builtin_ext_id(&tag).unwrap_or(ExtCtorId(0));
                    VmValue::ExtCtor { tag, id }
                } else {
                    return self.raise_invalid_arg("Obj.Extension_constructor.of_val");
                }
            }
            "Obj.ext_name" => {
                if let VmValue::ExtCtor { tag, .. } | VmValue::ExtVariant { tag, .. } = v {
                    VmValue::String(tag)
                } else {
                    VmValue::String(String::new())
                }
            }
            "Obj.ext_id" => {
                if let VmValue::ExtCtor { id, .. } | VmValue::ExtVariant { id, .. } = v {
                    VmValue::Int(i64::try_from(id.0).unwrap_or(0))
                } else {
                    VmValue::Int(0)
                }
            }
            _ => return Err(bc_err("olangrun", format!("unknown Oo/Obj op '{name}'"))),
        };
        self.process_post_return_hooks(res, hooks)
    }

    /// Extracts field `0` of a block [`VmValue`] for `Obj.field0`.
    ///
    /// # Arguments
    /// * `v` - Candidate block value.
    ///
    /// # Returns
    /// First field value, or `VmValue::Unit` on immediates.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    fn extract_obj_field0(&self, v: VmValue) -> VmValue {
        if let VmValue::Record(hid) = v {
            self.heap_record(hid)
                .and_then(|m| m.values().next().cloned())
                .unwrap_or(VmValue::Unit)
        } else if let VmValue::Tuple(t) = v {
            t.first().cloned().unwrap_or(VmValue::Unit)
        } else if let VmValue::Variant {
            payload: Some(p), ..
        }
        | VmValue::ExtVariant {
            payload: Some(p), ..
        } = v
        {
            *p
        } else {
            VmValue::Unit
        }
    }

    /// Computes OCaml block arity (`Obj.size`) for `v`.
    ///
    /// # Arguments
    /// * `v` - Inspected [`VmValue`].
    ///
    /// # Returns
    /// Logical word/field count.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    fn classify_obj_size(&self, v: &VmValue) -> usize {
        if let VmValue::Tuple(t) = v {
            t.len()
        } else if let VmValue::Record(h) = v {
            self.heap_record(*h).map_or(0, BTreeMap::len)
        } else if let VmValue::Array(h) = v {
            self.heap_array(*h).map_or(0, <[VmValue]>::len)
        } else if matches!(
            v,
            VmValue::Variant {
                payload: Some(_),
                ..
            } | VmValue::ExtVariant { payload: None, .. }
        ) {
            1
        } else if matches!(
            v,
            VmValue::ExtVariant {
                payload: Some(_),
                ..
            }
        ) {
            2
        } else {
            0
        }
    }
}

/// Computes the OCaml runtime `Obj.tag` integer for `v`.
///
/// # Arguments
/// * `v` - Inspected [`VmValue`].
///
/// # Returns
/// OCaml runtime tag (`1000` for `int`, `246` for `lazy`, `247` for closure, `248` for object/exn, `252` for string, `253` for float, `255` for custom, `0` for block).
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
const fn classify_obj_tag(v: &VmValue) -> i64 {
    match v {
        VmValue::Unit
        | VmValue::Bool(_)
        | VmValue::Int(_)
        | VmValue::Char(_)
        | VmValue::Variant { payload: None, .. } => 1000,
        VmValue::Lazy(_) => 246,
        VmValue::Closure { .. } | VmValue::Builtin { .. } | VmValue::PrintfAccum { .. } => 247,
        VmValue::Object { .. } | VmValue::ExtCtor { .. } | VmValue::ExtVariant { .. } => 248,
        VmValue::String(_) | VmValue::Bytes(_) => 252,
        VmValue::Float(_) => 253,
        VmValue::Int32(_) | VmValue::Int64(_) | VmValue::Nativeint(_) => 255,
        VmValue::Tuple(_)
        | VmValue::Variant {
            payload: Some(_), ..
        }
        | VmValue::Record(_)
        | VmValue::Array(_)
        | VmValue::Continuation(_)
        | VmValue::ShallowCont(_)
        | VmValue::Module(_) => 0,
    }
}

/// Extends `Array.*` and `Bytes.*` operations invoked via `Vm::invoke_array_bytes_builtin`.
///
/// # Arguments
/// * `vm` - Mutable [`Vm`].
/// * `name` - Builtin key.
/// * `args` - Arguments.
/// * `hooks` - Post-return hooks.
///
/// # Returns
/// `Ok(true)` if `name` matched and executed an extra `Array`/`Bytes` helper, else `Ok(false)`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] when the matched builtin encounters a type or bounds error.
fn try_invoke_extra_array_bytes_builtin(
    vm: &mut Vm,
    name: &str,
    args: &[VmValue],
    hooks: &[PostReturnHook],
) -> OlangResult<bool> {
    match name {
        "Array.copy" => {
            let Some(&VmValue::Array(hid)) = args.first() else {
                return Err(bc_err("olangrun", "Array.copy expected array"));
            };
            let elems = vm.heap_array(hid).unwrap_or(&[]).to_vec();
            let nhid = vm.alloc_heap(HeapCell::Array(elems));
            vm.process_post_return_hooks(VmValue::Array(nhid), hooks)?;
            Ok(true)
        }
        "Array.sub" => {
            let Some(&VmValue::Array(hid)) = args.first() else {
                return Err(bc_err("olangrun", "Array.sub expected array"));
            };
            let pos = usize::try_from(extract_int(args.get(1))?).ok();
            let len = usize::try_from(extract_int(args.get(2))?).ok();
            let sub_opt = pos
                .zip(len)
                .and_then(|(p, l)| p.checked_add(l).map(|e| (p, e)))
                .and_then(|(p, e)| vm.heap_array(hid)?.get(p..e))
                .map(<[VmValue]>::to_vec);
            let Some(sub) = sub_opt else {
                vm.raise_invalid_arg("Array.sub")?;
                return Ok(true);
            };
            let nhid = vm.alloc_heap(HeapCell::Array(sub));
            vm.process_post_return_hooks(VmValue::Array(nhid), hooks)?;
            Ok(true)
        }
        "Array.append" => {
            let (Some(&VmValue::Array(h1)), Some(&VmValue::Array(h2))) =
                (args.first(), args.get(1))
            else {
                return Err(bc_err("olangrun", "Array.append expected arrays"));
            };
            let mut v = vm.heap_array(h1).unwrap_or(&[]).to_vec();
            v.extend_from_slice(vm.heap_array(h2).unwrap_or(&[]));
            let nhid = vm.alloc_heap(HeapCell::Array(v));
            vm.process_post_return_hooks(VmValue::Array(nhid), hooks)?;
            Ok(true)
        }
        "Array.to_list" => {
            let Some(&VmValue::Array(hid)) = args.first() else {
                return Err(bc_err("olangrun", "Array.to_list expected array"));
            };
            let elems = vm.heap_array(hid).unwrap_or(&[]).to_vec();
            vm.process_post_return_hooks(slice_to_ocaml_list(&elems), hooks)?;
            Ok(true)
        }
        "Array.of_list" => {
            let elems =
                collect_list_elements(args.first().unwrap_or(&VmValue::Unit)).unwrap_or_default();
            let nhid = vm.alloc_heap(HeapCell::Array(elems));
            vm.process_post_return_hooks(VmValue::Array(nhid), hooks)?;
            Ok(true)
        }
        "Bytes.make" => {
            let Ok(n) = usize::try_from(extract_int(args.first())?) else {
                vm.raise_invalid_arg("Bytes.make")?;
                return Ok(true);
            };
            let ch = extract_char(args.get(1))?;
            let nhid = vm.alloc_heap(HeapCell::Bytes(vec![ch; n]));
            vm.process_post_return_hooks(VmValue::Bytes(nhid), hooks)?;
            Ok(true)
        }
        "Bytes.copy" => {
            let Some(&VmValue::Bytes(hid)) = args.first() else {
                return Err(bc_err("olangrun", "Bytes.copy expected bytes"));
            };
            let bs = vm.heap_bytes(hid).unwrap_or(&[]).to_vec();
            let nhid = vm.alloc_heap(HeapCell::Bytes(bs));
            vm.process_post_return_hooks(VmValue::Bytes(nhid), hooks)?;
            Ok(true)
        }
        "Bytes.sub_string" => {
            let Some(&VmValue::Bytes(hid)) = args.first() else {
                return Err(bc_err("olangrun", "Bytes.sub_string expected bytes"));
            };
            let pos = usize::try_from(extract_int(args.get(1))?).ok();
            let len = usize::try_from(extract_int(args.get(2))?).ok();
            let s_opt = pos
                .zip(len)
                .and_then(|(p, l)| p.checked_add(l).map(|e| (p, e)))
                .and_then(|(p, e)| vm.heap_bytes(hid)?.get(p..e))
                .map(|sl| String::from_utf8_lossy(sl).into_owned());
            let Some(s) = s_opt else {
                vm.raise_invalid_arg("Bytes.sub_string")?;
                return Ok(true);
            };
            vm.process_post_return_hooks(VmValue::String(s), hooks)?;
            Ok(true)
        }
        _ => Ok(false),
    }
}
