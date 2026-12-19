// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Runtime execution of OCaml 5.5 standard and companion library builtins.
//!
//! Dispatches `Int32`, `Int64`, `Nativeint`, `Float`, `Hashtbl`, `Buffer`, `Queue`, `Stack`,
//! `Dynarray`, `Bigarray`, `Gc`, `Oo`, `Obj`, `Sys`, `Filename`, `Lexing`, `Marshal`,
//! `In_channel`, `Out_channel`, `Format`, `Domain`, `Unix`, `Weak`, `Digest`, `Printexc`, `Str`,
//! `Dynlink`, and `olang-rt` FFI bridges.

use std::collections::BTreeMap;
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use std::path::{Path, PathBuf};

use olang_error::OlangResult;
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use olang_rt::marshal::encode_small_header;
use olang_rt::{
    compare::{FloatNanPolicy, StructuralOrdering, compare_f64},
    marshal::marshal_data_size,
};
use sha2::{Digest as _, Sha256};

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use crate::bytecode::BytecodeArtifact;
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use crate::gc::{ExtCtorId, GcControl, GcCycleKind, canonical_builtin_ext_id};
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use crate::vm::{BigarrayCell, VmInChannel, VmOutChannel};
use crate::{
    bytecode::bc_err,
    gc::{
        collect_frame_heap_refs, collect_handler_heap_refs, collect_post_return_hooks_heap_refs,
        collect_value_heap_refs, lossless_i64_to_f64, seeded_structural_hash, truncate_f64_to_i32,
        truncate_f64_to_i64,
    },
    vm::{
        HeapCell, HeapId, PostReturnHook, PrintfDest, Vm, VmValue, collect_list_elements,
        extract_char, extract_float, extract_int, extract_str, format_ocaml_float,
        make_nullary_exn, make_unary_exn, parse_printf_format,
    },
};

/// Magic prefix of portable bytecode `Marshal.to_string` envelopes following the 20-byte `olang-rt` header.
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
const BC_MARSHAL_TAG: &[u8; 4] = b"OBCM";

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

    /// Executes `Bigarray.{Array0, Array1, Array2, Array3, Genarray}` multi-dimensional builtins.
    ///
    /// # Arguments
    /// * `name` - `Bigarray.*` builtin key.
    /// * `args` - Arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid handle or dimension type.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    fn invoke_bigarray_builtin(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        let default_elem = |kind_arg: Option<&VmValue>| {
            if kind_arg == Some(&VmValue::Int(0)) {
                VmValue::Float(0.0)
            } else if kind_arg == Some(&VmValue::Int(2)) {
                VmValue::Char(0)
            } else {
                VmValue::Int(0)
            }
        };
        let is_fortran = |layout_arg: Option<&VmValue>| layout_arg == Some(&VmValue::Int(1));

        match name {
            "Bigarray.Array0.create" => {
                let cell = BigarrayCell {
                    dims: Vec::new(),
                    fortran_layout: is_fortran(args.get(1)),
                    data: vec![default_elem(args.first())],
                };
                let hid = self.alloc_heap(HeapCell::Bigarray(cell));
                self.process_post_return_hooks(VmValue::Array(hid), hooks)
            }
            "Bigarray.Array1.create" => {
                let Ok(d1) = usize::try_from(extract_int(args.get(2))?) else {
                    return self.raise_invalid_arg("Bigarray.create: negative dimension");
                };
                let cell = BigarrayCell {
                    dims: vec![d1],
                    fortran_layout: is_fortran(args.get(1)),
                    data: vec![default_elem(args.first()); d1],
                };
                let hid = self.alloc_heap(HeapCell::Bigarray(cell));
                self.process_post_return_hooks(VmValue::Array(hid), hooks)
            }
            "Bigarray.Array2.create" => {
                let (Ok(d1), Ok(d2)) = (
                    usize::try_from(extract_int(args.get(2))?),
                    usize::try_from(extract_int(args.get(3))?),
                ) else {
                    return self.raise_invalid_arg("Bigarray.create: negative dimension");
                };
                let total = d1.saturating_mul(d2);
                let cell = BigarrayCell {
                    dims: vec![d1, d2],
                    fortran_layout: is_fortran(args.get(1)),
                    data: vec![default_elem(args.first()); total],
                };
                let hid = self.alloc_heap(HeapCell::Bigarray(cell));
                self.process_post_return_hooks(VmValue::Array(hid), hooks)
            }
            "Bigarray.Array3.create" => {
                let (Ok(d1), Ok(d2), Ok(d3)) = (
                    usize::try_from(extract_int(args.get(2))?),
                    usize::try_from(extract_int(args.get(3))?),
                    usize::try_from(extract_int(args.get(4))?),
                ) else {
                    return self.raise_invalid_arg("Bigarray.create: negative dimension");
                };
                let total = d1.saturating_mul(d2).saturating_mul(d3);
                let cell = BigarrayCell {
                    dims: vec![d1, d2, d3],
                    fortran_layout: is_fortran(args.get(1)),
                    data: vec![default_elem(args.first()); total],
                };
                let hid = self.alloc_heap(HeapCell::Bigarray(cell));
                self.process_post_return_hooks(VmValue::Array(hid), hooks)
            }
            "Bigarray.Genarray.create" => {
                let Some(&VmValue::Array(dhid)) = args.get(2) else {
                    return Err(bc_err("olangrun", "Genarray.create expected int array"));
                };
                let raw_dims = self.heap_array(dhid).unwrap_or(&[]).to_vec();
                let mut dims = Vec::with_capacity(raw_dims.len());
                let mut total: usize = 1;
                for dv in &raw_dims {
                    let Ok(d) = usize::try_from(extract_int(Some(dv))?) else {
                        return self.raise_invalid_arg("Bigarray.create: negative dimension");
                    };
                    dims.push(d);
                    total = total.saturating_mul(d);
                }
                let cell = BigarrayCell {
                    dims,
                    fortran_layout: is_fortran(args.get(1)),
                    data: vec![default_elem(args.first()); total],
                };
                let hid = self.alloc_heap(HeapCell::Bigarray(cell));
                self.process_post_return_hooks(VmValue::Array(hid), hooks)
            }
            _ => self.invoke_bigarray_access_builtin(name, args, hooks),
        }
    }

    /// Executes `Bigarray` dimension queries, `fill`, `get`, and `set` with C/Fortran bounds checking.
    ///
    /// # Arguments
    /// * `name` - `Bigarray.*` builtin key.
    /// * `args` - Arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid handle.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    fn invoke_bigarray_access_builtin(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        let Some(&VmValue::Array(hid)) = args.first() else {
            return Err(bc_err("olangrun", "Bigarray expected handle"));
        };
        let Some(HeapCell::Bigarray(ba_snap)) = self.get_heap(hid).cloned() else {
            return Err(bc_err("olangrun", "expected Bigarray heap cell"));
        };
        if name == "Bigarray.fill" {
            let val = args.get(1).cloned().unwrap_or(VmValue::Unit);
            let _ = self.heap_array_mut(hid).map(|data| data.fill(val));
            return self.process_post_return_hooks(VmValue::Unit, hooks);
        }
        match name {
            "Bigarray.Genarray.num_dims" => {
                let n = i64::try_from(ba_snap.dims.len()).unwrap_or(0);
                self.process_post_return_hooks(VmValue::Int(n), hooks)
            }
            "Bigarray.Genarray.dims" => {
                let dvec: Vec<VmValue> = ba_snap
                    .dims
                    .iter()
                    .map(|&d| VmValue::Int(i64::try_from(d).unwrap_or(0)))
                    .collect();
                let dhid = self.alloc_heap(HeapCell::Array(dvec));
                self.process_post_return_hooks(VmValue::Array(dhid), hooks)
            }
            "Bigarray.Genarray.nth_dim" => {
                let Ok(k) = usize::try_from(extract_int(args.get(1))?) else {
                    return self.raise_invalid_arg("Bigarray.nth_dim");
                };
                let Some(&d) = ba_snap.dims.get(k) else {
                    return self.raise_invalid_arg("Bigarray.nth_dim");
                };
                self.process_post_return_hooks(VmValue::Int(i64::try_from(d).unwrap_or(0)), hooks)
            }
            "Bigarray.Array1.dim" | "Bigarray.Array2.dim1" => {
                let d = ba_snap.dims.first().copied().unwrap_or(0);
                self.process_post_return_hooks(VmValue::Int(i64::try_from(d).unwrap_or(0)), hooks)
            }
            "Bigarray.Array2.dim2" => {
                let d = ba_snap.dims.get(1).copied().unwrap_or(0);
                self.process_post_return_hooks(VmValue::Int(i64::try_from(d).unwrap_or(0)), hooks)
            }
            "Bigarray.Array3.dim3" => {
                let d = ba_snap.dims.get(2).copied().unwrap_or(0);
                self.process_post_return_hooks(VmValue::Int(i64::try_from(d).unwrap_or(0)), hooks)
            }
            _ => self.invoke_bigarray_get_set(name, hid, &ba_snap, args, hooks),
        }
    }

    /// Computes linear offset into `ba` and performs `get` or `set` across 0D..ND `Bigarray`s.
    ///
    /// # Arguments
    /// * `name` - `Bigarray.*.get` or `Bigarray.*.set`.
    /// * `hid` - [`HeapId`] of `ba`.
    /// * `ba` - Cloned [`BigarrayCell`] metadata.
    /// * `args` - Arguments (`[ba, coords..., (val)]`).
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid coordinate types.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    fn invoke_bigarray_get_set(
        &mut self,
        name: &str,
        hid: HeapId,
        ba: &BigarrayCell,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        let is_set = name.rsplit_once('.').is_some_and(|(_, op)| op == "set");
        let coords: Vec<i64> = if name.starts_with("Bigarray.Genarray.") {
            let Some(&VmValue::Array(chid)) = args.get(1) else {
                return Err(bc_err("olangrun", "Genarray expected int array coords"));
            };
            let slice = self.heap_array(chid).unwrap_or(&[]).to_vec();
            let mut v = Vec::with_capacity(slice.len());
            for c in &slice {
                v.push(extract_int(Some(c))?);
            }
            v
        } else if name.starts_with("Bigarray.Array0.") {
            Vec::new()
        } else {
            let end = if is_set {
                args.len().saturating_sub(1)
            } else {
                args.len()
            };
            let mut v = Vec::new();
            for c in args.get(1..end).unwrap_or(&[]) {
                v.push(extract_int(Some(c))?);
            }
            v
        };
        if coords.len() != ba.dims.len() {
            return self.raise_invalid_arg("Bigarray: wrong number of indices");
        }
        let mut flat: usize = 0;
        for (&raw_c, &dim) in coords.iter().zip(ba.dims.iter()) {
            let adj = if ba.fortran_layout {
                raw_c.checked_sub(1).unwrap_or(-1)
            } else {
                raw_c
            };
            let Ok(u_idx) = usize::try_from(adj) else {
                return self.raise_invalid_arg("index out of bounds");
            };
            if u_idx >= dim {
                return self.raise_invalid_arg("index out of bounds");
            }
            flat = flat.saturating_mul(dim).saturating_add(u_idx);
        }
        if is_set {
            let rhs = args.last().cloned().unwrap_or(VmValue::Unit);
            let _ = self
                .heap_array_mut(hid)
                .and_then(|data| data.get_mut(flat))
                .map(|slot| *slot = rhs);
            self.process_post_return_hooks(VmValue::Unit, hooks)
        } else {
            let val = ba.data.get(flat).cloned().unwrap_or(VmValue::Unit);
            self.process_post_return_hooks(val, hooks)
        }
    }

    /// Executes polymorphic `Hashtbl.*` builtins (backed by an association-list array cell + `olang-rt` Murmur3 hash).
    ///
    /// # Arguments
    /// * `name` - `Hashtbl.*` builtin key.
    /// * `args` - Arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid table handle.
    fn invoke_hashtbl_builtin(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        match name {
            "Hashtbl.hash" => {
                let v = args.first().unwrap_or(&VmValue::Unit);
                let h = seeded_structural_hash(0, v, &self.state.heap);
                self.process_post_return_hooks(VmValue::Int(h), hooks)
            }
            "Hashtbl.seeded_hash" => {
                let seed = u32::try_from(extract_int(args.first())? & 0xFFFF_FFFF).unwrap_or(0);
                let v = args.get(1).unwrap_or(&VmValue::Unit);
                let h = seeded_structural_hash(seed, v, &self.state.heap);
                self.process_post_return_hooks(VmValue::Int(h), hooks)
            }
            "Hashtbl.create" => {
                let hid = self.alloc_heap(HeapCell::Array(Vec::new()));
                self.process_post_return_hooks(VmValue::Array(hid), hooks)
            }
            _ => self.invoke_hashtbl_table_op(name, args, hooks),
        }
    }

    /// Executes `Hashtbl.{clear, add, replace, find, find_opt, find_all, mem, remove, length, to_seq_keys}`.
    ///
    /// # Arguments
    /// * `name` - `Hashtbl.*` operation.
    /// * `args` - `[tbl, ...]`.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid handle or functional key comparison.
    fn invoke_hashtbl_table_op(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        let Some(&VmValue::Array(hid)) = args.first() else {
            return Err(bc_err("olangrun", "Hashtbl expected table handle"));
        };
        let Some(entries) = self.heap_array(hid).map(<[VmValue]>::to_vec) else {
            return Err(bc_err("olangrun", "Hashtbl expected array cell"));
        };
        let key = args.get(1).cloned().unwrap_or(VmValue::Unit);
        match name {
            "Hashtbl.clear" => {
                let _ = self.heap_array_mut(hid).map(Vec::clear);
                self.process_post_return_hooks(VmValue::Unit, hooks)
            }
            "Hashtbl.length" => {
                let n = i64::try_from(entries.len()).unwrap_or(0);
                self.process_post_return_hooks(VmValue::Int(n), hooks)
            }
            "Hashtbl.add" => {
                let val = args.get(2).cloned().unwrap_or(VmValue::Unit);
                let _ = self
                    .heap_array_mut(hid)
                    .map(|v| v.push(VmValue::Tuple(vec![key, val])));
                self.process_post_return_hooks(VmValue::Unit, hooks)
            }
            "Hashtbl.replace" => {
                let val = args.get(2).cloned().unwrap_or(VmValue::Unit);
                let hit = self.find_last_matching_key(&entries, &key)?;
                let pair = VmValue::Tuple(vec![key, val]);
                let _ = self.heap_array_mut(hid).map(|v| {
                    if let Some(slot) = hit.and_then(|(idx, _)| v.get_mut(idx)) {
                        *slot = pair;
                    } else {
                        v.push(pair);
                    }
                });
                self.process_post_return_hooks(VmValue::Unit, hooks)
            }
            "Hashtbl.remove" => {
                if let Some((idx, _)) = self.find_last_matching_key(&entries, &key)? {
                    let _ = self.heap_array_mut(hid).map(|v| v.remove(idx));
                }
                self.process_post_return_hooks(VmValue::Unit, hooks)
            }
            "Hashtbl.mem" => {
                let hit = self.find_last_matching_key(&entries, &key)?.is_some();
                self.process_post_return_hooks(VmValue::Bool(hit), hooks)
            }
            "Hashtbl.find" => {
                let Some((_, val)) = self.find_last_matching_key(&entries, &key)? else {
                    return self.raise_exception(make_nullary_exn("Not_found"));
                };
                self.process_post_return_hooks(val, hooks)
            }
            "Hashtbl.find_opt" => {
                let out = self
                    .find_last_matching_key(&entries, &key)?
                    .map_or_else(make_none, |(_, val)| make_some(val));
                self.process_post_return_hooks(out, hooks)
            }
            "Hashtbl.find_all" => {
                let mut vals = Vec::new();
                for entry in entries.iter().rev() {
                    if let Some((k, v)) = extract_kv_pair(entry)
                        && self.values_ieee_equal(k, &key)?
                    {
                        vals.push(v.clone());
                    }
                }
                self.process_post_return_hooks(slice_to_ocaml_list(&vals), hooks)
            }
            "Hashtbl.to_seq_keys" => {
                let keys: Vec<VmValue> = entries
                    .iter()
                    .filter_map(|e| extract_kv_pair(e).map(|(k, _)| k.clone()))
                    .collect();
                self.process_post_return_hooks(slice_to_ocaml_list(&keys), hooks)
            }
            _ => Err(bc_err(
                "olangrun",
                format!("unknown Hashtbl builtin '{name}'"),
            )),
        }
    }

    /// Finds the most-recently-inserted matching `(index, value)` in `entries` using OCaml structural equality.
    ///
    /// # Arguments
    /// * `entries` - `(key, val)` tuple slice.
    /// * `key` - Lookup key.
    ///
    /// # Returns
    /// `Ok(Some((index, val)))` on hit, `Ok(None)` on miss.
    ///
    /// # Errors
    /// Propagates functional comparison faults.
    fn find_last_matching_key(
        &self,
        entries: &[VmValue],
        key: &VmValue,
    ) -> OlangResult<Option<(usize, VmValue)>> {
        for rev_off in 0..entries.len() {
            let idx = entries.len().saturating_sub(1).saturating_sub(rev_off);
            if let Some((k, v)) = entries.get(idx).and_then(extract_kv_pair)
                && self.values_ieee_equal(k, key)?
            {
                return Ok(Some((idx, v.clone())));
            }
        }
        Ok(None)
    }

    /// Executes `Buffer.*`, `Dynarray.*`, `Queue.*`, `Stack.*`, and `Weak.*` mutable container builtins.
    ///
    /// # Arguments
    /// * `name` - Builtin key.
    /// * `args` - Arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid container handle.
    fn invoke_mutable_container_builtin(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        if name.starts_with("Buffer.") {
            return self.invoke_buffer_builtin(name, args, hooks);
        }
        if name.starts_with("Weak.") {
            #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
            {
                return self.invoke_weak_builtin(name, args, hooks);
            }
            #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
            {
                return Err(bc_err(
                    "olangrun",
                    format!("Weak op '{name}' unsupported on freestanding WASM"),
                ));
            }
        }
        if name == "Dynarray.create" {
            let hid = self.alloc_heap(HeapCell::Array(Vec::new()));
            return self.process_post_return_hooks(VmValue::Array(hid), hooks);
        }
        if name == "Queue.add" || name == "Stack.push" {
            // Queue.add / Stack.push take `(elem, container)`!
            let elem = args.first().cloned().unwrap_or(VmValue::Unit);
            let Some(&VmValue::Array(hid)) = args.get(1) else {
                return Err(bc_err("olangrun", "Queue/Stack expected container"));
            };
            let _ = self.heap_array_mut(hid).map(|v| v.push(elem));
            return self.process_post_return_hooks(VmValue::Unit, hooks);
        }
        let Some(&VmValue::Array(hid)) = args.first() else {
            return Err(bc_err(
                "olangrun",
                "container builtin expected array handle",
            ));
        };
        self.invoke_dynarray_queue_stack_op(name, hid, args, hooks)
    }

    /// Executes `Dynarray`, `Queue.take`/`peek`, and `Stack.top` operations on `hid`.
    ///
    /// # Arguments
    /// * `name` - Builtin key.
    /// * `hid` - Backing [`HeapId`].
    /// * `args` - Arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on unknown operation.
    fn invoke_dynarray_queue_stack_op(
        &mut self,
        name: &str,
        hid: HeapId,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        let res = match name {
            "Dynarray.is_empty" => {
                VmValue::Bool(self.heap_array(hid).is_none_or(<[VmValue]>::is_empty))
            }
            "Dynarray.clear" => {
                let _ = self.heap_array_mut(hid).map(Vec::clear);
                VmValue::Unit
            }
            "Dynarray.add_last" => {
                let elem = args.get(1).cloned().unwrap_or(VmValue::Unit);
                let _ = self.heap_array_mut(hid).map(|v| v.push(elem));
                VmValue::Unit
            }
            "Dynarray.pop_last" => {
                let popped = self.heap_array_mut(hid).and_then(Vec::pop);
                let Some(v) = popped else {
                    return self.raise_exception(make_nullary_exn("Empty"));
                };
                v
            }
            "Dynarray.pop_last_opt" => self
                .heap_array_mut(hid)
                .and_then(Vec::pop)
                .map_or_else(make_none, make_some),
            "Stack.top" => {
                let Some(v) = self.heap_array(hid).and_then(|s| s.last().cloned()) else {
                    return self.raise_exception(make_nullary_exn("Empty"));
                };
                v
            }
            "Stack.top_opt" => self
                .heap_array(hid)
                .and_then(|s| s.last().cloned())
                .map_or_else(make_none, make_some),
            "Queue.take" => {
                let Some(v) = self.heap_array_mut(hid).and_then(pop_front_vec) else {
                    return self.raise_exception(make_nullary_exn("Empty"));
                };
                v
            }
            "Queue.take_opt" => self
                .heap_array_mut(hid)
                .and_then(pop_front_vec)
                .map_or_else(make_none, make_some),
            "Queue.peek" => {
                let Some(v) = self.heap_array(hid).and_then(|s| s.first().cloned()) else {
                    return self.raise_exception(make_nullary_exn("Empty"));
                };
                v
            }
            "Queue.peek_opt" => self
                .heap_array(hid)
                .and_then(|s| s.first().cloned())
                .map_or_else(make_none, make_some),
            _ => return Err(bc_err("olangrun", format!("unknown container op '{name}'"))),
        };
        self.process_post_return_hooks(res, hooks)
    }

    /// Executes `Buffer.*` builtins backed by [`HeapCell::Bytes`].
    ///
    /// # Arguments
    /// * `name` - `Buffer.*` builtin key.
    /// * `args` - Arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid handle.
    fn invoke_buffer_builtin(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        if name == "Buffer.create" {
            let cap = usize::try_from(extract_int(args.first())?.max(0)).unwrap_or(16);
            let hid = self.alloc_heap(HeapCell::Bytes(Vec::with_capacity(cap.min(4096))));
            return self.process_post_return_hooks(VmValue::Bytes(hid), hooks);
        }
        let Some(&VmValue::Bytes(hid)) = args.first() else {
            return Err(bc_err("olangrun", "Buffer expected buffer handle"));
        };
        let res = match name {
            "Buffer.contents" => {
                let s = self
                    .heap_bytes(hid)
                    .map_or_else(String::new, |b| String::from_utf8_lossy(b).into_owned());
                VmValue::String(s)
            }
            "Buffer.to_bytes" => {
                let cloned = self.heap_bytes(hid).unwrap_or(&[]).to_vec();
                VmValue::Bytes(self.alloc_heap(HeapCell::Bytes(cloned)))
            }
            "Buffer.clear" => {
                let _ = self.heap_bytes_mut(hid).map(Vec::clear);
                VmValue::Unit
            }
            "Buffer.add_char" => {
                let ch = extract_char(args.get(1))?;
                let _ = self.heap_bytes_mut(hid).map(|b| b.push(ch));
                VmValue::Unit
            }
            "Buffer.add_string" => {
                let s = extract_str(args.get(1))?;
                let _ = self
                    .heap_bytes_mut(hid)
                    .map(|b| b.extend_from_slice(s.as_bytes()));
                VmValue::Unit
            }
            "Buffer.add_bytes" | "Buffer.add_buffer" => {
                let Some(&VmValue::Bytes(src_hid)) = args.get(1) else {
                    return Err(bc_err("olangrun", "Buffer.add_bytes expected bytes"));
                };
                let chunk = self.heap_bytes(src_hid).unwrap_or(&[]).to_vec();
                let _ = self
                    .heap_bytes_mut(hid)
                    .map(|b| b.extend_from_slice(&chunk));
                VmValue::Unit
            }
            _ => return Err(bc_err("olangrun", format!("unknown Buffer op '{name}'"))),
        };
        self.process_post_return_hooks(res, hooks)
    }

    /// Executes `Weak.*` weak pointer array builtins (cleared automatically by GC sweep when unreachable!).
    ///
    /// # Arguments
    /// * `name` - `Weak.*` builtin key.
    /// * `args` - Arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid handle.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    fn invoke_weak_builtin(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        if name == "Weak.create" {
            let Ok(n) = usize::try_from(extract_int(args.first())?) else {
                return self.raise_invalid_arg("Weak.create");
            };
            let hid = self.alloc_heap(HeapCell::WeakArray(vec![None; n]));
            return self.process_post_return_hooks(VmValue::Array(hid), hooks);
        }
        let Some(&VmValue::Array(hid)) = args.first() else {
            return Err(bc_err("olangrun", "Weak expected weak array"));
        };
        let Some(HeapCell::WeakArray(snap)) = self.get_heap(hid).cloned() else {
            return Err(bc_err("olangrun", "Weak expected WeakArray cell"));
        };
        match name {
            "Weak.length" => {
                let n = i64::try_from(snap.len()).unwrap_or(0);
                self.process_post_return_hooks(VmValue::Int(n), hooks)
            }
            "Weak.set" => {
                let Ok(idx) = usize::try_from(extract_int(args.get(1))?) else {
                    return self.raise_invalid_arg("Weak.set");
                };
                if idx >= snap.len() {
                    return self.raise_invalid_arg("Weak.set");
                }
                let opt_val = if let Some(VmValue::Variant {
                    tag,
                    payload: Some(inner),
                }) = args.get(2)
                    && tag == "Some"
                {
                    Some((**inner).clone())
                } else {
                    None
                };
                let heap_idx = usize::try_from(hid.0).unwrap_or(usize::MAX);
                let _ = self
                    .state
                    .heap
                    .weak_array_mut(heap_idx)
                    .and_then(|slots| slots.get_mut(idx))
                    .map(|slot| *slot = opt_val);
                self.process_post_return_hooks(VmValue::Unit, hooks)
            }
            "Weak.get" => {
                let Ok(idx) = usize::try_from(extract_int(args.get(1))?) else {
                    return self.raise_invalid_arg("Weak.get");
                };
                let Some(entry) = snap.get(idx) else {
                    return self.raise_invalid_arg("Weak.get");
                };
                let out = entry.clone().map_or_else(make_none, make_some);
                self.process_post_return_hooks(out, hooks)
            }
            "Weak.check" => {
                let Ok(idx) = usize::try_from(extract_int(args.get(1))?) else {
                    return self.raise_invalid_arg("Weak.check");
                };
                let Some(entry) = snap.get(idx) else {
                    return self.raise_invalid_arg("Weak.check");
                };
                self.process_post_return_hooks(VmValue::Bool(entry.is_some()), hooks)
            }
            _ => Err(bc_err("olangrun", format!("unknown Weak op '{name}'"))),
        }
    }

    /// Executes `In_channel`, `Out_channel`, `read_line`, `Format.*`, and `Printf.fprintf`/`bprintf`.
    ///
    /// # Arguments
    /// * `name` - Builtin key.
    /// * `args` - Arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on I/O or channel handle error.
    fn invoke_channel_and_format_builtin(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        if name.starts_with("Format.") || name.starts_with("Printf.") {
            return self.invoke_format_and_fprintf_builtin(name, args, hooks);
        }
        #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
        {
            match name {
                "read_line" => self.invoke_channel_input_line(0, true, hooks),
                "Stdlib.input_line" => {
                    let fd = extract_int(args.first())?;
                    self.invoke_channel_input_line(fd, true, hooks)
                }
                "In_channel.input_line" => {
                    let fd = extract_int(args.first())?;
                    self.invoke_channel_input_line(fd, false, hooks)
                }
                "In_channel.open_text" | "In_channel.open_bin" => {
                    let path_str = extract_str(args.first())?;
                    let data = match self.read_fs_bytes(Path::new(&path_str)) {
                        Ok(bytes) => bytes,
                        Err(msg) => {
                            return self.raise_exception(make_unary_exn(
                                "Sys_error",
                                VmValue::String(msg),
                            ));
                        }
                    };
                    let fd = self.state.next_channel_fd;
                    self.state.next_channel_fd = self.state.next_channel_fd.saturating_add(1);
                    self.state.in_channels.insert(
                        fd,
                        VmInChannel {
                            data,
                            cursor: 0,
                            closed: false,
                        },
                    );
                    self.process_post_return_hooks(VmValue::Int(i64::from(fd)), hooks)
                }
                "In_channel.input_all" => {
                    let fd = extract_int(args.first())?;
                    let txt = self.read_all_from_in_channel(fd);
                    self.process_post_return_hooks(VmValue::String(txt), hooks)
                }
                "In_channel.close" => {
                    let fd = u32::try_from(extract_int(args.first())?).unwrap_or(0);
                    if let Some(ch) = self.state.in_channels.get_mut(&fd) {
                        ch.closed = true;
                    }
                    self.process_post_return_hooks(VmValue::Unit, hooks)
                }
                _ => self.invoke_out_channel_builtin(name, args, hooks),
            }
        }
        #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
        {
            Err(bc_err(
                "olangrun",
                format!("channel op '{name}' unsupported on freestanding WASM"),
            ))
        }
    }

    /// Executes `Out_channel.*` and `In_channel.with_open_*` / `Out_channel.with_open_*`.
    ///
    /// # Arguments
    /// * `name` - Builtin key.
    /// * `args` - Arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on I/O failure.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    fn invoke_out_channel_builtin(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        match name {
            "Out_channel.open_text" | "Out_channel.open_bin" => {
                let path_str = extract_str(args.first())?;
                let fd = self.state.next_channel_fd;
                self.state.next_channel_fd = self.state.next_channel_fd.saturating_add(1);
                self.state.out_channels.insert(
                    fd,
                    VmOutChannel {
                        path: PathBuf::from(&path_str),
                        buffer: Vec::new(),
                        closed: false,
                    },
                );
                let _ = self.write_fs_bytes(Path::new(&path_str), &[]);
                self.process_post_return_hooks(VmValue::Int(i64::from(fd)), hooks)
            }
            "Out_channel.output_string" => {
                let fd = extract_int(args.first())?;
                let s = extract_str(args.get(1))?;
                self.write_to_out_channel(fd, s.as_bytes());
                self.process_post_return_hooks(VmValue::Unit, hooks)
            }
            "Out_channel.output_bytes" => {
                let fd = extract_int(args.first())?;
                let Some(&VmValue::Bytes(bhid)) = args.get(1) else {
                    return Err(bc_err("olangrun", "output_bytes expected bytes"));
                };
                let bs = self.heap_bytes(bhid).unwrap_or(&[]).to_vec();
                self.write_to_out_channel(fd, &bs);
                self.process_post_return_hooks(VmValue::Unit, hooks)
            }
            "Out_channel.output_char" => {
                let fd = extract_int(args.first())?;
                let ch = extract_char(args.get(1))?;
                self.write_to_out_channel(fd, &[ch]);
                self.process_post_return_hooks(VmValue::Unit, hooks)
            }
            "Out_channel.flush" | "Out_channel.close" => {
                let fd = extract_int(args.first())?;
                if self.flush_out_channel(fd, name == "Out_channel.close")? {
                    self.process_post_return_hooks(VmValue::Unit, hooks)?;
                }
                Ok(())
            }
            "In_channel.with_open_text" => {
                let path_str = extract_str(args.first())?;
                let fn_val = args.get(1).cloned().unwrap_or(VmValue::Unit);
                let Ok(data) = self.read_fs_bytes(Path::new(&path_str)) else {
                    return self
                        .raise_exception(make_unary_exn("Sys_error", VmValue::String(path_str)));
                };
                let fd = self.state.next_channel_fd;
                self.state.next_channel_fd = self.state.next_channel_fd.saturating_add(1);
                self.state.in_channels.insert(
                    fd,
                    VmInChannel {
                        data,
                        cursor: 0,
                        closed: false,
                    },
                );
                self.apply_callable_with_hooks(
                    fn_val,
                    vec![VmValue::Int(i64::from(fd))],
                    hooks.to_vec(),
                )
            }
            "Out_channel.with_open_text" => {
                let path_str = extract_str(args.first())?;
                let fn_val = args.get(1).cloned().unwrap_or(VmValue::Unit);
                let fd = self.state.next_channel_fd;
                self.state.next_channel_fd = self.state.next_channel_fd.saturating_add(1);
                self.state.out_channels.insert(
                    fd,
                    VmOutChannel {
                        path: PathBuf::from(path_str),
                        buffer: Vec::new(),
                        closed: false,
                    },
                );
                self.apply_callable_with_hooks(
                    fn_val,
                    vec![VmValue::Int(i64::from(fd))],
                    hooks.to_vec(),
                )
            }
            _ => Err(bc_err("olangrun", format!("unknown channel op '{name}'"))),
        }
    }

    /// Reads one line from channel `fd` (`0` = `stdin`), either raising `End_of_file` (`raise_eof == true`)
    /// or returning `'a option` (`raise_eof == false`).
    ///
    /// # Arguments
    /// * `fd` - Channel descriptor (`0` for `stdin`, `>= 3` for file channels).
    /// * `raise_eof` - `true` for `Stdlib.input_line`/`read_line`, `false` for `In_channel.input_line`.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on dispatch error.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    fn invoke_channel_input_line(
        &mut self,
        fd: i64,
        raise_eof: bool,
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        let line_opt = if fd == 0 {
            read_next_line_from_bytes(
                self.state.stdin_buffer.as_bytes(),
                &mut self.state.stdin_cursor,
            )
        } else {
            let ufd = u32::try_from(fd).unwrap_or(0);
            self.state
                .in_channels
                .get_mut(&ufd)
                .and_then(|ch| read_next_line_from_bytes(&ch.data, &mut ch.cursor))
        };
        match (line_opt, raise_eof) {
            (Some(s), true) => self.process_post_return_hooks(VmValue::String(s), hooks),
            (None, true) => self.raise_exception(make_nullary_exn("End_of_file")),
            (Some(s), false) => {
                self.process_post_return_hooks(make_some(VmValue::String(s)), hooks)
            }
            (None, false) => self.process_post_return_hooks(make_none(), hooks),
        }
    }

    /// Executes `Format.pp_print_*`, `Format.flush_str_formatter`, `Printf.fprintf`, and `Printf.bprintf`.
    ///
    /// # Arguments
    /// * `name` - Builtin key.
    /// * `args` - Arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arguments.
    fn invoke_format_and_fprintf_builtin(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        match name {
            "Format.flush_str_formatter" => {
                let out = std::mem::take(&mut self.state.str_formatter_buf);
                self.process_post_return_hooks(VmValue::String(out), hooks)
            }
            "Printf.fprintf" => {
                let fd = extract_int(args.first())?;
                let fmt = extract_str(args.get(1))?;
                let dest = match fd {
                    1 => PrintfDest::WriteStdout,
                    2 => PrintfDest::WriteStderr,
                    _ => PrintfDest::WriteOutChannel(u32::try_from(fd).unwrap_or(1)),
                };
                let segs = parse_printf_format(&fmt);
                self.advance_printf(dest, &segs, String::new(), &[], hooks)
            }
            "Printf.bprintf" => {
                let Some(&VmValue::Bytes(bhid)) = args.first() else {
                    return Err(bc_err("olangrun", "bprintf expected Buffer.t"));
                };
                let fmt = extract_str(args.get(1))?;
                let segs = parse_printf_format(&fmt);
                self.advance_printf(
                    PrintfDest::WriteBuffer(bhid),
                    &segs,
                    String::new(),
                    &[],
                    hooks,
                )
            }
            "Format.fprintf" => {
                let fmt_target = args.first();
                let fmt = extract_str(args.get(1))?;
                let dest = if fmt_target == Some(&VmValue::Int(-2)) {
                    PrintfDest::WriteStderr
                } else if fmt_target == Some(&VmValue::Int(-3)) {
                    PrintfDest::WriteStrFormatter
                } else if let Some(&VmValue::Bytes(bhid)) = fmt_target {
                    PrintfDest::WriteBuffer(bhid)
                } else {
                    PrintfDest::WriteStdout
                };
                let segs = parse_printf_format(&fmt);
                self.advance_printf(dest, &segs, String::new(), &[], hooks)
            }
            _ => {
                let piece = match name {
                    "Format.pp_print_string" => extract_str(args.get(1))?,
                    "Format.pp_print_int" => extract_int(args.get(1))?.to_string(),
                    "Format.pp_print_float" => format_ocaml_float(extract_float(args.get(1))?),
                    "Format.pp_print_char" => char::from(extract_char(args.get(1))?).to_string(),
                    "Format.pp_print_bool" => {
                        matches!(args.get(1), Some(VmValue::Bool(true))).to_string()
                    }
                    "Format.pp_print_newline" => String::from("\n"),
                    "Format.pp_print_space" => String::from(" "),
                    "Format.pp_print_cut" => String::new(),
                    _ => return Err(bc_err("olangrun", format!("unknown Format op '{name}'"))),
                };
                self.write_to_formatter(args.first(), &piece);
                self.process_post_return_hooks(VmValue::Unit, hooks)
            }
        }
    }

    /// Appends `text` to a `Format.formatter` (`std_formatter`, `err_formatter`, `str_formatter`, or `Buffer.t`).
    ///
    /// # Arguments
    /// * `fmt_val` - Formatter handle value.
    /// * `text` - Rendered text piece.
    pub(crate) fn write_to_formatter(&mut self, fmt_val: Option<&VmValue>, text: &str) {
        if fmt_val == Some(&VmValue::Int(-2)) {
            self.state.stderr.push_str(text);
        } else if fmt_val == Some(&VmValue::Int(-3)) {
            self.state.str_formatter_buf.push_str(text);
        } else if let Some(&VmValue::Bytes(bhid)) = fmt_val {
            let _ = self
                .heap_bytes_mut(bhid)
                .map(|b| b.extend_from_slice(text.as_bytes()));
        } else {
            self.state.stdout.push_str(text);
        }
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

    /// Executes `Filename.*` portable path manipulation builtins.
    ///
    /// # Arguments
    /// * `name` - `Filename.*` builtin key.
    /// * `args` - Arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arguments.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    fn invoke_filename_builtin(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        let s = extract_str(args.first())?;
        let res = match name {
            "Filename.is_relative" => VmValue::Bool(!Path::new(&s).is_absolute()),
            "Filename.check_suffix" => {
                let suf = extract_str(args.get(1))?;
                VmValue::Bool(s.ends_with(&suf))
            }
            "Filename.chop_suffix" => {
                let suf = extract_str(args.get(1))?;
                let Some(stripped) = s.strip_suffix(&suf) else {
                    return self.raise_invalid_arg("Filename.chop_suffix");
                };
                VmValue::String(stripped.to_owned())
            }
            "Filename.chop_suffix_opt" => {
                // `chop_suffix_opt ~suffix filename` -> args = [suffix, filename]
                let suf = s;
                let fname = extract_str(args.get(1))?;
                fname
                    .strip_suffix(&suf)
                    .map_or_else(make_none, |st| make_some(VmValue::String(st.to_owned())))
            }
            "Filename.extension" => {
                let ext = Path::new(&s)
                    .extension()
                    .and_then(|e| e.to_str())
                    .map_or_else(String::new, |e| format!(".{e}"));
                VmValue::String(ext)
            }
            "Filename.remove_extension" | "Filename.chop_extension" => {
                if let Some((base, _)) = s.rsplit_once('.')
                    && !base.ends_with('/')
                {
                    VmValue::String(base.to_owned())
                } else if name == "Filename.chop_extension" {
                    return self.raise_invalid_arg("Filename.chop_extension");
                } else {
                    VmValue::String(s)
                }
            }
            "Filename.basename" => {
                let b = Path::new(&s)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or(".");
                VmValue::String(b.to_owned())
            }
            "Filename.dirname" => {
                let d = Path::new(&s)
                    .parent()
                    .and_then(|p| p.to_str())
                    .filter(|p| !p.is_empty())
                    .unwrap_or(".");
                VmValue::String(d.to_owned())
            }
            "Filename.concat" => {
                let rhs = extract_str(args.get(1))?;
                VmValue::String(Path::new(&s).join(rhs).to_string_lossy().into_owned())
            }
            "Filename.quote" => {
                let escaped = s.replace('\'', "'\\''");
                VmValue::String(format!("'{escaped}'"))
            }
            _ => return Err(bc_err("olangrun", format!("unknown Filename op '{name}'"))),
        };
        self.process_post_return_hooks(res, hooks)
    }

    /// Executes `Lexing.{from_string, lexeme, lexeme_char, lexeme_start, lexeme_end, new_line}`.
    ///
    /// # Arguments
    /// * `name` - `Lexing.*` builtin key.
    /// * `args` - Arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid `lexbuf` record.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    fn invoke_lexing_builtin(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        if name == "Lexing.from_string" {
            let s = extract_str(args.first())?;
            let rec = self.build_lexbuf_from_string(s);
            return self.process_post_return_hooks(rec, hooks);
        }
        let Some(&VmValue::Record(hid)) = args.first() else {
            return Err(bc_err("olangrun", "Lexing expected lexbuf"));
        };
        let m = self.heap_record(hid).cloned().unwrap_or_default();
        let get_i = |k: &str| {
            if let Some(VmValue::Int(n)) = m.get(k) {
                *n
            } else {
                0
            }
        };
        let start = get_i("lex_start_pos");
        let curr = get_i("lex_curr_pos");
        let abs = get_i("lex_abs_pos");
        let res = match name {
            "Lexing.lexeme_start" => VmValue::Int(abs.wrapping_add(start)),
            "Lexing.lexeme_end" => VmValue::Int(abs.wrapping_add(curr)),
            "Lexing.lexeme" => {
                let s = if let Some(&VmValue::Bytes(bhid)) = m.get("lex_buffer")
                    && let (Ok(st), Ok(en)) = (usize::try_from(start), usize::try_from(curr))
                {
                    self.heap_bytes(bhid)
                        .and_then(|b| b.get(st..en))
                        .map_or_else(String::new, |sl| String::from_utf8_lossy(sl).into_owned())
                } else {
                    String::new()
                };
                VmValue::String(s)
            }
            "Lexing.lexeme_char" => {
                let off = extract_int(args.get(1))?;
                let idx = usize::try_from(start.wrapping_add(off)).unwrap_or(usize::MAX);
                let Some(&VmValue::Bytes(bhid)) = m.get("lex_buffer") else {
                    return self.raise_invalid_arg("Lexing.lexeme_char");
                };
                let Some(&ch) = self.heap_bytes(bhid).and_then(|b| b.get(idx)) else {
                    return self.raise_invalid_arg("Lexing.lexeme_char");
                };
                VmValue::Char(ch)
            }
            "Lexing.new_line" => {
                if let Some(&VmValue::Record(cp_hid)) = m.get("lex_curr_p") {
                    let prev = self.heap_record(cp_hid).cloned().unwrap_or_default();
                    let lnum = if let Some(VmValue::Int(n)) = prev.get("pos_lnum") {
                        n.wrapping_add(1)
                    } else {
                        2
                    };
                    let cnum = if let Some(VmValue::Int(n)) = prev.get("pos_cnum") {
                        *n
                    } else {
                        curr
                    };
                    let mut next_p = prev;
                    next_p.insert(String::from("pos_lnum"), VmValue::Int(lnum));
                    next_p.insert(String::from("pos_bol"), VmValue::Int(cnum));
                    let new_hid = self.alloc_heap(HeapCell::Record(next_p));
                    let _ = self.heap_record_mut(hid).map(|lbm| {
                        lbm.insert(String::from("lex_curr_p"), VmValue::Record(new_hid))
                    });
                }
                VmValue::Unit
            }
            _ => return Err(bc_err("olangrun", format!("unknown Lexing op '{name}'"))),
        };
        self.process_post_return_hooks(res, hooks)
    }

    /// Allocates an initial `Lexing.lexbuf` record populated with `s`.
    ///
    /// # Arguments
    /// * `s` - Source string buffer.
    ///
    /// # Returns
    /// Allocated `VmValue::Record` representing `Lexing.lexbuf`.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    fn build_lexbuf_from_string(&mut self, s: String) -> VmValue {
        let len = i64::try_from(s.len()).unwrap_or(0);
        let bhid = self.alloc_heap(HeapCell::Bytes(s.into_bytes()));
        let mk_pos = |vm: &mut Self| {
            let mut p = BTreeMap::new();
            p.insert(String::from("pos_fname"), VmValue::String(String::new()));
            p.insert(String::from("pos_lnum"), VmValue::Int(1));
            p.insert(String::from("pos_bol"), VmValue::Int(0));
            p.insert(String::from("pos_cnum"), VmValue::Int(0));
            VmValue::Record(vm.alloc_heap(HeapCell::Record(p)))
        };
        let sp = mk_pos(self);
        let cp = mk_pos(self);
        let mut lb = BTreeMap::new();
        lb.insert(String::from("lex_buffer"), VmValue::Bytes(bhid));
        lb.insert(String::from("lex_buffer_len"), VmValue::Int(len));
        lb.insert(String::from("lex_abs_pos"), VmValue::Int(0));
        lb.insert(String::from("lex_start_pos"), VmValue::Int(0));
        lb.insert(String::from("lex_curr_pos"), VmValue::Int(len));
        lb.insert(String::from("lex_last_pos"), VmValue::Int(0));
        lb.insert(String::from("lex_last_action"), VmValue::Int(0));
        lb.insert(String::from("lex_eof_reached"), VmValue::Bool(true));
        lb.insert(String::from("lex_start_p"), sp);
        lb.insert(String::from("lex_curr_p"), cp);
        VmValue::Record(self.alloc_heap(HeapCell::Record(lb)))
    }

    /// Executes `Marshal.{to_string, to_bytes, from_string, from_bytes}` framed with `olang-rt` headers.
    ///
    /// # Arguments
    /// * `name` - `Marshal.*` builtin key.
    /// * `args` - Arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on functional serialization or corrupt envelope.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    fn invoke_marshal_builtin(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        match name {
            "Marshal.to_string" | "Marshal.to_bytes" => {
                let v = args.first().unwrap_or(&VmValue::Unit);
                let mut body = Vec::from(BC_MARSHAL_TAG.as_slice());
                if self.encode_marshal_value(v, &mut body).is_err() {
                    return self.raise_invalid_arg("output_value: functional value");
                }
                let len32 = u32::try_from(body.len()).unwrap_or(0);
                let hdr = encode_small_header(len32, 1, len32, len32);
                let mut full = Vec::with_capacity(hdr.len().saturating_add(body.len()));
                full.extend_from_slice(&hdr);
                full.extend_from_slice(&body);
                if name == "Marshal.to_bytes" {
                    let hid = self.alloc_heap(HeapCell::Bytes(full));
                    self.process_post_return_hooks(VmValue::Bytes(hid), hooks)
                } else {
                    // Preserve raw binary bytes 1:1 via ISO-8859-1 char mapping so non-UTF8 header bytes roundtrip losslessly in String!
                    let iso: String = full.iter().map(|&b| char::from(b)).collect();
                    self.process_post_return_hooks(VmValue::String(iso), hooks)
                }
            }
            "Marshal.from_string" | "Marshal.from_bytes" => {
                let raw: Vec<u8> = if name == "Marshal.from_bytes" {
                    let Some(&VmValue::Bytes(bhid)) = args.first() else {
                        return Err(bc_err("olangrun", "Marshal.from_bytes expected bytes"));
                    };
                    self.heap_bytes(bhid).unwrap_or(&[]).to_vec()
                } else {
                    let s = extract_str(args.first())?;
                    s.chars()
                        .map(|c| u8::try_from(u32::from(c)).unwrap_or(0))
                        .collect()
                };
                let Ok(ofs) = usize::try_from(extract_int(args.get(1))?) else {
                    return self.raise_invalid_arg("Marshal.from_string");
                };
                let Ok(dsize) = marshal_data_size(&raw, ofs) else {
                    return self.raise_exception(make_unary_exn(
                        "Failure",
                        VmValue::String(String::from("Marshal.from_string")),
                    ));
                };
                let start = ofs.saturating_add(20);
                let end = start.saturating_add(dsize);
                let Some(payload) = raw.get(start..end) else {
                    return self.raise_exception(make_unary_exn(
                        "Failure",
                        VmValue::String(String::from("Marshal.from_string")),
                    ));
                };
                if payload.get(..4) != Some(BC_MARSHAL_TAG.as_slice()) {
                    return self.raise_exception(make_unary_exn(
                        "Failure",
                        VmValue::String(String::from("Marshal.from_string")),
                    ));
                }
                let mut cur: usize = 4;
                let Some(val) = self.decode_marshal_value(payload, &mut cur) else {
                    return self.raise_exception(make_unary_exn(
                        "Failure",
                        VmValue::String(String::from("Marshal.from_string")),
                    ));
                };
                self.process_post_return_hooks(val, hooks)
            }
            _ => Err(bc_err("olangrun", format!("unknown Marshal op '{name}'"))),
        }
    }

    /// Serializes a non-functional [`VmValue`] into `out` for `Marshal.to_string`.
    ///
    /// # Arguments
    /// * `val` - Value to encode.
    /// * `out` - Destination byte vector.
    ///
    /// # Errors
    /// Returns `Err(())` if `val` contains a closure or continuation.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    fn encode_marshal_value(&self, val: &VmValue, out: &mut Vec<u8>) -> Result<(), ()> {
        let put_len = |b: &mut Vec<u8>, n: usize| {
            b.extend_from_slice(&u32::try_from(n).unwrap_or(0).to_le_bytes());
        };
        match val {
            VmValue::Unit => out.push(0),
            VmValue::Bool(b) => {
                out.push(1);
                out.push(u8::from(*b));
            }
            VmValue::Int(n) => {
                out.push(2);
                out.extend_from_slice(&n.to_le_bytes());
            }
            VmValue::Int32(n) => {
                out.push(3);
                out.extend_from_slice(&n.to_le_bytes());
            }
            VmValue::Int64(n) => {
                out.push(4);
                out.extend_from_slice(&n.to_le_bytes());
            }
            VmValue::Nativeint(n) => {
                out.push(5);
                out.extend_from_slice(&n.to_le_bytes());
            }
            VmValue::Float(f) => {
                out.push(6);
                out.extend_from_slice(&f.to_bits().to_le_bytes());
            }
            VmValue::Char(c) => {
                out.push(7);
                out.push(*c);
            }
            VmValue::String(s) => {
                out.push(8);
                put_len(out, s.len());
                out.extend_from_slice(s.as_bytes());
            }
            VmValue::Tuple(items) => {
                out.push(9);
                put_len(out, items.len());
                for it in items {
                    self.encode_marshal_value(it, out)?;
                }
            }
            VmValue::Variant { tag, payload } => {
                out.push(10);
                put_len(out, tag.len());
                out.extend_from_slice(tag.as_bytes());
                if let Some(p) = payload {
                    out.push(1);
                    self.encode_marshal_value(p, out)?;
                } else {
                    out.push(0);
                }
            }
            VmValue::Record(hid) => {
                let m = self.heap_record(*hid).ok_or(())?;
                out.push(11);
                put_len(out, m.len());
                for (k, fv) in m {
                    put_len(out, k.len());
                    out.extend_from_slice(k.as_bytes());
                    self.encode_marshal_value(fv, out)?;
                }
            }
            VmValue::Array(hid) => {
                let elems = self.heap_array(*hid).ok_or(())?;
                out.push(12);
                put_len(out, elems.len());
                for e in elems {
                    self.encode_marshal_value(e, out)?;
                }
            }
            VmValue::Bytes(hid) => {
                let bs = self.heap_bytes(*hid).ok_or(())?;
                out.push(13);
                put_len(out, bs.len());
                out.extend_from_slice(bs);
            }
            VmValue::ExtCtor { .. }
            | VmValue::ExtVariant { .. }
            | VmValue::Lazy(_)
            | VmValue::Object { .. }
            | VmValue::Continuation(_)
            | VmValue::ShallowCont(_)
            | VmValue::Closure { .. }
            | VmValue::Builtin { .. }
            | VmValue::PrintfAccum { .. }
            | VmValue::Module(_) => return Err(()),
        }
        Ok(())
    }

    /// Deserializes a [`VmValue`] from `buf` at `*cur` for `Marshal.from_string`.
    ///
    /// # Arguments
    /// * `buf` - Payload byte slice.
    /// * `cur` - Mutable byte offset cursor.
    ///
    /// # Returns
    /// `Some(VmValue)` on valid payload, `None` on truncation/invalid tag.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    fn decode_marshal_value(&mut self, buf: &[u8], cur: &mut usize) -> Option<VmValue> {
        let tag = *buf.get(*cur)?;
        *cur = cur.saturating_add(1);
        match tag {
            0 => Some(VmValue::Unit),
            1 => {
                let b = *buf.get(*cur)?;
                *cur = cur.saturating_add(1);
                Some(VmValue::Bool(b != 0))
            }
            2 | 4 | 5 => {
                let arr: [u8; 8] = buf.get(*cur..cur.saturating_add(8))?.try_into().ok()?;
                *cur = cur.saturating_add(8);
                let n = i64::from_le_bytes(arr);
                Some(match tag {
                    4 => VmValue::Int64(n),
                    5 => VmValue::Nativeint(n),
                    _ => VmValue::Int(n),
                })
            }
            3 => {
                let arr: [u8; 4] = buf.get(*cur..cur.saturating_add(4))?.try_into().ok()?;
                *cur = cur.saturating_add(4);
                Some(VmValue::Int32(i32::from_le_bytes(arr)))
            }
            6 => {
                let arr: [u8; 8] = buf.get(*cur..cur.saturating_add(8))?.try_into().ok()?;
                *cur = cur.saturating_add(8);
                Some(VmValue::Float(f64::from_bits(u64::from_le_bytes(arr))))
            }
            7 => {
                let c = *buf.get(*cur)?;
                *cur = cur.saturating_add(1);
                Some(VmValue::Char(c))
            }
            8 => Some(VmValue::String(read_marshal_str(buf, cur)?)),
            9 => {
                let n = read_marshal_len(buf, cur)?;
                let mut items = Vec::with_capacity(n.min(256));
                for _ in 0..n {
                    items.push(self.decode_marshal_value(buf, cur)?);
                }
                Some(VmValue::Tuple(items))
            }
            10 => {
                let vtag = read_marshal_str(buf, cur)?;
                let has = *buf.get(*cur)?;
                *cur = cur.saturating_add(1);
                let payload = if has == 0 {
                    None
                } else {
                    Some(Box::new(self.decode_marshal_value(buf, cur)?))
                };
                Some(VmValue::Variant { tag: vtag, payload })
            }
            11 => {
                let n = read_marshal_len(buf, cur)?;
                let mut m = BTreeMap::new();
                for _ in 0..n {
                    let k = read_marshal_str(buf, cur)?;
                    let fv = self.decode_marshal_value(buf, cur)?;
                    m.insert(k, fv);
                }
                Some(VmValue::Record(self.alloc_heap(HeapCell::Record(m))))
            }
            12 => {
                let n = read_marshal_len(buf, cur)?;
                let mut elems = Vec::with_capacity(n.min(256));
                for _ in 0..n {
                    elems.push(self.decode_marshal_value(buf, cur)?);
                }
                Some(VmValue::Array(self.alloc_heap(HeapCell::Array(elems))))
            }
            13 => {
                let n = read_marshal_len(buf, cur)?;
                let bs = buf.get(*cur..cur.saturating_add(n))?.to_vec();
                *cur = cur.saturating_add(n);
                Some(VmValue::Bytes(self.alloc_heap(HeapCell::Bytes(bs))))
            }
            _ => None,
        }
    }

    /// Executes `Sys.*`, `Unix.*`, `Domain.*`, `Digest.*`, `Printexc.*`, `Str.*`, `Dynlink.*`, and `caml_rt_*` builtins.
    ///
    /// # Arguments
    /// * `name` - Builtin key.
    /// * `args` - Arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on unknown builtin or runtime error.
    fn invoke_sys_unix_domain_misc_builtin(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        match name {
            "Int.neg" => {
                let v = VmValue::Int(extract_int(args.first())?.wrapping_neg());
                self.process_post_return_hooks(v, hooks)
            }
            "Unit.to_string" => {
                self.process_post_return_hooks(VmValue::String(String::from("()")), hooks)
            }
            "Bool.to_int" => {
                let n = i64::from(matches!(args.first(), Some(VmValue::Bool(true))));
                self.process_post_return_hooks(VmValue::Int(n), hooks)
            }
            "Uchar.is_valid" => {
                let cp = extract_int(args.first())?;
                let ok = (0..=0xD7FF).contains(&cp) || (0xE000..=0x10_FFFF).contains(&cp);
                self.process_post_return_hooks(VmValue::Bool(ok), hooks)
            }
            "Uchar.of_int" => {
                let cp = extract_int(args.first())?;
                if (0..=0xD7FF).contains(&cp) || (0xE000..=0x10_FFFF).contains(&cp) {
                    self.process_post_return_hooks(VmValue::Int(cp), hooks)
                } else {
                    self.raise_invalid_arg("Uchar.of_int")
                }
            }
            "prerr_int" => {
                let n = extract_int(args.first())?;
                self.state.stderr.push_str(&n.to_string());
                self.process_post_return_hooks(VmValue::Unit, hooks)
            }
            "prerr_newline" => {
                self.state.stderr.push('\n');
                self.process_post_return_hooks(VmValue::Unit, hooks)
            }
            "float_of_string" => {
                let s = extract_str(args.first())?;
                let Ok(f) = s.trim().replace('_', "").parse::<f64>() else {
                    return self.raise_exception(make_unary_exn(
                        "Failure",
                        VmValue::String(String::from("float_of_string")),
                    ));
                };
                self.process_post_return_hooks(VmValue::Float(f), hooks)
            }
            "float_of_string_opt" => {
                let out = extract_str(args.first())?
                    .trim()
                    .replace('_', "")
                    .parse::<f64>()
                    .map_or_else(|_| make_none(), |f| make_some(VmValue::Float(f)));
                self.process_post_return_hooks(out, hooks)
            }
            "bool_of_string_opt" => {
                let out = match extract_str(args.first())?.trim() {
                    "true" => make_some(VmValue::Bool(true)),
                    "false" => make_some(VmValue::Bool(false)),
                    _ => make_none(),
                };
                self.process_post_return_hooks(out, hooks)
            }
            "exit" => self.raise_exception(make_nullary_exn("Exit")),
            _ => {
                #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
                {
                    self.invoke_sys_unix_domain_part2(name, args, hooks)
                }
                #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
                {
                    self.invoke_domain_digest_str_rt_part3(name, args, hooks)
                }
            }
        }
    }

    /// Second half of `Sys`, `Unix`, `Domain`, `Digest`, `Printexc`, `Str`, `Dynlink`, and `olang-rt` builtins.
    ///
    /// # Arguments
    /// * `name` - Builtin key.
    /// * `args` - Arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on unknown builtin.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    fn invoke_sys_unix_domain_part2(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        match name {
            "Sys.file_exists" => {
                let p = extract_str(args.first())?;
                let ex = self.check_fs_exists(Path::new(&p));
                self.process_post_return_hooks(VmValue::Bool(ex), hooks)
            }
            "Sys.is_directory" => {
                let p = extract_str(args.first())?;
                let is_d = self.check_fs_is_dir(Path::new(&p));
                self.process_post_return_hooks(VmValue::Bool(is_d), hooks)
            }
            "Sys.remove" => {
                let p = extract_str(args.first())?;
                if let Err(msg) = self.remove_fs_file(Path::new(&p)) {
                    return self.raise_exception(make_unary_exn("Sys_error", VmValue::String(msg)));
                }
                self.process_post_return_hooks(VmValue::Unit, hooks)
            }
            "Sys.getenv" => {
                let k = extract_str(args.first())?;
                let Some(v) = self.io_config.env_vars.get(&k).cloned() else {
                    return self.raise_exception(make_nullary_exn("Not_found"));
                };
                self.process_post_return_hooks(VmValue::String(v), hooks)
            }
            "Sys.getenv_opt" => {
                let k = extract_str(args.first())?;
                let out = self
                    .io_config
                    .env_vars
                    .get(&k)
                    .cloned()
                    .map_or_else(make_none, |v| make_some(VmValue::String(v)));
                self.process_post_return_hooks(out, hooks)
            }
            "Sys.getcwd" => self.process_post_return_hooks(
                VmValue::String(self.io_config.cwd.display().to_string()),
                hooks,
            ),
            "Unix.gettimeofday" => self.process_post_return_hooks(VmValue::Float(0.0), hooks),
            "Unix.getpid" => {
                let pid = i64::from(olang_ports::fs::current_process_nonce());
                self.process_post_return_hooks(VmValue::Int(pid), hooks)
            }
            "Unix.putenv" => {
                let k = extract_str(args.first())?;
                let v = extract_str(args.get(1))?;
                self.io_config.env_vars.insert(k, v);
                self.process_post_return_hooks(VmValue::Unit, hooks)
            }
            "Unix.openfile" => {
                let p = extract_str(args.first())?;
                let fd = self.state.next_channel_fd;
                self.state.next_channel_fd = self.state.next_channel_fd.saturating_add(1);
                let data = self.read_fs_bytes(Path::new(&p)).unwrap_or_default();
                self.state.in_channels.insert(
                    fd,
                    VmInChannel {
                        data,
                        cursor: 0,
                        closed: false,
                    },
                );
                self.process_post_return_hooks(VmValue::Int(i64::from(fd)), hooks)
            }
            _ => self.invoke_domain_digest_str_rt_part3(name, args, hooks),
        }
    }

    /// Executes `Domain.*`, `Digest.*`, `Printexc.*`, `Str.*`, `Dynlink.*`, and `caml_rt_*` builtins.
    ///
    /// # Arguments
    /// * `name` - Builtin key.
    /// * `args` - Arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on unknown builtin.
    fn invoke_domain_digest_str_rt_part3(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        match name {
            "Domain.spawn" | "Domain.DLS.new_key" => {
                let thunk = if name == "Domain.DLS.new_key" {
                    args.get(1).cloned().unwrap_or(VmValue::Unit)
                } else {
                    args.first().cloned().unwrap_or(VmValue::Unit)
                };
                let mut cell_map = BTreeMap::new();
                cell_map.insert(String::from("contents"), VmValue::Unit);
                let hid = self.alloc_heap(HeapCell::Record(cell_map));
                self.spawn_inline_domain_cell(thunk, hid, hooks)
            }
            "Domain.self_index" => self.process_post_return_hooks(VmValue::Int(0), hooks),
            "Domain.count" => self.process_post_return_hooks(VmValue::Int(1), hooks),
            "Digest.string" => {
                let s = extract_str(args.first())?;
                let d: [u8; 32] = Sha256::digest(s.as_bytes()).into();
                let iso: String = d.iter().take(16).map(|&b| char::from(b)).collect();
                self.process_post_return_hooks(VmValue::String(iso), hooks)
            }
            "Digest.bytes" => {
                let Some(&VmValue::Bytes(bhid)) = args.first() else {
                    return Err(bc_err("olangrun", "Digest.bytes expected bytes"));
                };
                let bs = self.heap_bytes(bhid).unwrap_or(&[]);
                let d: [u8; 32] = Sha256::digest(bs).into();
                let iso: String = d.iter().take(16).map(|&b| char::from(b)).collect();
                self.process_post_return_hooks(VmValue::String(iso), hooks)
            }
            "Digest.to_hex" => {
                let s = extract_str(args.first())?;
                let mut hex = String::with_capacity(s.len().saturating_mul(2));
                for c in s.chars() {
                    let b = u8::try_from(u32::from(c)).unwrap_or(0);
                    let _ = std::fmt::Write::write_fmt(&mut hex, format_args!("{b:02x}"));
                }
                self.process_post_return_hooks(VmValue::String(hex), hooks)
            }
            _ => self.invoke_printexc_str_dynlink_rt_part4(name, args, hooks),
        }
    }

    /// Executes `Printexc.*`, `Str.*`, `Dynlink.*`, and `caml_rt_*` runtime primitives.
    ///
    /// # Arguments
    /// * `name` - Builtin key.
    /// * `args` - Arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on unknown builtin.
    fn invoke_printexc_str_dynlink_rt_part4(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        match name {
            "Printexc.to_string" => {
                let formatted = self.format_value(args.first().unwrap_or(&VmValue::Unit));
                self.process_post_return_hooks(VmValue::String(formatted), hooks)
            }
            "Printexc.backtrace_status" => {
                self.process_post_return_hooks(VmValue::Bool(true), hooks)
            }
            "Printexc.get_backtrace" => {
                self.process_post_return_hooks(VmValue::String(String::new()), hooks)
            }
            "Str.string_match" => {
                let pat = extract_str(args.first())?;
                let s = extract_str(args.get(1))?;
                let pos = usize::try_from(extract_int(args.get(2))?).unwrap_or(usize::MAX);
                let hit = s.get(pos..).is_some_and(|tail| tail.starts_with(&pat));
                self.process_post_return_hooks(VmValue::Bool(hit), hooks)
            }
            "Str.global_replace" => {
                let pat = extract_str(args.first())?;
                let repl = extract_str(args.get(1))?;
                let s = extract_str(args.get(2))?;
                self.process_post_return_hooks(VmValue::String(s.replace(&pat, &repl)), hooks)
            }
            "Str.split" => {
                let sep = extract_str(args.first())?;
                let s = extract_str(args.get(1))?;
                let parts: Vec<VmValue> = s
                    .split(&sep)
                    .filter(|p| !p.is_empty())
                    .map(|p| VmValue::String(p.to_owned()))
                    .collect();
                self.process_post_return_hooks(slice_to_ocaml_list(&parts), hooks)
            }
            "Dynlink.loadfile" => {
                let p = extract_str(args.first())?;
                #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
                {
                    let Ok(bytes) = self.read_fs_bytes(Path::new(&p)) else {
                        return self.raise_exception(make_unary_exn("Error", VmValue::String(p)));
                    };
                    let art = BytecodeArtifact::decode_bytes(Path::new(&p), &bytes)?;
                    let _ = self.eval_units(art.into_units())?;
                    self.process_post_return_hooks(VmValue::Unit, hooks)
                }
                #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
                {
                    let _ = hooks;
                    self.raise_exception(make_unary_exn("Error", VmValue::String(p)))
                }
            }
            "caml_rt_hash" => {
                let seed = u32::try_from(extract_int(args.get(2))? & 0xFFFF_FFFF).unwrap_or(0);
                let v = args
                    .get(3)
                    .or_else(|| args.first())
                    .unwrap_or(&VmValue::Unit);
                let h = seeded_structural_hash(seed, v, &self.state.heap);
                self.process_post_return_hooks(VmValue::Int(h), hooks)
            }
            "caml_rt_fresh_oo_id" => {
                let _ = olang_rt::marshal::intext::fresh_oo_id();
                let oid = i64::try_from(self.fresh_object_id()).unwrap_or(0);
                self.process_post_return_hooks(VmValue::Int(oid), hooks)
            }
            "caml_rt_marshal_data_size" => {
                let bs: Vec<u8> = if let Some(&VmValue::Bytes(bhid)) = args.first() {
                    self.heap_bytes(bhid).unwrap_or(&[]).to_vec()
                } else if let Some(VmValue::String(s)) = args.first() {
                    s.chars()
                        .map(|c| u8::try_from(u32::from(c)).unwrap_or(0))
                        .collect()
                } else {
                    Vec::new()
                };
                let ofs = usize::try_from(extract_int(args.get(1))?).unwrap_or(0);
                let Ok(sz) = marshal_data_size(&bs, ofs) else {
                    return self.raise_exception(make_unary_exn(
                        "Failure",
                        VmValue::String(String::from("Marshal.data_size")),
                    ));
                };
                self.process_post_return_hooks(VmValue::Int(i64::try_from(sz).unwrap_or(0)), hooks)
            }
            _ => Err(bc_err("olangrun", format!("unknown builtin '{name}'"))),
        }
    }

    /// Evaluates `thunk ()` and boxes its result in `VmValue::Record(hid)` (`{ contents = res }`) for `Domain.spawn`.
    ///
    /// # Arguments
    /// * `thunk` - Zero-arg `(unit -> 'a)` closure.
    /// * `hid` - Destination `{ contents }` [`HeapId`].
    /// * `hooks` - Outer post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if `thunk` is non-callable or faults.
    fn spawn_inline_domain_cell(
        &mut self,
        thunk: VmValue,
        hid: HeapId,
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        let saved_frames = std::mem::take(&mut self.state.frames);
        let saved_stack = std::mem::take(&mut self.state.stack);
        let saved_handlers = std::mem::take(&mut self.state.handlers);
        let saved_status = std::mem::replace(&mut self.state.status, crate::vm::VmStatus::Running);
        let base_roots = self.transient_gc_roots.len();
        self.transient_gc_roots.push(hid);
        for f in &saved_frames {
            collect_frame_heap_refs(f, &mut self.transient_gc_roots);
        }
        for v in &saved_stack {
            collect_value_heap_refs(v, &mut self.transient_gc_roots);
        }
        for h in &saved_handlers {
            collect_handler_heap_refs(h, &mut self.transient_gc_roots);
        }
        collect_post_return_hooks_heap_refs(hooks, &mut self.transient_gc_roots);
        let run_res = self
            .apply_callable(thunk, vec![VmValue::Unit])
            .and_then(|()| self.run_until_halt());
        self.state.frames = saved_frames;
        self.state.stack = saved_stack;
        self.state.handlers = saved_handlers;
        self.state.status = saved_status;
        self.transient_gc_roots.truncate(base_roots);
        let res = run_res?;
        let _ = self
            .heap_record_mut(hid)
            .map(|m| m.insert(String::from("contents"), res));
        self.process_post_return_hooks(VmValue::Record(hid), hooks)
    }

    /// Appends all remaining unread bytes from input channel `fd` (`0` = `stdin`).
    ///
    /// # Arguments
    /// * `fd` - Channel descriptor.
    ///
    /// # Returns
    /// Remaining UTF-8 channel contents.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    fn read_all_from_in_channel(&mut self, fd: i64) -> String {
        if fd == 0 {
            let out = self
                .state
                .stdin_buffer
                .get(self.state.stdin_cursor..)
                .unwrap_or("")
                .to_owned();
            self.state.stdin_cursor = self.state.stdin_buffer.len();
            return out;
        }
        let ufd = u32::try_from(fd).unwrap_or(0);
        self.state
            .in_channels
            .get_mut(&ufd)
            .map_or_else(String::new, |ch| {
                let tail = ch.data.get(ch.cursor..).unwrap_or(&[]);
                let s = String::from_utf8_lossy(tail).into_owned();
                ch.cursor = ch.data.len();
                s
            })
    }

    /// Appends `bytes` to output channel `fd` (`1` = `stdout`, `2` = `stderr`, `>= 3` = file channel).
    ///
    /// # Arguments
    /// * `fd` - Output channel descriptor.
    /// * `bytes` - Bytes to write.
    pub(crate) fn write_to_out_channel(&mut self, fd: i64, bytes: &[u8]) {
        if fd == 1 {
            self.state.stdout.push_str(&String::from_utf8_lossy(bytes));
        } else if fd == 2 {
            self.state.stderr.push_str(&String::from_utf8_lossy(bytes));
        } else {
            let ufd = u32::try_from(fd).unwrap_or(0);
            if let Some(ch) = self.state.out_channels.get_mut(&ufd)
                && !ch.closed
            {
                ch.buffer.extend_from_slice(bytes);
            }
        }
    }

    /// Flushes (and optionally marks closed) file output channel `fd` onto the active [`olang_ports::fs::FsPort`].
    ///
    /// # Arguments
    /// * `fd` - Output channel descriptor.
    /// * `close_after` - Whether to mark the channel closed after flushing.
    ///
    /// # Returns
    /// `Ok(true)` if flushed cleanly, or `Ok(false)` if a `Sys_error` exception was raised.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on internal exception unwind error.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    fn flush_out_channel(&mut self, fd: i64, close_after: bool) -> OlangResult<bool> {
        if fd <= 2 {
            return Ok(true);
        }
        let ufd = u32::try_from(fd).unwrap_or(0);
        let pending = self.state.out_channels.get_mut(&ufd).and_then(|ch| {
            if ch.closed {
                None
            } else {
                if close_after {
                    ch.closed = true;
                }
                Some((ch.path.clone(), ch.buffer.clone()))
            }
        });
        if let Some((path, buf)) = pending
            && let Err(msg) = self.write_fs_bytes(&path, &buf)
        {
            self.raise_exception(make_unary_exn("Sys_error", VmValue::String(msg)))?;
            return Ok(false);
        }
        Ok(true)
    }
}

/// Pops the front element of `v` for `Queue.take` / `Queue.take_opt`.
///
/// # Arguments
/// * `v` - Backing queue vector.
///
/// # Returns
/// `Some(front)` if non-empty, else `None`.
fn pop_front_vec(v: &mut Vec<VmValue>) -> Option<VmValue> {
    if v.is_empty() {
        None
    } else {
        Some(v.remove(0))
    }
}

/// Extracts `(key, val)` from a 2-tuple [`VmValue::Tuple`].
///
/// # Arguments
/// * `entry` - Candidate `(key, val)` tuple.
///
/// # Returns
/// Borrowed `(key, val)` pair or `None`.
fn extract_kv_pair(entry: &VmValue) -> Option<(&VmValue, &VmValue)> {
    if let VmValue::Tuple(p) = entry {
        p.first().zip(p.get(1))
    } else {
        None
    }
}

/// Reads one `\n`-terminated line from `data` starting at `*cursor`, stripping trailing `\r`/`\n`.
///
/// # Arguments
/// * `data` - Channel byte buffer.
/// * `cursor` - Mutable byte offset.
///
/// # Returns
/// `Some(line)` if bytes remain, or `None` at EOF.
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
fn read_next_line_from_bytes(data: &[u8], cursor: &mut usize) -> Option<String> {
    let rem = data.get(*cursor..)?;
    if rem.is_empty() {
        return None;
    }
    if let Some(nl) = rem.iter().position(|&b| b == b'\n') {
        let slice = rem.get(..nl).unwrap_or(&[]);
        *cursor = cursor.saturating_add(nl).saturating_add(1);
        let stripped = slice.strip_suffix(b"\r").unwrap_or(slice);
        Some(String::from_utf8_lossy(stripped).into_owned())
    } else {
        *cursor = data.len();
        let stripped = rem.strip_suffix(b"\r").unwrap_or(rem);
        Some(String::from_utf8_lossy(stripped).into_owned())
    }
}

/// Reads a `u32` little-endian length prefix from `buf` at `*cur`.
///
/// # Arguments
/// * `buf` - Marshaled payload slice.
/// * `cur` - Mutable offset cursor.
///
/// # Returns
/// Decoded `usize` length.
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
fn read_marshal_len(buf: &[u8], cur: &mut usize) -> Option<usize> {
    let arr: [u8; 4] = buf.get(*cur..cur.saturating_add(4))?.try_into().ok()?;
    *cur = cur.saturating_add(4);
    usize::try_from(u32::from_le_bytes(arr)).ok()
}

/// Reads a `u32`-prefixed UTF-8 string from `buf` at `*cur`.
///
/// # Arguments
/// * `buf` - Marshaled payload slice.
/// * `cur` - Mutable offset cursor.
///
/// # Returns
/// Decoded `String`.
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
fn read_marshal_str(buf: &[u8], cur: &mut usize) -> Option<String> {
    let n = read_marshal_len(buf, cur)?;
    let slice = buf.get(*cur..cur.saturating_add(n))?;
    *cur = cur.saturating_add(n);
    std::str::from_utf8(slice).ok().map(str::to_owned)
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

/// Extends `String.*` and `Array.*` / `Bytes.*` operations invoked via `Vm::invoke_array_bytes_builtin`.
///
/// # Arguments
/// * `vm` - Mutable [`Vm`].
/// * `name` - Builtin key.
/// * `args` - Arguments.
/// * `hooks` - Post-return hooks.
///
/// # Returns
/// `Ok(true)` if `name` matched and executed an extra `String`/`Array`/`Bytes` helper, else `Ok(false)`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] when the matched builtin encounters a type or bounds error.
pub(super) fn try_invoke_extra_seq_builtin(
    vm: &mut Vm,
    name: &str,
    args: &[VmValue],
    hooks: &[PostReturnHook],
) -> OlangResult<bool> {
    match name {
        "String.contains" => {
            let s = extract_str(args.first())?;
            let ch = char::from(extract_char(args.get(1))?);
            vm.process_post_return_hooks(VmValue::Bool(s.contains(ch)), hooks)?;
            Ok(true)
        }
        "String.index_opt" => {
            let s = extract_str(args.first())?;
            let ch = extract_char(args.get(1))?;
            let out = s
                .as_bytes()
                .iter()
                .position(|&b| b == ch)
                .map_or_else(make_none, |i| {
                    make_some(VmValue::Int(i64::try_from(i).unwrap_or(0)))
                });
            vm.process_post_return_hooks(out, hooks)?;
            Ok(true)
        }
        "String.split_on_char" => {
            let ch = char::from(extract_char(args.first())?);
            let s = extract_str(args.get(1))?;
            let parts: Vec<VmValue> = s.split(ch).map(|p| VmValue::String(p.to_owned())).collect();
            vm.process_post_return_hooks(slice_to_ocaml_list(&parts), hooks)?;
            Ok(true)
        }
        "String.starts_with" => {
            let pfx = extract_str(args.first())?;
            let s = extract_str(args.get(1))?;
            vm.process_post_return_hooks(VmValue::Bool(s.starts_with(&pfx)), hooks)?;
            Ok(true)
        }
        "String.ends_with" => {
            let sfx = extract_str(args.first())?;
            let s = extract_str(args.get(1))?;
            vm.process_post_return_hooks(VmValue::Bool(s.ends_with(&sfx)), hooks)?;
            Ok(true)
        }
        "String.capitalize_ascii" => {
            let s = extract_str(args.first())?;
            let mut chars = s.chars();
            let out = chars.next().map_or_else(String::new, |first| {
                let mut r = first.to_ascii_uppercase().to_string();
                r.push_str(chars.as_str());
                r
            });
            vm.process_post_return_hooks(VmValue::String(out), hooks)?;
            Ok(true)
        }
        _ => try_invoke_extra_array_bytes_builtin(vm, name, args, hooks),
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
