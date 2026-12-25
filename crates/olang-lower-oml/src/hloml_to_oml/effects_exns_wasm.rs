// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Inline builtin primitives, WebAssembly host imports, `[@@noalloc]`/`[@@unboxed]` C FFI, and Murmur3 hash.

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use super::blocks_and_globals::{emit_alloc_and_init_block, emit_llvm_icmp};
use super::blocks_and_globals::{
    emit_fresh_runtime_id_tagged, emit_string_literal_global, is_routed_stdlib_prim,
};
use super::closures_and_calls::try_lower_wasm_ffi_prim;
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use super::{CustomIntKind, cast_type, emit_box_float, emit_llvm_i64_binop, emit_unbox_float};
use super::{FnLowerState, emit_symbol_c_ptr, emit_val_unit, lower_type_to_oml};
use crate::hloml_passes::find_attr;
use olang_mlir::builder::AttrFlag;
use olang_mlir::builder::BuiltinScalarType;
use olang_mlir::builder::FunctionBuilder;
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use olang_mlir::builder::LlvmIntBinOp;
use olang_mlir::builder::MlirAttr;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::OmlType;
use olang_mlir::builder::SsaVal;
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use olang_mlir::llvm_builder::LlvmIcmpPred;
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use olang_types::ocaml_abi::BlockTag;

/// Lowers `%identity`, `%obj_magic`, `%ignore`, `%obj_is_int`, `%floatofint`, `%intoffloat`, `%fresh_exn_id`, and `%wasm_*`.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `prim` - Normalized primitive name.
/// * `operands` - Source operand slice.
/// * `results` - Source result slice.
///
/// # Returns
/// `true` if `prim` was handled inline.
pub(super) fn try_lower_inline_builtin_prim(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    prim: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
) -> bool {
    if try_lower_wasm_ffi_prim(state, fb, prim, operands, results) {
        return true;
    }
    match prim {
        "%identity" | "%obj_magic" => {
            let v = state.op_oml(fb, operands, 0);
            state.bind_res_typed(fb, results, v);
            true
        }
        "%ignore" => {
            let _ = state.op_oml(fb, operands, 0);
            let out = emit_val_unit(fb);
            state.bind_res_typed(fb, results, out);
            true
        }
        "%obj_is_int" => {
            let v = state.op_oml(fb, operands, 0);
            let b = fb.oml().is_immediate(v);
            let out = fb.oml().tag_int(b);
            state.bind_res_typed(fb, results, out);
            true
        }
        "%floatofint" => {
            let op0 = state.op_oml(fb, operands, 0);
            let iv = fb.oml().untag_int(op0);
            let fv = fb.emit_op1(
                "llvm.sitofp",
                &[iv],
                Vec::new(),
                MlirType::Builtin(BuiltinScalarType::F64),
            );
            state.bind_float_res(fb, results, fv);
            true
        }
        "%intoffloat" => {
            let fv = state.op_f64(fb, operands, 0);
            let iv = fb.emit_op1(
                "llvm.fptosi",
                &[fv],
                Vec::new(),
                MlirType::Builtin(BuiltinScalarType::I64),
            );
            let tv = fb.oml().tag_int(iv);
            state.bind_res_typed(fb, results, tv);
            true
        }
        "%fresh_exn_id" => {
            let out = emit_fresh_runtime_id_tagged(fb);
            state.bind_res_typed(fb, results, out);
            true
        }
        _ => false,
    }
}

/// Extracts `[@@wasm_import]` passthrough attributes (`wasm_import_module`, `wasm_import_name`, `wasm_may_gc`)
/// from an `hloml.external_call` attribute list.
///
/// # Arguments
/// * `attrs` - Source `hloml.external_call` attribute slice.
/// * `is_noalloc` - Whether `[@@noalloc]` is attached to the external declaration.
///
/// # Returns
/// Pair `(forwarded_oml_attrs, has_wasm_import)`.
pub(super) fn collect_wasm_import_call_attrs(
    attrs: &[(String, MlirAttr)],
    is_noalloc: bool,
) -> (Vec<(String, MlirAttr)>, bool) {
    let mut out = Vec::new();
    if let Some(MlirAttr::Str(m)) = find_attr(attrs, "wasm_import_module")
        && let Some(MlirAttr::Str(n)) = find_attr(attrs, "wasm_import_name")
    {
        out.push((String::from("wasm_import_module"), MlirAttr::Str(m.clone())));
        out.push((String::from("wasm_import_name"), MlirAttr::Str(n.clone())));
        if !is_noalloc {
            out.push((
                String::from("wasm_may_gc"),
                MlirAttr::Flag(AttrFlag::Enabled),
            ));
        }
        return (out, true);
    }
    (out, false)
}

/// Lowers `hloml.external_call` primitives (`%identity`, `%floatofint`, `@olang_rt_io_*`, C/Wasm FFI).
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `operands` - Source operand slice.
/// * `results` - Source result slice.
/// * `attrs` - Operation attribute slice.
pub(super) fn lower_external_call_op(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) {
    let domain = state.domain;
    let val_ty = MlirType::Oml(OmlType::Value);
    let full_raw_prim = match find_attr(attrs, "primitive") {
        Some(MlirAttr::Str(s)) => s.clone(),
        _ => String::from("caml_c_primitive"),
    };
    let (raw_prim, inline_abi_sig) = match full_raw_prim.split_once("@@abi:") {
        Some((sym, sig)) => (sym.to_owned(), Some(sig.to_owned())),
        None => (full_raw_prim, None),
    };
    let prim = match raw_prim.as_str() {
        "%bytes_unsafe_get" => String::from("caml_bytes_unsafe_get"),
        "%bytes_unsafe_set" => String::from("caml_bytes_unsafe_set"),
        "%floatarray_length" => String::from("%array_length"),
        "%raise_with_backtrace" => String::from("%raise"),
        _ => raw_prim,
    };
    if try_lower_inline_builtin_prim(state, fb, &prim, operands, results) {
        return;
    }
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    if try_lower_boxed_word_prim(state, fb, &prim, operands, results) {
        return;
    }
    if try_lower_direct_io_prim(state, fb, &prim, operands, results) {
        return;
    }
    if is_routed_stdlib_prim(&prim) {
        let p_str = emit_string_literal_global(state, fb, &prim);
        let c_ptr = emit_symbol_c_ptr(fb, "olang_rt_stdlib_prim");
        let mut args = Vec::with_capacity(operands.len().saturating_add(1));
        args.push(p_str);
        for &o in operands {
            args.push(state.get_oml_val(fb, o));
        }
        fb.oml().frametable_anchor(&args);
        let mut ops = Vec::with_capacity(args.len().saturating_add(2));
        ops.push(domain);
        ops.push(c_ptr);
        ops.extend_from_slice(&args);
        let out = fb.emit_op1("oml.c_call_gc", &ops, Vec::new(), val_ty);
        state.bind_res_typed(fb, results, out);
        return;
    }
    let is_noalloc = matches!(
        find_attr(attrs, "noalloc"),
        Some(MlirAttr::Flag(AttrFlag::Enabled))
    );
    let (wasm_attrs, has_wasm_import) = collect_wasm_import_call_attrs(attrs, is_noalloc);
    let c_ptr = emit_symbol_c_ptr(fb, &prim);
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    {
        let abi_opt = inline_abi_sig
            .as_deref()
            .or_else(|| match find_attr(attrs, "abi_sig") {
                Some(MlirAttr::Str(s)) => Some(s.as_str()),
                _ => None,
            });
        if let Some(abi_sig) = abi_opt {
            lower_unboxed_c_call(
                state,
                fb,
                c_ptr,
                operands,
                results,
                abi_sig,
                (wasm_attrs, has_wasm_import, is_noalloc),
            );
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
    let _ = inline_abi_sig;
    emit_generic_c_call_op(
        state,
        fb,
        c_ptr,
        operands,
        results,
        (wasm_attrs, has_wasm_import, is_noalloc),
    );
}

/// Emits a generic `oml.c_call_noalloc` or `oml.c_call_gc` operation once intrinsic fast-paths fall through.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `c_ptr` - Target symbol pointer [`SsaVal`].
/// * `operands` - Source `hloml` operand slice.
/// * `results` - Destination result slice.
/// * `call_flags` - `(wasm_attrs, has_wasm_import, is_noalloc)` tuple.
pub(super) fn emit_generic_c_call_op(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    c_ptr: SsaVal,
    operands: &[SsaVal],
    results: &[SsaVal],
    call_flags: (Vec<(String, MlirAttr)>, bool, bool),
) {
    let (wasm_attrs, has_wasm_import, is_noalloc) = call_flags;
    let domain = state.domain;
    let val_ty = MlirType::Oml(OmlType::Value);
    if is_noalloc || has_wasm_import {
        let mut ops = Vec::with_capacity(operands.len().saturating_add(1));
        ops.push(c_ptr);
        let mut anchored = Vec::new();
        for &o in operands {
            let v = state.get_oml_val(fb, o);
            if has_wasm_import && !is_noalloc {
                anchored.push(v);
            }
            ops.push(v);
        }
        if !anchored.is_empty() {
            fb.oml().frametable_anchor(&anchored);
        }
        let res_ty = results.first().map_or(val_ty, |r| lower_type_to_oml(r.ty));
        let out = fb.emit_op1("oml.c_call_noalloc", &ops, wasm_attrs, res_ty);
        state.bind_res(results, out);
    } else {
        let mut args = Vec::with_capacity(operands.len());
        for &o in operands {
            args.push(state.get_oml_val(fb, o));
        }
        if !args.is_empty() {
            fb.oml().frametable_anchor(&args);
        }
        let mut ops = Vec::with_capacity(args.len().saturating_add(2));
        ops.push(domain);
        ops.push(c_ptr);
        ops.extend_from_slice(&args);
        let out = fb.emit_op1("oml.c_call_gc", &ops, Vec::new(), val_ty);
        state.bind_res_typed(fb, results, out);
    }
}

/// Unboxes `operands` according to `arg_specs` for [`lower_unboxed_c_call`].
///
/// # Arguments
/// * `state` - Active [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `c_ptr` - Callee symbol pointer [`SsaVal`].
/// * `operands` - Source `hloml` operand slice.
/// * `arg_specs` - Parsed per-parameter ABI tags.
/// * `anchor_vals` - Whether to anchor `!oml.value` arguments across a GC-capable `[@@wasm_import]`.
///
/// # Returns
/// Lowered `oml.c_call_noalloc` operand vector starting with `c_ptr`.
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub(super) fn unbox_c_call_operands(
    state: &FnLowerState,
    fb: &mut FunctionBuilder,
    c_ptr: SsaVal,
    operands: &[SsaVal],
    arg_specs: &[&str],
    anchor_vals: AttrFlag,
) -> Vec<SsaVal> {
    let val_ty = MlirType::Oml(OmlType::Value);
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    let i32_ty = MlirType::Builtin(BuiltinScalarType::I32);
    let mut ops = Vec::with_capacity(operands.len().saturating_add(1));
    let mut anchored = Vec::new();
    ops.push(c_ptr);
    for (idx, _o) in operands.iter().enumerate() {
        let spec = arg_specs.get(idx).copied().unwrap_or("val");
        let v = state.op_oml(fb, operands, idx);
        let lowered = match spec {
            "f64" => emit_unbox_float(fb, v),
            "i32" => {
                let c1 = fb.arith_const_i64(1);
                let lf = fb.oml().load_field(v, c1);
                let w = cast_type(fb, lf, i64_ty);
                fb.emit_op1("llvm.trunc", &[w], Vec::new(), i32_ty)
            }
            "i64" | "nat" => {
                let c1 = fb.arith_const_i64(1);
                let lf = fb.oml().load_field(v, c1);
                cast_type(fb, lf, i64_ty)
            }
            "bool_i32" => {
                let raw = fb.oml().untag_int(v);
                let c1 = fb.arith_const_i64(1);
                let bit = emit_llvm_i64_binop(fb, LlvmIntBinOp::And, raw, c1);
                fb.emit_op1("llvm.trunc", &[bit], Vec::new(), i32_ty)
            }
            "untagged" => fb.oml().untag_int(v),
            _ => {
                let cv = cast_type(fb, v, val_ty);
                if anchor_vals == AttrFlag::Enabled {
                    anchored.push(cv);
                }
                cv
            }
        };
        ops.push(lowered);
    }
    if !anchored.is_empty() {
        fb.oml().frametable_anchor(&anchored);
    }
    ops
}

/// Packs heterogeneous variadic `oml.c_call_noalloc` arguments into uniform `i64` SSA values
/// (recording `c_arg_tys = "..."`) so `oml`'s `variadic %any` IRDL verifier constraint holds.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `ops` - Mutable `oml.c_call_noalloc` operand vector (`[c_ptr, arg0, ...]`).
/// * `call_attrs` - Mutable attribute vector receiving `c_arg_tys` when heterogeneous.
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub(super) fn homogenize_c_call_noalloc_operands(
    fb: &mut FunctionBuilder,
    ops: &mut [SsaVal],
    call_attrs: &mut Vec<(String, MlirAttr)>,
) {
    let c_args = ops.get(1..).unwrap_or_default();
    let is_heterogeneous = c_args
        .first()
        .is_some_and(|first| c_args.iter().any(|v| v.ty != first.ty));
    if !is_heterogeneous {
        return;
    }
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    let mut tags = Vec::with_capacity(c_args.len());
    for slot in ops.iter_mut().skip(1) {
        let cur = *slot;
        let (tag, packed) = match cur.ty {
            MlirType::Builtin(BuiltinScalarType::F64) => (
                "f64",
                fb.emit_op1("llvm.bitcast", &[cur], Vec::new(), i64_ty),
            ),
            MlirType::Builtin(BuiltinScalarType::I32) => {
                ("i32", fb.emit_op1("llvm.zext", &[cur], Vec::new(), i64_ty))
            }
            MlirType::Builtin(BuiltinScalarType::I64) => ("i64", cur),
            MlirType::Hloml(_) | MlirType::Oml(_) | MlirType::Builtin(_) => {
                ("i64", cast_type(fb, cur, i64_ty))
            }
        };
        tags.push(tag);
        *slot = packed;
    }
    call_attrs.push((String::from("c_arg_tys"), MlirAttr::Str(tags.join(","))));
}

/// Lowers an `[@unboxed]` / `[@untagged]` / `[@@wasm_import]` FFI call carrying `abi_sig = "a0,a1,...->ret"`.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `c_ptr` - Target C/Wasm symbol pointer [`SsaVal`].
/// * `operands` - Source `hloml` operand slice.
/// * `results` - Source `hloml` result slice.
/// * `abi_sig` - Encoded `"arg0,arg1,...->ret"` C/Wasm ABI descriptor.
/// * `call_ctx` - `(forwarded_wasm_attrs, has_wasm_import, is_noalloc)` tuple.
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub(super) fn lower_unboxed_c_call(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    c_ptr: SsaVal,
    operands: &[SsaVal],
    results: &[SsaVal],
    abi_sig: &str,
    call_ctx: (Vec<(String, MlirAttr)>, bool, bool),
) {
    let (mut call_attrs, has_wasm_import, is_noalloc) = call_ctx;
    let val_ty = MlirType::Oml(OmlType::Value);
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    let i32_ty = MlirType::Builtin(BuiltinScalarType::I32);
    let f64_ty = MlirType::Builtin(BuiltinScalarType::F64);
    let (arg_part, ret_part) = abi_sig.split_once("->").unwrap_or(("", "val"));
    let arg_specs: Vec<&str> = if arg_part.is_empty() {
        Vec::new()
    } else {
        arg_part.split(',').collect()
    };
    let may_gc = if is_noalloc {
        AttrFlag::Disabled
    } else {
        if !has_wasm_import {
            call_attrs.push((
                String::from("wasm_may_gc"),
                MlirAttr::Flag(AttrFlag::Enabled),
            ));
        }
        AttrFlag::Enabled
    };
    let mut ops = unbox_c_call_operands(state, fb, c_ptr, operands, &arg_specs, may_gc);
    homogenize_c_call_noalloc_operands(fb, &mut ops, &mut call_attrs);
    if ret_part == "void" {
        call_attrs.push((
            String::from("c_ret_void"),
            MlirAttr::Flag(AttrFlag::Enabled),
        ));
    }
    let c_ret_ty = match ret_part {
        "f64" => f64_ty,
        "i32" | "bool_i32" => i32_ty,
        "i64" | "nat" | "untagged" => i64_ty,
        _ => val_ty,
    };
    let raw_out = fb.emit_op1("oml.c_call_noalloc", &ops, call_attrs, c_ret_ty);
    let boxed_out = box_unboxed_c_call_return(state.domain, fb, raw_out, ret_part, has_wasm_import);
    state.bind_res_typed(fb, results, boxed_out);
}

/// Boxes or tags the raw scalar result `raw_out` of an unboxed C/`WebAssembly` FFI call.
///
/// # Arguments
/// * `domain` - Active `!oml.domain_state` [`SsaVal`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `raw_out` - Raw `oml.c_call_noalloc` result [`SsaVal`].
/// * `ret_part` - Return ABI tag (`"f64"`, `"i32"`, `"i64"`, `"nat"`, `"bool_i32"`, `"untagged"`, `"void"`, `"val"`).
/// * `inline_custom_box` - When `true` (`[@@wasm_import]`), allocates `Custom_tag` blocks inline instead of `c_call_gc`.
///
/// # Returns
/// Boxed or tagged OCaml [`SsaVal`].
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub(super) fn box_unboxed_c_call_return(
    domain: SsaVal,
    fb: &mut FunctionBuilder,
    raw_out: SsaVal,
    ret_part: &str,
    inline_custom_box: bool,
) -> SsaVal {
    let val_ty = MlirType::Oml(OmlType::Value);
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    match ret_part {
        "f64" => emit_box_float(fb, domain, raw_out),
        "bool_i32" => {
            let wide = fb.emit_op1("llvm.zext", &[raw_out], Vec::new(), i64_ty);
            let z0 = fb.arith_const_i64(0);
            let flag_i1 = emit_llvm_icmp(fb, LlvmIcmpPred::Ne, wide, z0);
            fb.oml().tag_int(flag_i1)
        }
        "i32" if inline_custom_box => {
            let ext = fb.emit_op1("llvm.sext", &[raw_out], Vec::new(), i64_ty);
            let payload = cast_type(fb, ext, val_ty);
            let sym_p = emit_symbol_c_ptr(fb, "olang_custom_int32_ops");
            let ops_val = cast_type(fb, sym_p, val_ty);
            let ctag = fb.arith_const_i64(i64::from(BlockTag::Custom.to_byte()));
            emit_alloc_and_init_block(fb, domain, ctag, &[ops_val, payload])
        }
        "i64" | "nat" if inline_custom_box => {
            let sym = if ret_part == "i64" {
                "olang_custom_int64_ops"
            } else {
                "olang_custom_nativeint_ops"
            };
            let payload = cast_type(fb, raw_out, val_ty);
            let sym_p = emit_symbol_c_ptr(fb, sym);
            let ops_val = cast_type(fb, sym_p, val_ty);
            let ctag = fb.arith_const_i64(i64::from(BlockTag::Custom.to_byte()));
            emit_alloc_and_init_block(fb, domain, ctag, &[ops_val, payload])
        }
        "i32" => {
            let ext = fb.emit_op1("llvm.sext", &[raw_out], Vec::new(), i64_ty);
            let payload = cast_type(fb, ext, val_ty);
            let fn_p = emit_symbol_c_ptr(fb, "caml_copy_int32");
            fb.emit_op1(
                "oml.c_call_gc",
                &[domain, fn_p, payload],
                Vec::new(),
                val_ty,
            )
        }
        "i64" => {
            let payload = cast_type(fb, raw_out, val_ty);
            let fn_p = emit_symbol_c_ptr(fb, "caml_copy_int64");
            fb.emit_op1(
                "oml.c_call_gc",
                &[domain, fn_p, payload],
                Vec::new(),
                val_ty,
            )
        }
        "nat" => {
            let payload = cast_type(fb, raw_out, val_ty);
            let fn_p = emit_symbol_c_ptr(fb, "caml_copy_nativeint");
            fb.emit_op1(
                "oml.c_call_gc",
                &[domain, fn_p, payload],
                Vec::new(),
                val_ty,
            )
        }
        "untagged" => fb.oml().tag_int(raw_out),
        _ => raw_out,
    }
}

/// Emits boxed `int32`/`nativeint` division or remainder by delegating to `%int64_div`/`%int64_mod`.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `suffix` - `"div"` or `"mod"`.
/// * `lhs` - Sign-extended 64-bit dividend [`SsaVal`].
/// * `rhs` - Sign-extended 64-bit divisor [`SsaVal`].
///
/// # Returns
/// Computed 64-bit quotient or remainder [`SsaVal`].
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub(super) fn emit_boxed_div_mod_i64(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    suffix: &str,
    lhs: SsaVal,
    rhs: SsaVal,
) -> SsaVal {
    let val_ty = MlirType::Oml(OmlType::Value);
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    let c1 = fb.arith_const_i64(1);
    let i64_sym = emit_symbol_c_ptr(fb, "olang_custom_int64_ops");
    let i64_ops = cast_type(fb, i64_sym, val_ty);
    let ctag = fb.arith_const_i64(i64::from(BlockTag::Custom.to_byte()));
    let lhs_v = cast_type(fb, lhs, val_ty);
    let rhs_v = cast_type(fb, rhs, val_ty);
    let b_l = emit_alloc_and_init_block(fb, state.domain, ctag, &[i64_ops, lhs_v]);
    let b_r = emit_alloc_and_init_block(fb, state.domain, ctag, &[i64_ops, rhs_v]);
    let p_name = if suffix == "div" {
        "%int64_div"
    } else {
        "%int64_mod"
    };
    let p_str = emit_string_literal_global(state, fb, p_name);
    let c_ptr = emit_symbol_c_ptr(fb, "olang_rt_stdlib_prim");
    fb.oml().frametable_anchor(&[p_str, b_l, b_r]);
    let quot_blk = fb.emit_op1(
        "oml.c_call_gc",
        &[state.domain, c_ptr, p_str, b_l, b_r],
        Vec::new(),
        val_ty,
    );
    let quot_field = fb.oml().load_field(quot_blk, c1);
    cast_type(fb, quot_field, i64_ty)
}

/// Lowers core `Stdlib` string-length and output primitives directly to `@olang_rt_io_*` entrypoints.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `prim` - Normalized primitive name.
/// * `operands` - Call operand slice.
/// * `results` - Call result slice.
///
/// # Returns
/// `true` if `prim` was lowered and bound into `results`, else `false`.
pub(super) fn try_lower_direct_io_prim(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    prim: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
) -> bool {
    let domain = state.domain;
    match prim {
        "caml_ml_string_length" | "%string_length" => {
            let s = state.op_oml(fb, operands, 0);
            let out = fb.oml().direct_call(domain, "olang_rt_io_string_len", &[s]);
            state.bind_res_typed(fb, results, out);
            true
        }
        "caml_format_int" => {
            let fmt = state.op_oml(fb, operands, 0);
            let n = state.op_oml(fb, operands, 1);
            let out = fb
                .oml()
                .direct_call(domain, "olang_rt_io_format_int", &[fmt, n]);
            state.bind_res_typed(fb, results, out);
            true
        }
        "caml_ml_open_descriptor_out" => {
            let fd = state.op_oml(fb, operands, 0);
            let out = fb
                .oml()
                .direct_call(domain, "olang_rt_io_open_desc_out", &[fd]);
            state.bind_res_typed(fb, results, out);
            true
        }
        "caml_ml_output" | "caml_ml_output_bytes" => {
            let ch = state.op_oml(fb, operands, 0);
            let buf = state.op_oml(fb, operands, 1);
            let pos = state.op_oml(fb, operands, 2);
            let len = state.op_oml(fb, operands, 3);
            let out = fb
                .oml()
                .direct_call(domain, "olang_rt_io_output", &[ch, buf, pos, len]);
            state.bind_res(results, out);
            true
        }
        "caml_ml_output_char" => {
            let ch = state.op_oml(fb, operands, 0);
            let c = state.op_oml(fb, operands, 1);
            let out = fb
                .oml()
                .direct_call(domain, "olang_rt_io_output_char", &[ch, c]);
            state.bind_res(results, out);
            true
        }
        "caml_ml_flush" => {
            let ch = state.op_oml(fb, operands, 0);
            let out = fb.oml().direct_call(domain, "olang_rt_io_flush", &[ch]);
            state.bind_res(results, out);
            true
        }
        "caml_make_vect" => {
            let n = state.op_oml(fb, operands, 0);
            let init = state.op_oml(fb, operands, 1);
            let out = fb
                .oml()
                .direct_call(domain, "olang_rt_make_vect", &[n, init]);
            state.bind_res_typed(fb, results, out);
            true
        }
        "caml_hashtbl_ctl" => {
            let cmd = state.op_oml(fb, operands, 0);
            let out = fb.oml().direct_call(domain, "olang_rt_hashtbl_ctl", &[cmd]);
            state.bind_res_typed(fb, results, out);
            true
        }
        #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
        "caml_hash" if operands.len() == 4 => {
            emit_inline_caml_hash_op(state, fb, operands, results);
            true
        }
        _ => false,
    }
}

/// Mixes one 32-bit unsigned lane `k_u32` (stored zero-extended in `i64`) into Murmur3-32 state `h_u32`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `h_u32` - Zero-extended 32-bit Murmur3 accumulator (`i64` with bits `32..63 == 0`).
/// * `k_u32` - Zero-extended 32-bit input lane (`i64`).
///
/// # Returns
/// Updated zero-extended 32-bit Murmur3 accumulator (`i64` with bits `32..63 == 0`).
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub(super) fn emit_murmur3_mix32_lane(
    fb: &mut FunctionBuilder,
    h_u32: SsaVal,
    k_u32: SsaVal,
) -> SsaVal {
    let mask32 = fb.arith_const_i64(0xFFFF_FFFF);
    let c1 = fb.arith_const_i64(0xcc9e_2d51);
    let c2 = fb.arith_const_i64(0x1b87_3593);
    let c3 = fb.arith_const_i64(0xe654_6b64);
    let c5 = fb.arith_const_i64(5);
    let s15 = fb.arith_const_i64(15);
    let s17 = fb.arith_const_i64(17);
    let s13 = fb.arith_const_i64(13);
    let s19 = fb.arith_const_i64(19);

    let m1_raw = emit_llvm_i64_binop(fb, LlvmIntBinOp::Mul, k_u32, c1);
    let m1 = emit_llvm_i64_binop(fb, LlvmIntBinOp::And, m1_raw, mask32);
    let r1_lo = emit_llvm_i64_binop(fb, LlvmIntBinOp::Shl, m1, s15);
    let r1_hi = emit_llvm_i64_binop(fb, LlvmIntBinOp::Lshr, m1, s17);
    let r1 = emit_llvm_i64_binop(fb, LlvmIntBinOp::Or, r1_lo, r1_hi);
    let k1 = emit_llvm_i64_binop(fb, LlvmIntBinOp::Mul, r1, c2);
    let hx_raw = emit_llvm_i64_binop(fb, LlvmIntBinOp::Xor, h_u32, k1);
    let hx = emit_llvm_i64_binop(fb, LlvmIntBinOp::And, hx_raw, mask32);
    let r2_lo = emit_llvm_i64_binop(fb, LlvmIntBinOp::Shl, hx, s13);
    let r2_hi = emit_llvm_i64_binop(fb, LlvmIntBinOp::Lshr, hx, s19);
    let r2 = emit_llvm_i64_binop(fb, LlvmIntBinOp::Or, r2_lo, r2_hi);
    let mul5 = emit_llvm_i64_binop(fb, LlvmIntBinOp::Mul, r2, c5);
    let add_c3 = emit_llvm_i64_binop(fb, LlvmIntBinOp::Add, mul5, c3);
    emit_llvm_i64_binop(fb, LlvmIntBinOp::And, add_c3, mask32)
}

/// Emits an inline immediate Murmur3-32 fast path for `caml_hash(count, limit, seed, obj)`,
/// falling back to `@caml_hash` `oml.c_call_noalloc` for heap blocks or non-positive limits.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `operands` - `[count, limit, seed, obj]` operand slice.
/// * `results` - Destination result slice.
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub(super) fn emit_inline_caml_hash_op(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    operands: &[SsaVal],
    results: &[SsaVal],
) {
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    let i1_ty = MlirType::Builtin(BuiltinScalarType::I1);
    let val_ty = MlirType::Oml(OmlType::Value);

    let count_v = state.op_oml(fb, operands, 0);
    let limit_v = state.op_oml(fb, operands, 1);
    let seed_v = state.op_oml(fb, operands, 2);
    let obj_v = state.op_oml(fb, operands, 3);

    let count_w = cast_type(fb, count_v, i64_ty);
    let limit_w = cast_type(fb, limit_v, i64_ty);
    let obj_w = cast_type(fb, obj_v, i64_ty);
    let c0 = fb.arith_const_i64(0);
    let c1 = fb.arith_const_i64(1);

    let low_bit = emit_llvm_i64_binop(fb, LlvmIntBinOp::And, obj_w, c1);
    let is_imm = emit_llvm_icmp(fb, LlvmIcmpPred::Ne, low_bit, c0);
    let cnt_pos = emit_llvm_icmp(fb, LlvmIcmpPred::Sgt, count_w, c1);
    let lim_pos = emit_llvm_icmp(fb, LlvmIcmpPred::Sgt, limit_w, c1);
    let both_pos = fb.emit_op1("llvm.and", &[cnt_pos, lim_pos], Vec::new(), i1_ty);
    let fast_ok = fb.emit_op1("llvm.and", &[is_imm, both_pos], Vec::new(), i1_ty);

    let (imm_blk, _) = fb.create_block(&[]);
    let (slow_blk, _) = fb.create_block(&[]);
    let (join_blk, join_args) = fb.create_block(&[val_ty]);
    fb.cf_cond_br(fast_ok, imm_blk, &[], slow_blk, &[]);

    let _ = fb.switch_to_block(imm_blk);
    let mask32 = fb.arith_const_i64(0xFFFF_FFFF);
    let mask30 = fb.arith_const_i64(0x3FFF_FFFF);
    let s32 = fb.arith_const_i64(32);
    let s16 = fb.arith_const_i64(16);
    let s13 = fb.arith_const_i64(13);
    let fc1 = fb.arith_const_i64(0x85eb_ca6b);
    let fc2 = fb.arith_const_i64(0xc2b2_ae35);

    let seed_untagged = fb.oml().untag_int(seed_v);
    let seed_u32 = emit_llvm_i64_binop(fb, LlvmIntBinOp::And, seed_untagged, mask32);
    let lo_u32 = emit_llvm_i64_binop(fb, LlvmIntBinOp::And, obj_w, mask32);
    let hi_u32 = emit_llvm_i64_binop(fb, LlvmIntBinOp::Lshr, obj_w, s32);
    let h_lo = emit_murmur3_mix32_lane(fb, seed_u32, lo_u32);
    let h_hi = emit_murmur3_mix32_lane(fb, h_lo, hi_u32);

    let h_hi_s16 = emit_llvm_i64_binop(fb, LlvmIntBinOp::Lshr, h_hi, s16);
    let f1_x = emit_llvm_i64_binop(fb, LlvmIntBinOp::Xor, h_hi, h_hi_s16);
    let f1_mul = emit_llvm_i64_binop(fb, LlvmIntBinOp::Mul, f1_x, fc1);
    let f1 = emit_llvm_i64_binop(fb, LlvmIntBinOp::And, f1_mul, mask32);
    let f1_s13 = emit_llvm_i64_binop(fb, LlvmIntBinOp::Lshr, f1, s13);
    let f2_x = emit_llvm_i64_binop(fb, LlvmIntBinOp::Xor, f1, f1_s13);
    let f2_mul = emit_llvm_i64_binop(fb, LlvmIntBinOp::Mul, f2_x, fc2);
    let f2 = emit_llvm_i64_binop(fb, LlvmIntBinOp::And, f2_mul, mask32);
    let f2_s16 = emit_llvm_i64_binop(fb, LlvmIntBinOp::Lshr, f2, s16);
    let f3 = emit_llvm_i64_binop(fb, LlvmIntBinOp::Xor, f2, f2_s16);
    let h30 = emit_llvm_i64_binop(fb, LlvmIntBinOp::And, f3, mask30);
    let imm_res = fb.oml().tag_int(h30);
    fb.cf_br(join_blk, &[imm_res]);

    let _ = fb.switch_to_block(slow_blk);
    let c_ptr = emit_symbol_c_ptr(fb, "caml_hash");
    let slow_res = fb.emit_op1(
        "oml.c_call_noalloc",
        &[c_ptr, count_v, limit_v, seed_v, obj_v],
        Vec::new(),
        val_ty,
    );
    fb.cf_br(join_blk, &[slow_res]);

    let _ = fb.switch_to_block(join_blk);
    let merged = join_args.first().copied().unwrap_or(imm_res);
    state.bind_res_typed(fb, results, merged);
}

/// Lowers `%int32_*`, `%int64_*`, and `%nativeint_*` arithmetic, bitwise, shift, conversion, and division intrinsics.
///
/// Keeps intermediate results unboxed in [`FnLowerState::raw_custom_int_map`], allocating `Custom_tag`
/// blocks only when [`FnLowerState::boxed_uses`] requires a boxed `!oml.value`.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `prim` - Intrinsic name string.
/// * `operands` - Source operand slice.
/// * `results` - Destination result slice.
///
/// # Returns
/// `true` when `prim` was handled as a `%int32_*`, `%int64_*`, or `%nativeint_*` intrinsic.
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub(super) fn try_lower_boxed_word_prim(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    prim: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
) -> bool {
    let (kind, suffix) = if let Some(s) = prim.strip_prefix("%int32_") {
        (CustomIntKind::Int32, s)
    } else if let Some(s) = prim.strip_prefix("%int64_") {
        (CustomIntKind::Int64, s)
    } else if let Some(s) = prim.strip_prefix("%nativeint_") {
        (CustomIntKind::Nativeint, s)
    } else {
        return false;
    };
    let is_i32 = kind == CustomIntKind::Int32;
    let c32 = fb.arith_const_i64(32);
    let sext_low32 = |b: &mut FunctionBuilder, v: SsaVal| -> SsaVal {
        let sh = emit_llvm_i64_binop(b, LlvmIntBinOp::Shl, v, c32);
        emit_llvm_i64_binop(b, LlvmIntBinOp::Ashr, sh, c32)
    };
    if suffix == "of_int" {
        let src_t = state.op_oml(fb, operands, 0);
        let untagged = fb.oml().untag_int(src_t);
        let raw_i64 = if is_i32 {
            sext_low32(fb, untagged)
        } else {
            untagged
        };
        state.bind_custom_int_res(fb, results, kind, raw_i64);
        return true;
    }
    if suffix == "to_int" {
        let Some(&op0) = operands.first() else {
            return false;
        };
        let raw_i64 = state.get_custom_int_i64(fb, op0, is_i32);
        let tagged = fb.oml().tag_int(raw_i64);
        state.bind_res_typed(fb, results, tagged);
        return true;
    }
    let Some(&lhs_src) = operands.first() else {
        return false;
    };
    let lhs = state.get_custom_int_i64(fb, lhs_src, is_i32);

    let computed_i64 = match suffix {
        "neg" => {
            let zero = fb.arith_const_i64(0);
            emit_llvm_i64_binop(fb, LlvmIntBinOp::Sub, zero, lhs)
        }
        "add" | "sub" | "mul" | "and" | "or" | "xor" => {
            let Some(&rhs_src) = operands.get(1) else {
                return false;
            };
            let rhs = state.get_custom_int_i64(fb, rhs_src, is_i32);
            let op = match suffix {
                "add" => LlvmIntBinOp::Add,
                "sub" => LlvmIntBinOp::Sub,
                "mul" => LlvmIntBinOp::Mul,
                "and" => LlvmIntBinOp::And,
                "or" => LlvmIntBinOp::Or,
                _ => LlvmIntBinOp::Xor,
            };
            emit_llvm_i64_binop(fb, op, lhs, rhs)
        }
        "lsl" | "lsr" | "asr" => {
            let sh_tagged = state.op_oml(fb, operands, 1);
            let sh_raw = fb.oml().untag_int(sh_tagged);
            let mask = fb.arith_const_i64(if is_i32 { 31 } else { 63 });
            let amt = emit_llvm_i64_binop(fb, LlvmIntBinOp::And, sh_raw, mask);
            let base = if is_i32 && suffix == "lsr" {
                let u32_mask = fb.arith_const_i64(0xFFFF_FFFF);
                emit_llvm_i64_binop(fb, LlvmIntBinOp::And, lhs, u32_mask)
            } else {
                lhs
            };
            let op = match suffix {
                "lsl" => LlvmIntBinOp::Shl,
                "lsr" => LlvmIntBinOp::Lshr,
                _ => LlvmIntBinOp::Ashr,
            };
            emit_llvm_i64_binop(fb, op, base, amt)
        }
        "div" | "mod" => {
            let Some(&rhs_src) = operands.get(1) else {
                return false;
            };
            let rhs = state.get_custom_int_i64(fb, rhs_src, is_i32);
            emit_boxed_div_mod_i64(state, fb, suffix, lhs, rhs)
        }
        _ => return false,
    };

    let final_i64 = if is_i32 {
        sext_low32(fb, computed_i64)
    } else {
        computed_i64
    };
    state.bind_custom_int_res(fb, results, kind, final_i64);
    true
}
