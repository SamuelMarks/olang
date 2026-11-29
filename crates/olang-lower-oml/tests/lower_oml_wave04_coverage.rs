// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Wave 04 targeted 100.00% function, line, and branch coverage suite for `olang-lower-oml`.

use std::path::Path;

use olang_error::{OlangError, OlangResult};
use olang_lower_hloml::lower_typed_module_to_spec;
use olang_lower_oml::{
    hloml_passes::{canonicalize_hloml, optimize_hloml, specialize_modules},
    hloml_to_oml::convert_hloml_to_oml,
    mlir_parser::parse_verified_mlir_to_spec,
    oml_passes::optimize_oml,
    oml_to_llvm::convert_oml_to_llvm_verified,
};
use olang_mlir::{MeliorBackend, MlirEngine, Unregistered, VerifiedMlirText};
use olang_sema::{SemaConfig, check_implementation};

/// Non-panicking boolean assertion helper.
///
/// # Arguments
/// * `cond` - Expected `true` condition.
/// * `msg` - Failure diagnostic string.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `cond` is `false`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "lower_oml_wave04_coverage",
            message: msg.to_owned(),
        })
    }
}

/// Verifies `ir` against registered IRDL dialects, lowers `hloml -> oml -> llvm`, and verifies the LLVM module.
///
/// # Arguments
/// * `unit` - Compilation unit label.
/// * `ir` - Textual `hloml` MLIR module source.
///
/// # Returns
/// Canonical verified MLIR `llvm` dialect text.
///
/// # Errors
/// Returns [`OlangError`] on MLIR/IRDL parse, lowering, or verification failure.
fn lower_and_verify_hloml_ir(unit: &str, ir: &str) -> OlangResult<String> {
    let mut backend = MeliorBackend::new();
    let engine = MlirEngine::<Unregistered>::new(&mut backend).register_olang_dialects()?;
    let spec = parse_verified_mlir_to_spec(unit, &VerifiedMlirText::new(ir.to_owned()))?;
    let oml = convert_hloml_to_oml(&spec)?;
    let llvm = convert_oml_to_llvm_verified(unit, &oml, &engine)?;
    Ok(llvm.as_str().to_owned())
}

/// HLOML fixture mutating a `hloml.pack_module` result via `hloml.mutate_field` so neither
/// `fold_pack_unpack_and_box_in_fn` (`L349`) nor `collect_packed_modules_in_fn` (`L483`) treats it as immutable.
const MUTATED_MODULE_HLOML_IR: &str = r#"
module {
  func.func private @consume_mod(%m: !hloml.module) -> !hloml.val {
    %c0 = arith.constant 0 : i64
    %i0 = "hloml.const_int"(%c0) : (i64) -> !hloml.int
    %v = "hloml.unpack_module"(%m, %i0) : (!hloml.module, !hloml.int) -> !hloml.val
    return %v : !hloml.val
  }

  func.func @mutated_module_entry(%x: !hloml.int) -> !hloml.val {
    %c0 = arith.constant 0 : i64
    %i0 = "hloml.const_int"(%c0) : (i64) -> !hloml.int
    %bx = "hloml.box_val"(%x) : (!hloml.int) -> !hloml.val
    %pm = "hloml.pack_module"(%bx) : (!hloml.val) -> !hloml.module
    %u0 = "hloml.mutate_field"(%pm, %i0, %bx) : (!hloml.module, !hloml.int, !hloml.val) -> !hloml.unit
    %unp = "hloml.unpack_module"(%pm, %i0) : (!hloml.module, !hloml.int) -> !hloml.val
    %res = call @consume_mod(%pm) : (!hloml.module) -> !hloml.val
    return %res : !hloml.val
  }
}
"#;

/// Covers `!mutated_ids.contains(&res.id) == false` on `hloml.pack_module` in `hloml_passes.rs` (`L349`, `L483`).
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn hloml_passes_mutated_pack_module_branches_covered() -> OlangResult<()> {
    let mut backend = MeliorBackend::new();
    let engine = MlirEngine::<Unregistered>::new(&mut backend).register_olang_dialects()?;
    let verified = engine.parse_and_verify_stdin(MUTATED_MODULE_HLOML_IR)?;
    let spec = parse_verified_mlir_to_spec("mutated_mod.mlir", &verified)?;
    let canon = canonicalize_hloml(&spec);
    let spec_mod = specialize_modules(&spec);
    let opt = optimize_hloml(&spec);
    let verified_opt = engine.build_and_verify_module("mutated_mod_opt", &opt)?;
    check(
        canon.functions.len() == 2
            && spec_mod.functions.len() == 2
            && !verified_opt.as_str().contains("__modspec_"),
        "mutated pack_module preserved without specialization or stale folding",
    )
}

/// HLOML fixture covering polymorphic `cmp` (`ne` -> `caml_notequal`), `make_exn {dynamic_tag = true}`,
/// `record_with_update {slots = array<i64: ...>}`, 0-slot `make_object`, primitive aliases, `%obj_is_int`, and `%fresh_exn_id`.
const AGGREGATE_AND_ALIAS_HLOML_IR: &str = r#"
module {
  func.func @agg_and_aliases(%v_any: !hloml.val, %rec_in: !hloml.record, %bytes_in: !hloml.bytes, %farr_in: !hloml.float_array) -> !hloml.tuple {
    %c0 = arith.constant 0 : i64
    %i0 = "hloml.const_int"(%c0) : (i64) -> !hloml.int
    %cmp_ne = "hloml.cmp"(%v_any, %v_any) {predicate = "ne"} : (!hloml.val, !hloml.val) -> !hloml.bool
    %exn_dyn = "hloml.make_exn"(%v_any, %i0) {dynamic_tag = true, exn = "LocalGenExn"} : (!hloml.val, !hloml.int) -> !hloml.adt
    %rec_upd = "hloml.record_with_update"(%rec_in, %v_any, %v_any) {slots = array<i64: 0, 1>} : (!hloml.record, !hloml.val, !hloml.val) -> !hloml.record
    %obj0 = "hloml.make_object"() : () -> !hloml.object
    %ch = "hloml.external_call"(%bytes_in, %i0) {primitive = "%bytes_unsafe_get"} : (!hloml.bytes, !hloml.int) -> !hloml.char
    %u_set = "hloml.external_call"(%bytes_in, %i0, %ch) {primitive = "%bytes_unsafe_set"} : (!hloml.bytes, !hloml.int, !hloml.char) -> !hloml.unit
    %flen = "hloml.external_call"(%farr_in) {primitive = "%floatarray_length"} : (!hloml.float_array) -> !hloml.int
    %r_bt = "hloml.external_call"(%exn_dyn) {primitive = "%raise_with_backtrace"} : (!hloml.adt) -> !hloml.val
    %is_i = "hloml.external_call"(%v_any) {primitive = "%obj_is_int"} : (!hloml.val) -> !hloml.bool
    %eid = "hloml.external_call"() {primitive = "%fresh_exn_id"} : () -> !hloml.int
    %out = "hloml.construct_tuple"(%cmp_ne, %rec_upd, %obj0, %u_set, %flen, %r_bt, %is_i, %eid) : (!hloml.bool, !hloml.record, !hloml.object, !hloml.unit, !hloml.int, !hloml.val, !hloml.bool, !hloml.int) -> !hloml.tuple
    return %out : !hloml.tuple
  }
}
"#;

/// Covers lines `1324`, `1443`, `1632-1636`, `1878-1879`, `2400-2403`, `2406-2416` in `hloml_to_oml.rs`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn hloml_to_oml_aggregates_exn_objects_and_prim_aliases_covered() -> OlangResult<()> {
    let llvm = lower_and_verify_hloml_ir("agg_aliases", AGGREGATE_AND_ALIAS_HLOML_IR)?;
    check(
        llvm.contains("@caml_notequal") && llvm.contains("@__olang_oo_id_block"),
        "caml_notequal and fresh_exn_id lowered and verified",
    )
}

/// HLOML fixture exercising inline `@@abi:` and attribute `abi_sig` C FFI calls across all parameter/return specs.
const UNBOXED_FFI_ABI_HLOML_IR: &str = r#"
module {
  func.func @unboxed_ffi_all(%f_in: !hloml.float, %i32_in: !hloml.int32, %i64_in: !hloml.int64, %nat_in: !hloml.nativeint, %int_in: !hloml.int, %val_in: !hloml.val) -> !hloml.tuple {
    %u_f64 = "hloml.external_call"(%f_in, %i32_in, %i64_in, %nat_in, %int_in, %val_in) {primitive = "c_stub_f64@@abi:f64,i32,i64,nat,untagged,val->f64"} : (!hloml.float, !hloml.int32, !hloml.int64, !hloml.nativeint, !hloml.int, !hloml.val) -> !hloml.float
    %u_i32 = "hloml.external_call"(%i32_in) {abi_sig = "i32->i32", primitive = "c_stub_i32"} : (!hloml.int32) -> !hloml.int32
    %u_i64 = "hloml.external_call"(%i64_in) {abi_sig = "i64->i64", primitive = "c_stub_i64"} : (!hloml.int64) -> !hloml.int64
    %u_nat = "hloml.external_call"(%nat_in) {abi_sig = "nat->nat", primitive = "c_stub_nat"} : (!hloml.nativeint) -> !hloml.nativeint
    %u_unt = "hloml.external_call"() {abi_sig = "->untagged", primitive = "c_stub_unt"} : () -> !hloml.int
    %u_val = "hloml.external_call"(%val_in) {abi_sig = "val_only", primitive = "c_stub_val"} : (!hloml.val) -> !hloml.val
    %out = "hloml.construct_tuple"(%u_f64, %u_i32, %u_i64, %u_nat, %u_unt, %u_val) : (!hloml.float, !hloml.int32, !hloml.int64, !hloml.nativeint, !hloml.int, !hloml.val) -> !hloml.tuple
    return %out : !hloml.tuple
  }
}
"#;

/// Covers `@@abi:`, `abi_sig`, and all branches of `lower_unboxed_c_call` (`2396`, `2447`, `2450-2570`) in `hloml_to_oml.rs`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn hloml_to_oml_unboxed_ffi_abi_sigs_covered() -> OlangResult<()> {
    let llvm = lower_and_verify_hloml_ir("unboxed_ffi", UNBOXED_FFI_ABI_HLOML_IR)?;
    check(
        llvm.contains("@c_stub_f64")
            && llvm.contains("@caml_copy_int32")
            && llvm.contains("@caml_copy_int64")
            && llvm.contains("@caml_copy_nativeint"),
        "all unboxed/untagged C FFI stubs and boxing helpers emitted",
    )
}

/// HLOML fixture exercising every `%int32_*` and `%nativeint_*` intrinsic and bailout branch in `try_lower_boxed_word_prim`.
const BOXED_WORD_PRIMS_HLOML_IR: &str = r#"
module {
  func.func @boxed_word_prims(%a32: !hloml.int32, %b32: !hloml.int32, %an: !hloml.nativeint, %bn: !hloml.nativeint, %sh: !hloml.int, %fmt: !hloml.string) -> !hloml.tuple {
    %o_i32 = "hloml.external_call"(%sh) {primitive = "%int32_of_int"} : (!hloml.int) -> !hloml.int32
    %t_i32 = "hloml.external_call"(%a32) {primitive = "%int32_to_int"} : (!hloml.int32) -> !hloml.int
    %n_neg_bail = "hloml.external_call"(%an) {primitive = "%nativeint_neg"} : (!hloml.nativeint) -> !hloml.nativeint
    %fmt_bail = "hloml.external_call"(%fmt, %a32) {primitive = "%int32_format"} : (!hloml.string, !hloml.int32) -> !hloml.string

    %neg32 = "hloml.external_call"(%a32) {primitive = "%int32_neg"} : (!hloml.int32) -> !hloml.int32
    %add32 = "hloml.external_call"(%neg32, %b32) {primitive = "%int32_add"} : (!hloml.int32, !hloml.int32) -> !hloml.int32
    %sub32 = "hloml.external_call"(%add32, %b32) {primitive = "%int32_sub"} : (!hloml.int32, !hloml.int32) -> !hloml.int32
    %mul32 = "hloml.external_call"(%sub32, %b32) {primitive = "%int32_mul"} : (!hloml.int32, !hloml.int32) -> !hloml.int32
    %lsl32 = "hloml.external_call"(%mul32, %sh) {primitive = "%int32_lsl"} : (!hloml.int32, !hloml.int) -> !hloml.int32
    %lsr32 = "hloml.external_call"(%lsl32, %sh) {primitive = "%int32_lsr"} : (!hloml.int32, !hloml.int) -> !hloml.int32
    %asr32 = "hloml.external_call"(%lsr32, %sh) {primitive = "%int32_asr"} : (!hloml.int32, !hloml.int) -> !hloml.int32
    %div32 = "hloml.external_call"(%asr32, %b32) {primitive = "%int32_div"} : (!hloml.int32, !hloml.int32) -> !hloml.int32

    %addn = "hloml.external_call"(%an, %bn) {primitive = "%nativeint_add"} : (!hloml.nativeint, !hloml.nativeint) -> !hloml.nativeint
    %andn = "hloml.external_call"(%addn, %bn) {primitive = "%nativeint_and"} : (!hloml.nativeint, !hloml.nativeint) -> !hloml.nativeint
    %orn = "hloml.external_call"(%andn, %bn) {primitive = "%nativeint_or"} : (!hloml.nativeint, !hloml.nativeint) -> !hloml.nativeint
    %xorn = "hloml.external_call"(%orn, %bn) {primitive = "%nativeint_xor"} : (!hloml.nativeint, !hloml.nativeint) -> !hloml.nativeint
    %lsrn = "hloml.external_call"(%xorn, %sh) {primitive = "%nativeint_lsr"} : (!hloml.nativeint, !hloml.int) -> !hloml.nativeint
    %modn = "hloml.external_call"(%lsrn, %bn) {primitive = "%nativeint_mod"} : (!hloml.nativeint, !hloml.nativeint) -> !hloml.nativeint

    %out = "hloml.construct_tuple"(%o_i32, %t_i32, %n_neg_bail, %fmt_bail, %div32, %modn) : (!hloml.int32, !hloml.int, !hloml.nativeint, !hloml.string, !hloml.int32, !hloml.nativeint) -> !hloml.tuple
    return %out : !hloml.tuple
  }
}
"#;

/// Covers `try_lower_boxed_word_prim` and `emit_boxed_div_mod_i64` (`2418-2420`, `2583-2722`) in `hloml_to_oml.rs`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn hloml_to_oml_boxed_int32_and_nativeint_prims_covered() -> OlangResult<()> {
    let llvm = lower_and_verify_hloml_ir("boxed_words", BOXED_WORD_PRIMS_HLOML_IR)?;
    check(
        llvm.contains("@olang_custom_int32_ops")
            && llvm.contains("@olang_custom_nativeint_ops")
            && llvm.contains("@olang_custom_int64_ops"),
        "int32, nativeint, and int64 custom ops symbols emitted",
    )
}

/// OML fixture covering domainless GC-rooted functions (`has_domain_arg == false`, `L2184`) and
/// single-parameter non-identity return blocks (`operands.iter().any(...) == false`, `L2281`).
const OML_DOMAINLESS_AND_RET_IR: &str = r"
module {
  func.func private @ext_step(i64) -> i64

  func.func @domainless_rooted(%v: !oml.value, %x: i64) -> !oml.value {
    %s = call @ext_step(%x) : (i64) -> i64
    return %v : !oml.value
  }

  func.func @non_identity_ret_block(%ds: !oml.domain_state, %c: i1, %x: i64, %y: i64) -> i64 {
    cf.cond_br %c, ^bb1(%y : i64), ^bb2(%y : i64)
  ^bb1(%unused: i64):
    return %x : i64
  ^bb2(%id_p: i64):
    return %id_p : i64
  }
}
";

/// Covers `has_domain_arg == false` (`L2184-2186`) and non-identity 1-arg return blocks (`L2281`) in `oml_to_llvm.rs`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn oml_to_llvm_domainless_roots_and_non_identity_return_covered() -> OlangResult<()> {
    let mut backend = MeliorBackend::new();
    let engine = MlirEngine::<Unregistered>::new(&mut backend).register_olang_dialects()?;
    let verified_oml = engine.parse_and_verify_stdin(OML_DOMAINLESS_AND_RET_IR)?;
    let spec = parse_verified_mlir_to_spec("oml_wave04.mlir", &verified_oml)?;
    let verified_llvm = convert_oml_to_llvm_verified("oml_wave04", &spec, &engine)?;
    check(
        verified_llvm
            .as_str()
            .contains("llvm.func @domainless_rooted")
            && verified_llvm
                .as_str()
                .contains("llvm.func @non_identity_ret_block"),
        "domainless GC frame and non-identity return block verified",
    )
}

/// Exercises end-to-end OCaml 5.5.2 surface lowering for `[@unboxed]`/`[@untagged]` FFI, local generative exceptions, and boxed words.
///
/// # Errors
/// Returns [`OlangError`] on frontend, lowering, or verification failure.
#[test]
fn ocaml55_unboxed_ffi_and_local_exn_surface_end_to_end() -> OlangResult<()> {
    let ocaml_src = r#"
type pair_rec = { a : int; b : int; c : int }

external mix_unboxed :
  (float[@unboxed]) ->
  (int32[@unboxed]) ->
  (int64[@unboxed]) ->
  (nativeint[@unboxed]) ->
  (int[@untagged]) ->
  (float[@unboxed])
  = "olang_mix_bc" "olang_mix_nat"
  [@@noalloc]

external i32_add : int32 -> int32 -> int32 = "%int32_add"
external nat_xor : nativeint -> nativeint -> nativeint = "%nativeint_xor"
external obj_is_int : 'a -> bool = "%obj_is_int"

let run (r : pair_rec) (x : int32) (n : nativeint) =
  let exception LocalBoom of int in
  let r2 = { r with a = 10; c = 20 } in
  let empty_obj = object end in
  let f = mix_unboxed 1.5 (i32_add x 2l) 9L (nat_xor n 3n) r2.a in
  let _ = (empty_obj, obj_is_int r2, LocalBoom r2.c) in
  f
"#;
    let typed = check_implementation(
        Path::new("wave04_surface.ml"),
        ocaml_src,
        &SemaConfig::default(),
        None,
    )?;
    let hloml_spec = optimize_hloml(&lower_typed_module_to_spec(&typed)?);
    let oml_spec = optimize_oml(&convert_hloml_to_oml(&hloml_spec)?);
    let mut backend = MeliorBackend::new();
    let engine = MlirEngine::<Unregistered>::new(&mut backend).register_olang_dialects()?;
    let llvm = convert_oml_to_llvm_verified("wave04_surface", &oml_spec, &engine)?;
    check(
        llvm.as_str().contains("@olang_mix_nat")
            && llvm.as_str().contains("@olang_frametable_wave04_surface"),
        "OCaml 5.5.2 surface lowered to verified LLVM dialect",
    )
}
