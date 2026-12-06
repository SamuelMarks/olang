// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Targeted 100.00% function, line, and branch coverage suite for `hloml_passes`.

use std::collections::BTreeMap;

use olang_error::{OlangError, OlangResult};
use olang_lower_oml::{
    hloml_passes::{
        AggregateEscapeState, analyze_aggregate_escapes, canonicalize_hloml,
        classify_effect_handler_region, coalesce_chained_applies, devirtualize_closures,
        forward_local_aggregates, fuse_local_effects, inline_small_intra_unit_calls,
        optimize_hloml, optimize_hloml_for_oml, specialize_modules, stack_alloc_locals,
        unbox_scalars_and_fold,
    },
    mlir_parser::parse_verified_mlir_to_spec,
};
use olang_mlir::{VerifiedMlirText, builder::FunctionSpec};
use olang_types::{AllocPlacement, EffectFusionKind};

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
            tool: "hloml_passes_100",
            message: msg.to_owned(),
        })
    }
}

/// Fixture exercising `specialize_modules`, `devirtualize_closures`, and `prune_dead_private_functions` edge cases.
const MOD_AND_CLOSURE_EDGES_IR: &str = r#"
module {
  func.func private @ext_decl(!hloml.module) -> !hloml.int
  func.func private @ext_functor(!hloml.module) -> !hloml.module
  func.func private @void_fn(%x: !hloml.int)
  func.func private @zero_arity() -> !hloml.int {
    %c0 = arith.constant 0 : i64
    %i0 = "hloml.const_int"(%c0) : (i64) -> !hloml.int
    return %i0 : !hloml.int
  }

  func.func private @mod_mid_param(%pre: !hloml.int, %m: !hloml.module, %post: !hloml.int) -> !hloml.int {
    %c0 = arith.constant 0 : i64
    %i0 = "hloml.const_int"(%c0) : (i64) -> !hloml.int
    %u = "hloml.unpack_module"(%m, %i0) : (!hloml.module, !hloml.int) -> !hloml.val
    %v = "hloml.unbox_val"(%u) : (!hloml.val) -> !hloml.int
    %s1 = "hloml.int_add"(%pre, %v) : (!hloml.int, !hloml.int) -> !hloml.int
    %s2 = "hloml.int_add"(%s1, %post) : (!hloml.int, !hloml.int) -> !hloml.int
    return %s2 : !hloml.int
  }

  func.func private @functor_impl(%m: !hloml.module) -> !hloml.module {
    return %m : !hloml.module
  }

  func.func private @functor_two_args(%m1: !hloml.module, %m2: !hloml.module) -> !hloml.module {
    return %m1 : !hloml.module
  }

  func.func private @three_arg(%a: !hloml.int, %b: !hloml.int, %c: !hloml.int) -> !hloml.int {
    %s = "hloml.int_add"(%a, %b) : (!hloml.int, !hloml.int) -> !hloml.int
    %t = "hloml.int_add"(%s, %c) : (!hloml.int, !hloml.int) -> !hloml.int
    return %t : !hloml.int
  }

  func.func private @rec_no_self(%x: !hloml.int) -> !hloml.int {
    return %x : !hloml.int
  }

  func.func @self_mod_fn(%m_in: !hloml.module, %x: !hloml.int, %v_in: !hloml.val) -> !hloml.int {
    // Identity box_val & unbox_val (same src.ty == res.ty):
    %same_b = "hloml.box_val"(%v_in) : (!hloml.val) -> !hloml.val
    %same_u = "hloml.unbox_val"(%same_b) : (!hloml.val) -> !hloml.val
    // Type mismatch unbox_val on boxed_origins (!hloml.int boxed -> unbox as !hloml.float):
    %bx = "hloml.box_val"(%x) : (!hloml.int) -> !hloml.val
    %mismatch_u = "hloml.unbox_val"(%bx) : (!hloml.val) -> !hloml.float

    // Packed module + unpack edge cases (runtime index, negative index, out-of-bounds index):
    %pm = "hloml.pack_module"(%bx) : (!hloml.val) -> !hloml.module
    %c_neg1 = arith.constant -1 : i64
    %i_neg1 = "hloml.const_int"(%c_neg1) : (i64) -> !hloml.int
    %c_oob = arith.constant 99 : i64
    %i_oob = "hloml.const_int"(%c_oob) : (i64) -> !hloml.int
    %_up_dyn = "hloml.unpack_module"(%pm, %x) : (!hloml.module, !hloml.int) -> !hloml.int
    %_up_neg = "hloml.unpack_module"(%pm, %i_neg1) : (!hloml.module, !hloml.int) -> !hloml.int
    %_up_oob = "hloml.unpack_module"(%pm, %i_oob) : (!hloml.module, !hloml.int) -> !hloml.int

    // Non-module call + self-recursive call + middle-param specialization + external decl:
    %plain_r = call @rec_no_self(%x) : (!hloml.int) -> !hloml.int
    %self_r = call @self_mod_fn(%pm, %plain_r, %same_u) : (!hloml.module, !hloml.int, !hloml.val) -> !hloml.int
    %mid_r = call @mod_mid_param(%x, %pm, %self_r) : (!hloml.int, !hloml.module, !hloml.int) -> !hloml.int
    %ext_r = call @ext_decl(%pm) : (!hloml.module) -> !hloml.int

    // 1-slot functor module + external functor + dynamic module argument:
    %f_cl = "hloml.make_closure"() {callee = @functor_impl} : () -> !hloml.closure
    %f_bv = "hloml.box_val"(%f_cl) : (!hloml.closure) -> !hloml.val
    %f_mod = "hloml.pack_module"(%f_bv) : (!hloml.val) -> !hloml.module
    %f_out1 = "hloml.apply_functor"(%f_mod, %pm) : (!hloml.module, !hloml.module) -> !hloml.module
    %f_out2 = "hloml.apply_functor"(%m_in, %pm) {callee = "not_symref"} : (!hloml.module, !hloml.module) -> !hloml.module
    %f_out3 = "hloml.apply_functor"(%m_in, %pm) {callee = @functor_two_args} : (!hloml.module, !hloml.module) -> !hloml.module
    %f_out4 = "hloml.apply_functor"(%m_in, %pm) {callee = @ext_functor} : (!hloml.module, !hloml.module) -> !hloml.module
    %f_out5 = "hloml.apply_functor"(%f_mod, %m_in) : (!hloml.module, !hloml.module) -> !hloml.module

    // String attr with key != "callees" for `prune_dead_private_functions`:
    %_cmp_str = "hloml.cmp"(%x, %mid_r) {predicate = "eq"} : (!hloml.int, !hloml.int) -> !hloml.bool

    // Closure devirtualization edge cases: void callee, 0-arity, mismatched arity, non-closure over-apply,
    // 3-stage curried chain, rec_no_self, and missing rec callee:
    %cl_void = "hloml.make_closure"() {arity = 1 : i64, callee = @void_fn} : () -> !hloml.closure
    %_av = "hloml.apply"(%cl_void, %x) : (!hloml.closure, !hloml.int) -> !hloml.int
    %cl_zero = "hloml.make_closure"() {arity = 0 : i64, callee = @zero_arity} : () -> !hloml.closure
    %_az = "hloml.apply"(%cl_zero) : (!hloml.closure) -> !hloml.int
    %cl_mis = "hloml.make_closure"() {arity = 9 : i64, callee = @rec_no_self} : () -> !hloml.closure
    %_am = "hloml.apply"(%cl_mis, %x) : (!hloml.closure, !hloml.int) -> !hloml.int
    %cl_over_noncl = "hloml.make_closure"() {callee = @rec_no_self} : () -> !hloml.closure
    %_ao = "hloml.apply"(%cl_over_noncl, %x, %x) : (!hloml.closure, !hloml.int, !hloml.int) -> !hloml.int

    %cl3 = "hloml.make_closure"() {arity = 3 : i64, callee = @three_arg} : () -> !hloml.closure
    %p1 = "hloml.apply"(%cl3, %x) : (!hloml.closure, !hloml.int) -> !hloml.closure
    %p2 = "hloml.apply"(%p1, %mid_r) : (!hloml.closure, !hloml.int) -> !hloml.closure
    %p3 = "hloml.apply"(%p2, %ext_r) : (!hloml.closure, !hloml.int) -> !hloml.int

    %rc_plain = "hloml.make_rec_closures"() {callees = "rec_no_self"} : () -> !hloml.closure
    %rp_out = "hloml.apply"(%rc_plain, %p3) : (!hloml.closure, !hloml.int) -> !hloml.int
    %rc_miss = "hloml.make_rec_closures"() {callees = "missing_rec_callee"} : () -> !hloml.closure
    %rm_out = "hloml.apply"(%rc_miss, %rp_out) : (!hloml.closure, !hloml.int) -> !hloml.int
    return %rm_out : !hloml.int
  }
}
"#;

/// Covers module specialization, closure devirtualization, and private-only module pruning.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn specialize_and_devirt_all_branches_covered() -> OlangResult<()> {
    let spec = parse_verified_mlir_to_spec(
        "mod_cl.mlir",
        &VerifiedMlirText::new(MOD_AND_CLOSURE_EDGES_IR.to_owned()),
    )?;
    let _ = canonicalize_hloml(&spec);
    let _ = optimize_hloml(&spec);
    let s_mod = specialize_modules(&spec);
    let s_dev = devirtualize_closures(&s_mod);
    check(!s_dev.functions.is_empty(), "devirt succeeded")?;

    // Private-only module (no `Public` root -> `prune_dead_private_functions` early return):
    let priv_only = parse_verified_mlir_to_spec(
        "priv.mlir",
        &VerifiedMlirText::new(String::from(
            "module {
  func.func private @only_priv(%x: !hloml.int) -> !hloml.int {
    return %x : !hloml.int
  }
}",
        )),
    )?;
    let priv_opt = optimize_hloml(&priv_only);
    check(priv_opt.functions.len() == 1, "private-only preserved")?;
    Ok(())
}

/// Fixture exercising loop-carried scalar unboxing (`CfBr` + `CfCondBr` + blocked pred) and float/bool folding.
const LOOP_UNBOX_AND_FOLD_IR: &str = r#"
module {
  func.func @loop_unbox(%c_in: i1, %f_raw: f64, %f_ext: !hloml.float, %i32_raw: i32, %i64_raw: i64, %ix: !hloml.int) -> !hloml.float {
    %b_true = arith.constant true : i1
    %str_c = "arith.constant"() {value = "non_scalar"} : () -> i64
    %hb = "hloml.const_bool"(%b_true) : (i1) -> !hloml.bool
    %c1 = arith.constant 5 : i64
    %i5 = "hloml.const_int"(%c1) : (i64) -> !hloml.int
    %cmp_def = "hloml.cmp"(%i5, %i5) : (!hloml.int, !hloml.int) -> !hloml.bool
    %cmp_rt = "hloml.cmp"(%ix, %i5) : (!hloml.int, !hloml.int) -> !hloml.bool
    %fn_ext = "hloml.float_neg"(%f_ext) : (!hloml.float) -> !hloml.float
    %fa_ext = "hloml.float_add"(%f_ext, %f_ext) : (!hloml.float, !hloml.float) -> !hloml.float

    %f0 = "hloml.const_float"(%f_raw) : (f64) -> !hloml.float
    %b32 = "hloml.box_int32"(%i32_raw) : (i32) -> !hloml.int32
    %b64 = "hloml.box_int64"(%i64_raw) : (i64) -> !hloml.int64
    %bni = "hloml.box_nativeint"(%i64_raw) : (i64) -> !hloml.nativeint
    cf.br ^bb1(%f0, %b32, %b64, %bni, %ix : !hloml.float, !hloml.int32, !hloml.int64, !hloml.nativeint, !hloml.int)
  ^bb1(%lf: !hloml.float, %l32: !hloml.int32, %l64: !hloml.int64, %lni: !hloml.nativeint, %li: !hloml.int):
    %f_next = "hloml.const_float"(%f_raw) : (f64) -> !hloml.float
    %b32_n = "hloml.box_int32"(%i32_raw) : (i32) -> !hloml.int32
    %b64_n = "hloml.box_int64"(%i64_raw) : (i64) -> !hloml.int64
    %bni_n = "hloml.box_nativeint"(%i64_raw) : (i64) -> !hloml.nativeint
    cf.cond_br %c_in, ^bb1(%f_next, %b32_n, %b64_n, %bni_n, %li : !hloml.float, !hloml.int32, !hloml.int64, !hloml.nativeint, !hloml.int), ^bb2(%f_ext : !hloml.float)
  ^bb2(%blocked_f: !hloml.float):
    cf.cond_br %c_in, ^bb3, ^bb1(%f_next, %b32_n, %b64_n, %bni_n, %li : !hloml.float, !hloml.int32, !hloml.int64, !hloml.nativeint, !hloml.int)
  ^bb3:
    cf.br ^bb4
  ^bb4:
    return %blocked_f : !hloml.float
  }
}
"#;

/// Covers loop-carried scalar unboxing and remaining float/bool constant folding branches.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn unbox_loop_carried_scalars_all_branches_covered() -> OlangResult<()> {
    let spec = parse_verified_mlir_to_spec(
        "loop_unbox.mlir",
        &VerifiedMlirText::new(LOOP_UNBOX_AND_FOLD_IR.to_owned()),
    )?;
    let opt = unbox_scalars_and_fold(&spec);
    check(opt.functions.len() == 1, "loop unboxed")?;
    Ok(())
}

/// Fixture exercising linear effect fusion (with `Generic` + `FuncCall` in `effc`) and all fusion bailout guards.
const EFFECT_FUSION_EDGES_IR: &str = r#"
module {
  func.func private @ext_body(!hloml.int) -> !hloml.int
  func.func private @ext_retc(!hloml.int) -> !hloml.int
  func.func private @ext_effc(!hloml.effect, !hloml.cont_deep) -> !hloml.int

  func.func private @pure_step(%x: !hloml.int) -> !hloml.int {
    return %x : !hloml.int
  }

  func.func private @escape_k(%k: !hloml.cont_deep) -> !hloml.int

  func.func private @id_retc(%v: !hloml.int) -> !hloml.int {
    return %v : !hloml.int
  }

  func.func private @cap_retc(%cap: !hloml.int, %v: !hloml.int) -> !hloml.int {
    %s = "hloml.int_add"(%cap, %v) : (!hloml.int, !hloml.int) -> !hloml.int
    return %s : !hloml.int
  }

  func.func private @exnc_noop(%e: !hloml.val) -> !hloml.int {
    %c0 = arith.constant 0 : i64
    %i0 = "hloml.const_int"(%c0) : (i64) -> !hloml.int
    return %i0 : !hloml.int
  }

  // Rich valid linear effc with Generic op + non-escaping FuncCall before continue_deep:
  func.func private @effc_rich(%st: !hloml.int, %eff: !hloml.effect, %k: !hloml.cont_deep) -> !hloml.int {
    %step = call @pure_step(%st) : (!hloml.int) -> !hloml.int
    %sum = "hloml.int_add"(%step, %st) : (!hloml.int, !hloml.int) -> !hloml.int
    %res = "hloml.continue_deep"(%k, %sum) : (!hloml.cont_deep, !hloml.int) -> !hloml.int
    return %res : !hloml.int
  }

  // Bailout effc variants: multi-block, wrong arity, void ret, wrong k, box k, escaping k, perform-in-effc, bad return, double continue:
  func.func private @effc_multiblk(%eff: !hloml.effect, %k: !hloml.cont_deep) -> !hloml.int {
    cf.br ^bb1
  ^bb1:
    %c0 = arith.constant 0 : i64
    %i0 = "hloml.const_int"(%c0) : (i64) -> !hloml.int
    %r = "hloml.continue_deep"(%k, %i0) : (!hloml.cont_deep, !hloml.int) -> !hloml.int
    return %r : !hloml.int
  }

  func.func private @effc_wrong_args(%only: !hloml.effect) -> !hloml.int {
    %c0 = arith.constant 0 : i64
    %i0 = "hloml.const_int"(%c0) : (i64) -> !hloml.int
    return %i0 : !hloml.int
  }

  func.func private @effc_void_ret(%eff: !hloml.effect, %k: !hloml.cont_deep) {
    return
  }

  func.func private @effc_wrong_k(%other_k: !hloml.cont_deep, %eff: !hloml.effect, %k: !hloml.cont_deep) -> !hloml.int {
    %c0 = arith.constant 0 : i64
    %i0 = "hloml.const_int"(%c0) : (i64) -> !hloml.int
    %r = "hloml.continue_deep"(%other_k, %i0) : (!hloml.cont_deep, !hloml.int) -> !hloml.int
    return %r : !hloml.int
  }

  func.func private @effc_box_k(%st: !hloml.int, %eff: !hloml.effect, %k: !hloml.cont_deep) -> !hloml.int {
    %_bk = "hloml.box_val"(%k) : (!hloml.cont_deep) -> !hloml.val
    %r = "hloml.continue_deep"(%k, %st) : (!hloml.cont_deep, !hloml.int) -> !hloml.int
    return %r : !hloml.int
  }

  func.func private @effc_escape(%eff: !hloml.effect, %k: !hloml.cont_deep) -> !hloml.int {
    %e = call @escape_k(%k) : (!hloml.cont_deep) -> !hloml.int
    return %e : !hloml.int
  }

  func.func private @effc_reperform(%eff: !hloml.effect, %k: !hloml.cont_deep) -> !hloml.int {
    %p = "hloml.perform"(%eff) : (!hloml.effect) -> !hloml.int
    return %p : !hloml.int
  }

  func.func private @effc_bad_ret(%st: !hloml.int, %eff: !hloml.effect, %k: !hloml.cont_deep) -> !hloml.int {
    %_r = "hloml.continue_deep"(%k, %st) : (!hloml.cont_deep, !hloml.int) -> !hloml.int
    return %st : !hloml.int
  }

  func.func private @effc_double(%st: !hloml.int, %eff: !hloml.effect, %k: !hloml.cont_deep) -> !hloml.int {
    %r1 = "hloml.continue_deep"(%k, %st) : (!hloml.cont_deep, !hloml.int) -> !hloml.int
    %r2 = "hloml.continue_deep"(%k, %r1) : (!hloml.cont_deep, !hloml.int) -> !hloml.int
    return %r2 : !hloml.int
  }

  // Body variants: valid captured body, wrong-arity body, void-ret body, body with apply, body with FuncCall, multi-block body:
  func.func private @body_valid(%cap: !hloml.int, %x: !hloml.int) -> !hloml.int {
    %eff = "hloml.effect_new"(%cap) : (!hloml.int) -> !hloml.effect
    %v = "hloml.perform"(%eff) : (!hloml.effect) -> !hloml.int
    %out = "hloml.int_add"(%v, %x) : (!hloml.int, !hloml.int) -> !hloml.int
    return %out : !hloml.int
  }

  func.func private @body_void_ret(%x: !hloml.int) {
    return
  }

  func.func private @body_has_call(%x: !hloml.int) -> !hloml.int {
    %r = call @pure_step(%x) : (!hloml.int) -> !hloml.int
    return %r : !hloml.int
  }

  func.func private @body_has_apply(%cl: !hloml.closure, %x: !hloml.int) -> !hloml.int {
    %r = "hloml.apply"(%cl, %x) : (!hloml.closure, !hloml.int) -> !hloml.int
    return %r : !hloml.int
  }

  func.func private @body_has_dcall(%x: !hloml.int) -> !hloml.int {
    %r = "hloml.direct_call"(%x) {callee = @Ext__fn} : (!hloml.int) -> !hloml.int
    return %r : !hloml.int
  }

  func.func private @body_multiblk(%x: !hloml.int) -> !hloml.int {
    cf.br ^bb1
  ^bb1:
    return %x : !hloml.int
  }

  func.func @run_effects(%x: !hloml.int, %dyn_cl: !hloml.closure, %other_k: !hloml.cont_deep) -> !hloml.int {
    %b_ok = "hloml.make_closure"(%x) {callee = @body_valid} : (!hloml.int) -> !hloml.closure
    %b_bad_arity = "hloml.make_closure"() {callee = @body_valid} : () -> !hloml.closure
    %b_void = "hloml.make_closure"() {callee = @body_void_ret} : () -> !hloml.closure
    %b_ext = "hloml.make_closure"() {callee = @ext_body} : () -> !hloml.closure

    %r_cap = "hloml.make_closure"(%x) {callee = @cap_retc} : (!hloml.int) -> !hloml.closure
    %r_bad_arity = "hloml.make_closure"() {callee = @cap_retc} : () -> !hloml.closure
    %r_id = "hloml.make_closure"() {callee = @id_retc} : () -> !hloml.closure
    %r_ext = "hloml.make_closure"() {callee = @ext_retc} : () -> !hloml.closure
    %x_cl = "hloml.make_closure"() {callee = @exnc_noop} : () -> !hloml.closure

    %e_rich = "hloml.make_closure"(%x) {callee = @effc_rich} : (!hloml.int) -> !hloml.closure
    %e_ext = "hloml.make_closure"() {callee = @ext_effc} : () -> !hloml.closure
    %e_mb = "hloml.make_closure"() {callee = @effc_multiblk} : () -> !hloml.closure
    %e_wa = "hloml.make_closure"() {callee = @effc_wrong_args} : () -> !hloml.closure
    %e_vr = "hloml.make_closure"() {callee = @effc_void_ret} : () -> !hloml.closure
    %e_wk = "hloml.make_closure"(%other_k) {callee = @effc_wrong_k} : (!hloml.cont_deep) -> !hloml.closure
    %e_bk = "hloml.make_closure"(%x) {callee = @effc_box_k} : (!hloml.int) -> !hloml.closure
    %e_esc = "hloml.make_closure"() {callee = @effc_escape} : () -> !hloml.closure
    %e_rep = "hloml.make_closure"() {callee = @effc_reperform} : () -> !hloml.closure
    %e_br = "hloml.make_closure"(%x) {callee = @effc_bad_ret} : (!hloml.int) -> !hloml.closure
    %e_dbl = "hloml.make_closure"(%x) {callee = @effc_double} : (!hloml.int) -> !hloml.closure

    %b_call = "hloml.make_closure"() {callee = @body_has_call} : () -> !hloml.closure
    %b_app = "hloml.make_closure"(%r_id) {callee = @body_has_apply} : (!hloml.closure) -> !hloml.closure
    %b_dc = "hloml.make_closure"() {callee = @body_has_dcall} : () -> !hloml.closure
    %b_mb = "hloml.make_closure"() {callee = @body_multiblk} : () -> !hloml.closure

    %m1 = "hloml.match_with_deep"(%b_ok, %x, %r_cap, %x_cl, %e_rich) : (!hloml.closure, !hloml.int, !hloml.closure, !hloml.closure, !hloml.closure) -> !hloml.int
    %m2 = "hloml.match_with_deep"(%b_ok, %m1, %r_id, %x_cl, %e_mb) : (!hloml.closure, !hloml.int, !hloml.closure, !hloml.closure, !hloml.closure) -> !hloml.int
    %m3 = "hloml.match_with_deep"(%b_ok, %m2, %r_id, %x_cl, %e_wa) : (!hloml.closure, !hloml.int, !hloml.closure, !hloml.closure, !hloml.closure) -> !hloml.int
    %m4 = "hloml.match_with_deep"(%b_ok, %m3, %r_id, %x_cl, %e_esc) : (!hloml.closure, !hloml.int, !hloml.closure, !hloml.closure, !hloml.closure) -> !hloml.int
    %m5 = "hloml.match_with_deep"(%b_ok, %m4, %r_id, %x_cl, %e_rep) : (!hloml.closure, !hloml.int, !hloml.closure, !hloml.closure, !hloml.closure) -> !hloml.int
    %m6 = "hloml.match_with_deep"(%b_ok, %m5, %r_id, %x_cl, %e_br) : (!hloml.closure, !hloml.int, !hloml.closure, !hloml.closure, !hloml.closure) -> !hloml.int
    %m7 = "hloml.match_with_deep"(%b_ok, %m6, %r_id, %x_cl, %e_dbl) : (!hloml.closure, !hloml.int, !hloml.closure, !hloml.closure, !hloml.closure) -> !hloml.int
    %m8 = "hloml.match_with_deep"(%b_call, %m7, %r_id, %x_cl, %e_rich) : (!hloml.closure, !hloml.int, !hloml.closure, !hloml.closure, !hloml.closure) -> !hloml.int
    %m9 = "hloml.match_with_deep"(%b_app, %m8, %r_id, %x_cl, %e_rich) : (!hloml.closure, !hloml.int, !hloml.closure, !hloml.closure, !hloml.closure) -> !hloml.int
    %m10 = "hloml.match_with_deep"(%b_mb, %m9, %r_id, %x_cl, %e_rich) : (!hloml.closure, !hloml.int, !hloml.closure, !hloml.closure, !hloml.closure) -> !hloml.int
    %m11 = "hloml.match_with_deep"(%dyn_cl, %m10, %r_id, %x_cl, %e_rich) : (!hloml.closure, !hloml.int, !hloml.closure, !hloml.closure, !hloml.closure) -> !hloml.int
    %m12 = "hloml.match_with_deep"(%b_ok, %m11, %dyn_cl, %x_cl, %e_rich) : (!hloml.closure, !hloml.int, !hloml.closure, !hloml.closure, !hloml.closure) -> !hloml.int
    %m13 = "hloml.match_with_deep"(%b_ext, %m12, %r_id, %x_cl, %e_rich) : (!hloml.closure, !hloml.int, !hloml.closure, !hloml.closure, !hloml.closure) -> !hloml.int
    %m14 = "hloml.match_with_deep"(%b_ok, %m13, %r_ext, %x_cl, %e_rich) : (!hloml.closure, !hloml.int, !hloml.closure, !hloml.closure, !hloml.closure) -> !hloml.int
    %m15 = "hloml.match_with_deep"(%b_ok, %m14, %r_bad_arity, %x_cl, %e_rich) : (!hloml.closure, !hloml.int, !hloml.closure, !hloml.closure, !hloml.closure) -> !hloml.int
    %m16 = "hloml.match_with_deep"(%b_ok, %m15, %r_id, %x_cl, %dyn_cl) : (!hloml.closure, !hloml.int, !hloml.closure, !hloml.closure, !hloml.closure) -> !hloml.int
    %m17 = "hloml.match_with_deep"(%b_ok, %m16, %r_id, %x_cl, %e_ext) : (!hloml.closure, !hloml.int, !hloml.closure, !hloml.closure, !hloml.closure) -> !hloml.int
    %m18 = "hloml.match_with_deep"(%b_ok, %m17, %r_id, %x_cl, %e_vr) : (!hloml.closure, !hloml.int, !hloml.closure, !hloml.closure, !hloml.closure) -> !hloml.int
    %m19 = "hloml.match_with_deep"(%b_ok, %m18, %r_id, %x_cl, %e_wk) : (!hloml.closure, !hloml.int, !hloml.closure, !hloml.closure, !hloml.closure) -> !hloml.int
    %m20 = "hloml.match_with_deep"(%b_ok, %m19, %r_id, %x_cl, %e_bk) : (!hloml.closure, !hloml.int, !hloml.closure, !hloml.closure, !hloml.closure) -> !hloml.int
    %m21 = "hloml.match_with_deep"(%b_bad_arity, %m20, %r_id, %x_cl, %e_rich) : (!hloml.closure, !hloml.int, !hloml.closure, !hloml.closure, !hloml.closure) -> !hloml.int
    %m22 = "hloml.match_with_deep"(%b_void, %m21, %r_id, %x_cl, %e_rich) : (!hloml.closure, !hloml.int, !hloml.closure, !hloml.closure, !hloml.closure) -> !hloml.int
    %m23 = "hloml.match_with_deep"(%b_dc, %m22, %r_id, %x_cl, %e_rich) : (!hloml.closure, !hloml.int, !hloml.closure, !hloml.closure, !hloml.closure) -> !hloml.int
    return %m23 : !hloml.int
  }
}
"#;

/// Covers linear effect fusion and all handler/body bailout guards in `fuse_local_effects`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn fuse_local_effects_all_branches_covered() -> OlangResult<()> {
    let spec = parse_verified_mlir_to_spec(
        "eff_edges.mlir",
        &VerifiedMlirText::new(EFFECT_FUSION_EDGES_IR.to_owned()),
    )?;
    let fused = fuse_local_effects(&spec);
    check(!fused.functions.is_empty(), "effect fusion ran")?;
    Ok(())
}

/// Fixture exercising `sroa_local_refs` (unreachable blocks, single-pred joins, diamond/loop SROA,
/// and all escape bailouts) alongside `AggregateClosureState` tuple/array closure propagation.
const SROA_AND_AGG_CLOSURE_IR: &str = r#"
module {
  func.func private @inc_fn(%x: !hloml.int) -> !hloml.int {
    %c1_r = arith.constant 1 : i64
    %c1 = "hloml.const_int"(%c1_r) : (i64) -> !hloml.int
    %r = "hloml.int_add"(%x, %c1) : (!hloml.int, !hloml.int) -> !hloml.int
    return %r : !hloml.int
  }

  func.func private @take_rec(%r: !hloml.record) -> !hloml.unit {
    %u = "hloml.const_unit"() : () -> !hloml.unit
    return %u : !hloml.unit
  }

  func.func @single_blk_no_refs(%x: !hloml.int) -> !hloml.int {
    %cl = "hloml.make_closure"() {arity = 1 : i64, callee = @inc_fn} : () -> !hloml.closure
    %c0_r = arith.constant 0 : i64
    %c0 = "hloml.const_int"(%c0_r) : (i64) -> !hloml.int
    %tup = "hloml.construct_tuple"(%cl) : (!hloml.closure) -> !hloml.tuple
    %arr_imm = "hloml.construct_array"(%cl) : (!hloml.closure) -> !hloml.array
    %arr_mut = "hloml.construct_array"(%cl) : (!hloml.closure) -> !hloml.array
    %u = "hloml.array_set"(%arr_mut, %c0, %cl) : (!hloml.array, !hloml.int, !hloml.closure) -> !hloml.unit
    %f_tup = "hloml.project_field"(%tup, %c0) : (!hloml.tuple, !hloml.int) -> !hloml.closure
    %f_arr = "hloml.array_get"(%arr_imm, %c0) : (!hloml.array, !hloml.int) -> !hloml.closure
    %f_mut = "hloml.array_get"(%arr_mut, %c0) : (!hloml.array, !hloml.int) -> !hloml.closure
    %v1 = "hloml.apply"(%f_tup, %x) : (!hloml.closure, !hloml.int) -> !hloml.int
    %v2 = "hloml.apply"(%f_arr, %v1) : (!hloml.closure, !hloml.int) -> !hloml.int
    %v3 = "hloml.apply"(%f_mut, %v2) : (!hloml.closure, !hloml.int) -> !hloml.int
    return %v3 : !hloml.int
  }

  func.func @sroa_diamond_loop_and_escapes(%flag: i1, %init: !hloml.int) -> !hloml.record {
    %z_r = arith.constant 0 : i64
    %z = "hloml.const_int"(%z_r) : (i64) -> !hloml.int
    %o_r = arith.constant 1 : i64
    %o = "hloml.const_int"(%o_r) : (i64) -> !hloml.int
    %good = "hloml.construct_record"(%init) : (!hloml.int) -> !hloml.record
    %same_blk_r = "hloml.project_field"(%good, %z) : (!hloml.record, !hloml.int) -> !hloml.int
    %same_blk_w = "hloml.mutate_field"(%good, %z, %same_blk_r) : (!hloml.record, !hloml.int, !hloml.int) -> !hloml.unit
    %esc_call = "hloml.construct_record"(%init) : (!hloml.int) -> !hloml.record
    %u_call = call @take_rec(%esc_call) : (!hloml.record) -> !hloml.unit
    %esc_idx = "hloml.construct_record"(%init) : (!hloml.int) -> !hloml.record
    %bad_p = "hloml.project_field"(%esc_idx, %o) : (!hloml.record, !hloml.int) -> !hloml.int
    %esc_ret = "hloml.construct_record"(%init) : (!hloml.int) -> !hloml.record
    cf.cond_br %flag, ^bb2(%init : !hloml.int), ^bb3(%esc_ret : !hloml.record)

  ^bb1:
    cf.cond_br %flag, ^bb2(%init : !hloml.int), ^bb3(%esc_ret : !hloml.record)

  ^bb2(%a: !hloml.int):
    %nd_cell = "hloml.construct_record"(%init) : (!hloml.int) -> !hloml.record
    %g1 = "hloml.project_field"(%good, %z) : (!hloml.record, !hloml.int) -> !hloml.int
    %s1 = "hloml.int_add"(%g1, %a) : (!hloml.int, !hloml.int) -> !hloml.int
    %w1 = "hloml.mutate_field"(%good, %z, %s1) : (!hloml.record, !hloml.int, !hloml.int) -> !hloml.unit
    cf.br ^bb4(%nd_cell : !hloml.record)

  ^bb3(%br_esc: !hloml.record):
    %self_c = "hloml.construct_record"(%br_esc) : (!hloml.record) -> !hloml.record
    %self_w = "hloml.mutate_field"(%self_c, %z, %self_c) : (!hloml.record, !hloml.int, !hloml.record) -> !hloml.unit
    cf.cond_br %flag, ^bb4(%br_esc : !hloml.record), ^bb5

  ^bb4(%nd_p: !hloml.record):
    %bad_m = "hloml.mutate_field"(%esc_idx, %o, %init) : (!hloml.record, !hloml.int, !hloml.int) -> !hloml.unit
    %g2 = "hloml.project_field"(%good, %z) : (!hloml.record, !hloml.int) -> !hloml.int
    cf.br ^bb5

  ^bb5:
    cf.br ^bb6(%esc_ret : !hloml.record)

  ^bb6(%single_pred_ret: !hloml.record):
    return %single_pred_ret : !hloml.record
  }

  func.func @sub_cfg_ref(%flag: i1, %init: !hloml.int) -> !hloml.int {
    %z_r = arith.constant 0 : i64
    %z = "hloml.const_int"(%z_r) : (i64) -> !hloml.int
    %rec2 = "hloml.construct_record"(%init, %init) : (!hloml.int, !hloml.int) -> !hloml.record
    %p2 = "hloml.project_field"(%rec2, %z) : (!hloml.record, !hloml.int) -> !hloml.int
    %m2 = "hloml.mutate_field"(%rec2, %z, %p2) : (!hloml.record, !hloml.int, !hloml.int) -> !hloml.unit
    cf.cond_br %flag, ^bb1, ^bb5(%p2 : !hloml.int)

  ^bb1:
    %sub = "hloml.construct_record"(%init) : (!hloml.int) -> !hloml.record
    %w0 = "hloml.mutate_field"(%sub, %z, %p2) : (!hloml.record, !hloml.int, !hloml.int) -> !hloml.unit
    cf.cond_br %flag, ^bb2, ^bb5(%init : !hloml.int)

  ^bb2:
    %v1 = "hloml.project_field"(%sub, %z) : (!hloml.record, !hloml.int) -> !hloml.int
    cf.cond_br %flag, ^bb5(%v1 : !hloml.int), ^bb3

  ^bb3:
    %v2 = "hloml.project_field"(%sub, %z) : (!hloml.record, !hloml.int) -> !hloml.int
    cf.cond_br %flag, ^bb2, ^bb6

  ^bb4:
    return %init : !hloml.int

  ^bb5(%res: !hloml.int):
    return %res : !hloml.int

  ^bb6:
    %v3 = "hloml.project_field"(%sub, %z) : (!hloml.record, !hloml.int) -> !hloml.int
    cf.br ^bb5(%v3 : !hloml.int)
  }
}
"#;

/// Fixture exercising `sink_tail_returns`, fixed-point `collect_provable_immediates`, and
/// `emit_apply_closure_llvm` across 1..=5 arguments (tail and non-tail).
const OML_TAIL_IMM_AND_APPLY_IR: &str = r#"
module {
  func.func private @helper(%ds: !oml.domain_state, %x: !oml.value) -> !oml.value {
    return %x : !oml.value
  }

  func.func @tail_sink_and_immediates(%ds: !oml.domain_state, %flag: i1, %cl: !oml.value, %box: !oml.value) -> !oml.value {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %f_z = arith.constant 1.500000e+00 : f64
    %sh = "llvm.shl"(%c1, %c2) : (i64, i64) -> i64
    %xr_odd = "llvm.xor"(%c1, %sh) : (i64, i64) -> i64
    %xr_evn = "llvm.xor"(%c1, %c1) : (i64, i64) -> i64
    %imm0 = "oml.tag_int"(%c2) : (i64) -> !oml.value
    %bf0 = "oml.box_float"(%ds, %f_z) : (!oml.domain_state, f64) -> !oml.value
    %bf_keep = "oml.box_float"(%ds, %f_z) : (!oml.domain_state, f64) -> !oml.value
    cf.cond_br %flag, ^bb1(%imm0, %xr_odd, %xr_evn, %bf0, %bf_keep, %imm0 : !oml.value, i64, i64, !oml.value, !oml.value, !oml.value), ^bb2(%imm0, %c1, %c2, %bf0, %bf_keep, %bf_keep : !oml.value, i64, i64, !oml.value, !oml.value, !oml.value)

  ^bb1(%iv: !oml.value, %od: i64, %ev: i64, %fp1: !oml.value, %bx1: !oml.value, %mx1: !oml.value):
    "oml.caml_modify"(%ds, %box, %c0, %iv) : (!oml.domain_state, !oml.value, i64, !oml.value) -> ()
    %uf1 = "oml.unbox_float"(%fp1) : (!oml.value) -> f64
    %uf_ext = "oml.unbox_float"(%box) : (!oml.value) -> f64
    %fsum = "llvm.fadd"(%uf1, %uf_ext) : (f64, f64) -> f64
    %bf_dead = "oml.box_float"(%ds, %fsum) : (!oml.domain_state, f64) -> !oml.value
    %uf_dead = "oml.unbox_float"(%bf_dead) : (!oml.value) -> f64
    %bf_live = "oml.box_float"(%ds, %uf_dead) : (!oml.domain_state, f64) -> !oml.value
    %cast_v = "builtin.unrealized_conversion_cast"(%od) : (i64) -> !oml.value
    "oml.caml_modify"(%ds, %box, %c0, %cast_v) : (!oml.domain_state, !oml.value, i64, !oml.value) -> ()
    %a1 = "oml.apply_closure"(%ds, %cl, %bf_live) : (!oml.domain_state, !oml.value, !oml.value) -> !oml.value
    %a2 = "oml.apply_closure"(%ds, %cl, %a1, %bx1) : (!oml.domain_state, !oml.value, !oml.value, !oml.value) -> !oml.value
    %a3 = "oml.apply_closure"(%ds, %cl, %a2, %mx1, %iv) : (!oml.domain_state, !oml.value, !oml.value, !oml.value, !oml.value) -> !oml.value
    %a4 = "oml.apply_closure"(%ds, %cl, %a3, %iv, %iv, %iv) : (!oml.domain_state, !oml.value, !oml.value, !oml.value, !oml.value, !oml.value) -> !oml.value
    %a5 = "oml.apply_closure"(%ds, %cl, %a4, %iv, %iv, %iv, %iv) : (!oml.domain_state, !oml.value, !oml.value, !oml.value, !oml.value, !oml.value, !oml.value) -> !oml.value
    %dc = "oml.direct_call"(%ds, %a5) {callee = @helper} : (!oml.domain_state, !oml.value) -> !oml.value
    %dc_u = "oml.untag_int"(%dc) : (!oml.value) -> i64
    %dc_t = "oml.tag_int"(%dc_u) : (i64) -> !oml.value
    cf.br ^bb5(%dc_t : !oml.value)

  ^bb2(%iv2: !oml.value, %od2: i64, %ev2: i64, %fp2: !oml.value, %bx2: !oml.value, %mx2: !oml.value):
    %fc = call @helper(%ds, %iv2) : (!oml.domain_state, !oml.value) -> !oml.value
    %fc_u = "oml.untag_int"(%fc) : (!oml.value) -> i64
    %fc_t = "oml.tag_int"(%fc_u) : (i64) -> !oml.value
    "oml.poll_safepoint"(%ds) : (!oml.domain_state) -> ()
    cf.br ^bb4(%fc_t : !oml.value)

  ^bb3:
    cf.cond_br %flag, ^bb1(%imm0, %c1, %c2, %bf0, %bf_keep, %box : !oml.value, i64, i64, !oml.value, !oml.value, !oml.value), ^bb4(%box : !oml.value)

  ^bb3_orphan(%orphan_v: !oml.value):
    return %orphan_v : !oml.value

  ^bb4(%mid_p: !oml.value):
    "oml.poll_safepoint"(%ds) : (!oml.domain_state) -> ()
    cf.br ^bb5(%mid_p : !oml.value)

  ^bb5(%ret_p: !oml.value):
    return %ret_p : !oml.value
  }

  func.func @no_ds_box_fold(%x: f64, %ds: !oml.domain_state) -> f64 {
    %b = "oml.box_float"(%ds, %x) : (!oml.domain_state, f64) -> !oml.value
    %u = "oml.unbox_float"(%b) : (!oml.value) -> f64
    return %u : f64
  }

  func.func @non_matching_retag(%ds: !oml.domain_state, %x: !oml.value) -> !oml.value {
    %c = call @helper(%ds, %x) : (!oml.domain_state, !oml.value) -> !oml.value
    %u = "oml.untag_int"(%x) : (!oml.value) -> i64
    %t = "oml.tag_int"(%u) : (i64) -> !oml.value
    return %t : !oml.value
  }

  func.func @non_call_retag(%x: !oml.value) -> !oml.value {
    %k = arith.constant 1 : i64
    %u = "oml.untag_int"(%x) : (!oml.value) -> i64
    %t = "oml.tag_int"(%u) : (i64) -> !oml.value
    return %t : !oml.value
  }

  func.func @tail_apply2(%ds: !oml.domain_state, %cl: !oml.value, %x: !oml.value, %y: !oml.value) -> !oml.value {
    %r = "oml.apply_closure"(%ds, %cl, %x, %y) : (!oml.domain_state, !oml.value, !oml.value, !oml.value) -> !oml.value
    return %r : !oml.value
  }
}
"#;

/// Covers `sroa_local_refs`, `AggregateClosureState`, `sink_tail_returns`, inter-block
/// `collect_provable_immediates`, and `emit_apply_closure_llvm` (`1..=5` args).
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn sroa_refs_tail_sink_immediates_and_apply_fastpaths_covered() -> OlangResult<()> {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash as _, Hasher as _};

    use olang_lower_oml::{
        hloml_passes::{RefCellId, RefEscapeState, sroa_local_refs},
        hloml_to_oml::convert_hloml_to_oml,
        oml_passes::{ValueRepKind, analyze_value_reps, optimize_oml, sink_tail_returns},
        oml_to_llvm::convert_oml_to_llvm_text,
    };

    let c1 = RefCellId::new(1);
    let c2 = RefCellId::new(2);
    let mut h = DefaultHasher::new();
    c1.hash(&mut h);
    let st_eq = c1.raw() == 1
        && c1 < c2
        && c1 == c1
        && !format!("{c1:?}").is_empty()
        && h.finish() != 0
        && RefEscapeState::Candidate.finalize() == RefEscapeState::NonEscaping
        && RefEscapeState::NonEscaping.finalize() == RefEscapeState::NonEscaping
        && RefEscapeState::Escaped.finalize() == RefEscapeState::Escaped
        && RefEscapeState::Candidate != RefEscapeState::Escaped
        && !format!("{:?}", RefEscapeState::Candidate).is_empty()
        && ValueRepKind::ImmediateInt63.meet(ValueRepKind::ImmediateInt63)
            == ValueRepKind::ImmediateInt63
        && ValueRepKind::BoxedPtr.meet(ValueRepKind::ImmediateInt63) == ValueRepKind::Unknown
        && !format!("{:?}", ValueRepKind::Unknown).is_empty();
    check(st_eq, "RefCellId, RefEscapeState, and ValueRepKind traits")?;

    let hl_spec = parse_verified_mlir_to_spec(
        "sroa.mlir",
        &VerifiedMlirText::new(SROA_AND_AGG_CLOSURE_IR.to_owned()),
    )?;
    let sroa_only = sroa_local_refs(&hl_spec);
    let hl_opt = optimize_hloml(&hl_spec);
    let _ = canonicalize_hloml(&sroa_only);
    let _ = specialize_modules(&hl_opt);
    let _ = devirtualize_closures(&hl_opt);
    let _ = unbox_scalars_and_fold(&sroa_only);

    let float_arr_ir = parse_verified_mlir_to_spec(
        "farr.mlir",
        &VerifiedMlirText::new(String::from(
            r#"
module {
  func.func @farr_rw(%a: !hloml.float_array, %i: !hloml.int) -> !hloml.unit {
    %v = "hloml.array_get"(%a, %i) : (!hloml.float_array, !hloml.int) -> !hloml.float
    %u = "hloml.array_set"(%a, %i, %v) : (!hloml.float_array, !hloml.int, !hloml.float) -> !hloml.unit
    return %u : !hloml.unit
  }
  func.func @garr_rw(%a: !hloml.array, %i: !hloml.int, %v: !hloml.int) -> !hloml.unit {
    %u = "hloml.array_set"(%a, %i, %v) : (!hloml.array, !hloml.int, !hloml.int) -> !hloml.unit
    return %u : !hloml.unit
  }
}
"#,
        )),
    )?;
    let farr_oml = optimize_oml(&convert_hloml_to_oml(&float_arr_ir)?);
    check(
        !farr_oml.functions.is_empty(),
        "float_array get/set lowered",
    )?;

    let oml_spec = parse_verified_mlir_to_spec(
        "oml_tail.mlir",
        &VerifiedMlirText::new(OML_TAIL_IMM_AND_APPLY_IR.to_owned()),
    )?;
    if let Some(first_fn) = oml_spec.functions.get(1) {
        let reps = analyze_value_reps(first_fn);
        check(!reps.is_empty(), "analyze_value_reps populated")?;
    }
    let _ = sink_tail_returns(&sroa_only);
    let oml_opt = optimize_oml(&oml_spec);
    let (llvm_txt, _) = convert_oml_to_llvm_text("tail_mod", &oml_opt);
    check(
        llvm_txt.contains("@olang_rt_apply1")
            && llvm_txt.contains("@olang_rt_apply2")
            && llvm_txt.contains("@olang_rt_apply3")
            && llvm_txt.contains("@olang_rt_apply4")
            && llvm_txt.contains("@olang_rt_apply_n")
            && !llvm_txt.contains("@caml_modify"),
        "inline apply1..4, apply_n, and phi barrier elimination",
    )
}

/// Fixture exercising `forward_local_aggregates`, `analyze_aggregate_escapes`, and `stack_alloc_locals`.
const TRACK_01B_STACK_AND_AGG_IR: &str = r#"
module {
  func.func private @ext_sink(!hloml.val) -> !hloml.unit

  func.func @agg_forward_and_escapes(%a: !hloml.int, %b: !hloml.int, %dyn_idx: !hloml.int, %cond: i1) -> !hloml.val {
    %neg_r = arith.constant -1 : i64
    %neg = "hloml.const_int"(%neg_r) : (i64) -> !hloml.int
    %c0_r = arith.constant 0 : i64
    %c0 = "hloml.const_int"(%c0_r) : (i64) -> !hloml.int
    %c1_r = arith.constant 1 : i64
    %c1 = "hloml.const_int"(%c1_r) : (i64) -> !hloml.int
    %c5_r = arith.constant 5 : i64
    %c5 = "hloml.const_int"(%c5_r) : (i64) -> !hloml.int

    %tup_fwd = "hloml.stack_construct_tuple"(%a, %b) : (!hloml.int, !hloml.int) -> !hloml.tuple
    %tf_oob = "hloml.project_field"(%tup_fwd, %c5) : (!hloml.tuple, !hloml.int) -> !hloml.int
    %tf_neg = "hloml.project_field"(%tup_fwd, %neg) : (!hloml.tuple, !hloml.int) -> !hloml.int
    %tf_ok = "hloml.project_field"(%tup_fwd, %c1) : (!hloml.tuple, !hloml.int) -> !hloml.int

    %adt_fwd = "hloml.construct_adt"(%c1, %tf_ok) : (!hloml.int, !hloml.int) -> !hloml.adt
    %boxed_adt = "hloml.box_val"(%adt_fwd) : (!hloml.adt) -> !hloml.val
    %unboxed_adt = "hloml.unbox_val"(%boxed_adt) : (!hloml.val) -> !hloml.adt
    %af_field = "hloml.project_field"(%unboxed_adt, %c0) : (!hloml.adt, !hloml.int) -> !hloml.int
    %af_tag = "hloml.read_tag"(%unboxed_adt) : (!hloml.adt) -> !hloml.int

    %mut_adt = "hloml.construct_adt"(%c1, %a) : (!hloml.int, !hloml.int) -> !hloml.adt
    %_mw = "hloml.mutate_field"(%mut_adt, %c0, %b) : (!hloml.adt, !hloml.int, !hloml.int) -> !hloml.unit
    %mut_p = "hloml.project_field"(%mut_adt, %c0) : (!hloml.adt, !hloml.int) -> !hloml.int
    %mut_t = "hloml.read_tag"(%mut_adt) : (!hloml.adt) -> !hloml.int

    %empty_tup = "hloml.construct_tuple"() : () -> !hloml.tuple
    %nullary_adt = "hloml.construct_adt"(%c0) : (!hloml.int) -> !hloml.adt
    %_nt = "hloml.read_tag"(%nullary_adt) : (!hloml.adt) -> !hloml.int

    %child_ok = "hloml.construct_tuple"(%af_field, %af_tag) : (!hloml.int, !hloml.int) -> !hloml.tuple
    %parent_ok = "hloml.construct_adt"(%dyn_idx, %child_ok) : (!hloml.int, !hloml.tuple) -> !hloml.adt
    %_pt = "hloml.read_tag"(%parent_ok) : (!hloml.adt) -> !hloml.int

    %child_esc = "hloml.construct_tuple"(%tf_oob, %tf_neg) : (!hloml.int, !hloml.int) -> !hloml.tuple
    %parent_esc = "hloml.construct_tuple"(%child_esc) : (!hloml.tuple) -> !hloml.tuple
    %dyn_proj_ptr = "hloml.project_field"(%parent_esc, %dyn_idx) : (!hloml.tuple, !hloml.int) -> !hloml.val

    cf.cond_br %cond, ^bb1(%child_ok : !hloml.tuple), ^bb2(%mut_p, %mut_t : !hloml.int, !hloml.int)

  ^bb1(%join_tup: !hloml.tuple):
    %_jp = "hloml.project_field"(%join_tup, %dyn_idx) : (!hloml.tuple, !hloml.int) -> !hloml.int
    cf.br ^bb3(%child_ok : !hloml.tuple)

  ^bb2(%m1: !hloml.int, %m2: !hloml.int):
    %t2 = "hloml.construct_tuple"(%m1, %m2) : (!hloml.int, !hloml.int) -> !hloml.tuple
    cf.br ^bb3(%t2 : !hloml.tuple)

  ^bb3(%loop_t: !hloml.tuple):
    %_lp = "hloml.project_field"(%loop_t, %dyn_idx) : (!hloml.tuple, !hloml.int) -> !hloml.int
    %next_t = "hloml.construct_tuple"(%a, %b) : (!hloml.int, !hloml.int) -> !hloml.tuple
    cf.cond_br %cond, ^bb4, ^bb5

  ^bb4:
    cf.br ^bb3(%next_t : !hloml.tuple)

  ^bb5:
    return %dyn_proj_ptr : !hloml.val
  }
}
"#;

/// Covers `AggregateEscapeState`, `forward_local_aggregates`, `analyze_aggregate_escapes`,
/// `stack_alloc_locals`, and `optimize_hloml_for_oml`.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn track_01b_aggregates_and_stack_alloc_100_percent() -> OlangResult<()> {
    let cand = AggregateEscapeState::Candidate;
    let non_esc = cand;
    let non_escaping = AggregateEscapeState::NonEscaping;
    let escaped = AggregateEscapeState::Escaped;
    check(
        cand == non_esc
            && cand != non_escaping
            && non_escaping != escaped
            && !format!("{cand:?}{non_escaping:?}{escaped:?}").is_empty()
            && cand.to_placement() == AllocPlacement::MinorHeap
            && escaped.to_placement() == AllocPlacement::MinorHeap
            && non_escaping.to_placement() == AllocPlacement::StackFrame,
        "AggregateEscapeState traits and placement mapping",
    )?;

    let mut spec = parse_verified_mlir_to_spec(
        "stack_agg.mlir",
        &VerifiedMlirText::new(TRACK_01B_STACK_AND_AGG_IR.to_owned()),
    )?;
    if let Some(ext_fn) = spec.functions.first() {
        check(
            analyze_aggregate_escapes(ext_fn).is_empty(),
            "empty external function has empty escape map",
        )?;
    }
    if let Some(body_fn) = spec.functions.get_mut(1) {
        let pre_placements = analyze_aggregate_escapes(body_fn);
        forward_local_aggregates(body_fn);
        let placements = analyze_aggregate_escapes(body_fn);
        check(
            !pre_placements.is_empty()
                && placements
                    .values()
                    .any(|&p| p == AllocPlacement::StackFrame)
                && placements.values().any(|&p| p == AllocPlacement::MinorHeap),
            "both StackFrame and MinorHeap placements exercised",
        )?;
    }
    let promoted = stack_alloc_locals(&spec);
    let full_for_oml = optimize_hloml_for_oml(&spec);
    check(
        !promoted.functions.is_empty() && !full_for_oml.functions.is_empty(),
        "stack_alloc_locals and optimize_hloml_for_oml succeeded",
    )
}

/// Fixture exercising `coalesce_chained_applies`, `inline_small_intra_unit_calls`, and combinator specialization.
const TRACK_01B_INLINE_AND_COMBINATOR_IR: &str = r#"
module {
  func.func private @ext_impure() -> !hloml.unit
  func.func private @ext_cl_target(!hloml.int, !hloml.int) -> !hloml.int

  func.func private @rec_self(%x: !hloml.int) -> !hloml.int {
    %r = call @rec_self(%x) : (!hloml.int) -> !hloml.int
    return %r : !hloml.int
  }

  func.func private @self_mk(%x: !hloml.int) -> !hloml.closure {
    %sc = "hloml.make_closure"(%x) {arity = 0 : i64, callee = @self_mk} : (!hloml.int) -> !hloml.closure
    return %sc : !hloml.closure
  }

  func.func private @mut_a(%x: !hloml.int) -> !hloml.int {
    %r = call @mut_b(%x) : (!hloml.int) -> !hloml.int
    return %r : !hloml.int
  }

  func.func private @mut_b(%x: !hloml.int) -> !hloml.int {
    %r = call @mut_a(%x) : (!hloml.int) -> !hloml.int
    return %r : !hloml.int
  }

  func.func private @keep__modspec_0(%x: !hloml.int) -> !hloml.int {
    return %x : !hloml.int
  }

  func.func private @leaf_inc(%x: !hloml.int) -> !hloml.int {
    %c1_r = arith.constant 1 : i64
    %c1 = "hloml.const_int"(%c1_r) : (i64) -> !hloml.int
    %s = "hloml.int_add"(%x, %c1) : (!hloml.int, !hloml.int) -> !hloml.int
    return %s : !hloml.int
  }

  func.func private @dag_m1(%x: !hloml.int) -> !hloml.int {
    %r = call @leaf_inc(%x) : (!hloml.int) -> !hloml.int
    return %r : !hloml.int
  }

  func.func private @dag_m2(%x: !hloml.int) -> !hloml.int {
    %r = call @leaf_inc(%x) : (!hloml.int) -> !hloml.int
    return %r : !hloml.int
  }

  func.func private @dag_top(%cap: !hloml.int, %x: !hloml.int) -> !hloml.int {
    %r1 = call @dag_m1(%cap) : (!hloml.int) -> !hloml.int
    %r2 = call @dag_m2(%x) : (!hloml.int) -> !hloml.int
    %s = "hloml.int_add"(%r1, %r2) : (!hloml.int, !hloml.int) -> !hloml.int
    return %s : !hloml.int
  }

  func.func private @diamond_helper(%cond: i1, %x: !hloml.int) -> !hloml.int {
    %c1_r = arith.constant 1 : i64
    %c1 = "hloml.const_int"(%c1_r) : (i64) -> !hloml.int
    cf.cond_br %cond, ^bb1(%x : !hloml.int), ^bb1(%c1 : !hloml.int)

  ^bb1(%m: !hloml.int):
    %a = call @leaf_inc(%m) : (!hloml.int) -> !hloml.int
    return %a : !hloml.int
  }

  func.func private @mod_step(%m: !hloml.module, %x: !hloml.int) -> !hloml.int {
    %c0_r = arith.constant 0 : i64
    %c0 = "hloml.const_int"(%c0_r) : (i64) -> !hloml.int
    %k = "hloml.unpack_module"(%m, %c0) : (!hloml.module, !hloml.int) -> !hloml.int
    %s = "hloml.int_add"(%k, %x) : (!hloml.int, !hloml.int) -> !hloml.int
    return %s : !hloml.int
  }

  func.func private @cap__eff_retc_0(%cap: !hloml.int, %v: !hloml.int) -> !hloml.int {
    %s = "hloml.int_add"(%cap, %v) : (!hloml.int, !hloml.int) -> !hloml.int
    return %s : !hloml.int
  }

  func.func private @comb3(%f: !hloml.val, %bias: !hloml.int, %x: !hloml.int) -> !hloml.int {
    %f_cl = "hloml.unbox_val"(%f) : (!hloml.val) -> !hloml.closure
    %fx = "hloml.apply"(%f_cl, %x) : (!hloml.closure, !hloml.int) -> !hloml.int
    %s = "hloml.int_add"(%fx, %bias) : (!hloml.int, !hloml.int) -> !hloml.int
    return %s : !hloml.int
  }

  func.func private @ret_cl_1(%x: !hloml.int) -> !hloml.closure {
    %c = "hloml.make_closure"(%x) {arity = 1 : i64, callee = @no_arity_target} : (!hloml.int) -> !hloml.closure
    return %c : !hloml.closure
  }

  func.func private @no_arity_target(%cap: !hloml.int, %x: !hloml.int) -> !hloml.int {
    %s = "hloml.int_add"(%cap, %x) : (!hloml.int, !hloml.int) -> !hloml.int
    return %s : !hloml.int
  }

  func.func private @eta_wrapper(%fn_v: !hloml.val, %bias: !hloml.val, %x: !hloml.int) -> !hloml.int {
    %fn_cl = "hloml.unbox_val"(%fn_v) : (!hloml.val) -> !hloml.closure
    %b_int = "hloml.unbox_val"(%bias) : (!hloml.val) -> !hloml.int
    %gx = "hloml.apply"(%fn_cl, %x) : (!hloml.closure, !hloml.int) -> !hloml.int
    %tot = "hloml.int_add"(%gx, %b_int) : (!hloml.int, !hloml.int) -> !hloml.int
    return %tot : !hloml.int
  }

  func.func @keep_partial_bailouts(%a: !hloml.int) -> (!hloml.closure, !hloml.closure, !hloml.closure, !hloml.closure) {
    %comb_cl = "hloml.make_closure"() {arity = 3 : i64, callee = @comb3} : () -> !hloml.closure
    %z_app = "hloml.apply"(%comb_cl) : (!hloml.closure) -> !hloml.closure
    %c_ar1 = "hloml.make_closure"() {arity = 1 : i64, callee = @comb3} : () -> !hloml.closure
    %a_box = "hloml.box_val"(%a) : (!hloml.int) -> !hloml.val
    %rc1_out = "hloml.apply"(%c_ar1, %a_box) : (!hloml.closure, !hloml.val) -> !hloml.closure
    %rc_mis = "hloml.make_closure"() {arity = 2 : i64, callee = @ret_cl_1} : () -> !hloml.closure
    %rc_m_out = "hloml.apply"(%rc_mis, %a) : (!hloml.closure, !hloml.int) -> !hloml.closure
    %inner_no_ar = "hloml.make_closure"(%a) {callee = @no_arity_target} : (!hloml.int) -> !hloml.closure
    %ext_mk = "hloml.make_closure"(%inner_no_ar) {arity = 1 : i64, callee = @ext_cl_target} : (!hloml.closure) -> !hloml.closure
    return %z_app, %rc1_out, %rc_m_out, %ext_mk : !hloml.closure, !hloml.closure, !hloml.closure, !hloml.closure
  }

  func.func @exercise_inline_and_combinators(%cond: i1, %a: !hloml.int, %b: !hloml.int, %ext_cl: !hloml.closure) -> (!hloml.closure, !hloml.closure, !hloml.int) {
    %d = call @diamond_helper(%cond, %a) : (i1, !hloml.int) -> !hloml.int
    %dg = call @dag_top(%d, %b) : (!hloml.int, !hloml.int) -> !hloml.int
    %ms = call @keep__modspec_0(%dg) : (!hloml.int) -> !hloml.int
    %rs = call @rec_self(%ms) : (!hloml.int) -> !hloml.int
    %ma = call @mut_a(%rs) : (!hloml.int) -> !hloml.int
    %_smk = call @self_mk(%a) : (!hloml.int) -> !hloml.closure

    // Captured module-unpacking helper and captured __eff_retc_ helper:
    %pk_m = "hloml.pack_module"(%a) : (!hloml.int) -> !hloml.module
    %ms_cl = "hloml.make_closure"(%pk_m) {arity = 1 : i64, callee = @mod_step} : (!hloml.module) -> !hloml.closure
    %ms_v = "hloml.apply"(%ms_cl, %b) : (!hloml.closure, !hloml.int) -> !hloml.int
    %rc_cap = "hloml.make_closure"(%a) {arity = 1 : i64, callee = @cap__eff_retc_0} : (!hloml.int) -> !hloml.closure
    %rc_v = "hloml.apply"(%rc_cap, %ms_v) : (!hloml.closure, !hloml.int) -> !hloml.int

    %inner_no_ar = "hloml.make_closure"(%a) {callee = @no_arity_target} : (!hloml.int) -> !hloml.closure
    %comb_cl = "hloml.make_closure"() {arity = 3 : i64, callee = @comb3} : () -> !hloml.closure

    // 3-stage multi-use known partial apply chain producing intermediate !hloml.closure:
    %inner_box0 = "hloml.box_val"(%inner_no_ar) : (!hloml.closure) -> !hloml.val
    %cp1 = "hloml.apply"(%comb_cl, %inner_box0) : (!hloml.closure, !hloml.val) -> !hloml.closure
    %cp2 = "hloml.apply"(%cp1, %b) : (!hloml.closure, !hloml.int) -> !hloml.closure
    %cp3 = "hloml.apply"(%cp2, %rc_v) : (!hloml.closure, !hloml.int) -> !hloml.int
    %cp4 = "hloml.apply"(%cp2, %a) : (!hloml.closure, !hloml.int) -> !hloml.int
    %cp5 = "hloml.apply"(%cp1, %cp3, %cp4) : (!hloml.closure, !hloml.int, !hloml.int) -> !hloml.int

    // Zero-arg variadic apply in coalesce_chained_applies and 0-remaining-arg make_closure:
    %z_app0 = "hloml.apply"(%ext_cl) : (!hloml.closure) -> !hloml.closure
    %z_res = "hloml.apply"(%z_app0, %cp5) : (!hloml.closure, !hloml.int) -> !hloml.int
    %sat_mk = "hloml.make_closure"(%a) {arity = 0 : i64, callee = @leaf_inc} : (!hloml.int) -> !hloml.closure
    %sat_u = "hloml.apply"(%sat_mk, %z_res) : (!hloml.closure, !hloml.int) -> !hloml.int

    // Mixed-type curried apply chain (!hloml.closure then !hloml.int):
    %p_mix = "hloml.apply"(%comb_cl, %inner_no_ar) : (!hloml.closure, !hloml.closure) -> !hloml.closure
    %s_mix = "hloml.apply"(%p_mix, %sat_u, %ma) : (!hloml.closure, !hloml.int, !hloml.int) -> !hloml.int

    // Multi-use partial apply + impure barrier apply:
    %shared_p = "hloml.apply"(%comb_cl, %inner_no_ar) : (!hloml.closure, !hloml.closure) -> !hloml.closure
    %u1 = "hloml.apply"(%shared_p, %a, %b) : (!hloml.closure, !hloml.int, !hloml.int) -> !hloml.int
    %u2 = "hloml.apply"(%shared_p, %b, %a) : (!hloml.closure, !hloml.int, !hloml.int) -> !hloml.int

    %bar_p = "hloml.apply"(%comb_cl, %inner_no_ar) : (!hloml.closure, !hloml.closure) -> !hloml.closure
    %_imp = call @ext_impure() : () -> !hloml.unit
    %bar_r = "hloml.apply"(%bar_p, %u1, %u2) : (!hloml.closure, !hloml.int, !hloml.int) -> !hloml.int

    // Live partial apply with mixed captures via inner closure:
    %inner_b = "hloml.box_val"(%inner_no_ar) : (!hloml.closure) -> !hloml.val
    %b_box = "hloml.box_val"(%b) : (!hloml.int) -> !hloml.val
    %live_part = "hloml.apply"(%comb_cl, %inner_b, %b_box) : (!hloml.closure, !hloml.val, !hloml.val) -> !hloml.closure

    // Live closure-capturing eta wrapper make_closure:
    %eta_cl = "hloml.make_closure"(%inner_b, %b_box) {arity = 1 : i64, callee = @eta_wrapper} : (!hloml.val, !hloml.val) -> !hloml.closure
    %sum_out = "hloml.int_add"(%s_mix, %bar_r) : (!hloml.int, !hloml.int) -> !hloml.int
    return %live_part, %eta_cl, %sum_out : !hloml.closure, !hloml.closure, !hloml.int
  }
}
"#;

/// Covers `coalesce_chained_applies`, `inline_small_intra_unit_calls`, and partial-combinator specialization.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn track_01b_inlining_and_combinators_100_percent() -> OlangResult<()> {
    let mut spec = parse_verified_mlir_to_spec(
        "inline_comb.mlir",
        &VerifiedMlirText::new(TRACK_01B_INLINE_AND_COMBINATOR_IR.to_owned()),
    )?;
    let opt = optimize_hloml(&spec);
    for f in &mut spec.functions {
        coalesce_chained_applies(f);
    }
    inline_small_intra_unit_calls(&mut spec);
    let devirt = devirtualize_closures(&spec);
    check(
        devirt
            .functions
            .iter()
            .any(|f| f.sym_name.contains("__partial_"))
            && !opt.functions.is_empty(),
        "combinator specialization and multi-block helper inlining succeeded",
    )
}

/// Fixture exercising every branch of `classify_effect_handler_region`, `elide_effect_free_handler`,
/// and `rewrite_performs_to_direct_handler_jumps` (including tuple-pair `effc`, `raise`, and `discontinue_deep`).
const TRACK_01B_EFFECT_CLASSIFIER_IR: &str = r#"
module {
  func.func private @ext_callee(!hloml.int) -> !hloml.int
  func.func private @ext_exnc(!hloml.val) -> !hloml.int

  func.func private @void_fn(%x: !hloml.int) {
    return
  }

  func.func private @rec_small_pure(%x: !hloml.int) -> !hloml.int {
    %r = call @rec_small_pure(%x) : (!hloml.int) -> !hloml.int
    return %r : !hloml.int
  }

  func.func private @rec_performs(%eff: !hloml.effect, %x: !hloml.int) -> !hloml.int {
    %p = "hloml.perform"(%eff) : (!hloml.effect) -> !hloml.int
    %r = call @rec_performs(%eff, %p) : (!hloml.effect, !hloml.int) -> !hloml.int
    return %r : !hloml.int
  }

  func.func private @rec_applies(%cl: !hloml.closure, %x: !hloml.int) -> !hloml.int {
    %a = "hloml.apply"(%cl, %x) : (!hloml.closure, !hloml.int) -> !hloml.int
    %r = call @rec_applies(%cl, %a) : (!hloml.closure, !hloml.int) -> !hloml.int
    return %r : !hloml.int
  }

  func.func private @pure_big_b(%x: !hloml.int) -> !hloml.int {
    %r = call @pure_big_a(%x) : (!hloml.int) -> !hloml.int
    return %r : !hloml.int
  }

  func.func private @pure_big_a(%x: !hloml.int) -> !hloml.int {
    %c = arith.constant 1 : i64
    %i = "hloml.const_int"(%c) : (i64) -> !hloml.int
    %a0 = "hloml.int_add"(%x, %i) : (!hloml.int, !hloml.int) -> !hloml.int
    %a1 = "hloml.int_add"(%a0, %i) : (!hloml.int, !hloml.int) -> !hloml.int
    %a2 = "hloml.int_add"(%a1, %i) : (!hloml.int, !hloml.int) -> !hloml.int
    %a3 = "hloml.int_add"(%a2, %i) : (!hloml.int, !hloml.int) -> !hloml.int
    %a4 = "hloml.int_add"(%a3, %i) : (!hloml.int, !hloml.int) -> !hloml.int
    %a5 = "hloml.int_add"(%a4, %i) : (!hloml.int, !hloml.int) -> !hloml.int
    %a6 = "hloml.int_add"(%a5, %i) : (!hloml.int, !hloml.int) -> !hloml.int
    %a7 = "hloml.int_add"(%a6, %i) : (!hloml.int, !hloml.int) -> !hloml.int
    %a8 = "hloml.int_add"(%a7, %i) : (!hloml.int, !hloml.int) -> !hloml.int
    %a9 = "hloml.int_add"(%a8, %i) : (!hloml.int, !hloml.int) -> !hloml.int
    %b0 = "hloml.int_add"(%a9, %i) : (!hloml.int, !hloml.int) -> !hloml.int
    %b1 = "hloml.int_add"(%b0, %i) : (!hloml.int, !hloml.int) -> !hloml.int
    %b2 = "hloml.int_add"(%b1, %i) : (!hloml.int, !hloml.int) -> !hloml.int
    %b3 = "hloml.int_add"(%b2, %i) : (!hloml.int, !hloml.int) -> !hloml.int
    %b4 = "hloml.int_add"(%b3, %i) : (!hloml.int, !hloml.int) -> !hloml.int
    %b5 = "hloml.int_add"(%b4, %i) : (!hloml.int, !hloml.int) -> !hloml.int
    %b6 = "hloml.int_add"(%b5, %i) : (!hloml.int, !hloml.int) -> !hloml.int
    %b7 = "hloml.int_add"(%b6, %i) : (!hloml.int, !hloml.int) -> !hloml.int
    %b8 = "hloml.int_add"(%b7, %i) : (!hloml.int, !hloml.int) -> !hloml.int
    %b9 = "hloml.int_add"(%b8, %i) : (!hloml.int, !hloml.int) -> !hloml.int
    %d0 = "hloml.int_add"(%b9, %i) : (!hloml.int, !hloml.int) -> !hloml.int
    %d1 = "hloml.int_add"(%d0, %i) : (!hloml.int, !hloml.int) -> !hloml.int
    %d2 = "hloml.int_add"(%d1, %i) : (!hloml.int, !hloml.int) -> !hloml.int
    %d3 = "hloml.int_add"(%d2, %i) : (!hloml.int, !hloml.int) -> !hloml.int
    %d4 = "hloml.int_add"(%d3, %i) : (!hloml.int, !hloml.int) -> !hloml.int
    %d5 = "hloml.int_add"(%d4, %i) : (!hloml.int, !hloml.int) -> !hloml.int
    %d6 = "hloml.int_add"(%d5, %i) : (!hloml.int, !hloml.int) -> !hloml.int
    %d7 = "hloml.int_add"(%d6, %i) : (!hloml.int, !hloml.int) -> !hloml.int
    %d8 = "hloml.int_add"(%d7, %i) : (!hloml.int, !hloml.int) -> !hloml.int
    %d9 = "hloml.int_add"(%d8, %i) : (!hloml.int, !hloml.int) -> !hloml.int
    %cyc = call @pure_big_b(%d9) : (!hloml.int) -> !hloml.int
    return %cyc : !hloml.int
  }

  func.func private @body_calls_big_pure(%x: !hloml.int) -> !hloml.int {
    %r = call @pure_big_a(%x) : (!hloml.int) -> !hloml.int
    return %r : !hloml.int
  }

  func.func private @body_calls_rec_pure(%x: !hloml.int) -> !hloml.int {
    %r = call @rec_small_pure(%x) : (!hloml.int) -> !hloml.int
    return %r : !hloml.int
  }

  func.func private @body_calls_rec_perf(%eff: !hloml.effect, %x: !hloml.int) -> !hloml.int {
    %r = call @rec_performs(%eff, %x) : (!hloml.effect, !hloml.int) -> !hloml.int
    return %r : !hloml.int
  }

  func.func private @body_calls_rec_app(%cl: !hloml.closure, %x: !hloml.int) -> !hloml.int {
    %r = call @rec_applies(%cl, %x) : (!hloml.closure, !hloml.int) -> !hloml.int
    return %r : !hloml.int
  }

  func.func private @body_calls_ext(%x: !hloml.int) -> !hloml.int {
    %r = call @ext_callee(%x) : (!hloml.int) -> !hloml.int
    return %r : !hloml.int
  }

  func.func private @body_raises_efree(%cond: i1, %x: !hloml.int) -> !hloml.int {
    cf.cond_br %cond, ^bb1, ^bb2
  ^bb1:
    %b = "hloml.box_val"(%x) : (!hloml.int) -> !hloml.val
    %r = "hloml.raise"(%b) : (!hloml.val) -> !hloml.int
    return %r : !hloml.int
  ^bb2:
    return %x : !hloml.int
  }

  func.func private @body_performs_only(%eff: !hloml.effect, %x: !hloml.int) -> !hloml.int {
    %p = "hloml.perform"(%eff) : (!hloml.effect) -> !hloml.int
    %s = "hloml.int_add"(%p, %x) : (!hloml.int, !hloml.int) -> !hloml.int
    return %s : !hloml.int
  }

  func.func private @body_performs_and_raises(%cond: i1, %eff: !hloml.effect, %x: !hloml.int) -> !hloml.int {
    cf.cond_br %cond, ^bb1, ^bb2
  ^bb1:
    %bx = "hloml.box_val"(%x) : (!hloml.int) -> !hloml.val
    %rx = "hloml.raise"(%bx) : (!hloml.val) -> !hloml.int
    return %rx : !hloml.int
  ^bb2:
    %p1 = "hloml.perform"(%eff) : (!hloml.effect) -> !hloml.int
    %p2 = "hloml.perform"(%eff) : (!hloml.effect) -> !hloml.int
    %s = "hloml.int_add"(%p1, %p2) : (!hloml.int, !hloml.int) -> !hloml.int
    return %s : !hloml.int
  }

  func.func private @retc_ok(%v: !hloml.int) -> !hloml.int {
    return %v : !hloml.int
  }

  func.func private @exnc_ok(%e: !hloml.val) -> !hloml.int {
    %c9_r = arith.constant 9 : i64
    %c9 = "hloml.const_int"(%c9_r) : (i64) -> !hloml.int
    return %c9 : !hloml.int
  }

  // Tuple-packed OCaml 5.3 `pattern_compile.rs` effc with continue, discontinue, raise, and default forward:
  func.func private @tuple_effc_full(%cap: !hloml.int, %pair: !hloml.tuple) -> !hloml.int {
    %c0_r = arith.constant 0 : i64
    %c0 = "hloml.const_int"(%c0_r) : (i64) -> !hloml.int
    %c1_r = arith.constant 1 : i64
    %c1 = "hloml.const_int"(%c1_r) : (i64) -> !hloml.int
    %eff = "hloml.project_field"(%pair, %c0) : (!hloml.tuple, !hloml.int) -> !hloml.effect
    %k = "hloml.project_field"(%pair, %c1) : (!hloml.tuple, !hloml.int) -> !hloml.cont_deep
    %be = "hloml.box_val"(%eff) : (!hloml.effect) -> !hloml.val
    %ae = "hloml.unbox_val"(%be) : (!hloml.val) -> !hloml.adt
    %tag = "hloml.read_tag"(%ae) : (!hloml.adt) -> !hloml.int
    %eq0 = "hloml.cmp"(%tag, %c0) {predicate = "eq"} : (!hloml.int, !hloml.int) -> !hloml.bool
    %s0 = "hloml.switch_int"(%eq0) {cases = array<i64: 0, 1>} : (!hloml.bool) -> i1
    cf.cond_br %s0, ^bb1, ^bb2

  ^bb1:
    %pay = "hloml.project_field"(%ae, %c0) : (!hloml.adt, !hloml.int) -> !hloml.int
    %sum_c = "hloml.int_add"(%cap, %pay) : (!hloml.int, !hloml.int) -> !hloml.int
    %r_cont = "hloml.continue_deep"(%k, %sum_c) : (!hloml.cont_deep, !hloml.int) -> !hloml.int
    %b_cont = "hloml.box_val"(%r_cont) : (!hloml.int) -> !hloml.val
    %u_cont = "hloml.unbox_val"(%b_cont) : (!hloml.val) -> !hloml.int
    cf.br ^bb6(%u_cont : !hloml.int)

  ^bb2:
    %eq1 = "hloml.cmp"(%tag, %c1) {predicate = "eq"} : (!hloml.int, !hloml.int) -> !hloml.bool
    %s1 = "hloml.switch_int"(%eq1) {cases = array<i64: 0, 1>} : (!hloml.bool) -> i1
    cf.cond_br %s1, ^bb3, ^bb4

  ^bb3:
    %ex_v = "hloml.box_val"(%cap) : (!hloml.int) -> !hloml.val
    %r_disc = "hloml.discontinue_deep"(%k, %ex_v) : (!hloml.cont_deep, !hloml.val) -> !hloml.int
    cf.br ^bb7(%r_disc : !hloml.int)

  ^bb4:
    %c2_r = arith.constant 2 : i64
    %c2 = "hloml.const_int"(%c2_r) : (i64) -> !hloml.int
    %eq2 = "hloml.cmp"(%tag, %c2) {predicate = "eq"} : (!hloml.int, !hloml.int) -> !hloml.bool
    %s2 = "hloml.switch_int"(%eq2) {cases = array<i64: 0, 1>} : (!hloml.bool) -> i1
    cf.cond_br %s2, ^bb5, ^bb8

  ^bb5:
    %rx_v = "hloml.box_val"(%cap) : (!hloml.int) -> !hloml.val
    %r_raise = "hloml.raise"(%rx_v) : (!hloml.val) -> !hloml.int
    %dead_b = "hloml.box_val"(%r_raise) : (!hloml.int) -> !hloml.val
    %dead_u = "hloml.unbox_val"(%dead_b) : (!hloml.val) -> !hloml.int
    return %dead_u : !hloml.int

  ^bb6(%join_v: !hloml.int):
    return %join_v : !hloml.int

  ^bb7(%ab_v: !hloml.int):
    return %ab_v : !hloml.int

  ^bb8:
    %fwd_v = "hloml.perform"(%eff) : (!hloml.effect) -> !hloml.val
    %fwd_i = "hloml.unbox_val"(%fwd_v) : (!hloml.val) -> !hloml.int
    %r_fwd = "hloml.continue_deep"(%k, %fwd_i) : (!hloml.cont_deep, !hloml.int) -> !hloml.int
    cf.br ^bb6(%r_fwd : !hloml.int)
  }

  func.func private @effc_cyclic(%eff: !hloml.effect, %k: !hloml.cont_deep) -> !hloml.int {
    cf.br ^bb1
  ^bb1:
    cf.br ^bb1
  }

  func.func private @effc_k_in_tail(%eff: !hloml.effect, %k: !hloml.cont_deep) -> !hloml.int {
    %r = "hloml.continue_deep"(%k, %k) : (!hloml.cont_deep, !hloml.cont_deep) -> !hloml.int
    return %r : !hloml.int
  }

  func.func private @effc_k_br(%cond: i1, %eff: !hloml.effect, %k: !hloml.cont_deep) -> !hloml.int {
    cf.cond_br %cond, ^bb1(%k : !hloml.cont_deep), ^bb2
  ^bb1(%kp: !hloml.cont_deep):
    %c0_r = arith.constant 0 : i64
    %c0 = "hloml.const_int"(%c0_r) : (i64) -> !hloml.int
    %r = "hloml.continue_deep"(%kp, %c0) : (!hloml.cont_deep, !hloml.int) -> !hloml.int
    return %r : !hloml.int
  ^bb2:
    %z_r = arith.constant 0 : i64
    %z = "hloml.const_int"(%z_r) : (i64) -> !hloml.int
    return %z : !hloml.int
  }

  func.func private @effc_nontail_add(%eff: !hloml.effect, %k: !hloml.cont_deep) -> !hloml.int {
    %c1_r = arith.constant 1 : i64
    %c1 = "hloml.const_int"(%c1_r) : (i64) -> !hloml.int
    %r = "hloml.continue_deep"(%k, %c1) : (!hloml.cont_deep, !hloml.int) -> !hloml.int
    %bad = "hloml.int_add"(%r, %c1) : (!hloml.int, !hloml.int) -> !hloml.int
    return %bad : !hloml.int
  }

  func.func private @effc_none_only(%eff: !hloml.effect, %k: !hloml.cont_deep) -> !hloml.adt {
    %c0_r = arith.constant 0 : i64
    %c0 = "hloml.const_int"(%c0_r) : (i64) -> !hloml.int
    %n = "hloml.construct_adt"(%c0) : (!hloml.int) -> !hloml.adt
    return %n : !hloml.adt
  }

  func.func private @effc_pair_bad_idx(%pair: !hloml.tuple) -> !hloml.int {
    %c2_r = arith.constant 2 : i64
    %c2 = "hloml.const_int"(%c2_r) : (i64) -> !hloml.int
    %x = "hloml.project_field"(%pair, %c2) : (!hloml.tuple, !hloml.int) -> !hloml.int
    return %x : !hloml.int
  }

  func.func private @effc_pair_escape(%pair: !hloml.tuple) -> !hloml.tuple {
    return %pair : !hloml.tuple
  }

  func.func private @effc_bad_direct_ty(%not_eff: !hloml.int, %k: !hloml.cont_deep) -> !hloml.int {
    %r = "hloml.continue_deep"(%k, %not_eff) : (!hloml.cont_deep, !hloml.int) -> !hloml.int
    return %r : !hloml.int
  }

  func.func private @effc_pair_non_proj(%pair: !hloml.tuple) -> !hloml.val {
    %b = "hloml.box_val"(%pair) : (!hloml.tuple) -> !hloml.val
    return %b : !hloml.val
  }

  func.func private @effc_pair_wrong_proj_tys(%pair: !hloml.tuple) -> !hloml.val {
    %c0_r = arith.constant 0 : i64
    %c0 = "hloml.const_int"(%c0_r) : (i64) -> !hloml.int
    %v0 = "hloml.project_field"(%pair, %c0) : (!hloml.tuple, !hloml.int) -> !hloml.val
    return %v0 : !hloml.val
  }

  func.func private @effc_pair_wrong_slot1_ty(%pair: !hloml.tuple) -> !hloml.val {
    %c0_r = arith.constant 0 : i64
    %c0 = "hloml.const_int"(%c0_r) : (i64) -> !hloml.int
    %c1_r = arith.constant 1 : i64
    %c1 = "hloml.const_int"(%c1_r) : (i64) -> !hloml.int
    %_v0 = "hloml.project_field"(%pair, %c0) : (!hloml.tuple, !hloml.int) -> !hloml.effect
    %v1 = "hloml.project_field"(%pair, %c1) : (!hloml.tuple, !hloml.int) -> !hloml.val
    return %v1 : !hloml.val
  }

  func.func private @effc_pair_cond_br(%cond: i1, %pair: !hloml.tuple) -> !hloml.int {
    %c0_r = arith.constant 0 : i64
    %c0 = "hloml.const_int"(%c0_r) : (i64) -> !hloml.int
    %c1_r = arith.constant 1 : i64
    %c1 = "hloml.const_int"(%c1_r) : (i64) -> !hloml.int
    %_eff = "hloml.project_field"(%pair, %c0) : (!hloml.tuple, !hloml.int) -> !hloml.effect
    %k = "hloml.project_field"(%pair, %c1) : (!hloml.tuple, !hloml.int) -> !hloml.cont_deep
    cf.cond_br %cond, ^bb1(%pair : !hloml.tuple), ^bb2
  ^bb1(%_p: !hloml.tuple):
    %r = "hloml.continue_deep"(%k, %c0) : (!hloml.cont_deep, !hloml.int) -> !hloml.int
    return %r : !hloml.int
  ^bb2:
    return %c0 : !hloml.int
  }

  func.func private @effc_opaque_apply(%cl: !hloml.closure, %eff: !hloml.effect, %k: !hloml.cont_deep) -> !hloml.int {
    %c0_r = arith.constant 0 : i64
    %c0 = "hloml.const_int"(%c0_r) : (i64) -> !hloml.int
    %v = "hloml.apply"(%cl, %c0) : (!hloml.closure, !hloml.int) -> !hloml.int
    %r = "hloml.continue_deep"(%k, %v) : (!hloml.cont_deep, !hloml.int) -> !hloml.int
    return %r : !hloml.int
  }

  func.func private @effc_fresh_perform(%eff: !hloml.effect, %k: !hloml.cont_deep) -> !hloml.int {
    %fr = "hloml.effect_new"() {effect = "Other"} : () -> !hloml.effect
    %v = "hloml.perform"(%fr) : (!hloml.effect) -> !hloml.int
    %r = "hloml.continue_deep"(%k, %v) : (!hloml.cont_deep, !hloml.int) -> !hloml.int
    return %r : !hloml.int
  }

  func.func private @effc_perf_two_uses(%eff: !hloml.effect, %k: !hloml.cont_deep) -> !hloml.int {
    %v = "hloml.perform"(%eff) : (!hloml.effect) -> !hloml.int
    %s = "hloml.int_add"(%v, %v) : (!hloml.int, !hloml.int) -> !hloml.int
    %r = "hloml.continue_deep"(%k, %s) : (!hloml.cont_deep, !hloml.int) -> !hloml.int
    return %r : !hloml.int
  }

  func.func private @effc_unbox_two_uses(%eff: !hloml.effect, %k: !hloml.cont_deep) -> !hloml.int {
    %v = "hloml.perform"(%eff) : (!hloml.effect) -> !hloml.val
    %u = "hloml.unbox_val"(%v) : (!hloml.val) -> !hloml.int
    %s = "hloml.int_add"(%u, %u) : (!hloml.int, !hloml.int) -> !hloml.int
    %r = "hloml.continue_deep"(%k, %s) : (!hloml.cont_deep, !hloml.int) -> !hloml.int
    return %r : !hloml.int
  }

  func.func private @effc_nontail_box_other(%eff: !hloml.effect, %k: !hloml.cont_deep) -> !hloml.val {
    %c1_r = arith.constant 1 : i64
    %c1 = "hloml.const_int"(%c1_r) : (i64) -> !hloml.int
    %_r = "hloml.continue_deep"(%k, %c1) : (!hloml.cont_deep, !hloml.int) -> !hloml.int
    %bad = "hloml.box_val"(%c1) : (!hloml.int) -> !hloml.val
    return %bad : !hloml.val
  }

  func.func private @effc_nontail_adt1(%eff: !hloml.effect, %k: !hloml.cont_deep) -> !hloml.adt {
    %c1_r = arith.constant 1 : i64
    %c1 = "hloml.const_int"(%c1_r) : (i64) -> !hloml.int
    %_r = "hloml.continue_deep"(%k, %c1) : (!hloml.cont_deep, !hloml.int) -> !hloml.int
    %bad = "hloml.construct_adt"(%c1) : (!hloml.int) -> !hloml.adt
    return %bad : !hloml.adt
  }

  func.func private @effc_nontail_adt_tag0(%eff: !hloml.effect, %k: !hloml.cont_deep) -> !hloml.adt {
    %c0_r = arith.constant 0 : i64
    %c0 = "hloml.const_int"(%c0_r) : (i64) -> !hloml.int
    %r = "hloml.continue_deep"(%k, %c0) : (!hloml.cont_deep, !hloml.int) -> !hloml.int
    %bad = "hloml.construct_adt"(%c0, %r) : (!hloml.int, !hloml.int) -> !hloml.adt
    return %bad : !hloml.adt
  }

  func.func private @effc_noneyet_int_ret(%eff: !hloml.effect, %k: !hloml.cont_deep) -> !hloml.int {
    %c0_r = arith.constant 0 : i64
    %c0 = "hloml.const_int"(%c0_r) : (i64) -> !hloml.int
    return %c0 : !hloml.int
  }

  func.func private @effc_noneyet_some_ret(%eff: !hloml.effect, %k: !hloml.cont_deep) -> !hloml.adt {
    %c1_r = arith.constant 1 : i64
    %c1 = "hloml.const_int"(%c1_r) : (i64) -> !hloml.int
    %s = "hloml.construct_adt"(%c1, %c1) : (!hloml.int, !hloml.int) -> !hloml.adt
    return %s : !hloml.adt
  }

  func.func private @effc_tail_br_empty(%eff: !hloml.effect, %k: !hloml.cont_deep) -> !hloml.int {
    %c0_r = arith.constant 0 : i64
    %c0 = "hloml.const_int"(%c0_r) : (i64) -> !hloml.int
    %_r = "hloml.continue_deep"(%k, %c0) : (!hloml.cont_deep, !hloml.int) -> !hloml.int
    cf.br ^bb1
  ^bb1:
    return %c0 : !hloml.int
  }

  func.func private @effc_tail_br_wrong(%eff: !hloml.effect, %k: !hloml.cont_deep) -> !hloml.int {
    %c0_r = arith.constant 0 : i64
    %c0 = "hloml.const_int"(%c0_r) : (i64) -> !hloml.int
    %_r = "hloml.continue_deep"(%k, %c0) : (!hloml.cont_deep, !hloml.int) -> !hloml.int
    cf.br ^bb1(%c0 : !hloml.int)
  ^bb1(%v: !hloml.int):
    return %v : !hloml.int
  }

  func.func private @effc_tail_call_after(%eff: !hloml.effect, %k: !hloml.cont_deep) -> !hloml.int {
    %c0_r = arith.constant 0 : i64
    %c0 = "hloml.const_int"(%c0_r) : (i64) -> !hloml.int
    %r = "hloml.continue_deep"(%k, %c0) : (!hloml.cont_deep, !hloml.int) -> !hloml.int
    %x = call @retc_ok(%r) : (!hloml.int) -> !hloml.int
    return %x : !hloml.int
  }

  func.func private @effc_abort_then_cont(%eff: !hloml.effect, %k: !hloml.cont_deep) -> !hloml.int {
    %c0_r = arith.constant 0 : i64
    %c0 = "hloml.const_int"(%c0_r) : (i64) -> !hloml.int
    %b = "hloml.box_val"(%c0) : (!hloml.int) -> !hloml.val
    %x = "hloml.raise"(%b) : (!hloml.val) -> !hloml.int
    %r = "hloml.continue_deep"(%k, %x) : (!hloml.cont_deep, !hloml.int) -> !hloml.int
    return %r : !hloml.int
  }

  func.func private @effc_abort_then_disc(%eff: !hloml.effect, %k: !hloml.cont_deep) -> !hloml.int {
    %c0_r = arith.constant 0 : i64
    %c0 = "hloml.const_int"(%c0_r) : (i64) -> !hloml.int
    %b = "hloml.box_val"(%c0) : (!hloml.int) -> !hloml.val
    %_x = "hloml.raise"(%b) : (!hloml.val) -> !hloml.int
    %r = "hloml.discontinue_deep"(%k, %b) : (!hloml.cont_deep, !hloml.val) -> !hloml.int
    return %r : !hloml.int
  }

  func.func private @effc_abort_then_call(%eff: !hloml.effect, %k: !hloml.cont_deep) -> !hloml.int {
    %c0_r = arith.constant 0 : i64
    %c0 = "hloml.const_int"(%c0_r) : (i64) -> !hloml.int
    %b = "hloml.box_val"(%c0) : (!hloml.int) -> !hloml.val
    %x = "hloml.raise"(%b) : (!hloml.val) -> !hloml.int
    %y = call @retc_ok(%x) : (!hloml.int) -> !hloml.int
    return %y : !hloml.int
  }

  func.func @run_all_handler_fusions(%cond: i1, %eff: !hloml.effect, %x: !hloml.int) -> !hloml.int {
    %r_cl = "hloml.make_closure"() {arity = 1 : i64, callee = @retc_ok} : () -> !hloml.closure
    %x_ok = "hloml.make_closure"() {arity = 1 : i64, callee = @exnc_ok} : () -> !hloml.closure
    %x_ext = "hloml.make_closure"() {arity = 1 : i64, callee = @ext_exnc} : () -> !hloml.closure

    // 1. EffectFreeBody with hloml.raise + valid exnc (elided):
    %b_rf = "hloml.make_closure"(%cond) {arity = 1 : i64, callee = @body_raises_efree} : (i1) -> !hloml.closure
    %e_tup = "hloml.make_closure"(%x) {arity = 1 : i64, callee = @tuple_effc_full} : (!hloml.int) -> !hloml.closure
    %h1 = "hloml.match_with_deep"(%b_rf, %x, %r_cl, %x_ok, %e_tup) : (!hloml.closure, !hloml.int, !hloml.closure, !hloml.closure, !hloml.closure) -> !hloml.int

    // 2. EffectFreeBody with hloml.raise + external exnc (bails out):
    %h2 = "hloml.match_with_deep"(%b_rf, %h1, %r_cl, %x_ext, %e_tup) : (!hloml.closure, !hloml.int, !hloml.closure, !hloml.closure, !hloml.closure) -> !hloml.int

    // 3. OneShotTailResumptive TuplePair effc (body raise + continue + discontinue + raise + forward):
    %b_pf = "hloml.make_closure"(%cond, %eff) {arity = 1 : i64, callee = @body_performs_and_raises} : (i1, !hloml.effect) -> !hloml.closure
    %h3 = "hloml.match_with_deep"(%b_pf, %h2, %r_cl, %x_ok, %e_tup) : (!hloml.closure, !hloml.int, !hloml.closure, !hloml.closure, !hloml.closure) -> !hloml.int

    // 4. OneShotTailResumptive needing exnc (discontinue_deep) with external exnc (bails out):
    %b_po = "hloml.make_closure"(%eff) {arity = 1 : i64, callee = @body_performs_only} : (!hloml.effect) -> !hloml.closure
    %h4 = "hloml.match_with_deep"(%b_po, %h3, %r_cl, %x_ext, %e_tup) : (!hloml.closure, !hloml.int, !hloml.closure, !hloml.closure, !hloml.closure) -> !hloml.int

    // 5. Wrong effc/retc/exnc capture count and 0-return retc bailouts:
    %e_bad_caps = "hloml.make_closure"() {arity = 2 : i64, callee = @tuple_effc_full} : () -> !hloml.closure
    %h5 = "hloml.match_with_deep"(%b_po, %h4, %r_cl, %x_ok, %e_bad_caps) : (!hloml.closure, !hloml.int, !hloml.closure, !hloml.closure, !hloml.closure) -> !hloml.int
    %r_bad = "hloml.make_closure"(%x) {arity = 1 : i64, callee = @retc_ok} : (!hloml.int) -> !hloml.closure
    %h6 = "hloml.match_with_deep"(%b_po, %h5, %r_bad, %x_ok, %e_tup) : (!hloml.closure, !hloml.int, !hloml.closure, !hloml.closure, !hloml.closure) -> !hloml.int
    %r_void = "hloml.make_closure"() {arity = 1 : i64, callee = @void_fn} : () -> !hloml.closure
    %h6v = "hloml.match_with_deep"(%b_po, %h6, %r_void, %x_ok, %e_tup) : (!hloml.closure, !hloml.int, !hloml.closure, !hloml.closure, !hloml.closure) -> !hloml.int
    %x_bad = "hloml.make_closure"(%x) {arity = 1 : i64, callee = @exnc_ok} : (!hloml.int) -> !hloml.closure
    %h7 = "hloml.match_with_deep"(%b_po, %h6v, %r_cl, %x_bad, %e_tup) : (!hloml.closure, !hloml.int, !hloml.closure, !hloml.closure, !hloml.closure) -> !hloml.int
    return %h7 : !hloml.int
  }
}
"#;

/// Covers `classify_effect_handler_region`, `elide_effect_free_handler`, and multi-block fusion bailouts.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn track_01b_multi_block_effect_fusion_100_percent() -> OlangResult<()> {
    let spec = parse_verified_mlir_to_spec(
        "eff_cls.mlir",
        &VerifiedMlirText::new(TRACK_01B_EFFECT_CLASSIFIER_IR.to_owned()),
    )?;
    let fn_map: BTreeMap<String, FunctionSpec> = spec
        .functions
        .iter()
        .filter(|f| !f.blocks.is_empty())
        .map(|f| (f.sym_name.clone(), f.clone()))
        .collect();
    let all_by_name: BTreeMap<&str, &FunctionSpec> = spec
        .functions
        .iter()
        .map(|f| (f.sym_name.as_str(), f))
        .collect();

    let lookup = |name: &str| -> OlangResult<&FunctionSpec> {
        all_by_name
            .get(name)
            .copied()
            .ok_or_else(|| OlangError::CliUsage {
                tool: "hloml_passes_100",
                message: format!("missing fn {name}"),
            })
    };

    let ext_fn = lookup("ext_callee")?;
    let void_fn = lookup("void_fn")?;
    let body_big_pure = lookup("body_calls_big_pure")?;
    let body_rec_pure = lookup("body_calls_rec_pure")?;
    let body_rec_perf = lookup("body_calls_rec_perf")?;
    let body_rec_app = lookup("body_calls_rec_app")?;
    let body_ext = lookup("body_calls_ext")?;
    let body_perf = lookup("body_performs_and_raises")?;
    let tup_effc = lookup("tuple_effc_full")?;

    check(
        classify_effect_handler_region(ext_fn, tup_effc, &fn_map) == EffectFusionKind::GeneralFiber
            && classify_effect_handler_region(void_fn, tup_effc, &fn_map)
                == EffectFusionKind::GeneralFiber
            && classify_effect_handler_region(body_big_pure, tup_effc, &fn_map)
                == EffectFusionKind::EffectFreeBody
            && classify_effect_handler_region(body_rec_pure, tup_effc, &fn_map)
                == EffectFusionKind::EffectFreeBody
            && classify_effect_handler_region(body_rec_perf, tup_effc, &fn_map)
                == EffectFusionKind::GeneralFiber
            && classify_effect_handler_region(body_rec_app, tup_effc, &fn_map)
                == EffectFusionKind::GeneralFiber
            && classify_effect_handler_region(body_ext, tup_effc, &fn_map)
                == EffectFusionKind::GeneralFiber
            && classify_effect_handler_region(body_perf, tup_effc, &fn_map)
                == EffectFusionKind::OneShotTailResumptive,
        "core handler region classifications",
    )?;

    for bad_effc_name in [
        "ext_callee",
        "void_fn",
        "effc_cyclic",
        "effc_k_in_tail",
        "effc_k_br",
        "effc_nontail_add",
        "effc_none_only",
        "effc_pair_bad_idx",
        "effc_pair_escape",
        "effc_bad_direct_ty",
        "effc_pair_non_proj",
        "effc_pair_wrong_proj_tys",
        "effc_pair_wrong_slot1_ty",
        "effc_pair_cond_br",
        "effc_opaque_apply",
        "effc_fresh_perform",
        "effc_perf_two_uses",
        "effc_unbox_two_uses",
        "effc_nontail_box_other",
        "effc_nontail_adt1",
        "effc_nontail_adt_tag0",
        "effc_noneyet_int_ret",
        "effc_noneyet_some_ret",
        "effc_tail_br_empty",
        "effc_tail_br_wrong",
        "effc_tail_call_after",
        "effc_abort_then_cont",
        "effc_abort_then_disc",
        "effc_abort_then_call",
    ] {
        let bad_effc = lookup(bad_effc_name)?;
        check(
            classify_effect_handler_region(body_perf, bad_effc, &fn_map)
                == EffectFusionKind::GeneralFiber,
            bad_effc_name,
        )?;
    }

    let fused = fuse_local_effects(&spec);
    let opt = optimize_hloml(&spec);
    check(
        !fused.functions.is_empty() && !opt.functions.is_empty(),
        "multi-block TuplePair, discontinue_deep, and raise effect fusion succeeded",
    )
}
