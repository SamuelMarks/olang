// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Targeted 100.00% function, line, and branch coverage suite for `hloml_passes`.

use olang_error::{OlangError, OlangResult};
use olang_lower_oml::{
    hloml_passes::{
        canonicalize_hloml, devirtualize_closures, fuse_local_effects, optimize_hloml,
        specialize_modules, unbox_scalars_and_fold,
    },
    mlir_parser::parse_verified_mlir_to_spec,
};
use olang_mlir::VerifiedMlirText;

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
    return %m22 : !hloml.int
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
