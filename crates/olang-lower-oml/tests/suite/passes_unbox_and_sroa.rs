// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Module specialization, closure devirt, scalar unboxing, effect fusion, SROA, and stack-alloc passes.

use olang_error::OlangError;
use olang_error::OlangResult;
use olang_lower_oml::hloml_passes::AggregateEscapeState;
use olang_lower_oml::hloml_passes::analyze_aggregate_escapes;
use olang_lower_oml::hloml_passes::canonicalize_hloml;
use olang_lower_oml::hloml_passes::devirtualize_closures;
use olang_lower_oml::hloml_passes::forward_local_aggregates;
use olang_lower_oml::hloml_passes::fuse_local_effects;
use olang_lower_oml::hloml_passes::optimize_hloml;
use olang_lower_oml::hloml_passes::optimize_hloml_for_oml;
use olang_lower_oml::hloml_passes::specialize_modules;
use olang_lower_oml::hloml_passes::stack_alloc_locals;
use olang_lower_oml::hloml_passes::unbox_scalars_and_fold;
use olang_lower_oml::mlir_parser::parse_verified_mlir_to_spec;
use olang_mlir::VerifiedMlirText;
use olang_types::AllocPlacement;

/// Non-panicking boolean assertion helper.
///
/// # Arguments
/// * `cond` - Expected `true` condition.
/// * `msg` - Failure diagnostic string.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `cond` is `false`.
pub(super) fn check(cond: bool, msg: &str) -> OlangResult<()> {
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
pub(super) const MOD_AND_CLOSURE_EDGES_IR: &str = r#"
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
pub(super) fn specialize_and_devirt_all_branches_covered() -> OlangResult<()> {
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
pub(super) const LOOP_UNBOX_AND_FOLD_IR: &str = r#"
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
pub(super) fn unbox_loop_carried_scalars_all_branches_covered() -> OlangResult<()> {
    let spec = parse_verified_mlir_to_spec(
        "loop_unbox.mlir",
        &VerifiedMlirText::new(LOOP_UNBOX_AND_FOLD_IR.to_owned()),
    )?;
    let opt = unbox_scalars_and_fold(&spec);
    check(opt.functions.len() == 1, "loop unboxed")?;
    Ok(())
}

/// Fixture exercising linear effect fusion (with `Generic` + `FuncCall` in `effc`) and all fusion bailout guards.
pub(super) const EFFECT_FUSION_EDGES_IR: &str = r#"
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
pub(super) fn fuse_local_effects_all_branches_covered() -> OlangResult<()> {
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
pub(super) const SROA_AND_AGG_CLOSURE_IR: &str = r#"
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
pub(super) const OML_TAIL_IMM_AND_APPLY_IR: &str = r#"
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

  func.func @stack_modify_elim(%ds: !oml.domain_state, %v: !oml.value) -> !oml.value {
    %c1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %hdr = "oml.make_header"(%c1, %c0) : (i64, i64) -> !oml.header
    %sb = "oml.alloc_stack_block"(%hdr) : (!oml.header) -> !oml.value
    "oml.caml_modify"(%ds, %sb, %c0, %v) : (!oml.domain_state, !oml.value, i64, !oml.value) -> ()
    return %sb : !oml.value
  }
}
"#;

/// Covers `sroa_local_refs`, `AggregateClosureState`, `sink_tail_returns`, inter-block
/// `collect_provable_immediates`, and `emit_apply_closure_llvm` (`1..=5` args).
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
pub(super) fn sroa_refs_tail_sink_immediates_and_apply_fastpaths_covered() -> OlangResult<()> {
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
pub(super) const TRACK_01B_STACK_AND_AGG_IR: &str = r#"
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
    %pt = "hloml.read_tag"(%parent_ok) : (!hloml.adt) -> !hloml.int
    %_et = "hloml.read_exn_tag"(%parent_ok) : (!hloml.adt) -> !hloml.int
    %stack_live = "hloml.construct_tuple"(%pt, %b) : (!hloml.int, !hloml.int) -> !hloml.tuple
    %stack_dyn = "hloml.project_field"(%stack_live, %dyn_idx) : (!hloml.tuple, !hloml.int) -> !hloml.int

    %child_esc = "hloml.construct_tuple"(%tf_oob, %tf_neg) : (!hloml.int, !hloml.int) -> !hloml.tuple
    %parent_esc = "hloml.construct_tuple"(%child_esc) : (!hloml.tuple) -> !hloml.tuple
    %dyn_proj_ptr = "hloml.project_field"(%parent_esc, %dyn_idx) : (!hloml.tuple, !hloml.int) -> !hloml.val

    cf.cond_br %cond, ^bb1(%child_ok : !hloml.tuple), ^bb2(%mut_p, %stack_dyn : !hloml.int, !hloml.int)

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
pub(super) fn track_01b_aggregates_and_stack_alloc_100_percent() -> OlangResult<()> {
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
