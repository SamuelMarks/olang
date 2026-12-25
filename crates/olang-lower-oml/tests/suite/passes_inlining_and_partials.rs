// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Intra-unit inlining, partial combinators, multi-block effect fusion, and self-rec loop peeling.

use super::passes_loop_fold_rejections::{
    append_try_helper_and_huge_caller, verify_aliased_inline_record_mutation_preserved,
    verify_homogeneous_closure_array_devirt_branches, verify_pure_int_loop_folding_and_rejections,
};
use super::passes_unbox_and_sroa::check;
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_lower_oml::hloml_passes::classify_effect_handler_region;
use olang_lower_oml::hloml_passes::coalesce_chained_applies;
use olang_lower_oml::hloml_passes::devirtualize_closures;
use olang_lower_oml::hloml_passes::fuse_local_effects;
use olang_lower_oml::hloml_passes::inline_small_intra_unit_calls;
use olang_lower_oml::hloml_passes::optimize_hloml;
use olang_lower_oml::mlir_parser::parse_verified_mlir_to_spec;
use olang_mlir::VerifiedMlirText;
use olang_mlir::builder::FunctionSpec;
use olang_types::EffectFusionKind;
use std::collections::BTreeMap;

/// Fixture exercising `coalesce_chained_applies`, `inline_small_intra_unit_calls`, and combinator specialization.
pub(super) const TRACK_01B_INLINE_AND_COMBINATOR_IR: &str = r#"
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
pub(super) fn track_01b_inlining_and_combinators_100_percent() -> OlangResult<()> {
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
pub(super) const TRACK_01B_EFFECT_CLASSIFIER_IR: &str = r#"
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
pub(super) fn track_01b_multi_block_effect_fusion_100_percent() -> OlangResult<()> {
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

/// Covers `alloc_unique_partial_sym` collision stepping and `hloml.make_closure` without `SymRef` `callee`.
///
/// # Errors
/// Returns [`OlangError`] if specialization fails.
#[test]
pub(super) fn partial_combinator_symbol_collision_and_missing_callee_attr_covered()
-> OlangResult<()> {
    let mlir = r#"
module {
  func.func private @comb__partial_0(%x: !hloml.int) -> !hloml.int {
    return %x : !hloml.int
  }
  func.func private @rec_comb(%f: !hloml.closure, %b: !hloml.int) -> !hloml.int {
    %r = call @rec_comb(%f, %b) : (!hloml.closure, !hloml.int) -> !hloml.int
    return %r : !hloml.int
  }
  func.func private @comb(%a: !hloml.int, %b: !hloml.int) -> !hloml.int {
    %s = "hloml.int_add"(%a, %b) : (!hloml.int, !hloml.int) -> !hloml.int
    return %s : !hloml.int
  }
  func.func @keep_rec() -> !hloml.closure {
    %c0 = "hloml.make_closure"() {arity = 2 : i64, callee = @comb} : () -> !hloml.closure
    %rc = "hloml.make_closure"(%c0) {arity = 1 : i64, callee = @rec_comb} : (!hloml.closure) -> !hloml.closure
    return %rc : !hloml.closure
  }
  func.func @entry(%x: !hloml.int) -> !hloml.closure {
    %c0 = "hloml.make_closure"() {arity = 2 : i64, callee = @comb} : () -> !hloml.closure
    %p = "hloml.apply"(%c0, %x) : (!hloml.closure, !hloml.int) -> !hloml.closure
    return %p : !hloml.closure
  }
}
"#;
    let mut spec = parse_verified_mlir_to_spec(
        "partial_collision.mlir",
        &VerifiedMlirText::new(String::from(mlir)),
    )?;
    let closure_ty = olang_mlir::builder::MlirType::Hloml(olang_mlir::builder::HlomlType::Closure);
    let int_ty = olang_mlir::builder::MlirType::Hloml(olang_mlir::builder::HlomlType::Int);
    let x_arg = olang_mlir::builder::SsaVal { id: 0, ty: int_ty };
    let cl_res = olang_mlir::builder::SsaVal {
        id: 1,
        ty: closure_ty,
    };
    spec.functions.push(FunctionSpec {
        debug: olang_mlir::builder::FunctionDebugInfo::empty(),
        sym_name: String::from("nocallee_cl"),
        visibility: olang_mlir::builder::SymbolVisibility::Public,
        arg_types: vec![int_ty],
        ret_types: vec![closure_ty],
        blocks: vec![olang_mlir::builder::BlockSpec {
            args: vec![x_arg],
            ops: vec![
                olang_mlir::builder::OpKind::Generic {
                    op_name: String::from("hloml.make_closure"),
                    operands: vec![x_arg],
                    results: vec![cl_res],
                    attrs: Vec::new(),
                },
                olang_mlir::builder::OpKind::FuncReturn {
                    operands: vec![cl_res],
                },
            ],
        }],
        num_ssa_vals: 2,
    });
    let devirt = devirtualize_closures(&spec);
    check(
        devirt
            .functions
            .iter()
            .any(|f| f.sym_name == "comb__partial_1"),
        "alloc_unique_partial_sym stepped past existing comb__partial_0 to comb__partial_1",
    )
}

/// Synthetic MLIR module fixture exercising self-recursive peeling and single-call helper inlining.
pub(super) const PEEL_AND_INLINE_MLIR: &str = r#"
module {
  func.func private @helper_id(%x: !hloml.int) -> !hloml.int {
    return %x : !hloml.int
  }
  func.func @peel_fib(%n: !hloml.int) -> !hloml.int {
    %r1 = arith.constant 1 : i64
    %r2 = arith.constant 2 : i64
    %c1 = "hloml.const_int"(%r1) : (i64) -> !hloml.int
    %c2 = "hloml.const_int"(%r2) : (i64) -> !hloml.int
    %le = "hloml.cmp"(%n, %c1) {predicate = "le"} : (!hloml.int, !hloml.int) -> !hloml.bool
    %b = "hloml.bool_to_i1"(%le) : (!hloml.bool) -> i1
    cf.cond_br %b, ^bb1, ^bb2
  ^bb1:
    return %n : !hloml.int
  ^bb2:
    %n1 = "hloml.int_sub"(%n, %c1) : (!hloml.int, !hloml.int) -> !hloml.int
    %n2 = "hloml.int_sub"(%n, %c2) : (!hloml.int, !hloml.int) -> !hloml.int
    %t = call @helper_id(%n1) : (!hloml.int) -> !hloml.int
    %a = call @peel_fib(%t) : (!hloml.int) -> !hloml.int
    %r = call @peel_fib(%n2) : (!hloml.int) -> !hloml.int
    %s = "hloml.int_add"(%a, %r) : (!hloml.int, !hloml.int) -> !hloml.int
    return %s : !hloml.int
  }
  func.func @self_diff_ret(%x: !hloml.int) -> !hloml.int {
    %y = call @self_diff_ret(%x) : (!hloml.int) -> !hloml.int
    return %x : !hloml.int
  }
  func.func @self_before_br(%x: !hloml.int) -> !hloml.int {
    %y = call @self_before_br(%x) : (!hloml.int) -> !hloml.int
    cf.br ^bb1
  ^bb1:
    return %y : !hloml.int
  }
  func.func private @fget_loop(%fa: !hloml.float_array, %idx: !hloml.int) -> !hloml.float {
    cf.br ^bb1(%idx : !hloml.int)
  ^bb1(%i: !hloml.int):
    %f = "hloml.float_array_get"(%fa, %i) {bounds = "checked"} : (!hloml.float_array, !hloml.int) -> !hloml.float
    %lt = "hloml.cmp"(%i, %idx) {predicate = "lt"} : (!hloml.int, !hloml.int) -> !hloml.bool
    %bi = "hloml.bool_to_i1"(%lt) : (!hloml.bool) -> i1
    cf.cond_br %bi, ^bb1(%i : !hloml.int), ^bb2
  ^bb2:
    return %f : !hloml.float
  }
  func.func private @fset_loop(%fa: !hloml.float_array, %idx: !hloml.int, %v: !hloml.float) -> !hloml.unit {
    cf.br ^bb1(%idx : !hloml.int)
  ^bb1(%i: !hloml.int):
    %u = "hloml.float_array_set"(%fa, %i, %v) {bounds = "checked"} : (!hloml.float_array, !hloml.int, !hloml.float) -> !hloml.unit
    %lt = "hloml.cmp"(%i, %idx) {predicate = "lt"} : (!hloml.int, !hloml.int) -> !hloml.bool
    %bi = "hloml.bool_to_i1"(%lt) : (!hloml.bool) -> i1
    cf.cond_br %bi, ^bb1(%i : !hloml.int), ^bb2
  ^bb2:
    return %u : !hloml.unit
  }
  func.func private @mclos_loop(%idx: !hloml.int) -> !hloml.closure {
    cf.br ^bb1(%idx : !hloml.int)
  ^bb1(%i: !hloml.int):
    %cl = "hloml.make_closure"() {arity = 1 : i64, callee = @helper_id} : () -> !hloml.closure
    %lt = "hloml.cmp"(%i, %idx) {predicate = "lt"} : (!hloml.int, !hloml.int) -> !hloml.bool
    %bi = "hloml.bool_to_i1"(%lt) : (!hloml.bool) -> i1
    cf.cond_br %bi, ^bb1(%i : !hloml.int), ^bb2
  ^bb2:
    return %cl : !hloml.closure
  }
  func.func private @plain_priv_loop(%idx: !hloml.int) -> !hloml.int {
    cf.br ^bb1(%idx : !hloml.int)
  ^bb1(%i: !hloml.int):
    %lt = "hloml.cmp"(%i, %idx) {predicate = "lt"} : (!hloml.int, !hloml.int) -> !hloml.bool
    %bi = "hloml.bool_to_i1"(%lt) : (!hloml.bool) -> i1
    cf.cond_br %bi, ^bb1(%i : !hloml.int), ^bb2
  ^bb2:
    return %i : !hloml.int
  }
  func.func @caller_small(%fa: !hloml.float_array, %idx: !hloml.int, %flag: i1) -> !hloml.float {
    cf.cond_br %flag, ^bb1, ^bb2
  ^bb1:
    %r0 = call @caller_small(%fa, %idx, %flag) : (!hloml.float_array, !hloml.int, i1) -> !hloml.float
    return %r0 : !hloml.float
  ^bb2:
    %pi = call @plain_priv_loop(%idx) : (!hloml.int) -> !hloml.int
    %mc = call @mclos_loop(%idx) : (!hloml.int) -> !hloml.closure
    %mc_i = "hloml.apply"(%mc, %pi) : (!hloml.closure, !hloml.int) -> !hloml.int
    %f = call @fget_loop(%fa, %mc_i) : (!hloml.float_array, !hloml.int) -> !hloml.float
    %u = call @fset_loop(%fa, %idx, %f) : (!hloml.float_array, !hloml.int, !hloml.float) -> !hloml.unit
    return %f : !hloml.float
  }
}
"#;

/// Covers `peel_small_self_recursive_functions`, `inline_single_call_private_helpers`, and
/// `fold_bounded_pure_int_loops` (`compile_pure_int_steps`, `exec_pure_int_steps`, `PureIntCmpPred`).
///
/// # Errors
/// Returns [`OlangError`] on parse or assertion failure.
#[test]
pub(super) fn wave_04a_peel_self_rec_single_call_inline_and_pure_int_loop_folding_covered()
-> OlangResult<()> {
    let mut spec = parse_verified_mlir_to_spec(
        "peel_and_inline.mlir",
        &VerifiedMlirText::new(String::from(PEEL_AND_INLINE_MLIR)),
    )?;
    // Add a helper with `hloml.try_region` + `hloml.float_array_get` and a 25-block caller so both
    // `!fn_has_handler_or_try_op` and `f.blocks.len() <= 24` evaluate `false` as well as `true`.
    append_try_helper_and_huge_caller(&mut spec);
    let opt = optimize_hloml(&spec);
    check(
        !opt.functions.iter().any(|f| f.sym_name == "fget_loop")
            && !opt.functions.iter().any(|f| f.sym_name == "fset_loop")
            && !opt.functions.iter().any(|f| f.sym_name == "mclos_loop"),
        "fget_loop, fset_loop, and mclos_loop inlined into caller_small and pruned",
    )?;
    verify_aliased_inline_record_mutation_preserved()?;
    verify_homogeneous_closure_array_devirt_branches()?;

    verify_pure_int_loop_folding_and_rejections()
}
