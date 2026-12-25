// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Floatarray/stack lowering, bounds-check & GC-leaf CFG passes, and in-memory builder fast paths.

use super::llvm_tail_and_statepoints::check;
use melior::ir::operation::OperationLike as _;
use olang_error::OlangResult;
use olang_lower_oml::GcRootLoweringMode;
use olang_lower_oml::hloml_to_oml::convert_hloml_to_oml;
use olang_lower_oml::mlir_parser::parse_verified_mlir_to_spec;
use olang_lower_oml::oml_to_llvm::convert_oml_to_llvm_text_with_mode;
use olang_mlir::MeliorBackend;
use olang_mlir::MlirEngine;
use olang_mlir::Unregistered;
use olang_mlir::VerifiedMlirText;
use olang_mlir::builder::BlockId;
use olang_mlir::builder::BlockSpec;
use olang_mlir::builder::BuiltinScalarType;
use olang_mlir::builder::FunctionSpec;
use olang_mlir::builder::HlomlType;
use olang_mlir::builder::MlirAttr;
use olang_mlir::builder::MlirModuleSpec;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::OmlType;
use olang_mlir::builder::OpKind;
use olang_mlir::builder::SsaVal;
use olang_mlir::builder::SymbolVisibility;

/// HLOML fixture covering static `floatarray` ops, `stack_construct_tuple`/`adt`, and `ImmediateScalar` `hloml.cmp`.
pub(super) const WAVE_02A_HLOML_IR: &str = r#"
module {
  func.func @leaf_unboxed_float_and_imm_cmp(%arr: !hloml.float_array, %idx: !hloml.int, %va: !hloml.val, %vb: !hloml.val) -> !hloml.int {
    %c0_raw = arith.constant 0 : i64
    %c2_raw = arith.constant 2 : i64
    %f_raw = arith.constant 1.5 : f64
    %c0 = "hloml.const_int"(%c0_raw) : (i64) -> !hloml.int
    %tag2 = "hloml.const_int"(%c2_raw) : (i64) -> !hloml.int
    %fc = "hloml.const_float"(%f_raw) : (f64) -> !hloml.float
    %fneg = "hloml.float_neg"(%fc) : (!hloml.float) -> !hloml.float
    %fg = "hloml.float_array_get"(%arr, %idx) {bounds_mode = "explicit_unsafe"} : (!hloml.float_array, !hloml.int) -> !hloml.float
    %fprod = "hloml.float_mul"(%fg, %fneg) : (!hloml.float, !hloml.float) -> !hloml.float
    %fdiv = "hloml.float_div"(%fprod, %fc) : (!hloml.float, !hloml.float) -> !hloml.float
    %u1 = "hloml.float_array_set"(%arr, %idx, %fdiv) {bounds_mode = "provably_in_bounds"} : (!hloml.float_array, !hloml.int, !hloml.float) -> !hloml.unit
    %fg_def = "hloml.float_array_get"(%arr, %idx) : (!hloml.float_array, !hloml.int) -> !hloml.float
    %u2 = "hloml.float_array_set"(%arr, %idx, %fg_def) : (!hloml.float_array, !hloml.int, !hloml.float) -> !hloml.unit
    %tup = "hloml.stack_construct_tuple"(%idx, %c0) : (!hloml.int, !hloml.int) -> !hloml.tuple
    %adt0 = "hloml.stack_construct_adt"(%c0) : (!hloml.int) -> !hloml.adt
    %adt1 = "hloml.stack_construct_adt"(%tag2, %idx) : (!hloml.int, !hloml.int) -> !hloml.adt
    %eq_b = "hloml.cmp"(%va, %vb) {predicate = "eq", eq_hint = "immediate_scalar"} : (!hloml.val, !hloml.val) -> !hloml.bool
    %ne_b = "hloml.cmp"(%va, %vb) {predicate = "ne", eq_hint = "immediate_scalar"} : (!hloml.val, !hloml.val) -> !hloml.bool
    %lt_b = "hloml.cmp"(%idx, %c0) {predicate = "lt"} : (!hloml.int, !hloml.int) -> !hloml.bool
    %le_b = "hloml.cmp"(%idx, %c0) {predicate = "le"} : (!hloml.int, !hloml.int) -> !hloml.bool
    %gt_b = "hloml.cmp"(%idx, %c0) {predicate = "gt"} : (!hloml.int, !hloml.int) -> !hloml.bool
    %ge_b = "hloml.cmp"(%idx, %c0) {predicate = "ge"} : (!hloml.int, !hloml.int) -> !hloml.bool
    %c_i1 = "hloml.switch_int"(%eq_b) {cases = array<i64: 0, 1>} : (!hloml.bool) -> i1
    cf.cond_br %c_i1, ^t, ^f
  ^t:
    %len = "hloml.float_array_len"(%arr) : (!hloml.float_array) -> !hloml.int
    return %len : !hloml.int
  ^f:
    return %idx : !hloml.int
  }

  func.func @alloc_and_boxed_float(%cnt: !hloml.int, %init: !hloml.float) -> !hloml.float {
    %a = "hloml.float_array_alloc"(%cnt, %init) : (!hloml.int, !hloml.float) -> !hloml.float_array
    %lit = "hloml.construct_float_array"(%init) : (!hloml.float) -> !hloml.float_array
    %g = "hloml.float_array_get"(%a, %cnt) {bounds_mode = "checked"} : (!hloml.float_array, !hloml.int) -> !hloml.float
    return %g : !hloml.float
  }
}
"#;

/// Covers `hloml -> oml` static `floatarray` ops, `stack_construct_tuple`/`adt`, `ImmediateScalar`
/// `hloml.cmp`, unboxed float/bool consumer classification, and empty-operand/result edge cases.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on failure.
#[test]
pub(super) fn wave_02a_hloml_to_oml_floatarray_stack_and_eq_hint_covered() -> OlangResult<()> {
    let mut be = MeliorBackend::new();
    let engine = MlirEngine::<Unregistered>::new(&mut be).register_olang_dialects()?;
    let spec = parse_verified_mlir_to_spec(
        "w02a_hloml.mlir",
        &VerifiedMlirText::new(WAVE_02A_HLOML_IR.to_owned()),
    )?;
    let oml = convert_hloml_to_oml(&spec)?;
    let _verified_oml = engine.build_and_verify_module("w02a_oml.mlir", &oml)?;

    let synthetic = MlirModuleSpec {
        functions: vec![FunctionSpec {
            debug: olang_mlir::builder::FunctionDebugInfo::empty(),
            sym_name: String::from("synth_empty_float_and_cmp"),
            visibility: SymbolVisibility::Public,
            arg_types: vec![MlirType::Hloml(HlomlType::Int)],
            ret_types: vec![MlirType::Hloml(HlomlType::Int)],
            blocks: vec![BlockSpec {
                args: vec![SsaVal {
                    id: 0,
                    ty: MlirType::Hloml(HlomlType::Int),
                }],
                ops: vec![
                    OpKind::Generic {
                        op_name: String::from("hloml.float_array_alloc"),
                        operands: Vec::new(),
                        results: Vec::new(),
                        attrs: Vec::new(),
                    },
                    OpKind::Generic {
                        op_name: String::from("hloml.float_neg"),
                        operands: Vec::new(),
                        results: Vec::new(),
                        attrs: Vec::new(),
                    },
                    OpKind::Generic {
                        op_name: String::from("hloml.cmp"),
                        operands: vec![
                            SsaVal {
                                id: 0,
                                ty: MlirType::Hloml(HlomlType::Int),
                            },
                            SsaVal {
                                id: 0,
                                ty: MlirType::Hloml(HlomlType::Int),
                            },
                        ],
                        results: Vec::new(),
                        attrs: vec![(String::from("eq_hint"), MlirAttr::I64(0))],
                    },
                    OpKind::Generic {
                        op_name: String::from("hloml.switch_tag"),
                        operands: vec![SsaVal {
                            id: 0,
                            ty: MlirType::Hloml(HlomlType::Int),
                        }],
                        results: vec![SsaVal {
                            id: 1,
                            ty: MlirType::Builtin(BuiltinScalarType::I1),
                        }],
                        attrs: Vec::new(),
                    },
                    OpKind::FuncReturn {
                        operands: vec![SsaVal {
                            id: 0,
                            ty: MlirType::Hloml(HlomlType::Int),
                        }],
                    },
                ],
            }],
            num_ssa_vals: 2,
        }],
    };
    let synth_oml = convert_hloml_to_oml(&synthetic)?;
    check(
        synth_oml.functions.len() == 1,
        "synthetic empty float/cmp lowers",
    )
}

/// OML fixture covering `compute_gc_leaf_set`, `prune_leaf_safepoints`, and `elide_provable_float_array_bounds`.
pub(super) const WAVE_02A_OML_PASSES_IR: &str = r#"
module {
  func.func private @ext_unknown(%ds: !oml.domain_state) -> !oml.value

  func.func @mut_leaf_a(%ds: !oml.domain_state, %x: !oml.value) -> !oml.value {
    "oml.poll_safepoint"(%ds) : (!oml.domain_state) -> ()
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c247 = arith.constant 247 : i64
    %hdr = "oml.make_header"(%c1, %c247) : (i64, i64) -> !oml.header
    %sym = "builtin.unrealized_conversion_cast"(%c0) {sym_name = "mut_leaf_b"} : (i64) -> !oml.c_ptr
    %scl = "oml.alloc_closure"(%ds, %hdr, %sym, %c1) : (!oml.domain_state, !oml.header, !oml.c_ptr, i64) -> !oml.value
    %r = "oml.direct_call"(%ds, %x) {callee = @mut_leaf_b} : (!oml.domain_state, !oml.value) -> !oml.value
    %u = "oml.untag_int"(%r) : (!oml.value) -> i64
    %t = "oml.tag_int"(%u) : (i64) -> !oml.value
    return %t : !oml.value
  }

  func.func @mut_leaf_b(%ds: !oml.domain_state, %x: !oml.value) -> !oml.value {
    "oml.poll_safepoint"(%ds) : (!oml.domain_state) -> ()
    %r = func.call @mut_leaf_a(%ds, %x) : (!oml.domain_state, !oml.value) -> !oml.value
    %u = "oml.untag_int"(%r) : (!oml.value) -> i64
    %t = "oml.tag_int"(%u) : (i64) -> !oml.value
    return %t : !oml.value
  }

  func.func @calls_ext(%ds: !oml.domain_state) -> !oml.value {
    "oml.poll_safepoint"(%ds) : (!oml.domain_state) -> ()
    %r = func.call @ext_unknown(%ds) : (!oml.domain_state) -> !oml.value
    %u = "oml.untag_int"(%r) : (!oml.value) -> i64
    %t = "oml.tag_int"(%u) : (i64) -> !oml.value
    return %t : !oml.value
  }

  func.func @tail_spin_fc(%ds: !oml.domain_state) -> !oml.value {
    "oml.poll_safepoint"(%ds) : (!oml.domain_state) -> ()
    %r = func.call @tail_spin_fc(%ds) : (!oml.domain_state) -> !oml.value
    return %r : !oml.value
  }

  func.func @tail_spin_dc(%ds: !oml.domain_state) -> !oml.value {
    "oml.poll_safepoint"(%ds) : (!oml.domain_state) -> ()
    %r = "oml.direct_call"(%ds) {callee = @tail_spin_dc} : (!oml.domain_state) -> !oml.value
    return %r : !oml.value
  }

  func.func @nontail_fc_ret_other(%ds: !oml.domain_state, %x: !oml.value) -> !oml.value {
    "oml.poll_safepoint"(%ds) : (!oml.domain_state) -> ()
    %ignored = func.call @mut_leaf_a(%ds, %x) : (!oml.domain_state, !oml.value) -> !oml.value
    return %x : !oml.value
  }

  func.func @nontail_dc_ret_other(%ds: !oml.domain_state, %x: !oml.value) -> !oml.value {
    "oml.poll_safepoint"(%ds) : (!oml.domain_state) -> ()
    %ignored = "oml.direct_call"(%ds, %x) {callee = @mut_leaf_a} : (!oml.domain_state, !oml.value) -> !oml.value
    return %x : !oml.value
  }

  func.func @bounds_rich(%ds: !oml.domain_state, %n: i64, %dyn_arr: !oml.value, %f: f64) -> f64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c10 = arith.constant 10 : i64
    %cm1 = arith.constant -1 : i64
    %sh = llvm.shl %c1, %c2 : i64
    %an = llvm.and %sh, %c4 : i64
    %as_v = llvm.ashr %an, %c0 : i64
    %a_const = "oml.alloc_double_array"(%ds, %as_v) : (!oml.domain_state, i64) -> !oml.value
    %a_neg = "oml.alloc_double_array"(%ds, %cm1) : (!oml.domain_state, i64) -> !oml.value
    %a_sym1 = "oml.alloc_double_array"(%ds, %n) : (!oml.domain_state, i64) -> !oml.value
    %a_sym2 = "oml.alloc_double_array"(%ds, %n) : (!oml.domain_state, i64) -> !oml.value

    %g_ok = "oml.float_array_get"(%a_const, %c0) {bounds_mode = "checked"} : (!oml.value, i64) -> f64
    %g_neg = "oml.float_array_get"(%a_const, %cm1) {bounds_mode = "checked"} : (!oml.value, i64) -> f64
    %g_oob = "oml.float_array_get"(%a_const, %c4) {bounds_mode = "checked"} : (!oml.value, i64) -> f64
    %g_uns = "oml.float_array_get"(%a_const, %c0) {bounds_mode = "explicit_unsafe"} : (!oml.value, i64) -> f64

    %wo_dyn = "oml.header_wosize"(%dyn_arr) : (!oml.value) -> i64
    %wo_dyn_v = "builtin.unrealized_conversion_cast"(%wo_dyn) : (i64) -> !oml.value
    %u_wo_ignored = "oml.untag_int"(%wo_dyn_v) : (!oml.value) -> i64
    %or_wo_ignored = llvm.or %wo_dyn, %c1 : i64
    %lim_dyn = llvm.sub %wo_dyn, %c1 : i64
    cf.br ^u_hdr(%c0, %a_sym2 : i64, !oml.value)

  ^u_hdr(%ui: i64, %inv_arr: !oml.value):
    %u_cond = llvm.icmp "sle" %ui, %lim_dyn : i64
    cf.cond_br %u_cond, ^u_body, ^bad_u_pre

  ^u_body:
    %ug1 = "oml.float_array_get"(%dyn_arr, %ui) {bounds_mode = "checked"} : (!oml.value, i64) -> f64
    %ug_diff_arr = "oml.float_array_get"(%a_const, %ui) {bounds_mode = "checked"} : (!oml.value, i64) -> f64
    %unext = llvm.add %ui, %c1 : i64
    cf.br ^u_hdr(%unext, %inv_arr : i64, !oml.value)

  ^bad_u_pre:
    cf.br ^bad_u_hdr(%c0 : i64)

  ^bad_u_hdr(%bi: i64):
    %bc_eq = llvm.icmp "sle" %bi, %wo_dyn : i64
    cf.cond_br %bc_eq, ^bad_u_body, ^bad_c_pre

  ^bad_u_body:
    %bg1 = "oml.float_array_get"(%dyn_arr, %bi) {bounds_mode = "checked"} : (!oml.value, i64) -> f64
    %bg_diff_cnt = "oml.float_array_get"(%a_sym1, %bi) {bounds_mode = "checked"} : (!oml.value, i64) -> f64
    %bnext = llvm.add %bi, %c1 : i64
    cf.br ^bad_u_hdr(%bnext : i64)

  ^bad_c_pre:
    cf.br ^bad_neg_hdr(%c0 : i64)

  ^bad_neg_hdr(%ni: i64):
    %nc = llvm.icmp "slt" %ni, %c0 : i64
    cf.cond_br %nc, ^bad_neg_body, ^bad_hi_pre

  ^bad_neg_body:
    %ng = "oml.float_array_get"(%a_const, %ni) {bounds_mode = "checked"} : (!oml.value, i64) -> f64
    %nnext = llvm.add %ni, %c1 : i64
    cf.br ^bad_neg_hdr(%nnext : i64)

  ^bad_hi_pre:
    cf.br ^bad_hi_hdr(%c0 : i64)

  ^bad_hi_hdr(%hi_iv: i64):
    %hc = llvm.icmp "slt" %hi_iv, %c10 : i64
    cf.cond_br %hc, ^bad_hi_body, ^t_pre

  ^bad_hi_body:
    %hg = "oml.float_array_get"(%a_const, %hi_iv) {bounds_mode = "checked"} : (!oml.value, i64) -> f64
    %hg_sym = "oml.float_array_get"(%a_sym1, %hi_iv) {bounds_mode = "checked"} : (!oml.value, i64) -> f64
    %hnext = llvm.add %hi_iv, %c1 : i64
    cf.br ^bad_hi_hdr(%hnext : i64)

  ^t_pre:
    %t0 = "oml.tag_int"(%c0) : (i64) -> !oml.value
    %t1 = "oml.tag_int"(%c1) : (i64) -> !oml.value
    %wo_s1 = "oml.header_wosize"(%a_sym1) : (!oml.value) -> i64
    %t_len = "oml.tag_int"(%wo_s1) : (i64) -> !oml.value
    %t_len_i = "builtin.unrealized_conversion_cast"(%t_len) : (!oml.value) -> i64
    %t_m3 = llvm.sub %t_len_i, %c3 : i64
    %t_m3_v = "builtin.unrealized_conversion_cast"(%t_m3) : (i64) -> !oml.value
    %u_even_ignored = "oml.untag_int"(%t_m3_v) : (!oml.value) -> i64
    %or_even_ignored = llvm.or %t_m3, %c1 : i64
    %t_lim = llvm.add %t_m3, %c1 : i64
    %t_lim_or = llvm.or %t_lim, %c1 : i64
    %u_lim_back = "oml.untag_int"(%t_len) : (!oml.value) -> i64
    %pre_sel = llvm.icmp "eq" %n, %c0 : i64
    cf.cond_br %pre_sel, ^t_hdr(%t0 : !oml.value), ^t_hdr(%t1 : !oml.value)

  ^t_hdr(%ti: !oml.value):
    %ti_i = "builtin.unrealized_conversion_cast"(%ti) : (!oml.value) -> i64
    %ti_or = llvm.or %ti_i, %c1 : i64
    %t_cond = llvm.icmp "sle" %ti_or, %t_lim_or : i64
    cf.cond_br %t_cond, ^t_body_a, ^slt_pre

  ^t_body_a:
    %is_z = llvm.icmp "eq" %ti_or, %c1 : i64
    cf.cond_br %is_z, ^t_body_b, ^t_body_c

  ^t_body_b:
    cf.br ^t_body_join

  ^t_body_c:
    cf.br ^t_body_join

  ^t_body_join:
    %ti_v = "builtin.unrealized_conversion_cast"(%ti_or) : (i64) -> !oml.value
    %idx_u = "oml.untag_int"(%ti_v) : (!oml.value) -> i64
    %diff_cnt_g = "oml.float_array_get"(%a_const, %idx_u) {bounds_mode = "checked"} : (!oml.value, i64) -> f64
    "oml.float_array_set"(%inv_arr, %idx_u, %f) {bounds_mode = "checked"} : (!oml.value, i64, f64) -> ()
    %tn1 = llvm.add %ti_or, %c2 : i64
    %tn_v = "builtin.unrealized_conversion_cast"(%tn1) : (i64) -> !oml.value
    cf.br ^t_hdr(%tn_v : !oml.value)

  ^slt_pre:
    %tc4 = "oml.tag_int"(%c4) : (i64) -> !oml.value
    %tc4_i = "builtin.unrealized_conversion_cast"(%tc4) : (!oml.value) -> i64
    cf.br ^slt_hdr(%t0 : !oml.value)

  ^slt_hdr(%si: !oml.value):
    %si_i = "builtin.unrealized_conversion_cast"(%si) : (!oml.value) -> i64
    %sc = llvm.icmp "slt" %si_i, %tc4_i : i64
    cf.cond_br %sc, ^slt_body, ^bad_tag_pre

  ^slt_body:
    %su = "oml.untag_int"(%si) : (!oml.value) -> i64
    %sg = "oml.float_array_get"(%a_const, %su) {bounds_mode = "checked"} : (!oml.value, i64) -> f64
    %sn = llvm.add %si_i, %c2 : i64
    %sn_v = "builtin.unrealized_conversion_cast"(%sn) : (i64) -> !oml.value
    cf.br ^slt_hdr(%sn_v : !oml.value)

  ^bad_tag_pre:
    cf.br ^bad_tag_c_hdr(%t0 : !oml.value)

  ^bad_tag_c_hdr(%bti: !oml.value):
    %bti_i = "builtin.unrealized_conversion_cast"(%bti) : (!oml.value) -> i64
    %btc = llvm.icmp "slt" %bti_i, %c4 : i64
    cf.cond_br %btc, ^bad_tag_c_body, ^bad_tag_s_pre

  ^bad_tag_c_body:
    %btn = llvm.add %bti_i, %c2 : i64
    %btn_v = "builtin.unrealized_conversion_cast"(%btn) : (i64) -> !oml.value
    cf.br ^bad_tag_c_hdr(%btn_v : !oml.value)

  ^bad_tag_s_pre:
    cf.br ^bad_tag_s_hdr(%t0 : !oml.value)

  ^bad_tag_s_hdr(%bsi: !oml.value):
    %bsi_i = "builtin.unrealized_conversion_cast"(%bsi) : (!oml.value) -> i64
    %bsc = llvm.icmp "slt" %bsi_i, %t_m3 : i64
    cf.cond_br %bsc, ^bad_tag_s_body, ^done

  ^bad_tag_s_body:
    %bsn = llvm.add %bsi_i, %c2 : i64
    %bsn_v = "builtin.unrealized_conversion_cast"(%bsn) : (i64) -> !oml.value
    cf.br ^bad_tag_s_hdr(%bsn_v : !oml.value)

  ^done:
    return %g_ok : f64
  }
}
"#;

/// Covers `compute_gc_leaf_set`, `prune_leaf_safepoints`, and `elide_provable_float_array_bounds`
/// over [`WAVE_02A_OML_PASSES_IR`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on failure.
#[test]
pub(super) fn wave_02a_oml_passes_bounds_and_gc_leaf_mlir_covered() -> OlangResult<()> {
    use olang_lower_oml::{compute_gc_leaf_set, oml_passes::optimize_oml};

    let spec = parse_verified_mlir_to_spec(
        "w02a_oml_passes.mlir",
        &VerifiedMlirText::new(WAVE_02A_OML_PASSES_IR.to_owned()),
    )?;
    let opt = optimize_oml(&spec);
    let leaves = compute_gc_leaf_set(&opt);
    check(
        leaves.contains("mut_leaf_a")
            && leaves.contains("mut_leaf_b")
            && !leaves.contains("ext_unknown")
            && !leaves.contains("calls_ext")
            && !leaves.contains("tail_spin_fc")
            && !leaves.contains("tail_spin_dc")
            && !leaves.contains("bounds_rich"),
        "compute_gc_leaf_set classifies mutual recursion SCC vs external/tail/alloc fns",
    )
}

/// Constructs a 1-arg `llvm.add` + `llvm.icmp "slt"` + `cf.cond_br` header [`BlockSpec`].
///
/// # Arguments
/// * `ids` - `(iv_id, add_lhs_id, step_ssa_id, add_res_id, cmp_res_id)`.
/// * `true_edge` - `(true_dest_raw, true_args)`.
/// * `false_edge` - `(false_dest_raw, false_args)`.
///
/// # Returns
/// Constructed [`BlockSpec`].
pub(super) fn make_slt_hdr_block(
    ids: (u32, u32, u32, u32, u32),
    true_edge: (u32, Vec<SsaVal>),
    false_edge: (u32, Vec<SsaVal>),
) -> BlockSpec {
    let i64_t = MlirType::Builtin(BuiltinScalarType::I64);
    let i1_t = MlirType::Builtin(BuiltinScalarType::I1);
    let v = |id: u32, ty: MlirType| SsaVal { id, ty };
    let (iv_id, add_lhs_id, step_id, add_id, cmp_id) = ids;
    BlockSpec {
        args: vec![v(iv_id, i64_t)],
        ops: vec![
            OpKind::Generic {
                op_name: String::from("llvm.add"),
                operands: vec![v(add_lhs_id, i64_t), v(step_id, i64_t)],
                results: vec![v(add_id, i64_t)],
                attrs: Vec::new(),
            },
            OpKind::Generic {
                op_name: String::from("llvm.icmp"),
                operands: vec![v(iv_id, i64_t), v(3, i64_t)],
                results: vec![v(cmp_id, i1_t)],
                attrs: vec![(String::from("predicate"), MlirAttr::I64(2))],
            },
            OpKind::CfCondBr {
                cond: v(cmp_id, i1_t),
                true_dest: BlockId::new(true_edge.0),
                true_args: true_edge.1,
                false_dest: BlockId::new(false_edge.0),
                false_args: false_edge.1,
            },
        ],
    }
}

/// Builds non-canonical loop header blocks `1..=5` for [`wave_02a_oml_passes_edge_bounds_cfg_covered`].
///
/// # Returns
/// Vector of [`BlockSpec`]s exercising negative init, self-hdr, equal-dest, and negative-step headers.
pub(super) fn build_non_canonical_loop_blocks_part_a() -> Vec<BlockSpec> {
    let i64_t = MlirType::Builtin(BuiltinScalarType::I64);
    let i1_t = MlirType::Builtin(BuiltinScalarType::I1);
    let v = |id: u32, ty: MlirType| SsaVal { id, ty };
    vec![
        make_slt_hdr_block(
            (10, 10, 3, 11, 12),
            (1, vec![v(11, i64_t)]),
            (2, vec![v(5, i64_t)]),
        ),
        make_slt_hdr_block(
            (13, 13, 3, 14, 15),
            (2, vec![v(14, i64_t)]),
            (3, vec![v(5, i64_t)]),
        ),
        make_slt_hdr_block((16, 16, 3, 17, 18), (4, Vec::new()), (4, Vec::new())),
        BlockSpec {
            args: Vec::new(),
            ops: vec![OpKind::CfCondBr {
                cond: v(2, i1_t),
                true_dest: BlockId::new(5),
                true_args: vec![v(5, i64_t)],
                false_dest: BlockId::new(3),
                false_args: vec![v(17, i64_t)],
            }],
        },
        make_slt_hdr_block(
            (19, 19, 4, 20, 21),
            (5, vec![v(20, i64_t)]),
            (6, vec![v(5, i64_t)]),
        ),
    ]
}

/// Builds non-canonical loop header blocks `6..=15` for [`wave_02a_oml_passes_edge_bounds_cfg_covered`].
///
/// # Returns
/// Vector of [`BlockSpec`]s exercising body escapes (`cur < hdr_id`, `cur == false_dest`, out-of-range block) and 2-cycle params.
pub(super) fn build_non_canonical_loop_blocks_part_b() -> Vec<BlockSpec> {
    let i64_t = MlirType::Builtin(BuiltinScalarType::I64);
    let i1_t = MlirType::Builtin(BuiltinScalarType::I1);
    let f64_t = MlirType::Builtin(BuiltinScalarType::F64);
    let v = |id: u32, ty: MlirType| SsaVal { id, ty };
    vec![
        make_slt_hdr_block((22, 22, 3, 23, 24), (7, Vec::new()), (8, vec![v(5, i64_t)])),
        BlockSpec {
            args: Vec::new(),
            ops: vec![OpKind::CfCondBr {
                cond: v(2, i1_t),
                true_dest: BlockId::new(0),
                true_args: Vec::new(),
                false_dest: BlockId::new(6),
                false_args: vec![v(23, i64_t)],
            }],
        },
        make_slt_hdr_block(
            (25, 25, 3, 26, 27),
            (9, Vec::new()),
            (10, vec![v(5, i64_t)]),
        ),
        BlockSpec {
            args: Vec::new(),
            ops: vec![OpKind::CfCondBr {
                cond: v(2, i1_t),
                true_dest: BlockId::new(10),
                true_args: vec![v(5, i64_t)],
                false_dest: BlockId::new(8),
                false_args: vec![v(26, i64_t)],
            }],
        },
        make_slt_hdr_block(
            (28, 28, 3, 29, 30),
            (11, Vec::new()),
            (14, vec![v(5, i64_t)]),
        ),
        BlockSpec {
            args: Vec::new(),
            ops: vec![OpKind::CfCondBr {
                cond: v(2, i1_t),
                true_dest: BlockId::new(99),
                true_args: Vec::new(),
                false_dest: BlockId::new(10),
                false_args: vec![v(29, i64_t)],
            }],
        },
        BlockSpec {
            args: vec![v(31, i64_t)],
            ops: vec![
                OpKind::Generic {
                    op_name: String::from("llvm.icmp"),
                    operands: vec![v(1, i64_t), v(3, i64_t)],
                    results: vec![v(32, i1_t)],
                    attrs: Vec::new(),
                },
                OpKind::CfBr {
                    dest: BlockId::new(13),
                    args: vec![v(31, i64_t)],
                },
            ],
        },
        BlockSpec {
            args: vec![v(33, i64_t)],
            ops: vec![OpKind::CfCondBr {
                cond: v(2, i1_t),
                true_dest: BlockId::new(12),
                true_args: vec![v(33, i64_t)],
                false_dest: BlockId::new(15),
                false_args: Vec::new(),
            }],
        },
        make_slt_hdr_block(
            (35, 1, 3, 36, 37),
            (14, vec![v(36, i64_t)]),
            (15, Vec::new()),
        ),
        BlockSpec {
            args: Vec::new(),
            ops: vec![OpKind::FuncReturn {
                operands: vec![v(9, f64_t)],
            }],
        },
    ]
}

/// Covers rejected/non-canonical loop headers, cyclic aliases, and missing `bounds_mode` attribute
/// rewrite in `elide_provable_float_array_bounds`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on failure.
#[test]
pub(super) fn wave_02a_oml_passes_edge_bounds_cfg_covered() -> OlangResult<()> {
    use olang_lower_oml::elide_provable_float_array_bounds;

    let i64_t = MlirType::Builtin(BuiltinScalarType::I64);
    let i1_t = MlirType::Builtin(BuiltinScalarType::I1);
    let val_t = MlirType::Oml(OmlType::Value);
    let f64_t = MlirType::Builtin(BuiltinScalarType::F64);
    let v = |id: u32, ty: MlirType| SsaVal { id, ty };
    let mut blocks = vec![BlockSpec {
        args: vec![v(0, val_t), v(1, i64_t), v(2, i1_t)],
        ops: vec![
            OpKind::Generic {
                op_name: String::from("arith.constant"),
                operands: Vec::new(),
                results: vec![v(3, i64_t)],
                attrs: vec![(String::from("value"), MlirAttr::I64(4))],
            },
            OpKind::Generic {
                op_name: String::from("arith.constant"),
                operands: Vec::new(),
                results: vec![v(4, i64_t)],
                attrs: vec![(String::from("value"), MlirAttr::I64(-2))],
            },
            OpKind::Generic {
                op_name: String::from("arith.constant"),
                operands: Vec::new(),
                results: vec![v(5, i64_t)],
                attrs: vec![(String::from("value"), MlirAttr::I64(0))],
            },
            OpKind::Generic {
                op_name: String::from("oml.alloc_double_array"),
                operands: vec![v(0, val_t), v(3, i64_t)],
                results: vec![v(6, val_t)],
                attrs: Vec::new(),
            },
            OpKind::Generic {
                op_name: String::from("builtin.unrealized_conversion_cast"),
                operands: vec![v(8, i64_t)],
                results: vec![v(7, i64_t)],
                attrs: Vec::new(),
            },
            OpKind::Generic {
                op_name: String::from("builtin.unrealized_conversion_cast"),
                operands: vec![v(7, i64_t)],
                results: vec![v(8, i64_t)],
                attrs: Vec::new(),
            },
            OpKind::Generic {
                op_name: String::from("oml.tag_int"),
                operands: vec![v(7, i64_t)],
                results: vec![v(34, val_t)],
                attrs: Vec::new(),
            },
            OpKind::Generic {
                op_name: String::from("oml.float_array_get"),
                operands: vec![v(6, val_t), v(5, i64_t)],
                results: vec![v(9, f64_t)],
                attrs: Vec::new(),
            },
            OpKind::CfCondBr {
                cond: v(2, i1_t),
                true_dest: BlockId::new(1),
                true_args: vec![v(4, i64_t)],
                false_dest: BlockId::new(2),
                false_args: vec![v(5, i64_t)],
            },
        ],
    }];
    blocks.extend(build_non_canonical_loop_blocks_part_a());
    blocks.extend(build_non_canonical_loop_blocks_part_b());
    let mut edge_fn = FunctionSpec {
        debug: olang_mlir::builder::FunctionDebugInfo::empty(),
        sym_name: String::from("edge_bounds"),
        visibility: SymbolVisibility::Public,
        arg_types: vec![val_t, i64_t, i1_t],
        ret_types: vec![f64_t],
        blocks,
        num_ssa_vals: 40,
    };
    elide_provable_float_array_bounds(&mut edge_fn);
    check(
        edge_fn.blocks.first().is_some_and(|b| {
            b.ops.iter().any(|op| {
                matches!(
                    op,
                    OpKind::Generic { op_name, attrs, .. }
                        if op_name == "oml.float_array_get"
                            && attrs.iter().any(|(k, mv)| {
                                k == "bounds_mode"
                                    && mv == &MlirAttr::Str(String::from("provably_in_bounds"))
                            })
                )
            })
        }),
        "missing bounds_mode attr rewritten to provably_in_bounds on constant index",
    )
}

/// OML fixture exercising every direct `LlvmDialectBuilder` instruction and type in `oml_to_llvm.rs`.
pub(super) const WAVE_02A_BUILDER_OML_IR: &str = r#"
module {
  func.func private @ext_decl(%ds: !oml.domain_state, %x: i64) -> i64
  func.func private @unused_ext(%x: i64) -> i64

  func.func @void_leaf(%ds: !oml.domain_state) {
    return
  }

  func.func @tail_to_ext(%ds: !oml.domain_state, %x: i64) -> i64 {
    %r = func.call @ext_decl(%ds, %x) : (!oml.domain_state, i64) -> i64
    return %r : i64
  }

  func.func private @priv_helper(%ds: !oml.domain_state, %v: !oml.value, %b: i1, %n32: i32, %f: f64, %arr: !oml.value) -> !oml.value {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %ci32 = arith.constant 7 : i32
    %cb_t = arith.constant true
    %cb_f = arith.constant false
    %cf = arith.constant 2.5 : f64
    %or_c = llvm.or %c1, %c2 : i64

    %shdr = "oml.make_header"(%c2, %c0) : (i64, i64) -> !oml.header
    %sblk = "oml.alloc_stack_block"(%shdr) : (!oml.header) -> !oml.value
    %sblk2 = "oml.alloc_stack_block"(%shdr) : (!oml.header) -> !oml.value
    "oml.store_init"(%sblk, %c0, %v) : (!oml.value, i64, !oml.value) -> ()
    "oml.store_init"(%sblk2, %c0, %sblk) : (!oml.value, i64, !oml.value) -> ()
    %ti = "oml.tag_int"(%c1) : (i64) -> !oml.value
    %untagged = "oml.untag_int"(%ti) : (!oml.value) -> i64
    "oml.store_init"(%sblk, %c1, %ti) : (!oml.value, i64, !oml.value) -> ()
    %ld_s = "oml.load_field"(%sblk, %c0) : (!oml.value, i64) -> !oml.value
    %st_tag = "oml.header_tag"(%sblk) : (!oml.value) -> i64
    %st_wo = "oml.header_wosize"(%sblk) : (!oml.value) -> i64

    %hp_tag = "oml.header_tag"(%v) : (!oml.value) -> i64
    %hp_wo = "oml.header_wosize"(%v) : (!oml.value) -> i64
    "oml.store_init"(%v, %c0, %ld_s) : (!oml.value, i64, !oml.value) -> ()
    %ld_h = "oml.load_field"(%v, %c0) : (!oml.value, i64) -> !oml.value
    %fg = "oml.float_array_get"(%arr, %c0) {bounds_mode = "provably_in_bounds"} : (!oml.value, i64) -> f64
    %fn1 = llvm.fneg %fg : f64
    %fa = llvm.fadd %fn1, %cf : f64
    %fs = llvm.fsub %fa, %f : f64
    %fm = llvm.fmul %fs, %cf : f64
    %fd = llvm.fdiv %fm, %cf : f64
    "oml.float_array_set"(%arr, %c0, %fd) {bounds_mode = "explicit_unsafe"} : (!oml.value, i64, f64) -> ()

    %a1 = llvm.add %st_tag, %untagged : i64
    %a2 = llvm.sub %a1, %hp_tag : i64
    %a3 = llvm.mul %a2, %or_c : i64
    %a4 = llvm.and %a3, %hp_wo : i64
    %a5 = llvm.or %a4, %c1 : i64
    %a6 = llvm.xor %a5, %c2 : i64
    %a7 = llvm.shl %a6, %c1 : i64
    %a8 = llvm.lshr %a7, %c1 : i64
    %a9 = llvm.ashr %a8, %c1 : i64
    %p0 = llvm.icmp "eq" %a9, %c0 : i64
    %p1 = llvm.icmp "ne" %a9, %c0 : i64
    %p2 = llvm.icmp "slt" %a9, %c0 : i64
    %p3 = llvm.icmp "sle" %a9, %c0 : i64
    %p4 = llvm.icmp "sgt" %a9, %c0 : i64
    %p5 = llvm.icmp "sge" %a9, %c0 : i64
    %p6 = llvm.icmp "ult" %a9, %c0 : i64
    %p7 = llvm.icmp "ule" %a9, %c0 : i64
    %p8 = llvm.icmp "ugt" %a9, %c0 : i64
    %p9 = llvm.icmp "uge" %a9, %c0 : i64
    cf.cond_br %p9, ^bb1(%a9 : i64), ^bb2(%c1 : i64)

  ^bb1(%x1: i64):
    %dc1 = "oml.direct_call"(%ds, %x1) {callee = @ext_direct_callee} : (!oml.domain_state, i64) -> i64
    %dc2 = "oml.direct_call"(%ds, %dc1) {callee = @ext_direct_callee} : (!oml.domain_state, i64) -> i64
    %fc1 = func.call @ext_fc_callee(%ds, %dc2) : (!oml.domain_state, i64) -> i64
    %fc2 = func.call @ext_fc_callee(%ds, %fc1) : (!oml.domain_state, i64) -> i64
    cf.br ^bb3(%fc2 : i64)

  ^bb2(%x2: i64):
    %ec = func.call @ext_decl(%ds, %x2) : (!oml.domain_state, i64) -> i64
    cf.br ^bb3(%ec : i64)

  ^bb3(%m: i64):
    %out = "oml.tag_int"(%m) : (i64) -> !oml.value
    return %out : !oml.value
  }

  func.func @void_caller(%ds: !oml.domain_state, %v: !oml.value, %dyn_hdr: !oml.header) {
    %s_dyn = "oml.alloc_stack_block"(%dyn_hdr) : (!oml.header) -> !oml.value
    %b1 = arith.constant true
    %i32v = arith.constant 3 : i32
    %fv = arith.constant 1.0 : f64
    %r1 = func.call @priv_helper(%ds, %v, %b1, %i32v, %fv, %v) : (!oml.domain_state, !oml.value, i1, i32, f64, !oml.value) -> !oml.value
    %r2 = "oml.direct_call"(%ds, %v, %b1, %i32v, %fv, %v) {callee = @priv_helper} : (!oml.domain_state, !oml.value, i1, i32, f64, !oml.value) -> !oml.value
    func.call @void_leaf(%ds) : (!oml.domain_state) -> ()
    func.call @ext_void_fn(%ds) : (!oml.domain_state) -> ()
    return
  }
}
"#;

/// OML fixture exercising fallback in-memory lowering, dynamic stack predicates, `Checked` float arrays, and self-tail stack suppression.
pub(super) const WAVE_02A_FALLBACK_OML_IR: &str = r#"
module {
  func.func @pure_self_tail(%ds: !oml.domain_state, %x: !oml.value) -> !oml.value {
    %r = "oml.direct_call"(%ds, %x) {callee = @pure_self_tail} : (!oml.domain_state, !oml.value) -> !oml.value
    return %r : !oml.value
  }

  func.func @stack_pred_and_checked(%ds: !oml.domain_state, %arr: !oml.value, %idx: i64, %val: f64, %dyn_hdr: !oml.header, %raw_p: !oml.c_ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %da1 = "oml.alloc_double_array"(%ds, %c2) : (!oml.domain_state, i64) -> !oml.value
    %da2 = "oml.alloc_double_array"(%ds, %c2) : (!oml.domain_state, i64) -> !oml.value
    %da_cast = "builtin.unrealized_conversion_cast"(%da1) : (!oml.value) -> !oml.value
    %g_da = "oml.float_array_get"(%da_cast, %c0) {bounds_mode = "provably_in_bounds"} : (!oml.value, i64) -> f64
    %stk = "oml.alloc_stack_block"(%dyn_hdr) : (!oml.header) -> !oml.value
    %g_stk = "oml.float_array_get"(%stk, %c0) {bounds_mode = "provably_in_bounds"} : (!oml.value, i64) -> f64
    %raw_v = "builtin.unrealized_conversion_cast"(%raw_p) : (!oml.c_ptr) -> !oml.value
    %ht_raw = "oml.header_tag"(%raw_v) : (!oml.value) -> i64
    %im = "oml.is_immediate"(%stk) : (!oml.value) -> i1
    %bl = "oml.is_block"(%stk) : (!oml.value) -> i1
    %g = "oml.float_array_get"(%arr, %idx) : (!oml.value, i64) -> f64
    "oml.float_array_set"(%arr, %idx, %val) : (!oml.value, i64, f64) -> ()
    return %bl : i1
  }

  func.func @self_tail_with_stack(%ds: !oml.domain_state, %x: !oml.value) -> !oml.value {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %h = "oml.make_header"(%c1, %c0) : (i64, i64) -> !oml.header
    %s = "oml.alloc_stack_block"(%h) : (!oml.header) -> !oml.value
    "oml.store_init"(%s, %c0, %x) : (!oml.value, i64, !oml.value) -> ()
    %r = "oml.direct_call"(%ds, %x) {callee = @self_tail_with_stack} : (!oml.domain_state, !oml.value) -> !oml.value
    return %r : !oml.value
  }
}
"#;

/// Covers `convert_oml_to_llvm_in_memory` fast path, `convert_oml_to_llvm_with_builder` fault
/// injection, and text lowering over [`WAVE_02A_BUILDER_OML_IR`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on failure.
#[test]
pub(super) fn wave_02a_in_memory_builder_fast_path_and_fault_covered() -> OlangResult<()> {
    use olang_lower_oml::{convert_oml_to_llvm_in_memory, convert_oml_to_llvm_with_builder};
    use olang_mlir::{PersistentMlirSession, llvm_builder::LlvmBuilderFault};

    let session = PersistentMlirSession::new();
    let bspec = parse_verified_mlir_to_spec(
        "builder_oml.mlir",
        &VerifiedMlirText::new(WAVE_02A_BUILDER_OML_IR.to_owned()),
    )?;
    let in_mem = convert_oml_to_llvm_in_memory(
        "builder_unit",
        &bspec,
        GcRootLoweringMode::StatepointStackmaps,
        &session,
    )?;
    check(
        in_mem.as_operation().verify(),
        "direct LlvmDialectBuilder fast-path module verifies cleanly",
    )?;
    check(
        session.irdl_state() == olang_mlir::IrdlLoadState::Unloaded,
        "PersistentMlirSession keeps IRDL unloaded on direct LlvmDialectBuilder path",
    )?;

    let statepoint_text = convert_oml_to_llvm_text_with_mode(
        "builder_sp",
        &bspec,
        GcRootLoweringMode::StatepointStackmaps,
    )
    .0;
    let shadow_text = convert_oml_to_llvm_text_with_mode(
        "builder_sh",
        &bspec,
        GcRootLoweringMode::ShadowStackFallback,
    )
    .0;
    check(
        statepoint_text.contains("257 : i64") && shadow_text.contains("@ext_void_fn"),
        "dynamic stack block header and void call text lowered",
    )?;

    let mut faulty_b = session.new_llvm_builder()?;
    faulty_b.set_fault(LlvmBuilderFault::FailOpBuild);
    check(
        convert_oml_to_llvm_with_builder(
            "fault_unit",
            &bspec,
            GcRootLoweringMode::StatepointStackmaps,
            &session,
            faulty_b,
        )
        .is_err(),
        "LlvmBuilderFault::FailOpBuild propagates cleanly",
    )
}

/// Covers fallback in-memory lowering across both [`GcRootLoweringMode`] variants.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on failure.
#[test]
pub(super) fn wave_02a_in_memory_fallback_covered() -> OlangResult<()> {
    use olang_lower_oml::convert_oml_to_llvm_in_memory;
    use olang_mlir::PersistentMlirSession;

    let session = PersistentMlirSession::new();
    let fspec = parse_verified_mlir_to_spec(
        "fallback_oml.mlir",
        &VerifiedMlirText::new(WAVE_02A_FALLBACK_OML_IR.to_owned()),
    )?;
    let statepoint_fallback = convert_oml_to_llvm_in_memory(
        "fb_sp",
        &fspec,
        GcRootLoweringMode::StatepointStackmaps,
        &session,
    )?;
    let shadow_fallback = convert_oml_to_llvm_in_memory(
        "fb_sh",
        &fspec,
        GcRootLoweringMode::ShadowStackFallback,
        &session,
    )?;
    check(
        statepoint_fallback.as_operation().verify() && shadow_fallback.as_operation().verify(),
        "fallback in-memory modules verify under both GC modes",
    )
}

/// Covers rare `coerce_builder_val` type conversions and `parse_in_memory_llvm_text` error paths.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on failure.
#[test]
pub(super) fn wave_02a_builder_coercions_and_invalid_parse_covered() -> OlangResult<()> {
    use olang_lower_oml::convert_oml_to_llvm_in_memory;
    use olang_mlir::PersistentMlirSession;

    let session = PersistentMlirSession::new();
    let i1_t = MlirType::Builtin(BuiltinScalarType::I1);
    let i8_t = MlirType::Builtin(BuiltinScalarType::I8);
    let i32_t = MlirType::Builtin(BuiltinScalarType::I32);
    let i64_t = MlirType::Builtin(BuiltinScalarType::I64);
    let f64_t = MlirType::Builtin(BuiltinScalarType::F64);
    let ptr_t = MlirType::Builtin(BuiltinScalarType::LlvmPtr);
    let v = |id: u32, ty: MlirType| SsaVal { id, ty };
    let coerce_spec = MlirModuleSpec {
        functions: vec![FunctionSpec {
            debug: olang_mlir::builder::FunctionDebugInfo::empty(),
            sym_name: String::from("coerce_all"),
            visibility: SymbolVisibility::Public,
            arg_types: vec![i1_t, i8_t, i32_t, f64_t, ptr_t],
            ret_types: vec![i1_t],
            blocks: vec![BlockSpec {
                args: vec![
                    v(0, i1_t),
                    v(1, i8_t),
                    v(2, i32_t),
                    v(3, f64_t),
                    v(4, ptr_t),
                ],
                ops: vec![
                    OpKind::Generic {
                        op_name: String::from("arith.constant"),
                        operands: Vec::new(),
                        results: vec![v(8, i64_t)],
                        attrs: Vec::new(),
                    },
                    OpKind::Generic {
                        op_name: String::from("llvm.add"),
                        operands: vec![v(0, i1_t), v(99, i32_t)],
                        results: vec![v(5, i64_t)],
                        attrs: Vec::new(),
                    },
                    OpKind::Generic {
                        op_name: String::from("llvm.add"),
                        operands: vec![v(3, f64_t), v(2, i32_t)],
                        results: vec![v(6, i64_t)],
                        attrs: Vec::new(),
                    },
                    OpKind::Generic {
                        op_name: String::from("llvm.fneg"),
                        operands: vec![v(5, i64_t)],
                        results: vec![v(7, f64_t)],
                        attrs: Vec::new(),
                    },
                    OpKind::Generic {
                        op_name: String::from("oml.store_init"),
                        operands: vec![v(4, ptr_t), v(5, i64_t), v(6, i64_t)],
                        results: Vec::new(),
                        attrs: Vec::new(),
                    },
                    OpKind::Generic {
                        op_name: String::from("oml.direct_call"),
                        operands: vec![v(8, i64_t)],
                        results: Vec::new(),
                        attrs: Vec::new(),
                    },
                    OpKind::FuncCall {
                        callee: String::from("take_i32"),
                        args: vec![v(5, i32_t)],
                        results: Vec::new(),
                    },
                    OpKind::FuncReturn {
                        operands: vec![v(6, i1_t)],
                    },
                ],
            }],
            num_ssa_vals: 9,
        }],
    };
    let coerced_mod = convert_oml_to_llvm_in_memory(
        "coerce_unit",
        &coerce_spec,
        GcRootLoweringMode::StatepointStackmaps,
        &session,
    )?;
    check(
        coerced_mod.as_operation().verify(),
        "all builder coercions verify",
    )
}
