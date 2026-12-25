// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Hloml->Oml->LLVM edge ops, entry-param witnesses, statepoint coercions, and self-tail loops.

use olang_error::OlangError;
use olang_error::OlangResult;
use olang_lower_oml::GcRootLoweringMode;
use olang_lower_oml::hloml_to_oml::convert_hloml_to_oml;
use olang_lower_oml::mlir_parser::parse_verified_mlir_to_spec;
use olang_lower_oml::oml_passes::ValueRepKind;
use olang_lower_oml::oml_passes::analyze_value_reps;
use olang_lower_oml::oml_passes::sink_tail_returns;
use olang_lower_oml::oml_to_llvm::convert_oml_to_llvm_text;
use olang_lower_oml::oml_to_llvm::convert_oml_to_llvm_text_with_mode;
use olang_lower_oml::oml_to_llvm::convert_oml_to_llvm_verified;
use olang_mlir::MeliorBackend;
use olang_mlir::MlirEngine;
use olang_mlir::Unregistered;
use olang_mlir::VerifiedMlirText;
use olang_mlir::builder::AttrFlag;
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

/// Non-panicking boolean assertion helper.
///
/// # Arguments
/// * `cond` - Expected `true` condition.
/// * `msg` - Diagnostic message on failure.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `cond` is `false`.
pub(super) fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "hloml_oml_llvm_100",
            message: msg.to_owned(),
        })
    }
}

/// HLOML fixture exercising external declarations, pre-threaded domain fns, constant ADTs,
/// 0-operand poly variants, record updates, recursive closure infixes, `reperform`, and `switch_tag`.
pub(super) const HLOML_EDGE_OPS_IR: &str = r#"
module {
  func.func private @ext_with_domain(%ds: !oml.domain_state, %x: i64) -> i64
  func.func private @ext_void(%ds: !oml.domain_state)

  func.func @already_threaded(%ds: !oml.domain_state, %v_any: !hloml.val, %fib_in: !hloml.cont_deep, %loc_in: !hloml.atomic_loc, %rec_in: !hloml.record, %adt_in: !hloml.adt, %eff_in: !hloml.effect) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %i0 = "hloml.const_int"(%c0) : (i64) -> !hloml.int
    %i2 = "hloml.const_int"(%c2) : (i64) -> !hloml.int

    // 0-operand const_bool fallback + sym_name string + 1-op constant ADT + 0-op array + 0-op poly_var:
    %b_def = "hloml.const_bool"() : () -> !hloml.bool
    %s_sym = "hloml.const_string"() {sym_name = "custom_str_sym"} : () -> !hloml.string
    %adt_const = "hloml.construct_adt"(%i0) : (!hloml.int) -> !hloml.adt
    %empty_arr = "hloml.construct_array"() : () -> !hloml.array
    %pv_named = "hloml.poly_var_make"() {tag_name = "Alpha"} : () -> !hloml.poly_var
    %pv_default = "hloml.poly_var_make"() : () -> !hloml.poly_var

    // External atomic_loc fallback + record_with_update with const indices (0, 2, and duplicate 0):
    %loc_v = "hloml.atomic_loc_get"(%loc_in) : (!hloml.atomic_loc) -> !hloml.val
    %upd = "hloml.record_with_update"(%rec_in, %i0, %v_any, %i2, %v_any, %i0, %v_any) : (!hloml.record, !hloml.int, !hloml.val, !hloml.int, !hloml.val, !hloml.int, !hloml.val) -> !hloml.record

    // 2-result make_rec_closures + continue_deep on !hloml.val + box_val on !hloml.cont_deep + reperform:
    %rc0, %rc1 = "hloml.make_rec_closures"() {arities = array<i64: 1, 1>, callees = "already_threaded,already_threaded"} : () -> (!hloml.closure, !hloml.closure)
    %cd = "hloml.continue_deep"(%v_any, %v_any) : (!hloml.val, !hloml.val) -> !hloml.val
    %boxed_fib = "hloml.box_val"(%fib_in) : (!hloml.cont_deep) -> !hloml.val
    %rep = "hloml.reperform"(%fib_in, %eff_in) : (!hloml.cont_deep, !hloml.effect) -> !hloml.val

    // external_call with missing primitive & 0 operands + switch_tag -> i64 + unbox_val -> i64:
    %ext0 = "hloml.external_call"() : () -> !hloml.val
    %sw_i64 = "hloml.switch_tag"(%adt_in) : (!hloml.adt) -> i64
    %unb_i64 = "hloml.unbox_val"(%v_any) : (!hloml.val) -> i64

    // Direct call to pre-threaded functions (value & void):
    %cr = call @ext_with_domain(%ds, %sw_i64) : (!oml.domain_state, i64) -> i64
    call @ext_void(%ds) : (!oml.domain_state) -> ()

    // CfCondBr where true_dest > cur (forward) and false_dest <= cur (backedge):
    %cond_i1 = arith.constant false : i1
    cf.cond_br %cond_i1, ^bb1, ^bb0(%ds, %v_any, %fib_in, %loc_in, %rec_in, %adt_in, %eff_in : !oml.domain_state, !hloml.val, !hloml.cont_deep, !hloml.atomic_loc, !hloml.record, !hloml.adt, !hloml.effect)
  ^bb1:
    return %v_any : !hloml.val
  }
}
"#;

/// Covers all remaining edge paths in `hloml_to_oml`, including `get_val` fallback and `alloc_shr` (`wosize > 256`).
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
pub(super) fn hloml_to_oml_remaining_branches_covered() -> OlangResult<()> {
    let spec = parse_verified_mlir_to_spec(
        "hloml_edges.mlir",
        &VerifiedMlirText::new(HLOML_EDGE_OPS_IR.to_owned()),
    )?;
    let lowered = convert_hloml_to_oml(&spec)?;
    check(lowered.functions.len() == 3, "3 functions lowered")?;

    // Construct a 257-element `hloml.construct_tuple` with an unmapped SSA operand to cover `get_val` fallback + `oml.alloc_shr`:
    let unmapped = SsaVal {
        id: 9999,
        ty: MlirType::Hloml(HlomlType::Val),
    };
    let tup_res = SsaVal {
        id: 1,
        ty: MlirType::Hloml(HlomlType::Tuple),
    };
    let big_fn = FunctionSpec {
        debug: olang_mlir::builder::FunctionDebugInfo::empty(),
        sym_name: String::from("big_tuple"),
        visibility: SymbolVisibility::Public,
        arg_types: Vec::new(),
        ret_types: vec![MlirType::Hloml(HlomlType::Tuple)],
        blocks: vec![BlockSpec {
            args: Vec::new(),
            ops: vec![
                OpKind::Generic {
                    op_name: String::from("hloml.construct_tuple"),
                    operands: vec![unmapped; 257],
                    results: vec![tup_res],
                    attrs: Vec::new(),
                },
                OpKind::FuncReturn {
                    operands: vec![tup_res],
                },
            ],
        }],
        num_ssa_vals: 2,
    };
    let big_oml = convert_hloml_to_oml(&MlirModuleSpec {
        functions: vec![big_fn],
    })?;
    let mut be = MeliorBackend::new();
    let engine = MlirEngine::<Unregistered>::new(&mut be).register_olang_dialects()?;
    let v_llvm = convert_oml_to_llvm_verified("big_tuple", &big_oml, &engine)?;
    check(
        v_llvm.as_str().contains("@olang_rt_alloc_shr"),
        "alloc_shr emitted",
    )?;
    Ok(())
}

/// OML fixture exercising every remaining instruction, cast, trap-tail, void call, and global dedup path in `oml_to_llvm`.
pub(super) const OML_EDGE_OPS_IR: &str = r#"
module {
  func.func private @ext_val(!oml.domain_state, i64) -> i64
  func.func private @ext_void(!oml.domain_state)

  func.func @oml_edges(%ds: !oml.domain_state, %v: !oml.value, %p: !oml.c_ptr, %f: f64, %i32_in: i32, %c_in: i1) -> i64 {
    %ci32 = arith.constant 7 : i32
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64

    // untag_int -> i32, is_immediate -> i64, tag_int(i32), frametable_anchor on immediate:
    %u32 = "oml.untag_int"(%v) : (!oml.value) -> i32
    %im64 = "oml.is_immediate"(%v) : (!oml.value) -> i64
    %t32 = "oml.tag_int"(%i32_in) : (i32) -> !oml.value
    "oml.frametable_anchor"(%t32, %c0) : (!oml.value, i64) -> ()

    // Conversion casts: sym_name -> i64, i64 -> !oml.c_ptr, !oml.c_ptr -> i64, f64 -> i64, i64 -> f64:
    %sym_i64 = "builtin.unrealized_conversion_cast"(%c0) {sym_name = "ext_val"} : (i64) -> i64
    %i_to_p = builtin.unrealized_conversion_cast %c0 : i64 to !oml.c_ptr
    %p_to_i = builtin.unrealized_conversion_cast %p : !oml.c_ptr to i64
    %f_to_i = builtin.unrealized_conversion_cast %f : f64 to i64
    %i_to_f = builtin.unrealized_conversion_cast %c0 : i64 to f64

    // load_field with i32 index (sext), indirect c_call_noalloc on runtime !oml.c_ptr, atomic_cas -> i64:
    %lf32 = "oml.load_field"(%v, %ci32) : (!oml.value, i32) -> !oml.value
    %ind_c = "oml.c_call_noalloc"(%p, %c0) : (!oml.c_ptr, i64) -> i64
    %cas64 = "oml.atomic_cas_seqcst"(%ds, %v, %v, %v) : (!oml.domain_state, !oml.value, !oml.value, !oml.value) -> i64
    %g_def = "oml.const_block_global"() : () -> !oml.value
    %g_dup = "oml.const_block_global"() {sym_name = "ext_val"} : () -> !oml.value
    %itp = "llvm.inttoptr"(%c0) : (i64) -> !oml.c_ptr
    %pti = "llvm.ptrtoint"(%itp) : (!oml.c_ptr) -> i64

    // Call inside active trap depth right before return (tail disabled by trap_depth > 0!):
    call @ext_void(%ds) : (!oml.domain_state) -> ()
    %tok = "oml.push_exn_trap"(%ds) : (!oml.domain_state) -> i64
    cf.cond_br %c_in, ^bb1(%v : !oml.value), ^bb2(%lf32 : !oml.value)
  ^bb1(%b1v: !oml.value):
    %trap_call = call @ext_val(%ds, %pti) : (!oml.domain_state, i64) -> i64
    return %trap_call : i64
  ^bb2(%b2v: !oml.value):
    "oml.pop_exn_trap"(%ds, %tok) : (!oml.domain_state, i64) -> ()
    %non_match = call @ext_val(%ds, %ind_c) : (!oml.domain_state, i64) -> i64
    return %cas64 : i64
  }

  func.func @tail_mismatch_and_direct(%ds: !oml.domain_state, %x: i64, %extra: i64) -> i64 {
    %r = "oml.direct_call"(%ds, %x) : (!oml.domain_state, i64) -> i64
    return %r : i64
  }

  func.func @void_tail(%ds: !oml.domain_state) {
    call @ext_void(%ds) : (!oml.domain_state) -> ()
    return
  }

  func.func @void_before_val_ret(%ds: !oml.domain_state, %v: i64) -> i64 {
    call @ext_void(%ds) : (!oml.domain_state) -> ()
    return %v : i64
  }
}
"#;

/// Covers all remaining paths in `oml_to_llvm`, including `arith.constant` fallback and verified MLIR emission.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
pub(super) fn oml_to_llvm_remaining_branches_covered() -> OlangResult<()> {
    let mut be = MeliorBackend::new();
    let engine = MlirEngine::<Unregistered>::new(&mut be).register_olang_dialects()?;
    let mut spec = parse_verified_mlir_to_spec(
        "oml_edges.mlir",
        &VerifiedMlirText::new(OML_EDGE_OPS_IR.to_owned()),
    )?;
    // Also exercise `arith.constant` fallback with non-scalar attribute + non-tail `direct_call`:
    spec.functions.push(FunctionSpec {
        debug: olang_mlir::builder::FunctionDebugInfo::empty(),
        sym_name: String::from("arith_fallback_and_nontail_direct"),
        visibility: SymbolVisibility::Public,
        arg_types: vec![MlirType::Oml(OmlType::DomainState)],
        ret_types: vec![MlirType::Builtin(BuiltinScalarType::I64)],
        blocks: vec![BlockSpec {
            args: vec![SsaVal {
                id: 0,
                ty: MlirType::Oml(OmlType::DomainState),
            }],
            ops: vec![
                OpKind::Generic {
                    op_name: String::from("arith.constant"),
                    operands: Vec::new(),
                    results: vec![SsaVal {
                        id: 1,
                        ty: MlirType::Builtin(BuiltinScalarType::I64),
                    }],
                    attrs: vec![(String::from("other"), MlirAttr::Flag(AttrFlag::Enabled))],
                },
                OpKind::Generic {
                    op_name: String::from("oml.direct_call"),
                    operands: vec![
                        SsaVal {
                            id: 0,
                            ty: MlirType::Oml(OmlType::DomainState),
                        },
                        SsaVal {
                            id: 1,
                            ty: MlirType::Builtin(BuiltinScalarType::I64),
                        },
                    ],
                    results: vec![SsaVal {
                        id: 2,
                        ty: MlirType::Builtin(BuiltinScalarType::I64),
                    }],
                    attrs: vec![(
                        String::from("callee"),
                        MlirAttr::SymRef(String::from("ext_val")),
                    )],
                },
                OpKind::FuncReturn {
                    operands: vec![SsaVal {
                        id: 1,
                        ty: MlirType::Builtin(BuiltinScalarType::I64),
                    }],
                },
            ],
        }],
        num_ssa_vals: 3,
    });
    let (txt, sites) = convert_oml_to_llvm_text("oml_edges", &spec);
    check(!txt.is_empty() && !sites.is_empty(), "llvm text emitted")?;
    let verified = convert_oml_to_llvm_verified("oml_edges", &spec, &engine)?;
    check(
        verified
            .as_str()
            .contains("llvm.call tail @olang_direct_callee"),
        "mismatched-sig tail call emitted",
    )?;
    Ok(())
}

/// Covers tail-call downgrading from `musttail` to `tail` when caller and callee return types differ.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
pub(super) fn oml_to_llvm_return_mismatch_tail_covered() -> OlangResult<()> {
    let ret_mismatch_spec = MlirModuleSpec {
        functions: vec![FunctionSpec {
            debug: olang_mlir::builder::FunctionDebugInfo::empty(),
            sym_name: String::from("ret_diff_tail"),
            visibility: SymbolVisibility::Public,
            arg_types: vec![MlirType::Oml(OmlType::DomainState)],
            ret_types: vec![MlirType::Builtin(BuiltinScalarType::I32)],
            blocks: vec![BlockSpec {
                args: vec![SsaVal {
                    id: 0,
                    ty: MlirType::Oml(OmlType::DomainState),
                }],
                ops: vec![
                    OpKind::Generic {
                        op_name: String::from("oml.direct_call"),
                        operands: vec![SsaVal {
                            id: 0,
                            ty: MlirType::Oml(OmlType::DomainState),
                        }],
                        results: vec![SsaVal {
                            id: 1,
                            ty: MlirType::Builtin(BuiltinScalarType::I64),
                        }],
                        attrs: Vec::new(),
                    },
                    OpKind::FuncReturn {
                        operands: vec![SsaVal {
                            id: 1,
                            ty: MlirType::Builtin(BuiltinScalarType::I64),
                        }],
                    },
                ],
            }],
            num_ssa_vals: 2,
        }],
    };
    let (txt2, _) = convert_oml_to_llvm_text("ret_diff", &ret_mismatch_spec);
    check(txt2.contains("llvm.call tail"), "ret mismatch tail")?;
    Ok(())
}

/// Covers static `String_tag` global materialization, `%...` / `caml_*` primitive routing, and named `make_exn` / `effect_new`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
pub(super) fn string_literals_stdlib_routing_and_named_exn_covered() -> OlangResult<()> {
    let ir = r#"
module {
  func.func @routed_ops(%x: !hloml.val) -> !hloml.val {
    %s1 = "hloml.const_string"() {value = "hello world!"} : () -> !hloml.string
    %e1 = "hloml.make_exn"(%s1) {exn = "Failure"} : (!hloml.string) -> !hloml.adt
    %f1 = "hloml.effect_new"(%x) {effect = "Ping"} : (!hloml.val) -> !hloml.effect
    %r0 = "hloml.external_call"(%x) {primitive = "%identity"} : (!hloml.val) -> !hloml.val
    %r0b = "hloml.external_call"(%r0) {primitive = "%boolnot"} : (!hloml.val) -> !hloml.val
    %rf0 = "hloml.external_call"(%r0b) {primitive = "%field0"} : (!hloml.val) -> !hloml.val
    %rf1 = "hloml.external_call"(%rf0) {primitive = "%field1"} : (!hloml.val) -> !hloml.val
    %rof = "hloml.external_call"(%rf1, %x) {primitive = "%obj_field"} : (!hloml.val, !hloml.val) -> !hloml.val
    %ros = "hloml.external_call"(%rof, %x, %x) {primitive = "%obj_set_field"} : (!hloml.val, !hloml.val, !hloml.val) -> !hloml.val
    %rsl = "hloml.external_call"(%ros) {primitive = "caml_ml_string_length"} : (!hloml.val) -> !hloml.val
    %rfi = "hloml.external_call"(%rsl, %x) {primitive = "caml_format_int"} : (!hloml.val, !hloml.val) -> !hloml.val
    %rod = "hloml.external_call"(%rfi) {primitive = "caml_ml_open_descriptor_out"} : (!hloml.val) -> !hloml.val
    %rou = "hloml.external_call"(%rod, %rfi, %x, %x) {primitive = "caml_ml_output"} : (!hloml.val, !hloml.val, !hloml.val, !hloml.val) -> !hloml.val
    %roc = "hloml.external_call"(%rod, %rou) {primitive = "caml_ml_output_char"} : (!hloml.val, !hloml.val) -> !hloml.val
    %r1 = "hloml.external_call"(%roc) {primitive = "caml_ml_flush"} : (!hloml.val) -> !hloml.val
    %r2 = "hloml.external_call"(%r1) {primitive = "caml_ba_num_dims"} : (!hloml.val) -> !hloml.val
    %r3 = "hloml.external_call"() {primitive = "caml_runtime_events_start"} : () -> !hloml.val
    %r4 = "hloml.external_call"(%r2, %r3) {primitive = "caml_compare"} : (!hloml.val, !hloml.val) -> !hloml.val
    %r5 = "hloml.external_call"(%r4) {primitive = "olang_user_c_fn"} : (!hloml.val) -> !hloml.val
    return %r5 : !hloml.val
  }
}
"#;
    let spec = parse_verified_mlir_to_spec("routed.mlir", &VerifiedMlirText::new(ir.to_owned()))?;
    let oml = convert_hloml_to_oml(&spec)?;
    let mut backend = MeliorBackend::new();
    let engine = MlirEngine::<Unregistered>::new(&mut backend).register_olang_dialects()?;
    let verified = convert_oml_to_llvm_verified("routed", &oml, &engine)?;
    check(
        verified.as_str().contains("olang_rt_stdlib_prim")
            && verified
                .as_str()
                .contains("llvm.mlir.global internal constant @olang_str_"),
        "routed stdlib prim and static string global emitted",
    )?;

    // Also exercise > 64 simultaneous live GC roots (`slot >= 64` bitmap guard):
    let ds0 = SsaVal {
        id: 0,
        ty: MlirType::Oml(OmlType::DomainState),
    };
    let val_ty = MlirType::Oml(OmlType::Value);
    let mut wide_args = vec![ds0];
    let mut wide_arg_tys = vec![ds0.ty];
    let mut anchor_ops = Vec::new();
    for idx in 1..=66_u32 {
        let v = SsaVal {
            id: idx,
            ty: val_ty,
        };
        wide_args.push(v);
        wide_arg_tys.push(val_ty);
        anchor_ops.push(v);
    }
    let last_v = SsaVal { id: 66, ty: val_ty };
    let wide_spec = MlirModuleSpec {
        functions: vec![FunctionSpec {
            debug: olang_mlir::builder::FunctionDebugInfo::empty(),
            sym_name: String::from("wide_66_roots"),
            visibility: SymbolVisibility::Public,
            arg_types: wide_arg_tys,
            ret_types: vec![val_ty],
            blocks: vec![BlockSpec {
                args: wide_args,
                ops: vec![
                    OpKind::Generic {
                        op_name: String::from("oml.poll_safepoint"),
                        operands: vec![ds0],
                        results: Vec::new(),
                        attrs: Vec::new(),
                    },
                    OpKind::Generic {
                        op_name: String::from("oml.frametable_anchor"),
                        operands: anchor_ops,
                        results: Vec::new(),
                        attrs: Vec::new(),
                    },
                    OpKind::FuncReturn {
                        operands: vec![last_v],
                    },
                ],
            }],
            num_ssa_vals: 67,
        }],
    };
    let (wide_llvm_txt, wide_sites) = convert_oml_to_llvm_text("wide", &wide_spec);
    check(
        wide_sites.first().is_some_and(|s| {
            s.num_frame_slots == 66
                && s.live_root_bitmap.count_ones() == 66
                && s.live_root_bitmap.contains_slot(0)
                && s.live_root_bitmap.contains_slot(64)
                && s.live_root_bitmap.contains_slot(65)
        }) && wide_llvm_txt.contains("tensor<5xi64>"),
        "66 live GC roots allocated without truncation across multi-word ArbitraryRootBitmap",
    )?;
    verify_entry_param_rep_and_statepoint_tail_loops()
}

/// Covers `analyze_value_reps` entry-parameter witness rejections and `StatepointStackmaps`
/// tail-loop prologue/coercion branches in `oml_to_llvm`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn verify_entry_param_rep_and_statepoint_tail_loops() -> OlangResult<()> {
    verify_entry_param_witness_rejections()?;
    verify_statepoint_coercions_and_self_tail_loops()
}

/// Exercises `is_entry_param_unconditionally_int` rejection branches in `oml_passes.rs`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn verify_entry_param_witness_rejections() -> OlangResult<()> {
    let val_ty = MlirType::Oml(OmlType::Value);
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    let i1_ty = MlirType::Builtin(BuiltinScalarType::I1);
    let p0 = SsaVal { id: 0, ty: val_ty };
    let c1 = SsaVal { id: 1, ty: i64_ty };
    let c2 = SsaVal { id: 2, ty: i64_ty };
    let b3 = SsaVal { id: 3, ty: i1_ty };
    let cast_op = |res: Vec<SsaVal>| OpKind::Generic {
        op_name: String::from("builtin.unrealized_conversion_cast"),
        operands: vec![p0],
        results: res,
        attrs: Vec::new(),
    };
    let mk_fn = |name: &str, args: Vec<SsaVal>, ops: Vec<OpKind>| FunctionSpec {
        debug: olang_mlir::builder::FunctionDebugInfo::empty(),
        sym_name: name.to_owned(),
        visibility: SymbolVisibility::Public,
        arg_types: args.iter().map(|a| a.ty).collect(),
        ret_types: vec![i64_ty],
        blocks: if name == "decl" {
            Vec::new()
        } else {
            vec![BlockSpec { args, ops }]
        },
        num_ssa_vals: 5,
    };
    let mk_cbr = |cond: SsaVal, t_args: Vec<SsaVal>, f_args: Vec<SsaVal>| OpKind::CfCondBr {
        cond,
        true_dest: BlockId::new(0),
        true_args: t_args,
        false_dest: BlockId::new(0),
        false_args: f_args,
    };
    let cases = [
        mk_fn("decl", vec![p0], Vec::new()),
        mk_fn(
            "cast_non_i64",
            vec![p0],
            vec![cast_op(vec![SsaVal { id: 1, ty: val_ty }])],
        ),
        mk_fn(
            "even_or_and_icmp",
            vec![p0],
            vec![
                cast_op(vec![c1]),
                OpKind::Generic {
                    op_name: String::from("arith.constant"),
                    operands: Vec::new(),
                    results: vec![c2],
                    attrs: vec![(String::from("value"), MlirAttr::I64(2))],
                },
                OpKind::Generic {
                    op_name: String::from("llvm.or"),
                    operands: vec![c1, c2],
                    results: vec![SsaVal { id: 4, ty: i64_ty }],
                    attrs: Vec::new(),
                },
                OpKind::Generic {
                    op_name: String::from("llvm.icmp"),
                    operands: vec![c1, c2],
                    results: vec![b3],
                    attrs: Vec::new(),
                },
            ],
        ),
        mk_fn("cbr_p", vec![p0], vec![mk_cbr(p0, Vec::new(), Vec::new())]),
        mk_fn(
            "cbr_t",
            vec![p0, b3],
            vec![cast_op(vec![c1]), mk_cbr(b3, vec![c1], Vec::new())],
        ),
        mk_fn(
            "cbr_f",
            vec![p0, b3],
            vec![cast_op(vec![c1]), mk_cbr(b3, Vec::new(), vec![c1])],
        ),
        mk_fn(
            "ret_cast",
            vec![p0],
            vec![cast_op(vec![c1]), OpKind::FuncReturn { operands: vec![c1] }],
        ),
        mk_fn(
            "cast_empty",
            vec![p0],
            vec![
                cast_op(Vec::new()),
                OpKind::FuncReturn { operands: vec![p0] },
            ],
        ),
    ];
    for f in &cases {
        check(
            analyze_value_reps(f).get(&0) != Some(&ValueRepKind::ImmediateInt63),
            "rejected non-unconditional-int entry param",
        )?;
    }
    Ok(())
}

/// Builds the synthetic `MlirModuleSpec` exercising `StatepointStackmaps` coercions and self-tail loops.
///
/// # Returns
/// [`MlirModuleSpec`] with 5 targeted functions.
pub(super) fn build_statepoint_coercion_and_tail_loop_module() -> MlirModuleSpec {
    let ds_ty = MlirType::Oml(OmlType::DomainState);
    let val_ty = MlirType::Oml(OmlType::Value);
    let i32_ty = MlirType::Builtin(BuiltinScalarType::I32);
    let ds = SsaVal { id: 0, ty: ds_ty };
    let v1 = SsaVal { id: 1, ty: val_ty };
    let i2 = SsaVal { id: 2, ty: i32_ty };
    let v3 = SsaVal { id: 3, ty: val_ty };
    let (f_mismatch, f_shadow) =
        build_mismatch_and_shadow_tail_fns((ds, v1, v3), (ds_ty, val_ty, i32_ty));

    let mut fns = vec![
        FunctionSpec {
            debug: olang_mlir::builder::FunctionDebugInfo::empty(),
            sym_name: String::from("zero_arg_loop"),
            visibility: SymbolVisibility::Public,
            arg_types: Vec::new(),
            ret_types: vec![val_ty],
            blocks: vec![BlockSpec {
                args: Vec::new(),
                ops: vec![
                    OpKind::FuncCall {
                        callee: String::from("zero_arg_loop"),
                        args: Vec::new(),
                        results: vec![v1],
                    },
                    OpKind::FuncReturn { operands: vec![v1] },
                ],
            }],
            num_ssa_vals: 2,
        },
        FunctionSpec {
            debug: olang_mlir::builder::FunctionDebugInfo::empty(),
            sym_name: String::from("shadow_scratch_only_loop"),
            visibility: SymbolVisibility::Public,
            arg_types: vec![ds_ty],
            ret_types: vec![val_ty],
            blocks: vec![BlockSpec {
                args: vec![ds],
                ops: vec![
                    OpKind::Generic {
                        op_name: String::from("oml.c_call_gc"),
                        operands: vec![ds, ds],
                        results: vec![v1],
                        attrs: Vec::new(),
                    },
                    OpKind::Generic {
                        op_name: String::from("oml.direct_call"),
                        operands: vec![ds],
                        results: vec![v3],
                        attrs: vec![(
                            String::from("callee"),
                            MlirAttr::SymRef(String::from("shadow_scratch_only_loop")),
                        )],
                    },
                    OpKind::FuncReturn { operands: vec![v3] },
                ],
            }],
            num_ssa_vals: 4,
        },
        build_nods_loop_and_coercions_fn((v1, i2, v3), (val_ty, i32_ty)),
        f_mismatch,
        f_shadow,
    ];
    fns.extend(build_extra_tail_mismatch_fns(
        (ds, v1, v3),
        (ds_ty, val_ty, i32_ty),
    ));
    MlirModuleSpec { functions: fns }
}

/// Builds `nods_loop_and_coercions` exercising non-domain-state self-loops and `i32 <-> !llvm.ptr<1>` coercions.
///
/// # Arguments
/// * `vals` - `(v1, i2, v3)` SSA values.
/// * `tys` - `(val_ty, i32_ty)` MLIR types.
///
/// # Returns
/// Configured [`FunctionSpec`].
pub(super) fn build_nods_loop_and_coercions_fn(
    vals: (SsaVal, SsaVal, SsaVal),
    tys: (MlirType, MlirType),
) -> FunctionSpec {
    let (v1, i2, v3) = vals;
    let (val_ty, i32_ty) = tys;
    let v4 = SsaVal { id: 4, ty: val_ty };
    let r5 = SsaVal { id: 5, ty: i32_ty };
    FunctionSpec {
        debug: olang_mlir::builder::FunctionDebugInfo::empty(),
        sym_name: String::from("nods_loop_and_coercions"),
        visibility: SymbolVisibility::Public,
        arg_types: vec![val_ty, i32_ty],
        ret_types: vec![i32_ty],
        blocks: vec![BlockSpec {
            args: vec![v1, i2],
            ops: vec![
                OpKind::Generic {
                    op_name: String::from("oml.direct_call"),
                    operands: vec![v1],
                    results: vec![v3],
                    attrs: vec![(
                        String::from("callee"),
                        MlirAttr::SymRef(String::from("nods_loop_and_coercions")),
                    )],
                },
                OpKind::Generic {
                    op_name: String::from("oml.store_init"),
                    operands: vec![v1, v3, i2],
                    results: Vec::new(),
                    attrs: Vec::new(),
                },
                OpKind::Generic {
                    op_name: String::from("oml.atomic_store_rel"),
                    operands: vec![v1, v1, i2],
                    results: Vec::new(),
                    attrs: Vec::new(),
                },
                OpKind::FuncCall {
                    callee: String::from("nods_loop_and_coercions"),
                    args: vec![v1],
                    results: vec![v4],
                },
                OpKind::FuncCall {
                    callee: String::from("nods_loop_and_coercions"),
                    args: vec![v1, i2],
                    results: vec![r5],
                },
                OpKind::FuncReturn { operands: vec![r5] },
            ],
        }],
        num_ssa_vals: 6,
    }
}

/// Builds the two helper functions testing `ptr -> i32` tail mismatch and `ShadowStackFallback` loop prologue.
///
/// # Arguments
/// * `vals` - `(ds, v1, v3)` SSA values.
/// * `tys` - `(ds_ty, val_ty, i32_ty)` MLIR types.
///
/// # Returns
/// Pair of [`FunctionSpec`]s.
pub(super) fn build_mismatch_and_shadow_tail_fns(
    vals: (SsaVal, SsaVal, SsaVal),
    tys: (MlirType, MlirType, MlirType),
) -> (FunctionSpec, FunctionSpec) {
    let (ds, v1, v3) = vals;
    let (ds_ty, val_ty, i32_ty) = tys;
    let f_mismatch = FunctionSpec {
        debug: olang_mlir::builder::FunctionDebugInfo::empty(),
        sym_name: String::from("ptr_to_i32_and_mismatch_tail"),
        visibility: SymbolVisibility::Public,
        arg_types: vec![ds_ty, val_ty],
        ret_types: vec![i32_ty],
        blocks: vec![BlockSpec {
            args: vec![ds, v1],
            ops: vec![
                OpKind::Generic {
                    op_name: String::from("oml.direct_call"),
                    operands: vec![ds],
                    results: vec![v3],
                    attrs: vec![(
                        String::from("callee"),
                        MlirAttr::SymRef(String::from("ptr_to_i32_and_mismatch_tail")),
                    )],
                },
                OpKind::FuncReturn { operands: vec![v3] },
            ],
        }],
        num_ssa_vals: 4,
    };
    let f_shadow = FunctionSpec {
        debug: olang_mlir::builder::FunctionDebugInfo::empty(),
        sym_name: String::from("shadow_self_loop"),
        visibility: SymbolVisibility::Public,
        arg_types: vec![ds_ty, val_ty],
        ret_types: vec![val_ty],
        blocks: vec![BlockSpec {
            args: vec![ds, v1],
            ops: vec![
                OpKind::Generic {
                    op_name: String::from("oml.c_call_gc"),
                    operands: vec![ds, ds, v1],
                    results: vec![SsaVal { id: 2, ty: val_ty }],
                    attrs: Vec::new(),
                },
                OpKind::Generic {
                    op_name: String::from("oml.direct_call"),
                    operands: vec![ds, v1],
                    results: vec![v3],
                    attrs: vec![(
                        String::from("callee"),
                        MlirAttr::SymRef(String::from("shadow_self_loop")),
                    )],
                },
                OpKind::FuncReturn { operands: vec![v3] },
            ],
        }],
        num_ssa_vals: 4,
    };
    (f_mismatch, f_shadow)
}

/// Builds helper functions exercising return-type tail mismatches (`oml.direct_call` and `func.call`)
/// plus empty entry-block argument fallback when `DomainArgPresence::Present`.
///
/// # Arguments
/// * `vals` - `(ds, v1, v3)` SSA values.
/// * `tys` - `(ds_ty, val_ty, i32_ty)` MLIR types.
///
/// # Returns
/// Vector of 3 targeted [`FunctionSpec`]s.
pub(super) fn build_extra_tail_mismatch_fns(
    vals: (SsaVal, SsaVal, SsaVal),
    tys: (MlirType, MlirType, MlirType),
) -> Vec<FunctionSpec> {
    let (ds, v1, v3) = vals;
    let (ds_ty, val_ty, i32_ty) = tys;
    let b_cond = SsaVal {
        id: 2,
        ty: MlirType::Builtin(BuiltinScalarType::I1),
    };
    vec![
        FunctionSpec {
            debug: olang_mlir::builder::FunctionDebugInfo::empty(),
            sym_name: String::from("direct_ret_mismatch"),
            visibility: SymbolVisibility::Public,
            arg_types: vec![ds_ty, val_ty],
            ret_types: vec![i32_ty],
            blocks: vec![BlockSpec {
                args: vec![ds, v1],
                ops: vec![
                    OpKind::Generic {
                        op_name: String::from("oml.direct_call"),
                        operands: vec![ds, v1],
                        results: vec![v3],
                        attrs: vec![(
                            String::from("callee"),
                            MlirAttr::SymRef(String::from("direct_ret_mismatch")),
                        )],
                    },
                    OpKind::FuncReturn { operands: vec![v3] },
                ],
            }],
            num_ssa_vals: 4,
        },
        FunctionSpec {
            debug: olang_mlir::builder::FunctionDebugInfo::empty(),
            sym_name: String::from("funccall_tail_mismatches"),
            visibility: SymbolVisibility::Public,
            arg_types: vec![ds_ty, val_ty],
            ret_types: vec![i32_ty],
            blocks: vec![
                BlockSpec {
                    args: vec![ds, v1],
                    ops: vec![
                        OpKind::Generic {
                            op_name: String::from("oml.is_immediate"),
                            operands: vec![v1],
                            results: vec![b_cond],
                            attrs: Vec::new(),
                        },
                        OpKind::CfCondBr {
                            cond: b_cond,
                            true_dest: BlockId::new(1),
                            true_args: Vec::new(),
                            false_dest: BlockId::new(2),
                            false_args: Vec::new(),
                        },
                    ],
                },
                BlockSpec {
                    args: Vec::new(),
                    ops: vec![
                        OpKind::FuncCall {
                            callee: String::from("funccall_tail_mismatches"),
                            args: vec![ds],
                            results: vec![v3],
                        },
                        OpKind::FuncReturn { operands: vec![v3] },
                    ],
                },
                BlockSpec {
                    args: Vec::new(),
                    ops: vec![
                        OpKind::FuncCall {
                            callee: String::from("funccall_tail_mismatches"),
                            args: vec![ds, v1],
                            results: vec![v3],
                        },
                        OpKind::FuncReturn { operands: vec![v3] },
                    ],
                },
            ],
            num_ssa_vals: 4,
        },
        build_empty_b0_args_ds_fn(ds, v1, ds_ty, val_ty),
    ]
}

/// Builds `empty_b0_args_with_ds` covering `DomainArgPresence::Present` with empty `b0.args`.
///
/// # Arguments
/// * `ds` - Domain state [`SsaVal`].
/// * `v1` - Return [`SsaVal`].
/// * `ds_ty` - Domain state [`MlirType`].
/// * `val_ty` - Value [`MlirType`].
///
/// # Returns
/// Configured [`FunctionSpec`].
pub(super) fn build_empty_b0_args_ds_fn(
    ds: SsaVal,
    v1: SsaVal,
    ds_ty: MlirType,
    val_ty: MlirType,
) -> FunctionSpec {
    FunctionSpec {
        debug: olang_mlir::builder::FunctionDebugInfo::empty(),
        sym_name: String::from("empty_b0_args_with_ds"),
        visibility: SymbolVisibility::Public,
        arg_types: vec![ds_ty],
        ret_types: vec![val_ty],
        blocks: vec![BlockSpec {
            args: Vec::new(),
            ops: vec![
                OpKind::FuncCall {
                    callee: String::from("empty_b0_args_with_ds"),
                    args: vec![ds],
                    results: vec![v1],
                },
                OpKind::FuncReturn { operands: vec![v1] },
            ],
        }],
        num_ssa_vals: 2,
    }
}

/// Exercises `StatepointStackmaps` coercions (`i32 <-> !llvm.ptr<1>`, pointer-typed `emit_field_gep`
/// index) and self-tail loop prologue variants.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn verify_statepoint_coercions_and_self_tail_loops() -> OlangResult<()> {
    let mspec = build_statepoint_coercion_and_tail_loop_module();
    let (statepoint_text, _) = convert_oml_to_llvm_text_with_mode(
        "sp_cov",
        &mspec,
        GcRootLoweringMode::StatepointStackmaps,
    );
    let (shadow_text, _) = convert_oml_to_llvm_text_with_mode(
        "sh_cov",
        &mspec,
        GcRootLoweringMode::ShadowStackFallback,
    );
    check(
        statepoint_text.contains("^tail_loop_header")
            && statepoint_text.contains("llvm.trunc")
            && statepoint_text.contains("llvm.zext")
            && shadow_text.contains("^tail_loop_header"),
        "statepoint and shadow self-tail loop headers and coercions emitted",
    )
}

/// Exercises every branch of `step_identity_alias` and `block_forwards_param_to_ret` in `sink_tail_returns`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
pub(super) fn sink_tail_returns_covers_all_identity_alias_branches() -> OlangResult<()> {
    let val_ty = MlirType::Oml(OmlType::Value);
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    let [p, out, other] = [1_u32, 5, 6].map(|id| SsaVal { id, ty: val_ty });
    let [w, c1, odd] = [2_u32, 3, 4].map(|id| SsaVal { id, ty: i64_ty });
    let cast_op = "builtin.unrealized_conversion_cast";
    let gop = |name: &str, ops: Vec<SsaVal>, res: Vec<SsaVal>, attrs: Vec<(String, MlirAttr)>| {
        OpKind::Generic {
            op_name: name.to_owned(),
            operands: ops,
            results: res,
            attrs,
        }
    };
    let k_attr = |v: i64| vec![(String::from("value"), MlirAttr::I64(v))];
    let ret = |v: SsaVal| OpKind::FuncReturn { operands: vec![v] };
    let blk1 = |ops: Vec<OpKind>| BlockSpec { args: vec![p], ops };
    let m = MlirModuleSpec {
        functions: vec![FunctionSpec {
            debug: olang_mlir::builder::FunctionDebugInfo::empty(),
            sym_name: String::from("sink_cov"),
            visibility: SymbolVisibility::Public,
            arg_types: vec![val_ty],
            ret_types: vec![val_ty],
            blocks: vec![
                BlockSpec {
                    args: vec![other],
                    ops: vec![
                        OpKind::FuncCall {
                            callee: String::from("sink_cov"),
                            args: vec![other],
                            results: vec![out],
                        },
                        OpKind::CfBr {
                            dest: BlockId::new(1),
                            args: vec![out],
                        },
                    ],
                },
                blk1(vec![
                    gop(cast_op, vec![p], vec![w], vec![]),
                    gop("arith.constant", vec![], vec![c1], k_attr(1)),
                    gop("llvm.or", vec![w, c1], vec![odd], vec![]),
                    gop(cast_op, vec![odd], vec![out], vec![]),
                    ret(out),
                ]),
                blk1(Vec::new()),
                blk1(vec![
                    gop("arith.constant", vec![], vec![c1], k_attr(2)),
                    ret(p),
                ]),
                blk1(vec![gop(cast_op, vec![other], vec![w], vec![]), ret(p)]),
                blk1(vec![
                    gop("llvm.or", vec![other, other], vec![odd], vec![]),
                    ret(p),
                ]),
                blk1(vec![gop("llvm.or", vec![p, p], vec![odd], vec![]), ret(p)]),
                blk1(vec![gop("oml.tag_int", vec![p], vec![out], vec![]), ret(p)]),
                blk1(vec![
                    OpKind::FuncCall {
                        callee: String::from("sink_cov"),
                        args: vec![p],
                        results: vec![out],
                    },
                    ret(p),
                ]),
            ],
            num_ssa_vals: 8,
        }],
    };
    let sunk = sink_tail_returns(&m);
    check(
        matches!(
            sunk.functions
                .first()
                .and_then(|f| f.blocks.first())
                .and_then(|b| b.ops.last()),
            Some(OpKind::FuncReturn { .. })
        ),
        "sink_tail_returns sinks through immediate tag-witness block",
    )
}

/// Covers `StatepointStackmaps` vs `ShadowStackFallback` branches for `oml.infix_offset`,
/// `oml.lookup_method_cached`, `oml.apply_closure` (`> 4` args), `oml.c_call_gc`, and static vs
/// dynamic `0`-capture `oml.alloc_closure`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
pub(super) fn oml_to_llvm_statepoint_ptr_and_static_closure_branches_covered() -> OlangResult<()> {
    const STATEPOINT_COV_IR: &str = r#"
module {
  func.func @target_code(%ds: !oml.domain_state, %x: !oml.value) -> !oml.value {
    %rec = "oml.direct_call"(%ds, %x) {callee = @target_code} : (!oml.domain_state, !oml.value) -> !oml.value
    return %rec : !oml.value
  }

  func.func @statepoint_all_ptr_paths(%ds: !oml.domain_state, %box_arg: !oml.value, %dyn_code: !oml.c_ptr, %dyn_ar: i64) -> !oml.value {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c247 = arith.constant 247 : i64
    %imm = "oml.tag_int"(%c1) : (i64) -> !oml.value
    %hdr = "oml.make_header"(%c2, %c247) : (i64, i64) -> !oml.header
    %sym_code = "builtin.unrealized_conversion_cast"(%c0) {sym_name = "target_code"} : (i64) -> !oml.c_ptr

    %static_cl = "oml.alloc_closure"(%ds, %hdr, %sym_code, %c1) : (!oml.domain_state, !oml.header, !oml.c_ptr, i64) -> !oml.value
    %dyn_code_cl = "oml.alloc_closure"(%ds, %hdr, %dyn_code, %c1) : (!oml.domain_state, !oml.header, !oml.c_ptr, i64) -> !oml.value
    %dyn_ar_cl = "oml.alloc_closure"(%ds, %hdr, %sym_code, %dyn_ar) : (!oml.domain_state, !oml.header, !oml.c_ptr, i64) -> !oml.value
    %cap_cl = "oml.alloc_closure"(%ds, %hdr, %sym_code, %c1, %box_arg) : (!oml.domain_state, !oml.header, !oml.c_ptr, i64, !oml.value) -> !oml.value

    %inf = "oml.infix_offset"(%cap_cl, %c1) : (!oml.value, i64) -> !oml.value
    %mcl = "oml.lookup_method_cached"(%box_arg, %c1, %c0) : (!oml.value, i64, i64) -> !oml.value
    %app5 = "oml.apply_closure"(%ds, %mcl, %box_arg, %imm, %static_cl, %dyn_code_cl, %dyn_ar_cl) : (!oml.domain_state, !oml.value, !oml.value, !oml.value, !oml.value, !oml.value, !oml.value) -> !oml.value
    %ffi = "oml.c_call_gc"(%ds, %dyn_code, %app5, %imm, %inf) : (!oml.domain_state, !oml.c_ptr, !oml.value, !oml.value, !oml.value) -> !oml.value
    return %ffi : !oml.value
  }
}
"#;
    let mut be = MeliorBackend::new();
    let engine = MlirEngine::<Unregistered>::new(&mut be).register_olang_dialects()?;
    let spec = parse_verified_mlir_to_spec(
        "statepoint_cov.mlir",
        &VerifiedMlirText::new(STATEPOINT_COV_IR.to_owned()),
    )?;
    let shadow = olang_lower_oml::oml_to_llvm::convert_oml_to_llvm_verified_with_mode(
        "sp_shadow",
        &spec,
        GcRootLoweringMode::ShadowStackFallback,
        &engine,
    )?;
    let sp = olang_lower_oml::oml_to_llvm::convert_oml_to_llvm_verified_with_mode(
        "sp_stackmaps",
        &spec,
        GcRootLoweringMode::StatepointStackmaps,
        &engine,
    )?;
    check(
        shadow.as_str().contains("@__olang_static_clos_0")
            && sp.as_str().contains("@__olang_static_clos_0")
            && sp.as_str().contains("llvm.store %"),
        "both ShadowStackFallback and StatepointStackmaps verify static closures and pointer stores",
    )
}
