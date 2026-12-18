// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Targeted 100.00% branch and line coverage suite for `hloml_to_oml` and `oml_to_llvm`.

use melior::ir::operation::OperationLike;
use olang_error::{OlangError, OlangResult};
use olang_lower_oml::{
    GcRootLoweringMode,
    hloml_to_oml::convert_hloml_to_oml,
    mlir_parser::parse_verified_mlir_to_spec,
    oml_passes::{ValueRepKind, analyze_value_reps, sink_tail_returns},
    oml_to_llvm::{
        convert_oml_to_llvm_text, convert_oml_to_llvm_text_with_mode, convert_oml_to_llvm_verified,
    },
};
use olang_mlir::{
    MeliorBackend, MlirEngine, Unregistered, VerifiedMlirText,
    builder::{
        AttrFlag, BlockId, BlockSpec, BuiltinScalarType, FunctionSpec, HlomlType, MlirAttr,
        MlirModuleSpec, MlirType, OmlType, OpKind, SsaVal, SymbolVisibility,
    },
};

/// Non-panicking boolean assertion helper.
///
/// # Arguments
/// * `cond` - Expected `true` condition.
/// * `msg` - Diagnostic message on failure.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `cond` is `false`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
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
const HLOML_EDGE_OPS_IR: &str = r#"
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
fn hloml_to_oml_remaining_branches_covered() -> OlangResult<()> {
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
const OML_EDGE_OPS_IR: &str = r#"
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
fn oml_to_llvm_remaining_branches_covered() -> OlangResult<()> {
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
fn oml_to_llvm_return_mismatch_tail_covered() -> OlangResult<()> {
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
fn string_literals_stdlib_routing_and_named_exn_covered() -> OlangResult<()> {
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
fn verify_entry_param_rep_and_statepoint_tail_loops() -> OlangResult<()> {
    verify_entry_param_witness_rejections()?;
    verify_statepoint_coercions_and_self_tail_loops()
}

/// Exercises `is_entry_param_unconditionally_int` rejection branches in `oml_passes.rs`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_entry_param_witness_rejections() -> OlangResult<()> {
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
fn build_statepoint_coercion_and_tail_loop_module() -> MlirModuleSpec {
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
fn build_nods_loop_and_coercions_fn(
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
fn build_mismatch_and_shadow_tail_fns(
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
fn build_extra_tail_mismatch_fns(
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
fn build_empty_b0_args_ds_fn(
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
fn verify_statepoint_coercions_and_self_tail_loops() -> OlangResult<()> {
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
fn sink_tail_returns_covers_all_identity_alias_branches() -> OlangResult<()> {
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
fn oml_to_llvm_statepoint_ptr_and_static_closure_branches_covered() -> OlangResult<()> {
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

/// HLOML fixture covering static `floatarray` ops, `stack_construct_tuple`/`adt`, and `ImmediateScalar` `hloml.cmp`.
const WAVE_02A_HLOML_IR: &str = r#"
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
/// Returns [`OlangError`] on failure.
#[test]
fn wave_02a_hloml_to_oml_floatarray_stack_and_eq_hint_covered() -> OlangResult<()> {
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
const WAVE_02A_OML_PASSES_IR: &str = r#"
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
/// Returns [`OlangError`] on failure.
#[test]
fn wave_02a_oml_passes_bounds_and_gc_leaf_mlir_covered() -> OlangResult<()> {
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
fn make_slt_hdr_block(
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
fn build_non_canonical_loop_blocks_part_a() -> Vec<BlockSpec> {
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
fn build_non_canonical_loop_blocks_part_b() -> Vec<BlockSpec> {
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
/// Returns [`OlangError`] on failure.
#[test]
fn wave_02a_oml_passes_edge_bounds_cfg_covered() -> OlangResult<()> {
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
const WAVE_02A_BUILDER_OML_IR: &str = r#"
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
const WAVE_02A_FALLBACK_OML_IR: &str = r#"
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
/// Returns [`OlangError`] on failure.
#[test]
fn wave_02a_in_memory_builder_fast_path_and_fault_covered() -> OlangResult<()> {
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
/// Returns [`OlangError`] on failure.
#[test]
fn wave_02a_in_memory_fallback_covered() -> OlangResult<()> {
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
/// Returns [`OlangError`] on failure.
#[test]
fn wave_02a_builder_coercions_and_invalid_parse_covered() -> OlangResult<()> {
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

/// Covers 0-operand `llvm.icmp` text lowering and `parse_in_memory_llvm_text` error rejection.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn wave_02a_short_icmp_and_invalid_parse_covered() -> OlangResult<()> {
    use olang_lower_oml::oml_to_llvm::parse_in_memory_llvm_text;
    use olang_mlir::PersistentMlirSession;

    let session = PersistentMlirSession::new();
    let i1_t = MlirType::Builtin(BuiltinScalarType::I1);
    let i8_t = MlirType::Builtin(BuiltinScalarType::I8);
    let i64_t = MlirType::Builtin(BuiltinScalarType::I64);
    let ptr_t = MlirType::Builtin(BuiltinScalarType::LlvmPtr);
    let short_icmp = MlirModuleSpec {
        functions: vec![FunctionSpec {
            debug: olang_mlir::builder::FunctionDebugInfo::empty(),
            sym_name: String::from("short_icmp"),
            visibility: SymbolVisibility::Public,
            arg_types: vec![ptr_t],
            ret_types: Vec::new(),
            blocks: vec![BlockSpec {
                args: vec![SsaVal { id: 0, ty: ptr_t }],
                ops: vec![
                    OpKind::Generic {
                        op_name: String::from("arith.constant"),
                        operands: Vec::new(),
                        results: vec![SsaVal { id: 1, ty: i1_t }],
                        attrs: vec![(String::from("value"), MlirAttr::Flag(AttrFlag::Disabled))],
                    },
                    OpKind::Generic {
                        op_name: String::from("arith.constant"),
                        operands: Vec::new(),
                        results: vec![SsaVal { id: 4, ty: i8_t }],
                        attrs: vec![(String::from("value"), MlirAttr::I8(5))],
                    },
                    OpKind::Generic {
                        op_name: String::from("oml.header_tag"),
                        operands: vec![SsaVal { id: 0, ty: ptr_t }],
                        results: vec![SsaVal { id: 2, ty: i64_t }],
                        attrs: Vec::new(),
                    },
                    OpKind::Generic {
                        op_name: String::from("llvm.icmp"),
                        operands: Vec::new(),
                        results: vec![SsaVal { id: 3, ty: i1_t }],
                        attrs: Vec::new(),
                    },
                    OpKind::FuncReturn {
                        operands: Vec::new(),
                    },
                ],
            }],
            num_ssa_vals: 5,
        }],
    };
    let _ = convert_oml_to_llvm_text_with_mode(
        "short_icmp",
        &short_icmp,
        GcRootLoweringMode::StatepointStackmaps,
    );

    check(
        parse_in_memory_llvm_text("bad_syntax", "not_mlir {{{", &session).is_err(),
        "parse_in_memory_llvm_text rejects syntax error",
    )
}

/// Covers polymorphic `hloml.array_{get,set}`, inline Murmur3-32 `caml_hash`, and bounded loop safepoint pruning.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn wave_04a_inline_caml_hash_poly_array_and_bounded_loop_safepoints_covered() -> OlangResult<()> {
    let hloml_src = r#"
module {
  func.func @poly_arr_and_hash(%arr: !hloml.array, %idx: !hloml.int, %v: !hloml.val) -> !hloml.val {
    %e = "hloml.array_get"(%arr, %idx) : (!hloml.array, !hloml.int) -> !hloml.val
    %u = "hloml.array_set"(%arr, %idx, %v) : (!hloml.array, !hloml.int, !hloml.val) -> !hloml.unit
    %r10 = arith.constant 10 : i64
    %r100 = arith.constant 100 : i64
    %r0 = arith.constant 0 : i64
    %c10 = "hloml.const_int"(%r10) : (i64) -> !hloml.int
    %c100 = "hloml.const_int"(%r100) : (i64) -> !hloml.int
    %c0 = "hloml.const_int"(%r0) : (i64) -> !hloml.int
    %h4 = "hloml.external_call"(%c10, %c100, %c0, %e) {noalloc = true, primitive = "caml_hash"} : (!hloml.int, !hloml.int, !hloml.int, !hloml.val) -> !hloml.int
    %h1 = "hloml.external_call"(%e) {noalloc = true, primitive = "caml_hash"} : (!hloml.val) -> !hloml.int
    %ig = "hloml.external_call"(%e) {primitive = "%ignore"} : (!hloml.val) -> !hloml.unit
    %fi = "hloml.external_call"(%c10) {primitive = "%floatofint"} : (!hloml.int) -> !hloml.float
    %iof = "hloml.external_call"(%fi) {primitive = "%intoffloat"} : (!hloml.float) -> !hloml.int
    %mv = "hloml.external_call"(%c10, %e) {primitive = "caml_make_vect"} : (!hloml.int, !hloml.val) -> !hloml.array
    %hc = "hloml.external_call"(%c0) {primitive = "caml_hashtbl_ctl"} : (!hloml.int) -> !hloml.int
    %s0 = "hloml.int_add"(%h4, %h1) : (!hloml.int, !hloml.int) -> !hloml.int
    %s1 = "hloml.int_add"(%s0, %iof) : (!hloml.int, !hloml.int) -> !hloml.int
    %sum = "hloml.int_add"(%s1, %hc) : (!hloml.int, !hloml.int) -> !hloml.int
    %out = "hloml.box_val"(%sum) : (!hloml.int) -> !hloml.val
    return %out : !hloml.val
  }
}
"#;
    let parsed = parse_verified_mlir_to_spec(
        "poly_arr_hash.mlir",
        &VerifiedMlirText::new(String::from(hloml_src)),
    )?;
    let oml = convert_hloml_to_oml(&parsed)?;
    check(
        !oml.functions.is_empty(),
        "poly array_get/set and 4-arg/1-arg caml_hash lowered cleanly",
    )?;

    verify_bounded_loop_and_acyclic_alloc_safepoint_edges()
}

/// Builds preheader operations for [`build_oml_loop_variant_fn`].
///
/// # Arguments
/// * `bounds` - `(init_n, bound_n, step_n)` constants.
/// * `mode` - Loop variant selector.
///
/// # Returns
/// Preheader [`OpKind`] vector.
fn build_oml_loop_pre_ops(bounds: (i64, i64, i64), mode: u8) -> Vec<OpKind> {
    let (init_n, bound_n, step_n) = bounds;
    let ds_t = MlirType::Oml(OmlType::DomainState);
    let i64_t = MlirType::Builtin(BuiltinScalarType::I64);
    let i1_t = MlirType::Builtin(BuiltinScalarType::I1);
    let v = |id: u32, ty: MlirType| SsaVal { id, ty };
    let c_i64 = |id: u32, n: i64| OpKind::Generic {
        op_name: String::from("arith.constant"),
        operands: Vec::new(),
        results: vec![v(id, i64_t)],
        attrs: vec![(String::from("value"), MlirAttr::I64(n))],
    };
    let mut pre_ops = vec![
        OpKind::Generic {
            op_name: String::from("oml.poll_safepoint"),
            operands: vec![v(0, ds_t)],
            results: Vec::new(),
            attrs: Vec::new(),
        },
        c_i64(1, init_n),
        c_i64(2, bound_n),
        c_i64(5, step_n),
    ];
    if mode == 1 {
        pre_ops.push(OpKind::Generic {
            op_name: String::from("arith.constant"),
            operands: Vec::new(),
            results: vec![v(9, i1_t)],
            attrs: vec![(String::from("value"), MlirAttr::Flag(AttrFlag::Enabled))],
        });
        pre_ops.push(OpKind::CfCondBr {
            cond: v(9, i1_t),
            true_dest: BlockId::new(1),
            true_args: vec![v(1, i64_t)],
            false_dest: BlockId::new(1),
            false_args: vec![v(2, i64_t)],
        });
    } else {
        pre_ops.push(OpKind::CfBr {
            dest: BlockId::new(1),
            args: if mode == 2 {
                vec![v(1, i64_t), v(1, i64_t)]
            } else {
                vec![v(1, i64_t)]
            },
        });
    }
    pre_ops
}

/// Builds one synthetic 4-block `oml` loop [`FunctionSpec`] identified by `mode`.
///
/// # Arguments
/// * `name` - Function symbol name.
/// * `bounds` - `(init_n, bound_n, step_n)` constants.
/// * `mode` - Loop variant selector (`0` = normal, `1` = cond backedge, `2` = other base, `3` = bad exit).
/// * `body_extra` - Optional extra op in the loop body.
///
/// # Returns
/// Synthetic [`FunctionSpec`].
fn build_oml_loop_variant_fn(
    name: &str,
    bounds: (i64, i64, i64),
    mode: u8,
    body_extra: Option<OpKind>,
) -> FunctionSpec {
    let ds_t = MlirType::Oml(OmlType::DomainState);
    let i64_t = MlirType::Builtin(BuiltinScalarType::I64);
    let i1_t = MlirType::Builtin(BuiltinScalarType::I1);
    let v = |id: u32, ty: MlirType| SsaVal { id, ty };
    let poll = || OpKind::Generic {
        op_name: String::from("oml.poll_safepoint"),
        operands: vec![v(0, ds_t)],
        results: Vec::new(),
        attrs: Vec::new(),
    };
    let step_lhs = if mode == 2 { 8_u32 } else { 3_u32 };
    let exit_blk = BlockId::new(if mode == 3 { 2 } else { 3 });
    let mut body_ops = vec![OpKind::Generic {
        op_name: String::from("llvm.add"),
        operands: vec![v(step_lhs, i64_t), v(5, i64_t)],
        results: vec![v(6, i64_t)],
        attrs: Vec::new(),
    }];
    if let Some(extra) = body_extra {
        body_ops.push(extra);
    }
    let latch_args = if mode == 2 {
        vec![v(6, i64_t), v(6, i64_t)]
    } else {
        vec![v(6, i64_t)]
    };
    body_ops.push(if mode == 1 {
        OpKind::CfCondBr {
            cond: v(4, i1_t),
            true_dest: BlockId::new(1),
            true_args: latch_args.clone(),
            false_dest: BlockId::new(1),
            false_args: latch_args,
        }
    } else {
        OpKind::CfBr {
            dest: BlockId::new(1),
            args: latch_args,
        }
    });
    let pre_ops = build_oml_loop_pre_ops(bounds, mode);
    let hdr_args = if mode == 2 {
        vec![v(3, i64_t), v(8, i64_t)]
    } else {
        vec![v(3, i64_t)]
    };
    FunctionSpec {
        debug: olang_mlir::builder::FunctionDebugInfo::empty(),
        sym_name: String::from(name),
        visibility: SymbolVisibility::Public,
        arg_types: vec![ds_t],
        ret_types: vec![i64_t],
        blocks: vec![
            BlockSpec {
                args: vec![v(0, ds_t)],
                ops: pre_ops,
            },
            BlockSpec {
                args: hdr_args,
                ops: vec![
                    poll(),
                    OpKind::Generic {
                        op_name: String::from("llvm.icmp"),
                        operands: vec![v(3, i64_t), v(2, i64_t)],
                        results: vec![v(4, i1_t)],
                        attrs: vec![(String::from("predicate"), MlirAttr::I64(2))],
                    },
                    OpKind::CfCondBr {
                        cond: v(4, i1_t),
                        true_dest: BlockId::new(2),
                        true_args: Vec::new(),
                        false_dest: exit_blk,
                        false_args: Vec::new(),
                    },
                ],
            },
            BlockSpec {
                args: Vec::new(),
                ops: body_ops,
            },
            BlockSpec {
                args: Vec::new(),
                ops: vec![OpKind::FuncReturn {
                    operands: vec![v(3, i64_t)],
                }],
            },
        ],
        num_ssa_vals: 10,
    }
}

/// Builds an acyclic allocating `FunctionSpec` ending in a non-tail call followed by `return %arg1`.
///
/// # Arguments
/// * `name` - Function symbol name.
/// * `call_op` - Call [`OpKind`] producing SSA `%4` before `return %1`.
///
/// # Returns
/// Synthetic [`FunctionSpec`].
fn build_acyclic_nontail_call_fn(name: &str, call_op: OpKind) -> FunctionSpec {
    let ds_t = MlirType::Oml(OmlType::DomainState);
    let val_t = MlirType::Oml(OmlType::Value);
    let i64_t = MlirType::Builtin(BuiltinScalarType::I64);
    let v = |id: u32, ty: MlirType| SsaVal { id, ty };
    FunctionSpec {
        debug: olang_mlir::builder::FunctionDebugInfo::empty(),
        sym_name: String::from(name),
        visibility: SymbolVisibility::Public,
        arg_types: vec![ds_t, val_t],
        ret_types: vec![val_t],
        blocks: vec![BlockSpec {
            args: vec![v(0, ds_t), v(1, val_t)],
            ops: vec![
                OpKind::Generic {
                    op_name: String::from("oml.poll_safepoint"),
                    operands: vec![v(0, ds_t)],
                    results: Vec::new(),
                    attrs: Vec::new(),
                },
                OpKind::Generic {
                    op_name: String::from("arith.constant"),
                    operands: Vec::new(),
                    results: vec![v(2, i64_t)],
                    attrs: vec![(String::from("value"), MlirAttr::I64(1))],
                },
                OpKind::Generic {
                    op_name: String::from("oml.alloc_small"),
                    operands: vec![v(0, ds_t), v(2, i64_t), v(2, i64_t)],
                    results: vec![v(3, val_t)],
                    attrs: Vec::new(),
                },
                call_op,
                OpKind::FuncReturn {
                    operands: vec![v(1, val_t)],
                },
            ],
        }],
        num_ssa_vals: 5,
    }
}

/// Builds synthetic `oml` [`FunctionSpec`]s covering every branch of `collect_bounded_leaf_loop_headers`,
/// `verify_strict_positive_loop_iv`, and `every_acyclic_path_hits_alloc_safepoint`.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn verify_bounded_loop_and_acyclic_alloc_safepoint_edges() -> OlangResult<()> {
    use olang_lower_oml::oml_passes::prune_leaf_safepoints;

    let ds_t = MlirType::Oml(OmlType::DomainState);
    let val_t = MlirType::Oml(OmlType::Value);
    let i64_t = MlirType::Builtin(BuiltinScalarType::I64);
    let v = |id: u32, ty: MlirType| SsaVal { id, ty };
    let dcall_op = OpKind::Generic {
        op_name: String::from("oml.direct_call"),
        operands: vec![v(0, ds_t)],
        results: vec![v(7, val_t)],
        attrs: vec![(
            String::from("callee"),
            MlirAttr::SymRef(String::from("ext")),
        )],
    };
    let alloc_op = OpKind::Generic {
        op_name: String::from("oml.alloc_small"),
        operands: vec![v(0, ds_t), v(1, i64_t), v(1, i64_t)],
        results: vec![v(7, val_t)],
        attrs: Vec::new(),
    };
    let spec = MlirModuleSpec {
        functions: vec![
            build_oml_loop_variant_fn("ok_bounded", (0, 16, 2), 0, None),
            build_oml_loop_variant_fn("ok_cond_be", (0, 16, 2), 1, None),
            build_oml_loop_variant_fn("zero_step", (0, 16, 0), 0, None),
            build_oml_loop_variant_fn("other_base", (0, 16, 2), 2, None),
            build_oml_loop_variant_fn("neg_init", (-2, 16, 2), 0, None),
            build_oml_loop_variant_fn("huge_bound", (0, 20_000, 2), 0, None),
            build_oml_loop_variant_fn("bad_exit_cfg", (0, 16, 2), 3, None),
            build_oml_loop_variant_fn("loop_dcall", (0, 16, 2), 0, Some(dcall_op)),
            build_oml_loop_variant_fn("loop_alloc", (0, 16, 2), 0, Some(alloc_op)),
            build_oml_loop_variant_fn(
                "loop_fcall",
                (0, 16, 2),
                0,
                Some(OpKind::FuncCall {
                    callee: String::from("ext"),
                    args: vec![v(0, ds_t)],
                    results: Vec::new(),
                }),
            ),
            build_acyclic_nontail_call_fn(
                "acyclic_nontail_ret",
                OpKind::FuncCall {
                    callee: String::from("ext_fn"),
                    args: vec![v(0, ds_t)],
                    results: vec![v(4, val_t)],
                },
            ),
            build_acyclic_nontail_call_fn(
                "acyclic_nontail_dcall",
                OpKind::Generic {
                    op_name: String::from("oml.direct_call"),
                    operands: vec![v(0, ds_t)],
                    results: vec![v(4, val_t)],
                    attrs: vec![(
                        String::from("callee"),
                        MlirAttr::SymRef(String::from("ext_fn")),
                    )],
                },
            ),
        ],
    };
    let pruned = prune_leaf_safepoints(&spec);
    let ok_fn = pruned
        .functions
        .iter()
        .find(|f| f.sym_name == "ok_bounded")
        .ok_or_else(|| OlangError::CliUsage {
            tool: "wave_04a",
            message: String::from("missing ok_bounded"),
        })?;
    let has_poll =
        ok_fn.blocks.iter().flat_map(|b| &b.ops).any(
            |op| matches!(op, OpKind::Generic { op_name, .. } if op_name == "oml.poll_safepoint"),
        );
    check(!has_poll, "ok_bounded loop safepoints pruned cleanly")
}

/// OML fixture covering external `.ocmx` `tailcc` closure shims (static dedup + dynamic capture),
/// void closure shims, `c_call_noalloc` extern global suppression, and non-leaf->leaf tail calls.
const PHASE_M3_SHIMS_AND_TAIL_IR: &str = r#"
module {
  func.func private @void_priv(%ds: !oml.domain_state) {
    return
  }

  func.func private @leaf_peer(%ds: !oml.domain_state, %x: !oml.value) -> !oml.value {
    return %x : !oml.value
  }

  func.func private @nonleaf_to_leaf_tail(%ds: !oml.domain_state, %x: !oml.value) -> !oml.value {
    %im = "oml.is_immediate"(%x) : (!oml.value) -> i1
    cf.cond_br %im, ^tail_b, ^alloc_b
  ^alloc_b:
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %h = "oml.make_header"(%c1, %c0) : (i64, i64) -> !oml.header
    %b = "oml.alloc_small"(%ds, %h) : (!oml.domain_state, !oml.header) -> !oml.value
    "oml.store_init"(%b, %c0, %x) : (!oml.value, i64, !oml.value) -> ()
    return %b : !oml.value
  ^tail_b:
    %r = "oml.direct_call"(%ds, %x) {callee = @leaf_peer} : (!oml.domain_state, !oml.value) -> !oml.value
    return %r : !oml.value
  }

  func.func @phase_m3_closures_and_ffi(%ds: !oml.domain_state, %cap: !oml.value) -> !oml.value {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c247 = arith.constant 247 : i64
    %h0 = "oml.make_header"(%c2, %c247) : (i64, i64) -> !oml.header
    %h1 = "oml.make_header"(%c3, %c247) : (i64, i64) -> !oml.header
    %vp = "builtin.unrealized_conversion_cast"(%c0) {sym_name = "void_priv"} : (i64) -> !oml.c_ptr
    %ep1 = "builtin.unrealized_conversion_cast"(%c0) {sym_name = "Ext__static_fn"} : (i64) -> !oml.c_ptr
    %ep2 = "builtin.unrealized_conversion_cast"(%c0) {sym_name = "Ext__static_fn"} : (i64) -> !oml.c_ptr
    %ep_dyn = "builtin.unrealized_conversion_cast"(%c0) {sym_name = "Ext__dyn_fn"} : (i64) -> !oml.c_ptr
    %cp_c = "builtin.unrealized_conversion_cast"(%c0) {sym_name = "my_c_noalloc_fn"} : (i64) -> !oml.c_ptr
    %cl_s1 = "oml.alloc_closure"(%ds, %h0, %ep1, %c1) : (!oml.domain_state, !oml.header, !oml.c_ptr, i64) -> !oml.value
    %cl_s2 = "oml.alloc_closure"(%ds, %h0, %ep2, %c1) : (!oml.domain_state, !oml.header, !oml.c_ptr, i64) -> !oml.value
    %cl_dyn = "oml.alloc_closure"(%ds, %h1, %ep_dyn, %c1, %cap) : (!oml.domain_state, !oml.header, !oml.c_ptr, i64, !oml.value) -> !oml.value
    %infix_code = "oml.const_block_global"() {sym_name = "leaf_peer"} : () -> !oml.value
    "oml.store_init"(%cl_dyn, %c0, %infix_code) : (!oml.value, i64, !oml.value) -> ()
    %cres = "oml.c_call_noalloc"(%cp_c, %cl_s1, %cl_s2) : (!oml.c_ptr, !oml.value, !oml.value) -> !oml.value
    %out = func.call @nonleaf_to_leaf_tail(%ds, %cl_dyn) : (!oml.domain_state, !oml.value) -> !oml.value
    return %out : !oml.value
  }
}
"#;

/// Covers [`is_ocmx_direct_tailcc_symbol`], [`classify_oml_fn_calling_conv`], calling-convention
/// prefix formatters, and `ccc`-to-`tailcc` closure shims.
///
/// # Errors
/// Returns [`OlangError`] on assertion or verification failure.
#[test]
fn phase_m3_tailcc_classifiers_and_closure_shims_covered() -> OlangResult<()> {
    use olang_lower_oml::oml_to_llvm::{
        OmlFnBodyPresence, classify_oml_fn_calling_conv, format_call_cconv_prefix,
        format_func_cconv_prefix, is_ocmx_direct_tailcc_symbol,
    };
    use olang_types::compiler::LlvmCallingConv;

    check(
        !is_ocmx_direct_tailcc_symbol("plain_fn")
            && !is_ocmx_direct_tailcc_symbol("__leading")
            && !is_ocmx_direct_tailcc_symbol("lower__fn")
            && !is_ocmx_direct_tailcc_symbol("Upper__")
            && !is_ocmx_direct_tailcc_symbol("Upper__entry")
            && !is_ocmx_direct_tailcc_symbol("Upper__init")
            && !is_ocmx_direct_tailcc_symbol("Upper__interface")
            && is_ocmx_direct_tailcc_symbol("Upper__direct"),
        "is_ocmx_direct_tailcc_symbol classifies all prefixes and reserved suffixes",
    )?;
    check(
        classify_oml_fn_calling_conv(
            "p",
            SymbolVisibility::Private,
            OmlFnBodyPresence::DefinedWithBody,
        ) == LlvmCallingConv::TailCc
            && classify_oml_fn_calling_conv(
                "ext_c",
                SymbolVisibility::Private,
                OmlFnBodyPresence::ExternalDeclaration,
            ) == LlvmCallingConv::Ccc
            && classify_oml_fn_calling_conv(
                "Ext__p",
                SymbolVisibility::Private,
                OmlFnBodyPresence::ExternalDeclaration,
            ) == LlvmCallingConv::TailCc
            && classify_oml_fn_calling_conv(
                "Foo__entry",
                SymbolVisibility::Public,
                OmlFnBodyPresence::DefinedWithBody,
            ) == LlvmCallingConv::Ccc
            && classify_oml_fn_calling_conv(
                "Foo__bar",
                SymbolVisibility::Public,
                OmlFnBodyPresence::DefinedWithBody,
            ) == LlvmCallingConv::TailCc,
        "classify_oml_fn_calling_conv covers defined/declared and public/private combinations",
    )?;
    check(
        format_func_cconv_prefix(LlvmCallingConv::Ccc).is_empty()
            && format_func_cconv_prefix(LlvmCallingConv::TailCc) == "tailcc "
            && format_func_cconv_prefix(LlvmCallingConv::FastCc) == "fastcc "
            && format_func_cconv_prefix(LlvmCallingConv::Win64Cc) == "win64cc "
            && format_call_cconv_prefix(LlvmCallingConv::Ccc).is_empty()
            && format_call_cconv_prefix(LlvmCallingConv::TailCc) == " tailcc"
            && format_call_cconv_prefix(LlvmCallingConv::FastCc) == " fastcc"
            && format_call_cconv_prefix(LlvmCallingConv::Win64Cc) == " win64cc",
        "func and call calling-convention prefix formatters cover all 4 variants",
    )?;

    let session = olang_mlir::PersistentMlirSession::new();
    let spec = parse_verified_mlir_to_spec(
        "phase_m3_shims.mlir",
        &VerifiedMlirText::new(PHASE_M3_SHIMS_AND_TAIL_IR.to_owned()),
    )?;
    let (llvm_txt, _) = convert_oml_to_llvm_text_with_mode(
        "phase_m3_shims",
        &spec,
        GcRootLoweringMode::StatepointStackmaps,
    );
    let parsed = olang_lower_oml::oml_to_llvm::parse_in_memory_llvm_text(
        "phase_m3_shims",
        &llvm_txt,
        &session,
    )?;
    check(
        parsed.as_operation().verify()
            && llvm_txt.contains("@__olang_cshim_void_priv")
            && llvm_txt.contains("@__olang_cshim_leaf_peer")
            && llvm_txt.contains("llvm.mlir.addressof @__olang_cshim_leaf_peer")
            && llvm_txt.contains("@__olang_cshim_Ext__static_fn")
            && llvm_txt.contains("@__olang_cshim_Ext__dyn_fn"),
        "void, infix const_block_global, static external, and dynamic external tailcc closure shims verify cleanly",
    )
}

/// Covers every branch of `select_builder_tail_kind` (`MustTail`, `Tail`, `None`) on the direct
/// [`olang_mlir::LlvmDialectBuilder`] fast path.
///
/// # Errors
/// Returns [`OlangError`] on builder or verification failure.
#[test]
fn phase_m3_direct_builder_tail_kind_branches_covered() -> OlangResult<()> {
    use olang_lower_oml::convert_oml_to_llvm_in_memory;
    use olang_mlir::PersistentMlirSession;

    let builder_tail_ir = r#"
module {
  func.func private @Ext__nonleaf(%ds: !oml.domain_state, %x: !oml.value) -> !oml.value

  func.func private @leaf1(%ds: !oml.domain_state, %x: !oml.value) -> !oml.value {
    return %x : !oml.value
  }

  func.func private @leaf_musttail(%ds: !oml.domain_state, %x: !oml.value) -> !oml.value {
    %r = "oml.direct_call"(%ds, %x) {callee = @leaf1} : (!oml.domain_state, !oml.value) -> !oml.value
    return %r : !oml.value
  }

  func.func private @leaf_arity_diff(%ds: !oml.domain_state, %x: !oml.value, %y: !oml.value) -> !oml.value {
    %r = func.call @leaf1(%ds, %x) : (!oml.domain_state, !oml.value) -> !oml.value
    return %r : !oml.value
  }

  func.func private @leaf_with_stack(%ds: !oml.domain_state, %x: !oml.value) -> !oml.value {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %h = "oml.make_header"(%c1, %c0) : (i64, i64) -> !oml.header
    %s = "oml.alloc_stack_block"(%h) : (!oml.header) -> !oml.value
    "oml.store_init"(%s, %c0, %x) : (!oml.value, i64, !oml.value) -> ()
    %r = func.call @leaf1(%ds, %x) : (!oml.domain_state, !oml.value) -> !oml.value
    return %r : !oml.value
  }

  func.func private @nonleaf_mixed(%ds: !oml.domain_state, %x: !oml.value, %cond: i1) -> !oml.value {
    cf.cond_br %cond, ^a, ^b
  ^a:
    %r1 = "oml.direct_call"(%ds, %x) {callee = @Ext__nonleaf} : (!oml.domain_state, !oml.value) -> !oml.value
    return %r1 : !oml.value
  ^b:
    %r2 = func.call @leaf1(%ds, %x) : (!oml.domain_state, !oml.value) -> !oml.value
    return %r2 : !oml.value
  }

  func.func @pub_to_priv_tail(%ds: !oml.domain_state, %x: !oml.value) -> !oml.value {
    %r = func.call @leaf1(%ds, %x) : (!oml.domain_state, !oml.value) -> !oml.value
    return %r : !oml.value
  }
}
"#;
    let session = PersistentMlirSession::new();
    let mut spec = parse_verified_mlir_to_spec(
        "builder_tail.mlir",
        &VerifiedMlirText::new(builder_tail_ir.to_owned()),
    )?;
    let ds_t = MlirType::Oml(OmlType::DomainState);
    let val_t = MlirType::Oml(OmlType::Value);
    let i64_t = MlirType::Builtin(BuiltinScalarType::I64);
    spec.functions.push(FunctionSpec {
        debug: olang_mlir::builder::FunctionDebugInfo::empty(),
        sym_name: String::from("leaf_ret_mismatch"),
        visibility: SymbolVisibility::Private,
        arg_types: vec![ds_t, val_t],
        ret_types: vec![i64_t],
        blocks: vec![BlockSpec {
            args: vec![SsaVal { id: 0, ty: ds_t }, SsaVal { id: 1, ty: val_t }],
            ops: vec![
                OpKind::FuncCall {
                    callee: String::from("leaf1"),
                    args: vec![SsaVal { id: 0, ty: ds_t }, SsaVal { id: 1, ty: val_t }],
                    results: vec![SsaVal { id: 2, ty: val_t }],
                },
                OpKind::FuncReturn {
                    operands: vec![SsaVal { id: 2, ty: val_t }],
                },
            ],
        }],
        num_ssa_vals: 3,
    });
    let built = convert_oml_to_llvm_in_memory(
        "builder_tail_unit",
        &spec,
        GcRootLoweringMode::StatepointStackmaps,
        &session,
    )?;
    check(
        built.as_operation().verify(),
        "direct builder module with MustTail, Tail, and None calls verifies cleanly",
    )
}

/// Verifies end-to-end `hloml.make_object` (shared `@__olang_vtable_*`) + `hloml.method_lookup`
/// lowering through `hloml_to_oml` and `oml_to_llvm` into verified LLVM/MLIR 23 static globals.
///
/// # Errors
/// Returns [`OlangError`] on lowering or MLIR 23 verification failure.
#[test]
fn shared_static_vtable_and_bound_method_lookup_verify_in_llvm23() -> OlangResult<()> {
    use olang_lower_oml::lower_hloml_spec_to_oml;
    use olang_mlir::builder::{FunctionBuilder, HlomlType, MlirModuleBuilder};

    let mut mb = MlirModuleBuilder::new();
    let obj_ty = MlirType::Hloml(HlomlType::Object);
    let int_ty = MlirType::Hloml(HlomlType::Int);
    let val_ty = MlirType::Hloml(HlomlType::Val);

    let mut mfb = FunctionBuilder::new(
        "VtUnit__cmeth_pt_add",
        SymbolVisibility::Public,
        &[obj_ty, val_ty],
        &[int_ty],
    );
    let margs = mfb.entry_args().to_vec();
    let self_v = margs
        .first()
        .copied()
        .unwrap_or(SsaVal { id: 0, ty: obj_ty });
    let dy_v = margs
        .get(1)
        .copied()
        .unwrap_or(SsaVal { id: 1, ty: val_ty });
    let slot2 = mfb.hloml().const_int(2);
    let x_v = mfb.hloml().project_field(self_v, slot2, int_ty);
    let dy_i = mfb.hloml().coerce_to(dy_v, int_ty);
    let sum = mfb
        .hloml()
        .int_binop(olang_mlir::builder::HlomlIntBinOp::Add, x_v, dy_i);
    mfb.func_return(&[sum]);
    mb.add_function(mfb.finish());

    let mut efb = FunctionBuilder::new("VtUnit__entry", SymbolVisibility::Public, &[], &[int_ty]);
    let x0 = efb.hloml().const_int(40);
    let entries = vec![(String::from("VtUnit__cmeth_pt_add"), 12345_i64, 2_i64)];
    let o1 = efb
        .hloml()
        .make_object_with_vtable("pt", "__olang_vtable_VtUnit_pt", &entries, &[x0]);
    let o2 = efb
        .hloml()
        .make_object_with_vtable("pt", "__olang_vtable_VtUnit_pt", &entries, &[x0]);
    let tag = efb.hloml().const_int(12345);
    let bound_fn = efb.hloml().method_lookup(o1, tag);
    let two = efb.hloml().const_int(2);
    let r1 = efb.hloml().apply(bound_fn, &[two], int_ty);
    let r2 = efb.hloml().send_method(o2, tag, &[r1], int_ty);
    efb.func_return(&[r2]);
    mb.add_function(efb.finish());

    let mut be = MeliorBackend::new();
    let oml_txt = lower_hloml_spec_to_oml("VtUnit", &mb.finish(), &mut be)?;
    let oml_spec = parse_verified_mlir_to_spec("VtUnit.oml.mlir", &oml_txt)?;
    let session = olang_mlir::PersistentMlirSession::new();
    for mode in [
        GcRootLoweringMode::StatepointStackmaps,
        GcRootLoweringMode::WasmLinearShadowStack,
    ] {
        let (llvm_txt, _) = convert_oml_to_llvm_text_with_mode("VtUnit", &oml_spec, mode);
        let parsed =
            olang_lower_oml::oml_to_llvm::parse_in_memory_llvm_text("VtUnit", &llvm_txt, &session)?;
        check(
            parsed.as_operation().verify()
                && llvm_txt
                    .contains("llvm.mlir.global internal constant @__olang_vtable_VtUnit_pt"),
            "shared @__olang_vtable_VtUnit_pt verifies under StatepointStackmaps and WasmLinearShadowStack",
        )?;
    }
    Ok(())
}

/// Verifies zero-allocation inline CFG `try ... with` and `match ... with exception` (including
/// nested `try`, `ref` mutation before `raise`, live GC root survival, and tail-call preservation
/// in `match ... with exception` value arms) across `StatepointStackmaps`, `ShadowStackFallback`,
/// and `WasmLinearShadowStack`.
///
/// # Errors
/// Returns [`OlangError`] on semantic, lowering, or MLIR verification failure.
#[test]
fn inline_cfg_try_and_match_exception_zero_alloc_verified() -> OlangResult<()> {
    let src = r"
exception LocalBoom of int

let rec tail_loop n acc =
  match (if n < 0 then raise (LocalBoom acc) else n) with
  | 0 -> acc
  | k -> tail_loop (k - 1) (acc + k)
  | exception LocalBoom fallback -> fallback + 100

let nested_try_and_ref x =
  let pair = (x, x + 1) in
  let r = ref 10 in
  let res =
    try
      r := 25;
      let inner =
        try
          if x > 0 then raise (LocalBoom (fst pair)) else snd pair
        with LocalBoom v ->
          if v > 100 then raise (LocalBoom (v + 1)) else v + 5
      in
      inner + !r
    with LocalBoom outer_v -> outer_v + !r
  in
  res + snd pair
";
    let typed = olang_sema::check_implementation(
        std::path::Path::new("InlineTryUnit.ml"),
        src,
        &olang_sema::SemaConfig::default(),
        None,
    )?;
    let hloml_spec = olang_lower_hloml::lower_typed_module_to_spec(&typed)?;
    let has_lifted_try_fn = hloml_spec.functions.iter().any(|f| {
        f.sym_name.contains("try_body")
            || f.sym_name.contains("exn_h")
            || f.sym_name.contains("match_exn")
    });
    let mut be = MeliorBackend::new();
    let oml_txt = olang_lower_oml::lower_hloml_spec_to_oml("InlineTryUnit", &hloml_spec, &mut be)?;
    let oml_spec = parse_verified_mlir_to_spec("InlineTryUnit.oml.mlir", &oml_txt)?;
    let body_has_closure_alloc = oml_spec
        .functions
        .iter()
        .filter(|f| f.sym_name.contains("nested_try_and_ref"))
        .any(|f| {
            f.blocks.iter().flat_map(|b| &b.ops).any(|op| {
                matches!(
                    op,
                    OpKind::Generic { op_name, .. } if op_name == "oml.alloc_closure"
                )
            })
        });
    check(
        !has_lifted_try_fn
            && !oml_txt.as_str().contains("olang_rt_try_region")
            && !body_has_closure_alloc,
        "inline try...with and match...with exception emit zero lifted try closures and zero olang_rt_try_region calls",
    )?;
    let session = olang_mlir::PersistentMlirSession::new();
    for mode in [
        GcRootLoweringMode::StatepointStackmaps,
        GcRootLoweringMode::ShadowStackFallback,
        GcRootLoweringMode::WasmLinearShadowStack,
    ] {
        let (llvm_txt, _) = convert_oml_to_llvm_text_with_mode("InlineTryUnit", &oml_spec, mode);
        let parsed = olang_lower_oml::oml_to_llvm::parse_in_memory_llvm_text(
            "InlineTryUnit",
            &llvm_txt,
            &session,
        )?;
        check(
            parsed.as_operation().verify(),
            "inline CFG try/match-exception LLVM dialect module verifies",
        )?;
        if mode == GcRootLoweringMode::WasmLinearShadowStack {
            check(
                llvm_txt.contains("@olang_rt_wasm_try_inline")
                    && llvm_txt.contains("@__olang_wtry_"),
                "WasmLinearShadowStack outlines SESE try bodies onto stack %env via @olang_rt_wasm_try_inline",
            )?;
        } else {
            check(
                llvm_txt.contains("@olang_rt_push_inline_exn_trap")
                    && llvm_txt.contains("@olang_rt_arch_setjmp")
                    && llvm_txt.contains("\"returns_twice\"")
                    && llvm_txt.contains("@olang_rt_release_inline_exn_trap")
                    && llvm_txt.contains("@olang_rt_take_caught_exn"),
                "Native mode lowers inline try via @olang_rt_push_inline_exn_trap + returns_twice @olang_rt_arch_setjmp",
            )?;
        }
    }
    Ok(())
}

/// Verifies `emit_c_call_gc_llvm` emits direct `llvm.call @olang_global_*()` (0-arg) and
/// `llvm.call @olang_prim_*(i64)` (1-arg) while routing non-matching arities and generic C FFI
/// symbols through `@olang_rt_c_call_gc`.
///
/// # Errors
/// Returns [`OlangError`] if OML parsing, LLVM lowering, or MLIR verification fails.
#[test]
fn c_call_gc_direct_olang_global_and_prim_fast_paths_and_fallthroughs() -> OlangResult<()> {
    let oml_src = VerifiedMlirText::new(String::from(
        r#"module {
  func.func @SlotFast__test(%ds: !oml.domain_state, %arg: !oml.value, %dyn_ptr: !oml.c_ptr) -> !oml.value {
    %c0 = arith.constant 0 : i64
    %g_ptr = "builtin.unrealized_conversion_cast"(%c0) {sym_name = "olang_global_Stdlib_exit"} : (i64) -> !oml.c_ptr
    %g_val = "oml.c_call_gc"(%ds, %g_ptr) : (!oml.domain_state, !oml.c_ptr) -> !oml.value
    %g_bad_ptr = "builtin.unrealized_conversion_cast"(%c0) {sym_name = "olang_global_Stdlib_wrong_ar"} : (i64) -> !oml.c_ptr
    %g_bad = "oml.c_call_gc"(%ds, %g_bad_ptr, %arg) : (!oml.domain_state, !oml.c_ptr, !oml.value) -> !oml.value
    %p_ptr = "builtin.unrealized_conversion_cast"(%c0) {sym_name = "olang_prim_Stdlib_abs"} : (i64) -> !oml.c_ptr
    %p_val = "oml.c_call_gc"(%ds, %p_ptr, %g_val) : (!oml.domain_state, !oml.c_ptr, !oml.value) -> !oml.value
    %p_bad0_ptr = "builtin.unrealized_conversion_cast"(%c0) {sym_name = "olang_prim_Stdlib_ar0"} : (i64) -> !oml.c_ptr
    %p_bad0 = "oml.c_call_gc"(%ds, %p_bad0_ptr) : (!oml.domain_state, !oml.c_ptr) -> !oml.value
    %p_bad2_ptr = "builtin.unrealized_conversion_cast"(%c0) {sym_name = "olang_prim_Stdlib_ar2"} : (i64) -> !oml.c_ptr
    %p_bad2 = "oml.c_call_gc"(%ds, %p_bad2_ptr, %p_val, %g_bad) : (!oml.domain_state, !oml.c_ptr, !oml.value, !oml.value) -> !oml.value
    %c_ptr = "builtin.unrealized_conversion_cast"(%c0) {sym_name = "caml_ext_custom_prim"} : (i64) -> !oml.c_ptr
    %c_val = "oml.c_call_gc"(%ds, %c_ptr, %p_bad0) : (!oml.domain_state, !oml.c_ptr, !oml.value) -> !oml.value
    %d_val = "oml.c_call_gc"(%ds, %dyn_ptr, %p_bad2) : (!oml.domain_state, !oml.c_ptr, !oml.value) -> !oml.value
    return %d_val : !oml.value
  }
}"#,
    ));
    let oml_spec = parse_verified_mlir_to_spec("SlotFast.oml.mlir", &oml_src)?;
    let session = olang_mlir::PersistentMlirSession::new();
    let (llvm_txt, _) = convert_oml_to_llvm_text_with_mode(
        "SlotFast",
        &oml_spec,
        GcRootLoweringMode::StatepointStackmaps,
    );
    let parsed =
        olang_lower_oml::oml_to_llvm::parse_in_memory_llvm_text("SlotFast", &llvm_txt, &session)?;
    check(
        parsed.as_operation().verify()
            && llvm_txt.contains("llvm.call @olang_global_Stdlib_exit() : () -> i64")
            && llvm_txt.contains("llvm.call @olang_prim_Stdlib_abs(")
            && llvm_txt.contains("@olang_rt_c_call_gc"),
        "expected direct @olang_global_*() and @olang_prim_*(i64) calls plus @olang_rt_c_call_gc fallthroughs",
    )
}
