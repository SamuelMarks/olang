// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Targeted 100.00% branch and line coverage suite for `hloml_to_oml` and `oml_to_llvm`.

use olang_error::{OlangError, OlangResult};
use olang_lower_oml::{
    hloml_to_oml::convert_hloml_to_oml,
    mlir_parser::parse_verified_mlir_to_spec,
    oml_to_llvm::{convert_oml_to_llvm_text, convert_oml_to_llvm_verified},
};
use olang_mlir::{
    MeliorBackend, MlirEngine, Unregistered, VerifiedMlirText,
    builder::{
        AttrFlag, BlockSpec, BuiltinScalarType, FunctionSpec, HlomlType, MlirAttr, MlirModuleSpec,
        MlirType, OmlType, OpKind, SsaVal, SymbolVisibility,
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
    %r1 = "hloml.external_call"(%r0) {primitive = "caml_ml_flush"} : (!hloml.val) -> !hloml.val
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
    let mut wide_args = vec![SsaVal {
        id: 0,
        ty: MlirType::Oml(OmlType::DomainState),
    }];
    let mut wide_arg_tys = vec![MlirType::Oml(OmlType::DomainState)];
    let mut anchor_ops = Vec::new();
    for idx in 1..=66_u32 {
        let v = SsaVal {
            id: idx,
            ty: MlirType::Oml(OmlType::Value),
        };
        wide_args.push(v);
        wide_arg_tys.push(MlirType::Oml(OmlType::Value));
        anchor_ops.push(v);
    }
    let wide_spec = MlirModuleSpec {
        functions: vec![FunctionSpec {
            sym_name: String::from("wide_66_roots"),
            visibility: SymbolVisibility::Public,
            arg_types: wide_arg_tys,
            ret_types: vec![MlirType::Oml(OmlType::Value)],
            blocks: vec![BlockSpec {
                args: wide_args,
                ops: vec![
                    OpKind::Generic {
                        op_name: String::from("oml.poll_safepoint"),
                        operands: vec![SsaVal {
                            id: 0,
                            ty: MlirType::Oml(OmlType::DomainState),
                        }],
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
                        operands: vec![SsaVal {
                            id: 66,
                            ty: MlirType::Oml(OmlType::Value),
                        }],
                    },
                ],
            }],
            num_ssa_vals: 67,
        }],
    };
    let (_, wide_sites) = convert_oml_to_llvm_text("wide", &wide_spec);
    check(
        wide_sites
            .first()
            .is_some_and(|s| s.num_frame_slots == 66 && s.live_root_bitmap == u64::MAX),
        "66 live GC roots allocated without truncation",
    )
}
