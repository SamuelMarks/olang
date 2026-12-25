// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Inline Caml hash, bounded-loop safepoints, `tailcc` closure shims, and zero-alloc inline `try`.

use super::llvm_tail_and_statepoints::check;
use melior::ir::operation::OperationLike as _;
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_lower_oml::GcRootLoweringMode;
use olang_lower_oml::hloml_to_oml::convert_hloml_to_oml;
use olang_lower_oml::mlir_parser::parse_verified_mlir_to_spec;
use olang_lower_oml::oml_to_llvm::convert_oml_to_llvm_text_with_mode;
use olang_mlir::MeliorBackend;
use olang_mlir::VerifiedMlirText;
use olang_mlir::builder::AttrFlag;
use olang_mlir::builder::BlockId;
use olang_mlir::builder::BlockSpec;
use olang_mlir::builder::BuiltinScalarType;
use olang_mlir::builder::FunctionSpec;
use olang_mlir::builder::MlirAttr;
use olang_mlir::builder::MlirModuleSpec;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::OmlType;
use olang_mlir::builder::OpKind;
use olang_mlir::builder::SsaVal;
use olang_mlir::builder::SymbolVisibility;

/// Covers 0-operand `llvm.icmp` text lowering and `parse_in_memory_llvm_text` error rejection.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
pub(super) fn wave_02a_short_icmp_and_invalid_parse_covered() -> OlangResult<()> {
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
pub(super) fn wave_04a_inline_caml_hash_poly_array_and_bounded_loop_safepoints_covered()
-> OlangResult<()> {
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
pub(super) fn build_oml_loop_pre_ops(bounds: (i64, i64, i64), mode: u8) -> Vec<OpKind> {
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
pub(super) fn build_oml_loop_variant_fn(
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
pub(super) fn build_acyclic_nontail_call_fn(name: &str, call_op: OpKind) -> FunctionSpec {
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
pub(super) fn verify_bounded_loop_and_acyclic_alloc_safepoint_edges() -> OlangResult<()> {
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
pub(super) const PHASE_M3_SHIMS_AND_TAIL_IR: &str = r#"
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
pub(super) fn phase_m3_tailcc_classifiers_and_closure_shims_covered() -> OlangResult<()> {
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
pub(super) fn phase_m3_direct_builder_tail_kind_branches_covered() -> OlangResult<()> {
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
pub(super) fn shared_static_vtable_and_bound_method_lookup_verify_in_llvm23() -> OlangResult<()> {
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
pub(super) fn inline_cfg_try_and_match_exception_zero_alloc_verified() -> OlangResult<()> {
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
pub(super) fn c_call_gc_direct_olang_global_and_prim_fast_paths_and_fallthroughs() -> OlangResult<()>
{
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
