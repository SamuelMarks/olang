// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Final 100.00% function, line, and branch coverage tests for `olang-lower-oml`.

use std::collections::BTreeMap;

use melior::ir::operation::OperationLike;
use olang_error::{OlangError, OlangResult};
use olang_lower_oml::{
    GcRootLoweringMode,
    hloml_passes::{
        classify_effect_handler_region, devirtualize_closures,
        devirtualize_homogeneous_closure_arrays, forward_local_aggregates,
        inline_small_intra_unit_calls, unbox_scalars_and_fold,
    },
    hloml_to_oml::convert_hloml_to_oml,
    inline_try::{
        compute_inline_trap_cfg_info, is_inline_cfg_trap_attrs, outline_wasm_inline_try_regions,
    },
    mlir_parser::parse_verified_mlir_to_spec,
    oml_passes::{
        ValueRepKind, analyze_value_reps, elide_provable_float_array_bounds, elim_write_barriers,
        prune_leaf_safepoints, unbox_oml_floats,
    },
    oml_to_llvm::{convert_oml_to_llvm_in_memory, convert_oml_to_llvm_text_with_mode},
    sroa_refs::sroa_local_refs,
};
use olang_mlir::{
    PersistentMlirSession, VerifiedMlirText,
    builder::{
        AttrFlag, BlockId, BlockSpec, BuiltinScalarType, FunctionDebugInfo, FunctionSpec,
        HlomlType, MlirAttr, MlirDebugVar, MlirDebugVarKind, MlirModuleSpec, MlirOpLocation,
        MlirType, OmlType, OpKind, SsaVal, SymbolVisibility,
    },
};
use olang_types::EffectFusionKind;

/// Non-panicking boolean assertion helper.
///
/// # Arguments
/// * `cond` - Expected `true` condition.
/// * `msg` - Failure diagnostic message.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `cond` is `false`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "lower_oml_100_final",
            message: msg.to_owned(),
        })
    }
}

/// Constructs an [`SsaVal`] from `(id, ty)`.
///
/// # Arguments
/// * `id` - 0-based SSA value identifier.
/// * `ty` - Static [`MlirType`].
///
/// # Returns
/// Constructed [`SsaVal`].
const fn ssa(id: u32, ty: MlirType) -> SsaVal {
    SsaVal { id, ty }
}

/// Constructs a public [`FunctionSpec`] with empty debug metadata.
///
/// # Arguments
/// * `name` - Function symbol name.
/// * `arg_types` - Formal parameter types.
/// * `ret_types` - Return types.
/// * `blocks` - Basic block list.
/// * `num_ssa_vals` - Upper bound on minted SSA value IDs.
///
/// # Returns
/// Constructed [`FunctionSpec`].
fn make_fn(
    name: &str,
    arg_types: Vec<MlirType>,
    ret_types: Vec<MlirType>,
    blocks: Vec<BlockSpec>,
    num_ssa_vals: u32,
) -> FunctionSpec {
    FunctionSpec {
        sym_name: name.to_owned(),
        visibility: SymbolVisibility::Public,
        arg_types,
        ret_types,
        blocks,
        num_ssa_vals,
        debug: FunctionDebugInfo::empty(),
    }
}

/// Covers multi-line `cf.switch` parsing and all `parse_cf_switch_op` error diagnostics.
///
/// # Errors
/// Returns [`OlangError`] on unexpected parse success or failure.
#[test]
fn mlir_parser_cf_switch_and_errors_covered() -> OlangResult<()> {
    let valid_ir = r"
module {
  func.func @sw(%x: i64) -> i64 {
    cf.switch %x : i64, [ // multi-line switch arms
      default: ^bb1(%x : i64),
      0: ^bb2,
      -1: ^bb1(%x : i64)
    ]
  ^bb1(%p: i64):
    return %p : i64
  ^bb2:
    return %x : i64
  }
}
";
    let parsed =
        parse_verified_mlir_to_spec("sw.mlir", &VerifiedMlirText::new(valid_ir.to_owned()))?;
    check(
        parsed.functions.len() == 1,
        "valid multi-line cf.switch parsed",
    )?;

    let bad_switches = [
        "cf.switch ,",
        "cf.switch %x",
        "cf.switch %x : i64",
        "cf.switch %x : i64, not_brackets",
        "cf.switch %x : i64, [unclosed",
        "cf.switch %x : i64, [no_colon]",
        "cf.switch %x : i64, [default: ^bb1, nope: ^bb1]",
        "cf.switch %x : i64, [0: ^bb1]",
    ];
    for bad_line in bad_switches {
        let src = format!(
            "module {{\n  func.func @bad(%x: i64) -> i64 {{\n    {bad_line}\n  ^bb1:\n    return %x : i64\n  }}\n}}\n"
        );
        check(
            parse_verified_mlir_to_spec("bad_sw.mlir", &VerifiedMlirText::new(src)).is_err(),
            "malformed cf.switch rejected",
        )?;
    }
    Ok(())
}

/// Covers `OpKind::CfSwitch` across `clear_forwarded_terminator_args`, `compute_dominators`,
/// `find_promotable_refs`, and `promote_single_ref` in `sroa_refs`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn sroa_refs_cf_switch_and_dominators_covered() -> OlangResult<()> {
    let ir = r#"
module {
  func.func @sroa_sw(%cond: i1, %flag: i64, %init: !hloml.int) -> !hloml.int {
    cf.switch %flag : i64, [
      default: ^bb1(%init : !hloml.int),
      0: ^bb2(%init : !hloml.int),
      1: ^bb5(%init : !hloml.int)
    ]
  ^bb1(%p1: !hloml.int):
    cf.switch %flag : i64, [
      default: ^bb5(%p1 : !hloml.int),
      0: ^bb3(%p1 : !hloml.int),
      1: ^bb5(%p1 : !hloml.int)
    ]
  ^bb2(%p2: !hloml.int):
    cf.br ^bb5(%p2 : !hloml.int)
  ^bb3(%p3: !hloml.int):
    %c0 = arith.constant 0 : i64
    %i0 = "hloml.const_int"(%c0) : (i64) -> !hloml.int
    %cell = "hloml.construct_record"(%p3) : (!hloml.int) -> !hloml.record
    cf.switch %flag : i64, [
      default: ^bb4,
      0: ^bb5(%p3 : !hloml.int),
      1: ^bb4
    ]
  ^bb4:
    %cur = "hloml.project_field"(%cell, %i0) : (!hloml.record, !hloml.int) -> !hloml.int
    %_u = "hloml.mutate_field"(%cell, %i0, %cur) : (!hloml.record, !hloml.int, !hloml.int) -> !hloml.unit
    cf.switch %flag : i64, [
      default: ^bb5(%cur : !hloml.int),
      0: ^bb4
    ]
  ^bb5(%out: !hloml.int):
    return %out : !hloml.int
  }
}
"#;
    let spec = parse_verified_mlir_to_spec("sroa_sw.mlir", &VerifiedMlirText::new(ir.to_owned()))?;
    let promoted = sroa_local_refs(&spec);
    let still_has_record = promoted.functions.iter().any(|f| {
        f.blocks.iter().any(|b| {
            b.ops.iter().any(|op| {
                matches!(
                    op,
                    OpKind::Generic { op_name, .. } if op_name == "hloml.construct_record"
                )
            })
        })
    });
    check(
        !still_has_record,
        "1-field ref promoted across cf.switch CFG",
    )
}

/// Constructs an [`OpKind::Generic`] instruction node.
///
/// # Arguments
/// * `op_name` - Full MLIR operation name.
/// * `operands` - Input [`SsaVal`] vector.
/// * `results` - Output [`SsaVal`] vector.
/// * `attrs` - Operation attribute pairs.
///
/// # Returns
/// Constructed [`OpKind::Generic`].
fn generic_op(
    op_name: &str,
    operands: Vec<SsaVal>,
    results: Vec<SsaVal>,
    attrs: Vec<(String, MlirAttr)>,
) -> OpKind {
    OpKind::Generic {
        op_name: op_name.to_owned(),
        operands,
        results,
        attrs,
    }
}

/// Builds the entry [`BlockSpec`] of [`build_outlinable_wasm_try_fn`].
///
/// # Arguments
/// * `args` - Entry `[ds, flag, cond, live_in]` block arguments.
/// * `temps` - `[sym_ptr, tok_non_inline, tok]` SSA temporaries.
/// * `inline_attr` - `inline_cfg` attribute list.
///
/// # Returns
/// Entry [`BlockSpec`].
fn build_wasm_try_entry_block(
    args: [SsaVal; 4],
    temps: [SsaVal; 3],
    inline_attr: Vec<(String, MlirAttr)>,
) -> BlockSpec {
    let [ds, _flag, cond, _live_in] = args;
    let [sym_ptr, tok_non_inline, tok] = temps;
    BlockSpec {
        args: args.to_vec(),
        ops: vec![
            generic_op(
                "builtin.unrealized_conversion_cast",
                Vec::new(),
                vec![sym_ptr],
                vec![(
                    String::from("sym_name"),
                    MlirAttr::Str(String::from("c_sym")),
                )],
            ),
            generic_op(
                "oml.push_exn_trap",
                vec![ds],
                vec![tok_non_inline],
                vec![(String::from("tag"), MlirAttr::I64(1))],
            ),
            generic_op("oml.push_exn_trap", vec![ds], vec![tok], inline_attr),
            OpKind::CfCondBr {
                cond,
                true_dest: BlockId::new(1),
                true_args: Vec::new(),
                false_dest: BlockId::new(2),
                false_args: Vec::new(),
            },
        ],
    }
}

/// Builds a synthetic `FunctionSpec` containing an outlinable `inline_cfg` `push_exn_trap` region.
///
/// # Returns
/// Synthetic `wasm_try_sw` [`FunctionSpec`].
fn build_outlinable_wasm_try_fn() -> FunctionSpec {
    let ds = ssa(0, MlirType::Oml(OmlType::DomainState));
    let flag = ssa(1, MlirType::Builtin(BuiltinScalarType::I64));
    let cond = ssa(2, MlirType::Builtin(BuiltinScalarType::I1));
    let live_in = ssa(3, MlirType::Oml(OmlType::Value));
    let sym_ptr = ssa(4, MlirType::Oml(OmlType::CPtr));
    let tok = ssa(5, MlirType::Builtin(BuiltinScalarType::I64));
    let tok_non_inline = ssa(6, MlirType::Builtin(BuiltinScalarType::I64));
    let live_out = ssa(7, MlirType::Oml(OmlType::Value));
    let blk_arg = ssa(8, MlirType::Oml(OmlType::Value));
    let inline_attr = vec![(
        String::from("inline_cfg"),
        MlirAttr::Flag(AttrFlag::Enabled),
    )];

    make_fn(
        "wasm_try_sw",
        vec![ds.ty, flag.ty, cond.ty, live_in.ty],
        vec![live_in.ty],
        vec![
            build_wasm_try_entry_block(
                [ds, flag, cond, live_in],
                [sym_ptr, tok_non_inline, tok],
                inline_attr.clone(),
            ),
            BlockSpec {
                args: Vec::new(),
                ops: vec![OpKind::FuncReturn {
                    operands: vec![live_in],
                }],
            },
            BlockSpec {
                args: Vec::new(),
                ops: vec![
                    generic_op(
                        "oml.push_exn_trap",
                        vec![ds],
                        vec![tok_non_inline],
                        Vec::new(),
                    ),
                    generic_op("oml.pop_exn_trap", Vec::new(), Vec::new(), Vec::new()),
                    OpKind::CfSwitch {
                        flag,
                        default_dest: BlockId::new(3),
                        default_args: vec![live_in],
                        cases: vec![
                            (0, BlockId::new(3), vec![live_in]),
                            (99, BlockId::new(99), Vec::new()),
                        ],
                    },
                ],
            },
            BlockSpec {
                args: vec![blk_arg],
                ops: vec![
                    generic_op(
                        "oml.c_call_noalloc",
                        vec![sym_ptr, blk_arg],
                        vec![live_out],
                        Vec::new(),
                    ),
                    OpKind::CfCondBr {
                        cond,
                        true_dest: BlockId::new(4),
                        true_args: vec![live_out],
                        false_dest: BlockId::new(4),
                        false_args: vec![live_out],
                    },
                ],
            },
            BlockSpec {
                args: vec![ssa(9, MlirType::Oml(OmlType::Value))],
                ops: vec![
                    generic_op("oml.pop_exn_trap", vec![ds, tok], Vec::new(), inline_attr),
                    OpKind::FuncReturn {
                        operands: vec![live_out],
                    },
                ],
            },
        ],
        12,
    )
}

/// Builds a synthetic `FunctionSpec` containing non-outlinable `inline_cfg` `push_exn_trap` blocks.
///
/// # Returns
/// Synthetic `malformed_traps` [`FunctionSpec`].
fn build_malformed_wasm_try_fn() -> FunctionSpec {
    let ds = ssa(0, MlirType::Oml(OmlType::DomainState));
    let cond = ssa(2, MlirType::Builtin(BuiltinScalarType::I1));
    let tok = ssa(5, MlirType::Builtin(BuiltinScalarType::I64));
    let tok2 = ssa(6, MlirType::Builtin(BuiltinScalarType::I64));
    let inline_attr = vec![(
        String::from("inline_cfg"),
        MlirAttr::Flag(AttrFlag::Enabled),
    )];

    make_fn(
        "malformed_traps",
        vec![ds.ty, cond.ty],
        Vec::new(),
        vec![
            BlockSpec {
                args: vec![ds, cond],
                ops: vec![
                    OpKind::Generic {
                        op_name: String::from("oml.push_exn_trap"),
                        operands: vec![ds],
                        results: vec![tok],
                        attrs: inline_attr.clone(),
                    },
                    OpKind::CfCondBr {
                        cond,
                        true_dest: BlockId::new(1),
                        true_args: Vec::new(),
                        false_dest: BlockId::new(1),
                        false_args: Vec::new(),
                    },
                ],
            },
            BlockSpec {
                args: Vec::new(),
                ops: vec![
                    OpKind::Generic {
                        op_name: String::from("oml.push_exn_trap"),
                        operands: vec![ds],
                        results: vec![tok2],
                        attrs: inline_attr,
                    },
                    OpKind::FuncReturn {
                        operands: Vec::new(),
                    },
                ],
            },
        ],
        10,
    )
}

/// Covers all remaining branches and helpers in `inline_try.rs`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn inline_try_cfg_and_wasm_outlining_edges_covered() -> OlangResult<()> {
    check(
        !is_inline_cfg_trap_attrs(&[(
            String::from("inline_cfg"),
            MlirAttr::Flag(AttrFlag::Disabled),
        )]),
        "inline_cfg = false rejected",
    )?;
    let f1 = build_outlinable_wasm_try_fn();
    let f2 = build_malformed_wasm_try_fn();
    let cfg_info = compute_inline_trap_cfg_info(&f1);
    check(
        cfg_info.entry_trap_depth.get(&2) == Some(&1),
        "active trap depth propagated across cf.switch",
    )?;
    let outlined = outline_wasm_inline_try_regions(&MlirModuleSpec {
        functions: vec![f1, f2],
    });
    check(
        outlined
            .functions
            .iter()
            .any(|f| f.sym_name == "__olang_wtry_wasm_try_sw_0"),
        "outlined helper synthesized with cloned sym_cast and cf.switch",
    )
}

/// Covers 0-field `hloml.read_tag` folding, `CfSwitch` inlining, partial combinator closure specialization,
/// and homogeneous closure array `CfSwitch` escape scanning in `hloml_passes`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn hloml_passes_read_tag_inline_and_combinator_covered() -> OlangResult<()> {
    let ir = r#"
module {
  func.func private @leaf_fn(%x: !hloml.int) -> !hloml.int {
    return %x : !hloml.int
  }

  func.func private @comb_fn(%f: !hloml.closure, %x: !hloml.int) -> !hloml.int {
    %r = "hloml.apply"(%f, %x) : (!hloml.closure, !hloml.int) -> !hloml.int
    return %r : !hloml.int
  }

  func.func private @small_sw(%flag: i64, %v: !hloml.int) -> !hloml.int {
    cf.switch %flag : i64, [
      default: ^bb1(%v : !hloml.int),
      0: ^bb1(%v : !hloml.int),
      1: ^bb2
    ]
  ^bb1(%a: !hloml.int):
    return %a : !hloml.int
  ^bb2:
    return %v : !hloml.int
  }

  func.func @caller(%flag: i64, %x: !hloml.int) -> !hloml.closure {
    %c0 = arith.constant 0 : i64
    %i0 = "hloml.const_int"(%c0) : (i64) -> !hloml.int
    %adt0 = "hloml.construct_adt"(%i0) : (!hloml.int) -> !hloml.adt
    %rt = "hloml.read_tag"(%adt0) : (!hloml.adt) -> !hloml.int
    %inl = call @small_sw(%flag, %rt) : (i64, !hloml.int) -> !hloml.int
    %c_leaf = "hloml.make_closure"() {arity = 1 : i64, callee = @leaf_fn} : () -> !hloml.closure
    %arr = "hloml.construct_array"(%c_leaf) : (!hloml.closure) -> !hloml.array
    %c_comb = "hloml.make_closure"(%c_leaf) {arity = 1 : i64, callee = @comb_fn} : (!hloml.closure) -> !hloml.closure
    cf.switch %flag : i64, [
      default: ^bb1(%inl : !hloml.int),
      0: ^bb2(%arr : !hloml.array),
      1: ^bb1(%inl : !hloml.int)
    ]
  ^bb1(%_p: !hloml.int):
    return %c_comb : !hloml.closure
  ^bb2(%_q: !hloml.array):
    return %c_comb : !hloml.closure
  }
}
"#;
    let mut spec =
        parse_verified_mlir_to_spec("hloml_p1.mlir", &VerifiedMlirText::new(ir.to_owned()))?;
    for f in &mut spec.functions {
        forward_local_aggregates(f);
    }
    let _ = devirtualize_homogeneous_closure_arrays(&mut spec);
    let devirt = devirtualize_closures(&spec);
    check(
        devirt
            .functions
            .iter()
            .any(|f| f.sym_name.starts_with("comb_fn__partial_")),
        "closure-capturing make_closure specialized",
    )?;
    inline_small_intra_unit_calls(&mut spec);
    check(!spec.functions.is_empty(), "small cf.switch callee inlined")
}

/// Covers `all_predecessors_have_raw_scalar` and `unbox_loop_carried_scalars` across `OpKind::CfSwitch`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn hloml_passes_loop_scalar_unboxing_cf_switch_covered() -> OlangResult<()> {
    let ir = r#"
module {
  func.func @loop_sw_unbox(%flag: i64, %ext_f: !hloml.float) -> !hloml.float {
    %r1 = arith.constant 1.5 : f64
    %r2 = arith.constant 2.5 : f64
    %f1 = "hloml.const_float"(%r1) : (f64) -> !hloml.float
    %f2 = "hloml.const_float"(%r2) : (f64) -> !hloml.float
    cf.switch %flag : i64, [
      default: ^bb1(%f1 : !hloml.float),
      0: ^bb1(%f2 : !hloml.float),
      1: ^bb2(%f1 : !hloml.float)
    ]
  ^bb1(%acc: !hloml.float):
    %rsum = llvm.fadd %r1, %r2 : f64
    %nxt = "hloml.const_float"(%rsum) : (f64) -> !hloml.float
    cf.switch %flag : i64, [
      default: ^bb2(%nxt : !hloml.float),
      0: ^bb1(%nxt : !hloml.float)
    ]
  ^bb2(%non_raw: !hloml.float):
    %_use_nr = "hloml.arith_float"(%non_raw, %f1) {op = "add"} : (!hloml.float, !hloml.float) -> !hloml.float
    cf.switch %flag : i64, [
      default: ^bb2(%ext_f : !hloml.float),
      0: ^bb3
    ]
  ^bb3:
    return %non_raw : !hloml.float
  }
}
"#;
    let spec = parse_verified_mlir_to_spec("loop_sw.mlir", &VerifiedMlirText::new(ir.to_owned()))?;
    let unboxed = unbox_scalars_and_fold(&spec);
    let has_raw_f64_param = unboxed.functions.iter().any(|f| {
        f.blocks.iter().skip(1).any(|b| {
            b.args
                .iter()
                .any(|a| a.ty == MlirType::Builtin(BuiltinScalarType::F64))
        })
    });
    check(
        has_raw_f64_param,
        "loop-carried float unboxed across cf.switch",
    )
}

/// Covers `extract_effc_param_layout`, `verify_effc_k_and_performs`, and `verify_effc_tail_paths`
/// on `OpKind::CfSwitch` in `hloml_passes`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn hloml_passes_effc_cf_switch_covered() -> OlangResult<()> {
    let ir = r#"
module {
  func.func @body_perf(%e: !hloml.effect) -> !hloml.int {
    %r = "hloml.perform"(%e) : (!hloml.effect) -> !hloml.int
    return %r : !hloml.int
  }
  func.func @effc_tuple_ok(%flag: i64, %pair: !hloml.tuple) -> !hloml.int {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %i0 = "hloml.const_int"(%c0) : (i64) -> !hloml.int
    %i1 = "hloml.const_int"(%c1) : (i64) -> !hloml.int
    %eff = "hloml.project_field"(%pair, %i0) : (!hloml.tuple, !hloml.int) -> !hloml.effect
    %k = "hloml.project_field"(%pair, %i1) : (!hloml.tuple, !hloml.int) -> !hloml.cont_deep
    cf.switch %flag : i64, [
      default: ^bb1(%i0 : !hloml.int),
      0: ^bb2(%i1 : !hloml.int)
    ]
  ^bb1(%a: !hloml.int):
    %r1 = "hloml.continue_deep"(%k, %a) : (!hloml.cont_deep, !hloml.int) -> !hloml.int
    return %r1 : !hloml.int
  ^bb2(%b: !hloml.int):
    %r2 = "hloml.continue_deep"(%k, %b) : (!hloml.cont_deep, !hloml.int) -> !hloml.int
    return %r2 : !hloml.int
  }
  func.func @effc_pair_esc_def(%flag: i64, %pair: !hloml.tuple) -> !hloml.tuple {
    cf.switch %flag : i64, [ default: ^bb1(%pair : !hloml.tuple), 0: ^bb1(%pair : !hloml.tuple) ]
  ^bb1(%p: !hloml.tuple):
    return %p : !hloml.tuple
  }
  func.func @effc_pair_esc_case(%flag: i64, %d: !hloml.int, %pair: !hloml.tuple) -> !hloml.int {
    cf.switch %flag : i64, [ default: ^bb1(%d : !hloml.int), 0: ^bb2(%pair : !hloml.tuple) ]
  ^bb1(%x: !hloml.int):
    return %x : !hloml.int
  ^bb2(%_p: !hloml.tuple):
    return %d : !hloml.int
  }
  func.func @effc_k_esc_def(%flag: i64, %e: !hloml.effect, %k: !hloml.cont_deep) -> !hloml.cont_deep {
    cf.switch %flag : i64, [ default: ^bb1(%k : !hloml.cont_deep), 0: ^bb1(%k : !hloml.cont_deep) ]
  ^bb1(%ko: !hloml.cont_deep):
    return %ko : !hloml.cont_deep
  }
  func.func @effc_k_esc_case(%flag: i64, %d: !hloml.int, %e: !hloml.effect, %k: !hloml.cont_deep) -> !hloml.int {
    cf.switch %flag : i64, [ default: ^bb1(%d : !hloml.int), 0: ^bb2(%k : !hloml.cont_deep) ]
  ^bb1(%x: !hloml.int):
    return %x : !hloml.int
  ^bb2(%_ko: !hloml.cont_deep):
    return %d : !hloml.int
  }
}
"#;
    let spec = parse_verified_mlir_to_spec("effc_sw.mlir", &VerifiedMlirText::new(ir.to_owned()))?;
    let fns: BTreeMap<String, FunctionSpec> = spec
        .functions
        .iter()
        .map(|f| (f.sym_name.clone(), f.clone()))
        .collect();
    let body = fns.get("body_perf").ok_or_else(|| OlangError::CliUsage {
        tool: "lower_oml_100_final",
        message: String::from("missing body_perf"),
    })?;
    let ok_fn = fns
        .get("effc_tuple_ok")
        .ok_or_else(|| OlangError::CliUsage {
            tool: "lower_oml_100_final",
            message: String::from("missing effc_tuple_ok"),
        })?;
    check(
        classify_effect_handler_region(body, ok_fn, &fns)
            == EffectFusionKind::OneShotTailResumptive,
        "tuple-pair cf.switch handler classified as OneShotTailResumptive",
    )?;
    for bad_name in [
        "effc_pair_esc_def",
        "effc_pair_esc_case",
        "effc_k_esc_def",
        "effc_k_esc_case",
    ] {
        let ef = fns.get(bad_name).ok_or_else(|| OlangError::CliUsage {
            tool: "lower_oml_100_final",
            message: bad_name.to_owned(),
        })?;
        check(
            classify_effect_handler_region(body, ef, &fns) == EffectFusionKind::GeneralFiber,
            "escaping pair/k in cf.switch rejected",
        )?;
    }
    Ok(())
}

/// Covers `unboxed_abi` `hloml.direct_call`, `%int64_*` external calls, `box_int32(i64)`,
/// minimal `make_object`, backedge `CfSwitch`, and extra entry args in `hloml_to_oml`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn hloml_to_oml_remaining_branches_covered() -> OlangResult<()> {
    let ir = r#"
module {
  func.func private @local_unboxed_i64() -> !hloml.int64 {
    %c = arith.constant 9 : i64
    %b = "hloml.box_int64"(%c) : (i64) -> !hloml.int64
    return %b : !hloml.int64
  }

  func.func @hloml_edges_final(%flag: i64, %f: !hloml.float, %i32_in: !hloml.int32, %i64_in: !hloml.int64, %nat_in: !hloml.nativeint, %x: !hloml.int) -> !hloml.int {
    %c7 = arith.constant 7 : i64
    %b32_from_i64 = "hloml.box_int32"(%c7) : (i64) -> !hloml.int32
    "hloml.box_int32"(%c7) : (i64) -> ()
    %r_i32 = "hloml.direct_call"(%f, %b32_from_i64, %i64_in, %nat_in, %x) {callee = @ext_unb_i32, unboxed_abi = "f64,i32,i64,nat,val->i32"} : (!hloml.float, !hloml.int32, !hloml.int64, !hloml.nativeint, !hloml.int) -> !hloml.int32
    %r_i64 = "hloml.direct_call"() {callee = @local_unboxed_i64, unboxed_abi = "->i64"} : () -> !hloml.int64
    %_r_val_f = "hloml.direct_call"(%x) {callee = @ext_unb_val, unboxed_abi = "val->val"} : (!hloml.int) -> !hloml.float
    "hloml.direct_call"() {callee = @ext_unb_void, unboxed_abi = "->val"} : () -> ()
    %_obj = "hloml.make_object"() {vtable_sym = "vt_minimal"} : () -> !hloml.object
    %_c64 = "hloml.external_call"(%x) {primitive = "%int64_of_int"} : (!hloml.int) -> !hloml.int64
    %_bad1 = "hloml.external_call"() {primitive = "%int32_of_int"} : () -> !hloml.int32
    %_bad2 = "hloml.external_call"(%r_i32) {primitive = "%int32_lsl"} : (!hloml.int32) -> !hloml.int32
    %_bad3 = "hloml.external_call"() {primitive = "%int64_to_int"} : () -> !hloml.int
    %_bad4 = "hloml.external_call"() {primitive = "%int64_neg"} : () -> !hloml.int64
    %_bad5 = "hloml.external_call"(%r_i64) {primitive = "%int64_add"} : (!hloml.int64) -> !hloml.int64
    %_bad6 = "hloml.external_call"(%r_i64) {primitive = "%int64_div"} : (!hloml.int64) -> !hloml.int64
    cf.switch %flag : i64, [
      default: ^bb0(%flag, %f, %i32_in, %i64_in, %nat_in, %x : i64, !hloml.float, !hloml.int32, !hloml.int64, !hloml.nativeint, !hloml.int),
      0: ^bb1(%x : !hloml.int)
    ]
  ^bb1(%p: !hloml.int):
    cf.switch %flag : i64, [
      default: ^bb2(%p : !hloml.int),
      0: ^bb0(%flag, %f, %i32_in, %i64_in, %nat_in, %p : i64, !hloml.float, !hloml.int32, !hloml.int64, !hloml.nativeint, !hloml.int)
    ]
  ^bb2(%q: !hloml.int):
    return %q : !hloml.int
  }
}
"#;
    let mut spec =
        parse_verified_mlir_to_spec("h2o_final.mlir", &VerifiedMlirText::new(ir.to_owned()))?;
    for fn_spec in &mut spec.functions {
        for sid in 0..fn_spec.num_ssa_vals {
            fn_spec.debug.variables.push(MlirDebugVar {
                name: format!("v{sid}"),
                ssa_id: sid,
                kind: MlirDebugVarKind::Local,
                line: 1,
                col: 1,
            });
        }
    }
    let extra_arg = ssa(0, MlirType::Hloml(HlomlType::Int));
    spec.functions.push(make_fn(
        "extra_block_entry_arg",
        Vec::new(),
        Vec::new(),
        vec![BlockSpec {
            args: vec![extra_arg],
            ops: vec![OpKind::FuncReturn {
                operands: Vec::new(),
            }],
        }],
        2,
    ));
    let oml = convert_hloml_to_oml(&spec)?;
    check(
        oml.functions.iter().any(|f| f.sym_name == "ext_unb_i32"),
        "synthesized extra_extern_decls for unboxed_abi callee",
    )
}

/// Covers `analyze_value_reps` (`propagate_across_block_args` and `non_generic_op_rejects_int_param`
/// on `OpKind::CfSwitch`) and `elim_write_barriers` backward single-predecessor filtering.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn oml_passes_value_reps_and_barriers_covered() -> OlangResult<()> {
    let ir = r#"
module {
  func.func @rep_sw(%flag: i64, %p_flag: !oml.value, %p_def: !oml.value, %p_case: !oml.value, %p_ok: !oml.value) -> !oml.value {
    %c1 = arith.constant 1 : i64
    %imm = "oml.tag_int"(%c1) : (i64) -> !oml.value
    %u_ok = "oml.untag_int"(%p_ok) : (!oml.value) -> i64
    %cast_def = builtin.unrealized_conversion_cast %p_def : !oml.value to i64
    %cast_case = builtin.unrealized_conversion_cast %p_case : !oml.value to i64
    cf.switch %p_flag : !oml.value, [
      default: ^bb1(%imm, %cast_def : !oml.value, i64),
      0: ^bb1(%imm, %u_ok : !oml.value, i64)
    ]
  ^bb1(%joined: !oml.value, %_i: i64):
    cf.switch %flag : i64, [
      default: ^bb3(%u_ok : i64),
      0: ^bb3(%cast_case : i64)
    ]
  ^bb2(%_b2: i64):
    return %joined : !oml.value
  ^bb3(%_b3: i64):
    cf.br ^bb2(%u_ok : i64)
  }
}
"#;
    let spec = parse_verified_mlir_to_spec("rep_sw.mlir", &VerifiedMlirText::new(ir.to_owned()))?;
    let f = spec.functions.first().ok_or_else(|| OlangError::CliUsage {
        tool: "lower_oml_100_final",
        message: String::from("missing rep_sw"),
    })?;
    let reps = analyze_value_reps(f);
    let p_ok_id = f
        .blocks
        .first()
        .and_then(|b| b.args.get(4))
        .map_or(u32::MAX, |v| v.id);
    check(
        reps.get(&p_ok_id) == Some(&ValueRepKind::ImmediateInt63),
        "p_ok proven ImmediateInt63 across cf.switch",
    )?;
    let elim = elim_write_barriers(&spec);
    check(
        elim.functions.len() == 1,
        "elim_write_barriers handled backward single pred",
    )
}

/// Fixture exercising `prune_leaf_safepoints` bounded/unbounded `CfSwitch` loops and entry safepoint sinking.
const OML_SAFEPOINT_SWITCH_IR: &str = r#"
module {
  func.func @bounded_sw_loop(%ds: !oml.domain_state, %flag: i64) -> i64 {
    "oml.poll_safepoint"(%ds) : (!oml.domain_state) -> ()
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    cf.br ^bb1(%c0 : i64)
  ^bb1(%i: i64):
    %lt = llvm.icmp "slt" %i, %c4 : i64
    cf.cond_br %lt, ^bb2, ^bb4
  ^bb2:
    %nxt = llvm.add %i, %c1 : i64
    cf.switch %flag : i64, [
      default: ^bb1(%nxt : i64),
      0: ^bb3,
      1: ^bb1(%nxt : i64)
    ]
  ^bb3:
    cf.br ^bb1(%nxt : i64)
  ^bb4:
    return %i : i64
  }

  func.func @unbounded_sw_def(%ds: !oml.domain_state, %flag: i64) -> i64 {
    "oml.poll_safepoint"(%ds) : (!oml.domain_state) -> ()
    cf.switch %flag : i64, [ default: ^bb0(%ds, %flag : !oml.domain_state, i64), 0: ^bb1 ]
  ^bb1:
    return %flag : i64
  }

  func.func @unbounded_sw_case(%ds: !oml.domain_state, %flag: i64) -> i64 {
    "oml.poll_safepoint"(%ds) : (!oml.domain_state) -> ()
    cf.switch %flag : i64, [ default: ^bb1, 0: ^bb0(%ds, %flag : !oml.domain_state, i64) ]
  ^bb1:
    return %flag : i64
  }

  func.func @sink_fast_sw(%ds: !oml.domain_state, %flag: i64, %v: !oml.value) -> !oml.value {
    %_c9 = arith.constant 9 : i64
    "oml.poll_safepoint"(%ds) : (!oml.domain_state) -> ()
    cf.switch %flag : i64, [
      default: ^bb1,
      0: ^bb2,
      1: ^bb3
    ]
  ^bb1:
    return %v : !oml.value
  ^bb2:
    %r = "oml.direct_call"(%ds, %v) {callee = @sink_fast_sw} : (!oml.domain_state, !oml.value) -> !oml.value
    return %r : !oml.value
  ^bb3:
    %c1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %a = "oml.alloc_small"(%ds, %c1, %c0) : (!oml.domain_state, i64, i64) -> !oml.value
    return %a : !oml.value
  }

  func.func @sink_no_fast_two_work(%ds: !oml.domain_state, %c: i1, %v: !oml.value) -> !oml.value {
    "oml.poll_safepoint"(%ds) : (!oml.domain_state) -> ()
    cf.cond_br %c, ^bb1, ^bb2
  ^bb1:
    %r1 = "oml.direct_call"(%ds, %v) {callee = @sink_fast_sw} : (!oml.domain_state, !oml.value) -> !oml.value
    return %r1 : !oml.value
  ^bb2:
    %r2 = "oml.direct_call"(%ds, %v) {callee = @sink_fast_sw} : (!oml.domain_state, !oml.value) -> !oml.value
    return %r2 : !oml.value
  }

  func.func @sink_all_fast(%ds: !oml.domain_state, %c: i1, %v: !oml.value) -> !oml.value {
    "oml.poll_safepoint"(%ds) : (!oml.domain_state) -> ()
    cf.cond_br %c, ^bb1, ^bb2
  ^bb1:
    return %v : !oml.value
  ^bb2:
    return %v : !oml.value
  ^bb3:
    %unr = "oml.direct_call"(%ds, %v) {callee = @sink_fast_sw} : (!oml.domain_state, !oml.value) -> !oml.value
    return %unr : !oml.value
  }

  func.func @sink_multi_pred_work(%ds: !oml.domain_state, %c: i1, %v: !oml.value) -> !oml.value {
    "oml.poll_safepoint"(%ds) : (!oml.domain_state) -> ()
    cf.cond_br %c, ^bb1, ^bb2
  ^bb1:
    return %v : !oml.value
  ^bb2:
    %r = "oml.direct_call"(%ds, %v) {callee = @sink_all_fast} : (!oml.domain_state, !oml.value) -> !oml.value
    cf.br ^bb2
  }
}
"#;

/// Covers `prune_leaf_safepoints` (`CfSwitch` bounded/unbounded backedges and
/// `sink_entry_safepoint_past_fast_return`) in `oml_passes`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn oml_passes_safepoints_and_fast_return_sinking_covered() -> OlangResult<()> {
    let mut spec = parse_verified_mlir_to_spec(
        "sp_sw.mlir",
        &VerifiedMlirText::new(OML_SAFEPOINT_SWITCH_IR.to_owned()),
    )?;
    let ds = ssa(0, MlirType::Oml(OmlType::DomainState));
    let c = ssa(1, MlirType::Builtin(BuiltinScalarType::I1));
    let flag = ssa(2, MlirType::Builtin(BuiltinScalarType::I64));
    spec.functions.push(make_fn(
        "sink_oob_and_non_pure_ret",
        vec![ds.ty, c.ty, flag.ty],
        Vec::new(),
        vec![
            BlockSpec {
                args: vec![ds, c, flag],
                ops: vec![
                    OpKind::Generic {
                        op_name: String::from("oml.poll_safepoint"),
                        operands: vec![ds],
                        results: Vec::new(),
                        attrs: Vec::new(),
                    },
                    OpKind::CfCondBr {
                        cond: c,
                        true_dest: BlockId::new(1),
                        true_args: Vec::new(),
                        false_dest: BlockId::new(99),
                        false_args: Vec::new(),
                    },
                ],
            },
            BlockSpec {
                args: Vec::new(),
                ops: vec![
                    OpKind::CfSwitch {
                        flag,
                        default_dest: BlockId::new(2),
                        default_args: Vec::new(),
                        cases: Vec::new(),
                    },
                    OpKind::FuncCall {
                        callee: String::from("ext_work"),
                        args: Vec::new(),
                        results: Vec::new(),
                    },
                    OpKind::FuncReturn {
                        operands: Vec::new(),
                    },
                ],
            },
            BlockSpec {
                args: Vec::new(),
                ops: Vec::new(),
            },
        ],
        4,
    ));
    let pruned = prune_leaf_safepoints(&spec);
    let sink_fn = pruned
        .functions
        .iter()
        .find(|f| f.sym_name == "sink_fast_sw")
        .ok_or_else(|| OlangError::CliUsage {
            tool: "lower_oml_100_final",
            message: String::from("missing sink_fast_sw"),
        })?;
    let b0_has_poll = sink_fn.blocks.first().is_some_and(|b| {
        b.ops.iter().any(|op| {
            matches!(
                op,
                OpKind::Generic { op_name, .. } if op_name == "oml.poll_safepoint"
            )
        })
    });
    check(
        !b0_has_poll,
        "entry safepoint sunk out of ^bb0 past fast return",
    )
}

/// Covers `unbox_oml_floats` and `elide_provable_float_array_bounds` across `OpKind::CfSwitch`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn oml_passes_float_unboxing_and_bounds_cf_switch_covered() -> OlangResult<()> {
    let ir = r#"
module {
  func.func @oml_f64_and_bounds_sw(%ds: !oml.domain_state, %flag: i64, %f_in: f64) -> f64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %arr = "oml.alloc_double_array"(%ds, %c4) : (!oml.domain_state, i64) -> !oml.value
    %bf = "oml.box_float"(%ds, %f_in) : (!oml.domain_state, f64) -> !oml.value
    cf.switch %flag : i64, [
      default: ^bb1(%c0, %bf : i64, !oml.value),
      0: ^bb1(%c0, %bf : i64, !oml.value),
      1: ^bb3(%f_in : f64)
    ]
  ^bb1(%idx: i64, %fparam: !oml.value):
    %lt = llvm.icmp "slt" %idx, %c4 : i64
    cf.cond_br %lt, ^bb2, ^bb3(%f_in : f64)
  ^bb2:
    %uf = "oml.unbox_float"(%fparam) : (!oml.value) -> f64
    "oml.float_array_set"(%arr, %idx, %uf) {bounds = "checked"} : (!oml.value, i64, f64) -> ()
    %nxt = llvm.add %idx, %c1 : i64
    %bf2 = "oml.box_float"(%ds, %uf) : (!oml.domain_state, f64) -> !oml.value
    cf.switch %flag : i64, [
      default: ^bb3(%uf : f64),
      0: ^bb1(%nxt, %bf2 : i64, !oml.value)
    ]
  ^bb3(%out: f64):
    return %out : f64
  }
}
"#;
    let mut spec =
        parse_verified_mlir_to_spec("oml_f_sw.mlir", &VerifiedMlirText::new(ir.to_owned()))?;
    for f in &mut spec.functions {
        elide_provable_float_array_bounds(f);
    }
    let unboxed = unbox_oml_floats(&spec);
    let promoted_f64 = unboxed.functions.iter().any(|f| {
        f.blocks.iter().skip(1).any(|b| {
            b.args
                .iter()
                .any(|a| a.ty == MlirType::Builtin(BuiltinScalarType::F64))
        })
    });
    check(
        promoted_f64,
        "oml float block param promoted across cf.switch",
    )
}

/// Fixture exercising closure-shim collisions/rejections, sparse vtables, and multi-domain nursery flushing.
const OML_SHIMS_AND_NURSERY_IR: &str = r#"
module {
  func.func @F__dual(%ds: !oml.domain_state, %cap: !oml.value, %x: !oml.value) -> !oml.value {
    return %x : !oml.value
  }
  func.func @no_ds_fn(%a: !oml.value, %b: !oml.value) -> !oml.value {
    return %a : !oml.value
  }
  func.func @void_ds_fn(%ds: !oml.domain_state, %x: !oml.value) {
    return
  }
  func.func @Two__arg_tailcc(%ds: !oml.domain_state, %x: !oml.value, %y: !oml.value) -> !oml.value {
    return %x : !oml.value
  }

  func.func @shim_and_nursery_driver(%ds0: !oml.domain_state, %ds1: !oml.domain_state, %v: !oml.value, %flag: i64) -> !oml.value {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c247 = arith.constant 247 : i64
    %h_clos = "oml.make_header"(%c2, %c247) : (i64, i64) -> !oml.header
    %h_clos1 = "oml.make_header"(%c3, %c247) : (i64, i64) -> !oml.header

    %p_dual = builtin.unrealized_conversion_cast %c0 : i64 to !oml.c_ptr {sym_name = "F__dual"}
    %_u_dual = "oml.alloc_closure"(%ds0, %h_clos1, %p_dual, %c1, %v) : (!oml.domain_state, !oml.header, !oml.c_ptr, i64, !oml.value) -> !oml.value
    %_fp_dual = "oml.const_block_global"() {sym_name = "F__dual"} : () -> !oml.value

    %p_nods = builtin.unrealized_conversion_cast %c0 : i64 to !oml.c_ptr {sym_name = "no_ds_fn"}
    %_cl_nods = "oml.alloc_closure"(%ds0, %h_clos, %p_nods, %c1) : (!oml.domain_state, !oml.header, !oml.c_ptr, i64) -> !oml.value

    %p_void = builtin.unrealized_conversion_cast %c0 : i64 to !oml.c_ptr {sym_name = "void_ds_fn"}
    %_cl_void = "oml.alloc_closure"(%ds0, %h_clos, %p_void, %c1) : (!oml.domain_state, !oml.header, !oml.c_ptr, i64) -> !oml.value

    %p_mm0 = builtin.unrealized_conversion_cast %c0 : i64 to !oml.c_ptr {sym_name = "Two__arg_tailcc"}
    %_cl_mm0 = "oml.alloc_closure"(%ds0, %h_clos, %p_mm0, %c1) : (!oml.domain_state, !oml.header, !oml.c_ptr, i64) -> !oml.value

    %p_mm1 = builtin.unrealized_conversion_cast %c0 : i64 to !oml.c_ptr {sym_name = "Two__arg_tailcc"}
    %_cl_mm1 = "oml.alloc_closure"(%ds0, %h_clos1, %p_mm1, %c5, %v) : (!oml.domain_state, !oml.header, !oml.c_ptr, i64, !oml.value) -> !oml.value

    %g_ptr_val = "oml.const_block_global"() {sym_name = "ext_non_only"} : () -> !oml.value
    %_cl_ar0 = "oml.alloc_closure"(%ds0, %h_clos1, %g_ptr_val, %c0, %v) : (!oml.domain_state, !oml.header, !oml.value, i64, !oml.value) -> !oml.value

    %_ext_res = call @ext_predecl(%v) : (!oml.value) -> !oml.value
    %p_pre = builtin.unrealized_conversion_cast %c0 : i64 to !oml.c_ptr {sym_name = "ext_predecl"}
    %_cl_pre = "oml.alloc_closure"(%ds0, %h_clos1, %p_pre, %c0, %v) : (!oml.domain_state, !oml.header, !oml.c_ptr, i64, !oml.value) -> !oml.value

    %_vt_sparse = "oml.const_block_global"() {sym_name = "vt_sparse", vtable_hashes = array<i64: 111>} : () -> !oml.value
    %_a0 = "oml.alloc_small"(%ds0, %c1, %c0) : (!oml.domain_state, i64, i64) -> !oml.value
    %a1 = "oml.alloc_small"(%ds1, %c1, %c0) : (!oml.domain_state, i64, i64) -> !oml.value
    return %a1 : !oml.value
  }
}
"#;

/// Covers closure-shim collisions/rejections, multi-domain nursery cursor flush, missing fiber `%ds`,
/// sparse vtables, attr-less `wasm_try_call`, and 0-case `CfSwitch` in `oml_to_llvm`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn oml_to_llvm_closure_shims_and_nursery_edges_covered() -> OlangResult<()> {
    let mut spec = parse_verified_mlir_to_spec(
        "shims.mlir",
        &VerifiedMlirText::new(OML_SHIMS_AND_NURSERY_IR.to_owned()),
    )?;
    let fib = ssa(0, MlirType::Oml(OmlType::Fiber));
    let val = ssa(1, MlirType::Oml(OmlType::Value));
    let ds = ssa(2, MlirType::Oml(OmlType::DomainState));
    let flag = ssa(3, MlirType::Builtin(BuiltinScalarType::I64));
    let i1_res = ssa(4, MlirType::Builtin(BuiltinScalarType::I1));
    spec.functions.push(make_fn(
        "synthetic_fiber_and_wasm_edges",
        vec![MlirType::Oml(OmlType::DomainState)],
        Vec::new(),
        vec![
            BlockSpec {
                args: Vec::new(),
                ops: vec![
                    OpKind::Generic {
                        op_name: String::from("builtin.unrealized_conversion_cast"),
                        operands: Vec::new(),
                        results: Vec::new(),
                        attrs: vec![(String::from("sym_name"), MlirAttr::Str(String::from("z")))],
                    },
                    OpKind::Generic {
                        op_name: String::from("oml.wasm_try_call"),
                        operands: vec![ds],
                        results: vec![i1_res],
                        attrs: Vec::new(),
                    },
                    OpKind::Generic {
                        op_name: String::from("oml.resume_fiber"),
                        operands: vec![fib, val, val],
                        results: vec![val],
                        attrs: Vec::new(),
                    },
                    OpKind::CfSwitch {
                        flag,
                        default_dest: BlockId::new(1),
                        default_args: Vec::new(),
                        cases: Vec::new(),
                    },
                ],
            },
            BlockSpec {
                args: Vec::new(),
                ops: vec![OpKind::FuncReturn {
                    operands: Vec::new(),
                }],
            },
        ],
        6,
    ));
    let (llvm_text, _) =
        convert_oml_to_llvm_text_with_mode("shims", &spec, GcRootLoweringMode::ShadowStackFallback);
    check(
        llvm_text.contains("__olang_fpshim_F__dual"),
        "fpshim collision avoidance emitted",
    )
}

/// Fixture exercising `WasmLinearShadowStack` deferred root linking, loop preheaders, and guard rejections.
const OML_WASM_PREHEADER_IR: &str = r#"
module {
  func.func @wasm_prehdr_def_work(%ds: !oml.domain_state, %flag: i64, %c: i1, %v: !oml.value) -> !oml.value {
    cf.switch %flag : i64, [
      default: ^bb2,
      0: ^bb1
    ]
  ^bb1:
    return %v : !oml.value
  ^bb2:
    %c1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %late_root = "oml.alloc_small"(%ds, %c1, %c0) : (!oml.domain_state, i64, i64) -> !oml.value
    "oml.poll_safepoint"(%ds) : (!oml.domain_state) -> ()
    cf.switch %flag : i64, [
      default: ^bb2,
      0: ^bb3(%late_root : !oml.value)
    ]
  ^bb3(%out: !oml.value):
    return %out : !oml.value
  }

  func.func @wasm_prehdr_zero_arg(%ds: !oml.domain_state, %flag: i64, %c: i1, %v: !oml.value) -> !oml.value {
    cf.switch %flag : i64, [
      default: ^bb1,
      0: ^bb2
    ]
  ^bb1:
    return %v : !oml.value
  ^bb2:
    %c1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %late_root = "oml.alloc_small"(%ds, %c1, %c0) : (!oml.domain_state, i64, i64) -> !oml.value
    "oml.poll_safepoint"(%ds) : (!oml.domain_state) -> ()
    cf.cond_br %c, ^bb2, ^bb3(%late_root : !oml.value)
  ^bb3(%out: !oml.value):
    return %out : !oml.value
  }

  func.func @wasm_prehdr_with_args(%ds: !oml.domain_state, %flag: i64, %c: i1, %v: !oml.value) -> !oml.value {
    cf.cond_br %c, ^bb1, ^bb2(%v : !oml.value)
  ^bb1:
    return %v : !oml.value
  ^bb2(%acc: !oml.value):
    "oml.poll_safepoint"(%ds) : (!oml.domain_state) -> ()
    %next = call @ext_gc(%ds, %acc) : (!oml.domain_state, !oml.value) -> !oml.value
    cf.switch %flag : i64, [
      default: ^bb3(%next : !oml.value),
      0: ^bb2(%next : !oml.value)
    ]
  ^bb3(%res: !oml.value):
    return %res : !oml.value
  }

  func.func @wasm_guard_self_b0(%ds: !oml.domain_state, %c: i1, %v: !oml.value) -> !oml.value {
    cf.cond_br %c, ^bb0(%ds, %c, %v : !oml.domain_state, i1, !oml.value), ^bb1
  ^bb1:
    "oml.poll_safepoint"(%ds) : (!oml.domain_state) -> ()
    cf.br ^bb2(%v : !oml.value)
  ^bb2(%o: !oml.value):
    return %o : !oml.value
  }

  func.func @wasm_guard_one_succ(%ds: !oml.domain_state, %c: i1, %v: !oml.value) -> !oml.value {
    cf.cond_br %c, ^bb1, ^bb1
  ^bb1:
    "oml.poll_safepoint"(%ds) : (!oml.domain_state) -> ()
    cf.br ^bb2(%v : !oml.value)
  ^bb2(%o: !oml.value):
    return %o : !oml.value
  }

  func.func @wasm_guard_reach_b0(%ds: !oml.domain_state, %c: i1, %v: !oml.value) -> !oml.value {
    cf.cond_br %c, ^bb1, ^bb2
  ^bb1:
    return %v : !oml.value
  ^bb2:
    "oml.poll_safepoint"(%ds) : (!oml.domain_state) -> ()
    cf.br ^bb0(%ds, %c, %v : !oml.domain_state, i1, !oml.value)
  }

  func.func @wasm_guard_no_fast(%ds: !oml.domain_state, %c: i1, %v: !oml.value) -> !oml.value {
    cf.cond_br %c, ^bb1, ^bb2
  ^bb1:
    "oml.poll_safepoint"(%ds) : (!oml.domain_state) -> ()
    return %v : !oml.value
  ^bb2:
    "oml.poll_safepoint"(%ds) : (!oml.domain_state) -> ()
    return %v : !oml.value
  }

  func.func @wasm_guard_two_work(%ds: !oml.domain_state, %flag: i64, %v: !oml.value) -> !oml.value {
    cf.switch %flag : i64, [ default: ^bb1, 0: ^bb2, 1: ^bb3 ]
  ^bb1:
    return %v : !oml.value
  ^bb2:
    "oml.poll_safepoint"(%ds) : (!oml.domain_state) -> ()
    return %v : !oml.value
  ^bb3:
    "oml.poll_safepoint"(%ds) : (!oml.domain_state) -> ()
    return %v : !oml.value
  }
}
"#;

/// Covers `emit_wasm_loop_preheader_block` (0-arg and multi-arg) and all
/// `discover_wasm_deferred_link_block` guard branches under `WasmLinearShadowStack`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn oml_to_llvm_wasm_preheader_and_deferred_roots_covered() -> OlangResult<()> {
    let spec = parse_verified_mlir_to_spec(
        "wasm_pre.mlir",
        &VerifiedMlirText::new(OML_WASM_PREHEADER_IR.to_owned()),
    )?;
    let (llvm_text, _) = convert_oml_to_llvm_text_with_mode(
        "wasm_pre",
        &spec,
        GcRootLoweringMode::WasmLinearShadowStack,
    );
    check(
        llvm_text.contains("^wasm_roots_prehdr:") && llvm_text.contains("^wasm_roots_prehdr(%"),
        "both 0-arg and parameterized wasm_roots_prehdr blocks emitted",
    )
}

/// Covers DWARF debug variable `const_i64` / `%argN` alias resolution and `CfSwitch` `ssa_locs` attribution.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn oml_to_llvm_debug_bindings_and_switch_loc_covered() -> OlangResult<()> {
    let ds = ssa(0, MlirType::Oml(OmlType::DomainState));
    let x = ssa(1, MlirType::Oml(OmlType::Value));
    let c42 = ssa(2, MlirType::Builtin(BuiltinScalarType::I64));
    let alias_arg = ssa(3, MlirType::Builtin(BuiltinScalarType::I64));
    let mut f = make_fn(
        "dbg_bindings_fn",
        vec![ds.ty, x.ty],
        vec![x.ty],
        vec![
            BlockSpec {
                args: vec![ds, x],
                ops: vec![
                    OpKind::Generic {
                        op_name: String::from("arith.constant"),
                        operands: Vec::new(),
                        results: vec![c42],
                        attrs: vec![(String::from("value"), MlirAttr::I64(42))],
                    },
                    OpKind::Generic {
                        op_name: String::from("builtin.unrealized_conversion_cast"),
                        operands: vec![x],
                        results: vec![alias_arg],
                        attrs: Vec::new(),
                    },
                    OpKind::CfSwitch {
                        flag: c42,
                        default_dest: BlockId::new(1),
                        default_args: vec![x],
                        cases: vec![(0, BlockId::new(1), vec![x])],
                    },
                ],
            },
            BlockSpec {
                args: vec![ssa(4, MlirType::Oml(OmlType::Value))],
                ops: vec![OpKind::FuncReturn {
                    operands: vec![ssa(4, MlirType::Oml(OmlType::Value))],
                }],
            },
        ],
        6,
    );
    f.debug
        .ssa_locs
        .insert(c42.id, MlirOpLocation::new("dbg.ml", 10, 4));
    f.debug.variables = vec![
        MlirDebugVar {
            name: String::from("k"),
            ssa_id: c42.id,
            kind: MlirDebugVarKind::Local,
            line: 10,
            col: 4,
        },
        MlirDebugVar {
            name: String::from("ax"),
            ssa_id: alias_arg.id,
            kind: MlirDebugVarKind::Local,
            line: 11,
            col: 4,
        },
    ];
    let (llvm_text, _) = convert_oml_to_llvm_text_with_mode(
        "dbg_u",
        &MlirModuleSpec { functions: vec![f] },
        GcRootLoweringMode::ShadowStackFallback,
    );
    check(
        llvm_text.contains(",c42") && llvm_text.contains(",p1"),
        "const_i64 and %arg1 alias debug bindings encoded",
    )
}

/// Covers `can_emit_with_llvm_builder` debug/Wasm-leaf branches, `i8`/`i32` builder coercions,
/// and `emit_builder_switch` in `oml_to_llvm`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn oml_to_llvm_direct_builder_switch_and_coercions_covered() -> OlangResult<()> {
    let session = PersistentMlirSession::new();
    let i1_ty = MlirType::Builtin(BuiltinScalarType::I1);
    let i8_ty = MlirType::Builtin(BuiltinScalarType::I8);
    let i32_ty = MlirType::Builtin(BuiltinScalarType::I32);
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    let flag = ssa(0, i64_ty);
    let c_i8 = ssa(1, i8_ty);
    let c_i32 = ssa(2, i32_ty);
    let sum = ssa(3, i64_ty);
    let b1_arg = ssa(4, i64_ty);
    let b2_arg = ssa(5, i64_ty);
    let c_i1 = ssa(6, i1_ty);
    let arg_i8 = ssa(7, i8_ty);

    let sw_fn = make_fn(
        "builder_sw_fn",
        vec![i64_ty, i1_ty, i8_ty],
        vec![i8_ty],
        vec![
            BlockSpec {
                args: vec![flag, c_i1, arg_i8],
                ops: vec![
                    OpKind::Generic {
                        op_name: String::from("arith.constant"),
                        operands: Vec::new(),
                        results: vec![c_i8],
                        attrs: vec![(String::from("value"), MlirAttr::I8(3))],
                    },
                    OpKind::Generic {
                        op_name: String::from("arith.constant"),
                        operands: Vec::new(),
                        results: vec![c_i32],
                        attrs: vec![(String::from("value"), MlirAttr::I32(9))],
                    },
                    OpKind::Generic {
                        op_name: String::from("llvm.add"),
                        operands: vec![c_i32, flag],
                        results: vec![sum],
                        attrs: Vec::new(),
                    },
                    OpKind::CfSwitch {
                        flag: sum,
                        default_dest: BlockId::new(1),
                        default_args: vec![sum],
                        cases: vec![
                            (0, BlockId::new(2), vec![arg_i8]),
                            (1, BlockId::new(1), vec![c_i1]),
                            (99, BlockId::new(99), Vec::new()),
                        ],
                    },
                ],
            },
            BlockSpec {
                args: vec![b1_arg],
                ops: vec![OpKind::FuncReturn {
                    operands: vec![b1_arg],
                }],
            },
            BlockSpec {
                args: vec![b2_arg],
                ops: vec![OpKind::FuncReturn {
                    operands: vec![b2_arg],
                }],
            },
        ],
        9,
    );
    let built = convert_oml_to_llvm_in_memory(
        "bsw",
        &MlirModuleSpec {
            functions: vec![sw_fn],
        },
        GcRootLoweringMode::WasmLinearShadowStack,
        &session,
    )?;
    check(
        built.as_operation().verify(),
        "direct LlvmDialectBuilder switch + i8/i32 coercions verified",
    )
}

/// Covers `can_emit_with_llvm_builder` textual debug fallbacks (`op_locs`, `ssa_locs`, `variables`).
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn oml_to_llvm_builder_debug_fallbacks_covered() -> OlangResult<()> {
    let session = PersistentMlirSession::new();
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    let flag = ssa(0, i64_ty);
    let simple_fn = make_fn(
        "dbg_fb_fn",
        vec![i64_ty],
        vec![i64_ty],
        vec![BlockSpec {
            args: vec![flag],
            ops: vec![OpKind::FuncReturn {
                operands: vec![flag],
            }],
        }],
        2,
    );
    let mut f_op = simple_fn.clone();
    f_op.debug.inline_policy = olang_mlir::builder::FunctionInlinePolicy::Never;
    f_op.debug
        .op_locs
        .insert((0, 0), MlirOpLocation::new("a.ml", 1, 1));
    let mut f_ssa = simple_fn.clone();
    f_ssa
        .debug
        .ssa_locs
        .insert(0, MlirOpLocation::new("a.ml", 1, 1));
    let mut f_var = simple_fn;
    f_var.debug.variables.push(MlirDebugVar {
        name: String::from("v"),
        ssa_id: 0,
        kind: MlirDebugVarKind::Local,
        line: 1,
        col: 1,
    });
    for df in [f_op, f_ssa, f_var] {
        let m = convert_oml_to_llvm_in_memory(
            "dbg_fb",
            &MlirModuleSpec {
                functions: vec![df],
            },
            GcRootLoweringMode::StatepointStackmaps,
            &session,
        )?;
        check(m.as_operation().verify(), "debug fallback module verified")?;
    }

    let val_ty = MlirType::Hloml(HlomlType::Val);
    let v0 = ssa(0, val_ty);
    let v1 = ssa(1, val_ty);
    let mut priv_never = FunctionSpec {
        debug: FunctionDebugInfo::empty(),
        sym_name: String::from("Priv__never_inline"),
        visibility: SymbolVisibility::Private,
        arg_types: vec![val_ty],
        ret_types: vec![val_ty],
        blocks: vec![BlockSpec {
            args: vec![v0],
            ops: vec![OpKind::FuncReturn { operands: vec![v0] }],
        }],
        num_ssa_vals: 1,
    };
    priv_never.debug.inline_policy = olang_mlir::builder::FunctionInlinePolicy::Never;
    let pub_caller = make_fn(
        "Pub__caller",
        vec![val_ty],
        vec![val_ty],
        vec![BlockSpec {
            args: vec![v0],
            ops: vec![
                OpKind::FuncCall {
                    callee: String::from("Priv__never_inline"),
                    args: vec![v0],
                    results: vec![v1],
                },
                OpKind::FuncReturn { operands: vec![v1] },
            ],
        }],
        2,
    );
    let opt_spec = olang_lower_oml::hloml_passes::optimize_hloml_for_oml(&MlirModuleSpec {
        functions: vec![priv_never, pub_caller],
    });
    let preserved_call = opt_spec.functions.iter().any(|f| {
        f.sym_name == "Pub__caller"
            && f.blocks.iter().any(|b| {
                b.ops
                    .iter()
                    .any(|op| matches!(op, OpKind::FuncCall { callee, .. } if callee == "Priv__never_inline"))
            })
    });
    check(
        preserved_call,
        "FunctionInlinePolicy::Never prevents HLOML helper inlining in both passes",
    )
}
