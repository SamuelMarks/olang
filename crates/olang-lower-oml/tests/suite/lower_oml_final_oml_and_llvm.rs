// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Final branch coverage for `oml_passes` (`CfSwitch` safepoints/floats) and `oml_to_llvm` lowering.

use melior::ir::operation::OperationLike;
use olang_error::{OlangError, OlangResult};
use olang_lower_oml::{
    GcRootLoweringMode,
    mlir_parser::parse_verified_mlir_to_spec,
    oml_passes::{elide_provable_float_array_bounds, prune_leaf_safepoints, unbox_oml_floats},
    oml_to_llvm::{convert_oml_to_llvm_in_memory, convert_oml_to_llvm_text_with_mode},
};
use olang_mlir::{
    PersistentMlirSession, VerifiedMlirText,
    builder::{
        BlockId, BlockSpec, BuiltinScalarType, FunctionDebugInfo, FunctionSpec, HlomlType,
        MlirAttr, MlirDebugVar, MlirDebugVarKind, MlirModuleSpec, MlirOpLocation, MlirType,
        OmlType, OpKind, SymbolVisibility,
    },
};

use super::lower_oml_final_parser_and_hloml::{check, make_fn, ssa};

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
