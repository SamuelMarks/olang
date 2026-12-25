// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! 100% function, line, and branch coverage suite for pure-Rust [`MlirSpecTextPrinter`].

use olang_error::{OlangError, OlangResult};
use olang_mlir::{
    HLOML_IRDL_SPEC, LineRange, MlirBackendPort, MlirEngine, MlirSpecTextPrinter, OML_IRDL_SPEC,
    Unregistered,
    builder::{
        AttrFlag, BlockId, BlockSpec, BuiltinScalarType, FunctionBuilder, FunctionDebugInfo,
        FunctionSpec, HlomlType, MlirAttr, MlirModuleBuilder, MlirModuleSpec, MlirOpLocation,
        MlirType, OmlType, OpKind, SsaVal, SymbolVisibility,
    },
    escape_mlir_string, format_mlir_attr, format_mlir_loc, outermost_source_line, resolve_op_loc,
};

/// Non-panicking boolean assertion helper for `spec_printer_coverage`.
///
/// # Arguments
/// * `cond` - Expected `true` condition.
/// * `msg` - Failure diagnostic message.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `!cond`.
fn ensure(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "spec_printer_coverage",
            message: msg.to_owned(),
        })
    }
}

/// Covers [`LineRange`], [`MlirAttr`] formatting, string escaping, `loc(...)` chains, and [`MlirBackendPort`] methods.
///
/// # Errors
/// Returns [`OlangError`] if any printer helper or backend port method misbehaves.
#[test]
fn line_ranges_attrs_locations_and_backend_port_cover_all_branches() -> OlangResult<()> {
    ensure(ensure(false, "probe").is_err(), "probe must fail")?;

    let mut range = LineRange::single(0);
    ensure(range.start_line == 1 && range.end_line == 1, "clamped to 1")?;
    range.extend_to(5);
    range.extend_to(3);
    let mut hi_range = LineRange::single(10);
    hi_range.extend_to(4);
    hi_range.extend_to(8);
    ensure(
        range.start_line == 1
            && range.end_line == 5
            && hi_range.start_line == 4
            && hi_range.end_line == 10,
        "LineRange::extend_to must expand lower and upper bounds",
    )?;

    let esc = escape_mlir_string("a\\b\"c\nd\te");
    ensure(esc == "\"a\\\\b\\\"c\\nd\\te\"", "escape_mlir_string")?;

    let leaf = MlirOpLocation::new("inner.ml", 3, 2);
    let caller = MlirOpLocation::new("main.ml", 14, 7);
    let inlined = leaf.with_outer_inlined_at(&caller);
    ensure(outermost_source_line(&leaf) == 3, "leaf source line")?;
    ensure(
        outermost_source_line(&inlined) == 14,
        "outermost inlined line",
    )?;
    ensure(
        format_mlir_loc(&inlined).contains("callsite("),
        "callsite loc formatting",
    )?;

    let formatted_attrs = [
        format_mlir_attr(&MlirAttr::Flag(AttrFlag::Enabled)),
        format_mlir_attr(&MlirAttr::Flag(AttrFlag::Disabled)),
        format_mlir_attr(&MlirAttr::I8(-4)),
        format_mlir_attr(&MlirAttr::I32(12)),
        format_mlir_attr(&MlirAttr::I64(99)),
        format_mlir_attr(&MlirAttr::F64Bits(1.5_f64.to_bits())),
        format_mlir_attr(&MlirAttr::F64Bits(f64::NAN.to_bits())),
        format_mlir_attr(&MlirAttr::Str(String::from("hi"))),
        format_mlir_attr(&MlirAttr::SymRef(String::from("callee"))),
        format_mlir_attr(&MlirAttr::DenseI64Array(Vec::new())),
        format_mlir_attr(&MlirAttr::DenseI64Array(vec![1, 2, 3])),
    ];
    ensure(
        formatted_attrs.iter().all(|s| !s.is_empty()),
        "all MlirAttr variants format to non-empty syntax",
    )?;

    let mut printer = MlirSpecTextPrinter::new();
    ensure(
        printer.register_irdl_dialect("empty", "   ").is_err(),
        "empty IRDL source must fail",
    )?;
    printer.register_irdl_dialect("hloml", HLOML_IRDL_SPEC)?;
    let engine = MlirEngine::<Unregistered>::new(&mut printer).register_olang_dialects()?;
    ensure(
        engine.registered_dialects().len() == 2 && !OML_IRDL_SPEC.is_empty(),
        "idempotent dialect registration",
    )?;
    ensure(
        engine.parse_and_verify_stdin("not_a_module").is_err(),
        "missing module prefix must fail",
    )?;
    ensure(
        engine.parse_and_verify_stdin("module { unclosed").is_err(),
        "missing closing brace must fail",
    )?;
    let parsed = engine.parse_and_verify_stdin("module {\n}")?;
    ensure(
        parsed.as_str().starts_with("module"),
        "valid module envelope",
    )?;
    Ok(())
}

/// Covers printing and SSA/CFG validation across every [`OpKind`], declaration visibility, and location fallback.
///
/// Builds a multi-function [`MlirModuleSpec`] covering declarations, multi-return ops, and full CFG terminators.
///
/// # Returns
/// Populated [`MlirModuleSpec`] test fixture.
///
/// # Errors
/// Returns [`OlangError`] if block switching or entry argument lookup fails.
fn build_rich_cfg_and_decl_spec() -> OlangResult<MlirModuleSpec> {
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    let i1_ty = MlirType::Builtin(BuiltinScalarType::I1);
    let oml_val = MlirType::Oml(OmlType::Value);
    let hl_int = MlirType::Hloml(HlomlType::Int);

    let mut mb = MlirModuleBuilder::new();
    mb.declare_external_func("priv_decl_multi", &[i64_ty], &[oml_val, hl_int]);
    let mut spec = mb.finish();
    spec.functions.push(FunctionSpec {
        sym_name: String::from("pub_decl_void"),
        visibility: SymbolVisibility::Public,
        arg_types: Vec::new(),
        ret_types: Vec::new(),
        blocks: Vec::new(),
        num_ssa_vals: 0,
        debug: FunctionDebugInfo::default(),
    });
    let mut decl_with_loc = FunctionSpec {
        sym_name: String::from("loc_decl"),
        visibility: SymbolVisibility::Private,
        arg_types: vec![i64_ty],
        ret_types: vec![i64_ty],
        blocks: Vec::new(),
        num_ssa_vals: 0,
        debug: FunctionDebugInfo {
            fn_loc: Some(MlirOpLocation::new("decl.ml", 2, 1)),
            ..FunctionDebugInfo::default()
        },
    };
    spec.functions.push(decl_with_loc.clone());
    decl_with_loc.sym_name = String::from("multi_ret_def");
    decl_with_loc.ret_types = vec![i64_ty, i64_ty];
    decl_with_loc.blocks = vec![BlockSpec {
        args: vec![SsaVal { id: 0, ty: i64_ty }],
        ops: vec![
            OpKind::Generic {
                op_name: String::from("test.pair"),
                operands: vec![SsaVal { id: 0, ty: i64_ty }],
                results: vec![SsaVal { id: 1, ty: i64_ty }, SsaVal { id: 2, ty: i64_ty }],
                attrs: Vec::new(),
            },
            OpKind::FuncReturn {
                operands: vec![SsaVal { id: 1, ty: i64_ty }, SsaVal { id: 2, ty: i64_ty }],
            },
        ],
    }];
    decl_with_loc
        .debug
        .ssa_locs
        .insert(1, MlirOpLocation::new("decl.ml", 5, 3));
    spec.functions.push(decl_with_loc);
    spec.functions.push(build_rich_cfg_function(i64_ty, i1_ty)?);
    Ok(spec)
}

/// Builds `cfg_rich` exercising `CfBr`, `CfCondBr`, `CfSwitch`, `FuncCall`, `Generic`, and void `FuncReturn`.
///
/// # Arguments
/// * `i64_ty` - Builtin `i64` MLIR type.
/// * `i1_ty` - Builtin `i1` MLIR type.
///
/// # Returns
/// Populated [`FunctionSpec`] for `cfg_rich`.
///
/// # Errors
/// Returns [`OlangError`] if block switching fails.
fn build_rich_cfg_function(i64_ty: MlirType, i1_ty: MlirType) -> OlangResult<FunctionSpec> {
    let mut fb = FunctionBuilder::new("cfg_rich", SymbolVisibility::Public, &[i64_ty], &[]);
    let arg0 = *fb
        .entry_args()
        .first()
        .ok_or_else(|| OlangError::CliUsage {
            tool: "spec_printer_coverage",
            message: String::from("missing arg0"),
        })?;
    let (bb1, bb1_args) = fb.create_block(&[i64_ty]);
    let (bb2, _) = fb.create_block(&[]);
    let (bb3, _) = fb.create_block(&[]);

    fb.set_current_loc(Some(MlirOpLocation::new("cfg.ml", 10, 2)));
    let cond = fb.emit_op1(
        "llvm.icmp",
        &[arg0, arg0],
        vec![(String::from("predicate"), MlirAttr::I64(0))],
        i1_ty,
    );
    fb.emit_op0("oml.frametable_anchor", &[arg0], Vec::new());
    fb.push_raw_op(OpKind::CfCondBr {
        cond,
        true_dest: bb1,
        true_args: vec![arg0],
        false_dest: bb2,
        false_args: Vec::new(),
    });

    fb.switch_to_block(bb1)?;
    fb.set_current_loc(None);
    let b1_v = *bb1_args.first().ok_or_else(|| OlangError::CliUsage {
        tool: "spec_printer_coverage",
        message: String::from("missing bb1 arg"),
    })?;
    fb.push_raw_op(OpKind::FuncCall {
        callee: String::from("pub_decl_void"),
        args: Vec::new(),
        results: Vec::new(),
    });
    let call_res = SsaVal { id: 99, ty: i64_ty };
    fb.push_raw_op(OpKind::FuncCall {
        callee: String::from("loc_decl"),
        args: vec![b1_v],
        results: vec![call_res],
    });
    fb.push_raw_op(OpKind::CfSwitch {
        flag: call_res,
        default_dest: bb3,
        default_args: Vec::new(),
        cases: vec![(0, bb2, Vec::new()), (1, bb1, vec![call_res])],
    });

    fb.switch_to_block(bb2)?;
    fb.push_raw_op(OpKind::CfBr {
        dest: bb3,
        args: Vec::new(),
    });

    fb.switch_to_block(bb3)?;
    fb.push_raw_op(OpKind::FuncReturn {
        operands: Vec::new(),
    });

    let cfg_fn = fb.finish();
    ensure(
        resolve_op_loc(
            &cfg_fn,
            3,
            0,
            &OpKind::FuncReturn {
                operands: Vec::new(),
            },
        )
        .is_none(),
        "no loc when fn_loc, ssa_locs, and op_locs are all absent",
    )?;
    Ok(cfg_fn)
}

/// # Errors
/// Returns [`OlangError`] if printing or negative SSA/block validation fails.
#[test]
fn print_and_validate_all_op_kinds_declarations_and_error_paths() -> OlangResult<()> {
    let spec = build_rich_cfg_and_decl_spec()?;
    let spec_printer = MlirSpecTextPrinter::new();
    let artifact = spec_printer.print_verified_module_with_spans("rich.mlir", &spec)?;
    ensure(
        artifact.text.contains("cf.switch")
            && artifact.text.contains("cf.cond_br")
            && artifact.text.contains("func.call")
            && artifact.source_line_ranges.contains_key(&10),
        "printed MLIR contains all CFG/call constructs and source line ranges",
    )?;
    let via_port = spec_printer.build_and_verify_module("rich.mlir", &spec)?;
    ensure(
        via_port.as_str() == artifact.text,
        "port matches direct print",
    )
}

/// Builds invalid generic and unconditional/conditional branch [`OpKind`] test cases.
///
/// # Arguments
/// * `def0` - Defined entry-block SSA value (`id = 0`).
/// * `undef` - Undefined out-of-range SSA value (`id = 777`).
///
/// # Returns
/// Vector of invalid [`OpKind`] operations exercising `Generic`, `CfBr`, and `CfCondBr` validation failures.
fn build_invalid_generic_and_branch_ops(def0: SsaVal, undef: SsaVal) -> Vec<OpKind> {
    let bad_blk = BlockId::new(9);
    let ok_blk = BlockId::ENTRY;
    vec![
        OpKind::Generic {
            op_name: String::from("bad.op"),
            operands: vec![undef],
            results: Vec::new(),
            attrs: Vec::new(),
        },
        OpKind::CfBr {
            dest: bad_blk,
            args: Vec::new(),
        },
        OpKind::CfBr {
            dest: ok_blk,
            args: vec![undef],
        },
        OpKind::CfCondBr {
            cond: undef,
            true_dest: ok_blk,
            true_args: Vec::new(),
            false_dest: ok_blk,
            false_args: Vec::new(),
        },
        OpKind::CfCondBr {
            cond: def0,
            true_dest: bad_blk,
            true_args: Vec::new(),
            false_dest: ok_blk,
            false_args: Vec::new(),
        },
        OpKind::CfCondBr {
            cond: def0,
            true_dest: ok_blk,
            true_args: Vec::new(),
            false_dest: bad_blk,
            false_args: Vec::new(),
        },
        OpKind::CfCondBr {
            cond: def0,
            true_dest: ok_blk,
            true_args: vec![undef],
            false_dest: ok_blk,
            false_args: Vec::new(),
        },
        OpKind::CfCondBr {
            cond: def0,
            true_dest: ok_blk,
            true_args: Vec::new(),
            false_dest: ok_blk,
            false_args: vec![undef],
        },
    ]
}

/// Builds invalid switch, call, and return [`OpKind`] test cases.
///
/// # Arguments
/// * `def0` - Defined entry-block SSA value (`id = 0`).
/// * `undef` - Undefined out-of-range SSA value (`id = 777`).
///
/// # Returns
/// Vector of invalid [`OpKind`] operations exercising `CfSwitch`, `FuncCall`, and `FuncReturn` validation failures.
fn build_invalid_switch_and_call_ops(def0: SsaVal, undef: SsaVal) -> Vec<OpKind> {
    let bad_blk = BlockId::new(9);
    let ok_blk = BlockId::ENTRY;
    vec![
        OpKind::CfSwitch {
            flag: undef,
            default_dest: ok_blk,
            default_args: Vec::new(),
            cases: Vec::new(),
        },
        OpKind::CfSwitch {
            flag: def0,
            default_dest: bad_blk,
            default_args: Vec::new(),
            cases: Vec::new(),
        },
        OpKind::CfSwitch {
            flag: def0,
            default_dest: ok_blk,
            default_args: vec![undef],
            cases: Vec::new(),
        },
        OpKind::CfSwitch {
            flag: def0,
            default_dest: ok_blk,
            default_args: Vec::new(),
            cases: vec![(0, bad_blk, Vec::new())],
        },
        OpKind::CfSwitch {
            flag: def0,
            default_dest: ok_blk,
            default_args: Vec::new(),
            cases: vec![(0, ok_blk, vec![undef])],
        },
        OpKind::FuncCall {
            callee: String::from("f"),
            args: vec![undef],
            results: Vec::new(),
        },
        OpKind::FuncReturn {
            operands: vec![undef],
        },
    ]
}

/// Verifies every undefined SSA operand and undefined block destination error branch in [`MlirSpecTextPrinter`].
///
/// # Errors
/// Returns [`OlangError`] if any invalid [`OpKind`] fails to raise a verification error.
#[test]
fn negative_ssa_and_block_validation_rejects_all_invalid_op_kinds() -> OlangResult<()> {
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    let printer = MlirSpecTextPrinter::new();
    let undef = SsaVal {
        id: 777,
        ty: i64_ty,
    };
    let def0 = SsaVal { id: 0, ty: i64_ty };
    let mut invalid_ops = build_invalid_generic_and_branch_ops(def0, undef);
    invalid_ops.extend(build_invalid_switch_and_call_ops(def0, undef));
    for bad_op in invalid_ops {
        let bad_spec = MlirModuleSpec {
            functions: vec![FunctionSpec {
                sym_name: String::from("bad_fn"),
                visibility: SymbolVisibility::Public,
                arg_types: vec![i64_ty],
                ret_types: Vec::new(),
                blocks: vec![BlockSpec {
                    args: vec![def0],
                    ops: vec![bad_op],
                }],
                num_ssa_vals: 1,
                debug: FunctionDebugInfo::default(),
            }],
        };
        ensure(
            printer
                .build_and_verify_module("bad.mlir", &bad_spec)
                .is_err(),
            "invalid SSA or block target must return MlirVerification error",
        )?;
    }
    Ok(())
}
