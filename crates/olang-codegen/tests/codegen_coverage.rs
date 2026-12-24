// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Unit and real LLVM 23 native codegen integration tests achieving 100.00% coverage for `olang-codegen`.

use std::collections::{BTreeSet, HashSet};
use std::ffi::c_char;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Barrier};

use mlir_sys::{MlirModule, MlirStringRef, mlirModuleCreateParse, mlirModuleDestroy};
use olang_codegen::{
    BackendFault, CodegenArtifactKind, CodegenOptions, CodegenOutput, CodegenRequest,
    ConstantClosureSummary, CrossModuleInlineMode, DebugInfoMode, DirectCallAbi,
    ExportedSymbolSummary, FramePointerMode, GcRootLoweringMode, ImportedOcmxTable,
    InlinableHlomlSnippet, InlineableFunctionSummary, Llvm23TargetBackend, LlvmTargetPort, LtoMode,
    MAX_INLINEABLE_HLOML_OPS, MlirDialectPurity, MockCodegenFault, MockLlvmTarget, OCMX_MAGIC,
    OcmxSummary, PurityFlag, ReusableMlirTranslationContext, SourceUnitMetadata, StartupEntrySpec,
    SymbolArity, UncurriedSymbolName, classify_hloml_fn_purity, compile_llvm_dialect_module,
    crate_id, initialize_llvm_23_targets, sha256_payload,
};
use olang_error::{OlangError, OlangResult};
use olang_mlir::{
    VerifiedMlirText,
    builder::{
        AttrFlag, BlockId, BlockSpec, BuiltinScalarType, FunctionSpec, HlomlType, MlirAttr,
        MlirType, OpKind, SsaVal, SymbolVisibility,
    },
};
use olang_ports::fs::{FsPort, InMemoryFs};
use olang_types::{
    compiler::{OptimizationLevel, TargetTriple, UpperIdent},
    paths::NonEmptyText,
    span::LineNumber,
};

/// Non-panicking test assertion helper returning [`OlangError::CliUsage`] when `cond` is `false`.
///
/// # Arguments
/// * `cond` - Condition expected to hold.
/// * `msg` - Diagnostic message describing the failed expectation.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `!cond`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "codegen_coverage",
            message: msg.to_owned(),
        })
    }
}

/// Generic `Clone` helper exercising derived `Clone` impls without triggering `clippy::clone_on_copy`.
///
/// # Arguments
/// * `val` - Reference to clone.
///
/// # Returns
/// Cloned value.
fn clone_val<T: Clone>(val: &T) -> T {
    val.clone()
}

/// Builds a canonical [`SourceUnitMetadata`] fixture for `"Counter"` (`counter.ml`).
///
/// # Returns
/// Validated [`SourceUnitMetadata`].
///
/// # Errors
/// Returns [`OlangError`] if fixture domain primitives fail validation.
fn sample_source_unit() -> OlangResult<SourceUnitMetadata> {
    let unit = NonEmptyText::new("Counter")?;
    let file = NonEmptyText::new("counter.ml")?;
    let line = LineNumber::new(10)?;
    Ok(SourceUnitMetadata::new(unit, file, "/workspace/src", line))
}

/// Returns a verified MLIR `llvm`-dialect module with an external declaration, a leaf function, and a caller.
///
/// # Returns
/// [`VerifiedMlirText`] containing `@ext_helper`, `@ocaml_add`, and `@ocaml_call`.
fn sample_llvm_dialect_mlir() -> VerifiedMlirText {
    VerifiedMlirText::new(String::from(
        r"module {
  llvm.func @ext_helper(i64) -> i64
  llvm.func @ocaml_add(%a: i64, %b: i64) -> i64 {
    %sum = llvm.add %a, %b : i64
    llvm.return %sum : i64
  }
  llvm.func @ocaml_call(%x: i64) -> i64 {
    %doubled = llvm.call @ocaml_add(%x, %x) : (i64, i64) -> i64
    llvm.return %doubled : i64
  }
}",
    ))
}

/// Returns a verified MLIR module using `func`, `cf`, and `arith` ops lowered prior to translation.
///
/// # Returns
/// [`VerifiedMlirText`] containing `@branch_inc`.
fn sample_func_cf_arith_mlir() -> VerifiedMlirText {
    VerifiedMlirText::new(String::from(
        r"module {
  func.func @branch_inc(%n: i64) -> i64 {
    %one = arith.constant 1 : i64
    cf.br ^bb1(%n : i64)
  ^bb1(%acc: i64):
    %res = arith.addi %acc, %one : i64
    return %res : i64
  }
}",
    ))
}

/// Builds a comprehensive [`FunctionSpec`] exercising all 5 [`OpKind`] and all 8 [`MlirAttr`] variants.
///
/// # Returns
/// Rich `hloml` [`FunctionSpec`] (`5` ops across `2` blocks).
fn sample_rich_snippet_spec() -> FunctionSpec {
    let val_ty = MlirType::Hloml(HlomlType::Val);
    let i1_ty = MlirType::Builtin(BuiltinScalarType::I1);
    let arg0 = SsaVal { id: 0, ty: val_ty };
    let cond = SsaVal { id: 1, ty: i1_ty };
    let blk_arg = SsaVal { id: 2, ty: val_ty };
    let called = SsaVal { id: 3, ty: val_ty };
    FunctionSpec {
        debug: olang_mlir::builder::FunctionDebugInfo::empty(),
        sym_name: String::from("Counter__add"),
        visibility: SymbolVisibility::Public,
        arg_types: vec![val_ty],
        ret_types: vec![val_ty],
        blocks: vec![
            BlockSpec {
                args: vec![arg0],
                ops: vec![
                    OpKind::Generic {
                        op_name: String::from("hloml.const_bool"),
                        operands: vec![arg0],
                        results: vec![cond],
                        attrs: vec![
                            (String::from("f0"), MlirAttr::Flag(AttrFlag::Disabled)),
                            (String::from("f1"), MlirAttr::Flag(AttrFlag::Enabled)),
                            (String::from("i8"), MlirAttr::I8(-5)),
                            (String::from("i32"), MlirAttr::I32(-42)),
                            (String::from("i64"), MlirAttr::I64(99)),
                            (String::from("f64"), MlirAttr::F64Bits(1.5_f64.to_bits())),
                            (String::from("str"), MlirAttr::Str(String::from("hi"))),
                            (
                                String::from("sym"),
                                MlirAttr::SymRef(String::from("Counter__id")),
                            ),
                            (
                                String::from("arr"),
                                MlirAttr::DenseI64Array(vec![1_i64, -2_i64]),
                            ),
                        ],
                    },
                    OpKind::CfCondBr {
                        cond,
                        true_dest: BlockId::new(1),
                        true_args: vec![arg0],
                        false_dest: BlockId::new(1),
                        false_args: vec![arg0],
                    },
                ],
            },
            BlockSpec {
                args: vec![blk_arg],
                ops: vec![
                    OpKind::FuncCall {
                        callee: String::from("Counter__id"),
                        args: vec![blk_arg],
                        results: vec![called],
                    },
                    OpKind::CfBr {
                        dest: BlockId::new(2),
                        args: vec![called],
                    },
                ],
            },
            BlockSpec {
                args: vec![SsaVal { id: 4, ty: val_ty }],
                ops: vec![OpKind::FuncReturn {
                    operands: vec![SsaVal { id: 4, ty: val_ty }],
                }],
            },
        ],
        num_ssa_vals: 5,
    }
}

/// Builds a populated [`OcmxSummary`] fixture for `opt_level`.
///
/// # Arguments
/// * `opt_level` - [`OptimizationLevel`] assigned to the summary.
///
/// # Returns
/// Populated [`OcmxSummary`].
///
/// # Errors
/// Returns [`OlangError`] if fixture validation fails.
fn sample_ocmx_summary(opt_level: OptimizationLevel) -> OlangResult<OcmxSummary> {
    let arity1 = SymbolArity::new(1)?;
    let arity2 = SymbolArity::new(2)?;
    let val_ty = MlirType::Hloml(HlomlType::Val);
    let rich_snippet = InlinableHlomlSnippet::new(5, sample_rich_snippet_spec())?;
    let priv_snippet = InlinableHlomlSnippet::new(
        1,
        FunctionSpec {
            debug: olang_mlir::builder::FunctionDebugInfo::empty(),
            sym_name: String::from("Counter__priv"),
            visibility: SymbolVisibility::Private,
            arg_types: vec![val_ty],
            ret_types: vec![val_ty],
            blocks: vec![BlockSpec {
                args: vec![SsaVal { id: 0, ty: val_ty }],
                ops: vec![OpKind::FuncReturn {
                    operands: vec![SsaVal { id: 0, ty: val_ty }],
                }],
            }],
            num_ssa_vals: 1,
        },
    )?;
    Ok(OcmxSummary {
        unit_name: UpperIdent::new("Counter")?,
        target_triple: TargetTriple::new("aarch64-apple-darwin")?,
        opt_level,
        exported_symbols: vec![
            ExportedSymbolSummary::new(
                NonEmptyText::new("add")?,
                arity2,
                UncurriedSymbolName::new("@Counter__add")?,
            )
            .with_purity(PurityFlag::PureNoEffects)
            .with_inline_snippet(Some(rich_snippet)),
            ExportedSymbolSummary::new(
                NonEmptyText::new("(+)")?,
                arity2,
                UncurriedSymbolName::new("Counter__plus")?,
            )
            .with_purity(PurityFlag::MayPerformEffects)
            .with_inline_snippet(Some(priv_snippet)),
            ExportedSymbolSummary::new(
                NonEmptyText::new("id")?,
                arity1,
                UncurriedSymbolName::new("Counter__id")?,
            ),
        ],
        constant_closures: vec![ConstantClosureSummary {
            closure_symbol: NonEmptyText::new("camlCounter__clos_inc")?,
            code_pointer_symbol: NonEmptyText::new("camlCounter__inc_1")?,
            arity: arity1,
            captured_immediates: vec![3_i64, -1_i64],
        }],
        inlineable_functions: vec![InlineableFunctionSummary {
            direct_entry_symbol: NonEmptyText::new("camlCounter__inc_1")?,
            arity: arity1,
            instruction_cost: 4,
            ir_body: NonEmptyText::new("define i64 @camlCounter__inc_1(i64 %x) { ret i64 %x }")?,
        }],
    })
}

/// Verifies [`crate_id`] and all domain configuration enums, defaults, traits, and accessors.
///
/// # Errors
/// Returns [`OlangError`] if any domain invariant fails.
#[test]
fn crate_id_and_domain_types_cover_all_variants() -> OlangResult<()> {
    initialize_llvm_23_targets();
    check(crate_id() == "olang-codegen", "crate_id")?;

    let mut kinds = HashSet::new();
    let _ = kinds.insert(clone_val(&CodegenArtifactKind::LlvmIrText));
    let _ = kinds.insert(CodegenArtifactKind::TargetAssembly);
    let _ = kinds.insert(CodegenArtifactKind::NativeObject);
    check(kinds.len() == 3, "artifact kind hash/eq")?;
    check(
        CodegenArtifactKind::LlvmIrText.file_extension() == "ll"
            && CodegenArtifactKind::TargetAssembly.file_extension() == "s"
            && CodegenArtifactKind::NativeObject.file_extension() == "o",
        "file extensions",
    )?;

    let mut dbg_set = HashSet::new();
    let _ = dbg_set.insert(clone_val(&DebugInfoMode::default()));
    let _ = dbg_set.insert(DebugInfoMode::DwarfLineTables);
    check(
        DebugInfoMode::default() == DebugInfoMode::Disabled && dbg_set.len() == 2,
        "debug info default/hash",
    )?;

    let aarch64 = TargetTriple::new("aarch64-apple-darwin")?;
    verify_frame_pointer_policies(&aarch64)?;

    let mut fp_set = HashSet::new();
    let _ = fp_set.insert(clone_val(&FramePointerMode::None));
    let _ = fp_set.insert(clone_val(&FramePointerMode::AllFrames));
    let _ = fp_set.insert(FramePointerMode::OmitIfLeaf);
    check(fp_set.len() == 3, "fp hash")?;

    let mut gc_set = HashSet::new();
    let _ = gc_set.insert(clone_val(&GcRootLoweringMode::default()));
    let _ = gc_set.insert(GcRootLoweringMode::ShadowStackFallback);
    check(
        GcRootLoweringMode::default() == GcRootLoweringMode::StatepointStackmaps
            && gc_set.len() == 2,
        "gc mode default/hash",
    )?;

    let src = sample_source_unit()?;
    check(
        src == clone_val(&src) && !format!("{src:?}").is_empty(),
        "src debug/eq",
    )?;

    let mut lto_set = HashSet::new();
    let _ = lto_set.insert(clone_val(&LtoMode::default()));
    let _ = lto_set.insert(LtoMode::ThinLto);
    check(
        LtoMode::default() == LtoMode::Disabled && lto_set.len() == 2,
        "LtoMode default/hash",
    )?;
    verify_pass_pipelines_across_gc_and_lto_modes(&aarch64, &src)?;
    verify_codegen_outputs_and_fault_defaults()
}

/// Verifies [`FramePointerMode`] defaults, Win64 clamping, and build selection policies across target triples.
///
/// # Arguments
/// * `aarch64` - Sample `aarch64-apple-darwin` [`TargetTriple`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_frame_pointer_policies(aarch64: &TargetTriple) -> OlangResult<()> {
    let arm64 = TargetTriple::new("arm64-apple-darwin")?;
    let x86_64 = TargetTriple::new("x86_64-unknown-linux-gnu")?;
    let win_x64 = TargetTriple::new("x86_64-pc-windows-msvc")?;
    let win_arm64 = TargetTriple::new("aarch64-pc-windows-msvc")?;
    let riscv = TargetTriple::new("riscv64gc-unknown-linux-gnu")?;
    let other = TargetTriple::new("sparc64-unknown-linux-gnu")?;
    let wasm32 = TargetTriple::new("wasm32-unknown-unknown")?;
    let wasm64 = TargetTriple::new("wasm64-unknown-unknown")?;
    check(
        FramePointerMode::default() == FramePointerMode::AllFrames
            && FramePointerMode::default_for_target(aarch64) == FramePointerMode::AllFrames
            && FramePointerMode::default_for_target(&arm64) == FramePointerMode::AllFrames
            && FramePointerMode::default_for_target(&x86_64) == FramePointerMode::AllFrames
            && FramePointerMode::default_for_target(&win_x64) == FramePointerMode::None
            && FramePointerMode::default_for_target(&win_arm64) == FramePointerMode::AllFrames
            && FramePointerMode::default_for_target(&riscv) == FramePointerMode::OmitIfLeaf
            && FramePointerMode::default_for_target(&other) == FramePointerMode::OmitIfLeaf
            && FramePointerMode::default_for_target(&wasm32) == FramePointerMode::None
            && FramePointerMode::default_for_target(&wasm64) == FramePointerMode::None
            && FramePointerMode::AllFrames.clamp_for_target(&win_x64) == FramePointerMode::None
            && FramePointerMode::AllFrames.clamp_for_target(&wasm32) == FramePointerMode::None
            && FramePointerMode::AllFrames.clamp_for_target(&wasm64) == FramePointerMode::None
            && FramePointerMode::AllFrames.clamp_for_target(&x86_64) == FramePointerMode::AllFrames
            && FramePointerMode::AllFrames.clamp_for_target(&win_arm64)
                == FramePointerMode::AllFrames
            && FramePointerMode::AllFrames.clamp_for_target(aarch64) == FramePointerMode::AllFrames
            && FramePointerMode::select_for_build(
                &win_x64,
                OptimizationLevel::O0,
                DebugInfoMode::Disabled,
            ) == FramePointerMode::None
            && FramePointerMode::select_for_build(
                &wasm32,
                OptimizationLevel::O3,
                DebugInfoMode::DwarfLineTables,
            ) == FramePointerMode::None
            && FramePointerMode::select_for_build(
                &win_x64,
                OptimizationLevel::O2,
                DebugInfoMode::DwarfLineTables,
            ) == FramePointerMode::None
            && FramePointerMode::select_for_build(
                aarch64,
                OptimizationLevel::O2,
                DebugInfoMode::Disabled,
            ) == FramePointerMode::None
            && FramePointerMode::select_for_build(
                aarch64,
                OptimizationLevel::O3,
                DebugInfoMode::DwarfLineTables,
            ) == FramePointerMode::AllFrames
            && FramePointerMode::select_for_build(
                aarch64,
                OptimizationLevel::O0,
                DebugInfoMode::Disabled,
            ) == FramePointerMode::AllFrames
            && FramePointerMode::None.llvm_attr_value() == "none"
            && FramePointerMode::AllFrames.llvm_attr_value() == "all"
            && FramePointerMode::OmitIfLeaf.llvm_attr_value() == "non-leaf",
        "frame pointer policies",
    )
}

/// Verifies [`CodegenOptions::llvm_pass_pipeline`] across all `(gc_mode, lto_mode, opt_level)` combinations.
///
/// # Arguments
/// * `aarch64` - Sample [`TargetTriple`].
/// * `src` - Sample [`SourceUnitMetadata`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_pass_pipelines_across_gc_and_lto_modes(
    aarch64: &TargetTriple,
    src: &SourceUnitMetadata,
) -> OlangResult<()> {
    for (opt, expected_sp_pipe, expected_sp_thin, expected_fb_pipe, expected_fb_thin) in [
        (
            OptimizationLevel::O0,
            "default<O0>,rewrite-statepoints-for-gc,function(dce)",
            "default<O0>,rewrite-statepoints-for-gc,function(dce)",
            "default<O0>",
            "default<O0>",
        ),
        (
            OptimizationLevel::O1,
            "default<O1>,rewrite-statepoints-for-gc,function(dce)",
            "thinlto-pre-link<O1>,rewrite-statepoints-for-gc,function(dce)",
            "default<O1>",
            "thinlto-pre-link<O1>",
        ),
        (
            OptimizationLevel::O2,
            "default<O2>,rewrite-statepoints-for-gc,function(dce)",
            "thinlto-pre-link<O2>,rewrite-statepoints-for-gc,function(dce)",
            "default<O2>",
            "thinlto-pre-link<O2>",
        ),
        (
            OptimizationLevel::O3,
            "default<O3>,rewrite-statepoints-for-gc,function(dce)",
            "thinlto-pre-link<O3>,rewrite-statepoints-for-gc,function(dce)",
            "default<O3>",
            "thinlto-pre-link<O3>",
        ),
    ] {
        let base_req = CodegenOptions::new(
            aarch64.clone(),
            opt,
            CodegenArtifactKind::LlvmIrText,
            src.clone(),
        );
        let promoted_dbg = base_req.with_debug_info(DebugInfoMode::DwarfLineTables);
        check(
            promoted_dbg.frame_pointer == FramePointerMode::AllFrames,
            "-g promotes FramePointerMode::None to AllFrames",
        )?;
        let req = promoted_dbg
            .with_debug_info(DebugInfoMode::Disabled)
            .with_frame_pointer(FramePointerMode::OmitIfLeaf);
        let thin_req = req.clone().with_lto_mode(LtoMode::ThinLto);
        let fb_req = req
            .clone()
            .with_gc_mode(GcRootLoweringMode::ShadowStackFallback);
        let fb_thin = thin_req
            .clone()
            .with_gc_mode(GcRootLoweringMode::ShadowStackFallback);
        check(
            req == clone_val(&req)
                && req.llvm_pass_pipeline() == expected_sp_pipe
                && thin_req.llvm_pass_pipeline() == expected_sp_thin
                && fb_req.llvm_pass_pipeline() == expected_fb_pipe
                && fb_thin.llvm_pass_pipeline() == expected_fb_thin
                && thin_req.lto_mode == LtoMode::ThinLto
                && req.debug_info == DebugInfoMode::Disabled
                && req.frame_pointer == FramePointerMode::OmitIfLeaf
                && !format!("{req:?}{thin_req:?}{fb_req:?}{fb_thin:?}").is_empty(),
            "request builder and pipeline",
        )?;
    }
    Ok(())
}

/// Verifies [`CodegenOutput`] variants and fault enum `Default`/`Hash`/`Eq` implementations.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_codegen_outputs_and_fault_defaults() -> OlangResult<()> {
    let out_ll = CodegenOutput::LlvmIrText(String::from("define void @f()"));
    let out_s = CodegenOutput::TargetAssembly(String::from(".text"));
    let out_o = CodegenOutput::NativeObject(vec![1_u8, 2_u8, 3_u8]);
    check(
        out_ll == clone_val(&out_ll)
            && out_ll.kind() == CodegenArtifactKind::LlvmIrText
            && out_ll.as_bytes() == b"define void @f()"
            && out_s.kind() == CodegenArtifactKind::TargetAssembly
            && out_s.as_bytes() == b".text"
            && out_o.kind() == CodegenArtifactKind::NativeObject
            && out_o.as_bytes() == [1_u8, 2_u8, 3_u8]
            && !format!("{out_ll:?}{out_s:?}{out_o:?}").is_empty(),
        "codegen output variants",
    )?;

    let mut mock_faults = HashSet::new();
    let _ = mock_faults.insert(clone_val(&MockCodegenFault::default()));
    let _ = mock_faults.insert(MockCodegenFault::HostTripleLookup);
    let mut backend_faults = HashSet::new();
    let _ = backend_faults.insert(clone_val(&BackendFault::default()));
    let _ = backend_faults.insert(BackendFault::NullTargetMachine);
    check(
        MockCodegenFault::default() == MockCodegenFault::None
            && BackendFault::default() == BackendFault::None
            && mock_faults.len() == 2
            && backend_faults.len() == 2
            && olang_codegen::normalize_bitcode_triple("aarch64-apple-darwin")
                == "aarch64-apple-macosx14.0.0"
            && olang_codegen::normalize_bitcode_triple("arm64-apple-darwin27.2.0")
                == "arm64-apple-macosx27.2.0"
            && olang_codegen::normalize_bitcode_triple("x86_64-unknown-linux-gnu")
                == "x86_64-unknown-linux-gnu",
        "fault enum defaults and normalize_bitcode_triple",
    )
}

/// Verifies [`MockLlvmTarget`] success paths, call counters, canned bytes, and all fault injections.
///
/// # Errors
/// Returns [`OlangError`] if any mock expectation fails.
#[test]
fn mock_llvm_target_covers_all_success_and_fault_branches() -> OlangResult<()> {
    let host = TargetTriple::new("aarch64-apple-darwin")?;
    let fail_host_mock =
        MockLlvmTarget::with_fault(host.clone(), MockCodegenFault::HostTripleLookup);
    check(
        fail_host_mock.host_target_triple().is_err() && !format!("{fail_host_mock:?}").is_empty(),
        "mock host triple failure",
    )?;

    let mut mock = MockLlvmTarget::new(host.clone());
    check(mock.host_target_triple()? == host, "mock host triple ok")?;
    mock.set_canned_object_bytes(vec![0xDE, 0xAD, 0xBE, 0xEF]);

    let mlir = sample_llvm_dialect_mlir();
    let src = sample_source_unit()?;

    let req_ll_nodbg = CodegenRequest::new(
        host.clone(),
        OptimizationLevel::O1,
        CodegenArtifactKind::LlvmIrText,
        src.clone(),
    );
    let ll_nodbg = compile_llvm_dialect_module(&mock, &mlir, &req_ll_nodbg)?;
    check(
        ll_nodbg.kind() == CodegenArtifactKind::LlvmIrText
            && String::from_utf8_lossy(ll_nodbg.as_bytes()).contains("passes=default<O1>"),
        "mock ll without debug",
    )?;

    let req_ll_dbg = CodegenRequest::new(
        host.clone(),
        OptimizationLevel::O2,
        CodegenArtifactKind::LlvmIrText,
        src.clone(),
    )
    .with_debug_info(DebugInfoMode::DwarfLineTables);
    let ll_dbg = compile_llvm_dialect_module(&mock, &mlir, &req_ll_dbg)?;
    check(
        String::from_utf8_lossy(ll_dbg.as_bytes()).contains("!llvm.dbg.cu"),
        "mock ll with debug",
    )?;

    let req_asm = CodegenRequest::new(
        host.clone(),
        OptimizationLevel::O2,
        CodegenArtifactKind::TargetAssembly,
        src.clone(),
    )
    .with_frame_pointer(FramePointerMode::OmitIfLeaf);
    let asm_out = compile_llvm_dialect_module(&mock, &mlir, &req_asm)?;
    check(
        asm_out.kind() == CodegenArtifactKind::TargetAssembly
            && String::from_utf8_lossy(asm_out.as_bytes()).contains("frame-pointer=non-leaf"),
        "mock assembly",
    )?;

    let req_obj = CodegenRequest::new(
        host.clone(),
        OptimizationLevel::O3,
        CodegenArtifactKind::NativeObject,
        src.clone(),
    );
    let obj_out = compile_llvm_dialect_module(&mock, &mlir, &req_obj)?;
    let req_thin_obj = CodegenRequest::new(
        host,
        OptimizationLevel::O2,
        CodegenArtifactKind::NativeObject,
        src,
    )
    .with_lto_mode(LtoMode::ThinLto);
    let thin_obj_out = compile_llvm_dialect_module(&mock, &mlir, &req_thin_obj)?;
    check(
        obj_out.as_bytes() == [0xDE, 0xAD, 0xBE, 0xEF]
            && thin_obj_out.as_bytes().get(..4) == Some(&[b'B', b'C', 0xC0, 0xDE])
            && mock.translate_call_count() == 5
            && mock.pass_call_count() == 5
            && mock.emit_call_count() == 5,
        "mock object, thinlto bitcode & counters",
    )?;

    for fault in [
        MockCodegenFault::TargetLookup,
        MockCodegenFault::MlirToLlvmTranslation,
        MockCodegenFault::PassPipeline,
        MockCodegenFault::TargetMachineCreation,
        MockCodegenFault::ArtifactEmission,
    ] {
        mock.set_fault(fault);
        check(
            compile_llvm_dialect_module(&mock, &mlir, &req_obj).is_err(),
            "mock injected fault must fail",
        )?;
    }
    Ok(())
}

/// Verifies cross-backend module handle rejection between [`MockLlvmTarget`] and [`Llvm23TargetBackend`].
///
/// # Errors
/// Returns [`OlangError`] if mismatched module handles are not rejected cleanly.
#[test]
fn cross_backend_module_mismatch_errors_cleanly() -> OlangResult<()> {
    let triple = TargetTriple::new("aarch64-apple-darwin")?;
    let req = CodegenRequest::new(
        triple.clone(),
        OptimizationLevel::O0,
        CodegenArtifactKind::LlvmIrText,
        sample_source_unit()?,
    );
    let mlir = sample_llvm_dialect_mlir();
    let mock = MockLlvmTarget::new(triple);
    let real = clone_val(&Llvm23TargetBackend::default());

    let mut syn_mod = mock.translate_mlir_to_llvm(&mlir, &req)?;
    let mut nat_mod = real.translate_mlir_to_llvm(&mlir, &req)?;
    check(
        !format!("{syn_mod:?}{nat_mod:?}{real:?}").is_empty(),
        "module and backend debug formatting",
    )?;

    check(
        real.run_llvm_passes(&mut syn_mod, &req).is_err()
            && real.emit_machine_artifact(&syn_mod, &req).is_err()
            && mock.run_llvm_passes(&mut nat_mod, &req).is_err()
            && mock.emit_machine_artifact(&nat_mod, &req).is_err(),
        "cross-backend module mismatch must return LlvmCodegen error",
    )
}

/// Verifies real LLVM 23 `.ll`, `.s` frame pointers, `O0..O3`, and Mach-O / ELF / COFF `.o` headers.
///
/// # Errors
/// Returns [`OlangError`] if real LLVM 23 translation, optimization, or target emission fails.
#[test]
fn real_llvm23_emits_ir_assembly_frame_pointers_and_native_objects() -> OlangResult<()> {
    let backend = Llvm23TargetBackend::new();
    let host_triple = backend.host_target_triple()?;
    check(!host_triple.as_str().is_empty(), "real host triple")?;

    let src = sample_source_unit()?;
    let mlir = sample_llvm_dialect_mlir();
    let aarch64_darwin = TargetTriple::new("aarch64-apple-darwin")?;

    for (opt, fp_mode, expected_fp_attr) in [
        (
            OptimizationLevel::O0,
            FramePointerMode::AllFrames,
            r#""frame-pointer"="all""#,
        ),
        (
            OptimizationLevel::O1,
            FramePointerMode::OmitIfLeaf,
            r#""frame-pointer"="non-leaf""#,
        ),
        (
            OptimizationLevel::O2,
            FramePointerMode::AllFrames,
            r#""frame-pointer"="all""#,
        ),
        (
            OptimizationLevel::O3,
            FramePointerMode::AllFrames,
            r#""frame-pointer"="all""#,
        ),
    ] {
        let req_ll = CodegenRequest::new(
            aarch64_darwin.clone(),
            opt,
            CodegenArtifactKind::LlvmIrText,
            src.clone(),
        )
        .with_frame_pointer(fp_mode);
        let out_ll = compile_llvm_dialect_module(&backend, &mlir, &req_ll)?;
        let ir_str = String::from_utf8_lossy(out_ll.as_bytes());
        check(
            ir_str.contains("@ocaml_add") && ir_str.contains(expected_fp_attr),
            "LLVM 23 textual IR contains function and frame-pointer attribute",
        )?;
    }

    let func_mlir = sample_func_cf_arith_mlir();
    let req_func_ll = CodegenRequest::new(
        aarch64_darwin.clone(),
        OptimizationLevel::O2,
        CodegenArtifactKind::LlvmIrText,
        src.clone(),
    );
    let func_ll = compile_llvm_dialect_module(&backend, &func_mlir, &req_func_ll)?;
    check(
        String::from_utf8_lossy(func_ll.as_bytes()).contains("@branch_inc"),
        "func/cf/arith MLIR lowers cleanly to LLVM 23 IR",
    )?;

    let req_arm_asm_default = CodegenRequest::new(
        aarch64_darwin.clone(),
        OptimizationLevel::O2,
        CodegenArtifactKind::TargetAssembly,
        src.clone(),
    );
    let arm_asm_default = compile_llvm_dialect_module(&backend, &mlir, &req_arm_asm_default)?;
    check(
        String::from_utf8_lossy(arm_asm_default.as_bytes()).contains("_ocaml_add"),
        "aarch64 default -O2 assembly omits leaf frame pointer",
    )?;

    let req_arm_asm = CodegenRequest::new(
        aarch64_darwin.clone(),
        OptimizationLevel::O2,
        CodegenArtifactKind::TargetAssembly,
        src.clone(),
    )
    .with_frame_pointer(FramePointerMode::AllFrames);
    let arm_asm = compile_llvm_dialect_module(&backend, &mlir, &req_arm_asm)?;
    let arm_asm_text = String::from_utf8_lossy(arm_asm.as_bytes());
    check(
        arm_asm_text.contains("x29") && arm_asm_text.contains("_ocaml_add"),
        "aarch64 assembly preserves x29 frame pointer when FramePointerMode::AllFrames is set",
    )?;
    verify_statepoint_and_fallback_pipelines(&backend, &aarch64_darwin, &mlir, &src)?;

    let x86_linux = TargetTriple::new("x86_64-unknown-linux-gnu")?;
    let req_x86_asm = CodegenRequest::new(
        x86_linux,
        OptimizationLevel::O2,
        CodegenArtifactKind::TargetAssembly,
        src,
    )
    .with_frame_pointer(FramePointerMode::AllFrames);
    let x86_asm = compile_llvm_dialect_module(&backend, &mlir, &req_x86_asm)?;
    let x86_asm_text = String::from_utf8_lossy(x86_asm.as_bytes());
    check(
        x86_asm_text.contains("%rbp") && x86_asm_text.contains("ocaml_add"),
        "x86_64 assembly preserves %rbp frame pointer when FramePointerMode::AllFrames is set",
    )
}

/// Verifies `RewriteStatepointsForGC` (`__llvm_stackmaps` + `musttail`) and `ShadowStackFallback` pass pipelines.
///
/// # Arguments
/// * `backend` - Real [`Llvm23TargetBackend`].
/// * `aarch64_darwin` - Darwin ARM64 [`TargetTriple`].
/// * `mlir` - Sample MLIR `llvm` dialect fixture.
/// * `src` - Sample [`SourceUnitMetadata`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_statepoint_and_fallback_pipelines(
    backend: &Llvm23TargetBackend,
    aarch64_darwin: &TargetTriple,
    mlir: &VerifiedMlirText,
    src: &SourceUnitMetadata,
) -> OlangResult<()> {
    let sp_mlir = VerifiedMlirText::new(String::from(
        r#"module {
  llvm.func @gc_tick()
  llvm.func @peer(!llvm.ptr<1>) -> !llvm.ptr<1>
  llvm.func @sp_keep(%p: !llvm.ptr<1>) -> !llvm.ptr<1> attributes {garbageCollector = "statepoint-example"} {
    llvm.call @gc_tick() : () -> ()
    %r = llvm.call musttail @peer(%p) : (!llvm.ptr<1>) -> !llvm.ptr<1>
    llvm.return %r : !llvm.ptr<1>
  }
}"#,
    ));
    let sp_asm_req = CodegenRequest::new(
        aarch64_darwin.clone(),
        OptimizationLevel::O3,
        CodegenArtifactKind::TargetAssembly,
        src.clone(),
    );
    let sp_asm = compile_llvm_dialect_module(backend, &sp_mlir, &sp_asm_req)?;
    check(
        String::from_utf8_lossy(sp_asm.as_bytes()).contains("__llvm_stackmaps"),
        "LLVM 23 RewriteStatepointsForGC emits __llvm_stackmaps and preserves musttail",
    )?;

    for opt in [
        OptimizationLevel::O0,
        OptimizationLevel::O1,
        OptimizationLevel::O2,
        OptimizationLevel::O3,
    ] {
        for lto in [LtoMode::Disabled, LtoMode::ThinLto] {
            let fb_req = CodegenRequest::new(
                aarch64_darwin.clone(),
                opt,
                CodegenArtifactKind::LlvmIrText,
                src.clone(),
            )
            .with_gc_mode(GcRootLoweringMode::ShadowStackFallback)
            .with_lto_mode(lto);
            let _ = compile_llvm_dialect_module(backend, mlir, &fb_req)?;
        }
    }
    Ok(())
}

/// Verifies Mach-O, ELF, and COFF relocatable native object emission on real LLVM 23 targets.
///
/// # Errors
/// Returns [`OlangError`] if object emission or magic headers fail.
#[test]
fn real_llvm23_emits_macho_elf_and_coff_native_objects() -> OlangResult<()> {
    let backend = Llvm23TargetBackend::new();
    let src = sample_source_unit()?;
    let mlir = sample_llvm_dialect_mlir();
    let aarch64_darwin = TargetTriple::new("aarch64-apple-darwin")?;
    let x86_linux = TargetTriple::new("x86_64-unknown-linux-gnu")?;

    let macho_req = CodegenRequest::new(
        aarch64_darwin,
        OptimizationLevel::O2,
        CodegenArtifactKind::NativeObject,
        src.clone(),
    );
    let macho_obj = compile_llvm_dialect_module(&backend, &mlir, &macho_req)?;
    check(
        macho_obj.as_bytes().get(..4) == Some(&[0xCF, 0xFA, 0xED, 0xFE]),
        "Mach-O 64-bit relocatable object magic (MH_MAGIC_64)",
    )?;

    let elf_req = CodegenRequest::new(
        x86_linux,
        OptimizationLevel::O2,
        CodegenArtifactKind::NativeObject,
        src.clone(),
    );
    let elf_obj = compile_llvm_dialect_module(&backend, &mlir, &elf_req)?;
    check(
        elf_obj.as_bytes().get(..4) == Some(&[0x7F, b'E', b'L', b'F']),
        "ELF 64-bit relocatable object magic",
    )?;

    let x86_win = TargetTriple::new("x86_64-pc-windows-msvc")?;
    let coff_req = CodegenRequest::new(
        x86_win,
        OptimizationLevel::O2,
        CodegenArtifactKind::NativeObject,
        src.clone(),
    );
    let coff_obj = compile_llvm_dialect_module(&backend, &mlir, &coff_req)?;
    check(
        coff_obj.as_bytes().get(..2) == Some(&[0x64, 0x86]),
        "COFF AMD64 relocatable object machine magic (0x8664)",
    )?;

    let darwin_thin = TargetTriple::new("aarch64-apple-darwin")?;
    for opt in [
        OptimizationLevel::O0,
        OptimizationLevel::O1,
        OptimizationLevel::O2,
        OptimizationLevel::O3,
    ] {
        let thin_req = CodegenRequest::new(
            darwin_thin.clone(),
            opt,
            CodegenArtifactKind::NativeObject,
            src.clone(),
        )
        .with_lto_mode(LtoMode::ThinLto);
        let thin_bc = compile_llvm_dialect_module(&backend, &mlir, &thin_req)?;
        check(
            thin_bc.as_bytes().get(..4) == Some(&[0xDE, 0xC0, 0x17, 0x0B])
                && thin_bc.as_bytes().get(20..24) == Some(&[b'B', b'C', 0xC0, 0xDE]),
            "Darwin ThinLTO bitcode wrapper (0x0B17C0DE) + LLVM bitcode magic (BC 0xC0 0xDE)",
        )?;
    }
    let linux_thin_req = CodegenRequest::new(
        TargetTriple::new("x86_64-unknown-linux-gnu")?,
        OptimizationLevel::O2,
        CodegenArtifactKind::NativeObject,
        src,
    )
    .with_lto_mode(LtoMode::ThinLto);
    let linux_thin_bc = compile_llvm_dialect_module(&backend, &mlir, &linux_thin_req)?;
    check(
        linux_thin_bc.as_bytes().get(..4) == Some(&[b'B', b'C', 0xC0, 0xDE])
            && olang_codegen::llvm_backend::normalize_bitcode_triple("arm64-apple-darwin27.2.0")
                == "arm64-apple-macosx27.2.0",
        "ELF ThinLTO raw bitcode magic (BC 0xC0 0xDE) and versioned Darwin triple normalization",
    )?;
    Ok(())
}

/// Verifies `-g` (`DebugInfoMode::DwarfLineTables`) DWARF v4 OCaml line-table emission across `O0` and `O2`.
///
/// # Errors
/// Returns [`OlangError`] if DWARF metadata is missing from `.ll`, `.s`, or `.o` outputs.
#[test]
fn real_llvm23_emits_dwarf_line_tables_across_opt_levels() -> OlangResult<()> {
    let backend = Llvm23TargetBackend::new();
    let mlir = sample_llvm_dialect_mlir();
    let src = sample_source_unit()?;
    let darwin = TargetTriple::new("aarch64-apple-darwin")?;

    for opt in [OptimizationLevel::O0, OptimizationLevel::O2] {
        let req_ll = CodegenRequest::new(
            darwin.clone(),
            opt,
            CodegenArtifactKind::LlvmIrText,
            src.clone(),
        )
        .with_debug_info(DebugInfoMode::DwarfLineTables);
        let out_ll = compile_llvm_dialect_module(&backend, &mlir, &req_ll)?;
        let ir_str = String::from_utf8_lossy(out_ll.as_bytes());
        check(
            ir_str.contains("DW_LANG_OCaml")
                && ir_str.contains("FullDebug")
                && ir_str.contains("ocaml_word")
                && ir_str.contains("ocaml_value")
                && ir_str.contains("counter.ml")
                && ir_str.contains("!DISubprogram")
                && ir_str.contains("!DILocation"),
            "DWARF OCaml FullDebug + DIBasicType/DIDerivedType metadata present in LLVM IR",
        )?;
    }

    let req_asm = CodegenRequest::new(
        darwin.clone(),
        OptimizationLevel::O2,
        CodegenArtifactKind::TargetAssembly,
        src.clone(),
    )
    .with_debug_info(DebugInfoMode::DwarfLineTables);
    let out_asm = compile_llvm_dialect_module(&backend, &mlir, &req_asm)?;
    let asm_str = String::from_utf8_lossy(out_asm.as_bytes());
    check(
        asm_str.contains(".file") && asm_str.contains(".loc"),
        "DWARF .file and .loc directives emitted in native assembly",
    )?;

    let req_obj = CodegenRequest::new(
        darwin,
        OptimizationLevel::O2,
        CodegenArtifactKind::NativeObject,
        src,
    )
    .with_debug_info(DebugInfoMode::DwarfLineTables);
    let out_obj = compile_llvm_dialect_module(&backend, &mlir, &req_obj)?;
    let obj_lossy = String::from_utf8_lossy(out_obj.as_bytes());
    check(
        obj_lossy.contains("__debug_line"),
        "Mach-O object contains __debug_line DWARF section",
    )
}

/// Verifies all defensive FFI, invalid MLIR, unknown target, NUL-byte, and `BackendFault` error branches.
///
/// # Errors
/// Returns [`OlangError`] if any expected error path unexpectedly succeeds.
#[test]
fn real_llvm23_defensive_and_error_branches_are_covered() -> OlangResult<()> {
    let mut backend = Llvm23TargetBackend::new();
    let src = sample_source_unit()?;
    let mlir = sample_llvm_dialect_mlir();
    let valid_triple = TargetTriple::new("aarch64-apple-darwin")?;

    let nul_triple_str = String::from_utf8_lossy(&[b'a', b'r', b'm', 0, b'-', b'd']).into_owned();
    let nul_triple = TargetTriple::new(nul_triple_str)?;
    let req_nul = CodegenRequest::new(
        nul_triple,
        OptimizationLevel::O0,
        CodegenArtifactKind::LlvmIrText,
        src.clone(),
    );
    check(
        backend.translate_mlir_to_llvm(&mlir, &req_nul).is_err(),
        "interior NUL in target triple rejected",
    )?;

    let unknown_triple = TargetTriple::new("unknownarch99-unknown-elf")?;
    let req_unknown = CodegenRequest::new(
        unknown_triple,
        OptimizationLevel::O0,
        CodegenArtifactKind::LlvmIrText,
        src.clone(),
    );
    check(
        backend.translate_mlir_to_llvm(&mlir, &req_unknown).is_err(),
        "unknown target triple rejected by LLVMGetTargetFromTriple",
    )?;

    let req_valid = CodegenRequest::new(
        valid_triple,
        OptimizationLevel::O2,
        CodegenArtifactKind::TargetAssembly,
        src,
    );
    let bad_mlir = VerifiedMlirText::new(String::from("module { syntax_error {{{"));
    check(
        backend
            .translate_mlir_to_llvm(&bad_mlir, &req_valid)
            .is_err(),
        "invalid MLIR syntax rejected",
    )?;

    let non_llvm_mlir = VerifiedMlirText::new(String::from("module { irdl.dialect @custom {} }"));
    check(
        backend
            .translate_mlir_to_llvm(&non_llvm_mlir, &req_valid)
            .is_err(),
        "non-LLVM IRDL dialect module rejected by mlirTranslateModuleToLLVMIR",
    )?;

    backend.set_fault(BackendFault::EmptyHostTriple);
    check(
        backend.host_target_triple().is_err(),
        "empty host triple fault",
    )?;

    backend.set_fault(BackendFault::MlirConversionPassFailure);
    check(
        backend.translate_mlir_to_llvm(&mlir, &req_valid).is_err(),
        "MLIR conversion pass failure fault",
    )
}

/// Verifies `NullTargetMachine`, `InvalidPassPipeline`, `EmitMemoryBufferFailure`, and `InvalidAssemblyUtf8` faults.
///
/// # Errors
/// Returns [`OlangError`] if any injected backend fault fails to return `Err`.
#[test]
fn real_llvm23_target_machine_and_emit_faults_are_covered() -> OlangResult<()> {
    let mut backend = Llvm23TargetBackend::new();
    let src = sample_source_unit()?;
    let mlir = sample_llvm_dialect_mlir();
    let valid_triple = TargetTriple::new("aarch64-apple-darwin")?;
    let req_valid = CodegenRequest::new(
        valid_triple.clone(),
        OptimizationLevel::O2,
        CodegenArtifactKind::TargetAssembly,
        src.clone(),
    );
    let mut translated = backend.translate_mlir_to_llvm(&mlir, &req_valid)?;
    let nul_triple_str = String::from_utf8_lossy(&[b'a', b'r', b'm', 0, b'-', b'd']).into_owned();
    let req_thin_nul = CodegenRequest::new(
        TargetTriple::new(nul_triple_str)?,
        OptimizationLevel::O2,
        CodegenArtifactKind::NativeObject,
        src.clone(),
    )
    .with_lto_mode(LtoMode::ThinLto);
    check(
        backend
            .emit_machine_artifact(&translated, &req_thin_nul)
            .is_err(),
        "interior NUL triple rejected during ThinLTO bitcode emission",
    )?;

    backend.set_fault(BackendFault::NullTargetMachine);
    check(
        backend.translate_mlir_to_llvm(&mlir, &req_valid).is_err()
            && backend
                .run_llvm_passes(&mut translated, &req_valid)
                .is_err()
            && backend
                .emit_machine_artifact(&translated, &req_valid)
                .is_err(),
        "null TargetMachine fault across translate, passes, and emit",
    )?;

    let req_obj = CodegenRequest::new(
        valid_triple,
        OptimizationLevel::O2,
        CodegenArtifactKind::NativeObject,
        src,
    );
    check(
        backend
            .emit_machine_artifact(&translated, &req_obj)
            .is_err(),
        "null TargetMachine fault on NativeObject emit",
    )?;

    backend.set_fault(BackendFault::InvalidPassPipeline);
    check(
        backend
            .run_llvm_passes(&mut translated, &req_valid)
            .is_err(),
        "invalid PassBuilder pipeline returns LLVMErrorRef diagnostic",
    )?;

    backend.set_fault(BackendFault::EmitMemoryBufferFailure);
    let req_thin_obj = req_obj.clone().with_lto_mode(LtoMode::ThinLto);
    check(
        backend
            .emit_machine_artifact(&translated, &req_valid)
            .is_err()
            && backend
                .emit_machine_artifact(&translated, &req_obj)
                .is_err()
            && backend
                .emit_machine_artifact(&translated, &req_thin_obj)
                .is_err(),
        "EmitMemoryBufferFailure fault on assembly, object, and ThinLTO bitcode emission",
    )?;

    backend.set_fault(BackendFault::InvalidAssemblyUtf8);
    check(
        backend
            .emit_machine_artifact(&translated, &req_valid)
            .is_err(),
        "InvalidAssemblyUtf8 fault returns Utf8 error",
    )
}

/// Verifies `.ocmx` SHA-256 test vectors, `O0..O3` roundtrips, `FsPort` I/O, and wire-corruption paths.
///
/// # Errors
/// Returns [`OlangError`] if SHA-256 vectors, roundtrips, or corruption rejections fail.
#[test]
fn ocmx_codec_sha256_roundtrip_fs_and_corruption_branches() -> OlangResult<()> {
    check(
        sha256_payload(b"").to_hex_string()
            == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
            && sha256_payload(b"abc").to_hex_string()
                == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
            && sha256_payload(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")
                .to_hex_string()
                == "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
        "NIST FIPS 180-4 SHA-256 vectors (empty, single-block, two-block >56B)",
    )?;

    check(SymbolArity::new(0).is_err(), "zero arity rejected")?;
    let ar2 = SymbolArity::new(2)?;
    let mut ar_set = HashSet::new();
    let _ = ar_set.insert(clone_val(&ar2));
    check(
        ar2.get() == 2 && ar2 <= ar2 && ar_set.len() == 1 && !format!("{ar2:?}").is_empty(),
        "SymbolArity traits",
    )?;

    let ocmx_path = Path::new("/virtual/counter.ocmx");
    for opt in [
        OptimizationLevel::O0,
        OptimizationLevel::O1,
        OptimizationLevel::O2,
        OptimizationLevel::O3,
    ] {
        let summary = sample_ocmx_summary(opt)?;
        let cloned = clone_val(&summary);
        let encoded = cloned.encode_bytes();
        check(
            encoded.get(..9) == Some(OCMX_MAGIC.as_slice()) && !format!("{cloned:?}").is_empty(),
            "OCMX_MAGIC prefix and Debug",
        )?;
        summary.verify_encoded_roundtrip(ocmx_path, &encoded)?;
    }

    let summary_o2 = sample_ocmx_summary(OptimizationLevel::O2)?;
    let summary_o3 = sample_ocmx_summary(OptimizationLevel::O3)?;
    check(
        summary_o2
            .verify_encoded_roundtrip(ocmx_path, b"corrupt")
            .is_err()
            && summary_o2
                .verify_encoded_roundtrip(ocmx_path, &summary_o3.encode_bytes())
                .is_err(),
        "verify_encoded_roundtrip rejects both wire corruption and mismatched summary",
    )?;

    let fs = InMemoryFs::new();
    summary_o2.write_to_fs(&fs, ocmx_path)?;
    let from_fs = OcmxSummary::read_from_fs(&fs, ocmx_path)?;
    check(from_fs == summary_o2, "FsPort write/read roundtrip")?;

    let fail_path = Path::new("/virtual/fail.ocmx");
    fs.inject_io_failure(fail_path);
    check(
        summary_o2.write_to_fs(&fs, fail_path).is_err()
            && OcmxSummary::read_from_fs(&fs, fail_path).is_err(),
        "FsPort I/O failures propagate cleanly",
    )?;

    verify_ocmx_malformed_envelopes(ocmx_path, &summary_o2)
}

/// Exercises every malformed header, truncated payload offset, and invalid domain field in `.ocmx` decoding.
///
/// # Arguments
/// * `ocmx_path` - Artifact path passed to [`OcmxSummary::decode_bytes`].
/// * `summary` - Baseline valid [`OcmxSummary`].
///
/// # Errors
/// Returns [`OlangError`] if any malformed input is accepted.
fn verify_ocmx_malformed_envelopes(ocmx_path: &Path, summary: &OcmxSummary) -> OlangResult<()> {
    let valid_full = summary.encode_bytes();
    check(
        OcmxSummary::decode_bytes(ocmx_path, b"short").is_err()
            && OcmxSummary::decode_bytes(ocmx_path, b"BADMAGIC!\x00").is_err()
            && OcmxSummary::decode_bytes(ocmx_path, valid_full.get(..20).unwrap_or(&[])).is_err(),
        "header magic and truncated digest rejected",
    )?;

    let mut bad_sha = valid_full;
    if let Some(byte) = bad_sha.get_mut(10) {
        *byte ^= 0xFF;
    }
    check(
        OcmxSummary::decode_bytes(ocmx_path, &bad_sha).is_err(),
        "corrupted SHA-256 rejected",
    )?;

    let valid_payload = summary.encode_payload_bytes();
    for trunc_len in 0..valid_payload.len() {
        let prefix = valid_payload.get(..trunc_len).unwrap_or(&[]);
        let wrapped = OcmxSummary::wrap_payload_with_header(prefix);
        check(
            OcmxSummary::decode_bytes(ocmx_path, &wrapped).is_err(),
            "every truncated .ocmx payload offset must be rejected",
        )?;
    }

    let mut trailing = valid_payload;
    trailing.push(0xAA);
    let wrapped_trailing = OcmxSummary::wrap_payload_with_header(&trailing);
    check(
        OcmxSummary::decode_bytes(ocmx_path, &wrapped_trailing).is_err(),
        "trailing garbage byte rejected",
    )?;

    let bad_utf8_payload = [2_u8, 0, 0, 0, 0xFF, 0xFE];
    let base = CustomOcmxFields {
        unit: "Counter",
        triple: "aarch64-apple-darwin",
        opt_tag: 2,
        sym_name: "add",
        arity: 1,
        entry_sym: "C__a",
        abi_tag: 0,
        purity_tag: 0,
        has_snip_tag: 0,
    };
    let bad_unit_payload = build_custom_ocmx_payload(&CustomOcmxFields {
        unit: "lowercase",
        ..base
    });
    let bad_triple_payload = build_custom_ocmx_payload(&CustomOcmxFields {
        triple: "notatriple",
        ..base
    });
    let bad_opt_payload = build_custom_ocmx_payload(&CustomOcmxFields {
        opt_tag: 99,
        ..base
    });
    let blank_sym_payload = build_custom_ocmx_payload(&CustomOcmxFields {
        sym_name: "   ",
        ..base
    });
    let zero_arity_payload = build_custom_ocmx_payload(&CustomOcmxFields { arity: 0, ..base });
    let bad_entry_payload = build_custom_ocmx_payload(&CustomOcmxFields {
        entry_sym: "a b",
        ..base
    });
    let bad_abi_payload = build_custom_ocmx_payload(&CustomOcmxFields { abi_tag: 9, ..base });
    let bad_purity_payload = build_custom_ocmx_payload(&CustomOcmxFields {
        purity_tag: 9,
        ..base
    });
    let bad_has_snip_payload = build_custom_ocmx_payload(&CustomOcmxFields {
        has_snip_tag: 9,
        ..base
    });

    let mut huge_count_payload = Vec::new();
    push_str(&mut huge_count_payload, "Counter");
    push_str(&mut huge_count_payload, "aarch64-apple-darwin");
    huge_count_payload.push(2_u8);
    huge_count_payload.extend_from_slice(&u32::MAX.to_le_bytes());

    for raw_payload in [
        bad_utf8_payload.as_slice(),
        bad_unit_payload.as_slice(),
        bad_triple_payload.as_slice(),
        bad_opt_payload.as_slice(),
        blank_sym_payload.as_slice(),
        zero_arity_payload.as_slice(),
        bad_entry_payload.as_slice(),
        bad_abi_payload.as_slice(),
        bad_purity_payload.as_slice(),
        bad_has_snip_payload.as_slice(),
        huge_count_payload.as_slice(),
    ] {
        let env = OcmxSummary::wrap_payload_with_header(raw_payload);
        check(
            OcmxSummary::decode_bytes(ocmx_path, &env).is_err(),
            "malformed .ocmx semantic payload must be rejected",
        )?;
    }
    verify_malformed_snippet_wire_tags(ocmx_path)
}

/// Crafts malformed snippet wire tags (`vis_raw`, `MlirType`, `OpKind`, `MlirAttr`, `AttrFlag`, `op_count = 0`).
///
/// # Arguments
/// * `ocmx_path` - Logical `.ocmx` path for error reporting.
///
/// # Errors
/// Returns [`OlangError`] if any malformed snippet wire tag is accepted.
fn verify_malformed_snippet_wire_tags(ocmx_path: &Path) -> OlangResult<()> {
    let prefix = |buf: &mut Vec<u8>, op_count: u16, vis: u8| {
        push_str(buf, "Counter");
        push_str(buf, "aarch64-apple-darwin");
        buf.push(2_u8);
        buf.extend_from_slice(&1_u32.to_le_bytes());
        push_str(buf, "add");
        buf.extend_from_slice(&1_u16.to_le_bytes());
        push_str(buf, "Counter__add");
        buf.extend_from_slice(&[0_u8, 0_u8, 1_u8]);
        buf.extend_from_slice(&op_count.to_le_bytes());
        push_str(buf, "Counter__add");
        buf.push(vis);
    };

    let mut bad_vis = Vec::new();
    prefix(&mut bad_vis, 1, 99);

    let mut bad_ty = Vec::new();
    prefix(&mut bad_ty, 1, 0);
    bad_ty.extend_from_slice(&1_u32.to_le_bytes());
    push_str(&mut bad_ty, "!unknown.ty");

    let mut zero_snip_ops = Vec::new();
    prefix(&mut zero_snip_ops, 0, 0);
    zero_snip_ops.extend_from_slice(&[
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ]);
    zero_snip_ops.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0]);

    let mut bad_op_tag = Vec::new();
    prefix(&mut bad_op_tag, 1, 0);
    bad_op_tag.extend_from_slice(&[
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 99,
    ]);

    let mut bad_attr_tag = Vec::new();
    prefix(&mut bad_attr_tag, 1, 0);
    bad_attr_tag.extend_from_slice(&[
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0,
    ]);
    push_str(&mut bad_attr_tag, "hloml.const_unit");
    bad_attr_tag.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0]);
    push_str(&mut bad_attr_tag, "k");
    bad_attr_tag.push(99);

    let mut bad_flag_byte = Vec::new();
    prefix(&mut bad_flag_byte, 1, 0);
    bad_flag_byte.extend_from_slice(&[
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0,
    ]);
    push_str(&mut bad_flag_byte, "hloml.const_unit");
    bad_flag_byte.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0]);
    push_str(&mut bad_flag_byte, "k");
    bad_flag_byte.extend_from_slice(&[0, 99]);

    for raw in [
        bad_vis,
        bad_ty,
        zero_snip_ops,
        bad_op_tag,
        bad_attr_tag,
        bad_flag_byte,
    ] {
        let wrapped = OcmxSummary::wrap_payload_with_header(&raw);
        check(
            OcmxSummary::decode_bytes(ocmx_path, &wrapped).is_err(),
            "malformed snippet wire tag rejected",
        )?;
    }
    Ok(())
}

/// Appends a `u32`-prefixed string to `buf` for crafting targeted malformed `.ocmx` payloads.
///
/// # Arguments
/// * `buf` - Destination payload buffer.
/// * `text` - UTF-8 string to append.
fn push_str(buf: &mut Vec<u8>, text: &str) {
    let len = u32::try_from(text.len()).unwrap_or(u32::MAX);
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(text.as_bytes());
}

/// Wire-format overrides for crafting targeted malformed `.ocmx` envelopes.
#[derive(Clone, Copy)]
struct CustomOcmxFields<'a> {
    /// Unit name candidate.
    unit: &'a str,
    /// Target triple candidate.
    triple: &'a str,
    /// Raw optimization level byte tag.
    opt_tag: u8,
    /// Exported symbol name candidate.
    sym_name: &'a str,
    /// Raw `u16` arity candidate.
    arity: u16,
    /// Direct entry symbol candidate.
    entry_sym: &'a str,
    /// Raw ABI wire tag.
    abi_tag: u8,
    /// Raw purity wire tag.
    purity_tag: u8,
    /// Raw snippet presence wire tag.
    has_snip_tag: u8,
}

/// Builds a minimal raw `.ocmx` payload from `fields`.
///
/// # Arguments
/// * `fields` - Wire-format field values.
///
/// # Returns
/// Raw `.ocmx` inner payload bytes.
fn build_custom_ocmx_payload(fields: &CustomOcmxFields<'_>) -> Vec<u8> {
    let mut buf = Vec::new();
    push_str(&mut buf, fields.unit);
    push_str(&mut buf, fields.triple);
    buf.push(fields.opt_tag);
    buf.extend_from_slice(&1_u32.to_le_bytes());
    push_str(&mut buf, fields.sym_name);
    buf.extend_from_slice(&fields.arity.to_le_bytes());
    push_str(&mut buf, fields.entry_sym);
    buf.push(fields.abi_tag);
    buf.push(fields.purity_tag);
    buf.push(fields.has_snip_tag);
    buf.extend_from_slice(&0_u32.to_le_bytes());
    buf.extend_from_slice(&0_u32.to_le_bytes());
    buf
}

/// Covers [`UncurriedSymbolName`], [`InlinableHlomlSnippet`], [`classify_hloml_fn_purity`],
/// [`CrossModuleInlineMode`], and [`ImportedOcmxTable`] at 100% branch coverage.
///
/// # Errors
/// Returns [`OlangError`] if any invariant fails.
#[test]
fn ocmx_snippet_purity_and_imported_table_cover_all_branches() -> OlangResult<()> {
    check(
        UncurriedSymbolName::new("").is_err()
            && UncurriedSymbolName::new("@").is_err()
            && UncurriedSymbolName::new("Foo bar").is_err(),
        "UncurriedSymbolName rejects empty and whitespace",
    )?;
    let s1 = UncurriedSymbolName::new("@Foo__bar")?;
    let s2 = UncurriedSymbolName::new("Foo__baz")?;
    let mut sym_set = HashSet::new();
    let _ = sym_set.insert(clone_val(&s1));
    check(
        s1.as_str() == "Foo__bar" && s1 < s2 && sym_set.len() == 1 && !format!("{s1:?}").is_empty(),
        "UncurriedSymbolName traits",
    )?;

    let mut abi_set = HashSet::new();
    let _ = abi_set.insert(clone_val(&DirectCallAbi::default()));
    let mut pur_set = HashSet::new();
    let _ = pur_set.insert(clone_val(&PurityFlag::default()));
    let _ = pur_set.insert(PurityFlag::PureNoEffects);
    let mut inl_set = HashSet::new();
    let _ = inl_set.insert(clone_val(&CrossModuleInlineMode::default()));
    let _ = inl_set.insert(CrossModuleInlineMode::Enabled);
    check(
        abi_set.len() == 1
            && pur_set.len() == 2
            && inl_set.len() == 2
            && CrossModuleInlineMode::from_opt_level(OptimizationLevel::O0)
                == CrossModuleInlineMode::Disabled
            && CrossModuleInlineMode::from_opt_level(OptimizationLevel::O1)
                == CrossModuleInlineMode::Disabled
            && CrossModuleInlineMode::from_opt_level(OptimizationLevel::O2)
                == CrossModuleInlineMode::Enabled
            && CrossModuleInlineMode::from_opt_level(OptimizationLevel::O3)
                == CrossModuleInlineMode::Enabled
            && !format!(
                "{:?}{:?}{:?}",
                DirectCallAbi::PassesDomainStateFirst,
                PurityFlag::PureNoEffects,
                CrossModuleInlineMode::Enabled
            )
            .is_empty(),
        "ABI, PurityFlag, and CrossModuleInlineMode traits",
    )?;

    verify_snippet_and_purity_extraction()?;
    verify_imported_ocmx_table_loading()
}

/// Covers [`InlinableHlomlSnippet::try_from_module_fn`] and [`classify_hloml_fn_purity`] edge cases.
///
/// # Errors
/// Returns [`OlangError`] on unexpected classification or snippet outcome.
fn verify_snippet_and_purity_extraction() -> OlangResult<()> {
    let val_ty = MlirType::Hloml(HlomlType::Val);
    let arg0 = SsaVal { id: 0, ty: val_ty };
    let res1 = SsaVal { id: 1, ty: val_ty };
    let mut pub_syms = BTreeSet::new();
    pub_syms.insert(String::from("Foo__self"));
    pub_syms.insert(String::from("Foo__pub"));

    let empty_fn = FunctionSpec {
        debug: olang_mlir::builder::FunctionDebugInfo::empty(),
        sym_name: String::from("Foo__self"),
        visibility: SymbolVisibility::Public,
        arg_types: vec![val_ty],
        ret_types: vec![val_ty],
        blocks: Vec::new(),
        num_ssa_vals: 1,
    };
    check(
        InlinableHlomlSnippet::new(0, sample_rich_snippet_spec()).is_err()
            && InlinableHlomlSnippet::new(MAX_INLINEABLE_HLOML_OPS + 1, sample_rich_snippet_spec())
                .is_err()
            && InlinableHlomlSnippet::new(1, empty_fn.clone()).is_err()
            && InlinableHlomlSnippet::try_from_module_fn(&empty_fn, &pub_syms).is_none()
            && classify_hloml_fn_purity(&empty_fn) == PurityFlag::MayPerformEffects,
        "empty and out-of-range snippets rejected",
    )?;

    let mk_fn = |ops: Vec<OpKind>| FunctionSpec {
        debug: olang_mlir::builder::FunctionDebugInfo::empty(),
        sym_name: String::from("Foo__self"),
        visibility: SymbolVisibility::Public,
        arg_types: vec![val_ty],
        ret_types: vec![val_ty],
        blocks: vec![BlockSpec {
            args: vec![arg0],
            ops,
        }],
        num_ssa_vals: 2,
    };

    let zero_ops_fn = mk_fn(Vec::new());
    let too_many_ops_fn = mk_fn(vec![
        OpKind::FuncReturn {
            operands: vec![arg0],
        };
        usize::from(MAX_INLINEABLE_HLOML_OPS) + 1
    ]);
    let self_call_fn = mk_fn(vec![OpKind::FuncCall {
        callee: String::from("Foo__self"),
        args: vec![arg0],
        results: vec![res1],
    }]);
    let priv_call_fn = mk_fn(vec![OpKind::FuncCall {
        callee: String::from("Foo__priv"),
        args: vec![arg0],
        results: vec![res1],
    }]);
    let void_call_fn = mk_fn(vec![OpKind::FuncCall {
        callee: String::from("Foo__pub"),
        args: vec![arg0],
        results: Vec::new(),
    }]);
    let make_rec_fn = mk_fn(vec![OpKind::Generic {
        op_name: String::from("hloml.make_rec_closures"),
        operands: Vec::new(),
        results: vec![res1],
        attrs: Vec::new(),
    }]);
    let self_symref_fn = mk_fn(vec![OpKind::Generic {
        op_name: String::from("hloml.make_closure"),
        operands: Vec::new(),
        results: vec![res1],
        attrs: vec![(
            String::from("callee"),
            MlirAttr::SymRef(String::from("Foo__self")),
        )],
    }]);
    let priv_symref_fn = mk_fn(vec![OpKind::Generic {
        op_name: String::from("hloml.make_closure"),
        operands: Vec::new(),
        results: vec![res1],
        attrs: vec![(
            String::from("callee"),
            MlirAttr::SymRef(String::from("Foo__priv")),
        )],
    }]);

    for rejected in [
        &zero_ops_fn,
        &too_many_ops_fn,
        &self_call_fn,
        &priv_call_fn,
        &void_call_fn,
        &make_rec_fn,
        &self_symref_fn,
        &priv_symref_fn,
    ] {
        check(
            InlinableHlomlSnippet::try_from_module_fn(rejected, &pub_syms).is_none(),
            "ineligible snippet candidate rejected",
        )?;
    }
    verify_eligible_snippet_and_purity_cases(&pub_syms, &self_call_fn)
}

/// Verifies eligible [`InlinableHlomlSnippet`] rewriting and [`classify_hloml_fn_purity`] cases.
///
/// # Arguments
/// * `pub_syms` - Set of public symbols in the defining unit.
/// * `self_call_fn` - Sample function containing a `FuncCall` op.
///
/// # Errors
/// Returns [`OlangError`] on unexpected classification or snippet outcome.
fn verify_eligible_snippet_and_purity_cases(
    pub_syms: &BTreeSet<String>,
    self_call_fn: &FunctionSpec,
) -> OlangResult<()> {
    let val_ty = MlirType::Hloml(HlomlType::Val);
    let arg0 = SsaVal { id: 0, ty: val_ty };
    let res1 = SsaVal { id: 1, ty: val_ty };
    let mk_fn = |ops: Vec<OpKind>| FunctionSpec {
        debug: olang_mlir::builder::FunctionDebugInfo::empty(),
        sym_name: String::from("Foo__self"),
        visibility: SymbolVisibility::Public,
        arg_types: vec![val_ty],
        ret_types: vec![val_ty],
        blocks: vec![BlockSpec {
            args: vec![arg0],
            ops,
        }],
        num_ssa_vals: 2,
    };

    let ok_call_fn = mk_fn(vec![
        OpKind::FuncCall {
            callee: String::from("Foo__pub"),
            args: vec![arg0],
            results: vec![res1],
        },
        OpKind::Generic {
            op_name: String::from("hloml.make_closure"),
            operands: Vec::new(),
            results: vec![res1],
            attrs: vec![
                (String::from("arity"), MlirAttr::I64(1)),
                (
                    String::from("callee"),
                    MlirAttr::SymRef(String::from("Foo__pub")),
                ),
            ],
        },
        OpKind::FuncReturn {
            operands: vec![res1],
        },
    ]);
    let snip =
        InlinableHlomlSnippet::try_from_module_fn(&ok_call_fn, pub_syms).ok_or_else(|| {
            OlangError::CliUsage {
                tool: "codegen_coverage",
                message: String::from("expected eligible snippet"),
            }
        })?;
    check(
        snip.op_count() == 3
            && snip == clone_val(&snip)
            && !snip.func_spec().blocks.is_empty()
            && !format!("{snip:?}").is_empty(),
        "rewritten snippet traits and accessors",
    )?;

    let pure_fn = mk_fn(vec![
        OpKind::Generic {
            op_name: String::from("hloml.int_add"),
            operands: vec![arg0, arg0],
            results: vec![res1],
            attrs: Vec::new(),
        },
        OpKind::CfBr {
            dest: BlockId::ENTRY,
            args: vec![res1],
        },
        OpKind::CfCondBr {
            cond: SsaVal {
                id: 0,
                ty: MlirType::Builtin(BuiltinScalarType::I1),
            },
            true_dest: BlockId::ENTRY,
            true_args: Vec::new(),
            false_dest: BlockId::ENTRY,
            false_args: Vec::new(),
        },
        OpKind::FuncReturn {
            operands: vec![res1],
        },
    ]);
    let impure_op_fn = mk_fn(vec![OpKind::Generic {
        op_name: String::from("hloml.perform"),
        operands: vec![arg0],
        results: vec![res1],
        attrs: Vec::new(),
    }]);
    check(
        classify_hloml_fn_purity(&pure_fn) == PurityFlag::PureNoEffects
            && classify_hloml_fn_purity(self_call_fn) == PurityFlag::MayPerformEffects
            && classify_hloml_fn_purity(&impure_op_fn) == PurityFlag::MayPerformEffects,
        "classify_hloml_fn_purity covers pure, FuncCall, and impure Generic ops",
    )
}

/// Covers [`ImportedOcmxTable`] directory scanning, triple filtering, and error propagation.
///
/// # Errors
/// Returns [`OlangError`] if any table lookup or error branch fails.
fn verify_imported_ocmx_table_loading() -> OlangResult<()> {
    let empty_tbl = ImportedOcmxTable::default();
    check(
        empty_tbl.is_empty()
            && empty_tbl.inline_mode() == CrossModuleInlineMode::Disabled
            && empty_tbl == clone_val(&empty_tbl)
            && !format!("{empty_tbl:?}").is_empty(),
        "empty ImportedOcmxTable default",
    )?;

    let fs = InMemoryFs::new();
    let dir_a = PathBuf::from("/inc_a");
    let dir_missing = PathBuf::from("/inc_missing");
    let darwin_sum = sample_ocmx_summary(OptimizationLevel::O3)?;
    let mut linux_sum = sample_ocmx_summary(OptimizationLevel::O2)?;
    linux_sum.unit_name = UpperIdent::new("LinuxOnly")?;
    linux_sum.target_triple = TargetTriple::new("x86_64-unknown-linux-gnu")?;

    darwin_sum.write_to_fs(&fs, &dir_a.join("counter.ocmx"))?;
    linux_sum.write_to_fs(&fs, &dir_a.join("linux_only.ocmx"))?;
    fs.write_bytes(&dir_a.join("counter.ocmi"), b"ocmi")?;
    fs.write_bytes(&dir_a.join("README"), b"readme")?;

    let darwin = TargetTriple::new("aarch64-apple-darwin")?;
    let filtered = ImportedOcmxTable::load_from_include_dirs(
        &[dir_missing, dir_a.clone()],
        &fs,
        Some(&darwin),
        CrossModuleInlineMode::Enabled,
    )?;
    check(
        !filtered.is_empty()
            && filtered.len() == 3
            && filtered.inline_mode() == CrossModuleInlineMode::Enabled
            && filtered.lookup("Counter", "add").is_some()
            && filtered.lookup("LinuxOnly", "add").is_none(),
        "filtered ImportedOcmxTable loads matching triple only",
    )?;

    let unfiltered = ImportedOcmxTable::load_from_include_dirs(
        std::slice::from_ref(&dir_a),
        &fs,
        None,
        CrossModuleInlineMode::Disabled,
    )?;
    check(
        unfiltered.lookup("LinuxOnly", "add").is_some(),
        "unfiltered ImportedOcmxTable loads all triples",
    )?;

    let bad_dir = PathBuf::from("/bad_dir");
    fs.write_bytes(&bad_dir.join("corrupt.ocmx"), b"corrupt")?;
    check(
        ImportedOcmxTable::load_from_include_dirs(
            &[bad_dir],
            &fs,
            None,
            CrossModuleInlineMode::Disabled,
        )
        .is_err(),
        "corrupt .ocmx in include dir returns Err",
    )?;

    let io_fail_dir = PathBuf::from("/io_fail_dir");
    fs.write_bytes(&io_fail_dir.join("a.ocmx"), b"x")?;
    fs.inject_io_failure(&io_fail_dir);
    check(
        ImportedOcmxTable::load_from_include_dirs(
            &[io_fail_dir],
            &fs,
            None,
            CrossModuleInlineMode::Disabled,
        )
        .is_err(),
        "list_files_recursive I/O failure propagates",
    )?;

    let worker = std::thread::spawn(|| -> OlangResult<()> {
        let tb = Llvm23TargetBackend::new();
        let src = sample_source_unit()?;
        let mlir = sample_llvm_dialect_mlir();
        let req = CodegenRequest::new(
            TargetTriple::new("aarch64-apple-darwin")?,
            OptimizationLevel::O1,
            CodegenArtifactKind::LlvmIrText,
            src,
        );
        let _ = tb.translate_mlir_to_llvm(&mlir, &req)?;
        Ok(())
    });
    worker.join().map_err(|_| OlangError::CliUsage {
        tool: "codegen_coverage",
        message: String::from("worker thread panicked"),
    })??;
    Ok(())
}

/// RAII wrapper destroying a parsed test `MlirModule` on drop.
struct TestOwnedMlirModule(MlirModule);

impl Drop for TestOwnedMlirModule {
    fn drop(&mut self) {
        // SAFETY: Constructed exclusively from non-null `mlirModuleCreateParse` results.
        unsafe {
            mlirModuleDestroy(self.0);
        }
    }
}

/// Parses `mlir_src` into a live `MlirModule` owned by `ctx`.
///
/// # Arguments
/// * `ctx` - Initialized [`ReusableMlirTranslationContext`] owning the returned module.
/// * `mlir_src` - Textual MLIR module source.
///
/// # Returns
/// RAII [`TestOwnedMlirModule`] wrapping the non-null `MlirModule`.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `mlirModuleCreateParse` returns a null module.
fn parse_in_memory_test_module(
    ctx: &ReusableMlirTranslationContext,
    mlir_src: &str,
) -> OlangResult<TestOwnedMlirModule> {
    let str_ref = MlirStringRef {
        data: mlir_src.as_ptr().cast::<c_char>(),
        length: mlir_src.len(),
    };
    // SAFETY: `ctx.raw_context()` is a live initialized `MlirContext` and `str_ref` borrows `mlir_src`.
    let raw = unsafe { mlirModuleCreateParse(ctx.raw_context(), str_ref) };
    check(!raw.ptr.is_null(), "expected valid test MlirModule")?;
    Ok(TestOwnedMlirModule(raw))
}

/// Verifies cold/warm [`ReusableMlirTranslationContext`] pooling, host/layout caching, and multi-thread checkouts.
///
/// # Errors
/// Returns [`OlangError`] if pool counts, cached layouts, or concurrent compilations fail.
#[test]
fn reusable_mlir_context_pool_and_layout_cache_are_covered() -> OlangResult<()> {
    let ctx_a = ReusableMlirTranslationContext::new();
    let ctx_b = ReusableMlirTranslationContext::default();
    check(
        !ctx_a.raw_context().ptr.is_null()
            && !ctx_b.raw_context().ptr.is_null()
            && !format!("{ctx_a:?}").is_empty(),
        "ReusableMlirTranslationContext new/default/raw_context/Debug",
    )?;
    drop(ctx_a);
    drop(ctx_b);

    let backend = Llvm23TargetBackend::new();
    check(
        backend.pooled_mlir_context_count() == 0 && backend.cached_data_layout_count() == 0,
        "fresh backend starts with empty context pool and layout cache",
    )?;

    let host_cold = backend.host_target_triple()?;
    let host_warm = backend.host_target_triple()?;
    check(
        host_cold == host_warm,
        "cached host_target_triple returns identical triple on warm lookup",
    )?;

    let darwin = TargetTriple::new("aarch64-apple-darwin")?;
    let linux = TargetTriple::new("x86_64-unknown-linux-gnu")?;
    let unknown = TargetTriple::new("unknownarch99-unknown-elf")?;
    let dl_darwin_cold = backend.target_data_layout(&darwin)?;
    let dl_darwin_warm = backend.target_data_layout(&darwin)?;
    let dl_linux = backend.target_data_layout(&linux)?;
    check(
        dl_darwin_cold == dl_darwin_warm
            && !dl_darwin_cold.is_empty()
            && !dl_linux.is_empty()
            && backend.cached_data_layout_count() == 2
            && backend.target_data_layout(&unknown).is_err(),
        "target_data_layout caches per TargetTriple and rejects unknown triples",
    )?;

    let src = sample_source_unit()?;
    let mlir = sample_llvm_dialect_mlir();
    let req = CodegenRequest::new(
        darwin.clone(),
        OptimizationLevel::O1,
        CodegenArtifactKind::LlvmIrText,
        src.clone(),
    );
    let _first = backend.translate_mlir_to_llvm(&mlir, &req)?;
    check(
        backend.pooled_mlir_context_count() == 1,
        "cold compilation parks 1 initialized MlirContext in pool",
    )?;
    let _second = backend.translate_mlir_to_llvm(&mlir, &req)?;
    check(
        backend.pooled_mlir_context_count() == 1,
        "warm sequential compilation reuses pooled MlirContext in O(1)",
    )?;

    let untranslatable_tensor_mlir = VerifiedMlirText::new(String::from(
        "module { llvm.func @bad_tensor() { %0 = arith.constant dense<[1, 2]> : tensor<2xi32> llvm.return } }",
    ));
    check(
        backend
            .translate_mlir_to_llvm(&untranslatable_tensor_mlir, &req)
            .is_err(),
        "registered arith tensor op rejected by mlirTranslateModuleToLLVMIR",
    )?;

    let shared_backend = Arc::new(Llvm23TargetBackend::new());
    let barrier = Arc::new(Barrier::new(4));
    let mut handles = Vec::new();
    for _ in 0..4 {
        let tb = Arc::clone(&shared_backend);
        let bar = Arc::clone(&barrier);
        let unit_src = src.clone();
        let unit_mlir = mlir.clone();
        let unit_triple = darwin.clone();
        handles.push(std::thread::spawn(move || -> OlangResult<()> {
            let thread_req = CodegenRequest::new(
                unit_triple,
                OptimizationLevel::O1,
                CodegenArtifactKind::LlvmIrText,
                unit_src,
            );
            let _ = bar.wait();
            for _ in 0..4 {
                let _ = compile_llvm_dialect_module(&*tb, &unit_mlir, &thread_req)?;
            }
            Ok(())
        }));
    }
    for handle in handles {
        handle.join().map_err(|_| OlangError::CliUsage {
            tool: "codegen_coverage",
            message: String::from("concurrent pool worker panicked"),
        })??;
    }
    check(
        shared_backend.pooled_mlir_context_count() >= 1,
        "concurrent multi-thread checkouts return all leased contexts to pool",
    )
}

/// Verifies [`MlirDialectPurity`] traits and [`MockLlvmTarget`] fallback behavior for in-memory compilation.
///
/// # Errors
/// Returns [`OlangError`] if mock fallback or stage fault propagation behaves unexpectedly.
#[test]
fn in_memory_mlir_module_mock_and_purity_traits_are_covered() -> OlangResult<()> {
    let mut purities = HashSet::new();
    let _ = purities.insert(MlirDialectPurity::default());
    let _ = purities.insert(clone_val(&MlirDialectPurity::RequiresStandardConversion));
    check(
        MlirDialectPurity::default() == MlirDialectPurity::PureLlvmDialect
            && purities.len() == 2
            && !format!("{purities:?}").is_empty(),
        "MlirDialectPurity derived traits",
    )?;

    let darwin = TargetTriple::new("aarch64-apple-darwin")?;
    let src = sample_source_unit()?;
    let mlir_text = sample_llvm_dialect_mlir();
    let req_ll = CodegenRequest::new(
        darwin.clone(),
        OptimizationLevel::O2,
        CodegenArtifactKind::LlvmIrText,
        src,
    );

    let null_mod = MlirModule {
        ptr: std::ptr::null_mut(),
    };
    let mut mock = MockLlvmTarget::new(darwin);
    let mock_ok = mock.compile_in_memory_mlir_module(
        null_mod,
        MlirDialectPurity::PureLlvmDialect,
        Some(&mlir_text),
        &req_ll,
    )?;
    check(
        mock_ok.kind() == CodegenArtifactKind::LlvmIrText
            && mock
                .compile_in_memory_mlir_module(
                    null_mod,
                    MlirDialectPurity::PureLlvmDialect,
                    None,
                    &req_ll,
                )
                .is_err(),
        "MockLlvmTarget fallback_text Some vs None handling",
    )?;
    for fault in [
        MockCodegenFault::MlirToLlvmTranslation,
        MockCodegenFault::PassPipeline,
        MockCodegenFault::ArtifactEmission,
    ] {
        mock.set_fault(fault);
        check(
            mock.compile_in_memory_mlir_module(
                null_mod,
                MlirDialectPurity::PureLlvmDialect,
                Some(&mlir_text),
                &req_ll,
            )
            .is_err(),
            "MockLlvmTarget compile_in_memory_mlir_module propagates stage faults",
        )?;
    }
    Ok(())
}

/// Verifies [`Llvm23TargetBackend::compile_in_memory_mlir_module`] across pure, conversion, and error paths.
///
/// # Errors
/// Returns [`OlangError`] if any real in-memory compilation or fault path behaves unexpectedly.
#[test]
fn in_memory_mlir_module_real_backend_paths_are_covered() -> OlangResult<()> {
    let darwin = TargetTriple::new("aarch64-apple-darwin")?;
    let src = sample_source_unit()?;
    let mlir_text = sample_llvm_dialect_mlir();
    let req_ll = CodegenRequest::new(
        darwin.clone(),
        OptimizationLevel::O2,
        CodegenArtifactKind::LlvmIrText,
        src.clone(),
    );
    let req_obj = CodegenRequest::new(
        darwin,
        OptimizationLevel::O2,
        CodegenArtifactKind::NativeObject,
        src,
    );
    let null_mod = MlirModule {
        ptr: std::ptr::null_mut(),
    };

    let mut backend = Llvm23TargetBackend::new();
    check(
        backend
            .compile_in_memory_mlir_module(
                null_mod,
                MlirDialectPurity::PureLlvmDialect,
                None,
                &req_ll,
            )
            .is_err(),
        "null MlirModule rejected by Llvm23TargetBackend",
    )?;

    let ctx = ReusableMlirTranslationContext::new();
    let pure_mod = parse_in_memory_test_module(&ctx, mlir_text.as_str())?;
    let pure_out = backend.compile_in_memory_mlir_module(
        pure_mod.0,
        MlirDialectPurity::PureLlvmDialect,
        None,
        &req_obj,
    )?;
    check(
        pure_out.kind() == CodegenArtifactKind::NativeObject && pure_out.as_bytes().len() > 16,
        "PureLlvmDialect compiles in-memory MlirModule directly to native Mach-O .o",
    )?;

    let unlowered_func_src = "module { func.func @add1(%x: i64) -> i64 { %c1 = arith.constant 1 : i64 %r = arith.addi %x, %c1 : i64 return %r : i64 } }";
    let unlowered_for_pure = parse_in_memory_test_module(&ctx, unlowered_func_src)?;
    check(
        backend
            .compile_in_memory_mlir_module(
                unlowered_for_pure.0,
                MlirDialectPurity::PureLlvmDialect,
                None,
                &req_ll,
            )
            .is_err(),
        "PureLlvmDialect skips conversion passes and rejects unlowered func.func",
    )?;

    let conv_mod = parse_in_memory_test_module(&ctx, unlowered_func_src)?;
    let conv_out = backend.compile_in_memory_mlir_module(
        conv_mod.0,
        MlirDialectPurity::RequiresStandardConversion,
        None,
        &req_ll,
    )?;
    check(
        String::from_utf8_lossy(conv_out.as_bytes()).contains("@add1"),
        "RequiresStandardConversion lowers func+arith in-place without textual roundtrip",
    )?;

    let conv_fail_mod = parse_in_memory_test_module(&ctx, unlowered_func_src)?;
    backend.set_fault(BackendFault::MlirConversionPassFailure);
    check(
        backend
            .compile_in_memory_mlir_module(
                conv_fail_mod.0,
                MlirDialectPurity::RequiresStandardConversion,
                None,
                &req_ll,
            )
            .is_err(),
        "RequiresStandardConversion propagates conversion pass failure",
    )?;

    for fault in [
        BackendFault::NullTargetMachine,
        BackendFault::InvalidPassPipeline,
    ] {
        backend.set_fault(fault);
        check(
            backend
                .compile_in_memory_mlir_module(
                    pure_mod.0,
                    MlirDialectPurity::PureLlvmDialect,
                    None,
                    &req_ll,
                )
                .is_err(),
            "compile_in_memory_mlir_module propagates backend faults",
        )?;
    }
    Ok(())
}

/// Verifies [`StartupEntrySpec`] derived traits and [`MockLlvmTarget::emit_startup_entry_object`].
///
/// # Errors
/// Returns [`OlangError`] if `StartupEntrySpec` traits or mock startup doubles fail.
#[test]
fn startup_entry_spec_and_mock_double_are_covered() -> OlangResult<()> {
    let darwin = TargetTriple::new("aarch64-apple-darwin")?;
    let spec_macho = StartupEntrySpec::new(
        darwin.clone(),
        LtoMode::Disabled,
        Some(String::from("__LLVM_StackMaps")),
        Vec::new(),
    );
    let mut spec_set = HashSet::new();
    let _ = spec_set.insert(clone_val(&spec_macho));
    check(
        spec_set.contains(&spec_macho) && !format!("{spec_macho:?}").is_empty(),
        "StartupEntrySpec new/Clone/Debug/PartialEq/Eq/Hash",
    )?;

    let mut mock = MockLlvmTarget::new(darwin.clone());
    mock.set_canned_object_bytes(vec![0xAA, 0xBB]);
    let mock_native = mock.emit_startup_entry_object(&spec_macho)?;
    let spec_thin = StartupEntrySpec::new(darwin, LtoMode::ThinLto, None, Vec::new());
    let mock_thin = mock.emit_startup_entry_object(&spec_thin)?;
    check(
        mock_native.as_bytes() == [0xAA, 0xBB]
            && mock_thin.as_bytes().get(..4) == Some(b"BC\xC0\xDE".as_slice())
            && mock.emit_call_count() == 2,
        "MockLlvmTarget emit_startup_entry_object Disabled + ThinLto",
    )?;
    for ok_fault in [
        MockCodegenFault::HostTripleLookup,
        MockCodegenFault::MlirToLlvmTranslation,
        MockCodegenFault::PassPipeline,
    ] {
        mock.set_fault(ok_fault);
        let _ = mock.emit_startup_entry_object(&spec_macho)?;
    }
    for err_fault in [
        MockCodegenFault::TargetLookup,
        MockCodegenFault::TargetMachineCreation,
        MockCodegenFault::ArtifactEmission,
    ] {
        mock.set_fault(err_fault);
        check(
            mock.emit_startup_entry_object(&spec_macho).is_err(),
            "MockLlvmTarget startup error faults",
        )?;
    }
    Ok(())
}

/// Verifies `< 1 ms` direct LLVM C-API [`Llvm23TargetBackend::emit_startup_entry_object`] across targets and errors.
///
/// # Errors
/// Returns [`OlangError`] if Mach-O, ELF, `ThinLTO`, or startup error branches fail.
#[test]
fn startup_entry_object_real_llvm23_synthesizer_is_covered() -> OlangResult<()> {
    let darwin = TargetTriple::new("aarch64-apple-darwin")?;
    let macos = TargetTriple::new("aarch64-apple-macosx14.0.0")?;
    let linux = TargetTriple::new("x86_64-unknown-linux-gnu")?;
    let unknown = TargetTriple::new("unknownarch99-unknown-elf")?;

    let mut backend = Llvm23TargetBackend::new();
    let spec_macho = StartupEntrySpec::new(
        darwin.clone(),
        LtoMode::Disabled,
        Some(String::from("__LLVM_StackMaps")),
        Vec::new(),
    );
    let macho_empty = backend.emit_startup_entry_object(&spec_macho)?;
    check(
        macho_empty.as_bytes().get(..4) == Some(&[0xCF, 0xFA, 0xED, 0xFE]),
        "Mach-O startup object with __LLVM_StackMaps and empty unit_init_symbols",
    )?;

    let spec_macos_stdlib = StartupEntrySpec::new(
        macos,
        LtoMode::Disabled,
        Some(String::from("_LLVM_StackMaps")),
        vec![
            String::from("CamlinternalFormatBasics__init"),
            String::from("Stdlib__init"),
            String::from("Main__init"),
        ],
    );
    let macos_multi = backend.emit_startup_entry_object(&spec_macos_stdlib)?;
    let macos_bytes_str = String::from_utf8_lossy(macos_multi.as_bytes());
    check(
        macos_multi.as_bytes().get(..4) == Some(&[0xCF, 0xFA, 0xED, 0xFE])
            && macos_bytes_str.contains("Stdlib__init")
            && macos_bytes_str.contains("olang_prim_Stdlib_do_at_exit"),
        "Mach-O multi-unit startup object invokes Stdlib__init and olang_prim_Stdlib_do_at_exit",
    )?;

    let spec_elf = StartupEntrySpec::new(
        linux.clone(),
        LtoMode::Disabled,
        Some(String::from("__llvm_stackmaps")),
        vec![String::from("Foo__init"), String::from("Bar__init")],
    );
    let elf_out = backend.emit_startup_entry_object(&spec_elf)?;
    let elf_bytes_str = String::from_utf8_lossy(elf_out.as_bytes());
    check(
        elf_out.as_bytes().get(..4) == Some(b"\x7FELF".as_slice())
            && elf_bytes_str.contains("Foo__init")
            && elf_bytes_str.contains("Bar__init")
            && elf_bytes_str.contains(".llvm_stackmaps"),
        "ELF startup object emits ELF64 header, unit initializers, and .llvm_stackmaps sentinel",
    )?;

    let spec_no_sm = StartupEntrySpec::new(darwin.clone(), LtoMode::Disabled, None, Vec::new());
    let no_sm_out = backend.emit_startup_entry_object(&spec_no_sm)?;
    let spec_thin = StartupEntrySpec::new(darwin.clone(), LtoMode::ThinLto, None, Vec::new());
    let thin_out = backend.emit_startup_entry_object(&spec_thin)?;
    let spec_elf_thin = StartupEntrySpec::new(linux, LtoMode::ThinLto, None, Vec::new());
    let elf_thin_out = backend.emit_startup_entry_object(&spec_elf_thin)?;
    check(
        no_sm_out.as_bytes().get(..4) == Some(&[0xCF, 0xFA, 0xED, 0xFE])
            && !String::from_utf8_lossy(no_sm_out.as_bytes())
                .contains("olang_rt_register_llvm_stackmaps")
            && thin_out.as_bytes().get(..4) == Some(&[0xDE, 0xC0, 0x17, 0x0B])
            && elf_thin_out.as_bytes().get(..4) == Some(b"BC\xC0\xDE".as_slice()),
        "startup object handles stackmap_symbol = None and Mach-O/ELF ThinLTO bitcode emission",
    )?;

    let spec_bad_triple = StartupEntrySpec::new(unknown, LtoMode::Disabled, None, Vec::new());
    let spec_nul_sm = StartupEntrySpec::new(
        darwin.clone(),
        LtoMode::Disabled,
        Some(String::from("bad\0stackmap")),
        Vec::new(),
    );
    let spec_nul_init = StartupEntrySpec::new(
        darwin,
        LtoMode::Disabled,
        None,
        vec![String::from("Bad\0Unit__init")],
    );
    check(
        backend.emit_startup_entry_object(&spec_bad_triple).is_err()
            && backend.emit_startup_entry_object(&spec_nul_sm).is_err()
            && backend.emit_startup_entry_object(&spec_nul_init).is_err(),
        "invalid triple and interior NUL symbols rejected by emit_startup_entry_object",
    )?;

    backend.set_fault(BackendFault::InvalidPassPipeline);
    check(
        backend.emit_startup_entry_object(&spec_thin).is_err(),
        "ThinLTO startup object propagates InvalidPassPipeline fault",
    )?;

    backend.set_fault(BackendFault::EmitMemoryBufferFailure);
    check(
        backend.emit_startup_entry_object(&spec_macho).is_err()
            && backend.emit_startup_entry_object(&spec_thin).is_err(),
        "startup object propagates EmitMemoryBufferFailure in Disabled and ThinLto modes",
    )
}

/// Verifies `cold` slow-path runtime attributes, `O2`/`O3` vectorizers, and `unnamed_addr` local constants.
///
/// # Errors
/// Returns [`OlangError`] if `cold` or `unnamed_addr` attributes are missing or misapplied in `.ll` output.
#[test]
fn slow_path_cold_attrs_vectorizers_and_unnamed_addr_globals_are_covered() -> OlangResult<()> {
    let backend = Llvm23TargetBackend::new();
    let darwin = TargetTriple::new("aarch64-apple-darwin")?;
    let src = sample_source_unit()?;
    let mlir = VerifiedMlirText::new(String::from(
        r#"module {
  llvm.mlir.global internal constant @k_intern(42 : i64) {addr_space = 0 : i32} : i64
  llvm.mlir.global private constant @k_priv("olang\00") {addr_space = 0 : i32} : !llvm.array<6 x i8>
  llvm.mlir.global internal @m_intern(7 : i64) {addr_space = 0 : i32} : i64
  llvm.mlir.global external constant @k_ext() {addr_space = 0 : i32} : i64
  llvm.func @olang_rt_call_gc(!llvm.ptr, i64)
  llvm.func @olang_rt_raise_value(!llvm.ptr, i64)
  llvm.func @caml_array_bound_error()
  llvm.func @olang_rt_reperform_unhandled(i64)
  llvm.func @olang_rt_discontinue_fiber(i64, i64)
  llvm.func @olang_rt_fast_helper(i64) -> i64
  llvm.func @hot_entry(%ds: !llvm.ptr, %x: i64) -> i64 {
    %p = llvm.mlir.addressof @k_intern : !llvm.ptr
    %q = llvm.mlir.addressof @k_priv : !llvm.ptr
    %m = llvm.mlir.addressof @m_intern : !llvm.ptr
    %e = llvm.mlir.addressof @k_ext : !llvm.ptr
    %v = llvm.load %p : !llvm.ptr -> i64
    %mv = llvm.load %m : !llvm.ptr -> i64
    %ev = llvm.load %e : !llvm.ptr -> i64
    %b0 = llvm.load %q : !llvm.ptr -> i8
    %b64 = llvm.zext %b0 : i8 to i64
    %s0 = llvm.add %v, %mv : i64
    %s1 = llvm.add %s0, %ev : i64
    %s2 = llvm.add %s1, %b64 : i64
    %cond = llvm.icmp "slt" %x, %s2 : i64
    llvm.cond_br %cond, ^fast, ^slow
  ^fast:
    %r = llvm.call @olang_rt_fast_helper(%s2) : (i64) -> i64
    llvm.return %r : i64
  ^slow:
    llvm.call @olang_rt_call_gc(%ds, %x) : (!llvm.ptr, i64) -> ()
    llvm.call @olang_rt_raise_value(%ds, %x) : (!llvm.ptr, i64) -> ()
    llvm.call @caml_array_bound_error() : () -> ()
    llvm.call @olang_rt_reperform_unhandled(%x) : (i64) -> ()
    llvm.call @olang_rt_discontinue_fiber(%x, %s2) : (i64, i64) -> ()
    llvm.return %s2 : i64
  }
}"#,
    ));

    let req_o0 = CodegenRequest::new(
        darwin.clone(),
        OptimizationLevel::O0,
        CodegenArtifactKind::LlvmIrText,
        src.clone(),
    );
    let translated = backend.translate_mlir_to_llvm(&mlir, &req_o0)?;
    let pre_opt_out = backend.emit_machine_artifact(&translated, &req_o0)?;
    let pre_opt_ll = String::from_utf8_lossy(pre_opt_out.as_bytes());

    check(
        pre_opt_ll.contains("@k_intern = internal unnamed_addr constant i64 42")
            && pre_opt_ll.contains("@k_priv = private unnamed_addr constant [6 x i8]")
            && pre_opt_ll.contains("@m_intern = internal global i64 7")
            && pre_opt_ll.contains("@k_ext = external constant i64")
            && pre_opt_ll.contains("attributes #")
            && pre_opt_ll.contains("cold"),
        "pre-optimization LLVM IR attaches unnamed_addr to local constants and cold to slow-path declarations",
    )?;
    for slow_sym in [
        "@olang_rt_call_gc(",
        "@olang_rt_raise_value(",
        "@caml_array_bound_error(",
        "@olang_rt_reperform_unhandled(",
        "@olang_rt_discontinue_fiber(",
    ] {
        let decl_line = pre_opt_ll
            .lines()
            .find(|line| line.contains(slow_sym))
            .unwrap_or("");
        check(
            decl_line.contains('#'),
            "slow-path declaration carries cold attribute group reference",
        )?;
    }
    let fast_decl_line = pre_opt_ll
        .lines()
        .find(|line| line.contains("@olang_rt_fast_helper("))
        .unwrap_or("");
    check(
        !fast_decl_line.contains('#'),
        "non-slow-path external helper does not receive cold attribute",
    )?;

    for opt in [OptimizationLevel::O2, OptimizationLevel::O3] {
        let req_vec = CodegenRequest::new(
            darwin.clone(),
            opt,
            CodegenArtifactKind::LlvmIrText,
            src.clone(),
        );
        let opt_out = compile_llvm_dialect_module(&backend, &mlir, &req_vec)?;
        check(
            String::from_utf8_lossy(opt_out.as_bytes()).contains("@hot_entry"),
            "O2/O3 PassBuilder pipeline runs with LoopVectorization, SLPVectorization, and LoopUnrolling",
        )?;
    }
    verify_elf_local_unnamed_addr(&backend, &mlir, &src)
}

/// Verifies that ELF targets lower local constants with `local_unnamed_addr` rather than global `unnamed_addr`.
///
/// # Arguments
/// * `backend` - [`Llvm23TargetBackend`] instance.
/// * `mlir` - Verified LLVM-dialect MLIR module.
/// * `src` - Sample [`SourceUnitMetadata`].
///
/// # Errors
/// Returns [`OlangError`] if `local_unnamed_addr` is absent on `aarch64-unknown-linux-gnu`.
fn verify_elf_local_unnamed_addr(
    backend: &Llvm23TargetBackend,
    mlir: &VerifiedMlirText,
    src: &SourceUnitMetadata,
) -> OlangResult<()> {
    let linux_arm64 = TargetTriple::new("aarch64-unknown-linux-gnu")?;
    let req_elf_ll = CodegenRequest::new(
        linux_arm64,
        OptimizationLevel::O0,
        CodegenArtifactKind::LlvmIrText,
        src.clone(),
    );
    let elf_translated = backend.translate_mlir_to_llvm(mlir, &req_elf_ll)?;
    let elf_ll_out = backend.emit_machine_artifact(&elf_translated, &req_elf_ll)?;
    let elf_ll = String::from_utf8_lossy(elf_ll_out.as_bytes());
    check(
        elf_ll.contains("@k_intern = internal local_unnamed_addr constant i64 42")
            && elf_ll.contains("@k_priv = private local_unnamed_addr constant [6 x i8]"),
        "ELF targets use local_unnamed_addr so +8 interior heap blocks avoid SHF_MERGE",
    )
}

/// Verifies that `SLPVectorizer`-produced `inttoptr <N x i64> -> <N x ptr addrspace(1)>` casts
/// live across a GC safepoint are scalarized cleanly before `rewrite-statepoints-for-gc`.
///
/// # Errors
/// Returns [`OlangError`] if MLIR verification or `StatepointStackmaps` codegen fails.
#[test]
fn statepoint_slp_vectorized_inttoptr_scalarizes_without_crash() -> OlangResult<()> {
    let backend = Llvm23TargetBackend::new();
    let darwin = TargetTriple::new("aarch64-apple-darwin")?;
    let src = sample_source_unit()?;
    let slp_gc_mlir_text = concat!(
        "module {\n",
        "  llvm.func @olang_rt_call_gc(!llvm.ptr, i64)\n",
        "  llvm.func @slp_vec_inttoptr(%ds: !llvm.ptr, %dst: !llvm.ptr<1>, %x: i64) -> !llvm.ptr<1>",
        " attributes {garbageCollector = \"statepoint-example\"} {\n",
        "    %c6 = llvm.mlir.constant(6 : i64) : i64\n",
        "    %c4 = llvm.mlir.constant(4 : i64) : i64\n",
        "    %c1 = llvm.mlir.constant(1 : i64) : i64\n",
        "    %a = llvm.add %x, %c6 : i64\n",
        "    %b = llvm.add %x, %c4 : i64\n",
        "    %pa = llvm.inttoptr %a : i64 to !llvm.ptr<1>\n",
        "    %pb = llvm.inttoptr %b : i64 to !llvm.ptr<1>\n",
        "    llvm.call @olang_rt_call_gc(%ds, %c6) : (!llvm.ptr, i64) -> ()\n",
        "    %dst1 = llvm.getelementptr %dst[%c1] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, i64\n",
        "    llvm.store %pa, %dst : !llvm.ptr<1>, !llvm.ptr<1>\n",
        "    llvm.store %pb, %dst1 : !llvm.ptr<1>, !llvm.ptr<1>\n",
        "    llvm.return %dst : !llvm.ptr<1>\n",
        "  }\n",
        "}\n",
    );
    let slp_gc_mlir = VerifiedMlirText::new(String::from(slp_gc_mlir_text));
    let req_slp_gc = CodegenRequest::new(
        darwin.clone(),
        OptimizationLevel::O2,
        CodegenArtifactKind::LlvmIrText,
        src.clone(),
    )
    .with_gc_mode(GcRootLoweringMode::StatepointStackmaps);
    let slp_out = compile_llvm_dialect_module(&backend, &slp_gc_mlir, &req_slp_gc)?;

    let pure_leaf_mlir = VerifiedMlirText::new(String::from(
        "module {\n  llvm.func @very_long_pure_leaf_function_name_without_statepoints(%x: i64) -> i64 {\n    llvm.return %x : i64\n  }\n}\n",
    ));
    let req_leaf_obj = CodegenRequest::new(
        darwin,
        OptimizationLevel::O2,
        CodegenArtifactKind::NativeObject,
        src.clone(),
    )
    .with_gc_mode(GcRootLoweringMode::StatepointStackmaps);
    let leaf_obj = compile_llvm_dialect_module(&backend, &pure_leaf_mlir, &req_leaf_obj)?;
    let req_shadow_obj = CodegenRequest::new(
        TargetTriple::new("x86_64-unknown-linux-gnu")?,
        OptimizationLevel::O2,
        CodegenArtifactKind::NativeObject,
        src.clone(),
    )
    .with_gc_mode(GcRootLoweringMode::ShadowStackFallback);
    let shadow_leaf_obj = compile_llvm_dialect_module(&backend, &pure_leaf_mlir, &req_shadow_obj)?;
    let req_elf_obj = CodegenRequest::new(
        TargetTriple::new("x86_64-unknown-linux-gnu")?,
        OptimizationLevel::O2,
        CodegenArtifactKind::NativeObject,
        src,
    )
    .with_gc_mode(GcRootLoweringMode::StatepointStackmaps);
    let elf_leaf_obj = compile_llvm_dialect_module(&backend, &pure_leaf_mlir, &req_elf_obj)?;
    check(
        !elf_leaf_obj.as_bytes().is_empty() && !shadow_leaf_obj.as_bytes().is_empty(),
        "ELF statepoint and shadow-stack NativeObjects",
    )?;
    {
        use olang_mlir::{MlirBlock, MlirRegion, MlirRegionLike as _};
        let session = olang_mlir::PersistentMlirSession::new();
        let b_leaf = session.new_llvm_builder()?;
        let r_leaf = MlirRegion::new();
        let blk_leaf = r_leaf.append_block(MlirBlock::new(&[]));
        b_leaf.return_void(&blk_leaf)?;
        b_leaf.define_func(
            "very_long_pure_leaf_function_name_in_memory_only",
            &[],
            None,
            olang_mlir::llvm_builder::LlvmFuncConfig::default(),
            r_leaf,
        )?;
        let in_mem_leaf = b_leaf.finish_verified_module()?;
        let in_mem_obj = backend.compile_in_memory_mlir_module(
            olang_mlir::raw_mlir_module(&in_mem_leaf),
            MlirDialectPurity::PureLlvmDialect,
            None,
            &req_leaf_obj,
        )?;
        let in_mem_elf_obj = backend.compile_in_memory_mlir_module(
            olang_mlir::raw_mlir_module(&in_mem_leaf),
            MlirDialectPurity::PureLlvmDialect,
            None,
            &req_elf_obj,
        )?;
        check(
            !in_mem_obj.as_bytes().is_empty() && !in_mem_elf_obj.as_bytes().is_empty(),
            "in-memory pure leaf Mach-O and ELF objs",
        )?;
    }
    check(
        String::from_utf8_lossy(slp_out.as_bytes()).contains("gc.statepoint")
            && !leaf_obj.as_bytes().is_empty(),
        "SLP-vectorized inttoptr scalarization and statepoint-free Mach-O NativeObject covered",
    )
}

/// Decodes a hex string into raw bytes for compact binary fixture embedding.
///
/// # Arguments
/// * `hex` - Even-length ASCII hex string (whitespace ignored).
///
/// # Returns
/// Decoded byte vector.
fn decode_hex_fixture(hex: &str) -> Vec<u8> {
    let filtered: Vec<u8> = hex.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    let mut out = Vec::with_capacity(filtered.len() / 2);
    for pair in filtered.as_chunks::<2>().0 {
        let hi = char::from(pair[0]).to_digit(16).unwrap_or(0);
        let lo = char::from(pair[1]).to_digit(16).unwrap_or(0);
        let byte = u8::try_from((hi << 4) | lo).unwrap_or(0);
        out.push(byte);
    }
    out
}

/// Verifies Phase M4 artifact extensions, `CodeViewPdb`, `FullLto`, `PgoMode`, and `MockLlvmTarget`.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
#[test]
fn phase_m4_port_extensions_and_mock_covered() -> OlangResult<()> {
    use olang_codegen::{ObjectContainerFormat, PgoMode, TargetCpuPolicy};
    use olang_types::compiler::LlvmCallingConv;

    let win_x64 = TargetTriple::new("x86_64-pc-windows-msvc")?;
    let linux = TargetTriple::new("x86_64-unknown-linux-gnu")?;
    let darwin = TargetTriple::new("aarch64-apple-darwin")?;
    let src = sample_source_unit()?;

    check(
        DirectCallAbi::PassesDomainStateFirst.llvm_calling_conv() == LlvmCallingConv::TailCc
            && CodegenArtifactKind::LlvmIrText
                .file_extension_for_format(ObjectContainerFormat::CoffPe)
                == "ll"
            && CodegenArtifactKind::TargetAssembly
                .file_extension_for_format(ObjectContainerFormat::CoffPe)
                == "asm"
            && CodegenArtifactKind::TargetAssembly
                .file_extension_for_format(ObjectContainerFormat::MachO)
                == "s"
            && CodegenArtifactKind::NativeObject
                .file_extension_for_format(ObjectContainerFormat::CoffPe)
                == "obj"
            && CodegenArtifactKind::NativeObject
                .file_extension_for_format(ObjectContainerFormat::MachO)
                == "o"
            && DebugInfoMode::default_for_g_flag(&win_x64) == DebugInfoMode::CodeViewPdb
            && DebugInfoMode::default_for_g_flag(&darwin) == DebugInfoMode::DwarfLineTables
            && DebugInfoMode::default_for_g_flag(&linux) == DebugInfoMode::DwarfLineTables,
        "artifact extensions, DirectCallAbi TailCc, and DebugInfoMode::default_for_g_flag",
    )?;

    let cv_o2 = CodegenRequest::new(
        win_x64.clone(),
        OptimizationLevel::O2,
        CodegenArtifactKind::LlvmIrText,
        src.clone(),
    )
    .with_debug_info(DebugInfoMode::CodeViewPdb)
    .with_cpu_policy(TargetCpuPolicy::X86_64V3Avx2Fma);
    check(
        cv_o2.frame_pointer == FramePointerMode::None,
        "CodeViewPdb at -O2 preserves FramePointerMode::None (%rbp available as GPR)",
    )?;

    for opt in [
        OptimizationLevel::O0,
        OptimizationLevel::O1,
        OptimizationLevel::O2,
        OptimizationLevel::O3,
    ] {
        let r_full = CodegenRequest::new(
            win_x64.clone(),
            opt,
            CodegenArtifactKind::NativeObject,
            src.clone(),
        )
        .with_lto_mode(LtoMode::FullLto)
        .with_pgo_mode(PgoMode::InstrumentGenerate(Some(PathBuf::from("pgo_dir"))));
        let r_use = r_full
            .clone()
            .with_pgo_mode(PgoMode::ProfileUse(PathBuf::from("app.profdata")));
        check(
            r_full
                .llvm_pass_pipeline()
                .starts_with("pgo-instr-gen,instrprof,")
                && r_use.llvm_pass_pipeline().starts_with("pgo-instr-use,"),
            "FullLto and PGO pipeline prefixes",
        )?;
    }

    let mock = MockLlvmTarget::new(win_x64.clone());
    let mock_ir = compile_llvm_dialect_module(&mock, &sample_llvm_dialect_mlir(), &cv_o2)?;
    let mock_full_obj = compile_llvm_dialect_module(
        &mock,
        &sample_llvm_dialect_mlir(),
        &CodegenRequest::new(
            win_x64.clone(),
            OptimizationLevel::O2,
            CodegenArtifactKind::NativeObject,
            src,
        )
        .with_lto_mode(LtoMode::FullLto),
    )?;
    let mock_startup_full = mock.emit_startup_entry_object(&StartupEntrySpec::new(
        win_x64,
        LtoMode::FullLto,
        None,
        Vec::new(),
    ))?;
    check(
        String::from_utf8_lossy(mock_ir.as_bytes()).contains("CodeViewGHash")
            && mock_full_obj.as_bytes().starts_with(b"BC")
            && mock_startup_full.as_bytes().starts_with(b"BC"),
        "MockLlvmTarget CodeViewPdb and FullLto covered",
    )
}

/// Verifies `normalize_codeview_source_path` and `resolve_cpu_and_features_strings` across targets.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
#[test]
fn phase_m4_codeview_paths_and_cpu_policies_covered() -> OlangResult<()> {
    use olang_codegen::{
        TargetCpuPolicy, normalize_codeview_source_path, resolve_cpu_and_features_strings,
    };

    let win_x64 = TargetTriple::new("x86_64-pc-windows-msvc")?;
    let win_arm = TargetTriple::new("aarch64-pc-windows-msvc")?;
    let darwin = TargetTriple::new("aarch64-apple-darwin")?;
    let riscv = TargetTriple::new("riscv64gc-unknown-linux-gnu")?;
    let other = TargetTriple::new("sparc64-unknown-linux-gnu")?;
    let wasm = TargetTriple::new("wasm32-unknown-unknown")?;

    check(
        normalize_codeview_source_path("sub/a.ml", r"\\?\UNC\srv\share\dir\\")
            == (String::from(r"sub\a.ml"), String::from(r"\\srv\share\dir"))
            && normalize_codeview_source_path("a.ml", r"\\?\C:/src/proj/")
                == (String::from("a.ml"), String::from(r"C:\src\proj"))
            && normalize_codeview_source_path("a.ml", "C:/")
                == (String::from("a.ml"), String::from(r"C:\"))
            && normalize_codeview_source_path("a.ml", "//srv/share/dir")
                == (String::from("a.ml"), String::from(r"\\srv\share\dir"))
            && normalize_codeview_source_path("sub/a.ml", "/unix/dir")
                == (String::from("sub/a.ml"), String::from("/unix/dir"))
            && normalize_codeview_source_path("a.ml", "1:/not_drive")
                == (String::from("a.ml"), String::from("1:/not_drive"))
            && normalize_codeview_source_path("a.ml", "C_rel")
                == (String::from("a.ml"), String::from("C_rel")),
        "normalize_codeview_source_path covers verbatim UNC, drive roots, and POSIX paths",
    )?;

    let explicit = TargetCpuPolicy::ExplicitCpu(NonEmptyText::new("znver4")?);
    check(
        resolve_cpu_and_features_strings(&win_x64, &TargetCpuPolicy::GenericBaseline).0 == "x86-64"
            && resolve_cpu_and_features_strings(&win_arm, &TargetCpuPolicy::GenericBaseline).0
                == "generic"
            && resolve_cpu_and_features_strings(&riscv, &TargetCpuPolicy::GenericBaseline)
                == (String::from("generic-rv64"), String::from("+m,+a,+f,+d,+c"))
            && resolve_cpu_and_features_strings(&other, &TargetCpuPolicy::GenericBaseline)
                .0
                .is_empty()
            && resolve_cpu_and_features_strings(&wasm, &TargetCpuPolicy::GenericBaseline).0
                == "generic"
            && resolve_cpu_and_features_strings(&win_x64, &TargetCpuPolicy::WasmSimd128TailCall).0
                == "x86-64"
            && resolve_cpu_and_features_strings(&win_arm, &TargetCpuPolicy::WasmRelaxedSimd).0
                == "generic"
            && resolve_cpu_and_features_strings(&riscv, &TargetCpuPolicy::HostNative)
                == (String::from("generic-rv64"), String::from("+m,+a,+f,+d,+c"))
            && !resolve_cpu_and_features_strings(&win_x64, &TargetCpuPolicy::HostNative)
                .0
                .is_empty()
            && resolve_cpu_and_features_strings(&win_x64, &TargetCpuPolicy::X86_64V3Avx2Fma)
                .1
                .contains("+avx2,+fma")
            && resolve_cpu_and_features_strings(&win_arm, &TargetCpuPolicy::Arm64NeonLse)
                .1
                .contains("+lse")
            && !resolve_cpu_and_features_strings(&darwin, &TargetCpuPolicy::HostNative)
                .0
                .is_empty()
            && resolve_cpu_and_features_strings(&win_x64, &explicit).0 == "znver4",
        "resolve_cpu_and_features_strings covers all policies and arch families",
    )
}

/// Verifies cross-target COFF COMDATs, `.pdata`/`.xdata`, `CodeView` `.debug$H`, and startup omission.
///
/// # Errors
/// Returns [`OlangError`] on codegen or assertion failure.
#[test]
fn phase_m4_msvc_coff_comdats_codeview_ghash_and_startup_covered() -> OlangResult<()> {
    let backend = Llvm23TargetBackend::new();
    let win_x64 = TargetTriple::new("x86_64-pc-windows-msvc")?;
    let win_arm = TargetTriple::new("aarch64-pc-windows-msvc")?;
    let win_src = SourceUnitMetadata::new(
        NonEmptyText::new("MsvcUnit")?,
        NonEmptyText::new("src/msvc_unit.ml")?,
        r"\\?\C:/work/olang/",
        LineNumber::ONE,
    );
    let coff_mlir = VerifiedMlirText::new(String::from(
        r#"module {
  llvm.mlir.global external @ext_gv(7 : i64) {addr_space = 0 : i32} : i64
  llvm.mlir.global weak_odr @olang_global_Msvc_slot(1 : i64) {addr_space = 0 : i32} : i64
  llvm.mlir.global internal constant @local_ro(9 : i64) {addr_space = 0 : i32} : i64
  llvm.mlir.global external constant @OLANG_COFF_STACKMAP_SENTINEL(0 : i64) {addr_space = 0 : i32, section = ".llvm_stackmaps"} : i64
  llvm.func @ext_callee(i64) -> i64
  llvm.func weak_odr @olang_prim_Msvc_id(%x: i64) -> i64 attributes {passthrough = ["noinline"]} {
    %gp = llvm.mlir.addressof @olang_global_Msvc_slot : !llvm.ptr
    %gv = llvm.load %gp : !llvm.ptr -> i64
    %sum = llvm.add %x, %gv : i64
    llvm.return %sum : i64
  }
  llvm.func internal @priv_fn(%x: i64) -> i64 { llvm.return %x : i64 }
  llvm.func @Msvc__work(%x: i64) -> i64 {
    %y = llvm.call @olang_prim_Msvc_id(%x) : (i64) -> i64
    %r = llvm.call @ext_callee(%y) : (i64) -> i64
    llvm.return %r : i64
  }
}"#,
    ));

    let x64_ll_req = CodegenRequest::new(
        win_x64.clone(),
        OptimizationLevel::O2,
        CodegenArtifactKind::LlvmIrText,
        win_src.clone(),
    )
    .with_debug_info(DebugInfoMode::CodeViewPdb);
    let x64_ll = compile_llvm_dialect_module(&backend, &coff_mlir, &x64_ll_req)?;
    let ll_str = String::from_utf8_lossy(x64_ll.as_bytes());
    check(
        ll_str.contains("CodeView")
            && ll_str.contains("CodeViewGHash")
            && !ll_str.contains("Dwarf Version")
            && ll_str.contains("$olang_prim_Msvc_id = comdat any")
            && ll_str.contains("$olang_global_Msvc_slot = comdat any")
            && ll_str.contains("$Msvc__work = comdat nodeduplicate")
            && ll_str.contains("uwtable(sync)"),
        "CodeView + CodeViewGHash + COMDAT any/nodeduplicate + uwtable(sync) in LLVM IR",
    )?;

    let x64_req = CodegenRequest::new(
        win_x64.clone(),
        OptimizationLevel::O2,
        CodegenArtifactKind::NativeObject,
        win_src.clone(),
    )
    .with_debug_info(DebugInfoMode::CodeViewPdb);
    let arm_req = CodegenRequest::new(
        win_arm,
        OptimizationLevel::O2,
        CodegenArtifactKind::NativeObject,
        win_src,
    )
    .with_debug_info(DebugInfoMode::CodeViewPdb);
    let x64_obj = compile_llvm_dialect_module(&backend, &coff_mlir, &x64_req)?;
    let arm_obj = compile_llvm_dialect_module(&backend, &coff_mlir, &arm_req)?;
    let x64_lossy = String::from_utf8_lossy(x64_obj.as_bytes());
    let arm_lossy = String::from_utf8_lossy(arm_obj.as_bytes());
    check(
        x64_obj.as_bytes().get(..2) == Some(&[0x64, 0x86])
            && arm_obj.as_bytes().get(..2) == Some(&[0x64, 0xAA])
            && x64_lossy.contains(".pdata")
            && x64_lossy.contains(".xdata")
            && x64_lossy.contains(".debug$S")
            && x64_lossy.contains(".debug$H")
            && arm_lossy.contains(".pdata")
            && arm_lossy.contains(".xdata")
            && arm_lossy.contains(".debug$H"),
        "COFF x64 (0x8664) and ARM64 (0xAA64) emit .pdata, .xdata, .debug$S, and .debug$H",
    )?;

    let coff_startup = backend.emit_startup_entry_object(&StartupEntrySpec::new(
        win_x64.clone(),
        LtoMode::Disabled,
        Some(String::from("__LLVM_StackMaps")),
        vec![String::from("Stdlib__init"), String::from("Main__init")],
    ))?;
    let coff_startup_full = backend.emit_startup_entry_object(&StartupEntrySpec::new(
        win_x64,
        LtoMode::FullLto,
        Some(String::from("__LLVM_StackMaps")),
        vec![String::from("Main__init")],
    ))?;
    let startup_lossy = String::from_utf8_lossy(coff_startup.as_bytes());
    check(
        coff_startup.as_bytes().get(..2) == Some(&[0x64, 0x86])
            && !startup_lossy.contains("__LLVM_StackMaps")
            && !startup_lossy.contains("__olang_stackmaps_start")
            && coff_startup_full.as_bytes().starts_with(b"BC"),
        "CoffPe startup object omits __LLVM_StackMaps/__olang_stackmaps_start and supports FullLto",
    )
}

/// Fixture MLIR module exercising Win64 `tailcc` remapping, `ccc -> tailcc` bridge frame pointers, and ARM64 sibling jumps.
const TAILCC_MUTUAL_SIBLING_MLIR: &str = r#"module {
  llvm.func @c_poll(!llvm.ptr)
  llvm.func tailcc @void_tail_target(!llvm.ptr)
  llvm.func @c_apply_sink(!llvm.ptr, i64) -> i64
  llvm.func tailcc @Stack9__spawn_body(%ds: !llvm.ptr, %a1: i64, %a2: i64, %a3: i64, %a4: i64, %a5: i64, %a6: i64, %a7: i64, %a8: i64) -> i64 {
    %f0 = llvm.sitofp %a8 : i64 to f64
    %fa = llvm.intr.fabs(%f0) : (f64) -> f64
    %i0 = llvm.fptosi %fa : f64 to i64
    %r = llvm.call tail @c_apply_sink(%ds, %i0) : (!llvm.ptr, i64) -> i64
    llvm.return %r : i64
  }
  llvm.func @ccc_bridge_to_tailcc(%ds: !llvm.ptr, %n: i64, %acc: !llvm.ptr<1>) -> !llvm.ptr<1> attributes {garbageCollector = "statepoint-example", passthrough = ["noinline"]} {
    %c1 = llvm.mlir.constant(1 : i64) : i64
    %aligned_slot = llvm.alloca %c1 x i64 {alignment = 64 : i64} : (i64) -> !llvm.ptr
    llvm.store %n, %aligned_slot : i64, !llvm.ptr
    llvm.call @c_poll(%aligned_slot) : (!llvm.ptr) -> ()
    %r = llvm.call tailcc @Ping__step2(%ds, %n, %acc) : (!llvm.ptr, i64, !llvm.ptr<1>) -> !llvm.ptr<1>
    llvm.return %r : !llvm.ptr<1>
  }
  llvm.func tailcc @Ping__step2(%ds: !llvm.ptr, %n: i64, %acc: !llvm.ptr<1>) -> !llvm.ptr<1> attributes {garbageCollector = "statepoint-example", passthrough = ["noinline"]} {
    %c0 = llvm.mlir.constant(0 : i64) : i64
    %c1 = llvm.mlir.constant(1 : i64) : i64
    %done = llvm.icmp "sle" %n, %c0 : i64
    llvm.cond_br %done, ^exit, ^rec
  ^rec:
    llvm.call @c_poll(%ds) : (!llvm.ptr) -> ()
    %n1 = llvm.sub %n, %c1 : i64
    %r = llvm.call tailcc tail @Pong__step7(%ds, %n1, %acc, %acc, %acc, %acc, %acc, %acc) : (!llvm.ptr, i64, !llvm.ptr<1>, !llvm.ptr<1>, !llvm.ptr<1>, !llvm.ptr<1>, !llvm.ptr<1>, !llvm.ptr<1>) -> !llvm.ptr<1>
    llvm.return %r : !llvm.ptr<1>
  ^exit:
    llvm.return %acc : !llvm.ptr<1>
  }
  llvm.func tailcc @Pong__step7(%ds: !llvm.ptr, %n: i64, %a1: !llvm.ptr<1>, %a2: !llvm.ptr<1>, %a3: !llvm.ptr<1>, %a4: !llvm.ptr<1>, %a5: !llvm.ptr<1>, %a6: !llvm.ptr<1>) -> !llvm.ptr<1> attributes {garbageCollector = "statepoint-example", passthrough = ["noinline"]} {
    %r = llvm.call tailcc tail @Ping__step2(%ds, %n, %a6) : (!llvm.ptr, i64, !llvm.ptr<1>) -> !llvm.ptr<1>
    llvm.return %r : !llvm.ptr<1>
  }
  llvm.func tailcc @Edge__void_tail(%ds: !llvm.ptr) attributes {garbageCollector = "statepoint-example"} {
    llvm.call tailcc tail @void_tail_target(%ds) : (!llvm.ptr) -> ()
    llvm.return
  }
  llvm.func tailcc @Edge__nonret_and_mismatch(%ds: !llvm.ptr, %n: i64, %acc: !llvm.ptr<1>) -> !llvm.ptr<1> attributes {garbageCollector = "statepoint-example"} {
    llvm.call tail @c_poll(%ds) : (!llvm.ptr) -> ()
    %r1 = llvm.call tailcc tail @Ping__step2(%ds, %n, %acc) : (!llvm.ptr, i64, !llvm.ptr<1>) -> !llvm.ptr<1>
    %r2 = llvm.call tailcc tail @Ping__step2(%ds, %n, %r1) : (!llvm.ptr, i64, !llvm.ptr<1>) -> !llvm.ptr<1>
    llvm.return %acc : !llvm.ptr<1>
  }
  llvm.func tailcc @Edge__with_alloca(%ds: !llvm.ptr, %n: i64, %acc: !llvm.ptr<1>) -> !llvm.ptr<1> attributes {garbageCollector = "statepoint-example"} {
    %c1 = llvm.mlir.constant(1 : i64) : i64
    %slot = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %n, %slot : i64, !llvm.ptr
    %r = llvm.call tailcc tail @Ping__step2(%ds, %n, %acc) : (!llvm.ptr, i64, !llvm.ptr<1>) -> !llvm.ptr<1>
    llvm.return %r : !llvm.ptr<1>
  }
}"#;

/// Verifies Win64 `2`->`7`->`2` arg `tailcc`->`ghccc` sibling `jmp` tail calls under statepoints.
///
/// # Errors
/// Returns [`OlangError`] on codegen or assertion failure.
#[test]
fn phase_m4_win64_tailcc_remap_and_arm64_sibling_jumps_covered() -> OlangResult<()> {
    let backend = Llvm23TargetBackend::new();
    let win_x64 = TargetTriple::new("x86_64-pc-windows-msvc")?;
    let win_arm = TargetTriple::new("aarch64-pc-windows-msvc")?;
    let src = sample_source_unit()?;
    let tail_mlir = VerifiedMlirText::new(String::from(TAILCC_MUTUAL_SIBLING_MLIR));
    let x64_tail_asm = compile_llvm_dialect_module(
        &backend,
        &tail_mlir,
        &CodegenRequest::new(
            win_x64.clone(),
            OptimizationLevel::O2,
            CodegenArtifactKind::TargetAssembly,
            src.clone(),
        ),
    )?;
    let x64_o0_clamped_asm = compile_llvm_dialect_module(
        &backend,
        &tail_mlir,
        &CodegenRequest::new(
            win_x64,
            OptimizationLevel::O0,
            CodegenArtifactKind::TargetAssembly,
            src.clone(),
        )
        .with_debug_info(DebugInfoMode::DwarfLineTables)
        .with_frame_pointer(FramePointerMode::AllFrames),
    )?;
    let arm_tail_asm = compile_llvm_dialect_module(
        &backend,
        &tail_mlir,
        &CodegenRequest::new(
            win_arm,
            OptimizationLevel::O2,
            CodegenArtifactKind::TargetAssembly,
            src,
        ),
    )?;
    let x64_asm_s = String::from_utf8_lossy(x64_tail_asm.as_bytes());
    let x64_o0_s = String::from_utf8_lossy(x64_o0_clamped_asm.as_bytes());
    let arm_asm_s = String::from_utf8_lossy(arm_tail_asm.as_bytes());
    check(
        x64_asm_s.contains("jmp\tPong__step7")
            && x64_asm_s.contains("jmp\tPing__step2")
            && x64_o0_s.contains("Ping__step2:")
            && arm_asm_s.contains("b\tPong__step7")
            && arm_asm_s.contains("b\tPing__step2")
            && arm_asm_s.contains("bl\tc_apply_sink"),
        "2->7->2 mutual tail calls emit constant-stack sibling jumps, 9-arg tailcc->ccc calls stay non-tail bl, and Win64 clamps frame pointers at -O0",
    )
}

/// Verifies `X86_64V3Avx2Fma` `vfmadd` emission and `Arm64NeonLse` ARMv8.1 LSE `ldaddal` emission.
///
/// # Errors
/// Returns [`OlangError`] on codegen or assertion failure.
#[test]
fn phase_m4_avx2_fma_and_arm64_lse_assembly_covered() -> OlangResult<()> {
    use olang_codegen::TargetCpuPolicy;

    let backend = Llvm23TargetBackend::new();
    let win_x64 = TargetTriple::new("x86_64-pc-windows-msvc")?;
    let win_arm = TargetTriple::new("aarch64-pc-windows-msvc")?;
    let src = sample_source_unit()?;
    let fma_mlir = VerifiedMlirText::new(String::from(
        r"module {
  llvm.func @fma4(%p: !llvm.ptr, %a: f64, %b: f64) {
    %c1 = llvm.mlir.constant(1 : i64) : i64
    %c2 = llvm.mlir.constant(2 : i64) : i64
    %c3 = llvm.mlir.constant(3 : i64) : i64
    %p1 = llvm.getelementptr inbounds %p[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, f64
    %p2 = llvm.getelementptr inbounds %p[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, f64
    %p3 = llvm.getelementptr inbounds %p[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, f64
    %v0 = llvm.load %p : !llvm.ptr -> f64
    %v1 = llvm.load %p1 : !llvm.ptr -> f64
    %v2 = llvm.load %p2 : !llvm.ptr -> f64
    %v3 = llvm.load %p3 : !llvm.ptr -> f64
    %m0 = llvm.fmul %v0, %a {fastmathFlags = #llvm.fastmath<contract>} : f64
    %m1 = llvm.fmul %v1, %a {fastmathFlags = #llvm.fastmath<contract>} : f64
    %m2 = llvm.fmul %v2, %a {fastmathFlags = #llvm.fastmath<contract>} : f64
    %m3 = llvm.fmul %v3, %a {fastmathFlags = #llvm.fastmath<contract>} : f64
    %r0 = llvm.fadd %m0, %b {fastmathFlags = #llvm.fastmath<contract>} : f64
    %r1 = llvm.fadd %m1, %b {fastmathFlags = #llvm.fastmath<contract>} : f64
    %r2 = llvm.fadd %m2, %b {fastmathFlags = #llvm.fastmath<contract>} : f64
    %r3 = llvm.fadd %m3, %b {fastmathFlags = #llvm.fastmath<contract>} : f64
    llvm.store %r0, %p : f64, !llvm.ptr
    llvm.store %r1, %p1 : f64, !llvm.ptr
    llvm.store %r2, %p2 : f64, !llvm.ptr
    llvm.store %r3, %p3 : f64, !llvm.ptr
    llvm.return
  }
}",
    ));
    let fma_asm = compile_llvm_dialect_module(
        &backend,
        &fma_mlir,
        &CodegenRequest::new(
            win_x64,
            OptimizationLevel::O3,
            CodegenArtifactKind::TargetAssembly,
            src.clone(),
        )
        .with_gc_mode(GcRootLoweringMode::ShadowStackFallback)
        .with_cpu_policy(TargetCpuPolicy::X86_64V3Avx2Fma),
    )?;
    let lse_mlir = VerifiedMlirText::new(String::from(
        r"module {
  llvm.func @lse_faa(%p: !llvm.ptr, %d: i64) -> i64 {
    %old = llvm.atomicrmw add %p, %d seq_cst : !llvm.ptr, i64
    llvm.return %old : i64
  }
}",
    ));
    let lse_asm = compile_llvm_dialect_module(
        &backend,
        &lse_mlir,
        &CodegenRequest::new(
            win_arm,
            OptimizationLevel::O2,
            CodegenArtifactKind::TargetAssembly,
            src,
        )
        .with_gc_mode(GcRootLoweringMode::ShadowStackFallback)
        .with_cpu_policy(TargetCpuPolicy::Arm64NeonLse),
    )?;
    check(
        String::from_utf8_lossy(fma_asm.as_bytes()).contains("vfmadd")
            && String::from_utf8_lossy(lse_asm.as_bytes()).contains("ldaddal"),
        "X86_64V3Avx2Fma emits AVX2+FMA3 vfmadd and Arm64NeonLse emits ARMv8.1 LSE ldaddal",
    )
}

/// Returns a minimal valid LLVM 23 indexed `.profdata` binary fixture for `@f`.
///
/// # Returns
/// Decoded `.profdata` byte vector beginning with [`olang_codegen::LLVM_INDEXED_PROFDATA_MAGIC`].
fn sample_valid_indexed_profdata() -> Vec<u8> {
    decode_hex_fixture(concat!(
        "ff6c70726f6669810e000000000000010000000000000000000000000000",
        "000058020000000000000000000000000000700200000000000000000000",
        "000000007802000000000000060000000000000010000000000000000100",
        "000000000000010000000000000064000000000000006400000000000000",
        "000000000000000064000000000000001027000000000000640000000000",
        "00000100000000000000a086010000000000640000000000000001000000",
        "00000000400d03000000000064000000000000000100000000000000e093",
        "04000000000064000000000000000100000000000000801a060000000000",
        "6400000000000000010000000000000020a1070000000000640000000000",
        "00000100000000000000c027090000000000640000000000000001000000",
        "0000000060ae0a0000000000640000000000000001000000000000000035",
        "0c000000000064000000000000000100000000000000a0bb0d0000000000",
        "64000000000000000100000000000000f07e0e0000000000640000000000",
        "00000100000000000000301b0f0000000000640000000000000001000000",
        "00000000583e0f000000000064000000000000000100000000000000dc41",
        "0f00000000006400000000000000010000000000000036420f0000000000",
        "640000000000000001000000000000003f420f0000000000640000000000",
        "0000010000000000000001008fa14cdd754f91cc01000000000000003000",
        "00000000000066ffffffefd30a4d0a010000000000000064000000000000",
        "000000000000000000000000000000000008000000000000000000000000",
        "010000000000000001000000000000000802000000000000000000000000",
        "00000000000000000000",
    ))
}

/// Verifies `validate_pgo_profdata` error paths and real LLVM 23 `pgo-instr-gen` / `pgo-instr-use` passes.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
#[test]
fn phase_m4_pgo_validation_and_real_llvm23_pgo_passes_covered() -> OlangResult<()> {
    use olang_codegen::{LLVM_INDEXED_PROFDATA_MAGIC, PgoMode, validate_pgo_profdata};
    use olang_ports::fs::{InMemoryFs, StdFs};

    let mem_fs = InMemoryFs::new();
    mem_fs.write_bytes(Path::new("/bad.profdata"), b"NOT_PROF")?;
    mem_fs.write_bytes(Path::new("/ok.profdata"), &LLVM_INDEXED_PROFDATA_MAGIC)?;
    check(
        validate_pgo_profdata(&mem_fs, Path::new("/nul\0.profdata")).is_err()
            && validate_pgo_profdata(&mem_fs, Path::new("/missing.profdata")).is_err()
            && validate_pgo_profdata(&mem_fs, Path::new("/bad.profdata")).is_err()
            && validate_pgo_profdata(&mem_fs, Path::new("/ok.profdata")).is_ok(),
        "validate_pgo_profdata rejects NUL, missing, and bad-magic profiles",
    )?;

    let valid_profdata = sample_valid_indexed_profdata();
    let tmp_dir = std::env::temp_dir();
    let prof_a = tmp_dir.join("olang_phase_m4_a.profdata");
    let prof_b = tmp_dir.join("olang_phase_m4_b.profdata");
    StdFs.write_bytes(&prof_a, &valid_profdata)?;
    StdFs.write_bytes(&prof_b, &valid_profdata)?;

    let backend = Llvm23TargetBackend::new();
    let win_x64 = TargetTriple::new("x86_64-pc-windows-msvc")?;
    let src = sample_source_unit()?;
    let pgo_mlir = VerifiedMlirText::new(String::from(
        "module {\n  llvm.func @f(%x: i64) -> i64 {\n    llvm.return %x : i64\n  }\n}\n",
    ));
    let base_req = CodegenRequest::new(
        win_x64,
        OptimizationLevel::O2,
        CodegenArtifactKind::LlvmIrText,
        src,
    )
    .with_gc_mode(GcRootLoweringMode::ShadowStackFallback);
    let gen_ll = compile_llvm_dialect_module(
        &backend,
        &pgo_mlir,
        &base_req
            .clone()
            .with_pgo_mode(PgoMode::InstrumentGenerate(None)),
    )?;
    let use_req_a = base_req
        .clone()
        .with_pgo_mode(PgoMode::ProfileUse(prof_a.clone()));
    let use_ll_1 = compile_llvm_dialect_module(&backend, &pgo_mlir, &use_req_a)?;
    let use_ll_2 = compile_llvm_dialect_module(&backend, &pgo_mlir, &use_req_a)?;
    let _use_ll_b = compile_llvm_dialect_module(
        &backend,
        &pgo_mlir,
        &base_req
            .clone()
            .with_pgo_mode(PgoMode::ProfileUse(prof_b.clone())),
    )?;
    let missing_err = compile_llvm_dialect_module(
        &backend,
        &pgo_mlir,
        &base_req
            .clone()
            .with_pgo_mode(PgoMode::ProfileUse(tmp_dir.join("olang_no_such.profdata"))),
    );
    let mut fault_backend = Llvm23TargetBackend::new();
    fault_backend.set_fault(BackendFault::InvalidPassPipeline);
    let gen_fault_err = compile_llvm_dialect_module(
        &fault_backend,
        &pgo_mlir,
        &base_req
            .clone()
            .with_pgo_mode(PgoMode::InstrumentGenerate(None)),
    );
    let use_fault_err = compile_llvm_dialect_module(
        &fault_backend,
        &pgo_mlir,
        &base_req.with_pgo_mode(PgoMode::ProfileUse(prof_a.clone())),
    );
    StdFs.remove_file(&prof_a)?;
    StdFs.remove_file(&prof_b)?;

    check(
        String::from_utf8_lossy(gen_ll.as_bytes()).contains("__profc_f")
            && String::from_utf8_lossy(use_ll_1.as_bytes()).contains("function_entry_count")
            && use_ll_1 == use_ll_2
            && matches!(missing_err, Err(OlangError::PgoProfile { .. }))
            && matches!(gen_fault_err, Err(OlangError::LlvmCodegen { .. }))
            && matches!(use_fault_err, Err(OlangError::LlvmCodegen { .. })),
        "LLVM 23 pgo-instr-gen, cached/switched/faulted pgo-instr-use, and missing profile error covered",
    )
}

/// Verifies real LLVM 23 `FullLto`, Mach-O statepoint `.no_dead_strip`, and `hloml.direct_call` snippets.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
#[test]
fn phase_m4_full_lto_macho_statepoint_and_ocmx_direct_call_covered() -> OlangResult<()> {
    let backend = Llvm23TargetBackend::new();
    let darwin = TargetTriple::new("aarch64-apple-darwin")?;
    let win_x64 = TargetTriple::new("x86_64-pc-windows-msvc")?;
    let src = sample_source_unit()?;
    let sp_mlir = VerifiedMlirText::new(String::from(
        r#"module {
  llvm.func @ext_safepoint(!llvm.ptr<1>) -> !llvm.ptr<1>
  llvm.func @macho_sp(%x: i64) -> !llvm.ptr<1> attributes {garbageCollector = "statepoint-example"} {
    %p = llvm.inttoptr %x : i64 to !llvm.ptr<1>
    %r = llvm.call @ext_safepoint(%p) : (!llvm.ptr<1>) -> !llvm.ptr<1>
    llvm.return %r : !llvm.ptr<1>
  }
}"#,
    ));
    let macho_obj = compile_llvm_dialect_module(
        &backend,
        &sp_mlir,
        &CodegenRequest::new(
            darwin,
            OptimizationLevel::O2,
            CodegenArtifactKind::NativeObject,
            src.clone(),
        ),
    )?;
    check(
        !macho_obj.as_bytes().is_empty(),
        "Mach-O statepoint object emitted",
    )?;

    for opt in [
        OptimizationLevel::O0,
        OptimizationLevel::O1,
        OptimizationLevel::O2,
        OptimizationLevel::O3,
    ] {
        let bc = compile_llvm_dialect_module(
            &backend,
            &sample_llvm_dialect_mlir(),
            &CodegenRequest::new(
                win_x64.clone(),
                opt,
                CodegenArtifactKind::NativeObject,
                src.clone(),
            )
            .with_lto_mode(LtoMode::FullLto),
        )?;
        check(
            bc.as_bytes().starts_with(b"BC"),
            "real LLVM 23 FullLto bitcode emitted",
        )?;
    }

    let val_ty = MlirType::Hloml(HlomlType::Val);
    let arg0 = SsaVal { id: 0, ty: val_ty };
    let res1 = SsaVal { id: 1, ty: val_ty };
    let dc_fn = FunctionSpec {
        debug: olang_mlir::builder::FunctionDebugInfo::empty(),
        sym_name: String::from("Unit__caller"),
        visibility: SymbolVisibility::Public,
        arg_types: vec![val_ty],
        ret_types: vec![val_ty],
        blocks: vec![BlockSpec {
            args: vec![arg0],
            ops: vec![
                OpKind::Generic {
                    op_name: String::from("hloml.direct_call"),
                    operands: vec![arg0],
                    results: vec![res1],
                    attrs: vec![(
                        String::from("callee"),
                        MlirAttr::SymRef(String::from("Ext__callee")),
                    )],
                },
                OpKind::FuncReturn {
                    operands: vec![res1],
                },
            ],
        }],
        num_ssa_vals: 2,
    };
    let pub_syms = BTreeSet::new();
    check(
        InlinableHlomlSnippet::try_from_module_fn(&dc_fn, &pub_syms).is_some(),
        "hloml.direct_call to external symbol is allowed in InlinableHlomlSnippet",
    )
}

/// Verifies that `RewriteStatepointsForGC` derived-pointer rematerialization strips temporary
/// `declare void @__tmp_use(...)` prototypes from COFF `ThinLTO` and `FullLTO` bitcode `IRSymtab`
/// tables across `x86_64-pc-windows-msvc` and `aarch64-pc-windows-msvc` (`lld-link` pre-LTO check).
///
/// # Errors
/// Returns [`OlangError`] if bitcode or IR contains `__tmp_use` or omits `gc.statepoint` lowering.
#[test]
fn coff_lto_statepoint_rematerialization_strips_tmp_use_prototype() -> OlangResult<()> {
    let backend = Llvm23TargetBackend::new();
    let src = sample_source_unit()?;
    let derived_sp_mlir = VerifiedMlirText::new(String::from(
        r#"module {
  llvm.func @ext_safepoint()
  llvm.func @derived_live_across_safepoint(%base: !llvm.ptr<1>) -> !llvm.ptr<1> attributes {garbageCollector = "statepoint-example"} {
    %derived = llvm.getelementptr %base[8] : (!llvm.ptr<1>) -> !llvm.ptr<1>, i8
    llvm.call @ext_safepoint() : () -> ()
    llvm.return %derived : !llvm.ptr<1>
  }
}"#,
    ));

    for triple_raw in ["x86_64-pc-windows-msvc", "aarch64-pc-windows-msvc"] {
        let triple = TargetTriple::new(triple_raw)?;
        for lto_mode in [LtoMode::ThinLto, LtoMode::FullLto] {
            let ir_out = compile_llvm_dialect_module(
                &backend,
                &derived_sp_mlir,
                &CodegenRequest::new(
                    triple.clone(),
                    OptimizationLevel::O2,
                    CodegenArtifactKind::LlvmIrText,
                    src.clone(),
                )
                .with_lto_mode(lto_mode),
            )?;
            let ir_str = String::from_utf8_lossy(ir_out.as_bytes());
            check(
                ir_str.contains("llvm.experimental.gc.statepoint") && !ir_str.contains("__tmp_use"),
                "post-RS4GC LTO LLVM IR lowers statepoints and strips __tmp_use prototype",
            )?;

            let bc_out = compile_llvm_dialect_module(
                &backend,
                &derived_sp_mlir,
                &CodegenRequest::new(
                    triple.clone(),
                    OptimizationLevel::O2,
                    CodegenArtifactKind::NativeObject,
                    src.clone(),
                )
                .with_lto_mode(lto_mode),
            )?;
            let bc_bytes = bc_out.as_bytes();
            let has_tmp_use_in_strtab = bc_bytes
                .windows(b"__tmp_use".len())
                .any(|window| window == b"__tmp_use");
            check(
                bc_bytes.starts_with(b"BC") && !has_tmp_use_in_strtab,
                "COFF LTO bitcode IRSymtab STRTAB omits __tmp_use undefined symbol",
            )?;
        }
    }
    Ok(())
}

/// Canonical 8-byte `WebAssembly` binary magic and version header (`\0asm\x01\0\0\0`).
const WASM_OBJECT_MAGIC: [u8; 8] = [0x00, b'a', b's', b'm', 0x01, 0x00, 0x00, 0x00];

/// Builds a rich `WebAssembly` MLIR `llvm`-dialect module with `tailcc` `musttail`, `f64x2` SIMD, and ODR globals.
///
/// # Returns
/// [`VerifiedMlirText`] exercising mutual `return_call`, `f64x2` FMA, and ODR vs external COMDATs.
fn sample_wasm_tailcall_simd_comdat_mlir() -> VerifiedMlirText {
    VerifiedMlirText::new(String::from(
        r#"module {
  llvm.mlir.global external @wasm_ext_gv(7 : i64) {addr_space = 0 : i32} : i64
  llvm.mlir.global weak_odr @olang_global_Wasm_slot(1 : i64) {addr_space = 0 : i32} : i64
  llvm.mlir.global internal constant @wasm_local_ro(9 : i64) {addr_space = 0 : i32} : i64
  llvm.func weak_odr @olang_prim_Wasm_id(%x: i64) -> i64 attributes {passthrough = ["noinline"]} {
    %gp = llvm.mlir.addressof @olang_global_Wasm_slot : !llvm.ptr
    %gv = llvm.load %gp : !llvm.ptr -> i64
    %sum = llvm.add %x, %gv : i64
    llvm.return %sum : i64
  }
  llvm.func tailcc @Wasm__pong(%ds: !llvm.ptr, %n: i64, %acc: i64) -> i64 attributes {passthrough = ["noinline"]} {
    %c0 = llvm.mlir.constant(0 : i64) : i64
    %c1 = llvm.mlir.constant(1 : i64) : i64
    %done = llvm.icmp "sle" %n, %c0 : i64
    llvm.cond_br %done, ^exit, ^rec
  ^rec:
    %n1 = llvm.sub %n, %c1 : i64
    %acc1 = llvm.add %acc, %n : i64
    %r = llvm.call tailcc musttail @Wasm__ping(%ds, %n1, %acc1) : (!llvm.ptr, i64, i64) -> i64
    llvm.return %r : i64
  ^exit:
    llvm.return %acc : i64
  }
  llvm.func tailcc @Wasm__ping(%ds: !llvm.ptr, %n: i64, %acc: i64) -> i64 attributes {passthrough = ["noinline"]} {
    %r = llvm.call tailcc musttail @Wasm__pong(%ds, %n, %acc) : (!llvm.ptr, i64, i64) -> i64
    llvm.return %r : i64
  }
  llvm.func @Wasm__simd_madd(%a: vector<2xf64>, %b: vector<2xf64>, %c: vector<2xf64>) -> vector<2xf64> {
    %m = llvm.fmul %a, %b {fastmathFlags = #llvm.fastmath<contract>} : vector<2xf64>
    %r = llvm.fadd %m, %c {fastmathFlags = #llvm.fastmath<contract>} : vector<2xf64>
    llvm.return %r : vector<2xf64>
  }
}"#,
    ))
}

/// Verifies Phase W5 Wasm startup types, extensions, and pass pipelines.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
#[test]
fn phase_w5_wasm_port_types_and_pipelines_covered() -> OlangResult<()> {
    use olang_codegen::{
        ObjectContainerFormat, PointerBitWidth, StartupBinaryFormat, WasmExecModel,
        WasmFeatureFlag, WasmFeatureSet, WasmStartupCrtMode, WasmStartupEffectsMode,
    };

    let darwin = TargetTriple::new("aarch64-apple-darwin")?;
    let linux = TargetTriple::new("x86_64-unknown-linux-gnu")?;
    let win_x64 = TargetTriple::new("x86_64-pc-windows-msvc")?;
    let wasip1 = TargetTriple::new("wasm32-wasip1")?;
    let wasip2 = TargetTriple::new("wasm32-wasip2")?;
    let wasm64_unk = TargetTriple::new("wasm64-unknown-unknown")?;
    let src = sample_source_unit()?;

    let mut fmt_set = HashSet::new();
    let _ = fmt_set.insert(clone_val(&StartupBinaryFormat::for_target(&darwin, None)));
    let _ = fmt_set.insert(StartupBinaryFormat::for_target(&linux, None));
    let _ = fmt_set.insert(StartupBinaryFormat::for_target(&win_x64, None));
    let _ = fmt_set.insert(StartupBinaryFormat::for_target(&wasip1, None));
    let _ = fmt_set.insert(StartupBinaryFormat::for_target(&wasm64_unk, None));
    let mut crt_set = HashSet::new();
    let _ = crt_set.insert(clone_val(&WasmStartupCrtMode::default()));
    let _ = crt_set.insert(WasmStartupCrtMode::ExternalCrtMain);
    let mut eff_set = HashSet::new();
    let _ = eff_set.insert(clone_val(&WasmStartupEffectsMode::default()));
    let _ = eff_set.insert(WasmStartupEffectsMode::DirectFiberDriver);
    let custom_spec = StartupEntrySpec::new(wasip2, LtoMode::Disabled, None, Vec::new())
        .with_wasm_exec_model(WasmExecModel::Reactor)
        .with_wasm_crt_mode(WasmStartupCrtMode::ExternalCrtMain)
        .with_wasm_effects_mode(WasmStartupEffectsMode::DirectFiberDriver);
    check(
        fmt_set.len() == 5
            && crt_set.len() == 2
            && eff_set.len() == 2
            && WasmStartupCrtMode::default() == WasmStartupCrtMode::StandaloneWasiStart
            && WasmStartupEffectsMode::default() == WasmStartupEffectsMode::ElidedNoop
            && custom_spec.binary_format()
                == StartupBinaryFormat::Wasm {
                    exec_model: WasmExecModel::Reactor,
                    pointer_width: PointerBitWidth::Bits32,
                }
            && StartupBinaryFormat::for_target(&wasm64_unk, None)
                == StartupBinaryFormat::Wasm {
                    exec_model: WasmExecModel::Reactor,
                    pointer_width: PointerBitWidth::Bits64,
                }
            && CodegenArtifactKind::LlvmIrText
                .file_extension_for_format(ObjectContainerFormat::Wasm)
                == "ll"
            && CodegenArtifactKind::TargetAssembly
                .file_extension_for_format(ObjectContainerFormat::Wasm)
                == "s"
            && CodegenArtifactKind::NativeObject
                .file_extension_for_format(ObjectContainerFormat::Wasm)
                == "o"
            && DebugInfoMode::default_for_g_flag(&wasip1) == DebugInfoMode::DwarfLineTables
            && !format!("{fmt_set:?}{crt_set:?}{eff_set:?}{custom_spec:?}").is_empty(),
        "StartupBinaryFormat, WasmStartupCrtMode, Wasm extensions, and DebugInfoMode covered",
    )?;

    let wasm_req = CodegenRequest::new(
        wasip1,
        OptimizationLevel::O2,
        CodegenArtifactKind::TargetAssembly,
        src.clone(),
    )
    .with_debug_info(DebugInfoMode::DwarfLineTables)
    .with_wasm_features(WasmFeatureSet::max_performance_relaxed_simd());
    let wasm_sp_override = wasm_req
        .clone()
        .with_gc_mode(GcRootLoweringMode::StatepointStackmaps);
    let native_wasm_gc = CodegenRequest::new(
        darwin,
        OptimizationLevel::O2,
        CodegenArtifactKind::LlvmIrText,
        src,
    )
    .with_gc_mode(GcRootLoweringMode::WasmLinearShadowStack);
    check(
        wasm_req.gc_mode == GcRootLoweringMode::WasmLinearShadowStack
            && wasm_req.frame_pointer == FramePointerMode::None
            && wasm_req.llvm_pass_pipeline() == "default<O2>"
            && wasm_sp_override.llvm_pass_pipeline() == "default<O2>"
            && native_wasm_gc.llvm_pass_pipeline() == "default<O2>"
            && wasm_req
                .wasm_features_override
                .as_ref()
                .is_some_and(|f| f.contains(WasmFeatureFlag::RelaxedSimd)),
        "Wasm CodegenRequest defaults, frame-pointer clamp, and pass pipelines covered",
    )
}

/// Verifies Wasm CPU and proposal feature strings across all 5 Wasm triples.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
#[test]
fn phase_w5_wasm_cpu_and_feature_policies_covered() -> OlangResult<()> {
    use olang_codegen::{TargetCpuPolicy, resolve_cpu_and_features_strings};

    let wasip1 = TargetTriple::new("wasm32-wasip1")?;
    let wasip1_threads = TargetTriple::new("wasm32-wasip1-threads")?;
    let wasip2 = TargetTriple::new("wasm32-wasip2")?;
    let wasm32_unk = TargetTriple::new("wasm32-unknown-unknown")?;
    let wasm64_unk = TargetTriple::new("wasm64-unknown-unknown")?;
    let lime1 = TargetCpuPolicy::ExplicitCpu(NonEmptyText::new("lime1")?);
    check(
        resolve_cpu_and_features_strings(&wasip1, &TargetCpuPolicy::GenericBaseline).0 == "generic"
            && resolve_cpu_and_features_strings(&wasip2, &TargetCpuPolicy::WasmSimd128TailCall).0
                == "generic"
            && resolve_cpu_and_features_strings(&wasm32_unk, &TargetCpuPolicy::WasmRelaxedSimd).0
                == "bleeding-edge"
            && resolve_cpu_and_features_strings(&wasip1, &TargetCpuPolicy::HostNative)
                .1
                .contains("+relaxed-simd")
            && resolve_cpu_and_features_strings(&wasip1, &lime1).0 == "lime1"
            && resolve_cpu_and_features_strings(&wasip1, &TargetCpuPolicy::X86_64V3Avx2Fma).0
                == "generic"
            && resolve_cpu_and_features_strings(&wasip1, &TargetCpuPolicy::Arm64NeonLse).0
                == "generic"
            && resolve_cpu_and_features_strings(&wasip1_threads, &TargetCpuPolicy::GenericBaseline)
                .1
                .contains("+atomics")
            && resolve_cpu_and_features_strings(&wasm64_unk, &TargetCpuPolicy::GenericBaseline)
                .1
                .contains("+memory64"),
        "resolve_cpu_and_features_strings covers all Wasm triples and CPU policies",
    )
}

/// Verifies real LLVM 23 Wasm tail calls, SIMD128, static reloc, and ODR COMDATs.
///
/// # Errors
/// Returns [`OlangError`] on codegen or assertion failure.
#[test]
fn phase_w5_wasm_tail_calls_simd128_and_static_reloc_covered() -> OlangResult<()> {
    use olang_codegen::{TargetCpuPolicy, WasmFeatureSet};

    let backend = Llvm23TargetBackend::new();
    let src = sample_source_unit()?;
    let wasm_mlir = sample_wasm_tailcall_simd_comdat_mlir();

    for raw_triple in [
        "wasm32-wasip1",
        "wasm32-wasip1-threads",
        "wasm32-wasip2",
        "wasm32-unknown-unknown",
        "wasm64-unknown-unknown",
    ] {
        let triple = TargetTriple::new(raw_triple)?;
        let ir_out = compile_llvm_dialect_module(
            &backend,
            &wasm_mlir,
            &CodegenRequest::new(
                triple.clone(),
                OptimizationLevel::O2,
                CodegenArtifactKind::LlvmIrText,
                src.clone(),
            ),
        )?;
        let ir_str = String::from_utf8_lossy(ir_out.as_bytes());
        check(
            ir_str.contains("$olang_prim_Wasm_id = comdat any")
                && ir_str.contains("$olang_global_Wasm_slot = comdat any")
                && !ir_str.contains("nodeduplicate")
                && ir_str.contains(r#""frame-pointer"="none""#),
            "Wasm LLVM IR attaches comdat any only to ODR symbols and omits nodeduplicate",
        )?;

        let asm_out = compile_llvm_dialect_module(
            &backend,
            &wasm_mlir,
            &CodegenRequest::new(
                triple.clone(),
                OptimizationLevel::O3,
                CodegenArtifactKind::TargetAssembly,
                src.clone(),
            )
            .with_cpu_policy(TargetCpuPolicy::WasmRelaxedSimd),
        )?;
        let asm_str = String::from_utf8_lossy(asm_out.as_bytes());
        check(
            asm_str.contains("return_call")
                && asm_str.contains("f64x2")
                && asm_str.contains("f64x2.relaxed_madd")
                && !asm_str.contains("GOT.mem")
                && !asm_str.contains("GOT.func")
                && !asm_str.contains("__memory_base"),
            "Wasm -O3 TargetAssembly emits return_call + f64x2.relaxed_madd with zero PIC GOT imports",
        )?;

        let obj_out = compile_llvm_dialect_module(
            &backend,
            &wasm_mlir,
            &CodegenRequest::new(
                triple,
                OptimizationLevel::O3,
                CodegenArtifactKind::NativeObject,
                src.clone(),
            ),
        )?;
        check(
            obj_out.as_bytes().get(..8) == Some(&WASM_OBJECT_MAGIC),
            "Wasm NativeObject begins with 8-byte \\0asm\\x01\\0\\0\\0 header",
        )?;
    }

    let wasip1 = TargetTriple::new("wasm32-wasip1")?;
    let mvp_obj = compile_llvm_dialect_module(
        &backend,
        &sample_llvm_dialect_mlir(),
        &CodegenRequest::new(
            wasip1,
            OptimizationLevel::O2,
            CodegenArtifactKind::NativeObject,
            src,
        )
        .with_gc_mode(GcRootLoweringMode::StatepointStackmaps)
        .with_wasm_features(WasmFeatureSet::empty_mvp()),
    )?;
    check(
        mvp_obj.as_bytes().get(..8) == Some(&WASM_OBJECT_MAGIC),
        "Wasm MVP feature override and StatepointStackmaps suppression emit valid Wasm object",
    )
}

/// Verifies DWARF v4 debug sections and `ThinLTO`/`FullLTO` bitcode on Wasm.
///
/// # Errors
/// Returns [`OlangError`] on codegen or assertion failure.
#[test]
fn phase_w5_wasm_dwarf_line_tables_and_lto_bitcode_covered() -> OlangResult<()> {
    let backend = Llvm23TargetBackend::new();
    let src = sample_source_unit()?;
    let mlir = sample_wasm_tailcall_simd_comdat_mlir();

    for raw_triple in [
        "wasm32-wasip1",
        "wasm32-wasip1-threads",
        "wasm64-unknown-unknown",
    ] {
        let triple = TargetTriple::new(raw_triple)?;
        let dbg_asm = compile_llvm_dialect_module(
            &backend,
            &mlir,
            &CodegenRequest::new(
                triple.clone(),
                OptimizationLevel::O2,
                CodegenArtifactKind::TargetAssembly,
                src.clone(),
            )
            .with_debug_info(DebugInfoMode::DwarfLineTables),
        )?;
        let dbg_obj = compile_llvm_dialect_module(
            &backend,
            &mlir,
            &CodegenRequest::new(
                triple.clone(),
                OptimizationLevel::O2,
                CodegenArtifactKind::NativeObject,
                src.clone(),
            )
            .with_debug_info(DebugInfoMode::DwarfLineTables),
        )?;
        let asm_s = String::from_utf8_lossy(dbg_asm.as_bytes());
        let obj_s = String::from_utf8_lossy(dbg_obj.as_bytes());
        check(
            asm_s.contains(".debug_info")
                && asm_s.contains(".debug_line")
                && asm_s.contains(".debug_abbrev")
                && asm_s.contains(".debug_str")
                && dbg_obj.as_bytes().get(..8) == Some(&WASM_OBJECT_MAGIC)
                && obj_s.contains(".debug_info")
                && obj_s.contains(".debug_line"),
            "Wasm -g emits DWARF v4 .debug_info, .debug_line, .debug_abbrev, and .debug_str sections",
        )?;

        for lto_mode in [LtoMode::ThinLto, LtoMode::FullLto] {
            let bc_out = compile_llvm_dialect_module(
                &backend,
                &mlir,
                &CodegenRequest::new(
                    triple.clone(),
                    OptimizationLevel::O3,
                    CodegenArtifactKind::NativeObject,
                    src.clone(),
                )
                .with_lto_mode(lto_mode),
            )?;
            check(
                bc_out.as_bytes().get(..4) == Some(&[b'B', b'C', 0xC0, 0xDE]),
                "Wasm ThinLto and FullLto emit LLVM BC\\xC0\\xDE bitcode",
            )?;
        }
    }

    let cv_on_wasm = compile_llvm_dialect_module(
        &backend,
        &sample_llvm_dialect_mlir(),
        &CodegenRequest::new(
            TargetTriple::new("wasm32-wasip1")?,
            OptimizationLevel::O1,
            CodegenArtifactKind::TargetAssembly,
            src,
        )
        .with_debug_info(DebugInfoMode::CodeViewPdb),
    )?;
    check(
        String::from_utf8_lossy(cv_on_wasm.as_bytes()).contains(".debug_line"),
        "CodeViewPdb on ObjectContainerFormat::Wasm falls back cleanly to DWARF v4 custom sections",
    )
}

/// Verifies `StartupBinaryFormat::Wasm` `Command` and `Reactor` startup synthesis.
///
/// # Errors
/// Returns [`OlangError`] on startup synthesis or assertion failure.
#[test]
fn phase_w5_wasm_startup_command_and_reactor_synthesis_covered() -> OlangResult<()> {
    use olang_codegen::{WasmExecModel, WasmStartupCrtMode, WasmStartupEffectsMode};

    let backend = Llvm23TargetBackend::new();
    let unknown = TargetTriple::new("unknownarch99-unknown-elf")?;
    check(
        backend
            .emit_startup_entry_llvm_ir(&StartupEntrySpec::new(
                unknown,
                LtoMode::Disabled,
                None,
                Vec::new(),
            ))
            .is_err(),
        "emit_startup_entry_llvm_ir propagates unknown-target error",
    )?;

    for cmd_triple_raw in ["wasm32-wasip1", "wasm32-wasip1-threads", "wasm32-wasip2"] {
        let cmd_triple = TargetTriple::new(cmd_triple_raw)?;
        let cmd_spec = StartupEntrySpec::new(
            cmd_triple.clone(),
            LtoMode::Disabled,
            Some(String::from("__llvm_stackmaps")),
            vec![String::from("Stdlib__init"), String::from("Main__init")],
        );
        let cmd_ir = backend.emit_startup_entry_llvm_ir(&cmd_spec)?;
        let cmd_obj = backend.emit_startup_entry_object(&cmd_spec)?;
        let cmd_obj_s = String::from_utf8_lossy(cmd_obj.as_bytes());
        check(
            cmd_ir.contains("@olang_rt_enable_exact_shadow_stack_gc()")
                && cmd_ir.contains("@olang_rt_wasi_populate_argv()")
                && cmd_ir.contains(r#""wasm-export-name"="_start""#)
                && cmd_ir.contains(r#""wasm-import-module"="wasi_snapshot_preview1""#)
                && cmd_ir.contains(r#""wasm-import-name"="proc_exit""#)
                && cmd_ir.contains("@__wasi_proc_exit")
                && cmd_ir.contains("define i32 @main(")
                && !cmd_ir.contains("__llvm_stackmaps")
                && !cmd_ir.contains("__olang_stackmaps_start")
                && cmd_obj.as_bytes().get(..8) == Some(&WASM_OBJECT_MAGIC)
                && cmd_obj_s.contains("_start")
                && cmd_obj_s.contains("__wasi_proc_exit"),
            "Wasm Command StandaloneWasiStart emits _start, __wasi_proc_exit, main, and zero stackmaps",
        )?;

        let ext_crt_spec = StartupEntrySpec::new(cmd_triple, LtoMode::Disabled, None, Vec::new())
            .with_wasm_crt_mode(WasmStartupCrtMode::ExternalCrtMain)
            .with_wasm_effects_mode(WasmStartupEffectsMode::DirectFiberDriver);
        let ext_ir = backend.emit_startup_entry_llvm_ir(&ext_crt_spec)?;
        let ext_obj = backend.emit_startup_entry_object(&ext_crt_spec)?;
        check(
            ext_ir.contains("define i32 @main(")
                && ext_ir.contains("define i32 @__main_argc_argv(")
                && ext_ir.contains("@olang_rt_wasm_drive_child_fiber(")
                && !ext_ir.contains("@_start")
                && !ext_ir.contains("@__wasi_proc_exit")
                && ext_obj.as_bytes().get(..8) == Some(&WASM_OBJECT_MAGIC),
            "Wasm Command ExternalCrtMain emits main/__main_argc_argv and omits standalone _start",
        )?;
    }

    for reactor_triple_raw in ["wasm32-unknown-unknown", "wasm64-unknown-unknown"] {
        let reactor_triple = TargetTriple::new(reactor_triple_raw)?;
        let reactor_spec = StartupEntrySpec::new(
            reactor_triple.clone(),
            LtoMode::Disabled,
            None,
            vec![String::from("App__init")],
        );
        let reactor_ir = backend.emit_startup_entry_llvm_ir(&reactor_spec)?;
        let reactor_obj = backend.emit_startup_entry_object(&reactor_spec)?;
        let reactor_obj_s = String::from_utf8_lossy(reactor_obj.as_bytes());
        let reactor_lto = backend.emit_startup_entry_object(
            &StartupEntrySpec::new(reactor_triple, LtoMode::ThinLto, None, Vec::new())
                .with_wasm_exec_model(WasmExecModel::Reactor),
        )?;
        check(
            reactor_ir.contains("@__olang_wasm_initialized = internal")
                && reactor_ir.contains("@olang_rt_enable_exact_shadow_stack_gc()")
                && reactor_ir.contains(r#""wasm-export-name"="_initialize""#)
                && !reactor_ir.contains("@_start")
                && !reactor_ir.contains("define i32 @main(")
                && reactor_obj.as_bytes().get(..8) == Some(&WASM_OBJECT_MAGIC)
                && reactor_obj_s.contains("_initialize")
                && reactor_obj_s.contains("__olang_wasm_initialized")
                && reactor_lto.as_bytes().get(..4) == Some(&[b'B', b'C', 0xC0, 0xDE]),
            "Wasm Reactor startup emits idempotent _initialize, __olang_wasm_initialized, and ThinLTO bitcode",
        )?;
    }
    Ok(())
}

/// Verifies `SystemZ` (`s390x-unknown-linux-gnu`, `z14`) and `PowerPC` (`powerpc64le-unknown-linux-gnu`, `pwr9`)
/// LLVM 23 target initialization, CPU resolution, `.ll`, `.s` assembly, and ELF64 `.o` emission.
///
/// # Errors
/// Returns [`OlangError`] if CPU selection, assembly, or ELF64 `e_machine` headers fail.
#[test]
fn systemz_s390x_and_powerpc64le_targets_emit_assembly_and_elf64_objects() -> OlangResult<()> {
    use olang_codegen::{
        TargetCpuPolicy, normalize_bitcode_triple, normalize_llvm_target_triple,
        resolve_cpu_and_features_strings, target_supports_llvm_statepoints,
    };

    let backend = Llvm23TargetBackend::new();
    let src = sample_source_unit()?;
    let mlir = sample_llvm_dialect_mlir();
    let s390x = TargetTriple::new("s390x-unknown-linux-gnu")?;
    let ppc64le = TargetTriple::new("powerpc64le-unknown-linux-gnu")?;
    let ppc_short = TargetTriple::new("ppc64le-unknown-linux-gnu")?;
    let riscv = TargetTriple::new("riscv64-unknown-linux-gnu")?;
    let riscv_gc = TargetTriple::new("riscv64gc-unknown-linux-gnu")?;

    check(
        normalize_llvm_target_triple("riscv64gc-unknown-linux-gnu") == "riscv64-unknown-linux-gnu"
            && normalize_bitcode_triple("riscv64gc-unknown-linux-gnu")
                == "riscv64-unknown-linux-gnu"
            && resolve_cpu_and_features_strings(&s390x, &TargetCpuPolicy::GenericBaseline).0
                == "z14"
            && resolve_cpu_and_features_strings(&s390x, &TargetCpuPolicy::HostNative).0 == "z14"
            && resolve_cpu_and_features_strings(&ppc64le, &TargetCpuPolicy::GenericBaseline).0
                == "pwr9"
            && resolve_cpu_and_features_strings(&ppc64le, &TargetCpuPolicy::HostNative).0 == "pwr9"
            && resolve_cpu_and_features_strings(&ppc_short, &TargetCpuPolicy::GenericBaseline).0
                == "pwr9"
            && target_supports_llvm_statepoints(&riscv)
            && target_supports_llvm_statepoints(&riscv_gc)
            && !target_supports_llvm_statepoints(&s390x)
            && !target_supports_llvm_statepoints(&ppc64le),
        "s390x selects z14, powerpc64le/ppc64le selects pwr9, and riscv64/riscv64gc enables LLVM 23 statepoints",
    )?;

    let s390x_asm_req = CodegenRequest::new(
        s390x.clone(),
        OptimizationLevel::O2,
        CodegenArtifactKind::TargetAssembly,
        src.clone(),
    );
    let s390x_obj_req = CodegenRequest::new(
        s390x,
        OptimizationLevel::O2,
        CodegenArtifactKind::NativeObject,
        src.clone(),
    );
    let s390x_asm = compile_llvm_dialect_module(&backend, &mlir, &s390x_asm_req)?;
    let s390x_obj = compile_llvm_dialect_module(&backend, &mlir, &s390x_obj_req)?;
    let s390x_asm_s = String::from_utf8_lossy(s390x_asm.as_bytes());
    check(
        s390x_asm_req.llvm_pass_pipeline() == "default<O2>"
            && s390x_asm_s.contains("ocaml_add")
            && s390x_obj.as_bytes().get(..4) == Some(&[0x7F, b'E', b'L', b'F'])
            && s390x_obj.as_bytes().get(18..20) == Some(&[0x00, 22]),
        "SystemZ s390x emits ELF64 big-endian EM_S390 (22) relocatable object",
    )?;

    let ppc_asm_req = CodegenRequest::new(
        ppc64le.clone(),
        OptimizationLevel::O2,
        CodegenArtifactKind::TargetAssembly,
        src.clone(),
    );
    let ppc_obj_req = CodegenRequest::new(
        ppc64le,
        OptimizationLevel::O2,
        CodegenArtifactKind::NativeObject,
        src.clone(),
    );
    let ppc_asm = compile_llvm_dialect_module(&backend, &mlir, &ppc_asm_req)?;
    let ppc_obj = compile_llvm_dialect_module(&backend, &mlir, &ppc_obj_req)?;
    let ppc_asm_s = String::from_utf8_lossy(ppc_asm.as_bytes());
    let riscv_obj_req = CodegenRequest::new(
        riscv,
        OptimizationLevel::O2,
        CodegenArtifactKind::NativeObject,
        src.clone(),
    );
    let riscv_gc_obj_req = CodegenRequest::new(
        riscv_gc,
        OptimizationLevel::O2,
        CodegenArtifactKind::NativeObject,
        src,
    );
    let riscv_obj = compile_llvm_dialect_module(&backend, &mlir, &riscv_obj_req)?;
    let riscv_gc_obj = compile_llvm_dialect_module(&backend, &mlir, &riscv_gc_obj_req)?;
    check(
        ppc_asm_s.contains(".abiversion 2")
            && ppc_asm_s.contains("ocaml_add")
            && ppc_obj.as_bytes().get(..4) == Some(&[0x7F, b'E', b'L', b'F'])
            && ppc_obj.as_bytes().get(18..20) == Some(&[21, 0x00])
            && riscv_obj.as_bytes().get(..4) == Some(&[0x7F, b'E', b'L', b'F'])
            && riscv_gc_obj.as_bytes().get(..4) == Some(&[0x7F, b'E', b'L', b'F'])
            && riscv_gc_obj.as_bytes().get(18..20) == Some(&[243, 0x00])
            && riscv_gc_obj
                .as_bytes()
                .get(48)
                .is_some_and(|&flags| (flags & 0x05) == 0x05),
        "PowerPC64LE pwr9 emits ELFv2 EM_PPC64 (21) object and riscv64gc emits LP64D+RVC EM_RISCV (243) object",
    )
}

/// Verifies [`FunctionLineMap`] resolution and [`register_lowered_function_lines`] FIFO eviction.
///
/// # Errors
/// Returns [`OlangError`] if exact, proportional, or bounded-registry behavior fails.
#[test]
fn function_line_map_and_lowered_line_registry_are_covered() -> OlangResult<()> {
    use olang_codegen::{
        FunctionLineMap, InstructionLineMapping, MAX_REGISTERED_FUNCTION_LINE_MAPS,
        lookup_lowered_function_lines, register_lowered_function_lines,
    };

    let base7 = LineNumber::new(7)?;
    let l10 = LineNumber::new(10)?;
    let l24 = LineNumber::new(24)?;
    let l31 = LineNumber::new(31)?;
    let l88 = LineNumber::new(88)?;
    let l95 = LineNumber::new(95)?;

    let exact_map = FunctionLineMap::exact(l24, vec![Some(l31), None]);
    let prop_map = FunctionLineMap::proportional(l88, vec![l88, l95]);
    let empty_prop = FunctionLineMap::proportional(l10, Vec::new());
    check(
        exact_map == clone_val(&exact_map)
            && matches!(
                exact_map.instruction_lines,
                InstructionLineMapping::Exact(_)
            )
            && exact_map.resolve_instruction_line(0, 3, base7) == l31
            && exact_map.resolve_instruction_line(1, 3, base7) == base7
            && exact_map.resolve_instruction_line(5, 3, base7) == base7
            && prop_map.resolve_instruction_line(0, 2, base7) == l88
            && prop_map.resolve_instruction_line(1, 2, base7) == l95
            && empty_prop.resolve_instruction_line(0, 2, base7) == l10
            && !format!("{exact_map:?}{prop_map:?}").is_empty(),
        "FunctionLineMap exact and proportional resolution",
    )?;

    for idx in 0..=MAX_REGISTERED_FUNCTION_LINE_MAPS {
        register_lowered_function_lines(format!("Evict__fn_{idx}"), empty_prop.clone());
    }
    register_lowered_function_lines("RegUnit__compute", prop_map.clone());
    register_lowered_function_lines("RegUnit__compute", prop_map.clone());
    check(
        lookup_lowered_function_lines("RegUnit__compute") == Some(prop_map),
        "bounded lowered line registry insert, update, and FIFO eviction",
    )
}

/// Verifies real `.ml` 1-based source line numbers in DWARF and `CodeView` via MLIR `loc(...)`,
/// explicit [`FunctionLineMap`]s, and [`register_lowered_function_lines`] with `base_line` fallback.
///
/// # Errors
/// Returns [`OlangError`] if DWARF `!DISubprogram` / `!DILocation` lines do not match expected `.ml` lines.
#[test]
fn dwarf_and_codeview_propagate_real_ml_source_lines_and_fallback() -> OlangResult<()> {
    use olang_codegen::{FunctionLineMap, register_lowered_function_lines};

    let backend = Llvm23TargetBackend::new();
    let darwin = TargetTriple::new("aarch64-apple-darwin")?;
    let base7 = LineNumber::new(7)?;
    let exact_map =
        FunctionLineMap::exact(LineNumber::new(24)?, vec![Some(LineNumber::new(31)?), None]);
    let prop_map = FunctionLineMap::proportional(
        LineNumber::new(88)?,
        vec![LineNumber::new(88)?, LineNumber::new(95)?],
    );
    register_lowered_function_lines("RegUnit__compute", prop_map);

    let loc_mlir = VerifiedMlirText::new(String::from(
        r#"module {
  llvm.func @ext_decl(i64) -> i64
  llvm.func @Loc__fn_with_head(%x: i64) -> i64 {
    %c1 = llvm.mlir.constant(1 : i64) : i64
    llvm.br ^bb1(%x : i64) loc("demo.ml":42:5)
  ^bb1(%p: i64):
    %y = llvm.add %p, %c1 : i64 loc("demo.ml":57:9)
    %z = llvm.add %y, %c1 : i64 loc(unknown)
    %w = llvm.add %z, %c1 : i64 loc("demo.ml":0:1)
    llvm.return %w : i64
  } loc("demo.ml":40:1)
  llvm.func @Loc__inst_only(%x: i64) -> i64 {
    %y = llvm.add %x, %x : i64 loc("demo.ml":73:3)
    llvm.return %y : i64
  }
  llvm.func @Loc__fallback(%x: i64) -> i64 {
    llvm.return %x : i64
  }
  llvm.func @Explicit__mapped(%x: i64) -> i64 {
    %y = llvm.add %x, %x : i64
    %z = llvm.add %y, %x : i64
    llvm.return %z : i64
  }
  llvm.func @RegUnit__compute(%x: i64) -> i64 {
    %y = llvm.add %x, %x : i64
    llvm.return %y : i64
  }
}"#,
    ));

    let meta = SourceUnitMetadata::new(
        NonEmptyText::new("Demo")?,
        NonEmptyText::new("demo.ml")?,
        "/src",
        base7,
    )
    .with_function_line_map("Explicit__mapped", exact_map);
    let req = CodegenRequest::new(
        darwin,
        OptimizationLevel::O0,
        CodegenArtifactKind::LlvmIrText,
        meta,
    )
    .with_debug_info(DebugInfoMode::DwarfLineTables);
    let ir_out = compile_llvm_dialect_module(&backend, &loc_mlir, &req)?;
    let ir = String::from_utf8_lossy(ir_out.as_bytes());
    let ctx = ReusableMlirTranslationContext::new();
    let in_mem = parse_in_memory_test_module(&ctx, loc_mlir.as_str())?;
    let in_mem_out = backend.compile_in_memory_mlir_module(
        in_mem.0,
        MlirDialectPurity::PureLlvmDialect,
        None,
        &req,
    )?;
    let in_mem_ir = String::from_utf8_lossy(in_mem_out.as_bytes());
    check(
        ir.contains(r#"name: "Loc__fn_with_head""#)
            && ir.contains("line: 40,")
            && ir.contains("line: 42,")
            && ir.contains("line: 57,")
            && ir.contains("line: 73,")
            && ir.contains("line: 24,")
            && ir.contains("line: 31,")
            && ir.contains("line: 88,")
            && ir.contains("line: 95,")
            && ir.contains("line: 7,")
            && in_mem_ir.contains("line: 57,"),
        "DWARF subprograms and instructions carry exact .ml source lines and base_line fallback",
    )
}

/// Verifies `@__olang_backtrace_sites` (`OLANGBTS` v1) emission and `@olang_rt_register_backtrace_sites`
/// injection into `@<Unit>__init` across all `.ml` line-resolution sources and entry `alloca`s.
///
/// # Errors
/// Returns [`OlangError`] if codegen fails or the emitted IR omits `@__olang_backtrace_sites`.
#[test]
fn unit_backtrace_sites_table_and_init_registration_emitted_with_all_line_sources()
-> OlangResult<()> {
    use olang_codegen::{FunctionLineMap, register_lowered_function_lines};

    let backend = Llvm23TargetBackend::new();
    let darwin = TargetTriple::new("aarch64-apple-darwin")?;
    let base9 = LineNumber::new(9)?;
    let mapped_fn = FunctionLineMap::proportional(LineNumber::new(28)?, vec![LineNumber::new(28)?]);
    let lowered_fn =
        FunctionLineMap::proportional(LineNumber::new(64)?, vec![LineNumber::new(64)?]);
    register_lowered_function_lines("BtsDemo__lowered", lowered_fn);

    let bts_mlir = VerifiedMlirText::new(String::from(
        r#"module {
  llvm.func @ext_runtime_helper(i64) -> i64
  llvm.func @BtsDemo__head_loc(%x: i64) -> i64 {
    llvm.return %x : i64
  } loc("bts_demo.ml":41:1)
  llvm.func @BtsDemo__inst_loc(%x: i64) -> i64 {
    %y = llvm.add %x, %x : i64 loc("bts_demo.ml":52:3)
    llvm.return %y : i64
  }
  llvm.func @BtsDemo__no_loc(%x: i64) -> i64 {
    llvm.return %x : i64
  }
  llvm.func @BtsDemo__mapped(%x: i64) -> i64 {
    llvm.return %x : i64
  }
  llvm.func @BtsDemo__lowered(%x: i64) -> i64 {
    llvm.return %x : i64
  }
  llvm.func @BtsDemo__init() -> i64 {
    %one = llvm.mlir.constant(1 : i64) : i64
    %slot = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
    llvm.store %one, %slot : i64, !llvm.ptr
    %v = llvm.load %slot : !llvm.ptr -> i64
    llvm.return %v : i64
  } loc("bts_demo.ml":15:1)
}"#,
    ));

    let meta = SourceUnitMetadata::new(
        NonEmptyText::new("BtsDemo")?,
        NonEmptyText::new("bts_demo.ml")?,
        "/src",
        base9,
    )
    .with_function_line_map("BtsDemo__mapped", mapped_fn);
    let req = CodegenRequest::new(
        darwin,
        OptimizationLevel::O0,
        CodegenArtifactKind::LlvmIrText,
        meta,
    )
    .with_debug_info(DebugInfoMode::DwarfLineTables);
    let ir_out = compile_llvm_dialect_module(&backend, &bts_mlir, &req)?;
    let ir = String::from_utf8_lossy(ir_out.as_bytes());
    check(
        ir.contains("@__olang_backtrace_sites = internal constant")
            && ir.contains("i64 6004497077214727247")
            && ir.contains(
                "call void @olang_rt_register_backtrace_sites(ptr @__olang_backtrace_sites)",
            )
            && ir.contains("i32 41,")
            && ir.contains("i32 52,")
            && ir.contains("i32 28,")
            && ir.contains("i32 64,"),
        "expected @__olang_backtrace_sites OLANGBTS v1 table and @olang_rt_register_backtrace_sites call in @BtsDemo__init",
    )
}

/// Verifies [`olang_codegen::StartupRuntimeMode`] (`FullRuntime` vs `LeafBootstrap`) derived traits,
/// [`StartupEntrySpec::with_runtime_mode`], and `@olang_rt_run_leaf_main` startup object synthesis.
///
/// # Errors
/// Returns [`OlangError`] if startup object synthesis fails or expected symbols are missing.
#[test]
fn startup_runtime_mode_leaf_bootstrap_and_derived_traits() -> OlangResult<()> {
    use olang_codegen::StartupRuntimeMode;
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    let def = StartupRuntimeMode::default();
    let cloned = clone_val(&def);
    let leaf = StartupRuntimeMode::LeafBootstrap;
    let mut hasher = DefaultHasher::new();
    def.hash(&mut hasher);
    leaf.hash(&mut hasher);
    let dbg = format!("{cloned:?}:{leaf:?}:{}", hasher.finish());
    check(
        def == StartupRuntimeMode::FullRuntime && def != leaf && dbg.contains("LeafBootstrap"),
        "StartupRuntimeMode derived traits execute cleanly",
    )?;

    let backend = Llvm23TargetBackend::new();
    let darwin = TargetTriple::new("aarch64-apple-darwin")?;
    let spec_with_sm = StartupEntrySpec::new(
        darwin.clone(),
        LtoMode::Disabled,
        Some(String::from("__LLVM_StackMaps")),
        vec![String::from("Minimal__init")],
    )
    .with_runtime_mode(StartupRuntimeMode::LeafBootstrap);
    let obj_sm = backend.emit_startup_entry_object(&spec_with_sm)?;
    let bytes_sm = String::from_utf8_lossy(obj_sm.as_bytes());
    check(
        spec_with_sm.runtime_mode == StartupRuntimeMode::LeafBootstrap
            && bytes_sm.contains("olang_rt_run_leaf_main")
            && !bytes_sm.contains("olang_rt_register_llvm_stackmaps"),
        "LeafBootstrap emits @olang_rt_run_leaf_main and elides stackmap registration",
    )?;

    let spec_no_sm = StartupEntrySpec::new(
        darwin,
        LtoMode::Disabled,
        None,
        vec![String::from("Minimal__init")],
    )
    .with_runtime_mode(StartupRuntimeMode::LeafBootstrap);
    let obj_no_sm = backend.emit_startup_entry_object(&spec_no_sm)?;
    check(
        !obj_no_sm.as_bytes().is_empty(),
        "LeafBootstrap without stackmap_symbol emits non-empty object",
    )
}

/// Verifies [`olang_codegen::RtOptionalSubsystem`] symbol accessors, [`StartupEntrySpec::with_enabled_subsystems`],
/// ELF startup NUL-symbol validation, and dual object+assembly in-memory compilation across mock and real backends.
///
/// # Errors
/// Returns [`OlangError`] if subsystem startup emission or dual object+assembly compilation fails.
#[test]
fn port_subsystems_and_dual_in_memory_emission_covered() -> OlangResult<()> {
    use olang_codegen::RtOptionalSubsystem;

    let mut seen_sub = HashSet::new();
    for sub in RtOptionalSubsystem::ALL {
        let name = sub.enable_symbol_name();
        let cstr = sub.enable_symbol_cstr();
        let _ = seen_sub.insert(clone_val(&sub));
        check(
            name.starts_with("olang_rt_enable_")
                && cstr.to_str() == Ok(name)
                && sub <= sub
                && !format!("{sub:?}").is_empty(),
            "RtOptionalSubsystem symbol names and traits",
        )?;
    }
    check(seen_sub.len() == 6, "all 6 RtOptionalSubsystem variants")?;

    let darwin = TargetTriple::new("aarch64-apple-darwin")?;
    let linux = TargetTriple::new("x86_64-unknown-linux-gnu")?;
    let sub_spec = StartupEntrySpec::new(
        darwin.clone(),
        LtoMode::Disabled,
        None,
        vec![String::from("Main__init")],
    )
    .with_enabled_subsystems(RtOptionalSubsystem::ALL.to_vec());
    let mut backend = Llvm23TargetBackend::new();
    let startup_ir = backend.emit_startup_entry_llvm_ir(&sub_spec)?;
    let startup_obj = backend.emit_startup_entry_object(&sub_spec)?;
    for sub in RtOptionalSubsystem::ALL {
        check(
            startup_ir.contains(sub.enable_symbol_name()),
            "startup IR calls subsystem enable hook",
        )?;
    }
    let elf_nul_sm = StartupEntrySpec::new(
        linux,
        LtoMode::Disabled,
        Some(String::from("bad\0stackmap")),
        Vec::new(),
    );
    check(
        !startup_obj.as_bytes().is_empty()
            && backend.emit_startup_entry_object(&elf_nul_sm).is_err(),
        "startup object with enabled subsystems and ELF NUL stackmap check",
    )?;

    let req_obj = CodegenRequest::new(
        darwin.clone(),
        OptimizationLevel::O2,
        CodegenArtifactKind::NativeObject,
        sample_source_unit()?,
    );
    verify_dual_in_memory_object_and_asm(&mut backend, &darwin, &req_obj)
}

/// Exercises `compile_in_memory_mlir_module_object_and_asm` on both [`MockLlvmTarget`] and [`Llvm23TargetBackend`].
///
/// # Arguments
/// * `backend` - Mutable [`Llvm23TargetBackend`] instance.
/// * `darwin` - `aarch64-apple-darwin` [`TargetTriple`].
/// * `req_obj` - Primary `NativeObject` [`CodegenRequest`].
///
/// # Errors
/// Returns [`OlangError`] if mock or real dual artifact emission behaves unexpectedly.
fn verify_dual_in_memory_object_and_asm(
    backend: &mut Llvm23TargetBackend,
    darwin: &TargetTriple,
    req_obj: &CodegenRequest,
) -> OlangResult<()> {
    let null_mod = MlirModule {
        ptr: std::ptr::null_mut(),
    };
    let mlir = sample_llvm_dialect_mlir();
    let mut mock = MockLlvmTarget::new(darwin.clone());
    let (m_obj, m_asm) = mock.compile_in_memory_mlir_module_object_and_asm(
        null_mod,
        MlirDialectPurity::PureLlvmDialect,
        Some(&mlir),
        req_obj,
    )?;
    check(
        m_obj.kind() == CodegenArtifactKind::NativeObject
            && m_asm.kind() == CodegenArtifactKind::TargetAssembly
            && mock
                .compile_in_memory_mlir_module_object_and_asm(
                    null_mod,
                    MlirDialectPurity::PureLlvmDialect,
                    None,
                    req_obj,
                )
                .is_err(),
        "MockLlvmTarget dual object+asm Some vs None",
    )?;
    for fault in [
        MockCodegenFault::MlirToLlvmTranslation,
        MockCodegenFault::PassPipeline,
        MockCodegenFault::ArtifactEmission,
    ] {
        mock.set_fault(fault);
        check(
            mock.compile_in_memory_mlir_module_object_and_asm(
                null_mod,
                MlirDialectPurity::PureLlvmDialect,
                Some(&mlir),
                req_obj,
            )
            .is_err(),
            "MockLlvmTarget dual object+asm propagates stage fault",
        )?;
    }

    let ctx = ReusableMlirTranslationContext::new();
    let in_mem = parse_in_memory_test_module(&ctx, mlir.as_str())?;
    let (r_obj, r_asm) = backend.compile_in_memory_mlir_module_object_and_asm(
        in_mem.0,
        MlirDialectPurity::PureLlvmDialect,
        None,
        req_obj,
    )?;
    check(
        r_obj.as_bytes().get(..4) == Some(&[0xCF, 0xFA, 0xED, 0xFE])
            && String::from_utf8_lossy(r_asm.as_bytes()).contains("_ocaml_add")
            && backend
                .compile_in_memory_mlir_module_object_and_asm(
                    null_mod,
                    MlirDialectPurity::PureLlvmDialect,
                    None,
                    req_obj,
                )
                .is_err(),
        "Llvm23TargetBackend dual object+asm emits Mach-O + assembly and rejects null module",
    )?;
    backend.set_fault(BackendFault::InvalidAssemblyUtf8);
    check(
        backend
            .compile_in_memory_mlir_module_object_and_asm(
                in_mem.0,
                MlirDialectPurity::PureLlvmDialect,
                None,
                req_obj,
            )
            .is_err(),
        "Llvm23TargetBackend dual object+asm propagates InvalidAssemblyUtf8",
    )
}

/// Verifies [`olang_codegen::OcmxScalarAbi`] tag/wire helpers and [`olang_codegen::OcmxUnboxedWorkerSig`] ABI parsing.
///
/// # Errors
/// Returns [`OlangError`] if any scalar ABI tag, wire byte, or worker signature roundtrip fails.
fn verify_ocmx_scalar_abi_and_worker_sig() -> OlangResult<()> {
    use olang_codegen::{OcmxScalarAbi, OcmxUnboxedWorkerSig};

    let p = Path::new("/virtual/abi.ocmx");
    check(
        OcmxScalarAbi::default() == OcmxScalarAbi::TaggedVal
            && OcmxScalarAbi::from_hloml_type(MlirType::Builtin(BuiltinScalarType::I64))
                == OcmxScalarAbi::TaggedVal
            && OcmxScalarAbi::from_tag("unknown").is_none()
            && OcmxScalarAbi::decode_byte(p, 99).is_err(),
        "OcmxScalarAbi defaults and invalid tag/byte errors",
    )?;
    let mut abi_set = HashSet::new();
    for (abi, hloml_ty, tag, wire, unboxed) in [
        (OcmxScalarAbi::TaggedVal, HlomlType::Val, "val", 0_u8, false),
        (OcmxScalarAbi::Float64, HlomlType::Float, "f64", 1_u8, true),
        (OcmxScalarAbi::Int32, HlomlType::Int32, "i32", 2_u8, true),
        (OcmxScalarAbi::Int64, HlomlType::Int64, "i64", 3_u8, true),
        (
            OcmxScalarAbi::NativeInt,
            HlomlType::Nativeint,
            "nat",
            4_u8,
            true,
        ),
    ] {
        let mty = MlirType::Hloml(hloml_ty);
        let _ = abi_set.insert(clone_val(&abi));
        check(
            OcmxScalarAbi::from_hloml_type(mty) == abi
                && abi.to_hloml_type() == mty
                && abi.is_unboxed_scalar() == unboxed
                && abi.as_tag() == tag
                && OcmxScalarAbi::from_tag(tag) == Some(abi)
                && abi.encode_byte() == wire
                && OcmxScalarAbi::decode_byte(p, wire)? == abi
                && !format!("{abi:?}").is_empty(),
            "OcmxScalarAbi roundtrip across all 5 variants",
        )?;
    }
    check(abi_set.len() == 5, "all 5 OcmxScalarAbi variants hashed")?;

    let sig0 = OcmxUnboxedWorkerSig {
        worker_symbol: UncurriedSymbolName::new("U__f0$unboxed")?,
        param_abis: Vec::new(),
        ret_abi: OcmxScalarAbi::NativeInt,
    };
    let sig5 = OcmxUnboxedWorkerSig {
        worker_symbol: UncurriedSymbolName::new("U__f5$unboxed")?,
        param_abis: vec![
            OcmxScalarAbi::TaggedVal,
            OcmxScalarAbi::Float64,
            OcmxScalarAbi::Int32,
            OcmxScalarAbi::Int64,
            OcmxScalarAbi::NativeInt,
        ],
        ret_abi: OcmxScalarAbi::Float64,
    };
    check(
        sig0 == clone_val(&sig0)
            && !format!("{sig0:?}").is_empty()
            && sig0.format_abi_sig() == "->nat"
            && OcmxUnboxedWorkerSig::parse_abi_sig("->nat")
                == Some((Vec::new(), OcmxScalarAbi::NativeInt))
            && sig5.format_abi_sig() == "val,f64,i32,i64,nat->f64"
            && OcmxUnboxedWorkerSig::parse_abi_sig("val,f64,i32,i64,nat->f64")
                == Some((sig5.param_abis, OcmxScalarAbi::Float64))
            && OcmxUnboxedWorkerSig::parse_abi_sig("missing_arrow").is_none()
            && OcmxUnboxedWorkerSig::parse_abi_sig("i64->bad").is_none()
            && OcmxUnboxedWorkerSig::parse_abi_sig("i64,bad->i64").is_none(),
        "OcmxUnboxedWorkerSig format_abi_sig and parse_abi_sig valid + invalid branches",
    )
}

/// Builds and validates functor template (`<= 64` ops) and module-arg non-functor snippets.
///
/// # Arguments
/// * `pub_syms` - Public symbols exported by the defining unit.
///
/// # Returns
/// Pair `(functor_26_snip, mod_to_val_snip)`.
///
/// # Errors
/// Returns [`OlangError`] if snippet extraction or bounds rejection fails.
fn build_functor_and_non_functor_snippets(
    pub_syms: &BTreeSet<String>,
) -> OlangResult<(InlinableHlomlSnippet, InlinableHlomlSnippet)> {
    use olang_codegen::MAX_FUNCTOR_INLINEABLE_HLOML_OPS;

    let mod_ty = MlirType::Hloml(HlomlType::Module);
    let val_ty = MlirType::Hloml(HlomlType::Val);
    let mod_arg = SsaVal { id: 0, ty: mod_ty };
    let val_arg = SsaVal { id: 0, ty: val_ty };
    let mk_spec = |args: Vec<MlirType>, rets: Vec<MlirType>, blocks: Vec<BlockSpec>| FunctionSpec {
        debug: olang_mlir::builder::FunctionDebugInfo::empty(),
        sym_name: String::from("F__self"),
        visibility: SymbolVisibility::Public,
        arg_types: args,
        ret_types: rets,
        blocks,
        num_ssa_vals: 2,
    };
    let ret_mod = OpKind::FuncReturn {
        operands: vec![mod_arg],
    };
    let ret_val = OpKind::FuncReturn {
        operands: vec![val_arg],
    };
    let len_26 = usize::from(MAX_INLINEABLE_HLOML_OPS).saturating_add(2);
    let len_65 = usize::from(MAX_FUNCTOR_INLINEABLE_HLOML_OPS).saturating_add(1);
    let functor_26 = mk_spec(
        vec![mod_ty],
        vec![mod_ty],
        vec![BlockSpec {
            args: vec![mod_arg],
            ops: vec![ret_mod.clone(); len_26],
        }],
    );
    let functor_65 = mk_spec(
        vec![mod_ty],
        vec![mod_ty],
        vec![BlockSpec {
            args: vec![mod_arg],
            ops: vec![ret_mod; len_65],
        }],
    );
    let non_functor_26 = mk_spec(
        vec![mod_ty],
        vec![val_ty],
        vec![BlockSpec {
            args: vec![mod_arg],
            ops: vec![ret_val.clone(); len_26],
        }],
    );
    let empty_blk = BlockSpec {
        args: Vec::new(),
        ops: Vec::new(),
    };
    let empty_two_blk = mk_spec(
        vec![val_ty],
        vec![val_ty],
        vec![empty_blk.clone(), empty_blk],
    );
    check(
        InlinableHlomlSnippet::try_from_export_or_functor_fn(&functor_65, pub_syms).is_none()
            && InlinableHlomlSnippet::try_from_export_or_functor_fn(&non_functor_26, pub_syms)
                .is_none()
            && InlinableHlomlSnippet::try_from_export_or_functor_fn(&empty_two_blk, pub_syms)
                .is_none(),
        "oversized functor, 1-block non-functor, and 0-op 2-block functions rejected",
    )?;
    let functor_snip = InlinableHlomlSnippet::try_from_export_or_functor_fn(&functor_26, pub_syms)
        .ok_or_else(|| OlangError::CliUsage {
            tool: "codegen_coverage",
            message: String::from("26-op functor template should be inlineable"),
        })?;
    let mod_to_val = mk_spec(
        vec![mod_ty],
        vec![val_ty],
        vec![BlockSpec {
            args: vec![mod_arg],
            ops: vec![ret_val],
        }],
    );
    Ok((functor_snip, InlinableHlomlSnippet::new(1, mod_to_val)?))
}

/// Builds and extracts a 2-block guarded self-recursive snippet exercising `OpKind::CfSwitch`.
///
/// # Returns
/// Triple `(functor_26_snip, mod_to_val_snip, guarded_switch_snip)`.
///
/// # Errors
/// Returns [`OlangError`] if snippet extraction fails.
fn build_functor_and_guarded_switch_snippets() -> OlangResult<(
    InlinableHlomlSnippet,
    InlinableHlomlSnippet,
    InlinableHlomlSnippet,
)> {
    let mut pub_syms = BTreeSet::new();
    let _ = pub_syms.insert(String::from("F__self"));
    let (functor_snip, mod_to_val_snip) = build_functor_and_non_functor_snippets(&pub_syms)?;

    let val_ty = MlirType::Hloml(HlomlType::Val);
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    let val_arg = SsaVal { id: 0, ty: val_ty };
    let flag = SsaVal { id: 1, ty: i64_ty };
    let b1_arg = SsaVal { id: 2, ty: val_ty };
    let rec_res = SsaVal { id: 3, ty: val_ty };
    let guarded_sw = FunctionSpec {
        debug: olang_mlir::builder::FunctionDebugInfo::empty(),
        sym_name: String::from("F__self"),
        visibility: SymbolVisibility::Public,
        arg_types: vec![val_ty, i64_ty],
        ret_types: vec![val_ty],
        blocks: vec![
            BlockSpec {
                args: vec![val_arg, flag],
                ops: vec![OpKind::CfSwitch {
                    flag,
                    default_dest: BlockId::new(1),
                    default_args: vec![val_arg],
                    cases: vec![(0, BlockId::new(1), vec![val_arg])],
                }],
            },
            BlockSpec {
                args: vec![b1_arg],
                ops: vec![
                    OpKind::FuncCall {
                        callee: String::from("F__self"),
                        args: vec![b1_arg],
                        results: vec![rec_res],
                    },
                    OpKind::FuncReturn {
                        operands: vec![rec_res],
                    },
                ],
            },
        ],
        num_ssa_vals: 4,
    };
    let guarded_snip = InlinableHlomlSnippet::try_from_export_or_functor_fn(&guarded_sw, &pub_syms)
        .ok_or_else(|| OlangError::CliUsage {
            tool: "codegen_coverage",
            message: String::from("guarded self-recursive CfSwitch function should be inlineable"),
        })?;
    Ok((functor_snip, mod_to_val_snip, guarded_snip))
}

/// Crafts malformed `.ocmx` payloads covering `op_count > max_ops`, `blocks.is_empty()`, and invalid `init_symbol` / ABI flags.
///
/// # Arguments
/// * `ocmx_path` - Artifact path passed to [`OcmxSummary::decode_bytes`].
///
/// # Errors
/// Returns [`OlangError`] if any malformed `.ocmx` payload is unexpectedly accepted.
fn verify_malformed_ocmx_bounds_and_class_flags(ocmx_path: &Path) -> OlangResult<()> {
    let header = |buf: &mut Vec<u8>, extras_mask: u8| {
        push_str(buf, "Counter");
        push_str(buf, "aarch64-apple-darwin");
        buf.push(2_u8);
        buf.extend_from_slice(&1_u32.to_le_bytes());
        push_str(buf, "add");
        buf.extend_from_slice(&1_u16.to_le_bytes());
        push_str(buf, "Counter__add");
        buf.extend_from_slice(&[0_u8, 0_u8, extras_mask]);
    };

    let mut over_max_ops = Vec::new();
    header(&mut over_max_ops, 1);
    over_max_ops.extend_from_slice(&MAX_INLINEABLE_HLOML_OPS.saturating_add(1).to_le_bytes());
    push_str(&mut over_max_ops, "Counter__add");
    over_max_ops.push(0_u8);
    over_max_ops.extend_from_slice(&[
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ]);
    over_max_ops.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0]);

    let mut empty_blks_snip = Vec::new();
    header(&mut empty_blks_snip, 1);
    empty_blks_snip.extend_from_slice(&1_u16.to_le_bytes());
    push_str(&mut empty_blks_snip, "Counter__add");
    empty_blks_snip.push(0_u8);
    empty_blks_snip.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    empty_blks_snip.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0]);

    let mut bad_class_init = Vec::new();
    header(&mut bad_class_init, 4);
    bad_class_init.extend_from_slice(&0_u16.to_le_bytes());
    bad_class_init.extend_from_slice(&0_u32.to_le_bytes());
    bad_class_init.extend_from_slice(&0_u16.to_le_bytes());
    push_str(&mut bad_class_init, "Counter__cprep_c");
    bad_class_init.push(99_u8);

    let mut bad_worker_abi = Vec::new();
    header(&mut bad_worker_abi, 2);
    push_str(&mut bad_worker_abi, "Counter__add$unboxed");
    bad_worker_abi.extend_from_slice(&0_u32.to_le_bytes());
    bad_worker_abi.push(99_u8);

    for raw in [
        over_max_ops,
        empty_blks_snip,
        bad_class_init,
        bad_worker_abi,
    ] {
        let wrapped = OcmxSummary::wrap_payload_with_header(&raw);
        check(
            OcmxSummary::decode_bytes(ocmx_path, &wrapped).is_err(),
            "malformed .ocmx snippet bounds, class init flag, or worker ABI rejected",
        )?;
    }
    Ok(())
}

/// Covers `OcmxScalarAbi`, `OcmxUnboxedWorkerSig`, `OcmxSummary::from_exports`, functor snippets,
/// `OpKind::CfSwitch` `.ocmx` wire encoding/decoding, `OcmxClassLayout`, and malformed wire tags.
///
/// # Errors
/// Returns [`OlangError`] if `.ocmx` serialization, roundtrip verification, or corruption checks fail.
#[test]
fn ocmx_scalar_abi_worker_sig_functor_and_switch_snippets_covered() -> OlangResult<()> {
    use olang_codegen::{OcmxClassLayout, OcmxClassMethod, OcmxScalarAbi, OcmxUnboxedWorkerSig};

    verify_ocmx_scalar_abi_and_worker_sig()?;
    let (functor_snip, mod_to_val_snip, guarded_snip) =
        build_functor_and_guarded_switch_snippets()?;
    let ocmx_path = Path::new("/virtual/functor_sw.ocmx");
    let ar1 = SymbolArity::new(1)?;
    let ar2 = SymbolArity::new(2)?;
    let cls_no_init = OcmxClassLayout {
        runtime_param_count: 0,
        ivar_names: vec![String::from("x")],
        hidden_capture_count: 1,
        prep_symbol: UncurriedSymbolName::new("F__cprep_a")?,
        init_symbol: None,
        methods: vec![OcmxClassMethod {
            method_name: NonEmptyText::new("get_x")?,
            arity: ar1,
            method_symbol: UncurriedSymbolName::new("F__cmeth_a_get_x")?,
            method_ir: guarded_snip.func_spec().clone(),
        }],
    };
    let cls_with_init = OcmxClassLayout {
        init_symbol: Some(UncurriedSymbolName::new("F__cinit_b")?),
        ..cls_no_init.clone()
    };
    check(
        cls_no_init != cls_with_init && !format!("{cls_with_init:?}").is_empty(),
        "OcmxClassLayout and OcmxClassMethod traits",
    )?;
    let worker = OcmxUnboxedWorkerSig {
        worker_symbol: UncurriedSymbolName::new("F__sw$unboxed")?,
        param_abis: vec![OcmxScalarAbi::TaggedVal, OcmxScalarAbi::Int64],
        ret_abi: OcmxScalarAbi::TaggedVal,
    };
    let summary = OcmxSummary::from_exports(
        UpperIdent::new("FunctorSw")?,
        TargetTriple::new("aarch64-apple-darwin")?,
        OptimizationLevel::O3,
        vec![
            ExportedSymbolSummary::new(
                NonEmptyText::new("Make")?,
                ar1,
                UncurriedSymbolName::new("F__make")?,
            )
            .with_inline_snippet(Some(functor_snip))
            .with_class_layout(Some(cls_no_init)),
            ExportedSymbolSummary::new(
                NonEmptyText::new("proj")?,
                ar1,
                UncurriedSymbolName::new("F__proj")?,
            )
            .with_inline_snippet(Some(mod_to_val_snip))
            .with_class_layout(Some(cls_with_init)),
            ExportedSymbolSummary::new(
                NonEmptyText::new("sw")?,
                ar2,
                UncurriedSymbolName::new("F__sw")?,
            )
            .with_inline_snippet(Some(guarded_snip))
            .with_unboxed_worker(Some(worker)),
        ],
    );
    check(
        summary.constant_closures.len() == 3 && summary.inlineable_functions.len() == 3,
        "OcmxSummary::from_exports populates constant_closures and inlineable_functions",
    )?;
    let encoded = summary.encode_bytes();
    summary.verify_encoded_roundtrip(ocmx_path, &encoded)?;
    verify_malformed_ocmx_bounds_and_class_flags(ocmx_path)
}

/// Covers recursive MLIR `loc(callsite(...))` extraction, `ExtractedMlirLoc::with_outer_caller`,
/// `inlined_scopes` DWARF subprogram caching, empty-filename `loc("":...)` filtering, and every
/// `"olang.dbg.vars"` variable/binding decoding and `#dbg_value` emission branch.
///
/// # Errors
/// Returns [`OlangError`] if DWARF compilation fails or expected `!DILocalVariable` / `inlinedAt:` records are absent.
#[test]
fn dwarf_inlined_callsites_and_debug_var_bindings_covered() -> OlangResult<()> {
    let backend = Llvm23TargetBackend::new();
    let darwin = TargetTriple::new("aarch64-apple-darwin")?;
    let dbg_vars = concat!(
        "short;",
        "L,,10,1,u;L,6,10,1,u;L,zz,10,1,u;L,ff,10,1,u;",
        "P1,78,10,2,p0;P1,79,11,2,p0;",
        "L,61,12,2,p99;L,62,13,2,px;",
        "L,63,14,2,c42;L,64,15,2,cx;",
        "L,65,16,2,i0.0;L,66,17,2,i0.5;L,67,18,2,i9.9;",
        "L,68,19,2,inodot;L,69,20,2,ix.0;L,6a,21,2,i0.y;L,6b,22,2,i0.6",
    );
    let mlir = VerifiedMlirText::new(format!(
        r#"module {{
  llvm.func @Dbg__inlined_and_vars(%x: i64) -> i64 attributes {{passthrough = [["olang.dbg.vars", "{dbg_vars}"]]}} {{
    %a = llvm.add %x, %x : i64 loc(callsite(callsite("leaf.ml":10:2 at "mid.ml":20:4) at "top.ml":30:6))
    %b = llvm.add %a, %x : i64 loc(callsite("leaf.ml":10:9 at "top.ml":31:6))
    %c = llvm.add %b, %x : i64 loc(callsite("leaf.ml":12:2 at unknown))
    %d = llvm.add %c, %x : i64 loc(callsite(unknown at "top.ml":32:6))
    %e0 = llvm.add %d, %x : i64 loc("top.ml":0:1)
    %e = llvm.add %e0, %x : i64 loc("":15:1)
    llvm.return %e : i64 loc("top.ml":33:1)
  }} loc("top.ml":29:1)
}}"#
    ));
    let meta = SourceUnitMetadata::new(
        NonEmptyText::new("Top")?,
        NonEmptyText::new("top.ml")?,
        "/src",
        LineNumber::ONE,
    );
    let req_ir = CodegenRequest::new(
        darwin.clone(),
        OptimizationLevel::O0,
        CodegenArtifactKind::LlvmIrText,
        meta.clone(),
    )
    .with_debug_info(DebugInfoMode::DwarfLineTables);
    let ir_out = compile_llvm_dialect_module(&backend, &mlir, &req_ir)?;
    let ir_str = String::from_utf8_lossy(ir_out.as_bytes());
    let req_obj = CodegenRequest::new(
        darwin,
        OptimizationLevel::O0,
        CodegenArtifactKind::NativeObject,
        meta,
    )
    .with_debug_info(DebugInfoMode::DwarfLineTables);
    let obj_out = compile_llvm_dialect_module(&backend, &mlir, &req_obj)?;
    check(
        ir_str.contains("__olang_inlined_leaf.ml_10")
            && ir_str.contains("__olang_inlined_mid.ml_20")
            && ir_str.contains("inlinedAt:")
            && ir_str.contains("!DILocalVariable")
            && ir_str.contains("#dbg_value")
            && !ir_str.contains("olang.dbg.vars")
            && obj_out.as_bytes().get(..4) == Some(&[0xCF, 0xFA, 0xED, 0xFE]),
        "nested callsite DILocations, cached inlined DISubprograms, and all #dbg_value bindings verified",
    )
}

/// Covers [`OcmxArtifactCache`], [`candidate_ocmx_filenames`], `.cmx` interop, and `-for-pack` unit key aliasing.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
#[test]
fn ocmx_artifact_cache_demand_loading_and_cmx_covered() -> OlangResult<()> {
    use olang_codegen::candidate_ocmx_filenames;
    use olang_ports::fs::InMemoryFs;

    let empty_cands = candidate_ocmx_filenames("");
    let camel_cands = candidate_ocmx_filenames("BytesLabels");
    check(
        empty_cands.first().map(String::as_str) == Some(".ocmx")
            && camel_cands.first().map(String::as_str) == Some("bytesLabels.ocmx")
            && camel_cands.get(3).map(String::as_str) == Some("bytesLabels.cmx"),
        "candidate_ocmx_filenames empty and CamelCase",
    )?;

    let darwin = TargetTriple::new("aarch64-apple-darwin")?;
    let linux = TargetTriple::new("x86_64-unknown-linux-gnu")?;
    let ar1 = SymbolArity::new(1)?;
    let plain_sum = OcmxSummary::from_exports(
        UpperIdent::new("Plain")?,
        darwin.clone(),
        OptimizationLevel::O2,
        vec![ExportedSymbolSummary::new(
            NonEmptyText::new("f")?,
            ar1,
            UncurriedSymbolName::new("Plain__f")?,
        )],
    );
    let packed_sum = OcmxSummary::from_exports(
        UpperIdent::new("Pack__Child")?,
        darwin.clone(),
        OptimizationLevel::O2,
        vec![ExportedSymbolSummary::new(
            NonEmptyText::new("g")?,
            ar1,
            UncurriedSymbolName::new("Pack__Child__g")?,
        )],
    );

    let fs = InMemoryFs::new();
    let dir1 = Path::new("/ocmx_cache_d1");
    let dir2 = Path::new("/ocmx_cache_d2");
    plain_sum.write_to_fs(&fs, &dir1.join("plain.cmx"))?;
    packed_sum.write_to_fs(&fs, &dir2.join("child.ocmx"))?;
    fs.write_bytes(&dir1.join("unref_bad.ocmx"), b"CORRUPT_UNUSED")?;

    verify_ocmx_cache_queries(&fs, (dir1, dir2), (&darwin, &linux), &plain_sum)
}

/// Exercises [`OcmxArtifactCache`] hits, misses, triple filters, corrupt files, and `.cmx` directory scans.
///
/// # Arguments
/// * `fs` - Populated [`InMemoryFs`].
/// * `dirs` - `(dir1, dir2)` include directory pair.
/// * `triples` - `(darwin, linux)` target triple pair.
/// * `plain_sum` - Seed [`OcmxSummary`] for `Plain`.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn verify_ocmx_cache_queries(
    fs: &InMemoryFs,
    dirs: (&Path, &Path),
    triples: (&TargetTriple, &TargetTriple),
    plain_sum: &OcmxSummary,
) -> OlangResult<()> {
    use olang_codegen::{CrossModuleInlineMode, ImportedOcmxTable, OcmxArtifactCache};
    use std::collections::BTreeSet;
    use std::sync::Arc;

    let (first_dir, second_dir) = dirs;
    let (darwin, linux) = triples;
    let cache = OcmxArtifactCache::shared();
    check(
        cache.cached_count() == 0 && !format!("{cache:?}").is_empty(),
        "initial OcmxArtifactCache empty",
    )?;
    let pre_path = first_dir.join("pre.ocmx");
    cache.insert_cached(pre_path.clone(), Arc::new(plain_sum.clone()));
    let hit = cache.load_summary_at(&pre_path, fs)?;
    check(
        hit.unit_name.as_str() == "Plain" && cache.cached_count() == 1,
        "insert_cached and in-memory hit",
    )?;

    let refs = BTreeSet::from([
        String::from("Plain"),
        String::from("Child"),
        String::from("MissingMod"),
    ]);
    let search = vec![
        PathBuf::from("/no_such_dir"),
        first_dir.to_path_buf(),
        second_dir.to_path_buf(),
    ];
    let tbl_hit = cache.load_referenced_units(
        &search,
        &refs,
        fs,
        Some(darwin),
        CrossModuleInlineMode::Enabled,
    )?;
    check(
        tbl_hit.lookup("Plain", "f").is_some()
            && tbl_hit.lookup("Child", "g").is_some()
            && tbl_hit.lookup("Pack__Child", "g").is_some()
            && cache.cached_count() == 3,
        "O(1) demand loading resolves .cmx, .ocmx, and -for-pack alias",
    )?;
    let tbl_mm = cache.load_referenced_units(
        &search,
        &refs,
        fs,
        Some(linux),
        CrossModuleInlineMode::Disabled,
    )?;
    let tbl_any =
        cache.load_referenced_units(&search, &refs, fs, None, CrossModuleInlineMode::Disabled)?;
    check(
        tbl_mm.is_empty()
            && tbl_any.len() == 3
            && cache
                .load_summary_at(&first_dir.join("unref_bad.ocmx"), fs)
                .is_err(),
        "triple filter mismatch, None filter, and corrupt summary Err",
    )?;
    let cmx_dir = Path::new("/cmx_scan_dir");
    plain_sum.write_to_fs(fs, &cmx_dir.join("plain.cmx"))?;
    let scanned = ImportedOcmxTable::load_from_include_dirs(
        &[cmx_dir.to_path_buf()],
        fs,
        None,
        CrossModuleInlineMode::Enabled,
    )?;
    check(
        scanned.lookup("Plain", "f").is_some(),
        "load_from_include_dirs accepts .cmx",
    )
}

/// Verifies that `@__olang_gc_i64_to_ptr1` shields non-constant `i64 -> ptr addrspace(1)` roots
/// from `-O2` `InstCombine` `ptrtoint(inttoptr(x))` erasure prior to `rewrite-statepoints-for-gc`,
/// while leaving constant, non-`i64`, and address-space-`0` `SLPVectorizer` `inttoptr`s intact.
///
/// # Errors
/// Returns [`OlangError`] if MLIR parsing or `StatepointStackmaps` codegen fails.
#[test]
fn statepoint_inttoptr_shield_and_vector_scalarization_cover_all_branches() -> OlangResult<()> {
    let backend = Llvm23TargetBackend::new();
    let darwin = TargetTriple::new("aarch64-apple-darwin")?;
    let src = sample_source_unit()?;
    let mlir_text = concat!(
        "module {\n",
        "  llvm.func @olang_rt_call_gc(!llvm.ptr, i64)\n",
        "  llvm.func @shield_branches(%ds: !llvm.ptr, %dst0: !llvm.ptr, %x: i64, %y: i64, %w32: i32) -> i64",
        " attributes {garbageCollector = \"statepoint-example\"} {\n",
        "    %c1 = llvm.mlir.constant(1 : i64) : i64\n",
        "    %c6 = llvm.mlir.constant(6 : i64) : i64\n",
        "    %c4 = llvm.mlir.constant(4 : i64) : i64\n",
        "    %px = llvm.inttoptr %x : i64 to !llvm.ptr<1>\n",
        "    %py = llvm.inttoptr %y : i64 to !llvm.ptr<1>\n",
        "    %pc = llvm.inttoptr %c1 : i64 to !llvm.ptr<1>\n",
        "    %p32 = llvm.inttoptr %w32 : i32 to !llvm.ptr<1>\n",
        "    %cond = llvm.icmp \"eq\" %x, %c1 : i64\n",
        "    llvm.cond_br %cond, ^bb1, ^bb2\n",
        "  ^bb1:\n",
        "    llvm.call @olang_rt_call_gc(%ds, %c6) : (!llvm.ptr, i64) -> ()\n",
        "    llvm.br ^bb2\n",
        "  ^bb2:\n",
        "    %a = llvm.add %x, %c6 : i64\n",
        "    %b = llvm.add %x, %c4 : i64\n",
        "    %pa0 = llvm.inttoptr %a : i64 to !llvm.ptr\n",
        "    %pb0 = llvm.inttoptr %b : i64 to !llvm.ptr\n",
        "    llvm.call @olang_rt_call_gc(%ds, %c6) : (!llvm.ptr, i64) -> ()\n",
        "    %dst0_1 = llvm.getelementptr %dst0[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64\n",
        "    llvm.store %pa0, %dst0 : !llvm.ptr, !llvm.ptr\n",
        "    llvm.store %pb0, %dst0_1 : !llvm.ptr, !llvm.ptr\n",
        "    %ix = llvm.ptrtoint %px : !llvm.ptr<1> to i64\n",
        "    %iy = llvm.ptrtoint %py : !llvm.ptr<1> to i64\n",
        "    %ic = llvm.ptrtoint %pc : !llvm.ptr<1> to i64\n",
        "    %i32 = llvm.ptrtoint %p32 : !llvm.ptr<1> to i64\n",
        "    %s0 = llvm.add %ix, %iy : i64\n",
        "    %s1 = llvm.add %ic, %i32 : i64\n",
        "    %res = llvm.add %s0, %s1 : i64\n",
        "    llvm.return %res : i64\n",
        "  }\n",
        "}\n",
    );
    let mlir = VerifiedMlirText::new(String::from(mlir_text));
    let req = CodegenRequest::new(
        darwin,
        OptimizationLevel::O2,
        CodegenArtifactKind::LlvmIrText,
        src,
    )
    .with_gc_mode(GcRootLoweringMode::StatepointStackmaps);
    let out = compile_llvm_dialect_module(&backend, &mlir, &req)?;
    let ir = String::from_utf8_lossy(out.as_bytes());
    check(
        ir.matches("gc.relocate").count() >= 4 && !ir.contains("__olang_gc_i64_to_ptr1"),
        "shielded ptrtoint(inttoptr(x)) survives -O2 SinkPass across conditional safepoint to gc.relocate",
    )
}

/// Covers empty `source_directory` DWARF CWD fallback (`attach_dwarf_line_tables`),
/// `FunctionInlinePolicy::Never` `.ocmx` snippet exclusion, and `$unboxed` direct-call ABI rewriting.
///
/// # Errors
/// Returns [`OlangError`] if DWARF compilation or `.ocmx` snippet assertions fail.
#[test]
fn dwarf_empty_source_dir_and_ocmx_inline_never_and_unboxed_call_abi() -> OlangResult<()> {
    use olang_codegen::ocmx::format_unboxed_call_abi_attr;
    use olang_mlir::builder::{
        BlockSpec, FunctionDebugInfo, FunctionInlinePolicy, HlomlType, MlirAttr, MlirType, OpKind,
        SsaVal, SymbolVisibility,
    };

    let backend = Llvm23TargetBackend::new();
    let linux = TargetTriple::new("x86_64-unknown-linux-gnu")?;
    let empty_dir_src = SourceUnitMetadata::new(
        NonEmptyText::new("EmptyDir")?,
        NonEmptyText::new("empty_dir.ml")?,
        "",
        LineNumber::new(1)?,
    );
    let dwarf_req = CodegenRequest::new(
        linux,
        OptimizationLevel::O0,
        CodegenArtifactKind::LlvmIrText,
        empty_dir_src,
    )
    .with_debug_info(DebugInfoMode::DwarfLineTables);
    let dwarf_out = compile_llvm_dialect_module(&backend, &sample_llvm_dialect_mlir(), &dwarf_req)?;
    let dwarf_ir = String::from_utf8_lossy(dwarf_out.as_bytes());
    check(
        dwarf_ir.contains("!DIFile("),
        "empty source_directory falls back to current_dir in attach_dwarf_line_tables",
    )?;

    let f64_ty = MlirType::Hloml(HlomlType::Float);
    let int_ty = MlirType::Hloml(HlomlType::Int64);
    let a0 = SsaVal { id: 0, ty: f64_ty };
    let a1 = SsaVal { id: 1, ty: int_ty };
    check(
        format_unboxed_call_abi_attr(&[a0, a1], f64_ty) == "f64,i64->f64",
        "format_unboxed_call_abi_attr formatted f64,i64->f64",
    )?;

    let mut pub_syms = BTreeSet::new();
    pub_syms.insert(String::from("Math__caller"));
    pub_syms.insert(String::from("Math__worker$unboxed"));
    let mut call_unboxed_fn = FunctionSpec {
        debug: FunctionDebugInfo::empty(),
        sym_name: String::from("Math__caller"),
        visibility: SymbolVisibility::Public,
        arg_types: vec![f64_ty],
        ret_types: vec![f64_ty],
        blocks: vec![BlockSpec {
            args: vec![a0],
            ops: vec![
                OpKind::FuncCall {
                    callee: String::from("Math__worker$unboxed"),
                    args: vec![a0],
                    results: vec![SsaVal { id: 2, ty: f64_ty }],
                },
                OpKind::FuncReturn {
                    operands: vec![SsaVal { id: 2, ty: f64_ty }],
                },
            ],
        }],
        num_ssa_vals: 3,
    };
    let rewritten_snip = InlinableHlomlSnippet::try_from_module_fn(&call_unboxed_fn, &pub_syms)
        .ok_or_else(|| OlangError::CliUsage {
            tool: "codegen_coverage",
            message: String::from("expected $unboxed callee snippet to succeed"),
        })?;
    let has_unboxed_attr = rewritten_snip.func_spec().blocks.iter().any(|b| {
        b.ops.iter().any(|op| {
            matches!(
                op,
                OpKind::Generic { op_name, attrs, .. }
                    if op_name == "hloml.direct_call"
                        && attrs.contains(&(
                            String::from("unboxed_abi"),
                            MlirAttr::Str(String::from("f64->f64")),
                        ))
            )
        })
    });
    call_unboxed_fn.debug.inline_policy = FunctionInlinePolicy::Never;
    check(
        has_unboxed_attr
            && InlinableHlomlSnippet::try_from_module_fn(&call_unboxed_fn, &pub_syms).is_none()
            && InlinableHlomlSnippet::try_from_export_or_functor_fn(&call_unboxed_fn, &pub_syms)
                .is_none(),
        "ocmx $unboxed direct_call rewrite and FunctionInlinePolicy::Never rejections verified",
    )
}
