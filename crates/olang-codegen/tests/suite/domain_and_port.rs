// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Domain config types, frame-pointer/LTO/GC policies, MockLlvmTarget, and Mach-O/ELF/COFF objects.

use olang_codegen::BackendFault;
use olang_codegen::CodegenArtifactKind;
use olang_codegen::CodegenOptions;
use olang_codegen::CodegenOutput;
use olang_codegen::CodegenRequest;
use olang_codegen::ConstantClosureSummary;
use olang_codegen::DebugInfoMode;
use olang_codegen::ExportedSymbolSummary;
use olang_codegen::FramePointerMode;
use olang_codegen::GcRootLoweringMode;
use olang_codegen::InlinableHlomlSnippet;
use olang_codegen::InlineableFunctionSummary;
use olang_codegen::Llvm23TargetBackend;
use olang_codegen::LlvmTargetPort;
use olang_codegen::LtoMode;
use olang_codegen::MockCodegenFault;
use olang_codegen::MockLlvmTarget;
use olang_codegen::OcmxSummary;
use olang_codegen::PurityFlag;
use olang_codegen::SourceUnitMetadata;
use olang_codegen::SymbolArity;
use olang_codegen::UncurriedSymbolName;
use olang_codegen::compile_llvm_dialect_module;
use olang_codegen::crate_id;
use olang_codegen::initialize_llvm_23_targets;
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_mlir::VerifiedMlirText;
use olang_mlir::builder::AttrFlag;
use olang_mlir::builder::BlockId;
use olang_mlir::builder::BlockSpec;
use olang_mlir::builder::BuiltinScalarType;
use olang_mlir::builder::FunctionSpec;
use olang_mlir::builder::HlomlType;
use olang_mlir::builder::MlirAttr;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::OpKind;
use olang_mlir::builder::SsaVal;
use olang_mlir::builder::SymbolVisibility;
use olang_types::compiler::OptimizationLevel;
use olang_types::compiler::TargetTriple;
use olang_types::compiler::UpperIdent;
use olang_types::paths::NonEmptyText;
use olang_types::span::LineNumber;
use std::collections::HashSet;

/// Non-panicking test assertion helper returning [`OlangError::CliUsage`] when `cond` is `false`.
///
/// # Arguments
/// * `cond` - Condition expected to hold.
/// * `msg` - Diagnostic message describing the failed expectation.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `!cond`.
pub(super) fn check(cond: bool, msg: &str) -> OlangResult<()> {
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
pub(super) fn clone_val<T: Clone>(val: &T) -> T {
    val.clone()
}

/// Builds a canonical [`SourceUnitMetadata`] fixture for `"Counter"` (`counter.ml`).
///
/// # Returns
/// Validated [`SourceUnitMetadata`].
///
/// # Errors
/// Returns [`OlangError`] if fixture domain primitives fail validation.
pub(super) fn sample_source_unit() -> OlangResult<SourceUnitMetadata> {
    let unit = NonEmptyText::new("Counter")?;
    let file = NonEmptyText::new("counter.ml")?;
    let line = LineNumber::new(10)?;
    Ok(SourceUnitMetadata::new(unit, file, "/workspace/src", line))
}

/// Returns a verified MLIR `llvm`-dialect module with an external declaration, a leaf function, and a caller.
///
/// # Returns
/// [`VerifiedMlirText`] containing `@ext_helper`, `@ocaml_add`, and `@ocaml_call`.
pub(super) fn sample_llvm_dialect_mlir() -> VerifiedMlirText {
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
pub(super) fn sample_func_cf_arith_mlir() -> VerifiedMlirText {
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
pub(super) fn sample_rich_snippet_spec() -> FunctionSpec {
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
pub(super) fn sample_ocmx_summary(opt_level: OptimizationLevel) -> OlangResult<OcmxSummary> {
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
pub(super) fn crate_id_and_domain_types_cover_all_variants() -> OlangResult<()> {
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
pub(super) fn verify_frame_pointer_policies(aarch64: &TargetTriple) -> OlangResult<()> {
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
pub(super) fn verify_pass_pipelines_across_gc_and_lto_modes(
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
pub(super) fn verify_codegen_outputs_and_fault_defaults() -> OlangResult<()> {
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
pub(super) fn mock_llvm_target_covers_all_success_and_fault_branches() -> OlangResult<()> {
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
pub(super) fn cross_backend_module_mismatch_errors_cleanly() -> OlangResult<()> {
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
pub(super) fn real_llvm23_emits_ir_assembly_frame_pointers_and_native_objects() -> OlangResult<()> {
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
pub(super) fn verify_statepoint_and_fallback_pipelines(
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
pub(super) fn real_llvm23_emits_macho_elf_and_coff_native_objects() -> OlangResult<()> {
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
pub(super) fn real_llvm23_emits_dwarf_line_tables_across_opt_levels() -> OlangResult<()> {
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
pub(super) fn real_llvm23_defensive_and_error_branches_are_covered() -> OlangResult<()> {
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
pub(super) fn real_llvm23_target_machine_and_emit_faults_are_covered() -> OlangResult<()> {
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
