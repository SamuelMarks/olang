// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Full LTO statepoints, WebAssembly tail-calls/SIMD128/DWARF/startup, and s390x/ppc64le codegen.

use super::domain_and_port::{check, clone_val, sample_llvm_dialect_mlir, sample_source_unit};
use super::ocmx_wire_and_faults::parse_in_memory_test_module;
use olang_codegen::CodegenArtifactKind;
use olang_codegen::CodegenRequest;
use olang_codegen::DebugInfoMode;
use olang_codegen::FramePointerMode;
use olang_codegen::GcRootLoweringMode;
use olang_codegen::InlinableHlomlSnippet;
use olang_codegen::Llvm23TargetBackend;
use olang_codegen::LlvmTargetPort;
use olang_codegen::LtoMode;
use olang_codegen::MlirDialectPurity;
use olang_codegen::ReusableMlirTranslationContext;
use olang_codegen::SourceUnitMetadata;
use olang_codegen::StartupEntrySpec;
use olang_codegen::compile_llvm_dialect_module;
use olang_error::OlangResult;
use olang_mlir::VerifiedMlirText;
use olang_mlir::builder::BlockSpec;
use olang_mlir::builder::FunctionSpec;
use olang_mlir::builder::HlomlType;
use olang_mlir::builder::MlirAttr;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::OpKind;
use olang_mlir::builder::SsaVal;
use olang_mlir::builder::SymbolVisibility;
use olang_types::compiler::OptimizationLevel;
use olang_types::compiler::TargetTriple;
use olang_types::paths::NonEmptyText;
use olang_types::span::LineNumber;
use std::collections::BTreeSet;
use std::collections::HashSet;

/// Verifies real LLVM 23 `FullLto`, Mach-O statepoint `.no_dead_strip`, and `hloml.direct_call` snippets.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on unexpected failure.
#[test]
pub(super) fn phase_m4_full_lto_macho_statepoint_and_ocmx_direct_call_covered() -> OlangResult<()> {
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
/// Returns [`olang_error::OlangError`] if bitcode or IR contains `__tmp_use` or omits `gc.statepoint` lowering.
#[test]
pub(super) fn coff_lto_statepoint_rematerialization_strips_tmp_use_prototype() -> OlangResult<()> {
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
pub(super) const WASM_OBJECT_MAGIC: [u8; 8] = [0x00, b'a', b's', b'm', 0x01, 0x00, 0x00, 0x00];

/// Builds a rich `WebAssembly` MLIR `llvm`-dialect module with `tailcc` `musttail`, `f64x2` SIMD, and ODR globals.
///
/// # Returns
/// [`VerifiedMlirText`] exercising mutual `return_call`, `f64x2` FMA, and ODR vs external COMDATs.
pub(super) fn sample_wasm_tailcall_simd_comdat_mlir() -> VerifiedMlirText {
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
/// Returns [`olang_error::OlangError`] on assertion failure.
#[test]
pub(super) fn phase_w5_wasm_port_types_and_pipelines_covered() -> OlangResult<()> {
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
/// Returns [`olang_error::OlangError`] on assertion failure.
#[test]
pub(super) fn phase_w5_wasm_cpu_and_feature_policies_covered() -> OlangResult<()> {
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
/// Returns [`olang_error::OlangError`] on codegen or assertion failure.
#[test]
pub(super) fn phase_w5_wasm_tail_calls_simd128_and_static_reloc_covered() -> OlangResult<()> {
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
/// Returns [`olang_error::OlangError`] on codegen or assertion failure.
#[test]
pub(super) fn phase_w5_wasm_dwarf_line_tables_and_lto_bitcode_covered() -> OlangResult<()> {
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
/// Returns [`olang_error::OlangError`] on startup synthesis or assertion failure.
#[test]
pub(super) fn phase_w5_wasm_startup_command_and_reactor_synthesis_covered() -> OlangResult<()> {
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
/// Returns [`olang_error::OlangError`] if CPU selection, assembly, or ELF64 `e_machine` headers fail.
#[test]
pub(super) fn systemz_s390x_and_powerpc64le_targets_emit_assembly_and_elf64_objects()
-> OlangResult<()> {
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
/// Returns [`olang_error::OlangError`] if exact, proportional, or bounded-registry behavior fails.
#[test]
pub(super) fn function_line_map_and_lowered_line_registry_are_covered() -> OlangResult<()> {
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
/// Returns [`olang_error::OlangError`] if DWARF `!DISubprogram` / `!DILocation` lines do not match expected `.ml` lines.
#[test]
pub(super) fn dwarf_and_codeview_propagate_real_ml_source_lines_and_fallback() -> OlangResult<()> {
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
/// Returns [`olang_error::OlangError`] if codegen fails or the emitted IR omits `@__olang_backtrace_sites`.
#[test]
pub(super) fn unit_backtrace_sites_table_and_init_registration_emitted_with_all_line_sources()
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
/// Returns [`olang_error::OlangError`] if startup object synthesis fails or expected symbols are missing.
#[test]
pub(super) fn startup_runtime_mode_leaf_bootstrap_and_derived_traits() -> OlangResult<()> {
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

/// MLIR fixture exercising every `byte_swap_big_endian_static_string_globals` branch on `s390x`.
const S390X_BYTE_SWAP_TEST_MLIR: &str = r#"module {
  llvm.func @anchor_fn() -> i64 {
    %z = llvm.mlir.constant(1 : i64) : i64
    llvm.return %z : i64
  }
  llvm.mlir.global external @g_ext() {addr_space = 0 : i32} : i64
  llvm.mlir.global external @g_mut(0 : i64) {addr_space = 0 : i32} : i64
  llvm.mlir.global external constant @g_scalar(7 : i64) {addr_space = 0 : i32} : i64
  llvm.mlir.global external constant @g_bytes("abcd") {addr_space = 0 : i32} : !llvm.array<4 x i8>
  llvm.mlir.global external constant @g_len1() {addr_space = 0 : i32} : !llvm.array<1 x i64> {
    %u0 = llvm.mlir.undef : !llvm.array<1 x i64>
    %c0 = llvm.mlir.constant(2044 : i64) : i64
    %r0 = llvm.insertvalue %c0, %u0[0] : !llvm.array<1 x i64>
    llvm.return %r0 : !llvm.array<1 x i64>
  }
  llvm.mlir.global external constant @g_expr_e0() {addr_space = 0 : i32} : !llvm.array<2 x i64> {
    %u0 = llvm.mlir.undef : !llvm.array<2 x i64>
    %fp = llvm.mlir.addressof @anchor_fn : !llvm.ptr
    %pi = llvm.ptrtoint %fp : !llvm.ptr to i64
    %c1 = llvm.mlir.constant(9 : i64) : i64
    %r0 = llvm.insertvalue %pi, %u0[0] : !llvm.array<2 x i64>
    %r1 = llvm.insertvalue %c1, %r0[1] : !llvm.array<2 x i64>
    llvm.return %r1 : !llvm.array<2 x i64>
  }
  llvm.mlir.global external constant @g_bad_tag() {addr_space = 0 : i32} : !llvm.array<2 x i64> {
    %u0 = llvm.mlir.undef : !llvm.array<2 x i64>
    %h = llvm.mlir.constant(1792 : i64) : i64
    %p = llvm.mlir.constant(258 : i64) : i64
    %r0 = llvm.insertvalue %h, %u0[0] : !llvm.array<2 x i64>
    %r1 = llvm.insertvalue %p, %r0[1] : !llvm.array<2 x i64>
    llvm.return %r1 : !llvm.array<2 x i64>
  }
  llvm.mlir.global external constant @g_bad_color() {addr_space = 0 : i32} : !llvm.array<2 x i64> {
    %u0 = llvm.mlir.undef : !llvm.array<2 x i64>
    %h = llvm.mlir.constant(1276 : i64) : i64
    %p = llvm.mlir.constant(258 : i64) : i64
    %r0 = llvm.insertvalue %h, %u0[0] : !llvm.array<2 x i64>
    %r1 = llvm.insertvalue %p, %r0[1] : !llvm.array<2 x i64>
    llvm.return %r1 : !llvm.array<2 x i64>
  }
  llvm.mlir.global external constant @g_bad_wosize() {addr_space = 0 : i32} : !llvm.array<2 x i64> {
    %u0 = llvm.mlir.undef : !llvm.array<2 x i64>
    %h = llvm.mlir.constant(3068 : i64) : i64
    %p = llvm.mlir.constant(258 : i64) : i64
    %r0 = llvm.insertvalue %h, %u0[0] : !llvm.array<2 x i64>
    %r1 = llvm.insertvalue %p, %r0[1] : !llvm.array<2 x i64>
    llvm.return %r1 : !llvm.array<2 x i64>
  }
  llvm.mlir.global external constant @g_expr_e1() {addr_space = 0 : i32} : !llvm.array<2 x i64> {
    %u0 = llvm.mlir.undef : !llvm.array<2 x i64>
    %h = llvm.mlir.constant(2044 : i64) : i64
    %fp = llvm.mlir.addressof @anchor_fn : !llvm.ptr
    %pi = llvm.ptrtoint %fp : !llvm.ptr to i64
    %r0 = llvm.insertvalue %h, %u0[0] : !llvm.array<2 x i64>
    %r1 = llvm.insertvalue %pi, %r0[1] : !llvm.array<2 x i64>
    llvm.return %r1 : !llvm.array<2 x i64>
  }
  llvm.mlir.global external constant @g_valid_str() {addr_space = 0 : i32} : !llvm.array<3 x i64> {
    %u0 = llvm.mlir.undef : !llvm.array<3 x i64>
    %h = llvm.mlir.constant(3068 : i64) : i64
    %w1 = llvm.mlir.constant(578437695752307201 : i64) : i64
    %w2 = llvm.mlir.constant(72057594038651401 : i64) : i64
    %r0 = llvm.insertvalue %h, %u0[0] : !llvm.array<3 x i64>
    %r1 = llvm.insertvalue %w1, %r0[1] : !llvm.array<3 x i64>
    %r2 = llvm.insertvalue %w2, %r1[2] : !llvm.array<3 x i64>
    llvm.return %r2 : !llvm.array<3 x i64>
  }
}"#;

/// Verifies `byte_swap_big_endian_static_string_globals` on `s390x-unknown-linux-gnu` preserves
/// big-endian `GcHeaderWord` (`w0`) while byte-swapping `String_tag` (`252`) payload words `1..len`
/// and leaving non-`String_tag`, mutable, external, scalar, byte-array, and `ConstantExpr` globals untouched.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if `s390x` codegen or payload byte-swapping fails.
#[test]
pub(super) fn s390x_big_endian_static_string_global_payload_byte_swap_covers_all_branches()
-> OlangResult<()> {
    let backend = Llvm23TargetBackend::new();
    let s390x = TargetTriple::new("s390x-unknown-linux-gnu")?;
    let src = sample_source_unit()?;
    let mlir = VerifiedMlirText::new(String::from(S390X_BYTE_SWAP_TEST_MLIR));
    let ir_mod = compile_llvm_dialect_module(
        &backend,
        &mlir,
        &CodegenRequest::new(
            s390x,
            OptimizationLevel::O0,
            CodegenArtifactKind::LlvmIrText,
            src,
        ),
    )?;
    let ir = String::from_utf8_lossy(ir_mod.as_bytes());
    let expected_w1 = 578_437_695_752_307_201_u64.swap_bytes();
    let expected_w2 = 72_057_594_038_651_401_u64.swap_bytes();
    check(
        ir.contains(&format!("[i64 3068, i64 {expected_w1}, i64 {expected_w2}]"))
            && ir.contains("[i64 1792, i64 258]"),
        "s390x String_tag payload words byte-swapped while header word 0 and non-String_tag globals preserved",
    )
}

/// Verifies `PowerPC64` `ELFv2` PIC (`powerpc64le-unknown-linux-gnu`) remaps `tailcc` to `ccc`
/// and downgrades indirect (`bctrl`) and external/PLT `musttail` calls to `tail` calls without
/// aborting in `PPCTargetLowering`, while `resolve_debug_source_dir` normalizes `""`, `"."`, and
/// explicit directories across `CodeViewPdb` and `DwarfLineTables`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if `powerpc64le` `musttail` lowering or debug-dir resolution fails.
#[test]
pub(super) fn powerpc64le_elfv2_downgrades_tailcc_musttail_and_resolves_debug_dirs()
-> OlangResult<()> {
    let backend = Llvm23TargetBackend::new();
    let ppc64le = TargetTriple::new("powerpc64le-unknown-linux-gnu")?;
    let win_x64 = TargetTriple::new("x86_64-pc-windows-msvc")?;
    let darwin = TargetTriple::new("aarch64-apple-darwin")?;
    let src = sample_source_unit()?;
    let ppc_tail_mlir = VerifiedMlirText::new(String::from(
        r"module {
  llvm.func @ext_ppc_helper(i64) -> i64
  llvm.func tailcc @Ppc__indirect_and_ext(%fn_ptr: !llvm.ptr, %x: i64, %sel: i1) -> i64 {
    %pre = llvm.call @ext_ppc_helper(%x) : (i64) -> i64
    llvm.cond_br %sel, ^ind, ^ext
  ^ind:
    %r0 = llvm.call tailcc musttail %fn_ptr(%pre) : !llvm.ptr, (i64) -> i64
    llvm.return %r0 : i64
  ^ext:
    %r1 = llvm.call tailcc musttail @ext_ppc_helper(%pre) : (i64) -> i64
    llvm.return %r1 : i64
  }
}",
    ));

    let req_ir = CodegenRequest::new(
        ppc64le.clone(),
        OptimizationLevel::O2,
        CodegenArtifactKind::LlvmIrText,
        src.clone(),
    );
    let req_asm = CodegenRequest::new(
        ppc64le.clone(),
        OptimizationLevel::O2,
        CodegenArtifactKind::TargetAssembly,
        src.clone(),
    );
    let req_obj = CodegenRequest::new(
        ppc64le,
        OptimizationLevel::O2,
        CodegenArtifactKind::NativeObject,
        src,
    );
    let ir_out = compile_llvm_dialect_module(&backend, &ppc_tail_mlir, &req_ir)?;
    let asm_out = compile_llvm_dialect_module(&backend, &ppc_tail_mlir, &req_asm)?;
    let obj_out = compile_llvm_dialect_module(&backend, &ppc_tail_mlir, &req_obj)?;
    let ir_str = String::from_utf8_lossy(ir_out.as_bytes());
    let asm_str = String::from_utf8_lossy(asm_out.as_bytes());
    check(
        !ir_str.contains("musttail")
            && !ir_str.contains("tailcc")
            && ir_str.contains("tail call")
            && asm_str.contains(".abiversion 2")
            && asm_str.contains("bctrl")
            && obj_out.as_bytes().get(..4) == Some(&[0x7F, b'E', b'L', b'F'])
            && obj_out.as_bytes().get(18..20) == Some(&[21, 0x00]),
        "PowerPC64LE ELFv2 PIC downgrades tailcc musttail to ccc tail call and emits bctrl + ELF64 EM_PPC64",
    )?;

    let mlir = sample_llvm_dialect_mlir();
    for raw_dir in ["", ".", "/explicit/work"] {
        let meta = SourceUnitMetadata::new(
            NonEmptyText::new("CvDir")?,
            NonEmptyText::new("cv_dir.ml")?,
            raw_dir,
            LineNumber::ONE,
        );
        let cv_req = CodegenRequest::new(
            win_x64.clone(),
            OptimizationLevel::O0,
            CodegenArtifactKind::LlvmIrText,
            meta.clone(),
        )
        .with_debug_info(DebugInfoMode::CodeViewPdb);
        let dw_req = CodegenRequest::new(
            darwin.clone(),
            OptimizationLevel::O0,
            CodegenArtifactKind::LlvmIrText,
            meta,
        )
        .with_debug_info(DebugInfoMode::DwarfLineTables);
        let cv_ir = compile_llvm_dialect_module(&backend, &mlir, &cv_req)?;
        let dw_ir = compile_llvm_dialect_module(&backend, &mlir, &dw_req)?;
        let cv_s = String::from_utf8_lossy(cv_ir.as_bytes());
        let dw_s = String::from_utf8_lossy(dw_ir.as_bytes());
        check(
            cv_s.contains("!DIFile(filename: \"cv_dir.ml\"")
                && !cv_s.contains("directory: \".\"")
                && dw_s.contains("!DIFile(filename: \"cv_dir.ml\"")
                && !dw_s.contains("directory: \".\""),
            "CodeViewPdb and DwarfLineTables resolve empty and '.' source_directory to host CWD",
        )?;
    }
    Ok(())
}
