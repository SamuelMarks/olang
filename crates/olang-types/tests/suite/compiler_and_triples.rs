// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Coverage tests for `compiler/` pipeline modes, arena/bytecode/dynlib IDs, identifiers, and target triples.

use olang_error::OlangResult;
use olang_types::{
    AllocPlacement, ArrayStorageKind, ArtifactNamingConvention, BoundsCheckMode, BytecodeFuncIdx,
    BytecodeUnitIdx, CCompilerFlavor, ConstPoolIdx, EffectFusionKind, GcLeafStatus,
    LlvmCallingConv, LocalSlotIdx, MsvcCrtLinkage, NativeLinkerFlavor, ObjectContainerFormat,
    PgoMode, RawDynlibHandle, ScalarEqHint, StaticArchiverFlavor, TargetAbiEnv, TargetArchFamily,
    TargetCpuPolicy,
    compiler::{
        AttrName, ClassExprId, ClassTypeId, DriverOutputKind, ExprId, ExternalTypeTag,
        GcRootLoweringMode, LabelIdent, LowerIdent, ModExprId, ModTypeId, OperatorIdent,
        OptPassPipeline, OptimizationLevel, PatId, PolyVarName, SigItemId, SkolemId, StampId,
        StructItemId, SymbolId, TargetTriple, TypeExprId, TypeLevel, TypeVarId, UpperIdent,
    },
    paths::NonEmptyText,
};

use crate::common::{check_attr_enum_domain, check_ord_hash, clone_val, from_bool_check as check};

/// Exercises `compiler` optimization levels, output kinds, and pass pipelines.
///
/// # Errors
/// Returns an [`olang_error::OlangError`] on unexpected test results.
#[test]
fn compiler_modes_pipelines_triples_and_arena_ids_cover_all_branches() -> OlangResult<()> {
    for (flag, lvl) in [
        ("-O0", OptimizationLevel::O0),
        ("-O1", OptimizationLevel::O1),
        ("-O2", OptimizationLevel::O2),
        ("-O3", OptimizationLevel::O3),
    ] {
        let parsed = OptimizationLevel::from_cli_flag(flag)?;
        check(
            parsed == lvl
                && parsed == clone_val(&parsed)
                && parsed.as_cli_flag() == flag
                && !format!("{parsed:?}").is_empty(),
            "OptimizationLevel roundtrip",
        )?;
    }
    check(
        OptimizationLevel::O0 != OptimizationLevel::O3
            && OptimizationLevel::from_cli_flag("-O9").is_err(),
        "OptimizationLevel inequality and invalid flag",
    )?;

    let all_outputs = [
        DriverOutputKind::PreprocessedSource,
        DriverOutputKind::TokenDump,
        DriverOutputKind::UnparsedSource,
        DriverOutputKind::CompiledInterface,
        DriverOutputKind::HlomlMlir,
        DriverOutputKind::OmlMlir,
        DriverOutputKind::LlvmDialectMlir,
        DriverOutputKind::LlvmIrText,
        DriverOutputKind::NativeAssembly,
        DriverOutputKind::NativeObject,
        DriverOutputKind::NativeExecutable,
    ];
    for kind in &all_outputs {
        check(
            kind == &clone_val(kind) && !format!("{kind:?}").is_empty(),
            "DriverOutputKind clone/debug",
        )?;
    }
    check(
        DriverOutputKind::TokenDump != DriverOutputKind::NativeExecutable,
        "DriverOutputKind ne",
    )?;

    for (flag, pipe) in [
        ("--roundtrip", OptPassPipeline::RoundtripOnly),
        ("--hloml-canonicalize", OptPassPipeline::HlomlCanonicalize),
        ("--hloml-sroa-refs", OptPassPipeline::HlomlSroaRefs),
        ("--hloml-opt", OptPassPipeline::HlomlOptimize),
        ("--convert-hloml-to-oml", OptPassPipeline::ConvertHlomlToOml),
        ("--oml-opt", OptPassPipeline::OmlOptimize),
        ("--convert-oml-to-llvm", OptPassPipeline::ConvertOmlToLlvm),
        (
            "--convert-oml-to-llvm-statepoints",
            OptPassPipeline::ConvertOmlToLlvmStatepoints,
        ),
        (
            "--convert-oml-to-llvm-wasm",
            OptPassPipeline::ConvertOmlToLlvmWasm,
        ),
        ("--O2", OptPassPipeline::FullO2Pipeline),
    ] {
        let parsed = OptPassPipeline::from_cli_flag(flag)?;
        check(
            parsed == pipe && parsed == clone_val(&parsed) && !format!("{parsed:?}").is_empty(),
            "OptPassPipeline roundtrip",
        )?;
    }
    check(
        OptPassPipeline::RoundtripOnly != OptPassPipeline::FullO2Pipeline
            && OptPassPipeline::from_cli_flag("--bad").is_err(),
        "OptPassPipeline ne and err",
    )?;
    Ok(())
}

/// Exercises `GcRootLoweringMode` and `TargetTriple` validation across all valid and invalid branches.
///
/// # Errors
/// Returns an [`olang_error::OlangError`] on unexpected test results.
#[test]
fn compiler_gc_mode_and_target_triples_cover_all_branches() -> OlangResult<()> {
    use std::hash::{Hash as _, Hasher as _};

    let gc_def = GcRootLoweringMode::default();
    let gc_fb = GcRootLoweringMode::ShadowStackFallback;
    let gc_wasm = GcRootLoweringMode::WasmLinearShadowStack;
    let mut gc_hasher = std::collections::hash_map::DefaultHasher::new();
    gc_def.hash(&mut gc_hasher);
    gc_fb.hash(&mut gc_hasher);
    gc_wasm.hash(&mut gc_hasher);
    let _ = gc_hasher.finish();
    let t_wasm_gc = TargetTriple::new("wasm32-wasip1")?;
    let t_wasm64_elf = TargetTriple::new("wasm64-unknown-linux-gnu")?;
    let t_nat_gc = TargetTriple::new("x86_64-unknown-linux-gnu")?;
    let t_rv64_gc = TargetTriple::new("riscv64gc-unknown-linux-gnu")?;
    let t_s390x_gc = TargetTriple::new("s390x-unknown-linux-gnu")?;
    check(
        gc_def == GcRootLoweringMode::StatepointStackmaps
            && gc_def.uses_statepoints()
            && !gc_fb.uses_statepoints()
            && !gc_wasm.uses_statepoints()
            && GcRootLoweringMode::default_for_target(&t_wasm_gc) == gc_wasm
            && GcRootLoweringMode::default_for_target(&t_wasm64_elf) == gc_wasm
            && GcRootLoweringMode::default_for_target(&t_nat_gc) == gc_def
            && GcRootLoweringMode::default_for_target(&t_rv64_gc) == gc_def
            && GcRootLoweringMode::default_for_target(&t_s390x_gc) == gc_fb
            && gc_def == clone_val(&gc_def)
            && gc_def != gc_fb
            && gc_fb != gc_wasm
            && !format!("{gc_def:?}{gc_fb:?}{gc_wasm:?}").is_empty(),
        "GcRootLoweringMode traits",
    )?;

    let t_mac = TargetTriple::new("aarch64-apple-darwin")?;
    let t_lin = TargetTriple::new("x86_64-unknown-linux-gnu")?;
    let mut triple_hasher = std::collections::hash_map::DefaultHasher::new();
    t_mac.hash(&mut triple_hasher);
    let _ = triple_hasher.finish();
    check(
        t_mac.as_str() == "aarch64-apple-darwin"
            && t_mac == clone_val(&t_mac)
            && t_mac != t_lin
            && !format!("{t_mac:?}").is_empty(),
        "TargetTriple ok",
    )?;
    for bad_triple in [
        "",
        "aarch64",
        "-apple",
        "aarch64-",
        "aarch64--darwin",
        "aarch64 -darwin",
    ] {
        check(TargetTriple::new(bad_triple).is_err(), "bad TargetTriple")?;
    }
    Ok(())
}

/// Exercises `compiler` typed arena, bytecode, and dynlib index handles across ordering, hashing, equality, and `raw()`.
///
/// # Errors
/// Returns an [`olang_error::OlangError`] on unexpected test results.
#[test]
fn compiler_arena_id_handles_cover_all_branches() -> OlangResult<()> {
    check_ord_hash(&ExprId::new(0), &ExprId::new(1))?;
    check_ord_hash(&PatId::new(0), &PatId::new(1))?;
    check_ord_hash(&TypeExprId::new(0), &TypeExprId::new(1))?;
    check_ord_hash(&ModExprId::new(0), &ModExprId::new(1))?;
    check_ord_hash(&ModTypeId::new(0), &ModTypeId::new(1))?;
    check_ord_hash(&ClassExprId::new(0), &ClassExprId::new(1))?;
    check_ord_hash(&ClassTypeId::new(0), &ClassTypeId::new(1))?;
    check_ord_hash(&StructItemId::new(0), &StructItemId::new(1))?;
    check_ord_hash(&SigItemId::new(0), &SigItemId::new(1))?;
    check_ord_hash(&SymbolId::new(0), &SymbolId::new(1))?;
    check_ord_hash(&TypeVarId::new(0), &TypeVarId::new(1))?;
    check_ord_hash(&TypeLevel::ROOT, &TypeLevel::new(0).next_nested())?;
    check_ord_hash(&SkolemId::new(0), &SkolemId::new(1))?;
    check_ord_hash(&StampId::new(0), &StampId::new(1))?;
    check_ord_hash(&RawDynlibHandle::new(0), &RawDynlibHandle::new(7))?;
    check_ord_hash(&BytecodeUnitIdx::new(0), &BytecodeUnitIdx::new(1))?;
    check_ord_hash(&BytecodeFuncIdx::new(0), &BytecodeFuncIdx::new(1))?;
    check_ord_hash(&ConstPoolIdx::new(0), &ConstPoolIdx::new(1))?;
    check_ord_hash(&LocalSlotIdx::new(0), &LocalSlotIdx::new(1))?;
    check(
        ExprId::new(7).raw() == 7
            && PatId::new(7).raw() == 7
            && TypeExprId::new(7).raw() == 7
            && ModExprId::new(7).raw() == 7
            && ModTypeId::new(7).raw() == 7
            && ClassExprId::new(7).raw() == 7
            && ClassTypeId::new(7).raw() == 7
            && StructItemId::new(7).raw() == 7
            && SigItemId::new(7).raw() == 7
            && SymbolId::new(7).raw() == 7
            && TypeVarId::new(7).raw() == 7
            && TypeLevel::new(7).raw() == 7
            && SkolemId::new(7).raw() == 7
            && StampId::new(7).raw() == 7
            && RawDynlibHandle::new(0).is_null()
            && !RawDynlibHandle::new(7).is_null()
            && RawDynlibHandle::new(7).raw() == 7
            && BytecodeUnitIdx::new(7).raw() == 7
            && BytecodeFuncIdx::new(7).raw() == 7
            && ConstPoolIdx::new(7).raw() == 7
            && LocalSlotIdx::new(7).raw() == 7,
        "arena and bytecode/dynlib id raw() getters",
    )
}

/// Exercises OCaml 5.5.2 identifier, operator, external-type, and attribute newtypes.
///
/// # Errors
/// Returns an [`olang_error::OlangError`] on unexpected test results.
#[test]
fn compiler_ocaml55_identifiers_cover_all_branches() -> OlangResult<()> {
    let li_a = LowerIdent::new("alpha_1'")?;
    let li_u = LowerIdent::new("λ_step")?;
    let li_us = LowerIdent::new("_hidden")?;
    check(
        li_a.as_str() == "alpha_1'" && li_u.as_str() == "λ_step" && li_us.as_str() == "_hidden",
        "LowerIdent getters",
    )?;
    check_ord_hash(&li_a, &li_u)?;
    for bad_lo in ["", "_", "Upper", "9bad", "bad-char"] {
        check(LowerIdent::new(bad_lo).is_err(), "bad LowerIdent")?;
    }

    let up_a = UpperIdent::new("Alpha_1'")?;
    let up_b = UpperIdent::new("Beta")?;
    let up_unit = UpperIdent::unit_ctor();
    let up_nil = UpperIdent::nil_ctor();
    let up_cons = UpperIdent::cons_ctor();
    check(
        up_a.as_str() == "Alpha_1'"
            && up_unit.as_str() == "()"
            && up_nil.as_str() == "[]"
            && up_cons.as_str() == "( :: )",
        "UpperIdent as_str and special ctors",
    )?;
    check_ord_hash(&up_a, &up_b)?;
    for bad_up in ["", "lower", "Λreek", "A-bad"] {
        check(UpperIdent::new(bad_up).is_err(), "bad UpperIdent")?;
    }

    let lbl_a = LabelIdent::new("count")?;
    let lbl_b = LabelIdent::new("step")?;
    let round_lo = LowerIdent::from(lbl_a.clone());
    let round_lbl = LabelIdent::from(round_lo.clone());
    check(
        lbl_a.as_str() == "count" && round_lo.as_str() == "count" && round_lbl == lbl_a,
        "LabelIdent as_str and From roundtrip",
    )?;
    check_ord_hash(&lbl_a, &lbl_b)?;
    check(LabelIdent::new("_").is_err(), "bad LabelIdent")?;

    let pv_a = PolyVarName::new("Alpha_1'")?;
    let pv_b = PolyVarName::new("_low")?;
    check(pv_a.as_str() == "Alpha_1'", "PolyVarName as_str")?;
    check_ord_hash(&pv_a, &pv_b)?;
    for bad_pv in ["", "9tag", "Tag-bad"] {
        check(PolyVarName::new(bad_pv).is_err(), "bad PolyVarName")?;
    }

    let op_a = OperatorIdent::new("!+")?;
    let op_b = OperatorIdent::new("|+>")?;
    let op_let = OperatorIdent::new("let*")?;
    let op_and = OperatorIdent::new("and+")?;
    check(
        op_a.as_str() == "!+" && op_let.as_str() == "let*" && op_and.as_str() == "and+",
        "OperatorIdent as_str and let-ops",
    )?;
    check_ord_hash(&op_a, &op_b)?;
    for bad_op in ["", "x", "+a", "let", "and", "letbad", "andbad"] {
        check(OperatorIdent::new(bad_op).is_err(), "bad OperatorIdent")?;
    }

    let ext_a = ExternalTypeTag::new("c_gmp_mpz")?;
    let ext_b = ExternalTypeTag::new("c_sqlite_db")?;
    check(ext_a.as_str() == "c_gmp_mpz", "ExternalTypeTag as_str")?;
    check_ord_hash(&ext_a, &ext_b)?;
    check(ExternalTypeTag::new("   ").is_err(), "bad ExternalTypeTag")?;

    let at_a = AttrName::new("atomic.loc")?;
    let at_b = AttrName::new("unboxed")?;
    check(at_a.as_str() == "atomic.loc", "AttrName as_str")?;
    check_ord_hash(&at_a, &at_b)?;
    for bad_at in ["", ".lead", "trail.", "bad-seg"] {
        check(AttrName::new(bad_at).is_err(), "bad AttrName")?;
    }
    Ok(())
}

/// Exercises all six optimization and representation domain enums in `olang-types`.
///
/// # Errors
/// Returns an [`olang_error::OlangError`] on unexpected test results.
#[test]
fn optimization_and_representation_domain_enums_cover_all_branches() -> OlangResult<()> {
    check_attr_enum_domain(
        &[
            (ArrayStorageKind::GenericValue, "generic_value"),
            (ArrayStorageKind::UniformFloat64, "uniform_float64"),
        ],
        ArrayStorageKind::as_attr_str,
        ArrayStorageKind::from_attr_str,
    )?;

    check_attr_enum_domain(
        &[
            (BoundsCheckMode::Checked, "checked"),
            (BoundsCheckMode::ProvablyInBounds, "provably_in_bounds"),
            (BoundsCheckMode::ExplicitUnsafe, "explicit_unsafe"),
        ],
        BoundsCheckMode::as_attr_str,
        BoundsCheckMode::from_attr_str,
    )?;

    check_attr_enum_domain(
        &[
            (AllocPlacement::MinorHeap, "minor_heap"),
            (AllocPlacement::StackFrame, "stack_frame"),
        ],
        AllocPlacement::as_attr_str,
        AllocPlacement::from_attr_str,
    )?;

    check_attr_enum_domain(
        &[
            (EffectFusionKind::EffectFreeBody, "effect_free_body"),
            (
                EffectFusionKind::OneShotTailResumptive,
                "one_shot_tail_resumptive",
            ),
            (EffectFusionKind::GeneralFiber, "general_fiber"),
        ],
        EffectFusionKind::as_attr_str,
        EffectFusionKind::from_attr_str,
    )?;

    check_attr_enum_domain(
        &[
            (GcLeafStatus::GcLeaf, "gc_leaf"),
            (GcLeafStatus::MayTriggerGc, "may_trigger_gc"),
        ],
        GcLeafStatus::as_attr_str,
        GcLeafStatus::from_attr_str,
    )?;

    check_attr_enum_domain(
        &[
            (ScalarEqHint::GenericVal, "generic_val"),
            (ScalarEqHint::ImmediateScalar, "immediate_scalar"),
        ],
        ScalarEqHint::as_attr_str,
        ScalarEqHint::from_attr_str,
    )
}

/// Exercises `TargetArchFamily`, `ObjectContainerFormat`, `TargetAbiEnv`, `LlvmCallingConv`,
/// and `MsvcCrtLinkage` attribute roundtrips.
///
/// # Errors
/// Returns an [`olang_error::OlangError`] on unexpected test results.
#[test]
fn target_arch_format_and_abi_attr_enums_cover_all_branches() -> OlangResult<()> {
    check_attr_enum_domain(
        &[
            (TargetArchFamily::X86_64, "x86_64"),
            (TargetArchFamily::Aarch64, "aarch64"),
            (TargetArchFamily::Riscv64, "riscv64"),
            (TargetArchFamily::Wasm32, "wasm32"),
            (TargetArchFamily::Wasm64, "wasm64"),
            (TargetArchFamily::Other, "other"),
        ],
        TargetArchFamily::as_attr_str,
        TargetArchFamily::from_attr_str,
    )?;
    check_attr_enum_domain(
        &[
            (ObjectContainerFormat::MachO, "macho"),
            (ObjectContainerFormat::Elf, "elf"),
            (ObjectContainerFormat::CoffPe, "coff_pe"),
            (ObjectContainerFormat::Wasm, "wasm"),
        ],
        ObjectContainerFormat::as_attr_str,
        ObjectContainerFormat::from_attr_str,
    )?;
    check_attr_enum_domain(
        &[
            (TargetAbiEnv::PosixSysV, "posix_sysv"),
            (TargetAbiEnv::AppleDarwin, "apple_darwin"),
            (TargetAbiEnv::WindowsMsvc, "windows_msvc"),
            (TargetAbiEnv::WindowsGnu, "windows_gnu"),
            (TargetAbiEnv::WasiPreview1, "wasi_p1"),
            (TargetAbiEnv::WasiPreview1Threads, "wasi_p1_threads"),
            (TargetAbiEnv::WasiPreview2, "wasi_p2"),
            (TargetAbiEnv::WasmFreestanding, "wasm_freestanding"),
        ],
        TargetAbiEnv::as_attr_str,
        TargetAbiEnv::from_attr_str,
    )?;
    check_attr_enum_domain(
        &[
            (LlvmCallingConv::Ccc, "ccc"),
            (LlvmCallingConv::TailCc, "tailcc"),
            (LlvmCallingConv::FastCc, "fastcc"),
            (LlvmCallingConv::Win64Cc, "win64cc"),
        ],
        LlvmCallingConv::as_attr_str,
        LlvmCallingConv::from_attr_str,
    )?;
    check_attr_enum_domain(
        &[
            (MsvcCrtLinkage::DynamicMd, "md"),
            (MsvcCrtLinkage::StaticMt, "mt"),
        ],
        MsvcCrtLinkage::as_attr_str,
        MsvcCrtLinkage::from_attr_str,
    )
}

/// Exercises `CCompilerFlavor`, `StaticArchiverFlavor`, `NativeLinkerFlavor`, and
/// `ArtifactNamingConvention` attribute roundtrips.
///
/// # Errors
/// Returns an [`olang_error::OlangError`] on unexpected test results.
#[test]
fn toolchain_flavor_and_naming_attr_enums_cover_all_branches() -> OlangResult<()> {
    check_attr_enum_domain(
        &[
            (CCompilerFlavor::PosixCc, "posix_cc"),
            (CCompilerFlavor::MsvcCl, "msvc_cl"),
            (CCompilerFlavor::ClangCl, "clang_cl"),
            (CCompilerFlavor::WasiClang, "wasi_clang"),
            (
                CCompilerFlavor::FreestandingWasmClang,
                "freestanding_wasm_clang",
            ),
        ],
        CCompilerFlavor::as_attr_str,
        CCompilerFlavor::from_attr_str,
    )?;
    check_attr_enum_domain(
        &[
            (StaticArchiverFlavor::PosixAr, "posix_ar"),
            (StaticArchiverFlavor::LlvmAr, "llvm_ar"),
            (StaticArchiverFlavor::LlvmLib, "llvm_lib"),
            (StaticArchiverFlavor::MsvcLibExe, "msvc_lib_exe"),
        ],
        StaticArchiverFlavor::as_attr_str,
        StaticArchiverFlavor::from_attr_str,
    )?;
    check_attr_enum_domain(
        &[
            (NativeLinkerFlavor::MachODirectLd, "macho_direct_ld"),
            (NativeLinkerFlavor::PosixCcDriver, "posix_cc_driver"),
            (NativeLinkerFlavor::LldLinkCoff, "lld_link_coff"),
            (NativeLinkerFlavor::MsvcLinkExe, "msvc_link_exe"),
            (NativeLinkerFlavor::WasmLd, "wasm_ld"),
            (NativeLinkerFlavor::WasmComponentLd, "wasm_component_ld"),
        ],
        NativeLinkerFlavor::as_attr_str,
        NativeLinkerFlavor::from_attr_str,
    )?;
    check_attr_enum_domain(
        &[
            (ArtifactNamingConvention::Posix, "posix"),
            (ArtifactNamingConvention::WindowsMsvc, "windows_msvc"),
            (ArtifactNamingConvention::Wasm, "wasm"),
        ],
        ArtifactNamingConvention::as_attr_str,
        ArtifactNamingConvention::from_attr_str,
    )
}

/// Exercises native `TargetTriple` classification, `LlvmCallingConv` syntax, and `MsvcCrtLinkage`.
///
/// # Errors
/// Returns an [`olang_error::OlangError`] on unexpected test results.
#[test]
fn target_triple_classification_and_artifact_naming_cover_all_branches() -> OlangResult<()> {
    check(
        LlvmCallingConv::default() == LlvmCallingConv::Ccc
            && LlvmCallingConv::Ccc.mlir_attr_syntax() == "#llvm.cconv<ccc>"
            && LlvmCallingConv::TailCc.mlir_attr_syntax() == "#llvm.cconv<tailcc>"
            && LlvmCallingConv::FastCc.mlir_attr_syntax() == "#llvm.cconv<fastcc>"
            && LlvmCallingConv::Win64Cc.mlir_attr_syntax() == "#llvm.cconv<win64cc>",
        "LlvmCallingConv default and mlir_attr_syntax",
    )?;

    check(
        MsvcCrtLinkage::default() == MsvcCrtLinkage::DynamicMd
            && MsvcCrtLinkage::DynamicMd.cl_flag() == "/MD"
            && MsvcCrtLinkage::StaticMt.cl_flag() == "/MT"
            && MsvcCrtLinkage::from_cli_value("md")? == MsvcCrtLinkage::DynamicMd
            && MsvcCrtLinkage::from_cli_value("/MD")? == MsvcCrtLinkage::DynamicMd
            && MsvcCrtLinkage::from_cli_value("mt")? == MsvcCrtLinkage::StaticMt
            && MsvcCrtLinkage::from_cli_value("/MT")? == MsvcCrtLinkage::StaticMt
            && MsvcCrtLinkage::from_cli_value("bad").is_err(),
        "MsvcCrtLinkage flags and CLI parser",
    )?;

    let native_cases = [
        (
            "x86_64-pc-windows-msvc",
            TargetArchFamily::X86_64,
            TargetAbiEnv::WindowsMsvc,
            ObjectContainerFormat::CoffPe,
            ArtifactNamingConvention::WindowsMsvc,
        ),
        (
            "amd64-pc-windows-gnu",
            TargetArchFamily::X86_64,
            TargetAbiEnv::WindowsGnu,
            ObjectContainerFormat::CoffPe,
            ArtifactNamingConvention::WindowsMsvc,
        ),
        (
            "aarch64-pc-windows-msvc",
            TargetArchFamily::Aarch64,
            TargetAbiEnv::WindowsMsvc,
            ObjectContainerFormat::CoffPe,
            ArtifactNamingConvention::WindowsMsvc,
        ),
        (
            "arm64-apple-ios",
            TargetArchFamily::Aarch64,
            TargetAbiEnv::AppleDarwin,
            ObjectContainerFormat::MachO,
            ArtifactNamingConvention::Posix,
        ),
        (
            "arm64e-pc-darwin",
            TargetArchFamily::Aarch64,
            TargetAbiEnv::AppleDarwin,
            ObjectContainerFormat::MachO,
            ArtifactNamingConvention::Posix,
        ),
        (
            "riscv64gc-unknown-linux-gnu",
            TargetArchFamily::Riscv64,
            TargetAbiEnv::PosixSysV,
            ObjectContainerFormat::Elf,
            ArtifactNamingConvention::Posix,
        ),
        (
            "sparc64-unknown-linux-gnu",
            TargetArchFamily::Other,
            TargetAbiEnv::PosixSysV,
            ObjectContainerFormat::Elf,
            ArtifactNamingConvention::Posix,
        ),
    ];
    for &(raw, exp_arch, exp_abi, exp_fmt, exp_naming) in &native_cases {
        let t = TargetTriple::new(raw)?;
        check(
            !t.is_wasm()
                && t.arch_family() == exp_arch
                && t.abi_env() == exp_abi
                && t.object_format() == exp_fmt
                && t.artifact_naming() == exp_naming,
            "Native TargetTriple classification",
        )?;
    }
    Ok(())
}

/// Exercises WebAssembly `TargetTriple` classification across WASI Preview 1/2, threads, freestanding, and Memory64.
///
/// # Errors
/// Returns an [`olang_error::OlangError`] on unexpected test results.
#[test]
fn wasm_target_triple_classification_covers_all_branches() -> OlangResult<()> {
    let wasm_cases = [
        (
            "wasm32-unknown-wasi",
            TargetArchFamily::Wasm32,
            TargetAbiEnv::WasiPreview1,
        ),
        (
            "wasm32-wasip1",
            TargetArchFamily::Wasm32,
            TargetAbiEnv::WasiPreview1,
        ),
        (
            "wasm32-wasip1-threads",
            TargetArchFamily::Wasm32,
            TargetAbiEnv::WasiPreview1Threads,
        ),
        (
            "wasm32-wasip2",
            TargetArchFamily::Wasm32,
            TargetAbiEnv::WasiPreview2,
        ),
        (
            "wasm32-unknown-unknown",
            TargetArchFamily::Wasm32,
            TargetAbiEnv::WasmFreestanding,
        ),
        (
            "wasm32-custom-threads",
            TargetArchFamily::Wasm32,
            TargetAbiEnv::WasmFreestanding,
        ),
        (
            "wasm64-unknown-unknown",
            TargetArchFamily::Wasm64,
            TargetAbiEnv::WasmFreestanding,
        ),
    ];
    for &(raw, exp_arch, exp_abi) in &wasm_cases {
        let t = TargetTriple::new(raw)?;
        check(
            t.is_wasm()
                && t.arch_family() == exp_arch
                && t.abi_env() == exp_abi
                && t.object_format() == ObjectContainerFormat::Wasm
                && t.artifact_naming() == ArtifactNamingConvention::Wasm,
            "WASM TargetTriple classification",
        )?;
    }
    Ok(())
}

/// Exercises `ArtifactNamingConvention`, `TargetCpuPolicy`, and `PgoMode` traits and helpers.
///
/// # Errors
/// Returns an [`olang_error::OlangError`] on unexpected test results.
#[test]
fn target_cpu_policy_and_pgo_mode_cover_all_branches() -> OlangResult<()> {
    use std::hash::{Hash as _, Hasher as _};
    use std::path::PathBuf;

    let posix_nm = ArtifactNamingConvention::Posix;
    let msvc_nm = ArtifactNamingConvention::WindowsMsvc;
    let wasm_nm = ArtifactNamingConvention::Wasm;
    check(
        posix_nm.object_extension() == "o"
            && posix_nm.assembly_extension() == "s"
            && posix_nm.static_lib_prefix() == "lib"
            && posix_nm.static_lib_extension() == "a"
            && posix_nm.executable_extension().is_empty()
            && posix_nm.default_executable_name() == "a.out"
            && posix_nm.runtime_static_lib_filename() == "libolang_rt.a"
            && posix_nm.format_static_lib_filename("olang_stdlib_ff") == "libolang_stdlib_ff.a"
            && msvc_nm.object_extension() == "obj"
            && msvc_nm.assembly_extension() == "asm"
            && msvc_nm.static_lib_prefix().is_empty()
            && msvc_nm.static_lib_extension() == "lib"
            && msvc_nm.executable_extension() == "exe"
            && msvc_nm.default_executable_name() == "a.exe"
            && msvc_nm.runtime_static_lib_filename() == "olang_rt.lib"
            && msvc_nm.format_static_lib_filename("olang_stdlib_ff") == "olang_stdlib_ff.lib"
            && wasm_nm.object_extension() == "o"
            && wasm_nm.assembly_extension() == "s"
            && wasm_nm.static_lib_prefix() == "lib"
            && wasm_nm.static_lib_extension() == "a"
            && wasm_nm.executable_extension() == "wasm"
            && wasm_nm.default_executable_name() == "a.wasm"
            && wasm_nm.runtime_static_lib_filename() == "libolang_rt.a"
            && wasm_nm.format_static_lib_filename("olang_stdlib_ff") == "libolang_stdlib_ff.a",
        "ArtifactNamingConvention extensions and filenames",
    )?;

    let cpu_policies = [
        (TargetCpuPolicy::default(), "generic"),
        (TargetCpuPolicy::X86_64V3Avx2Fma, "x86-64-v3"),
        (TargetCpuPolicy::Arm64NeonLse, "arm64-neon-lse"),
        (
            TargetCpuPolicy::WasmSimd128TailCall,
            "wasm-simd128-tailcall",
        ),
        (TargetCpuPolicy::WasmRelaxedSimd, "wasm-relaxed-simd"),
        (TargetCpuPolicy::HostNative, "host-native"),
        (
            TargetCpuPolicy::ExplicitCpu(NonEmptyText::new("znver5")?),
            "znver5",
        ),
    ];
    for (idx, (pol, expected_tok)) in cpu_policies.iter().enumerate() {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        pol.hash(&mut h);
        let _ = h.finish();
        check(
            pol.cache_key_token() == *expected_tok
                && pol == &clone_val(pol)
                && !format!("{pol:?}").is_empty(),
            "TargetCpuPolicy traits and cache_key_token",
        )?;
        for (other_idx, (other_pol, _)) in cpu_policies.iter().enumerate() {
            if idx != other_idx {
                check(pol != other_pol, "TargetCpuPolicy distinct variants ne")?;
            }
        }
    }

    let pgo_modes = [
        PgoMode::default(),
        PgoMode::InstrumentGenerate(None),
        PgoMode::InstrumentGenerate(Some(PathBuf::from("pgo-dir"))),
        PgoMode::ProfileUse(PathBuf::from("merged.profdata")),
    ];
    for (idx, mode) in pgo_modes.iter().enumerate() {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        mode.hash(&mut h);
        let _ = h.finish();
        check(
            mode == &clone_val(mode) && !format!("{mode:?}").is_empty(),
            "PgoMode traits",
        )?;
        for (other_idx, other_mode) in pgo_modes.iter().enumerate() {
            if idx != other_idx {
                check(mode != other_mode, "PgoMode distinct variants ne")?;
            }
        }
    }
    Ok(())
}
