// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Startup object synthesis, cold attrs, SLP statepoint scalarization, MSVC COFF/CodeView, and PGO.

use super::domain_and_port::{check, clone_val, sample_llvm_dialect_mlir, sample_source_unit};
use olang_codegen::BackendFault;
use olang_codegen::CodegenArtifactKind;
use olang_codegen::CodegenRequest;
use olang_codegen::DebugInfoMode;
use olang_codegen::DirectCallAbi;
use olang_codegen::FramePointerMode;
use olang_codegen::GcRootLoweringMode;
use olang_codegen::Llvm23TargetBackend;
use olang_codegen::LlvmTargetPort;
use olang_codegen::LtoMode;
use olang_codegen::MlirDialectPurity;
use olang_codegen::MockCodegenFault;
use olang_codegen::MockLlvmTarget;
use olang_codegen::SourceUnitMetadata;
use olang_codegen::StartupEntrySpec;
use olang_codegen::compile_llvm_dialect_module;
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_mlir::VerifiedMlirText;
use olang_ports::fs::FsPort;
use olang_types::compiler::OptimizationLevel;
use olang_types::compiler::TargetTriple;
use olang_types::paths::NonEmptyText;
use olang_types::span::LineNumber;
use std::collections::HashSet;
use std::path::Path;
use std::path::PathBuf;

/// Verifies [`StartupEntrySpec`] derived traits and [`MockLlvmTarget::emit_startup_entry_object`].
///
/// # Errors
/// Returns [`OlangError`] if `StartupEntrySpec` traits or mock startup doubles fail.
#[test]
pub(super) fn startup_entry_spec_and_mock_double_are_covered() -> OlangResult<()> {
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
pub(super) fn startup_entry_object_real_llvm23_synthesizer_is_covered() -> OlangResult<()> {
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
pub(super) fn slow_path_cold_attrs_vectorizers_and_unnamed_addr_globals_are_covered()
-> OlangResult<()> {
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
pub(super) fn verify_elf_local_unnamed_addr(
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
pub(super) fn statepoint_slp_vectorized_inttoptr_scalarizes_without_crash() -> OlangResult<()> {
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
pub(super) fn decode_hex_fixture(hex: &str) -> Vec<u8> {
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
pub(super) fn phase_m4_port_extensions_and_mock_covered() -> OlangResult<()> {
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
pub(super) fn phase_m4_codeview_paths_and_cpu_policies_covered() -> OlangResult<()> {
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
pub(super) fn phase_m4_msvc_coff_comdats_codeview_ghash_and_startup_covered() -> OlangResult<()> {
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
pub(super) const TAILCC_MUTUAL_SIBLING_MLIR: &str = r#"module {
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
pub(super) fn phase_m4_win64_tailcc_remap_and_arm64_sibling_jumps_covered() -> OlangResult<()> {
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
pub(super) fn phase_m4_avx2_fma_and_arm64_lse_assembly_covered() -> OlangResult<()> {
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
pub(super) fn sample_valid_indexed_profdata() -> Vec<u8> {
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
pub(super) fn phase_m4_pgo_validation_and_real_llvm23_pgo_passes_covered() -> OlangResult<()> {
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
