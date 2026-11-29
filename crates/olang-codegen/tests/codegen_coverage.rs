// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Unit and real LLVM 23 native codegen integration tests achieving 100.00% coverage for `olang-codegen`.

use std::collections::HashSet;
use std::path::Path;

use olang_codegen::{
    BackendFault, CodegenArtifactKind, CodegenOutput, CodegenRequest, ConstantClosureSummary,
    DebugInfoMode, ExportedSymbolSummary, FramePointerMode, InlineableFunctionSummary,
    Llvm23TargetBackend, LlvmTargetPort, MockCodegenFault, MockLlvmTarget, OCMX_MAGIC, OcmxSummary,
    SourceUnitMetadata, SymbolArity, compile_llvm_dialect_module, crate_id,
    initialize_llvm_23_targets, sha256_payload,
};
use olang_error::{OlangError, OlangResult};
use olang_mlir::VerifiedMlirText;
use olang_ports::fs::InMemoryFs;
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
    Ok(OcmxSummary {
        unit_name: UpperIdent::new("Counter")?,
        target_triple: TargetTriple::new("aarch64-apple-darwin")?,
        opt_level,
        exported_symbols: vec![
            ExportedSymbolSummary {
                ocaml_name: NonEmptyText::new("add")?,
                arity: arity2,
                direct_entry_symbol: NonEmptyText::new("camlCounter__add_2")?,
            },
            ExportedSymbolSummary {
                ocaml_name: NonEmptyText::new("(+)")?,
                arity: arity2,
                direct_entry_symbol: NonEmptyText::new("camlCounter__plus_2")?,
            },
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
    let arm64 = TargetTriple::new("arm64-apple-darwin")?;
    let x86_64 = TargetTriple::new("x86_64-unknown-linux-gnu")?;
    let riscv = TargetTriple::new("riscv64gc-unknown-linux-gnu")?;
    check(
        FramePointerMode::default() == FramePointerMode::AllFrames
            && FramePointerMode::default_for_target(&aarch64) == FramePointerMode::AllFrames
            && FramePointerMode::default_for_target(&arm64) == FramePointerMode::AllFrames
            && FramePointerMode::default_for_target(&x86_64) == FramePointerMode::AllFrames
            && FramePointerMode::default_for_target(&riscv) == FramePointerMode::OmitIfLeaf
            && FramePointerMode::AllFrames.llvm_attr_value() == "all"
            && FramePointerMode::OmitIfLeaf.llvm_attr_value() == "non-leaf",
        "frame pointer policies",
    )?;

    let mut fp_set = HashSet::new();
    let _ = fp_set.insert(clone_val(&FramePointerMode::AllFrames));
    let _ = fp_set.insert(FramePointerMode::OmitIfLeaf);
    check(fp_set.len() == 2, "fp hash")?;

    let src = sample_source_unit()?;
    check(
        src == clone_val(&src) && !format!("{src:?}").is_empty(),
        "src debug/eq",
    )?;

    for (opt, expected_pipe) in [
        (OptimizationLevel::O0, "default<O0>"),
        (OptimizationLevel::O1, "default<O1>"),
        (OptimizationLevel::O2, "default<O2>"),
        (OptimizationLevel::O3, "default<O3>"),
    ] {
        let req = CodegenRequest::new(
            aarch64.clone(),
            opt,
            CodegenArtifactKind::LlvmIrText,
            src.clone(),
        )
        .with_debug_info(DebugInfoMode::DwarfLineTables)
        .with_frame_pointer(FramePointerMode::OmitIfLeaf);
        check(
            req == clone_val(&req)
                && req.llvm_pass_pipeline() == expected_pipe
                && req.debug_info == DebugInfoMode::DwarfLineTables
                && req.frame_pointer == FramePointerMode::OmitIfLeaf
                && !format!("{req:?}").is_empty(),
            "request builder and pipeline",
        )?;
    }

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
            && backend_faults.len() == 2,
        "fault enum defaults",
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
        host,
        OptimizationLevel::O3,
        CodegenArtifactKind::NativeObject,
        src,
    );
    let obj_out = compile_llvm_dialect_module(&mock, &mlir, &req_obj)?;
    check(
        obj_out.as_bytes() == [0xDE, 0xAD, 0xBE, 0xEF]
            && mock.translate_call_count() == 4
            && mock.pass_call_count() == 4
            && mock.emit_call_count() == 4,
        "mock object & counters",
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

    let req_arm_asm = CodegenRequest::new(
        aarch64_darwin,
        OptimizationLevel::O2,
        CodegenArtifactKind::TargetAssembly,
        src.clone(),
    );
    let arm_asm = compile_llvm_dialect_module(&backend, &mlir, &req_arm_asm)?;
    let arm_asm_text = String::from_utf8_lossy(arm_asm.as_bytes());
    check(
        arm_asm_text.contains("x29") && arm_asm_text.contains("_ocaml_add"),
        "aarch64 assembly preserves x29 frame pointer even on leaf function at -O2",
    )?;

    let x86_linux = TargetTriple::new("x86_64-unknown-linux-gnu")?;
    let req_x86_asm = CodegenRequest::new(
        x86_linux,
        OptimizationLevel::O2,
        CodegenArtifactKind::TargetAssembly,
        src,
    );
    let x86_asm = compile_llvm_dialect_module(&backend, &mlir, &req_x86_asm)?;
    let x86_asm_text = String::from_utf8_lossy(x86_asm.as_bytes());
    check(
        x86_asm_text.contains("%rbp") && x86_asm_text.contains("ocaml_add"),
        "x86_64 assembly preserves %rbp frame pointer even on leaf function at -O2",
    )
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
        src,
    );
    let coff_obj = compile_llvm_dialect_module(&backend, &mlir, &coff_req)?;
    check(
        coff_obj.as_bytes().get(..2) == Some(&[0x64, 0x86]),
        "COFF AMD64 relocatable object machine magic (0x8664)",
    )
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
                && ir_str.contains("LineTablesOnly")
                && ir_str.contains("counter.ml")
                && ir_str.contains("!DISubprogram")
                && ir_str.contains("!DILocation"),
            "DWARF OCaml line-table metadata present in LLVM IR",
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
    check(
        backend
            .emit_machine_artifact(&translated, &req_valid)
            .is_err()
            && backend
                .emit_machine_artifact(&translated, &req_obj)
                .is_err(),
        "EmitMemoryBufferFailure fault on assembly and object emission",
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
    let bad_unit_payload =
        build_custom_ocmx_payload("lowercase", "aarch64-apple-darwin", 2, "add", 1);
    let bad_triple_payload = build_custom_ocmx_payload("Counter", "notatriple", 2, "add", 1);
    let bad_opt_payload =
        build_custom_ocmx_payload("Counter", "aarch64-apple-darwin", 99, "add", 1);
    let blank_sym_payload =
        build_custom_ocmx_payload("Counter", "aarch64-apple-darwin", 2, "   ", 1);
    let zero_arity_payload =
        build_custom_ocmx_payload("Counter", "aarch64-apple-darwin", 2, "add", 0);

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
        huge_count_payload.as_slice(),
    ] {
        let env = OcmxSummary::wrap_payload_with_header(raw_payload);
        check(
            OcmxSummary::decode_bytes(ocmx_path, &env).is_err(),
            "malformed .ocmx semantic payload must be rejected",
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

/// Builds a minimal raw `.ocmx` payload with customizable unit, triple, opt tag, symbol name, and arity.
///
/// # Arguments
/// * `unit` - Unit name candidate.
/// * `triple` - Target triple candidate.
/// * `opt_tag` - Raw optimization level byte tag.
/// * `sym_name` - Exported symbol name candidate.
/// * `arity` - Raw `u16` arity candidate.
///
/// # Returns
/// Raw `.ocmx` inner payload bytes.
fn build_custom_ocmx_payload(
    unit: &str,
    triple: &str,
    opt_tag: u8,
    sym_name: &str,
    arity: u16,
) -> Vec<u8> {
    let mut buf = Vec::new();
    push_str(&mut buf, unit);
    push_str(&mut buf, triple);
    buf.push(opt_tag);
    buf.extend_from_slice(&1_u32.to_le_bytes());
    push_str(&mut buf, sym_name);
    buf.extend_from_slice(&arity.to_le_bytes());
    push_str(&mut buf, "camlCounter__entry");
    buf.extend_from_slice(&0_u32.to_le_bytes());
    buf.extend_from_slice(&0_u32.to_le_bytes());
    buf
}
