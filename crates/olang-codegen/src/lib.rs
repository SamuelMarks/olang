// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! LLVM 23 native target backend, frame pointers, DWARF debug info, and `.ocmx` summaries.
//!
//! Implements Milestone 12 (`02B_TODO_PLAN.md`) behind the hexagonal [`port::LlvmTargetPort`]
//! boundary, pairing a deterministic fault-injecting [`port::MockLlvmTarget`] with the real
//! LLVM/MLIR 23 C-API [`llvm_backend::Llvm23TargetBackend`] and the SHA-256-verified
//! [`ocmx::OcmxSummary`] cross-module optimization codec.

/// Production LLVM 23 C-API target backend, `PassBuilder` runner, DWARF builder, and object emitter.
#[cfg(all(feature = "llvm-backend", not(target_arch = "wasm32")))]
pub mod llvm_backend;
/// Deterministic `.ocmx` cross-module optimization summary binary codec and roundtrip verifier.
pub mod ocmx;
/// Hexagonal [`LlvmTargetPort`] trait, domain configuration types, and [`MockLlvmTarget`] test double.
pub mod port;

#[cfg(all(feature = "llvm-backend", not(target_arch = "wasm32")))]
pub use llvm_backend::{
    LLVM_INDEXED_PROFDATA_MAGIC, Llvm23TargetBackend, ReusableMlirTranslationContext,
    initialize_llvm_23_targets, normalize_bitcode_triple, normalize_codeview_source_path,
    normalize_llvm_target_triple, resolve_cpu_and_features_strings, validate_pgo_profdata,
};
pub use ocmx::{
    ConstantClosureSummary, CrossModuleInlineMode, DirectCallAbi, ExactArity,
    ExportedSymbolSummary, ImportedOcmxTable, InlinableHlomlSnippet, InlineableFunctionSummary,
    MAX_FUNCTOR_INLINEABLE_HLOML_OPS, MAX_INLINEABLE_HLOML_OPS, OCMX_MAGIC, OcmxArtifactCache,
    OcmxClassLayout, OcmxClassMethod, OcmxExportSymbol, OcmxScalarAbi, OcmxSummary,
    OcmxUnboxedWorkerSig, PurityFlag, SymbolArity, UncurriedSymbolName, candidate_ocmx_filenames,
    classify_hloml_fn_purity, sha256_payload,
};
pub use olang_error::BackendFault;
pub use port::{
    CodegenArtifactKind, CodegenOptions, CodegenOutput, CodegenRequest, DebugInfoMode,
    FramePointerMode, FunctionLineMap, GcRootLoweringMode, InstructionLineMapping, LlvmIrModule,
    LlvmTargetPort, LtoMode, MAX_REGISTERED_FUNCTION_LINE_MAPS, MlirDialectPurity,
    MockCodegenFault, MockLlvmTarget, ObjectContainerFormat, PgoMode, PointerBitWidth,
    RtOptionalSubsystem, SourceUnitMetadata, StartupBinaryFormat, StartupEntrySpec,
    StartupRuntimeMode, TargetArchFamily, TargetCpuPolicy, WasmExecModel, WasmFeatureFlag,
    WasmFeatureSet, WasmStartupCrtMode, WasmStartupEffectsMode, compile_llvm_dialect_module,
    lookup_lowered_function_lines, register_lowered_function_lines,
    target_supports_llvm_statepoints,
};

/// Returns the canonical Cargo package identifier for [`olang_codegen`](crate).
///
/// # Returns
/// Static `"olang-codegen"` package identifier string.
#[must_use]
pub const fn crate_id() -> &'static str {
    "olang-codegen"
}
