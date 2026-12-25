// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Centralized fault-injection selector enums for MLIR and LLVM 23 backend branch verification.
//!
//! Consolidating all deterministic fault-injection mode enums inside `olang-error` guarantees
//! zero local `*Error` or `*Fault` enum declarations exist outside `crates/olang-error/` while
//! enabling 100% defensive C-API and mock backend error-branch coverage.

/// Deterministic fault-injection mode on `MeliorBackend` for 100% MLIR verification branch coverage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BuilderFault {
    /// Normal operation with zero injected faults.
    #[default]
    None,
    /// Simulate `melior::ir::Type::parse` failure during module construction.
    FailTypeParse,
    /// Simulate `OperationBuilder::build` failure during generic op construction.
    FailOpBuild,
    /// Simulate `Block::argument` / `Operation::result` value extraction failure.
    FailValExtract,
    /// Simulate `Operation::verify` failure on the assembled module.
    FailModuleVerify,
}

/// Deterministic fault-injection selector on `LlvmDialectBuilder` for 100% branch test coverage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LlvmBuilderFault {
    /// Normal operation with zero injected faults.
    #[default]
    None,
    /// Force `OperationBuilder::build` to return `Err` for operation error-path verification.
    FailOpBuild,
    /// Force `OperationRef::result` extraction to return `Err` via out-of-range result index.
    FailResultExtract,
}

/// Deterministic low-level C-API fault selector for exercising defensive LLVM/MLIR 23 FFI error branches.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BackendFault {
    /// Normal LLVM/MLIR 23 C-API execution.
    #[default]
    None,
    /// Simulate an empty host target triple from `LLVMGetDefaultTargetTriple`.
    EmptyHostTriple,
    /// Simulate failure of the MLIR `func`/`cf`/`arith`-to-`llvm` pre-translation pass manager.
    MlirConversionPassFailure,
    /// Simulate `LLVMCreateTargetMachine` returning a null pointer.
    NullTargetMachine,
    /// Pass an invalid pass pipeline name to `LLVMRunPasses` to trigger a real `LLVMErrorRef`.
    InvalidPassPipeline,
    /// Simulate `LLVMTargetMachineEmitToMemoryBuffer` failing with a null message pointer.
    EmitMemoryBufferFailure,
    /// Simulate non-UTF-8 bytes returned when decoding `.s` target assembly text.
    InvalidAssemblyUtf8,
}

/// Programmable failure stage injected into `MockLlvmTarget` for deterministic branch testing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MockCodegenFault {
    /// All stages succeed deterministically.
    #[default]
    None,
    /// Fail `LlvmTargetPort::host_target_triple` with [`crate::OlangError::LlvmCodegen`].
    HostTripleLookup,
    /// Fail target lookup during `LlvmTargetPort::translate_mlir_to_llvm`.
    TargetLookup,
    /// Fail `mlirTranslateModuleToLLVMIR` during `LlvmTargetPort::translate_mlir_to_llvm`.
    MlirToLlvmTranslation,
    /// Fail `LLVMRunPasses` during `LlvmTargetPort::run_llvm_passes`.
    PassPipeline,
    /// Fail `LLVMCreateTargetMachine` during `LlvmTargetPort::emit_machine_artifact`.
    TargetMachineCreation,
    /// Fail `LLVMTargetMachineEmitToMemoryBuffer` during `LlvmTargetPort::emit_machine_artifact`.
    ArtifactEmission,
}
