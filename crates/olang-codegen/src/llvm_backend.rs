// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Production [`Llvm23TargetBackend`] implementing [`LlvmTargetPort`] over LLVM/MLIR 23 C APIs.
//!
//! Translates verified MLIR `llvm` (and `func`/`cf`/`arith` + `llvm`) dialect modules via
//! `mlirTranslateModuleToLLVMIR`, configures target data layouts and PIC relocation, attaches
//! `"frame-pointer"` function attributes (`"all"` / `"non-leaf"`), synthesizes OCaml DWARF v4
//! debug line tables (`-g`), executes LLVM 23 new `PassManager` pipelines (`LLVMRunPasses`), and
//! emits `.ll`, `.s`, and `.o` (Mach-O, ELF, COFF) machine artifacts.

use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, CString, c_char, c_uint};
use std::mem::ManuallyDrop;
use std::path::Path;
use std::sync::{Mutex, Once, OnceLock};

use mlir_sys::{
    LLVMAddAttributeAtIndex, LLVMAddFunction, LLVMAddGlobal, LLVMAppendBasicBlockInContext,
    LLVMArrayType2, LLVMBool, LLVMBuildBr, LLVMBuildCall2, LLVMBuildCondBr,
    LLVMBuildExtractElement, LLVMBuildICmp, LLVMBuildInsertElement, LLVMBuildIntToPtr,
    LLVMBuildLoad2, LLVMBuildRet, LLVMBuildRetVoid, LLVMBuildStore, LLVMBuildUnreachable,
    LLVMBuilderRef, LLVMConstArray2, LLVMConstInt, LLVMConstStructInContext, LLVMContextCreate,
    LLVMContextDispose, LLVMContextRef, LLVMCreateBuilderInContext, LLVMCreateEnumAttribute,
    LLVMDIBuilderRef, LLVMDeleteFunction, LLVMDisposeBuilder, LLVMDisposeMemoryBuffer,
    LLVMDisposeMessage, LLVMDisposeModule, LLVMFunctionType, LLVMGetBufferSize, LLVMGetBufferStart,
    LLVMGetCalledValue, LLVMGetElementType, LLVMGetEnumAttributeKindForName,
    LLVMGetFirstBasicBlock, LLVMGetFirstFunction, LLVMGetFirstGlobal, LLVMGetFirstInstruction,
    LLVMGetModuleContext, LLVMGetNamedFunction, LLVMGetNextBasicBlock, LLVMGetNextFunction,
    LLVMGetNextGlobal, LLVMGetNextInstruction, LLVMGetNumOperands, LLVMGetOperand, LLVMGetParam,
    LLVMGetPoison, LLVMGetSection, LLVMGetTypeKind, LLVMGetValueName2, LLVMGetVectorSize,
    LLVMInstructionEraseFromParent, LLVMInt1TypeInContext, LLVMInt8TypeInContext,
    LLVMInt32TypeInContext, LLVMInt64TypeInContext, LLVMIntPredicate_LLVMIntNE, LLVMIsAAllocaInst,
    LLVMIsACallInst, LLVMIsAIntToPtrInst, LLVMIsAPHINode, LLVMIsAReturnInst, LLVMIsDeclaration,
    LLVMIsGlobalConstant, LLVMMemoryBufferRef, LLVMModuleCreateWithNameInContext,
    LLVMModuleFlagBehavior_LLVMModuleFlagBehaviorWarning, LLVMModuleRef, LLVMPointerTypeInContext,
    LLVMPositionBuilderAtEnd, LLVMPositionBuilderBefore, LLVMPrintModuleToString,
    LLVMReplaceAllUsesWith, LLVMSetAlignment, LLVMSetDataLayout, LLVMSetGlobalConstant,
    LLVMSetInitializer, LLVMSetSection, LLVMSetSourceFileName, LLVMSetTarget,
    LLVMStructTypeInContext, LLVMTypeKind_LLVMVectorTypeKind, LLVMTypeOf, LLVMValueAsMetadata,
    LLVMVoidTypeInContext, MlirBlock, MlirContext, MlirLocation, MlirLogicalResult, MlirModule,
    MlirOperation, MlirPassManager, MlirStringRef, mlirBlockGetFirstOperation,
    mlirBlockGetNextInRegion, mlirContextAppendDialectRegistry, mlirContextCreate,
    mlirContextDestroy, mlirCreateConversionArithToLLVMConversionPass,
    mlirCreateConversionConvertControlFlowToLLVMPass, mlirCreateConversionConvertFuncToLLVMPass,
    mlirCreateConversionReconcileUnrealizedCastsPass, mlirDialectHandleInsertDialect,
    mlirDialectHandleLoadDialect, mlirDialectRegistryCreate, mlirDialectRegistryDestroy,
    mlirGetDialectHandle__arith__, mlirGetDialectHandle__cf__, mlirGetDialectHandle__func__,
    mlirGetDialectHandle__llvm__, mlirIdentifierStr, mlirLocationCallSiteGetCallee,
    mlirLocationCallSiteGetCaller, mlirLocationFileLineColRangeGetFilename,
    mlirLocationFileLineColRangeGetStartColumn, mlirLocationFileLineColRangeGetStartLine,
    mlirLocationIsACallSite, mlirLocationIsAFileLineColRange, mlirModuleCreateParse,
    mlirModuleDestroy, mlirModuleGetBody, mlirModuleGetContext, mlirModuleGetOperation,
    mlirOperationGetAttributeByName, mlirOperationGetLocation, mlirOperationGetName,
    mlirOperationGetNextInBlock, mlirOperationGetRegion, mlirPassManagerAddOwnedPass,
    mlirPassManagerCreate, mlirPassManagerDestroy, mlirPassManagerRunOnOp, mlirRegionGetFirstBlock,
    mlirRegisterAllLLVMTranslations, mlirStringAttrGetValue, mlirTranslateModuleToLLVMIR,
};
use olang_error::{OlangError, OlangResult};
use olang_mlir::VerifiedMlirText;
use olang_ports::fs::{FsPort, StdFs};
use olang_types::compiler::{
    ObjectContainerFormat, OptimizationLevel, PgoMode, PointerBitWidth, TargetAbiEnv,
    TargetArchFamily, TargetCpuPolicy, TargetTriple, WasmExecModel, WasmFeatureSet,
};
use olang_types::span::LineNumber;

use crate::port::{
    CodegenArtifactKind, CodegenOutput, CodegenRequest, DebugInfoMode, FramePointerMode,
    FunctionLineMap, GcRootLoweringMode, LlvmIrModule, LlvmIrModuleInner, LlvmTargetPort, LtoMode,
    MlirDialectPurity, RtOptionalSubsystem, StartupBinaryFormat, StartupEntrySpec,
    StartupRuntimeMode, WasmStartupCrtMode, WasmStartupEffectsMode, lookup_lowered_function_lines,
    target_supports_llvm_statepoints,
};

/// LLVM 23 target, pass-builder, error, and DWARF C-API declarations not re-exported by `mlir-sys`.
mod ffi {
    use std::ffi::{c_char, c_int, c_uint};

    use mlir_sys::{
        LLVMAttributeRef, LLVMBool, LLVMContextRef, LLVMDIBuilderRef, LLVMMemoryBufferRef,
        LLVMMetadataRef, LLVMModuleRef, LLVMValueRef,
    };

    /// Opaque LLVM target descriptor (`struct LLVMTarget`).
    #[repr(C)]
    pub(super) struct LLVMTarget {
        /// Zero-sized private field preventing value construction in Rust.
        _priv: [u8; 0],
    }

    /// Pointer to an LLVM target descriptor.
    pub(super) type LLVMTargetRef = *mut LLVMTarget;

    /// Opaque LLVM target machine instance (`struct LLVMOpaqueTargetMachine`).
    #[repr(C)]
    pub(super) struct LLVMOpaqueTargetMachine {
        /// Zero-sized private field preventing value construction in Rust.
        _priv: [u8; 0],
    }

    /// Pointer to an LLVM target machine.
    pub(super) type LLVMTargetMachineRef = *mut LLVMOpaqueTargetMachine;

    /// Opaque LLVM target machine options handle (`struct LLVMOpaqueTargetMachineOptions`).
    #[repr(C)]
    pub(super) struct LLVMOpaqueTargetMachineOptions {
        /// Zero-sized private field preventing value construction in Rust.
        _priv: [u8; 0],
    }

    /// Pointer to LLVM target machine creation options.
    pub(super) type LLVMTargetMachineOptionsRef = *mut LLVMOpaqueTargetMachineOptions;

    /// Opaque LLVM COMDAT group handle (`struct LLVMComdat`).
    #[repr(C)]
    pub(super) struct LLVMComdat {
        /// Zero-sized private field preventing value construction in Rust.
        _priv: [u8; 0],
    }

    /// Pointer to an LLVM COMDAT descriptor.
    pub(super) type LLVMComdatRef = *mut LLVMComdat;

    /// Opaque LLVM target data layout descriptor (`struct LLVMOpaqueTargetData`).
    #[repr(C)]
    pub(super) struct LLVMOpaqueTargetData {
        /// Zero-sized private field preventing value construction in Rust.
        _priv: [u8; 0],
    }

    /// Pointer to an LLVM target data layout descriptor.
    pub(super) type LLVMTargetDataRef = *mut LLVMOpaqueTargetData;

    /// Opaque LLVM 23 new `PassManager` options handle (`struct LLVMOpaquePassBuilderOptions`).
    #[repr(C)]
    pub(super) struct LLVMOpaquePassBuilderOptions {
        /// Zero-sized private field preventing value construction in Rust.
        _priv: [u8; 0],
    }

    /// Pointer to LLVM 23 `PassBuilder` options.
    pub(super) type LLVMPassBuilderOptionsRef = *mut LLVMOpaquePassBuilderOptions;

    /// Opaque `llvm::Error` C-API handle (`struct LLVMOpaqueError`).
    #[repr(C)]
    pub(super) struct LLVMOpaqueError {
        /// Zero-sized private field preventing value construction in Rust.
        _priv: [u8; 0],
    }

    /// Pointer to a fallible `llvm::Error` instance (null denotes `Error::success()`).
    pub(super) type LLVMErrorRef = *mut LLVMOpaqueError;

    /// Opaque LLVM 23 `DbgRecord` C-API handle (`struct LLVMOpaqueDbgRecord`).
    #[repr(C)]
    pub(super) struct LLVMOpaqueDbgRecord {
        /// Zero-sized private field preventing value construction in Rust.
        _priv: [u8; 0],
    }

    /// Pointer to an LLVM 23 `DbgRecord` (`#dbg_value` / `#dbg_declare`).
    pub(super) type LLVMDbgRecordRef = *mut LLVMOpaqueDbgRecord;

    /// `LLVMRelocStatic` discriminant (`1`) from `llvm-c/TargetMachine.h`.
    pub(super) const LLVM_RELOC_STATIC: c_uint = 1;

    /// `LLVMRelocPIC` discriminant (`2`) from `llvm-c/TargetMachine.h`.
    pub(super) const LLVM_RELOC_PIC: c_uint = 2;

    /// `LLVMCodeModelDefault` discriminant (`0`) from `llvm-c/TargetMachine.h`.
    pub(super) const LLVM_CODE_MODEL_DEFAULT: c_uint = 0;

    /// `LLVMAssemblyFile` discriminant (`0`) from `llvm-c/TargetMachine.h`.
    pub(super) const LLVM_ASSEMBLY_FILE: c_uint = 0;

    /// `LLVMObjectFile` discriminant (`1`) from `llvm-c/TargetMachine.h`.
    pub(super) const LLVM_OBJECT_FILE: c_uint = 1;

    /// `LLVMDWARFSourceLanguageOCaml` discriminant (`26`) from `llvm-c/DebugInfo.h`.
    pub(super) const LLVM_DWARF_SOURCE_LANGUAGE_OCAML: c_uint = 26;

    /// `LLVMDWARFEmissionFull` discriminant (`1`) from `llvm-c/DebugInfo.h`.
    pub(super) const LLVM_DWARF_EMISSION_FULL: c_uint = 1;

    /// DWARF `DW_ATE_signed` base-type encoding (`0x05`) for 64-bit tagged OCaml words.
    pub(super) const DW_ATE_SIGNED: c_uint = 0x05;

    /// `LLVMTailCallKindTail` discriminant (`1`) from `llvm-c/Core.h`.
    pub(super) const LLVM_TAIL_CALL_KIND_TAIL: c_uint = 1;

    /// `LLVMTailCallKindMustTail` discriminant (`2`) from `llvm-c/Core.h`.
    pub(super) const LLVM_TAIL_CALL_KIND_MUSTTAIL: c_uint = 2;

    /// `LLVMTailCallKindNoTail` discriminant (`3`) from `llvm-c/Core.h`.
    pub(super) const LLVM_TAIL_CALL_KIND_NOTAIL: c_uint = 3;

    /// `LLVMAttributeFunctionIndex` (`(unsigned)-1`) for call-site and function attributes.
    pub(super) const LLVM_ATTRIBUTE_FUNCTION_INDEX: c_uint = c_uint::MAX;

    /// `LLVMExternalLinkage` discriminant (`0`) from `llvm-c/Core.h`.
    pub(super) const LLVM_EXTERNAL_LINKAGE: c_uint = 0;

    /// `LLVMLinkOnceAnyLinkage` discriminant (`2`) from `llvm-c/Core.h`.
    pub(super) const LLVM_LINK_ONCE_ANY_LINKAGE: c_uint = 2;

    /// `LLVMLinkOnceODRLinkage` discriminant (`3`) from `llvm-c/Core.h`.
    pub(super) const LLVM_LINK_ONCE_ODR_LINKAGE: c_uint = 3;

    /// `LLVMWeakAnyLinkage` discriminant (`5`) from `llvm-c/Core.h`.
    pub(super) const LLVM_WEAK_ANY_LINKAGE: c_uint = 5;

    /// `LLVMWeakODRLinkage` discriminant (`6`) from `llvm-c/Core.h`.
    pub(super) const LLVM_WEAK_ODR_LINKAGE: c_uint = 6;

    /// `LLVMInternalLinkage` discriminant (`8`) from `llvm-c/Core.h`.
    pub(super) const LLVM_INTERNAL_LINKAGE: c_uint = 8;

    /// `LLVMPrivateLinkage` discriminant (`9`) from `llvm-c/Core.h`.
    pub(super) const LLVM_PRIVATE_LINKAGE: c_uint = 9;

    /// `LLVMExternalWeakLinkage` discriminant (`12`) from `llvm-c/Core.h`.
    pub(super) const LLVM_EXTERNAL_WEAK_LINKAGE: c_uint = 12;

    /// `LLVMLocalUnnamedAddr` discriminant (`1`) from `llvm-c/Core.h`.
    pub(super) const LLVM_LOCAL_UNNAMED_ADDR: c_uint = 1;

    /// `LLVMGlobalUnnamedAddr` discriminant (`2`) from `llvm-c/Core.h`.
    pub(super) const LLVM_GLOBAL_UNNAMED_ADDR: c_uint = 2;

    /// `LLVMAnyComdatSelectionKind` discriminant (`0`) from `llvm-c/Comdat.h`.
    pub(super) const LLVM_ANY_COMDAT_SELECTION_KIND: c_uint = 0;

    /// `LLVMNoDeduplicateComdatSelectionKind` discriminant (`3`) from `llvm-c/Comdat.h`.
    pub(super) const LLVM_NO_DEDUPLICATE_COMDAT_SELECTION_KIND: c_uint = 3;

    /// `LLVMCCallConv` discriminant (`0`) from `llvm-c/Core.h`.
    pub(super) const LLVM_C_CALL_CONV: c_uint = 0;

    /// `LLVMGHCCallConv` discriminant (`10`) from `llvm-c/Core.h`.
    pub(super) const LLVM_GHC_CALL_CONV: c_uint = 10;

    /// `LLVMTailCallConv` discriminant (`18`) from `llvm-c/Core.h`.
    pub(super) const LLVM_TAIL_CALL_CONV: c_uint = 18;

    unsafe extern "C" {
        /// Initializes `AArch64` target info in the global LLVM target registry.
        pub(super) fn LLVMInitializeAArch64TargetInfo();
        /// Initializes `AArch64` target machine support.
        pub(super) fn LLVMInitializeAArch64Target();
        /// Initializes `AArch64` MC layer descriptors.
        pub(super) fn LLVMInitializeAArch64TargetMC();
        /// Initializes `AArch64` assembly & object streamer printer.
        pub(super) fn LLVMInitializeAArch64AsmPrinter();
        /// Initializes `AArch64` inline assembly parser.
        pub(super) fn LLVMInitializeAArch64AsmParser();

        /// Initializes `X86` (`x86_64` / `i686`) target info in the global LLVM target registry.
        pub(super) fn LLVMInitializeX86TargetInfo();
        /// Initializes `X86` target machine support.
        pub(super) fn LLVMInitializeX86Target();
        /// Initializes `X86` MC layer descriptors.
        pub(super) fn LLVMInitializeX86TargetMC();
        /// Initializes `X86` assembly & object streamer printer.
        pub(super) fn LLVMInitializeX86AsmPrinter();
        /// Initializes `X86` inline assembly parser.
        pub(super) fn LLVMInitializeX86AsmParser();

        /// Initializes `RISCV` target info in the global LLVM target registry.
        pub(super) fn LLVMInitializeRISCVTargetInfo();
        /// Initializes `RISCV` target machine support.
        pub(super) fn LLVMInitializeRISCVTarget();
        /// Initializes `RISCV` MC layer descriptors.
        pub(super) fn LLVMInitializeRISCVTargetMC();
        /// Initializes `RISCV` assembly & object streamer printer.
        pub(super) fn LLVMInitializeRISCVAsmPrinter();
        /// Initializes `RISCV` inline assembly parser.
        pub(super) fn LLVMInitializeRISCVAsmParser();

        /// Initializes `WebAssembly` (`wasm32` / `wasm64`) target info in the global LLVM target registry.
        pub(super) fn LLVMInitializeWebAssemblyTargetInfo();
        /// Initializes `WebAssembly` target machine support.
        pub(super) fn LLVMInitializeWebAssemblyTarget();
        /// Initializes `WebAssembly` MC layer descriptors.
        pub(super) fn LLVMInitializeWebAssemblyTargetMC();
        /// Initializes `WebAssembly` assembly & object streamer printer.
        pub(super) fn LLVMInitializeWebAssemblyAsmPrinter();
        /// Initializes `WebAssembly` inline assembly parser.
        pub(super) fn LLVMInitializeWebAssemblyAsmParser();

        /// Initializes `SystemZ` (`s390x`) target info in the global LLVM target registry.
        pub(super) fn LLVMInitializeSystemZTargetInfo();
        /// Initializes `SystemZ` (`s390x`) target machine support.
        pub(super) fn LLVMInitializeSystemZTarget();
        /// Initializes `SystemZ` (`s390x`) MC layer descriptors.
        pub(super) fn LLVMInitializeSystemZTargetMC();
        /// Initializes `SystemZ` (`s390x`) assembly & object streamer printer.
        pub(super) fn LLVMInitializeSystemZAsmPrinter();
        /// Initializes `SystemZ` (`s390x`) inline assembly parser.
        pub(super) fn LLVMInitializeSystemZAsmParser();

        /// Initializes `PowerPC` (`powerpc64le` / `ppc64le`) target info in the global LLVM target registry.
        pub(super) fn LLVMInitializePowerPCTargetInfo();
        /// Initializes `PowerPC` (`powerpc64le` / `ppc64le`) target machine support.
        pub(super) fn LLVMInitializePowerPCTarget();
        /// Initializes `PowerPC` (`powerpc64le` / `ppc64le`) MC layer descriptors.
        pub(super) fn LLVMInitializePowerPCTargetMC();
        /// Initializes `PowerPC` (`powerpc64le` / `ppc64le`) assembly & object streamer printer.
        pub(super) fn LLVMInitializePowerPCAsmPrinter();
        /// Initializes `PowerPC` (`powerpc64le` / `ppc64le`) inline assembly parser.
        pub(super) fn LLVMInitializePowerPCAsmParser();

        /// Returns a heap-allocated default host target triple string (dispose via `LLVMDisposeMessage`).
        pub(super) fn LLVMGetDefaultTargetTriple() -> *mut c_char;

        /// Returns a heap-allocated host CPU microarchitecture name (dispose via `LLVMDisposeMessage`).
        pub(super) fn LLVMGetHostCPUName() -> *mut c_char;

        /// Returns a heap-allocated comma-separated host CPU feature string (dispose via `LLVMDisposeMessage`).
        pub(super) fn LLVMGetHostCPUFeatures() -> *mut c_char;

        /// Looks up a registered `LLVMTargetRef` matching `Triple`.
        pub(super) fn LLVMGetTargetFromTriple(
            Triple: *const c_char,
            T: *mut LLVMTargetRef,
            ErrorMessage: *mut *mut c_char,
        ) -> LLVMBool;

        /// Allocates an `LLVMTargetMachineOptionsRef` option bag (`llvm-c/TargetMachine.h`).
        pub(super) fn LLVMCreateTargetMachineOptions() -> LLVMTargetMachineOptionsRef;

        /// Disposes an `LLVMTargetMachineOptionsRef` allocated by [`LLVMCreateTargetMachineOptions`].
        pub(super) fn LLVMDisposeTargetMachineOptions(Options: LLVMTargetMachineOptionsRef);

        /// Sets the target CPU string on `Options`.
        pub(super) fn LLVMTargetMachineOptionsSetCPU(
            Options: LLVMTargetMachineOptionsRef,
            CPU: *const c_char,
        );

        /// Sets the comma-separated target feature string on `Options`.
        pub(super) fn LLVMTargetMachineOptionsSetFeatures(
            Options: LLVMTargetMachineOptionsRef,
            Features: *const c_char,
        );

        /// Sets the `LLVMCodeGenOptLevel` on `Options`.
        pub(super) fn LLVMTargetMachineOptionsSetCodeGenOptLevel(
            Options: LLVMTargetMachineOptionsRef,
            Level: c_uint,
        );

        /// Sets the `LLVMRelocMode` on `Options`.
        pub(super) fn LLVMTargetMachineOptionsSetRelocMode(
            Options: LLVMTargetMachineOptionsRef,
            Reloc: c_uint,
        );

        /// Sets the `LLVMCodeModel` on `Options`.
        pub(super) fn LLVMTargetMachineOptionsSetCodeModel(
            Options: LLVMTargetMachineOptionsRef,
            CodeModel: c_uint,
        );

        /// Creates a configured `LLVMTargetMachineRef` from `Options`.
        pub(super) fn LLVMCreateTargetMachineWithOptions(
            T: LLVMTargetRef,
            Triple: *const c_char,
            Options: LLVMTargetMachineOptionsRef,
        ) -> LLVMTargetMachineRef;

        /// Destroys an `LLVMTargetMachineRef` created by [`LLVMCreateTargetMachineWithOptions`].
        pub(super) fn LLVMDisposeTargetMachine(T: LLVMTargetMachineRef);

        /// Creates an `LLVMTargetDataRef` describing `T`'s ABI data layout.
        pub(super) fn LLVMCreateTargetDataLayout(T: LLVMTargetMachineRef) -> LLVMTargetDataRef;

        /// Copies the string representation of `TD` (dispose via `LLVMDisposeMessage`).
        pub(super) fn LLVMCopyStringRepOfTargetData(TD: LLVMTargetDataRef) -> *mut c_char;

        /// Destroys an `LLVMTargetDataRef`.
        pub(super) fn LLVMDisposeTargetData(TD: LLVMTargetDataRef);

        /// Emits assembly (`LLVM_ASSEMBLY_FILE`) or object bytes (`LLVM_OBJECT_FILE`) to a memory buffer.
        pub(super) fn LLVMTargetMachineEmitToMemoryBuffer(
            T: LLVMTargetMachineRef,
            M: LLVMModuleRef,
            codegen: c_uint,
            ErrorMessage: *mut *mut c_char,
            OutMemBuf: *mut LLVMMemoryBufferRef,
        ) -> LLVMBool;

        /// Serializes `M` as LLVM bitcode into a newly allocated `LLVMMemoryBufferRef` (`llvm-c/BitWriter.h`).
        pub(super) fn LLVMWriteBitcodeToMemoryBuffer(M: LLVMModuleRef) -> LLVMMemoryBufferRef;

        /// Allocates default options for the LLVM 23 new `PassManager` (`LLVMRunPasses`).
        pub(super) fn LLVMCreatePassBuilderOptions() -> LLVMPassBuilderOptionsRef;

        /// Enables or disables `LoopVectorizePass` in the LLVM 23 new `PassManager`.
        pub(super) fn LLVMPassBuilderOptionsSetLoopVectorization(
            Options: LLVMPassBuilderOptionsRef,
            LoopVectorization: LLVMBool,
        );

        /// Enables or disables `SLPVectorizerPass` in the LLVM 23 new `PassManager`.
        pub(super) fn LLVMPassBuilderOptionsSetSLPVectorization(
            Options: LLVMPassBuilderOptionsRef,
            SLPVectorization: LLVMBool,
        );

        /// Enables or disables `LoopUnrollPass` in the LLVM 23 new `PassManager`.
        pub(super) fn LLVMPassBuilderOptionsSetLoopUnrolling(
            Options: LLVMPassBuilderOptionsRef,
            LoopUnrolling: LLVMBool,
        );

        /// Disposes `LLVMPassBuilderOptionsRef` allocated by [`LLVMCreatePassBuilderOptions`].
        pub(super) fn LLVMDisposePassBuilderOptions(Options: LLVMPassBuilderOptionsRef);

        /// Queries the `LLVMLinkage` discriminant of `Global`.
        pub(super) fn LLVMGetLinkage(Global: LLVMValueRef) -> c_uint;

        /// Sets the `LLVMLinkage` discriminant on `Global`.
        pub(super) fn LLVMSetLinkage(Global: LLVMValueRef, Linkage: c_uint);

        /// Sets the `LLVMUnnamedAddr` mode (`LLVM_GLOBAL_UNNAMED_ADDR`, etc.) on `Global`.
        pub(super) fn LLVMSetUnnamedAddress(Global: LLVMValueRef, UnnamedAddr: c_uint);

        /// Runs a new-PassManager pipeline (`"default<O2>"`, etc.) over `M`.
        pub(super) fn LLVMRunPasses(
            M: LLVMModuleRef,
            Passes: *const c_char,
            TM: LLVMTargetMachineRef,
            Options: LLVMPassBuilderOptionsRef,
        ) -> LLVMErrorRef;

        /// Consumes `Err` and returns its owned C error message (dispose via [`LLVMDisposeErrorMessage`]).
        pub(super) fn LLVMGetErrorMessage(Err: LLVMErrorRef) -> *mut c_char;

        /// Frees an error string returned by [`LLVMGetErrorMessage`].
        pub(super) fn LLVMDisposeErrorMessage(ErrMsg: *mut c_char);

        /// Queries the GC strategy string (`"statepoint-example"`) attached to `Fn`, or `NULL` if unset.
        pub(super) fn LLVMGetGC(Fn: LLVMValueRef) -> *const c_char;

        /// Attaches a target-dependent string attribute (`"frame-pointer"="all"`) to `Fn`.
        pub(super) fn LLVMAddTargetDependentFunctionAttr(
            Fn: LLVMValueRef,
            A: *const c_char,
            V: *const c_char,
        );

        /// Downcasts `Val` to a `CallInst` (`NULL` if `Val` is not a `CallInst`).
        pub(super) fn LLVMIsACallInst(Val: LLVMValueRef) -> LLVMValueRef;

        /// Queries the `LLVMTailCallKind` (`0` = None, `1` = Tail, `2` = `MustTail`, `3` = `NoTail`) of `CallInst`.
        pub(super) fn LLVMGetTailCallKind(CallInst: LLVMValueRef) -> c_uint;

        /// Sets the `LLVMTailCallKind` (`0` = None, `1` = Tail, `2` = `MustTail`, `3` = `NoTail`) of `CallInst`.
        pub(super) fn LLVMSetTailCallKind(CallInst: LLVMValueRef, kind: c_uint);

        /// Downcasts `Val` to an `IntrinsicInst` (`NULL` if `Val` is not an LLVM intrinsic call).
        pub(super) fn LLVMIsAIntrinsicInst(Val: LLVMValueRef) -> LLVMValueRef;

        /// Creates a context-owned string `LLVMAttributeRef` (`"gc-leaf-function"`).
        pub(super) fn LLVMCreateStringAttribute(
            C: LLVMContextRef,
            K: *const c_char,
            KLength: c_uint,
            V: *const c_char,
            VLength: c_uint,
        ) -> LLVMAttributeRef;

        /// Attaches `A` at attribute slot `Idx` on call instruction `C`.
        pub(super) fn LLVMAddCallSiteAttribute(C: LLVMValueRef, Idx: c_uint, A: LLVMAttributeRef);

        /// Looks up or creates a named `LLVMComdatRef` in `M` (`llvm-c/Comdat.h`).
        pub(super) fn LLVMGetOrInsertComdat(M: LLVMModuleRef, Name: *const c_char)
        -> LLVMComdatRef;

        /// Attaches COMDAT group `C` to global/function `V`.
        pub(super) fn LLVMSetComdat(V: LLVMValueRef, C: LLVMComdatRef);

        /// Sets the `LLVMComdatSelectionKind` conflict-resolution mode on `C`.
        pub(super) fn LLVMSetComdatSelectionKind(C: LLVMComdatRef, Kind: c_uint);

        /// Queries the `LLVMCallConv` discriminant of function `Fn`.
        pub(super) fn LLVMGetFunctionCallConv(Fn: LLVMValueRef) -> c_uint;

        /// Sets the `LLVMCallConv` discriminant on function `Fn`.
        pub(super) fn LLVMSetFunctionCallConv(Fn: LLVMValueRef, CC: c_uint);

        /// Queries the `LLVMCallConv` discriminant of call instruction `Instr`.
        pub(super) fn LLVMGetInstructionCallConv(Instr: LLVMValueRef) -> c_uint;

        /// Sets the `LLVMCallConv` discriminant on call instruction `Instr`.
        pub(super) fn LLVMSetInstructionCallConv(Instr: LLVMValueRef, CC: c_uint);

        /// Parses LLVM global `cl::opt` command-line flags (`-pgo-test-profile-file=<path>`).
        pub(super) fn LLVMParseCommandLineOptions(
            argc: c_int,
            argv: *const *const c_char,
            Overview: *const c_char,
        );

        /// Returns the current LLVM debug metadata schema version (`3`).
        pub(super) fn LLVMDebugMetadataVersion() -> c_uint;

        /// Creates a DWARF `DIBuilder` bound to `M`.
        pub(super) fn LLVMCreateDIBuilder(M: LLVMModuleRef) -> LLVMDIBuilderRef;

        /// Finalizes all temporary DWARF metadata nodes constructed by `Builder`.
        pub(super) fn LLVMDIBuilderFinalize(Builder: LLVMDIBuilderRef);

        /// Destroys a `DIBuilder` created by [`LLVMCreateDIBuilder`].
        pub(super) fn LLVMDisposeDIBuilder(Builder: LLVMDIBuilderRef);

        /// Creates a DWARF `DIFile` metadata descriptor.
        pub(super) fn LLVMDIBuilderCreateFile(
            Builder: LLVMDIBuilderRef,
            Filename: *const c_char,
            FilenameLen: usize,
            Directory: *const c_char,
            DirectoryLen: usize,
        ) -> LLVMMetadataRef;

        /// Creates the top-level DWARF `DICompileUnit` metadata node on `Builder`.
        pub(super) fn LLVMDIBuilderCreateCompileUnit(
            Builder: LLVMDIBuilderRef,
            Lang: c_uint,
            FileRef: LLVMMetadataRef,
            Producer: *const c_char,
            ProducerLen: usize,
            isOptimized: LLVMBool,
            Flags: *const c_char,
            FlagsLen: usize,
            RuntimeVer: c_uint,
            SplitName: *const c_char,
            SplitNameLen: usize,
            Kind: c_uint,
            DWOId: c_uint,
            SplitDebugInlining: LLVMBool,
            DebugInfoForProfiling: LLVMBool,
            SysRoot: *const c_char,
            SysRootLen: usize,
            SDK: *const c_char,
            SDKLen: usize,
        ) -> LLVMMetadataRef;

        /// Creates a `DISubroutineType` metadata node for DWARF subprogram entries.
        pub(super) fn LLVMDIBuilderCreateSubroutineType(
            Builder: LLVMDIBuilderRef,
            File: LLVMMetadataRef,
            ParameterTypes: *mut LLVMMetadataRef,
            NumParameterTypes: c_uint,
            Flags: c_uint,
        ) -> LLVMMetadataRef;

        /// Creates a `DISubprogram` metadata node describing a defined function.
        pub(super) fn LLVMDIBuilderCreateFunction(
            Builder: LLVMDIBuilderRef,
            Scope: LLVMMetadataRef,
            Name: *const c_char,
            NameLen: usize,
            LinkageName: *const c_char,
            LinkageNameLen: usize,
            File: LLVMMetadataRef,
            LineNo: c_uint,
            Ty: LLVMMetadataRef,
            IsLocalToUnit: LLVMBool,
            IsDefinition: LLVMBool,
            ScopeLine: c_uint,
            Flags: c_uint,
            IsOptimized: LLVMBool,
        ) -> LLVMMetadataRef;

        /// Attaches a `DISubprogram` metadata node (`SP`) to `Func`.
        pub(super) fn LLVMSetSubprogram(Func: LLVMValueRef, SP: LLVMMetadataRef);

        /// Creates a `DILocation` source coordinate scoped to `Scope`.
        pub(super) fn LLVMDIBuilderCreateDebugLocation(
            Ctx: LLVMContextRef,
            Line: c_uint,
            Column: c_uint,
            Scope: LLVMMetadataRef,
            InlinedAt: LLVMMetadataRef,
        ) -> LLVMMetadataRef;

        /// Attaches `Loc` (`!dbg`) to instruction `Inst`.
        pub(super) fn LLVMInstructionSetDebugLoc(Inst: LLVMValueRef, Loc: LLVMMetadataRef);

        /// Returns the number of formal parameters on function `Fn`.
        pub(super) fn LLVMCountParams(Fn: LLVMValueRef) -> c_uint;

        /// Looks up string attribute `K` at index `Idx` on function `F` (`NULL` if absent).
        pub(super) fn LLVMGetStringAttributeAtIndex(
            F: LLVMValueRef,
            Idx: c_uint,
            K: *const c_char,
            KLen: c_uint,
        ) -> LLVMAttributeRef;

        /// Borrows the UTF-8 value bytes and length of string attribute `A`.
        pub(super) fn LLVMGetStringAttributeValue(
            A: LLVMAttributeRef,
            Length: *mut c_uint,
        ) -> *const c_char;

        /// Removes string attribute `K` at index `Idx` from function `F`.
        pub(super) fn LLVMRemoveStringAttributeAtIndex(
            F: LLVMValueRef,
            Idx: c_uint,
            K: *const c_char,
            KLen: c_uint,
        );

        /// Switches `M` onto or off of LLVM 23's `DbgRecord` (`#dbg_value`) debug info format.
        pub(super) fn LLVMSetIsNewDbgInfoFormat(M: LLVMModuleRef, UseNewFormat: LLVMBool);

        /// Creates a DWARF `DIBasicType` descriptor (e.g. 64-bit `ocaml_word`).
        pub(super) fn LLVMDIBuilderCreateBasicType(
            Builder: LLVMDIBuilderRef,
            Name: *const c_char,
            NameLen: usize,
            SizeInBits: u64,
            Encoding: c_uint,
            Flags: c_uint,
        ) -> LLVMMetadataRef;

        /// Creates a DWARF `DIDerivedType` `DW_TAG_typedef` descriptor (e.g. `ocaml_value`).
        pub(super) fn LLVMDIBuilderCreateTypedef(
            Builder: LLVMDIBuilderRef,
            Type: LLVMMetadataRef,
            Name: *const c_char,
            NameLen: usize,
            File: LLVMMetadataRef,
            LineNo: c_uint,
            Scope: LLVMMetadataRef,
            AlignInBits: u32,
        ) -> LLVMMetadataRef;

        /// Creates a DWARF `DIExpression` descriptor.
        pub(super) fn LLVMDIBuilderCreateExpression(
            Builder: LLVMDIBuilderRef,
            Addr: *mut u64,
            Length: usize,
        ) -> LLVMMetadataRef;

        /// Creates a DWARF `DILocalVariable` parameter descriptor (`argNo >= 1`).
        pub(super) fn LLVMDIBuilderCreateParameterVariable(
            Builder: LLVMDIBuilderRef,
            Scope: LLVMMetadataRef,
            Name: *const c_char,
            NameLen: usize,
            ArgNo: c_uint,
            File: LLVMMetadataRef,
            LineNo: c_uint,
            Ty: LLVMMetadataRef,
            AlwaysPreserve: LLVMBool,
            Flags: c_uint,
        ) -> LLVMMetadataRef;

        /// Creates a DWARF `DILocalVariable` auto local-variable descriptor.
        pub(super) fn LLVMDIBuilderCreateAutoVariable(
            Builder: LLVMDIBuilderRef,
            Scope: LLVMMetadataRef,
            Name: *const c_char,
            NameLen: usize,
            File: LLVMMetadataRef,
            LineNo: c_uint,
            Ty: LLVMMetadataRef,
            AlwaysPreserve: LLVMBool,
            Flags: c_uint,
            AlignInBits: u32,
        ) -> LLVMMetadataRef;

        /// Inserts a `#dbg_value` `DbgRecord` immediately before instruction `Instr`.
        pub(super) fn LLVMDIBuilderInsertDbgValueRecordBefore(
            Builder: LLVMDIBuilderRef,
            Val: LLVMValueRef,
            VarInfo: LLVMMetadataRef,
            Expr: LLVMMetadataRef,
            DebugLoc: LLVMMetadataRef,
            Instr: LLVMValueRef,
        ) -> LLVMDbgRecordRef;
    }
}

/// Thread-safe one-time LLVM 23 target registry initialization guard.
static INIT_LLVM_23_TARGETS: Once = Once::new();

/// Initializes `AArch64`, `X86`, `RISCV`, `WebAssembly`, `SystemZ`, and `PowerPC` LLVM 23 targets once.
pub fn initialize_llvm_23_targets() {
    INIT_LLVM_23_TARGETS.call_once(|| {
        // SAFETY: Invoked inside `std::sync::Once::call_once`, guaranteeing serialized one-time
        // global registration of built-in LLVM 23 target backends before any concurrent lookup.
        unsafe {
            ffi::LLVMInitializeAArch64TargetInfo();
            ffi::LLVMInitializeAArch64Target();
            ffi::LLVMInitializeAArch64TargetMC();
            ffi::LLVMInitializeAArch64AsmPrinter();
            ffi::LLVMInitializeAArch64AsmParser();

            ffi::LLVMInitializeX86TargetInfo();
            ffi::LLVMInitializeX86Target();
            ffi::LLVMInitializeX86TargetMC();
            ffi::LLVMInitializeX86AsmPrinter();
            ffi::LLVMInitializeX86AsmParser();

            ffi::LLVMInitializeRISCVTargetInfo();
            ffi::LLVMInitializeRISCVTarget();
            ffi::LLVMInitializeRISCVTargetMC();
            ffi::LLVMInitializeRISCVAsmPrinter();
            ffi::LLVMInitializeRISCVAsmParser();

            ffi::LLVMInitializeWebAssemblyTargetInfo();
            ffi::LLVMInitializeWebAssemblyTarget();
            ffi::LLVMInitializeWebAssemblyTargetMC();
            ffi::LLVMInitializeWebAssemblyAsmPrinter();
            ffi::LLVMInitializeWebAssemblyAsmParser();

            ffi::LLVMInitializeSystemZTargetInfo();
            ffi::LLVMInitializeSystemZTarget();
            ffi::LLVMInitializeSystemZTargetMC();
            ffi::LLVMInitializeSystemZAsmPrinter();
            ffi::LLVMInitializeSystemZAsmParser();

            ffi::LLVMInitializePowerPCTargetInfo();
            ffi::LLVMInitializePowerPCTarget();
            ffi::LLVMInitializePowerPCTargetMC();
            ffi::LLVMInitializePowerPCAsmPrinter();
            ffi::LLVMInitializePowerPCAsmParser();
        }
    });
}

/// RAII owner of a verified non-null `LLVMContextRef` and `LLVMModuleRef` pair.
pub(crate) struct OwnedLlvmModule {
    /// Owning LLVM 23 context (`module` MUST be disposed before `context`).
    pub(crate) context: LLVMContextRef,
    /// Translated/optimized LLVM 23 module living inside `context`.
    pub(crate) module: LLVMModuleRef,
}

impl std::fmt::Debug for OwnedLlvmModule {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OwnedLlvmModule").finish_non_exhaustive()
    }
}

impl Drop for OwnedLlvmModule {
    fn drop(&mut self) {
        // SAFETY: `OwnedLlvmModule` is constructed exclusively from non-null, uniquely owned
        // `LLVMModuleRef` and `LLVMContextRef` handles; `module` is disposed prior to `context`.
        unsafe {
            LLVMDisposeModule(self.module);
            LLVMContextDispose(self.context);
        }
    }
}

/// Persistent minimal-dialect `MlirContext` configured once for `llvm`/`func`/`cf`/`arith` translation.
pub struct ReusableMlirTranslationContext {
    /// Owning MLIR context with `llvm`, `func`, `cf`, `arith`, and LLVM IR translations loaded.
    context: MlirContext,
}

// SAFETY: Each `ReusableMlirTranslationContext` is checked out exclusively by one thread at a time
// from a `Mutex<Vec<ReusableMlirTranslationContext>>` pool.
unsafe impl Send for ReusableMlirTranslationContext {}

impl std::fmt::Debug for ReusableMlirTranslationContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReusableMlirTranslationContext")
            .finish_non_exhaustive()
    }
}

impl ReusableMlirTranslationContext {
    /// Allocates a minimal MLIR context registering **only** `llvm`, `func`, `cf`, `arith`,
    /// and `mlirRegisterAllLLVMTranslations`.
    ///
    /// # Returns
    /// Initialized [`ReusableMlirTranslationContext`].
    #[must_use]
    pub fn new() -> Self {
        // SAFETY: Registers and loads only the 4 conversion/target dialects (`llvm`, `func`, `cf`,
        // `arith`) plus LLVM IR translation interfaces, then destroys the temporary dialect registry.
        unsafe {
            let registry = mlirDialectRegistryCreate();
            for handle in [
                mlirGetDialectHandle__llvm__(),
                mlirGetDialectHandle__func__(),
                mlirGetDialectHandle__cf__(),
                mlirGetDialectHandle__arith__(),
            ] {
                mlirDialectHandleInsertDialect(handle, registry);
            }
            let context = mlirContextCreate();
            mlirContextAppendDialectRegistry(context, registry);
            mlirDialectRegistryDestroy(registry);
            for handle in [
                mlirGetDialectHandle__llvm__(),
                mlirGetDialectHandle__func__(),
                mlirGetDialectHandle__cf__(),
                mlirGetDialectHandle__arith__(),
            ] {
                let _ = mlirDialectHandleLoadDialect(handle, context);
            }
            mlirRegisterAllLLVMTranslations(context);
            Self { context }
        }
    }

    /// Borrows the raw `MlirContext` handle managed by this reusable translation context.
    ///
    /// # Returns
    /// Live `MlirContext` handle valid until `self` is dropped.
    #[must_use]
    pub const fn raw_context(&self) -> MlirContext {
        self.context
    }
}

impl Default for ReusableMlirTranslationContext {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for ReusableMlirTranslationContext {
    fn drop(&mut self) {
        // SAFETY: `self.context` is uniquely owned by this `ReusableMlirTranslationContext`.
        unsafe {
            mlirContextDestroy(self.context);
        }
    }
}

/// RAII checkout guard returning a [`ReusableMlirTranslationContext`] to `Llvm23TargetBackend`'s pool on drop.
struct MlirContextLease<'a> {
    /// Destination pool receiving the context when this lease drops.
    pool: &'a Mutex<Vec<ReusableMlirTranslationContext>>,
    /// Checked-out context returned to `pool` inside `Drop::drop`.
    ctx: ManuallyDrop<ReusableMlirTranslationContext>,
}

impl MlirContextLease<'_> {
    /// Returns the raw `MlirContext` handle held by this lease.
    ///
    /// # Returns
    /// Exclusively leased `MlirContext`.
    fn raw_context(&self) -> MlirContext {
        self.ctx.context
    }
}

impl Drop for MlirContextLease<'_> {
    fn drop(&mut self) {
        // SAFETY: `self.ctx` is taken once inside `Drop::drop` and never accessed afterward.
        let owned = unsafe { ManuallyDrop::take(&mut self.ctx) };
        let mut guard = self
            .pool
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.push(owned);
    }
}

/// RAII guard for an `LLVMBuilderRef`.
struct OwnedLlvmBuilder(LLVMBuilderRef);

impl Drop for OwnedLlvmBuilder {
    fn drop(&mut self) {
        // SAFETY: Uniquely owns an `LLVMBuilderRef` allocated via `LLVMCreateBuilderInContext`.
        unsafe {
            LLVMDisposeBuilder(self.0);
        }
    }
}

/// RAII guard for a parsed non-null `MlirModule`.
struct OwnedMlirModule(MlirModule);

impl Drop for OwnedMlirModule {
    fn drop(&mut self) {
        // SAFETY: Constructed exclusively after verifying `!raw.ptr.is_null()`.
        unsafe {
            mlirModuleDestroy(self.0);
        }
    }
}

/// RAII guard for an `MlirPassManager`.
struct OwnedMlirPassManager(MlirPassManager);

impl Drop for OwnedMlirPassManager {
    fn drop(&mut self) {
        // SAFETY: Uniquely owns an `MlirPassManager` created via `mlirPassManagerCreate`.
        unsafe {
            mlirPassManagerDestroy(self.0);
        }
    }
}

/// RAII guard for a non-null `LLVMTargetMachineRef`.
struct OwnedTargetMachine(ffi::LLVMTargetMachineRef);

impl Drop for OwnedTargetMachine {
    fn drop(&mut self) {
        // SAFETY: Constructed exclusively after verifying `!tm_ptr.is_null()`.
        unsafe {
            ffi::LLVMDisposeTargetMachine(self.0);
        }
    }
}

/// RAII guard for `LLVMTargetMachineOptionsRef`.
struct OwnedTargetMachineOptions(ffi::LLVMTargetMachineOptionsRef);

impl Drop for OwnedTargetMachineOptions {
    fn drop(&mut self) {
        // SAFETY: Uniquely owns options created via `LLVMCreateTargetMachineOptions`.
        unsafe {
            ffi::LLVMDisposeTargetMachineOptions(self.0);
        }
    }
}

/// RAII guard for `LLVMPassBuilderOptionsRef`.
struct OwnedPassBuilderOptions(ffi::LLVMPassBuilderOptionsRef);

impl Drop for OwnedPassBuilderOptions {
    fn drop(&mut self) {
        // SAFETY: Uniquely owns options created via `LLVMCreatePassBuilderOptions`.
        unsafe {
            ffi::LLVMDisposePassBuilderOptions(self.0);
        }
    }
}

/// RAII guard for `LLVMDIBuilderRef` that finalizes and disposes the builder.
struct OwnedDIBuilder(LLVMDIBuilderRef);

impl Drop for OwnedDIBuilder {
    fn drop(&mut self) {
        // SAFETY: Uniquely owns `LLVMDIBuilderRef` created via `LLVMCreateDIBuilder`.
        unsafe {
            ffi::LLVMDIBuilderFinalize(self.0);
            ffi::LLVMDisposeDIBuilder(self.0);
        }
    }
}

/// Deterministic low-level C-API fault selector for exercising defensive FFI error branches in tests.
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

/// Canonical diagnostic artifact label used when synthesizing `olang_startup.o`.
const STARTUP_ARTIFACT_NAME: &str = "olang_startup.o";

/// Optimization levels that explicitly enable loop vectorization, SLP vectorization, and loop unrolling.
const VECTORIZED_OPT_LEVELS: [OptimizationLevel; 2] =
    [OptimizationLevel::O2, OptimizationLevel::O3];

/// Runtime slow-path entrypoints marked `cold` so LLVM 23 sinks register spills out of hot loops.
const COLD_RUNTIME_DECLARATIONS: [&[u8]; 5] = [
    b"olang_rt_call_gc",
    b"olang_rt_raise_value",
    b"caml_array_bound_error",
    b"olang_rt_reperform_unhandled",
    b"olang_rt_discontinue_fiber",
];

/// Module-local linkages eligible for `LLVMGlobalUnnamedAddr` constant deduplication and dead-stripping.
const LOCAL_CONSTANT_LINKAGES: [c_uint; 2] =
    [ffi::LLVM_INTERNAL_LINKAGE, ffi::LLVM_PRIVATE_LINKAGE];

/// ODR and weak/linkonce linkages requiring `LLVMAnyComdatSelectionKind` (`comdat any`) on COFF/ELF.
const ODR_ANY_COMDAT_LINKAGES: [c_uint; 4] = [
    ffi::LLVM_LINK_ONCE_ANY_LINKAGE,
    ffi::LLVM_LINK_ONCE_ODR_LINKAGE,
    ffi::LLVM_WEAK_ANY_LINKAGE,
    ffi::LLVM_WEAK_ODR_LINKAGE,
];

/// Canonical 8-byte little-endian magic header (`\xFFlprofi\x81`) of an LLVM indexed `.profdata` file.
pub const LLVM_INDEXED_PROFDATA_MAGIC: [u8; 8] = [0xFF, b'l', b'p', b'r', b'o', b'f', b'i', 0x81];

/// Global lock serializing `-pgo-test-profile-file=<path>` updates across `pgo-instr-use` runs.
static PGO_CLI_LOCK: Mutex<Option<String>> = Mutex::new(None);

/// Validates that `profdata_path` exists in `fs`, contains no NUL byte, and begins with [`LLVM_INDEXED_PROFDATA_MAGIC`].
///
/// # Arguments
/// * `fs` - Hexagonal [`FsPort`] filesystem reader.
/// * `profdata_path` - Path to the merged `.profdata` artifact.
///
/// # Errors
/// Returns [`OlangError::PgoProfile`] if reading fails, the path contains NUL, or the magic header is corrupt.
pub fn validate_pgo_profdata(fs: &dyn FsPort, profdata_path: &Path) -> OlangResult<()> {
    if profdata_path.to_string_lossy().contains('\0') {
        return Err(OlangError::PgoProfile {
            profile_path: profdata_path.to_path_buf(),
            stage: "profile-use",
            reason: String::from("PGO profile path contains interior NUL byte"),
        });
    }
    let bytes = fs
        .read_bytes(profdata_path)
        .map_err(|err| OlangError::PgoProfile {
            profile_path: profdata_path.to_path_buf(),
            stage: "profile-use",
            reason: format!("failed to read PGO profile: {err}"),
        })?;
    if bytes.get(..8) != Some(&LLVM_INDEXED_PROFDATA_MAGIC) {
        return Err(OlangError::PgoProfile {
            profile_path: profdata_path.to_path_buf(),
            stage: "profile-use",
            reason: String::from("invalid or corrupt LLVM indexed .profdata magic header"),
        });
    }
    Ok(())
}

/// Returns the compile-time [`TargetArchFamily`] of the host running this compiler process.
///
/// # Returns
/// Host [`TargetArchFamily`].
const fn host_compile_arch_family() -> TargetArchFamily {
    #[cfg(target_arch = "x86_64")]
    {
        TargetArchFamily::X86_64
    }
    #[cfg(target_arch = "aarch64")]
    {
        TargetArchFamily::Aarch64
    }
    #[cfg(target_arch = "riscv64")]
    {
        TargetArchFamily::Riscv64
    }
    #[cfg(target_arch = "wasm32")]
    {
        TargetArchFamily::Wasm32
    }
    #[cfg(target_arch = "wasm64")]
    {
        TargetArchFamily::Wasm64
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "wasm32",
        target_arch = "wasm64",
    )))]
    {
        TargetArchFamily::Other
    }
}

/// Non-`WebAssembly` native architecture classification for generic baseline CPU selection.
#[derive(Clone, Copy)]
enum NativeArchKind {
    /// 64-bit `x86_64` (`"x86-64"` baseline CPU).
    X86_64,
    /// 64-bit `aarch64` / `arm64` (`"generic"` baseline CPU).
    Aarch64,
    /// 64-bit RISC-V `RV64GC` (`"generic-rv64"` CPU with `"+m,+a,+f,+d,+c"` `LP64D` + `RVC` ABI features).
    Riscv64Gc,
    /// 64-bit IBM `SystemZ` `s390x` (`"z14"` baseline CPU).
    S390x,
    /// 64-bit little-endian `PowerPC` `powerpc64le` / `ppc64le` (`"pwr9"` baseline CPU).
    PowerPc64Le,
    /// Other native architecture (`""` default LLVM CPU).
    OtherNative,
}

/// Classifies `TargetArchFamily::Other` triples into `S390x`, `PowerPc64Le`, or `OtherNative`.
///
/// # Arguments
/// * `triple` - Validated target [`TargetTriple`].
///
/// # Returns
/// Matching [`NativeArchKind`].
fn classify_other_native_arch(triple: &TargetTriple) -> NativeArchKind {
    let lower = triple.as_str().to_ascii_lowercase();
    if lower.starts_with("s390x-") {
        NativeArchKind::S390x
    } else if lower.starts_with("powerpc64le-") || lower.starts_with("ppc64le-") {
        NativeArchKind::PowerPc64Le
    } else {
        NativeArchKind::OtherNative
    }
}

/// Returns the portable generic `(cpu, features)` pair for `arch`.
///
/// # Arguments
/// * `arch` - Classified [`NativeArchKind`].
///
/// # Returns
/// Baseline `(cpu_string, features_string)` pair.
fn generic_native_cpu_pair(arch: NativeArchKind) -> (String, String) {
    match arch {
        NativeArchKind::X86_64 => (String::from("x86-64"), String::new()),
        NativeArchKind::Aarch64 => (String::from("generic"), String::new()),
        NativeArchKind::Riscv64Gc => (String::from("generic-rv64"), String::from("+m,+a,+f,+d,+c")),
        NativeArchKind::S390x => (String::from("z14"), String::new()),
        NativeArchKind::PowerPc64Le => (String::from("pwr9"), String::new()),
        NativeArchKind::OtherNative => (String::new(), String::new()),
    }
}

/// Resolves `(cpu_name, feature_csv)` for `WebAssembly` (`wasm32-*` / `wasm64-*`) targets.
///
/// # Arguments
/// * `triple` - `WebAssembly` [`TargetTriple`].
/// * `cpu_policy` - Requested [`TargetCpuPolicy`].
/// * `features_override` - Optional explicit [`WasmFeatureSet`] override.
///
/// # Returns
/// Pair `(cpu_string, features_string)` for the `WebAssembly` target machine.
fn resolve_wasm_cpu_and_features(
    triple: &TargetTriple,
    cpu_policy: &TargetCpuPolicy,
    features_override: Option<&WasmFeatureSet>,
) -> (String, String) {
    let (cpu, effective_policy) = match cpu_policy {
        TargetCpuPolicy::HostNative | TargetCpuPolicy::WasmRelaxedSimd => (
            String::from("bleeding-edge"),
            &TargetCpuPolicy::WasmRelaxedSimd,
        ),
        TargetCpuPolicy::GenericBaseline | TargetCpuPolicy::WasmSimd128TailCall => (
            String::from("generic"),
            &TargetCpuPolicy::WasmSimd128TailCall,
        ),
        TargetCpuPolicy::ExplicitCpu(explicit_cpu) => {
            (explicit_cpu.as_str().to_owned(), cpu_policy)
        }
        TargetCpuPolicy::X86_64V3Avx2Fma | TargetCpuPolicy::Arm64NeonLse => {
            (String::from("generic"), &TargetCpuPolicy::GenericBaseline)
        }
    };
    let features = features_override.map_or_else(
        || WasmFeatureSet::for_target_and_cpu(triple, effective_policy).to_llvm_features_string(),
        WasmFeatureSet::to_llvm_features_string,
    );
    (cpu, features)
}

/// Resolves `(cpu_name, feature_csv)` honoring an optional [`WasmFeatureSet`] override.
///
/// # Arguments
/// * `triple` - Target [`TargetTriple`].
/// * `cpu_policy` - Requested [`TargetCpuPolicy`].
/// * `wasm_features_override` - Optional [`WasmFeatureSet`] override on `WebAssembly` triples.
///
/// # Returns
/// Pair `(cpu_string, features_string)`.
fn resolve_cpu_and_features_for_target(
    triple: &TargetTriple,
    cpu_policy: &TargetCpuPolicy,
    wasm_features_override: Option<&WasmFeatureSet>,
) -> (String, String) {
    initialize_llvm_23_targets();
    let native_arch = match triple.arch_family() {
        TargetArchFamily::Wasm32 | TargetArchFamily::Wasm64 => {
            return resolve_wasm_cpu_and_features(triple, cpu_policy, wasm_features_override);
        }
        TargetArchFamily::X86_64 => NativeArchKind::X86_64,
        TargetArchFamily::Aarch64 => NativeArchKind::Aarch64,
        TargetArchFamily::Riscv64 => NativeArchKind::Riscv64Gc,
        TargetArchFamily::Other => classify_other_native_arch(triple),
    };
    match cpu_policy {
        TargetCpuPolicy::GenericBaseline
        | TargetCpuPolicy::WasmSimd128TailCall
        | TargetCpuPolicy::WasmRelaxedSimd => generic_native_cpu_pair(native_arch),
        TargetCpuPolicy::X86_64V3Avx2Fma => (
            String::from("x86-64-v3"),
            String::from("+avx2,+fma,+bmi,+bmi2,+lzcnt,+popcnt,+movbe,+f16c"),
        ),
        TargetCpuPolicy::Arm64NeonLse => (
            String::from("generic"),
            String::from("+neon,+lse,+rcpc,+dotprod"),
        ),
        TargetCpuPolicy::HostNative => {
            if triple.arch_family() == host_compile_arch_family() {
                // SAFETY: `LLVMGetHostCPUName` and `LLVMGetHostCPUFeatures` return heap-allocated C strings
                // disposed immediately inside `take_llvm_c_message` via `LLVMDisposeMessage`.
                unsafe {
                    let cpu = take_llvm_c_message(ffi::LLVMGetHostCPUName(), "");
                    let feats = take_llvm_c_message(ffi::LLVMGetHostCPUFeatures(), "");
                    (cpu, feats)
                }
            } else {
                generic_native_cpu_pair(native_arch)
            }
        }
        TargetCpuPolicy::ExplicitCpu(cpu) => (cpu.as_str().to_owned(), String::new()),
    }
}

/// Strips `+memory64` on `WebAssembly` triples since LLVM 23 selects 64-bit addressing from `wasm64-*`.
///
/// # Arguments
/// * `triple` - Target [`TargetTriple`].
/// * `raw_features` - Comma-separated `+feature` string.
///
/// # Returns
/// LLVM 23 `TargetMachine`-compatible feature CSV string.
fn sanitize_llvm23_target_features(triple: &TargetTriple, raw_features: String) -> String {
    if triple.is_wasm() {
        raw_features
            .split(',')
            .filter(|tok| !tok.is_empty() && *tok != "+memory64")
            .collect::<Vec<&str>>()
            .join(",")
    } else {
        raw_features
    }
}

/// Resolves `(cpu_name, feature_csv)` strings for `(triple, cpu_policy)`.
///
/// # Arguments
/// * `triple` - Target [`TargetTriple`].
/// * `cpu_policy` - Requested [`TargetCpuPolicy`].
///
/// # Returns
/// Pair `(cpu_string, features_string)` forwarded to `LLVMTargetMachineOptions`.
#[must_use]
pub fn resolve_cpu_and_features_strings(
    triple: &TargetTriple,
    cpu_policy: &TargetCpuPolicy,
) -> (String, String) {
    resolve_cpu_and_features_for_target(triple, cpu_policy, None)
}

/// Normalizes `(filename, directory)` strings for Microsoft `CodeView` `.debug$S` / PDB source tables.
///
/// Strips Windows verbatim `\\?\` prefixes and normalizes forward slashes to backslashes on Windows
/// drive-letter (`C:\...`) and UNC (`\\server\share`) paths so Visual Studio, `WinDbg`, `llvm-pdbutil`,
/// and WPA/ETW resolve `.ml` source lines accurately.
///
/// # Arguments
/// * `file` - Source filename or relative path.
/// * `dir` - Source directory path string.
///
/// # Returns
/// Normalized `(filename, directory)` pair.
#[must_use]
pub fn normalize_codeview_source_path(file: &str, dir: &str) -> (String, String) {
    let stripped_dir = dir.strip_prefix(r"\\?\UNC\").map_or_else(
        || {
            dir.strip_prefix(r"\\?\")
                .map_or_else(|| dir.to_owned(), str::to_owned)
        },
        |unc_rest| format!(r"\\{unc_rest}"),
    );
    let is_win_path = stripped_dir.starts_with(r"\\")
        || stripped_dir.starts_with("//")
        || (stripped_dir
            .as_bytes()
            .first()
            .is_some_and(u8::is_ascii_alphabetic)
            && stripped_dir.as_bytes().get(1) == Some(&b':'));
    if !is_win_path {
        return (file.to_owned(), stripped_dir);
    }
    let norm_file = file.replace('/', r"\");
    let mut norm_dir = stripped_dir.replace('/', r"\");
    while norm_dir.len() > 3 && norm_dir.ends_with('\\') {
        let _ = norm_dir.pop();
    }
    (norm_file, norm_dir)
}

/// Target triple, optimization level, CPU policy, and `WebAssembly` feature configuration for `TargetMachine`.
struct TargetMachineSpec<'a> {
    /// Target [`TargetTriple`].
    triple: &'a TargetTriple,
    /// Compiler [`OptimizationLevel`].
    opt_level: OptimizationLevel,
    /// Microarchitectural [`TargetCpuPolicy`].
    cpu_policy: &'a TargetCpuPolicy,
    /// Optional explicit [`WasmFeatureSet`] override.
    wasm_features_override: Option<&'a WasmFeatureSet>,
}

/// Bundles pass-execution configuration forwarded to [`Llvm23TargetBackend::run_llvm_passes_raw`].
struct CodegenPassSpec<'a> {
    /// Target [`TargetTriple`].
    triple: &'a TargetTriple,
    /// Compiler [`OptimizationLevel`].
    opt_level: OptimizationLevel,
    /// Target [`TargetCpuPolicy`].
    cpu_policy: &'a TargetCpuPolicy,
    /// Optional explicit [`WasmFeatureSet`] override.
    wasm_features_override: Option<&'a WasmFeatureSet>,
    /// Active [`GcRootLoweringMode`].
    gc_mode: GcRootLoweringMode,
    /// Active [`LtoMode`].
    lto_mode: LtoMode,
    /// Active [`PgoMode`].
    pgo_mode: &'a PgoMode,
    /// Diagnostic artifact filename.
    artifact: &'a str,
}

/// Production [`LlvmTargetPort`] adapter backed by LLVM 23 and MLIR 23 C APIs with persistent context/layout caches.
pub struct Llvm23TargetBackend {
    /// Active low-level C-API fault mode (`BackendFault::None` in production).
    fault: BackendFault,
    /// Pool of reusable initialized [`ReusableMlirTranslationContext`] instances.
    mlir_ctx_pool: Mutex<Vec<ReusableMlirTranslationContext>>,
    /// Cached validated host [`TargetTriple`] populated on first non-faulted query.
    cached_host_triple: OnceLock<TargetTriple>,
    /// Cached `(triple_cstr, data_layout_cstr)` pairs keyed by [`TargetTriple`].
    cached_data_layouts: Mutex<HashMap<TargetTriple, (CString, CString)>>,
}

impl std::fmt::Debug for Llvm23TargetBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Llvm23TargetBackend")
            .field("fault", &self.fault)
            .finish_non_exhaustive()
    }
}

impl Default for Llvm23TargetBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for Llvm23TargetBackend {
    fn clone(&self) -> Self {
        Self {
            fault: self.fault,
            mlir_ctx_pool: Mutex::new(Vec::new()),
            cached_host_triple: OnceLock::new(),
            cached_data_layouts: Mutex::new(HashMap::new()),
        }
    }
}

impl Llvm23TargetBackend {
    /// Initializes LLVM 23 target registries (once per process) and returns a ready [`Llvm23TargetBackend`].
    ///
    /// # Returns
    /// Configured [`Llvm23TargetBackend`] with empty warm context and data-layout caches.
    #[must_use]
    pub fn new() -> Self {
        initialize_llvm_23_targets();
        Self {
            fault: BackendFault::None,
            mlir_ctx_pool: Mutex::new(Vec::new()),
            cached_host_triple: OnceLock::new(),
            cached_data_layouts: Mutex::new(HashMap::new()),
        }
    }

    /// Configures deterministic [`BackendFault`] injection for defensive C-API branch coverage tests.
    ///
    /// # Arguments
    /// * `fault` - [`BackendFault`] mode to activate on this backend value.
    pub const fn set_fault(&mut self, fault: BackendFault) {
        self.fault = fault;
    }

    /// Returns the number of idle [`ReusableMlirTranslationContext`] instances currently parked in the pool.
    ///
    /// # Returns
    /// Idle pooled context count.
    #[must_use]
    pub fn pooled_mlir_context_count(&self) -> usize {
        self.mlir_ctx_pool
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Returns the number of [`TargetTriple`] entries currently cached in the ABI data-layout table.
    ///
    /// # Returns
    /// Cached target data-layout count.
    #[must_use]
    pub fn cached_data_layout_count(&self) -> usize {
        self.cached_data_layouts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Queries or populates the cached LLVM ABI data-layout string for `triple`.
    ///
    /// Subsequent queries for the same `triple` return in $O(1)$ without constructing an `LLVMTargetMachine`.
    ///
    /// # Arguments
    /// * `triple` - Validated [`TargetTriple`].
    ///
    /// # Returns
    /// LLVM data-layout specification string for `triple`.
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmCodegen`] if `triple` is unknown or `TargetMachine` creation fails.
    pub fn target_data_layout(&self, triple: &TargetTriple) -> OlangResult<String> {
        let (_c_triple, dl_cstr) = self.resolve_target_data_layout_cstr(triple, "<data-layout>")?;
        Ok(dl_cstr.to_string_lossy().into_owned())
    }

    /// Pops an initialized [`ReusableMlirTranslationContext`] from the pool in $O(1)$, or creates one if empty.
    ///
    /// # Returns
    /// RAII [`MlirContextLease`] that returns the context to `self.mlir_ctx_pool` on drop.
    fn checkout_mlir_context(&self) -> MlirContextLease<'_> {
        let popped = self
            .mlir_ctx_pool
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pop();
        MlirContextLease {
            pool: &self.mlir_ctx_pool,
            ctx: ManuallyDrop::new(popped.unwrap_or_default()),
        }
    }

    /// Resolves `(triple_cstr, data_layout_cstr)` for `triple`, populating `self.cached_data_layouts` on miss.
    ///
    /// # Arguments
    /// * `triple` - Validated [`TargetTriple`].
    /// * `artifact` - Diagnostic artifact filename.
    ///
    /// # Returns
    /// Cached or newly queried `(triple_cstr, data_layout_cstr)` pair.
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmCodegen`] on interior NUL bytes, unknown target triple, or null machine.
    fn resolve_target_data_layout_cstr(
        &self,
        triple: &TargetTriple,
        artifact: &str,
    ) -> OlangResult<(CString, CString)> {
        initialize_llvm_23_targets();
        if self.fault != BackendFault::NullTargetMachine {
            let cached = self
                .cached_data_layouts
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(triple)
                .cloned();
            if let Some(pair) = cached {
                return Ok(pair);
            }
        }
        let tm_spec = TargetMachineSpec {
            triple,
            opt_level: OptimizationLevel::O0,
            cpu_policy: &TargetCpuPolicy::GenericBaseline,
            wasm_features_override: None,
        };
        let (tm, triple_cstr) = self.create_target_machine(&tm_spec, artifact)?;
        // SAFETY: `tm.0` is a valid non-null `LLVMTargetMachineRef`; `dl_ptr` and `td` are
        // disposed immediately after copying the NUL-terminated data layout into `dl_cstr`.
        let dl_cstr = unsafe {
            let td = ffi::LLVMCreateTargetDataLayout(tm.0);
            let dl_ptr = ffi::LLVMCopyStringRepOfTargetData(td);
            let copied = CStr::from_ptr(dl_ptr).to_owned();
            LLVMDisposeMessage(dl_ptr);
            ffi::LLVMDisposeTargetData(td);
            copied
        };
        let _ = self
            .cached_data_layouts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(triple.clone(), (triple_cstr.clone(), dl_cstr.clone()));
        Ok((triple_cstr, dl_cstr))
    }

    /// Resolves `tm_spec` and constructs an [`OwnedTargetMachine`] (`STATIC` on `WebAssembly`, `PIC` elsewhere).
    ///
    /// # Arguments
    /// * `tm_spec` - [`TargetMachineSpec`] carrying triple, opt level, CPU policy, and Wasm feature overrides.
    /// * `artifact` - Source unit filename for diagnostic context.
    ///
    /// # Returns
    /// Pair of non-null [`OwnedTargetMachine`] and NUL-checked target triple [`CString`].
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmCodegen`] on interior NUL bytes, unknown target triple, or null machine.
    fn create_target_machine(
        &self,
        tm_spec: &TargetMachineSpec<'_>,
        artifact: &str,
    ) -> OlangResult<(OwnedTargetMachine, CString)> {
        let triple = tm_spec.triple;
        let llvm_triple = normalize_llvm_target_triple(triple.as_str());
        let triple_cstr = cstring_for_codegen(&llvm_triple, triple.as_str(), artifact)?;
        let (raw_cpu, raw_features) = resolve_cpu_and_features_for_target(
            triple,
            tm_spec.cpu_policy,
            tm_spec.wasm_features_override,
        );
        let llvm_features = sanitize_llvm23_target_features(triple, raw_features);
        let c_cpu = cstring_for_codegen(&raw_cpu, triple.as_str(), artifact)?;
        let c_features = cstring_for_codegen(&llvm_features, triple.as_str(), artifact)?;
        let mut target_ref: ffi::LLVMTargetRef = std::ptr::null_mut();
        let mut err_msg: *mut c_char = std::ptr::null_mut();

        // SAFETY: `triple_cstr` is a valid NUL-terminated string and out-pointers point to stack locals;
        // LLVM 23 target registries were initialized by `initialize_llvm_23_targets`.
        let lookup_failed = unsafe {
            ffi::LLVMGetTargetFromTriple(
                triple_cstr.as_ptr(),
                std::ptr::from_mut(&mut target_ref),
                std::ptr::from_mut(&mut err_msg),
            )
        };
        if lookup_failed != 0 {
            let reason = take_llvm_c_message(err_msg, "unknown LLVM target triple");
            return Err(OlangError::LlvmCodegen {
                target_triple: triple.as_str().to_owned(),
                artifact: artifact.to_owned(),
                reason,
            });
        }

        let cg_opt = codegen_opt_level(tm_spec.opt_level);
        let reloc_mode = match triple.object_format() {
            ObjectContainerFormat::Wasm => ffi::LLVM_RELOC_STATIC,
            ObjectContainerFormat::MachO
            | ObjectContainerFormat::Elf
            | ObjectContainerFormat::CoffPe => ffi::LLVM_RELOC_PIC,
        };
        let tm_ptr = if self.fault == BackendFault::NullTargetMachine {
            std::ptr::null_mut()
        } else {
            // SAFETY: `target_ref` was populated by `LLVMGetTargetFromTriple`; `tm_opts` is RAII disposed
            // immediately after `LLVMCreateTargetMachineWithOptions` copies all configuration strings.
            unsafe {
                let tm_opts = OwnedTargetMachineOptions(ffi::LLVMCreateTargetMachineOptions());
                ffi::LLVMTargetMachineOptionsSetCPU(tm_opts.0, c_cpu.as_ptr());
                ffi::LLVMTargetMachineOptionsSetFeatures(tm_opts.0, c_features.as_ptr());
                ffi::LLVMTargetMachineOptionsSetCodeGenOptLevel(tm_opts.0, cg_opt);
                ffi::LLVMTargetMachineOptionsSetRelocMode(tm_opts.0, reloc_mode);
                ffi::LLVMTargetMachineOptionsSetCodeModel(tm_opts.0, ffi::LLVM_CODE_MODEL_DEFAULT);
                ffi::LLVMCreateTargetMachineWithOptions(target_ref, triple_cstr.as_ptr(), tm_opts.0)
            }
        };

        if tm_ptr.is_null() {
            return Err(OlangError::LlvmCodegen {
                target_triple: triple.as_str().to_owned(),
                artifact: artifact.to_owned(),
                reason: String::from("LLVMCreateTargetMachineWithOptions returned null"),
            });
        }
        Ok((OwnedTargetMachine(tm_ptr), triple_cstr))
    }

    /// Runs LLVM 23's `PassBuilder` pipeline on `llvm_mod` with vectorization, LTO, PGO, and statepoints.
    ///
    /// # Arguments
    /// * `llvm_mod` - Validated `LLVMModuleRef` to optimize in place.
    /// * `spec` - [`CodegenPassSpec`] carrying target, opt level, CPU, GC, LTO, and PGO configuration.
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmCodegen`] or [`OlangError::PgoProfile`] if profile validation or `LLVMRunPasses` fails.
    fn run_llvm_passes_raw(
        &self,
        llvm_mod: LLVMModuleRef,
        spec: &CodegenPassSpec<'_>,
    ) -> OlangResult<()> {
        let tm_spec = TargetMachineSpec {
            triple: spec.triple,
            opt_level: spec.opt_level,
            cpu_policy: spec.cpu_policy,
            wasm_features_override: spec.wasm_features_override,
        };
        let (tm, _triple_cstr) = self.create_target_machine(&tm_spec, spec.artifact)?;
        // SAFETY: `tm.0` is a valid non-null LLVM 23 target machine; `pb_opts` is RAII disposed.
        let pb_opts = unsafe {
            let opts = OwnedPassBuilderOptions(ffi::LLVMCreatePassBuilderOptions());
            if VECTORIZED_OPT_LEVELS.contains(&spec.opt_level) {
                ffi::LLVMPassBuilderOptionsSetLoopVectorization(opts.0, 1);
                ffi::LLVMPassBuilderOptionsSetSLPVectorization(opts.0, 1);
                ffi::LLVMPassBuilderOptionsSetLoopUnrolling(opts.0, 1);
            }
            opts
        };

        let needs_statepoints = spec.gc_mode == GcRootLoweringMode::StatepointStackmaps
            && target_supports_llvm_statepoints(spec.triple);
        if needs_statepoints {
            shield_addrspace1_inttoptrs_before_opt(llvm_mod);
        }
        let bad_pipe = self.fault == BackendFault::InvalidPassPipeline;
        match spec.pgo_mode {
            PgoMode::Disabled => {}
            PgoMode::InstrumentGenerate(_) => {
                let pgo_gen = if bad_pipe {
                    c"not-a-valid-llvm-23-pass"
                } else {
                    c"pgo-instr-gen,instrprof"
                };
                run_single_pass_pipeline(llvm_mod, pgo_gen, tm.0, pb_opts.0, spec)?;
            }
            PgoMode::ProfileUse(profdata_path) => {
                validate_pgo_profdata(&StdFs, profdata_path)?;
                let pgo_use = if bad_pipe {
                    c"not-a-valid-llvm-23-pass"
                } else {
                    c"pgo-instr-use"
                };
                run_pgo_instr_use_pass(llvm_mod, profdata_path, pgo_use, tm.0, pb_opts.0, spec)?;
            }
        }

        let opt_passes = if bad_pipe {
            c"not-a-valid-llvm-23-pass"
        } else {
            opt_pipeline_cstr(spec.opt_level, spec.lto_mode)
        };
        run_single_pass_pipeline(llvm_mod, opt_passes, tm.0, pb_opts.0, spec)?;
        if needs_statepoints {
            let rs4gc = c"rewrite-statepoints-for-gc,function(dce),strip-dead-prototypes";
            unshield_addrspace1_inttoptrs_for_statepoints(llvm_mod);
            scalarize_vector_inttoptrs_for_statepoints(llvm_mod);
            run_single_pass_pipeline(llvm_mod, rs4gc, tm.0, pb_opts.0, spec)?;
        }
        Ok(())
    }

    /// Emits raw bytes from `LLVMTargetMachineEmitToMemoryBuffer` for assembly or object output.
    ///
    /// # Arguments
    /// * `llvm_mod` - Validated `LLVMModuleRef` to emit.
    /// * `tm_spec` - [`TargetMachineSpec`] configuring target machine codegen.
    /// * `artifact` - Diagnostic artifact filename.
    /// * `file_type` - `LLVM_ASSEMBLY_FILE` or `LLVM_OBJECT_FILE`.
    ///
    /// # Returns
    /// Owned byte vector copied from the emitted `LLVMMemoryBufferRef`.
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmCodegen`] if target machine creation or buffer emission fails.
    fn emit_target_buffer_raw(
        &self,
        llvm_mod: LLVMModuleRef,
        tm_spec: &TargetMachineSpec<'_>,
        artifact: &str,
        file_type: c_uint,
    ) -> OlangResult<Vec<u8>> {
        let triple = tm_spec.triple;
        let (tm, _triple_cstr) = self.create_target_machine(tm_spec, artifact)?;

        let mut err_msg: *mut c_char = std::ptr::null_mut();
        let mut mem_buf: LLVMMemoryBufferRef = std::ptr::null_mut();

        let emit_rc = if self.fault == BackendFault::EmitMemoryBufferFailure {
            1
        } else {
            // SAFETY: `tm.0` and `llvm_mod` are valid non-null LLVM 23 handles; `err_msg` and
            // `mem_buf` point to initialized stack pointers.
            unsafe {
                ffi::LLVMTargetMachineEmitToMemoryBuffer(
                    tm.0,
                    llvm_mod,
                    file_type,
                    std::ptr::from_mut(&mut err_msg),
                    std::ptr::from_mut(&mut mem_buf),
                )
            }
        };

        if emit_rc != 0 {
            let reason = take_llvm_c_message(err_msg, "LLVMTargetMachineEmitToMemoryBuffer failed");
            return Err(OlangError::LlvmCodegen {
                target_triple: triple.as_str().to_owned(),
                artifact: artifact.to_owned(),
                reason,
            });
        }

        // SAFETY: `emit_rc == 0` guarantees `mem_buf` owns a valid non-null NUL-terminated LLVM
        // `MemoryBuffer` whose `[start .. start + len]` range lives until `LLVMDisposeMemoryBuffer`.
        let bytes = unsafe {
            let start = LLVMGetBufferStart(mem_buf).cast::<u8>();
            let len = LLVMGetBufferSize(mem_buf);
            let copied = std::slice::from_raw_parts(start, len).to_vec();
            LLVMDisposeMemoryBuffer(mem_buf);
            copied
        };
        Ok(bytes)
    }

    /// Serializes `llvm_mod` into LLVM `ThinLTO` bitcode bytes via `LLVMWriteBitcodeToMemoryBuffer`.
    ///
    /// # Arguments
    /// * `llvm_mod` - Validated `LLVMModuleRef` to serialize as bitcode.
    /// * `triple` - Validated [`TargetTriple`].
    /// * `artifact` - Diagnostic artifact filename.
    ///
    /// # Returns
    /// Owned LLVM bitcode byte vector (`BC\xC0\xDE` magic).
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmCodegen`] if bitcode buffer allocation fails.
    fn emit_bitcode_buffer_raw(
        &self,
        llvm_mod: LLVMModuleRef,
        triple: &TargetTriple,
        artifact: &str,
    ) -> OlangResult<Vec<u8>> {
        let bc_triple = normalize_bitcode_triple(triple.as_str());
        let bc_triple_cstr = cstring_for_codegen(&bc_triple, triple.as_str(), artifact)?;
        let mem_buf = if self.fault == BackendFault::EmitMemoryBufferFailure {
            std::ptr::null_mut()
        } else {
            // SAFETY: `llvm_mod` and `bc_triple_cstr` are valid non-null handles owned by this frame.
            unsafe {
                LLVMSetTarget(llvm_mod, bc_triple_cstr.as_ptr());
                ffi::LLVMWriteBitcodeToMemoryBuffer(llvm_mod)
            }
        };
        if mem_buf.is_null() {
            return Err(OlangError::LlvmCodegen {
                target_triple: triple.as_str().to_owned(),
                artifact: artifact.to_owned(),
                reason: String::from("LLVMWriteBitcodeToMemoryBuffer returned null"),
            });
        }
        // SAFETY: `mem_buf` is a non-null owned `LLVMMemoryBufferRef` freed via `LLVMDisposeMemoryBuffer`.
        let bytes = unsafe {
            let start = LLVMGetBufferStart(mem_buf).cast::<u8>();
            let len = LLVMGetBufferSize(mem_buf);
            let copied = std::slice::from_raw_parts(start, len).to_vec();
            LLVMDisposeMemoryBuffer(mem_buf);
            copied
        };
        Ok(bytes)
    }

    /// Synthesizes the startup LLVM 23 module for `spec` and renders its textual `.ll` IR.
    ///
    /// # Arguments
    /// * `spec` - [`StartupEntrySpec`] specifying target triple, execution model, and unit initializers.
    ///
    /// # Returns
    /// Textual LLVM 23 IR string for `olang_startup`.
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmCodegen`] if target lookup fails or any symbol contains an interior NUL byte.
    pub fn emit_startup_entry_llvm_ir(&self, spec: &StartupEntrySpec) -> OlangResult<String> {
        let owned = self.build_startup_llvm_module(spec)?;
        // SAFETY: `owned.module` is a valid non-null `LLVMModuleRef`; `LLVMPrintModuleToString`
        // returns an owned NUL-terminated buffer released by `take_llvm_c_message`.
        Ok(unsafe { take_llvm_c_message(LLVMPrintModuleToString(owned.module), "") })
    }

    /// Synthesizes `@olang_program_entry` and target entrypoints (`@main`, `@_start`, `@_initialize`).
    ///
    /// # Arguments
    /// * `spec` - [`StartupEntrySpec`] specifying target triple, optional `StackMap` symbol, and unit initializers.
    ///
    /// # Returns
    /// Populated [`OwnedLlvmModule`] ready for direct object or `ThinLTO` bitcode emission.
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmCodegen`] if target lookup fails or any symbol contains an interior NUL byte.
    fn build_startup_llvm_module(&self, spec: &StartupEntrySpec) -> OlangResult<OwnedLlvmModule> {
        let triple_str = spec.target_triple.as_str();
        let (c_triple, dl_cstr) =
            self.resolve_target_data_layout_cstr(&spec.target_triple, STARTUP_ARTIFACT_NAME)?;
        let obj_fmt = spec.target_triple.object_format();
        let bin_fmt = spec.binary_format();
        let c_stackmap_sym = match (obj_fmt, &spec.stackmap_symbol) {
            (ObjectContainerFormat::CoffPe | ObjectContainerFormat::Wasm, _) | (_, None) => None,
            (ObjectContainerFormat::MachO, Some(sym)) => {
                let ir_sym = if sym == "__LLVM_StackMaps" {
                    "_LLVM_StackMaps"
                } else {
                    sym.as_str()
                };
                Some(cstring_for_codegen(
                    ir_sym,
                    triple_str,
                    STARTUP_ARTIFACT_NAME,
                )?)
            }
            (ObjectContainerFormat::Elf, Some(sym)) => Some(cstring_for_codegen(
                sym.as_str(),
                triple_str,
                STARTUP_ARTIFACT_NAME,
            )?),
        };
        let mut c_init_syms = Vec::with_capacity(spec.unit_init_symbols.len());
        for sym in &spec.unit_init_symbols {
            c_init_syms.push(cstring_for_codegen(sym, triple_str, STARTUP_ARTIFACT_NAME)?);
        }
        let at_exit_policy = if spec.unit_init_symbols.iter().any(|s| s == "Stdlib__init") {
            StdlibAtExitPolicy::FlushAtExit
        } else {
            StdlibAtExitPolicy::Skip
        };
        let wasm_threading = if spec.target_triple.abi_env() == TargetAbiEnv::WasiPreview1Threads {
            WasmStartupThreadingMode::WasiMulticoreThreads
        } else {
            WasmStartupThreadingMode::SingleDomain
        };
        let startup_cfg = StartupModuleConfig {
            bin_fmt,
            obj_fmt,
            wasm_crt_mode: spec.wasm_crt_mode,
            wasm_effects_mode: spec.wasm_effects_mode,
            wasm_threading,
            stackmap_sym: c_stackmap_sym.as_deref(),
            c_init_syms: &c_init_syms,
            enabled_subsystems: &spec.enabled_subsystems,
            at_exit_policy,
            runtime_mode: spec.runtime_mode,
        };

        // SAFETY: Constructs a self-contained LLVM 23 module in a fresh `LLVMContextRef` using
        // type-checked LLVM C-API calls; `populate_startup_functions` disposes its builder on drop.
        let owned = unsafe {
            let llvm_ctx = LLVMContextCreate();
            let llvm_mod = LLVMModuleCreateWithNameInContext(c"olang_startup".as_ptr(), llvm_ctx);
            let owned = OwnedLlvmModule {
                context: llvm_ctx,
                module: llvm_mod,
            };
            configure_module_target_and_source(
                owned.module,
                &c_triple,
                &dl_cstr,
                STARTUP_ARTIFACT_NAME,
            );
            populate_startup_functions(llvm_ctx, llvm_mod, &startup_cfg);
            apply_frame_pointer_attributes(
                owned.module,
                FramePointerMode::default_for_target(&spec.target_triple),
            );
            if obj_fmt == ObjectContainerFormat::CoffPe {
                apply_coff_uwtable_attributes(owned.context, owned.module);
            }
            apply_object_comdats(owned.module, obj_fmt);
            owned
        };
        Ok(owned)
    }
}

/// Configuration bundle passed to [`populate_startup_functions`].
struct StartupModuleConfig<'a> {
    /// Target [`StartupBinaryFormat`] (`MachO64`, `Elf64`, `CoffPe64`, or `Wasm`).
    bin_fmt: StartupBinaryFormat,
    /// Target [`ObjectContainerFormat`].
    obj_fmt: ObjectContainerFormat,
    /// `WebAssembly` command `_start` synthesis policy.
    wasm_crt_mode: WasmStartupCrtMode,
    /// `WebAssembly` child-fiber bridge policy (`ElidedNoop` vs `DirectFiberDriver`).
    wasm_effects_mode: WasmStartupEffectsMode,
    /// `WebAssembly` multicore domain threading startup policy.
    wasm_threading: WasmStartupThreadingMode,
    /// Optional validated `StackMap` symbol name (`None` on `CoffPe` and `Wasm`).
    stackmap_sym: Option<&'a CStr>,
    /// Ordered `@<Unit>__init` function names.
    c_init_syms: &'a [CString],
    /// Optional heavy runtime subsystems registered before unit initializers run.
    enabled_subsystems: &'a [RtOptionalSubsystem],
    /// Policy controlling `@olang_prim_Stdlib_do_at_exit`.
    at_exit_policy: StdlibAtExitPolicy,
    /// Selected `@olang_rt_run_main` vs `@olang_rt_run_leaf_main` startup driver mode.
    runtime_mode: StartupRuntimeMode,
}

/// Policy governing whether `@olang_program_entry` invokes `@olang_prim_Stdlib_do_at_exit`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StdlibAtExitPolicy {
    /// `Stdlib__init` is linked; flush `Stdlib.at_exit` handlers before returning.
    FlushAtExit,
    /// `Stdlib__init` is absent; return `()` directly.
    Skip,
}

/// Emits optional `StackMap` section sentinels and `@olang_rt_register_llvm_stackmaps` inside `builder`.
///
/// # Arguments
/// * `llvm_ctx` - Active `LLVMContextRef`.
/// * `llvm_mod` - Target `LLVMModuleRef`.
/// * `builder` - Active `LLVMBuilderRef` positioned inside `@olang_program_entry`.
/// * `obj_fmt` - Target [`ObjectContainerFormat`] (`MachO` or `Elf`; omitted on `CoffPe`).
/// * `sm_cstr` - Validated `StackMap` start symbol name.
///
/// # Safety
/// Caller must pass valid non-null `llvm_ctx`, `llvm_mod`, and positioned `builder` handles.
unsafe fn emit_startup_stackmap_registration(
    llvm_ctx: LLVMContextRef,
    llvm_mod: LLVMModuleRef,
    builder: LLVMBuilderRef,
    obj_fmt: ObjectContainerFormat,
    sm_cstr: &CStr,
) {
    // SAFETY: Caller guarantees live `llvm_ctx`, `llvm_mod`, and `builder` handles in the same context.
    unsafe {
        let void_ty = LLVMVoidTypeInContext(llvm_ctx);
        let i8_ty = LLVMInt8TypeInContext(llvm_ctx);
        let i64_ty = LLVMInt64TypeInContext(llvm_ctx);
        let ptr_ty = LLVMPointerTypeInContext(llvm_ctx, 0);

        if obj_fmt == ObjectContainerFormat::Elf {
            let sentinel_arr_ty = LLVMArrayType2(i64_ty, 2);
            let mut sentinel_vals = [LLVMConstInt(i64_ty, 3, 0), LLVMConstInt(i64_ty, 0, 0)];
            let sentinel_init = LLVMConstArray2(i64_ty, sentinel_vals.as_mut_ptr(), 2);
            let sentinel_gv = LLVMAddGlobal(
                llvm_mod,
                sentinel_arr_ty,
                c"__olang_stackmaps_start".as_ptr(),
            );
            LLVMSetGlobalConstant(sentinel_gv, 1);
            LLVMSetInitializer(sentinel_gv, sentinel_init);
            LLVMSetSection(sentinel_gv, c".llvm_stackmaps".as_ptr());
            LLVMSetAlignment(sentinel_gv, 8);
        }
        let sm_gv = LLVMAddGlobal(llvm_mod, i8_ty, sm_cstr.as_ptr());
        LLVMSetGlobalConstant(sm_gv, 1);
        ffi::LLVMSetLinkage(sm_gv, ffi::LLVM_EXTERNAL_WEAK_LINKAGE);

        let mut reg_sm_params = [ptr_ty];
        let reg_sm_ty = LLVMFunctionType(void_ty, reg_sm_params.as_mut_ptr(), 1, 0);
        let reg_sm_fn = LLVMAddFunction(
            llvm_mod,
            c"olang_rt_register_llvm_stackmaps".as_ptr(),
            reg_sm_ty,
        );
        let mut reg_sm_args = [sm_gv];
        let _ = LLVMBuildCall2(
            builder,
            reg_sm_ty,
            reg_sm_fn,
            reg_sm_args.as_mut_ptr(),
            1,
            c"".as_ptr(),
        );
    }
}

/// Attaches a string attribute `key = val` at `LLVMAttributeFunctionIndex` on `func`.
///
/// # Arguments
/// * `llvm_ctx` - Owning `LLVMContextRef`.
/// * `func` - Target function `LLVMValueRef`.
/// * `key` - Attribute key string.
/// * `val` - Attribute value string.
///
/// # Safety
/// Caller must pass valid non-null `llvm_ctx` and function `LLVMValueRef` handles in the same context.
unsafe fn attach_function_string_attr(
    llvm_ctx: LLVMContextRef,
    func: mlir_sys::LLVMValueRef,
    key: &'static str,
    val: &'static str,
) {
    let key_len = c_uint::try_from(key.len()).unwrap_or(c_uint::MAX);
    let val_len = c_uint::try_from(val.len()).unwrap_or(c_uint::MAX);
    // SAFETY: Caller guarantees valid `llvm_ctx` and `func`; `LLVMCreateStringAttribute` copies both slices.
    unsafe {
        let attr = ffi::LLVMCreateStringAttribute(
            llvm_ctx,
            key.as_ptr().cast::<c_char>(),
            key_len,
            val.as_ptr().cast::<c_char>(),
            val_len,
        );
        LLVMAddAttributeAtIndex(func, ffi::LLVM_ATTRIBUTE_FUNCTION_INDEX, attr);
    }
}

/// Emits C-ABI `@main(i32 %argc, ptr %argv) -> i32` calling `@olang_rt_init_argv` and `@olang_rt_run_main`.
///
/// # Arguments
/// * `llvm_ctx` - Active `LLVMContextRef`.
/// * `llvm_mod` - Target `LLVMModuleRef`.
/// * `builder` - Active `LLVMBuilderRef`.
/// * `entry_fn` - Defined `@olang_program_entry` function value.
/// * `run_main` - Pair `(run_main_ty, run_main_fn)` for `@olang_rt_run_main`.
///
/// # Returns
/// Defined `@main` function `LLVMValueRef`.
///
/// # Safety
/// Caller must pass valid non-null `llvm_ctx`, `llvm_mod`, `builder`, and function/type handles.
unsafe fn emit_c_main_startup_entry(
    llvm_ctx: LLVMContextRef,
    llvm_mod: LLVMModuleRef,
    builder: LLVMBuilderRef,
    entry_fn: mlir_sys::LLVMValueRef,
    run_main: (mlir_sys::LLVMTypeRef, mlir_sys::LLVMValueRef),
) -> mlir_sys::LLVMValueRef {
    let (run_main_ty, run_main_fn) = run_main;
    // SAFETY: Caller guarantees valid handles within `llvm_ctx`.
    unsafe {
        let void_ty = LLVMVoidTypeInContext(llvm_ctx);
        let i32_ty = LLVMInt32TypeInContext(llvm_ctx);
        let ptr_ty = LLVMPointerTypeInContext(llvm_ctx, 0);

        let mut init_argv_params = [i32_ty, ptr_ty];
        let init_argv_ty = LLVMFunctionType(void_ty, init_argv_params.as_mut_ptr(), 2, 0);
        let init_argv_fn = LLVMAddFunction(llvm_mod, c"olang_rt_init_argv".as_ptr(), init_argv_ty);

        let mut main_params = [i32_ty, ptr_ty];
        let main_ty = LLVMFunctionType(i32_ty, main_params.as_mut_ptr(), 2, 0);
        let main_fn = LLVMAddFunction(llvm_mod, c"main".as_ptr(), main_ty);
        let main_bb = LLVMAppendBasicBlockInContext(llvm_ctx, main_fn, c"entry".as_ptr());
        LLVMPositionBuilderAtEnd(builder, main_bb);

        let arg_count = LLVMGetParam(main_fn, 0);
        let arg_ptrs = LLVMGetParam(main_fn, 1);
        let mut argv_args = [arg_count, arg_ptrs];
        let _ = LLVMBuildCall2(
            builder,
            init_argv_ty,
            init_argv_fn,
            argv_args.as_mut_ptr(),
            2,
            c"".as_ptr(),
        );
        let mut run_args = [entry_fn];
        let exit_code = LLVMBuildCall2(
            builder,
            run_main_ty,
            run_main_fn,
            run_args.as_mut_ptr(),
            1,
            c"code".as_ptr(),
        );
        let _ = LLVMBuildRet(builder, exit_code);
        main_fn
    }
}

/// Module-level `wasm32` assembly defining `__olang_caml_exn`, native Wasm EH trampolines, and `__stack_pointer` hooks.
const WASM32_STARTUP_EH_AND_SP_ASM: &str = "\t.text\n\
\t.globaltype\t__stack_pointer, i32\n\
\t.globl\t__olang_caml_exn\n\
\t.tagtype\t__olang_caml_exn i64\n\
__olang_caml_exn:\n\
\t.globl\t__olang_wasm_eh_throw_trampoline\n\
\t.type\t__olang_wasm_eh_throw_trampoline,@function\n\
__olang_wasm_eh_throw_trampoline:\n\
\t.functype\t__olang_wasm_eh_throw_trampoline (i32, i64) -> ()\n\
\tlocal.get\t1\n\
\tthrow\t\t__olang_caml_exn\n\
\tend_function\n\
\t.globl\t__olang_wasm_eh_try_trampoline\n\
\t.type\t__olang_wasm_eh_try_trampoline,@function\n\
__olang_wasm_eh_try_trampoline:\n\
\t.functype\t__olang_wasm_eh_try_trampoline (i32, i32, i32, i32) -> (i32)\n\
\t.local\t\ti32, i64\n\
\tglobal.get\t__stack_pointer\n\
\tlocal.set\t4\n\
\tblock\t\ti64\n\
\ttry_table\t(catch __olang_caml_exn 0)\n\
\tlocal.get\t2\n\
\tlocal.get\t1\n\
\tcall_indirect\t(i32) -> (i64)\n\
\tlocal.set\t5\n\
\tlocal.get\t3\n\
\tlocal.get\t5\n\
\ti64.store\t0\n\
\ti32.const\t0\n\
\treturn\n\
\tend_try_table\n\
\tunreachable\n\
\tend_block\n\
\tlocal.set\t5\n\
\tlocal.get\t4\n\
\tglobal.set\t__stack_pointer\n\
\tlocal.get\t3\n\
\tlocal.get\t5\n\
\ti64.store\t0\n\
\ti32.const\t1\n\
\tend_function\n\
\t.globl\t__olang_wasm_get_sp\n\
\t.type\t__olang_wasm_get_sp,@function\n\
__olang_wasm_get_sp:\n\
\t.functype\t__olang_wasm_get_sp () -> (i32)\n\
\tglobal.get\t__stack_pointer\n\
\tend_function\n\
\t.globl\t__olang_wasm_set_sp\n\
\t.type\t__olang_wasm_set_sp,@function\n\
__olang_wasm_set_sp:\n\
\t.functype\t__olang_wasm_set_sp (i32) -> ()\n\
\tlocal.get\t0\n\
\tglobal.set\t__stack_pointer\n\
\tend_function\n";

/// Module-level `wasm64` assembly defining `__olang_caml_exn`, native Wasm EH trampolines, and `__stack_pointer` hooks.
const WASM64_STARTUP_EH_AND_SP_ASM: &str = "\t.text\n\
\t.globaltype\t__stack_pointer, i64\n\
\t.globl\t__olang_caml_exn\n\
\t.tagtype\t__olang_caml_exn i64\n\
__olang_caml_exn:\n\
\t.globl\t__olang_wasm_eh_throw_trampoline\n\
\t.type\t__olang_wasm_eh_throw_trampoline,@function\n\
__olang_wasm_eh_throw_trampoline:\n\
\t.functype\t__olang_wasm_eh_throw_trampoline (i64, i64) -> ()\n\
\tlocal.get\t1\n\
\tthrow\t\t__olang_caml_exn\n\
\tend_function\n\
\t.globl\t__olang_wasm_eh_try_trampoline\n\
\t.type\t__olang_wasm_eh_try_trampoline,@function\n\
__olang_wasm_eh_try_trampoline:\n\
\t.functype\t__olang_wasm_eh_try_trampoline (i64, i64, i64, i64) -> (i32)\n\
\t.local\t\ti64, i64\n\
\tglobal.get\t__stack_pointer\n\
\tlocal.set\t4\n\
\tblock\t\ti64\n\
\ttry_table\t(catch __olang_caml_exn 0)\n\
\tlocal.get\t2\n\
\tlocal.get\t1\n\
\ti32.wrap_i64\n\
\tcall_indirect\t(i64) -> (i64)\n\
\tlocal.set\t5\n\
\tlocal.get\t3\n\
\tlocal.get\t5\n\
\ti64.store\t0\n\
\ti32.const\t0\n\
\treturn\n\
\tend_try_table\n\
\tunreachable\n\
\tend_block\n\
\tlocal.set\t5\n\
\tlocal.get\t4\n\
\tglobal.set\t__stack_pointer\n\
\tlocal.get\t3\n\
\tlocal.get\t5\n\
\ti64.store\t0\n\
\ti32.const\t1\n\
\tend_function\n\
\t.globl\t__olang_wasm_get_sp\n\
\t.type\t__olang_wasm_get_sp,@function\n\
__olang_wasm_get_sp:\n\
\t.functype\t__olang_wasm_get_sp () -> (i64)\n\
\tglobal.get\t__stack_pointer\n\
\tend_function\n\
\t.globl\t__olang_wasm_set_sp\n\
\t.type\t__olang_wasm_set_sp,@function\n\
__olang_wasm_set_sp:\n\
\t.functype\t__olang_wasm_set_sp (i64) -> ()\n\
\tlocal.get\t0\n\
\tglobal.set\t__stack_pointer\n\
\tend_function\n";

/// Policy governing whether `@__olang_wasm_register_startup_hooks` enables WASI multicore threads.
enum WasmStartupThreadingMode {
    /// Standard single-domain `WebAssembly` runtime startup.
    SingleDomain,
    /// `wasm32-wasip1-threads` shared-memory multicore `Domain.spawn` startup.
    WasiMulticoreThreads,
}

/// Declared LLVM function handles for inline-assembly Wasm EH and `__stack_pointer` trampolines.
struct WasmStartupTrampolineDecls {
    /// `@__olang_wasm_eh_try_trampoline` function handle.
    try_tramp: mlir_sys::LLVMValueRef,
    /// `@__olang_wasm_eh_throw_trampoline` function handle.
    throw_tramp: mlir_sys::LLVMValueRef,
    /// `@__olang_wasm_get_sp` function handle.
    get_sp: mlir_sys::LLVMValueRef,
    /// `@__olang_wasm_set_sp` function handle.
    set_sp: mlir_sys::LLVMValueRef,
}

/// Appends Wasm EH / `__stack_pointer` module inline assembly and declares its four trampoline symbols.
///
/// # Arguments
/// * `llvm_ctx` - Active `LLVMContextRef`.
/// * `llvm_mod` - Target `LLVMModuleRef`.
/// * `pointer_width` - [`PointerBitWidth`] (`Bits32` or `Bits64`).
///
/// # Returns
/// [`WasmStartupTrampolineDecls`] referencing the four inline-assembly symbols.
///
/// # Safety
/// Caller must pass valid non-null `llvm_ctx` and `llvm_mod` handles in the same context.
unsafe fn declare_wasm_startup_trampolines(
    llvm_ctx: LLVMContextRef,
    llvm_mod: LLVMModuleRef,
    pointer_width: PointerBitWidth,
) -> WasmStartupTrampolineDecls {
    let asm_src = match pointer_width {
        PointerBitWidth::Bits32 => WASM32_STARTUP_EH_AND_SP_ASM,
        PointerBitWidth::Bits64 => WASM64_STARTUP_EH_AND_SP_ASM,
    };
    // SAFETY: Caller guarantees valid handles within `llvm_ctx`.
    unsafe {
        mlir_sys::LLVMAppendModuleInlineAsm(
            llvm_mod,
            asm_src.as_ptr().cast::<c_char>(),
            asm_src.len(),
        );
        let void_ty = LLVMVoidTypeInContext(llvm_ctx);
        let i32_ty = LLVMInt32TypeInContext(llvm_ctx);
        let i64_ty = LLVMInt64TypeInContext(llvm_ctx);
        let ptr_ty = LLVMPointerTypeInContext(llvm_ctx, 0);
        let word_ty = match pointer_width {
            PointerBitWidth::Bits32 => i32_ty,
            PointerBitWidth::Bits64 => i64_ty,
        };
        let mut try_params = [ptr_ty, ptr_ty, word_ty, ptr_ty];
        let try_tramp_ty = LLVMFunctionType(i32_ty, try_params.as_mut_ptr(), 4, 0);
        let try_tramp_fn = LLVMAddFunction(
            llvm_mod,
            c"__olang_wasm_eh_try_trampoline".as_ptr(),
            try_tramp_ty,
        );
        let mut throw_params = [ptr_ty, i64_ty];
        let throw_tramp_ty = LLVMFunctionType(void_ty, throw_params.as_mut_ptr(), 2, 0);
        let throw_tramp_fn = LLVMAddFunction(
            llvm_mod,
            c"__olang_wasm_eh_throw_trampoline".as_ptr(),
            throw_tramp_ty,
        );
        let get_sp_ty = LLVMFunctionType(word_ty, std::ptr::null_mut(), 0, 0);
        let get_sp_fn = LLVMAddFunction(llvm_mod, c"__olang_wasm_get_sp".as_ptr(), get_sp_ty);
        let mut set_sp_params = [word_ty];
        let set_sp_ty = LLVMFunctionType(void_ty, set_sp_params.as_mut_ptr(), 1, 0);
        let set_sp_fn = LLVMAddFunction(llvm_mod, c"__olang_wasm_set_sp".as_ptr(), set_sp_ty);
        WasmStartupTrampolineDecls {
            try_tramp: try_tramp_fn,
            throw_tramp: throw_tramp_fn,
            get_sp: get_sp_fn,
            set_sp: set_sp_fn,
        }
    }
}

/// Appends Wasm EH / `__stack_pointer` inline assembly and emits `@__olang_wasm_register_startup_hooks()`.
///
/// # Arguments
/// * `llvm_ctx` - Active `LLVMContextRef`.
/// * `llvm_mod` - Target `LLVMModuleRef`.
/// * `builder` - Active `LLVMBuilderRef`.
/// * `pointer_width` - [`PointerBitWidth`] (`Bits32` or `Bits64`).
/// * `wasm_threading` - [`WasmStartupThreadingMode`] controlling WASI multicore thread activation.
///
/// # Returns
/// Pair `(void_fn_ty, hooks_fn)` for `@__olang_wasm_register_startup_hooks`.
///
/// # Safety
/// Caller must pass valid non-null `llvm_ctx`, `llvm_mod`, and `builder` handles.
unsafe fn emit_wasm_startup_hooks_fn(
    llvm_ctx: LLVMContextRef,
    llvm_mod: LLVMModuleRef,
    builder: LLVMBuilderRef,
    pointer_width: PointerBitWidth,
    wasm_threading: &WasmStartupThreadingMode,
) -> (mlir_sys::LLVMTypeRef, mlir_sys::LLVMValueRef) {
    // SAFETY: Caller guarantees valid handles within `llvm_ctx`.
    unsafe {
        let decls = declare_wasm_startup_trampolines(llvm_ctx, llvm_mod, pointer_width);
        let void_ty = LLVMVoidTypeInContext(llvm_ctx);
        let ptr_ty = LLVMPointerTypeInContext(llvm_ctx, 0);

        let mut one_ptr = [ptr_ty];
        let reg_one_ty = LLVMFunctionType(void_ty, one_ptr.as_mut_ptr(), 1, 0);
        let reg_try = LLVMAddFunction(
            llvm_mod,
            c"olang_rt_register_wasm_eh_trampoline".as_ptr(),
            reg_one_ty,
        );
        let reg_throw = LLVMAddFunction(
            llvm_mod,
            c"olang_rt_register_wasm_eh_throw_trampoline".as_ptr(),
            reg_one_ty,
        );
        let mut two_ptrs = [ptr_ty, ptr_ty];
        let reg_sp_ty = LLVMFunctionType(void_ty, two_ptrs.as_mut_ptr(), 2, 0);
        let reg_sp = LLVMAddFunction(
            llvm_mod,
            c"olang_rt_register_wasm_sp_hooks".as_ptr(),
            reg_sp_ty,
        );

        let void_fn_ty = LLVMFunctionType(void_ty, std::ptr::null_mut(), 0, 0);
        let hooks_fn = LLVMAddFunction(
            llvm_mod,
            c"__olang_wasm_register_startup_hooks".as_ptr(),
            void_fn_ty,
        );
        ffi::LLVMSetLinkage(hooks_fn, ffi::LLVM_INTERNAL_LINKAGE);
        let bb = LLVMAppendBasicBlockInContext(llvm_ctx, hooks_fn, c"entry".as_ptr());
        LLVMPositionBuilderAtEnd(builder, bb);

        let mut a_try = [decls.try_tramp];
        let _ = LLVMBuildCall2(
            builder,
            reg_one_ty,
            reg_try,
            a_try.as_mut_ptr(),
            1,
            c"".as_ptr(),
        );
        let mut a_throw = [decls.throw_tramp];
        let _ = LLVMBuildCall2(
            builder,
            reg_one_ty,
            reg_throw,
            a_throw.as_mut_ptr(),
            1,
            c"".as_ptr(),
        );
        let mut a_sp = [decls.get_sp, decls.set_sp];
        let _ = LLVMBuildCall2(
            builder,
            reg_sp_ty,
            reg_sp,
            a_sp.as_mut_ptr(),
            2,
            c"".as_ptr(),
        );
        match wasm_threading {
            WasmStartupThreadingMode::SingleDomain => {}
            WasmStartupThreadingMode::WasiMulticoreThreads => {
                let en_thr = LLVMAddFunction(
                    llvm_mod,
                    c"olang_rt_enable_wasm_multicore_threads".as_ptr(),
                    void_fn_ty,
                );
                let _ = LLVMBuildCall2(
                    builder,
                    void_fn_ty,
                    en_thr,
                    std::ptr::null_mut(),
                    0,
                    c"".as_ptr(),
                );
            }
        }
        let _ = LLVMBuildRetVoid(builder);
        (void_fn_ty, hooks_fn)
    }
}

/// Emits `@main` and `@__main_argc_argv` forwarding through `@__olang_wasm_register_startup_hooks`.
///
/// # Arguments
/// * `llvm_ctx` - Active `LLVMContextRef`.
/// * `llvm_mod` - Target `LLVMModuleRef`.
/// * `builder` - Active `LLVMBuilderRef`.
/// * `entry_fn` - Defined `@olang_program_entry` function value.
/// * `run_main` - Pair `(run_main_ty, run_main_fn)` for `@olang_rt_run_main`.
/// * `wasm_hooks` - Pair `(void_fn_ty, hooks_fn)` for `@__olang_wasm_register_startup_hooks`.
///
/// # Safety
/// Caller must pass valid non-null `llvm_ctx`, `llvm_mod`, `builder`, and function/type handles.
unsafe fn emit_wasm_argc_argv_wrapper(
    llvm_ctx: LLVMContextRef,
    llvm_mod: LLVMModuleRef,
    builder: LLVMBuilderRef,
    entry_fn: mlir_sys::LLVMValueRef,
    run_main: (mlir_sys::LLVMTypeRef, mlir_sys::LLVMValueRef),
    wasm_hooks: (mlir_sys::LLVMTypeRef, mlir_sys::LLVMValueRef),
) {
    let (hooks_ty, hooks_fn) = wasm_hooks;
    // SAFETY: Caller guarantees valid handles within `llvm_ctx`.
    unsafe {
        let i32_ty = LLVMInt32TypeInContext(llvm_ctx);
        let ptr_ty = LLVMPointerTypeInContext(llvm_ctx, 0);
        let main_fn = emit_c_main_startup_entry(llvm_ctx, llvm_mod, builder, entry_fn, run_main);
        let mut argc_argv_params = [i32_ty, ptr_ty];
        let argc_argv_ty = LLVMFunctionType(i32_ty, argc_argv_params.as_mut_ptr(), 2, 0);
        let argc_argv_fn = LLVMAddFunction(llvm_mod, c"__main_argc_argv".as_ptr(), argc_argv_ty);
        let argc_argv_bb = LLVMAppendBasicBlockInContext(llvm_ctx, argc_argv_fn, c"entry".as_ptr());
        LLVMPositionBuilderAtEnd(builder, argc_argv_bb);
        let _ = LLVMBuildCall2(
            builder,
            hooks_ty,
            hooks_fn,
            std::ptr::null_mut(),
            0,
            c"".as_ptr(),
        );
        let mut fwd_args = [LLVMGetParam(argc_argv_fn, 0), LLVMGetParam(argc_argv_fn, 1)];
        let fwd_code = LLVMBuildCall2(
            builder,
            argc_argv_ty,
            main_fn,
            fwd_args.as_mut_ptr(),
            2,
            c"code".as_ptr(),
        );
        let _ = LLVMBuildRet(builder, fwd_code);
    }
}

/// Emits `WebAssembly` `Command` startup wrappers (`@main`, `@__main_argc_argv`, and freestanding `@_start`).
///
/// # Arguments
/// * `llvm_ctx` - Active `LLVMContextRef`.
/// * `llvm_mod` - Target `LLVMModuleRef`.
/// * `builder` - Active `LLVMBuilderRef`.
/// * `entry_fn` - Defined `@olang_program_entry` function value.
/// * `run_main` - Pair `(run_main_ty, run_main_fn)` for `@olang_rt_run_main`.
/// * `wasm_hooks` - Pair `(void_fn_ty, hooks_fn)` for `@__olang_wasm_register_startup_hooks`.
/// * `crt_mode` - [`WasmStartupCrtMode`] controlling freestanding `@_start` synthesis.
///
/// # Safety
/// Caller must pass valid non-null `llvm_ctx`, `llvm_mod`, `builder`, and function/type handles.
unsafe fn emit_wasm_command_entries(
    llvm_ctx: LLVMContextRef,
    llvm_mod: LLVMModuleRef,
    builder: LLVMBuilderRef,
    entry_fn: mlir_sys::LLVMValueRef,
    run_main: (mlir_sys::LLVMTypeRef, mlir_sys::LLVMValueRef),
    wasm_hooks: (mlir_sys::LLVMTypeRef, mlir_sys::LLVMValueRef),
    crt_mode: WasmStartupCrtMode,
) {
    let (run_main_ty, run_main_fn) = run_main;
    let (hooks_ty, hooks_fn) = wasm_hooks;
    // SAFETY: Caller guarantees valid handles within `llvm_ctx`.
    unsafe {
        emit_wasm_argc_argv_wrapper(llvm_ctx, llvm_mod, builder, entry_fn, run_main, wasm_hooks);
        if crt_mode == WasmStartupCrtMode::ExternalCrtMain {
            return;
        }
        let void_ty = LLVMVoidTypeInContext(llvm_ctx);
        let i32_ty = LLVMInt32TypeInContext(llvm_ctx);

        let void_fn_ty = LLVMFunctionType(void_ty, std::ptr::null_mut(), 0, 0);
        let pop_argv_fn = LLVMAddFunction(
            llvm_mod,
            c"olang_rt_wasi_populate_argv".as_ptr(),
            void_fn_ty,
        );
        let mut proc_exit_params = [i32_ty];
        let proc_exit_ty = LLVMFunctionType(void_ty, proc_exit_params.as_mut_ptr(), 1, 0);
        let proc_exit_fn = LLVMAddFunction(llvm_mod, c"__wasi_proc_exit".as_ptr(), proc_exit_ty);
        attach_function_string_attr(
            llvm_ctx,
            proc_exit_fn,
            "wasm-import-module",
            "wasi_snapshot_preview1",
        );
        attach_function_string_attr(llvm_ctx, proc_exit_fn, "wasm-import-name", "proc_exit");

        let start_fn = LLVMAddFunction(llvm_mod, c"_start".as_ptr(), void_fn_ty);
        attach_function_string_attr(llvm_ctx, start_fn, "wasm-export-name", "_start");
        let start_entry_bb = LLVMAppendBasicBlockInContext(llvm_ctx, start_fn, c"entry".as_ptr());
        let nonzero_bb = LLVMAppendBasicBlockInContext(llvm_ctx, start_fn, c"nonzero".as_ptr());
        let done_bb = LLVMAppendBasicBlockInContext(llvm_ctx, start_fn, c"done".as_ptr());

        LLVMPositionBuilderAtEnd(builder, start_entry_bb);
        let _ = LLVMBuildCall2(
            builder,
            hooks_ty,
            hooks_fn,
            std::ptr::null_mut(),
            0,
            c"".as_ptr(),
        );
        let _ = LLVMBuildCall2(
            builder,
            void_fn_ty,
            pop_argv_fn,
            std::ptr::null_mut(),
            0,
            c"".as_ptr(),
        );
        let mut run_args = [entry_fn];
        let code = LLVMBuildCall2(
            builder,
            run_main_ty,
            run_main_fn,
            run_args.as_mut_ptr(),
            1,
            c"code".as_ptr(),
        );
        let zero_i32 = LLVMConstInt(i32_ty, 0, 0);
        let is_nz = LLVMBuildICmp(
            builder,
            LLVMIntPredicate_LLVMIntNE,
            code,
            zero_i32,
            c"nz".as_ptr(),
        );
        let _ = LLVMBuildCondBr(builder, is_nz, nonzero_bb, done_bb);

        LLVMPositionBuilderAtEnd(builder, nonzero_bb);
        let mut exit_args = [code];
        let _ = LLVMBuildCall2(
            builder,
            proc_exit_ty,
            proc_exit_fn,
            exit_args.as_mut_ptr(),
            1,
            c"".as_ptr(),
        );
        let _ = LLVMBuildUnreachable(builder);

        LLVMPositionBuilderAtEnd(builder, done_bb);
        let _ = LLVMBuildRetVoid(builder);
    }
}

/// Emits idempotent `WebAssembly` `Reactor` `@_initialize()` guarded by `@__olang_wasm_initialized`.
///
/// # Arguments
/// * `llvm_ctx` - Active `LLVMContextRef`.
/// * `llvm_mod` - Target `LLVMModuleRef`.
/// * `builder` - Active `LLVMBuilderRef`.
/// * `entry_fn` - Defined `@olang_program_entry` function value.
/// * `run_main` - Pair `(run_main_ty, run_main_fn)` for `@olang_rt_run_main`.
/// * `wasm_hooks` - Pair `(void_fn_ty, hooks_fn)` for `@__olang_wasm_register_startup_hooks`.
///
/// # Safety
/// Caller must pass valid non-null `llvm_ctx`, `llvm_mod`, `builder`, and function/type handles.
unsafe fn emit_wasm_reactor_entry(
    llvm_ctx: LLVMContextRef,
    llvm_mod: LLVMModuleRef,
    builder: LLVMBuilderRef,
    entry_fn: mlir_sys::LLVMValueRef,
    run_main: (mlir_sys::LLVMTypeRef, mlir_sys::LLVMValueRef),
    wasm_hooks: (mlir_sys::LLVMTypeRef, mlir_sys::LLVMValueRef),
) {
    let (run_main_ty, run_main_fn) = run_main;
    let (hooks_ty, hooks_fn) = wasm_hooks;
    // SAFETY: Caller guarantees valid handles within `llvm_ctx`.
    unsafe {
        let void_ty = LLVMVoidTypeInContext(llvm_ctx);
        let i1_ty = LLVMInt1TypeInContext(llvm_ctx);

        let init_flag_gv = LLVMAddGlobal(llvm_mod, i1_ty, c"__olang_wasm_initialized".as_ptr());
        LLVMSetInitializer(init_flag_gv, LLVMConstInt(i1_ty, 0, 0));
        ffi::LLVMSetLinkage(init_flag_gv, ffi::LLVM_INTERNAL_LINKAGE);
        LLVMSetAlignment(init_flag_gv, 1);

        let void_fn_ty = LLVMFunctionType(void_ty, std::ptr::null_mut(), 0, 0);
        let init_fn = LLVMAddFunction(llvm_mod, c"_initialize".as_ptr(), void_fn_ty);
        attach_function_string_attr(llvm_ctx, init_fn, "wasm-export-name", "_initialize");
        let entry_bb = LLVMAppendBasicBlockInContext(llvm_ctx, init_fn, c"entry".as_ptr());
        let run_bb = LLVMAppendBasicBlockInContext(llvm_ctx, init_fn, c"init".as_ptr());
        let done_bb = LLVMAppendBasicBlockInContext(llvm_ctx, init_fn, c"done".as_ptr());

        LLVMPositionBuilderAtEnd(builder, entry_bb);
        let already = LLVMBuildLoad2(builder, i1_ty, init_flag_gv, c"already".as_ptr());
        let _ = LLVMBuildCondBr(builder, already, done_bb, run_bb);

        LLVMPositionBuilderAtEnd(builder, run_bb);
        let _ = LLVMBuildStore(builder, LLVMConstInt(i1_ty, 1, 0), init_flag_gv);
        let _ = LLVMBuildCall2(
            builder,
            hooks_ty,
            hooks_fn,
            std::ptr::null_mut(),
            0,
            c"".as_ptr(),
        );
        let mut run_args = [entry_fn];
        let _ = LLVMBuildCall2(
            builder,
            run_main_ty,
            run_main_fn,
            run_args.as_mut_ptr(),
            1,
            c"".as_ptr(),
        );
        let _ = LLVMBuildBr(builder, done_bb);

        LLVMPositionBuilderAtEnd(builder, done_bb);
        let _ = LLVMBuildRetVoid(builder);
    }
}

/// Populates `@olang_program_entry` and target entrypoints (`@main`, `@_start`, `@_initialize`).
///
/// # Arguments
/// * `llvm_ctx` - Owning `LLVMContextRef`.
/// * `llvm_mod` - Target `LLVMModuleRef`.
/// * `cfg` - [`StartupModuleConfig`] specifying format, symbols, and `Stdlib` flush mode.
///
/// # Safety
/// Caller must pass valid non-null `llvm_ctx` and `llvm_mod` handles belonging to the same context.
unsafe fn populate_startup_functions(
    llvm_ctx: LLVMContextRef,
    llvm_mod: LLVMModuleRef,
    cfg: &StartupModuleConfig<'_>,
) {
    // SAFETY: Caller guarantees valid `llvm_ctx` and `llvm_mod`; `OwnedLlvmBuilder` disposes on return.
    unsafe {
        let void_ty = LLVMVoidTypeInContext(llvm_ctx);
        let i32_ty = LLVMInt32TypeInContext(llvm_ctx);
        let i64_ty = LLVMInt64TypeInContext(llvm_ctx);
        let ptr_ty = LLVMPointerTypeInContext(llvm_ctx, 0);

        let mut run_main_params = [ptr_ty];
        let run_main_ty = LLVMFunctionType(i32_ty, run_main_params.as_mut_ptr(), 1, 0);
        let run_main_sym = match cfg.runtime_mode {
            StartupRuntimeMode::FullRuntime => c"olang_rt_run_main",
            StartupRuntimeMode::LeafBootstrap => c"olang_rt_run_leaf_main",
        };
        let run_main_fn = LLVMAddFunction(llvm_mod, run_main_sym.as_ptr(), run_main_ty);

        let mut unit_init_params = [ptr_ty];
        let unit_init_ty = LLVMFunctionType(i64_ty, unit_init_params.as_mut_ptr(), 1, 0);
        let entry_fn = LLVMAddFunction(llvm_mod, c"olang_program_entry".as_ptr(), unit_init_ty);
        let entry_bb = LLVMAppendBasicBlockInContext(llvm_ctx, entry_fn, c"entry".as_ptr());

        let builder = OwnedLlvmBuilder(LLVMCreateBuilderInContext(llvm_ctx));
        LLVMPositionBuilderAtEnd(builder.0, entry_bb);

        if cfg.runtime_mode == StartupRuntimeMode::FullRuntime
            && let Some(sm_cstr) = cfg.stackmap_sym
        {
            emit_startup_stackmap_registration(llvm_ctx, llvm_mod, builder.0, cfg.obj_fmt, sm_cstr);
        }
        if matches!(cfg.bin_fmt, StartupBinaryFormat::Wasm { .. }) {
            let exact_gc_ty = LLVMFunctionType(void_ty, std::ptr::null_mut(), 0, 0);
            let exact_gc_fn = LLVMAddFunction(
                llvm_mod,
                c"olang_rt_enable_exact_shadow_stack_gc".as_ptr(),
                exact_gc_ty,
            );
            let _ = LLVMBuildCall2(
                builder.0,
                exact_gc_ty,
                exact_gc_fn,
                std::ptr::null_mut(),
                0,
                c"".as_ptr(),
            );
        }
        if !cfg.enabled_subsystems.is_empty() {
            let sub_fn_ty = LLVMFunctionType(void_ty, std::ptr::null_mut(), 0, 0);
            for &subsys in cfg.enabled_subsystems {
                let sub_fn =
                    LLVMAddFunction(llvm_mod, subsys.enable_symbol_cstr().as_ptr(), sub_fn_ty);
                let _ = LLVMBuildCall2(
                    builder.0,
                    sub_fn_ty,
                    sub_fn,
                    std::ptr::null_mut(),
                    0,
                    c"".as_ptr(),
                );
            }
        }

        let ds_param = LLVMGetParam(entry_fn, 0);
        for init_cstr in cfg.c_init_syms {
            let init_fn = LLVMAddFunction(llvm_mod, init_cstr.as_ptr(), unit_init_ty);
            let mut call_args = [ds_param];
            let _ = LLVMBuildCall2(
                builder.0,
                unit_init_ty,
                init_fn,
                call_args.as_mut_ptr(),
                1,
                c"".as_ptr(),
            );
        }

        let unit_val = LLVMConstInt(i64_ty, 1, 0);
        if cfg.at_exit_policy == StdlibAtExitPolicy::FlushAtExit {
            let mut at_exit_params = [i64_ty];
            let at_exit_ty = LLVMFunctionType(i64_ty, at_exit_params.as_mut_ptr(), 1, 0);
            let at_exit_fn = LLVMAddFunction(
                llvm_mod,
                c"olang_prim_Stdlib_do_at_exit".as_ptr(),
                at_exit_ty,
            );
            let mut at_exit_args = [unit_val];
            let _ = LLVMBuildCall2(
                builder.0,
                at_exit_ty,
                at_exit_fn,
                at_exit_args.as_mut_ptr(),
                1,
                c"".as_ptr(),
            );
        }
        let _ = LLVMBuildRet(builder.0, unit_val);
        dispatch_startup_target_entrypoints(
            llvm_ctx,
            llvm_mod,
            builder.0,
            entry_fn,
            (run_main_ty, run_main_fn),
            cfg,
        );
    }
}

/// Emits `@__olang_wasm_drive_child_fiber`, either as a dead-strip no-op or direct fiber bridge.
///
/// # Arguments
/// * `llvm_ctx` - Active `LLVMContextRef`.
/// * `llvm_mod` - Target `LLVMModuleRef`.
/// * `builder` - Active `LLVMBuilderRef`.
/// * `pointer_width` - [`PointerBitWidth`] (`Bits32` or `Bits64`).
/// * `effects_mode` - [`WasmStartupEffectsMode`] (`ElidedNoop` or `DirectFiberDriver`).
///
/// # Safety
/// Caller must pass valid non-null `llvm_ctx`, `llvm_mod`, and `builder` handles.
unsafe fn emit_wasm_child_fiber_bridge_fn(
    llvm_ctx: LLVMContextRef,
    llvm_mod: LLVMModuleRef,
    builder: LLVMBuilderRef,
    pointer_width: PointerBitWidth,
    effects_mode: WasmStartupEffectsMode,
) {
    // SAFETY: Caller guarantees valid handles within `llvm_ctx`.
    unsafe {
        let void_ty = LLVMVoidTypeInContext(llvm_ctx);
        let word_ty = match pointer_width {
            PointerBitWidth::Bits32 => LLVMInt32TypeInContext(llvm_ctx),
            PointerBitWidth::Bits64 => LLVMInt64TypeInContext(llvm_ctx),
        };
        let mut params = [word_ty];
        let bridge_ty = LLVMFunctionType(void_ty, params.as_mut_ptr(), 1, 0);
        let bridge_fn = LLVMAddFunction(
            llvm_mod,
            c"__olang_wasm_drive_child_fiber".as_ptr(),
            bridge_ty,
        );
        let bb = LLVMAppendBasicBlockInContext(llvm_ctx, bridge_fn, c"entry".as_ptr());
        LLVMPositionBuilderAtEnd(builder, bb);
        match effects_mode {
            WasmStartupEffectsMode::ElidedNoop => {}
            WasmStartupEffectsMode::DirectFiberDriver => {
                let impl_fn = LLVMAddFunction(
                    llvm_mod,
                    c"olang_rt_wasm_drive_child_fiber".as_ptr(),
                    bridge_ty,
                );
                let mut fwd = [LLVMGetParam(bridge_fn, 0)];
                let _ = LLVMBuildCall2(
                    builder,
                    bridge_ty,
                    impl_fn,
                    fwd.as_mut_ptr(),
                    1,
                    c"".as_ptr(),
                );
            }
        }
        let _ = LLVMBuildRetVoid(builder);
    }
}

/// Emits format-specific host or `WebAssembly` entrypoints (`@main`, `@_start`, `@_initialize`).
///
/// # Arguments
/// * `llvm_ctx` - Owning `LLVMContextRef`.
/// * `llvm_mod` - Target `LLVMModuleRef`.
/// * `builder` - Active `LLVMBuilderRef`.
/// * `entry_fn` - Defined `@olang_program_entry` function value.
/// * `run_main` - Pair `(run_main_ty, run_main_fn)` for `@olang_rt_run_main`.
/// * `cfg` - [`StartupModuleConfig`] specifying binary format and Wasm options.
///
/// # Safety
/// Caller must pass valid non-null `llvm_ctx`, `llvm_mod`, `builder`, and function/type handles.
unsafe fn dispatch_startup_target_entrypoints(
    llvm_ctx: LLVMContextRef,
    llvm_mod: LLVMModuleRef,
    builder: LLVMBuilderRef,
    entry_fn: mlir_sys::LLVMValueRef,
    run_main: (mlir_sys::LLVMTypeRef, mlir_sys::LLVMValueRef),
    cfg: &StartupModuleConfig<'_>,
) {
    // SAFETY: Caller guarantees valid handles within `llvm_ctx`.
    unsafe {
        match cfg.bin_fmt {
            StartupBinaryFormat::MachO64
            | StartupBinaryFormat::Elf64
            | StartupBinaryFormat::CoffPe64 => {
                let _ = emit_c_main_startup_entry(llvm_ctx, llvm_mod, builder, entry_fn, run_main);
            }
            StartupBinaryFormat::Wasm {
                exec_model,
                pointer_width,
            } => {
                let wasm_hooks = emit_wasm_startup_hooks_fn(
                    llvm_ctx,
                    llvm_mod,
                    builder,
                    pointer_width,
                    &cfg.wasm_threading,
                );
                emit_wasm_child_fiber_bridge_fn(
                    llvm_ctx,
                    llvm_mod,
                    builder,
                    pointer_width,
                    cfg.wasm_effects_mode,
                );
                match exec_model {
                    WasmExecModel::Command => {
                        emit_wasm_command_entries(
                            llvm_ctx,
                            llvm_mod,
                            builder,
                            entry_fn,
                            run_main,
                            wasm_hooks,
                            cfg.wasm_crt_mode,
                        );
                    }
                    WasmExecModel::Reactor => {
                        emit_wasm_reactor_entry(
                            llvm_ctx, llvm_mod, builder, entry_fn, run_main, wasm_hooks,
                        );
                    }
                }
            }
        }
    }
}

/// Converts `raw` into a NUL-checked [`CString`], mapping interior NUL errors to [`OlangError::LlvmCodegen`].
///
/// # Arguments
/// * `raw` - Candidate UTF-8 string.
/// * `target_triple` - Target triple context for diagnostics.
/// * `artifact` - Source unit filename for diagnostics.
///
/// # Returns
/// Validated [`CString`].
///
/// # Errors
/// Returns [`OlangError::LlvmCodegen`] if `raw` contains an interior NUL byte.
fn cstring_for_codegen(raw: &str, target_triple: &str, artifact: &str) -> OlangResult<CString> {
    CString::new(raw).map_err(|err| OlangError::LlvmCodegen {
        target_triple: target_triple.to_owned(),
        artifact: artifact.to_owned(),
        reason: format!("interior NUL byte in LLVM C-API string: {err}"),
    })
}

/// Reads an owned LLVM `char*` message (disposing via `LLVMDisposeMessage`) or returns `fallback` if null.
///
/// # Arguments
/// * `msg_ptr` - Potentially null C string allocated by `LLVMCreateMessage`.
/// * `fallback` - Static fallback message when `msg_ptr.is_null()`.
///
/// # Returns
/// Decoded UTF-8 (lossy) diagnostic string.
fn take_llvm_c_message(msg_ptr: *mut c_char, fallback: &'static str) -> String {
    if msg_ptr.is_null() {
        return String::from(fallback);
    }
    // SAFETY: Non-null `msg_ptr` was allocated by LLVM's C API and is NUL-terminated;
    // `LLVMDisposeMessage` releases it immediately after copying.
    unsafe {
        let text = CStr::from_ptr(msg_ptr).to_string_lossy().into_owned();
        LLVMDisposeMessage(msg_ptr);
        text
    }
}

/// Maps [`OptimizationLevel`] to `LLVMCodeGenOptLevel` (`0..=3`).
///
/// # Arguments
/// * `opt_level` - Compiler [`OptimizationLevel`].
///
/// # Returns
/// `LLVMCodeGenOptLevel` discriminant (`0` = None, `1` = Less, `2` = Default, `3` = Aggressive).
const fn codegen_opt_level(opt_level: OptimizationLevel) -> c_uint {
    match opt_level {
        OptimizationLevel::O0 => 0,
        OptimizationLevel::O1 => 1,
        OptimizationLevel::O2 => 2,
        OptimizationLevel::O3 => 3,
    }
}

/// Maps `(opt_level, lto_mode)` to its static NUL-terminated LLVM 23 optimization pipeline string.
///
/// # Arguments
/// * `opt_level` - Compiler [`OptimizationLevel`].
/// * `lto_mode` - Selected [`LtoMode`].
///
/// # Returns
/// Static `&'static CStr` pipeline descriptor.
const fn opt_pipeline_cstr(opt_level: OptimizationLevel, lto_mode: LtoMode) -> &'static CStr {
    match (lto_mode, opt_level) {
        (LtoMode::Disabled | LtoMode::ThinLto | LtoMode::FullLto, OptimizationLevel::O0) => {
            c"default<O0>"
        }
        (LtoMode::Disabled, OptimizationLevel::O1) => c"default<O1>",
        (LtoMode::Disabled, OptimizationLevel::O2) => c"default<O2>",
        (LtoMode::Disabled, OptimizationLevel::O3) => c"default<O3>",
        (LtoMode::ThinLto, OptimizationLevel::O1) => c"thinlto-pre-link<O1>",
        (LtoMode::ThinLto, OptimizationLevel::O2) => c"thinlto-pre-link<O2>",
        (LtoMode::ThinLto, OptimizationLevel::O3) => c"thinlto-pre-link<O3>",
        (LtoMode::FullLto, OptimizationLevel::O1) => c"lto-pre-link<O1>",
        (LtoMode::FullLto, OptimizationLevel::O2) => c"lto-pre-link<O2>",
        (LtoMode::FullLto, OptimizationLevel::O3) => c"lto-pre-link<O3>",
    }
}

/// Configures `-pgo-test-profile-file=<profdata_path>` under [`PGO_CLI_LOCK`] and runs `pgo_pass`.
///
/// # Arguments
/// * `llvm_mod` - Target `LLVMModuleRef`.
/// * `profdata_path` - Validated `.profdata` filesystem path (guaranteed free of interior NUL bytes).
/// * `pgo_pass` - Static NUL-terminated pass pipeline (`"pgo-instr-use"`).
/// * `tm` - Target `LLVMTargetMachineRef`.
/// * `pb_opts` - Configured `LLVMPassBuilderOptionsRef`.
/// * `spec` - [`CodegenPassSpec`] carrying target triple and artifact diagnostics.
///
/// # Errors
/// Returns [`OlangError::LlvmCodegen`] if `LLVMRunPasses` fails on `pgo_pass`.
fn run_pgo_instr_use_pass(
    llvm_mod: LLVMModuleRef,
    profdata_path: &Path,
    pgo_pass: &CStr,
    tm: ffi::LLVMTargetMachineRef,
    pb_opts: ffi::LLVMPassBuilderOptionsRef,
    spec: &CodegenPassSpec<'_>,
) -> OlangResult<()> {
    let path_str = profdata_path.to_string_lossy().into_owned();
    let flag_cstr = CString::new(format!("-pgo-test-profile-file={path_str}")).unwrap_or_default();
    let mut guard = PGO_CLI_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if guard.as_deref() != Some(path_str.as_str()) {
        let argv = [c"olang".as_ptr(), flag_cstr.as_ptr()];
        // SAFETY: `argv` holds 2 valid NUL-terminated C string pointers; serialized by `PGO_CLI_LOCK`.
        unsafe {
            ffi::LLVMParseCommandLineOptions(2, argv.as_ptr(), c"olang-pgo".as_ptr());
        }
        *guard = Some(path_str);
    }
    let res = run_single_pass_pipeline(llvm_mod, pgo_pass, tm, pb_opts, spec);
    drop(guard);
    res
}

/// Runs a single NUL-terminated LLVM 23 `PassBuilder` pipeline over `llvm_mod`.
///
/// # Arguments
/// * `llvm_mod` - Target `LLVMModuleRef`.
/// * `passes` - Static NUL-terminated pass pipeline string.
/// * `tm` - Target `LLVMTargetMachineRef`.
/// * `pb_opts` - Configured `LLVMPassBuilderOptionsRef`.
/// * `spec` - [`CodegenPassSpec`] carrying target triple and artifact diagnostics.
///
/// # Errors
/// Returns [`OlangError::LlvmCodegen`] if `LLVMRunPasses` returns a non-null `LLVMErrorRef`.
fn run_single_pass_pipeline(
    llvm_mod: LLVMModuleRef,
    passes: &CStr,
    tm: ffi::LLVMTargetMachineRef,
    pb_opts: ffi::LLVMPassBuilderOptionsRef,
    spec: &CodegenPassSpec<'_>,
) -> OlangResult<()> {
    // SAFETY: `llvm_mod`, `tm`, and `pb_opts` are valid non-null LLVM 23 handles; non-null
    // `LLVMErrorRef` is consumed and freed via `LLVMGetErrorMessage` + `LLVMDisposeErrorMessage`.
    unsafe {
        let err_ref = ffi::LLVMRunPasses(llvm_mod, passes.as_ptr(), tm, pb_opts);
        if !err_ref.is_null() {
            let err_ptr = ffi::LLVMGetErrorMessage(err_ref);
            let reason = CStr::from_ptr(err_ptr).to_string_lossy().into_owned();
            ffi::LLVMDisposeErrorMessage(err_ptr);
            return Err(OlangError::LlvmCodegen {
                target_triple: spec.triple.as_str().to_owned(),
                artifact: spec.artifact.to_owned(),
                reason,
            });
        }
    }
    Ok(())
}

/// Internal pre-optimization barrier function symbol protecting non-constant
/// `inttoptr i64 -> ptr addrspace(1)` GC roots from `InstCombine` `ptrtoint(inttoptr(x)) -> x`
/// folding prior to `RewriteStatepointsForGC`.
const GC_I64_TO_PTR1_SHIELD_SYM: &CStr = c"__olang_gc_i64_to_ptr1";

/// Bitfield payload `Ref << (InaccessibleMem * 2)` (`1 << 2 = 4`) for LLVM 23's `memory` enum
/// attribute (`memory(inaccessiblemem: read)`), keeping `@__olang_gc_i64_to_ptr1` pure/dead-code-eliminable
/// and non-aliasing with heap memory while preventing `SinkPass` from sinking it past GC safepoint branches.
const LLVM_MEMORY_INACCESSIBLEMEM_READ: u64 = 4;

/// Declares `@__olang_gc_i64_to_ptr1(i64) -> ptr addrspace(1)` with `nounwind`, `willreturn`, and
/// `memory(inaccessiblemem: read)` enum attributes so LLVM optimization passes never sink it across
/// GC safepoints or fold `ptrtoint(inttoptr(x))` away.
///
/// # Arguments
/// * `ctx` - Owning `LLVMContextRef`.
/// * `llvm_mod` - Target `LLVMModuleRef`.
/// * `shield_fn_ty` - `(i64) -> ptr addrspace(1)` `LLVMTypeRef`.
///
/// # Returns
/// Declared `LLVMValueRef` for `@__olang_gc_i64_to_ptr1`.
///
/// # Safety
/// `ctx`, `llvm_mod`, and `shield_fn_ty` must be valid live handles belonging to the same context.
unsafe fn declare_gc_i64_to_ptr1_shield(
    ctx: LLVMContextRef,
    llvm_mod: LLVMModuleRef,
    shield_fn_ty: mlir_sys::LLVMTypeRef,
) -> mlir_sys::LLVMValueRef {
    // SAFETY: `ctx`, `llvm_mod`, and `shield_fn_ty` are valid live LLVM 23 handles in the same context.
    unsafe {
        let f = LLVMAddFunction(llvm_mod, GC_I64_TO_PTR1_SHIELD_SYM.as_ptr(), shield_fn_ty);
        for (attr_name, val) in [
            (&b"nounwind"[..], 0_u64),
            (&b"willreturn"[..], 0_u64),
            (&b"memory"[..], LLVM_MEMORY_INACCESSIBLEMEM_READ),
        ] {
            let kind = LLVMGetEnumAttributeKindForName(
                attr_name.as_ptr().cast::<c_char>(),
                attr_name.len(),
            );
            let attr = LLVMCreateEnumAttribute(ctx, kind, val);
            LLVMAddAttributeAtIndex(f, ffi::LLVM_ATTRIBUTE_FUNCTION_INDEX, attr);
        }
        f
    }
}

/// Replaces non-constant `inttoptr i64 -> ptr addrspace(1)` casts with calls to the pure barrier
/// declaration `@__olang_gc_i64_to_ptr1(i64) -> ptr addrspace(1)` before `-O1`/`-O2`/`-O3` runs,
/// preventing `InstCombine` from folding `ptrtoint(inttoptr(x))` into un-relocated `i64` values.
///
/// # Arguments
/// * `llvm_mod` - Unoptimized `LLVMModuleRef` prior to `LLVMRunPasses`.
fn shield_addrspace1_inttoptrs_before_opt(llvm_mod: LLVMModuleRef) {
    // SAFETY: Walks `llvm_mod`'s intrusive function/block/instruction lists advancing `next_inst`
    // before mutating/erasing `inst`. `builder` is owned and disposed via `LLVMDisposeBuilder`.
    unsafe {
        let ctx = LLVMGetModuleContext(llvm_mod);
        let i64_ty = LLVMInt64TypeInContext(ctx);
        let ptr_as1_ty = LLVMPointerTypeInContext(ctx, 1);
        let mut param_tys = [i64_ty];
        let shield_fn_ty = LLVMFunctionType(ptr_as1_ty, param_tys.as_mut_ptr(), 1, 0);
        let builder = LLVMCreateBuilderInContext(ctx);
        let mut shield_fn: mlir_sys::LLVMValueRef = std::ptr::null_mut();
        let mut func = LLVMGetFirstFunction(llvm_mod);
        while !func.is_null() {
            if !ffi::LLVMGetGC(func).is_null() {
                let mut bb = LLVMGetFirstBasicBlock(func);
                while !bb.is_null() {
                    let mut inst = LLVMGetFirstInstruction(bb);
                    while !inst.is_null() {
                        let next_inst = LLVMGetNextInstruction(inst);
                        if !LLVMIsAIntToPtrInst(inst).is_null() && LLVMTypeOf(inst) == ptr_as1_ty {
                            let src = LLVMGetOperand(inst, 0);
                            if LLVMTypeOf(src) == i64_ty {
                                if shield_fn.is_null() {
                                    shield_fn =
                                        declare_gc_i64_to_ptr1_shield(ctx, llvm_mod, shield_fn_ty);
                                }
                                let mut args = [src];
                                LLVMPositionBuilderBefore(builder, inst);
                                let call = LLVMBuildCall2(
                                    builder,
                                    shield_fn_ty,
                                    shield_fn,
                                    args.as_mut_ptr(),
                                    1,
                                    c"".as_ptr(),
                                );
                                LLVMReplaceAllUsesWith(inst, call);
                                LLVMInstructionEraseFromParent(inst);
                            }
                        }
                        inst = next_inst;
                    }
                    bb = LLVMGetNextBasicBlock(bb);
                }
            }
            func = LLVMGetNextFunction(func);
        }
        LLVMDisposeBuilder(builder);
    }
}

/// Lowers `@__olang_gc_i64_to_ptr1(i64)` barrier calls back into `inttoptr i64 -> ptr addrspace(1)`
/// casts and deletes the temporary declaration immediately prior to `rewrite-statepoints-for-gc`.
///
/// # Arguments
/// * `llvm_mod` - Optimized `LLVMModuleRef` prior to `rewrite-statepoints-for-gc`.
fn unshield_addrspace1_inttoptrs_for_statepoints(llvm_mod: LLVMModuleRef) {
    // SAFETY: Walks `llvm_mod`'s intrusive function/block/instruction lists advancing `next_inst`
    // before replacing/erasing `inst`, then deletes `shield_fn` once zero uses remain.
    unsafe {
        let shield_fn = LLVMGetNamedFunction(llvm_mod, GC_I64_TO_PTR1_SHIELD_SYM.as_ptr());
        if shield_fn.is_null() {
            return;
        }
        let ctx = LLVMGetModuleContext(llvm_mod);
        let ptr_as1_ty = LLVMPointerTypeInContext(ctx, 1);
        let builder = LLVMCreateBuilderInContext(ctx);
        let mut func = LLVMGetFirstFunction(llvm_mod);
        while !func.is_null() {
            let mut bb = LLVMGetFirstBasicBlock(func);
            while !bb.is_null() {
                let mut inst = LLVMGetFirstInstruction(bb);
                while !inst.is_null() {
                    let next_inst = LLVMGetNextInstruction(inst);
                    if !LLVMIsACallInst(inst).is_null() && LLVMGetCalledValue(inst) == shield_fn {
                        let arg0 = LLVMGetOperand(inst, 0);
                        LLVMPositionBuilderBefore(builder, inst);
                        let raw_ptr = LLVMBuildIntToPtr(builder, arg0, ptr_as1_ty, c"".as_ptr());
                        LLVMReplaceAllUsesWith(inst, raw_ptr);
                        LLVMInstructionEraseFromParent(inst);
                    }
                    inst = next_inst;
                }
                bb = LLVMGetNextBasicBlock(bb);
            }
            func = LLVMGetNextFunction(func);
        }
        LLVMDisposeBuilder(builder);
        LLVMDeleteFunction(shield_fn);
    }
}

/// Expands SIMD vector `inttoptr <N x iK> -> <N x ptr addrspace(...)>` casts produced by
/// `SLPVectorizer` into lane-wise `extractelement` + scalar `inttoptr` + `insertelement`
/// sequences so LLVM 23's `RewriteStatepointsForGC` `findBasePointer` sees only scalar `inttoptr`s.
///
/// # Arguments
/// * `llvm_mod` - Optimized `LLVMModuleRef` prior to `rewrite-statepoints-for-gc`.
fn scalarize_vector_inttoptrs_for_statepoints(llvm_mod: LLVMModuleRef) {
    // SAFETY: Iterates LLVM's intrusive function/block/instruction lists advancing `next_inst`
    // before mutating/erasing `inst`. `builder` is owned and disposed via `LLVMDisposeBuilder`.
    unsafe {
        let ctx = LLVMGetModuleContext(llvm_mod);
        let i32_ty = LLVMInt32TypeInContext(ctx);
        let builder = LLVMCreateBuilderInContext(ctx);
        let mut func = LLVMGetFirstFunction(llvm_mod);
        while !func.is_null() {
            let mut bb = LLVMGetFirstBasicBlock(func);
            while !bb.is_null() {
                let mut inst = LLVMGetFirstInstruction(bb);
                while !inst.is_null() {
                    let next_inst = LLVMGetNextInstruction(inst);
                    if !LLVMIsAIntToPtrInst(inst).is_null() {
                        let res_ty = LLVMTypeOf(inst);
                        if LLVMGetTypeKind(res_ty) == LLVMTypeKind_LLVMVectorTypeKind {
                            let lanes = LLVMGetVectorSize(res_ty);
                            let elem_ptr_ty = LLVMGetElementType(res_ty);
                            let src_vec = LLVMGetOperand(inst, 0);
                            LLVMPositionBuilderBefore(builder, inst);
                            let mut acc = LLVMGetPoison(res_ty);
                            for lane in 0..lanes {
                                let idx = LLVMConstInt(i32_ty, u64::from(lane), 0);
                                let elem_int =
                                    LLVMBuildExtractElement(builder, src_vec, idx, c"".as_ptr());
                                let elem_ptr =
                                    LLVMBuildIntToPtr(builder, elem_int, elem_ptr_ty, c"".as_ptr());
                                acc = LLVMBuildInsertElement(
                                    builder,
                                    acc,
                                    elem_ptr,
                                    idx,
                                    c"".as_ptr(),
                                );
                            }
                            LLVMReplaceAllUsesWith(inst, acc);
                            LLVMInstructionEraseFromParent(inst);
                        }
                    }
                    inst = next_inst;
                }
                bb = LLVMGetNextBasicBlock(bb);
            }
            func = LLVMGetNextFunction(func);
        }
        LLVMDisposeBuilder(builder);
    }
}

/// Maps [`FramePointerMode`] to its static NUL-terminated `"frame-pointer"` attribute value.
///
/// # Arguments
/// * `mode` - Selected [`FramePointerMode`].
///
/// # Returns
/// `c"none"`, `c"all"`, or `c"non-leaf"`.
const fn frame_pointer_attr_cstr(mode: FramePointerMode) -> &'static CStr {
    match mode {
        FramePointerMode::None => c"none",
        FramePointerMode::AllFrames => c"all",
        FramePointerMode::OmitIfLeaf => c"non-leaf",
    }
}

/// Lowers any remaining `arith`, `cf`, and `func` MLIR operations into pure `llvm` dialect operations.
///
/// # Arguments
/// * `ctx` - Active `MlirContext`.
/// * `mlir_mod` - Parsed `MlirModule` to convert in place.
/// * `fault` - Active [`BackendFault`] mode.
///
/// # Returns
/// `MlirLogicalResult` (`value != 0` on success).
fn run_mlir_to_llvm_dialect_passes(
    ctx: MlirContext,
    mlir_mod: MlirModule,
    fault: BackendFault,
) -> MlirLogicalResult {
    if fault == BackendFault::MlirConversionPassFailure {
        return MlirLogicalResult { value: 0 };
    }
    // SAFETY: `ctx` and `mlir_mod` are valid live MLIR C-API handles; `mlirPassManagerAddOwnedPass`
    // transfers ownership of each newly created conversion pass to `pm`, which is destroyed on drop.
    unsafe {
        let pm = OwnedMlirPassManager(mlirPassManagerCreate(ctx));
        mlirPassManagerAddOwnedPass(pm.0, mlirCreateConversionArithToLLVMConversionPass());
        mlirPassManagerAddOwnedPass(pm.0, mlirCreateConversionConvertControlFlowToLLVMPass());
        mlirPassManagerAddOwnedPass(pm.0, mlirCreateConversionConvertFuncToLLVMPass());
        mlirPassManagerAddOwnedPass(pm.0, mlirCreateConversionReconcileUnrealizedCastsPass());
        let module_op = mlirModuleGetOperation(mlir_mod);
        mlirPassManagerRunOnOp(pm.0, module_op)
    }
}

/// Normalizes Rust/GNU target triple architecture aliases (such as `"riscv64gc-*"` -> `"riscv64-*"`)
/// into canonical LLVM `Triple` strings accepted by `LLVMGetTargetFromTriple`.
///
/// # Arguments
/// * `raw_triple` - Validated target triple string (e.g. `"riscv64gc-unknown-linux-gnu"`).
///
/// # Returns
/// Canonical LLVM target triple string.
#[must_use]
pub fn normalize_llvm_target_triple(raw_triple: &str) -> String {
    let lower = raw_triple.to_ascii_lowercase();
    lower.strip_prefix("riscv64gc-").map_or_else(
        || raw_triple.to_owned(),
        |rest| {
            let tail = raw_triple.get(10..).unwrap_or(rest);
            format!("riscv64-{tail}")
        },
    )
}

/// Normalizes Rust architecture aliases (`riscv64gc-*` -> `riscv64-*`) and Darwin kernel triples
/// (`*-apple-darwin*`) to Apple `ld`-compatible `*-apple-macosx*` triples before writing `ThinLTO` bitcode.
///
/// # Arguments
/// * `raw_triple` - Target triple string (e.g. `"arm64-apple-darwin27.2.0"` or `"riscv64gc-unknown-linux-gnu"`).
///
/// # Returns
/// Normalized triple string accepted by LLVM `TargetMachine`, `libLTO`, `ld.lld`, and Apple `ld`.
#[must_use]
pub fn normalize_bitcode_triple(raw_triple: &str) -> String {
    let llvm_triple = normalize_llvm_target_triple(raw_triple);
    if let Some((arch_vendor, darwin_ver)) = llvm_triple.split_once("-apple-darwin") {
        let ver = if darwin_ver.is_empty() {
            "14.0.0"
        } else {
            darwin_ver
        };
        format!("{arch_vendor}-apple-macosx{ver}")
    } else {
        llvm_triple
    }
}

/// Applies target triple, cached ABI data layout, and source file metadata to `llvm_mod`.
///
/// # Arguments
/// * `llvm_mod` - Target `LLVMModuleRef`.
/// * `triple_cstr` - Validated NUL-terminated target triple string.
/// * `dl_cstr` - Cached NUL-terminated LLVM ABI data-layout string.
/// * `source_filename` - Source filename string slice.
fn configure_module_target_and_source(
    llvm_mod: LLVMModuleRef,
    triple_cstr: &CStr,
    dl_cstr: &CStr,
    source_filename: &str,
) {
    let src_bytes = source_filename.as_bytes();
    // SAFETY: `llvm_mod`, `triple_cstr`, and `dl_cstr` are valid non-null handles; LLVM copies
    // all three strings into module-owned storage.
    unsafe {
        LLVMSetTarget(llvm_mod, triple_cstr.as_ptr());
        LLVMSetDataLayout(llvm_mod, dl_cstr.as_ptr());
        LLVMSetSourceFileName(
            llvm_mod,
            src_bytes.as_ptr().cast::<c_char>(),
            src_bytes.len(),
        );
    }
}

/// Attaches the LLVM `cold` enum attribute to slow-path runtime declarations (`@olang_rt_call_gc`,
/// `@olang_rt_raise_value`, `@caml_array_bound_error`, `@olang_rt_reperform_unhandled`,
/// `@olang_rt_discontinue_fiber`) so LLVM 23 sinks register spills out of hot loops.
///
/// # Arguments
/// * `llvm_ctx` - Owning `LLVMContextRef`.
/// * `llvm_mod` - Target `LLVMModuleRef`.
fn apply_slow_path_cold_attributes(llvm_ctx: LLVMContextRef, llvm_mod: LLVMModuleRef) {
    let attr_name = b"cold";
    // SAFETY: `llvm_ctx` and `llvm_mod` are valid live LLVM 23 handles; walks declared external
    // functions and attaches the context-interned `cold` enum attribute at `FunctionIndex`.
    unsafe {
        let cold_kind =
            LLVMGetEnumAttributeKindForName(attr_name.as_ptr().cast::<c_char>(), attr_name.len());
        let cold_attr = LLVMCreateEnumAttribute(llvm_ctx, cold_kind, 0);
        let mut func = LLVMGetFirstFunction(llvm_mod);
        while !func.is_null() {
            if LLVMIsDeclaration(func) != 0 {
                let mut name_len: usize = 0;
                let name_ptr = LLVMGetValueName2(func, std::ptr::from_mut(&mut name_len));
                let name_bytes = std::slice::from_raw_parts(name_ptr.cast::<u8>(), name_len);
                if COLD_RUNTIME_DECLARATIONS.contains(&name_bytes) {
                    LLVMAddAttributeAtIndex(func, ffi::LLVM_ATTRIBUTE_FUNCTION_INDEX, cold_attr);
                }
            }
            func = LLVMGetNextFunction(func);
        }
    }
}

/// Marks `internal` and `private` constant globals with `unnamed_addr` on Mach-O/COFF and
/// `local_unnamed_addr` on ELF so Mach-O `-dead_strip` / ELF `--gc-sections` prune dead constants
/// without placing `+8`-indexed OCaml heap blocks into fixed-entry-size ELF `SHF_MERGE` sections.
///
/// # Arguments
/// * `llvm_mod` - Target `LLVMModuleRef`.
/// * `obj_fmt` - Target [`ObjectContainerFormat`] selecting global vs local `unnamed_addr`.
fn apply_unnamed_addr_to_local_constants(llvm_mod: LLVMModuleRef, obj_fmt: ObjectContainerFormat) {
    let addr_mode = match obj_fmt {
        ObjectContainerFormat::Elf => ffi::LLVM_LOCAL_UNNAMED_ADDR,
        ObjectContainerFormat::MachO
        | ObjectContainerFormat::CoffPe
        | ObjectContainerFormat::Wasm => ffi::LLVM_GLOBAL_UNNAMED_ADDR,
    };
    // SAFETY: Iterates `llvm_mod`'s global variable list from `LLVMGetFirstGlobal` until null.
    unsafe {
        let mut gv = LLVMGetFirstGlobal(llvm_mod);
        while !gv.is_null() {
            let linkage = ffi::LLVMGetLinkage(gv);
            if LOCAL_CONSTANT_LINKAGES.contains(&linkage) && LLVMIsGlobalConstant(gv) != 0 {
                ffi::LLVMSetUnnamedAddress(gv, addr_mode);
            }
            gv = LLVMGetNextGlobal(gv);
        }
    }
}

/// Extracted MLIR `FileLineCol` / `CallSiteLoc` debug location chain for a single operation.
#[derive(Clone, Debug, PartialEq, Eq)]
struct ExtractedMlirLoc {
    /// Logical source filename (`!= "-"`).
    file: String,
    /// 1-based source line number (`>= 1`).
    line: c_uint,
    /// 1-based source column number (`>= 1`).
    col: c_uint,
    /// Optional enclosing `InlinedAt` caller location chain.
    inlined_at: Option<Box<Self>>,
}

impl ExtractedMlirLoc {
    /// Appends `caller` at the outermost tail of `self.inlined_at`.
    ///
    /// # Arguments
    /// * `caller` - Enclosing caller [`ExtractedMlirLoc`].
    ///
    /// # Returns
    /// Chained [`ExtractedMlirLoc`].
    fn with_outer_caller(mut self, caller: Self) -> Self {
        self.inlined_at = Some(match self.inlined_at {
            Some(inner) => Box::new(inner.with_outer_caller(caller)),
            None => Box::new(caller),
        });
        self
    }
}

/// Extracted MLIR `FileLineCol` / `CallSiteLoc` debug location metadata for a single defined `llvm.func`.
struct ExtractedFnDebugLocs {
    /// Explicit location from the `llvm.func` operation header, when present.
    fn_loc: Option<ExtractedMlirLoc>,
    /// Per-basic-block instruction locations (excluding `llvm.mlir.*` constant ops).
    block_inst_locs: Vec<Vec<Option<ExtractedMlirLoc>>>,
}

impl ExtractedFnDebugLocs {
    /// Returns the explicit 1-based function header line when present.
    ///
    /// # Returns
    /// `Some(line)` or `None`.
    fn fn_line(&self) -> Option<c_uint> {
        self.fn_loc.as_ref().map(|l| l.line)
    }

    /// Borrows the explicit [`ExtractedMlirLoc`] recorded at `(bb_idx, non_phi_idx)`.
    ///
    /// # Arguments
    /// * `bb_idx` - 0-based basic block index.
    /// * `non_phi_idx` - 0-based non-PHI instruction index within block `bb_idx`.
    ///
    /// # Returns
    /// `Some(&ExtractedMlirLoc)` when that MLIR operation carried an explicit location.
    fn loc_at(&self, bb_idx: usize, non_phi_idx: usize) -> Option<&ExtractedMlirLoc> {
        self.block_inst_locs
            .get(bb_idx)
            .and_then(|blk| blk.get(non_phi_idx))
            .and_then(Option::as_ref)
    }

    /// Returns the first explicit 1-based instruction line anywhere in this function, if any.
    ///
    /// # Returns
    /// First `Some(line)` in `self.block_inst_locs`, or `None`.
    fn first_inst_line(&self) -> Option<c_uint> {
        self.block_inst_locs
            .iter()
            .flat_map(|blk| blk.iter())
            .flatten()
            .map(|l| l.line)
            .next()
    }
}

/// Extracts an explicit `(file, line, col)` and recursive `CallSiteLoc` `InlinedAt` chain from `loc`.
///
/// # Arguments
/// * `loc` - Live `MlirLocation` handle.
///
/// # Returns
/// `Some(ExtractedMlirLoc)` when `loc` resolves to a real source file and `line >= 1`, else `None`.
///
/// # Safety
/// Caller must pass a valid `MlirLocation` belonging to a live `MlirContext`.
unsafe fn extract_explicit_mlir_loc(loc: MlirLocation) -> Option<ExtractedMlirLoc> {
    // SAFETY: Caller guarantees `loc` is live in the active `MlirContext`.
    unsafe {
        if mlirLocationIsACallSite(loc) {
            let inner_loc = extract_explicit_mlir_loc(mlirLocationCallSiteGetCallee(loc))?;
            return Some(
                match extract_explicit_mlir_loc(mlirLocationCallSiteGetCaller(loc)) {
                    Some(outer_site) => inner_loc.with_outer_caller(outer_site),
                    None => inner_loc,
                },
            );
        }
        if !mlirLocationIsAFileLineColRange(loc) {
            return None;
        }
        let fname = mlirIdentifierStr(mlirLocationFileLineColRangeGetFilename(loc));
        let fname_bytes = std::slice::from_raw_parts(fname.data.cast::<u8>(), fname.length);
        let raw_line = mlirLocationFileLineColRangeGetStartLine(loc);
        let raw_col = mlirLocationFileLineColRangeGetStartColumn(loc);
        let line = u32::try_from(raw_line).unwrap_or(0);
        let col = u32::try_from(raw_col).unwrap_or(1).max(1);
        let valid_file = ![&b""[..], &b"-"[..]].contains(&fname_bytes);
        (valid_file && line > 0).then(|| ExtractedMlirLoc {
            file: String::from_utf8_lossy(fname_bytes).into_owned(),
            line,
            col,
            inlined_at: None,
        })
    }
}

/// Collects explicit MLIR `FileLineCol` / `CallSiteLoc` locations per defined `llvm.func` prior to LLVM IR translation.
///
/// # Arguments
/// * `mlir_mod` - Verified `llvm`-dialect `MlirModule`.
///
/// # Returns
/// Map from defined function symbol name to [`ExtractedFnDebugLocs`].
fn extract_mlir_module_debug_locs(mlir_mod: MlirModule) -> HashMap<String, ExtractedFnDebugLocs> {
    let mut out = HashMap::new();
    let sym_attr_key = MlirStringRef {
        data: c"sym_name".as_ptr(),
        length: 8,
    };
    // SAFETY: `mlir_mod` is a non-null verified `llvm`-dialect `MlirModule` owned by the caller.
    unsafe {
        let body: MlirBlock = mlirModuleGetBody(mlir_mod);
        let mut top_op: MlirOperation = mlirBlockGetFirstOperation(body);
        while !top_op.ptr.is_null() {
            let op_ident = mlirIdentifierStr(mlirOperationGetName(top_op));
            let op_bytes = std::slice::from_raw_parts(op_ident.data.cast::<u8>(), op_ident.length);
            if op_bytes == b"llvm.func" {
                let reg = mlirOperationGetRegion(top_op, 0);
                let mut blk = mlirRegionGetFirstBlock(reg);
                if !blk.ptr.is_null() {
                    let sym_attr = mlirOperationGetAttributeByName(top_op, sym_attr_key);
                    let sym_ref = mlirStringAttrGetValue(sym_attr);
                    let sym_bytes =
                        std::slice::from_raw_parts(sym_ref.data.cast::<u8>(), sym_ref.length);
                    let sym_name = String::from_utf8_lossy(sym_bytes).into_owned();
                    let fn_loc = extract_explicit_mlir_loc(mlirOperationGetLocation(top_op));
                    let mut block_inst_locs = Vec::new();
                    while !blk.ptr.is_null() {
                        let mut inst_locs = Vec::new();
                        let mut inner_op = mlirBlockGetFirstOperation(blk);
                        while !inner_op.ptr.is_null() {
                            let in_id = mlirIdentifierStr(mlirOperationGetName(inner_op));
                            let in_b =
                                std::slice::from_raw_parts(in_id.data.cast::<u8>(), in_id.length);
                            if !in_b.starts_with(b"llvm.mlir.") {
                                inst_locs.push(extract_explicit_mlir_loc(
                                    mlirOperationGetLocation(inner_op),
                                ));
                            }
                            inner_op = mlirOperationGetNextInBlock(inner_op);
                        }
                        block_inst_locs.push(inst_locs);
                        blk = mlirBlockGetNextInRegion(blk);
                    }
                    let _ = out.insert(
                        sym_name,
                        ExtractedFnDebugLocs {
                            fn_loc,
                            block_inst_locs,
                        },
                    );
                }
            }
            top_op = mlirOperationGetNextInBlock(top_op);
        }
    }
    out
}

/// Counts the total number of LLVM IR instructions across all basic blocks of defined `func`.
///
/// # Arguments
/// * `func` - Defined function `LLVMValueRef`.
///
/// # Returns
/// Instruction count (`>= 1` for every valid defined LLVM function).
///
/// # Safety
/// Caller must pass a valid non-declaration function `LLVMValueRef`.
unsafe fn count_defined_fn_instructions(func: mlir_sys::LLVMValueRef) -> usize {
    // SAFETY: Caller guarantees `func` is a valid defined function in a live `LLVMModuleRef`.
    unsafe {
        let mut count: usize = 0;
        let mut bb = LLVMGetFirstBasicBlock(func);
        while !bb.is_null() {
            let mut inst = LLVMGetFirstInstruction(bb);
            while !inst.is_null() {
                count = count.saturating_add(1);
                inst = LLVMGetNextInstruction(inst);
            }
            bb = LLVMGetNextBasicBlock(bb);
        }
        count
    }
}

/// Finalizes a translated `LLVMModuleRef`, applying data layout, attributes, COMDATs, and debug tables.
///
/// # Arguments
/// * `llvm_ctx` - Freshly allocated `LLVMContextRef`.
/// * `llvm_mod` - Translated `LLVMModuleRef` (may be null on translation failure).
/// * `triple_cstr` - Validated target triple C string.
/// * `dl_cstr` - Validated target data layout C string.
/// * `request` - Codegen configuration for frame pointers, GC mode, and DWARF debug info.
/// * `mlir_locs` - Extracted MLIR `FileLineCol` debug locations keyed by function symbol name.
///
/// # Returns
/// Configured [`LlvmIrModule`].
///
/// # Errors
/// Returns [`OlangError::LlvmCodegen`] if `llvm_mod` is null.
fn finalize_translated_llvm_module(
    llvm_ctx: LLVMContextRef,
    llvm_mod: LLVMModuleRef,
    triple_cstr: &CStr,
    dl_cstr: &CStr,
    request: &CodegenRequest,
    mlir_locs: &HashMap<String, ExtractedFnDebugLocs>,
) -> OlangResult<LlvmIrModule> {
    if llvm_mod.is_null() {
        // SAFETY: `llvm_mod` failed to materialize, so `llvm_ctx` has no live modules and must be disposed.
        unsafe {
            LLVMContextDispose(llvm_ctx);
        }
        return Err(OlangError::LlvmCodegen {
            target_triple: request.target_triple.as_str().to_owned(),
            artifact: request.source_unit.source_filename.as_str().to_owned(),
            reason: String::from("mlirTranslateModuleToLLVMIR failed on non-LLVM dialect IR"),
        });
    }

    let owned = OwnedLlvmModule {
        context: llvm_ctx,
        module: llvm_mod,
    };

    let obj_fmt = request.target_triple.object_format();
    configure_module_target_and_source(
        owned.module,
        triple_cstr,
        dl_cstr,
        request.source_unit.source_filename.as_str(),
    );
    apply_frame_pointer_attributes(
        owned.module,
        request
            .frame_pointer
            .clamp_for_target(&request.target_triple),
    );
    apply_slow_path_cold_attributes(owned.context, owned.module);
    apply_unnamed_addr_to_local_constants(owned.module, obj_fmt);
    if obj_fmt == ObjectContainerFormat::CoffPe {
        apply_coff_uwtable_attributes(owned.context, owned.module);
        if request.target_triple.arch_family() == TargetArchFamily::X86_64 {
            remap_tailcc_calling_conv(owned.module, ffi::LLVM_GHC_CALL_CONV);
        }
    } else if obj_fmt == ObjectContainerFormat::Wasm
        || request.target_triple.arch_family() == TargetArchFamily::Riscv64
    {
        remap_tailcc_calling_conv(owned.module, ffi::LLVM_C_CALL_CONV);
    }
    apply_object_comdats(owned.module, obj_fmt);
    if request.gc_mode == GcRootLoweringMode::StatepointStackmaps
        && target_supports_llvm_statepoints(&request.target_triple)
    {
        mark_musttail_calls_gc_leaf(owned.context, owned.module);
    }
    let preserve_caller_fp = FramePointerMode::AllFrames.clamp_for_target(&request.target_triple)
        != FramePointerMode::None;
    forbid_cross_cconv_callee_pop_tail_calls(owned.module, preserve_caller_fp);
    if obj_fmt != ObjectContainerFormat::Wasm {
        // SAFETY: `owned.context` and `owned.module` are live handles in the same LLVM context;
        // runs prior to `attach_*_debug_tables` so `-g` attaches a valid `!dbg` location to the call.
        unsafe {
            emit_unit_backtrace_sites_table(owned.context, owned.module, request, mlir_locs);
        }
    }
    match request.debug_info {
        DebugInfoMode::Disabled => {
            strip_all_debug_var_attributes(owned.module);
        }
        DebugInfoMode::DwarfLineTables => {
            attach_dwarf_line_tables(owned.context, owned.module, request, mlir_locs);
        }
        DebugInfoMode::CodeViewPdb => {
            if obj_fmt == ObjectContainerFormat::Wasm {
                attach_dwarf_line_tables(owned.context, owned.module, request, mlir_locs);
            } else {
                attach_codeview_debug_tables(owned.context, owned.module, request, mlir_locs);
            }
        }
    }

    Ok(LlvmIrModule(LlvmIrModuleInner::Native(owned)))
}

/// Attaches `uwtable(sync)` (`UWTableKind::Sync = 1`) to all defined functions on COFF/PE targets.
///
/// # Arguments
/// * `llvm_ctx` - Owning `LLVMContextRef`.
/// * `llvm_mod` - Target `LLVMModuleRef`.
fn apply_coff_uwtable_attributes(llvm_ctx: LLVMContextRef, llvm_mod: LLVMModuleRef) {
    let attr_name = b"uwtable";
    // SAFETY: `llvm_ctx` and `llvm_mod` are valid live LLVM 23 handles; attaches `uwtable(sync)` (`1`)
    // to every defined function so COFF `.obj` emission generates `.pdata` and `.xdata` SEH tables.
    unsafe {
        let uw_kind =
            LLVMGetEnumAttributeKindForName(attr_name.as_ptr().cast::<c_char>(), attr_name.len());
        let uw_attr = LLVMCreateEnumAttribute(llvm_ctx, uw_kind, 1);
        let mut func = LLVMGetFirstFunction(llvm_mod);
        while !func.is_null() {
            if LLVMIsDeclaration(func) == 0 {
                LLVMAddAttributeAtIndex(func, ffi::LLVM_ATTRIBUTE_FUNCTION_INDEX, uw_attr);
            }
            func = LLVMGetNextFunction(func);
        }
    }
}

/// Remaps `LLVMTailCallConv` (`18`) functions and calls to `target_cc` (`ghccc` on Win64, `ccc` on `WebAssembly`).
///
/// # Arguments
/// * `llvm_mod` - Target `LLVMModuleRef`.
/// * `target_cc` - Destination `LLVMCallConv` discriminant (`LLVM_GHC_CALL_CONV` or `LLVM_C_CALL_CONV`).
fn remap_tailcc_calling_conv(llvm_mod: LLVMModuleRef, target_cc: c_uint) {
    // SAFETY: `llvm_mod` is a valid live `LLVMModuleRef`; mutates calling-convention discriminants in place.
    unsafe {
        let mut func = LLVMGetFirstFunction(llvm_mod);
        while !func.is_null() {
            if ffi::LLVMGetFunctionCallConv(func) == ffi::LLVM_TAIL_CALL_CONV {
                ffi::LLVMSetFunctionCallConv(func, target_cc);
            }
            let mut bb = LLVMGetFirstBasicBlock(func);
            while !bb.is_null() {
                let mut inst = LLVMGetFirstInstruction(bb);
                while !inst.is_null() {
                    let call = ffi::LLVMIsACallInst(inst);
                    if !call.is_null()
                        && ffi::LLVMGetInstructionCallConv(call) == ffi::LLVM_TAIL_CALL_CONV
                    {
                        ffi::LLVMSetInstructionCallConv(call, target_cc);
                    }
                    inst = LLVMGetNextInstruction(inst);
                }
                bb = LLVMGetNextBasicBlock(bb);
            }
            func = LLVMGetNextFunction(func);
        }
    }
}

/// Attaches a self-named COMDAT group with `selection_kind` to `global_obj` when unnamed/unset checks pass.
///
/// # Arguments
/// * `llvm_mod` - Owning `LLVMModuleRef`.
/// * `global_obj` - Defined `LLVMValueRef` (`Function` or `GlobalVariable`).
/// * `selection_kind` - `LLVM_ANY_COMDAT_SELECTION_KIND` or `LLVM_NO_DEDUPLICATE_COMDAT_SELECTION_KIND`.
///
/// # Safety
/// Caller must pass valid `llvm_mod` and defined `global_obj` handles in the same module.
unsafe fn attach_self_named_comdat(
    llvm_mod: LLVMModuleRef,
    global_obj: mlir_sys::LLVMValueRef,
    selection_kind: c_uint,
) {
    // SAFETY: Caller guarantees valid `llvm_mod` and named `global_obj`; appends NUL terminator.
    unsafe {
        let mut name_len: usize = 0;
        let name_ptr = LLVMGetValueName2(global_obj, std::ptr::from_mut(&mut name_len));
        let name_bytes = std::slice::from_raw_parts(name_ptr.cast::<u8>(), name_len);
        let mut nul_buf = Vec::with_capacity(name_len.saturating_add(1));
        nul_buf.extend_from_slice(name_bytes);
        nul_buf.push(0_u8);
        let comdat = ffi::LLVMGetOrInsertComdat(llvm_mod, nul_buf.as_ptr().cast::<c_char>());
        ffi::LLVMSetComdatSelectionKind(comdat, selection_kind);
        ffi::LLVMSetComdat(global_obj, comdat);
    }
}

/// Policy governing whether `external` definitions receive `comdat nodeduplicate`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ExternalComdatPolicy {
    /// Attach `LLVM_NO_DEDUPLICATE_COMDAT_SELECTION_KIND` (`Elf` and `CoffPe`).
    EmitNoDeduplicate,
    /// Omit `nodeduplicate` COMDATs (`Wasm`, where `WasmObjectWriter` supports only `comdat any`).
    Omit,
}

/// Attaches COMDAT groups on `CoffPe`, `Elf`, and `Wasm` (`comdat any` only on `WasmObjectWriter`).
///
/// # Arguments
/// * `llvm_mod` - Target `LLVMModuleRef`.
/// * `obj_fmt` - Target [`ObjectContainerFormat`].
fn apply_object_comdats(llvm_mod: LLVMModuleRef, obj_fmt: ObjectContainerFormat) {
    let ext_policy = match obj_fmt {
        ObjectContainerFormat::MachO => return,
        ObjectContainerFormat::Elf | ObjectContainerFormat::CoffPe => {
            ExternalComdatPolicy::EmitNoDeduplicate
        }
        ObjectContainerFormat::Wasm => ExternalComdatPolicy::Omit,
    };
    // SAFETY: `llvm_mod` is a valid live `LLVMModuleRef`; inspects linkages and attaches COMDATs
    // only to defined global objects without custom explicit sections.
    unsafe {
        let mut func = LLVMGetFirstFunction(llvm_mod);
        while !func.is_null() {
            if LLVMIsDeclaration(func) == 0 {
                let linkage = ffi::LLVMGetLinkage(func);
                if ODR_ANY_COMDAT_LINKAGES.contains(&linkage) {
                    attach_self_named_comdat(llvm_mod, func, ffi::LLVM_ANY_COMDAT_SELECTION_KIND);
                } else if ext_policy == ExternalComdatPolicy::EmitNoDeduplicate
                    && linkage == ffi::LLVM_EXTERNAL_LINKAGE
                {
                    attach_self_named_comdat(
                        llvm_mod,
                        func,
                        ffi::LLVM_NO_DEDUPLICATE_COMDAT_SELECTION_KIND,
                    );
                }
            }
            func = LLVMGetNextFunction(func);
        }
        let mut gv = LLVMGetFirstGlobal(llvm_mod);
        while !gv.is_null() {
            if LLVMIsDeclaration(gv) == 0 {
                let sec_ptr = LLVMGetSection(gv);
                let has_custom_sec = !sec_ptr.is_null() && *sec_ptr != 0;
                if !has_custom_sec {
                    let linkage = ffi::LLVMGetLinkage(gv);
                    if ODR_ANY_COMDAT_LINKAGES.contains(&linkage) {
                        attach_self_named_comdat(llvm_mod, gv, ffi::LLVM_ANY_COMDAT_SELECTION_KIND);
                    } else if ext_policy == ExternalComdatPolicy::EmitNoDeduplicate
                        && linkage == ffi::LLVM_EXTERNAL_LINKAGE
                    {
                        attach_self_named_comdat(
                            llvm_mod,
                            gv,
                            ffi::LLVM_NO_DEDUPLICATE_COMDAT_SELECTION_KIND,
                        );
                    }
                }
            }
            gv = LLVMGetNextGlobal(gv);
        }
    }
}

/// Checks whether defined `func` contains zero `alloca` instructions in its entry basic block.
///
/// # Arguments
/// * `func` - Defined `LLVMValueRef` function.
///
/// # Returns
/// `true` iff no `AllocaInst` appears in `func`'s entry basic block.
///
/// # Safety
/// Caller must pass a valid defined function `LLVMValueRef`.
unsafe fn function_has_no_entry_allocas(func: mlir_sys::LLVMValueRef) -> bool {
    // SAFETY: Caller guarantees `func` is a valid defined `LLVMValueRef`.
    unsafe {
        let entry_bb = LLVMGetFirstBasicBlock(func);
        let mut inst = LLVMGetFirstInstruction(entry_bb);
        while !inst.is_null() {
            if !LLVMIsAAllocaInst(inst).is_null() {
                return false;
            }
            inst = LLVMGetNextInstruction(inst);
        }
        true
    }
}

/// Enforces bidirectional `ccc <-> tailcc`/`ghccc` callee-pop ABI invariants:
/// 1. Inside `tailcc`/`ghccc` definitions, marks non-intrinsic cross-convention calls `notail` so
///    LLVM's sibling-call lowering never elides callee-pop stack cleanup when calling a `ccc` target.
/// 2. When `preserve_caller_fp` is `true` (targets that support frame pointers without conflicting
///    with `Win64` SEH `%rbp` base-pointer / `ghccc` lowering or `WebAssembly`), attaches
///    `"frame-pointer"="all"` onto non-`tailcc`/`ghccc` definitions calling any `tailcc`/`ghccc`
///    target so DWARF/Compact-Unwind CFAs remain anchored on FP across callee-pop `SP` adjustments.
///
/// # Arguments
/// * `llvm_mod` - Target `LLVMModuleRef`.
/// * `preserve_caller_fp` - Whether non-callee-pop callers may attach `"frame-pointer"="all"`.
fn forbid_cross_cconv_callee_pop_tail_calls(llvm_mod: LLVMModuleRef, preserve_caller_fp: bool) {
    // SAFETY: `llvm_mod` is a valid live `LLVMModuleRef`; mutates `TailCallKind` or attaches
    // `"frame-pointer"="all"` in place on cross-convention `CallInst`s and their callers.
    unsafe {
        let mut func = LLVMGetFirstFunction(llvm_mod);
        while !func.is_null() {
            if LLVMIsDeclaration(func) == 0 {
                let fn_cc = ffi::LLVMGetFunctionCallConv(func);
                let fn_is_callee_pop =
                    fn_cc == ffi::LLVM_TAIL_CALL_CONV || fn_cc == ffi::LLVM_GHC_CALL_CONV;
                let mut bb = LLVMGetFirstBasicBlock(func);
                while !bb.is_null() {
                    let mut inst = LLVMGetFirstInstruction(bb);
                    while !inst.is_null() {
                        let call = ffi::LLVMIsACallInst(inst);
                        if !call.is_null() && ffi::LLVMIsAIntrinsicInst(call).is_null() {
                            let call_cc = ffi::LLVMGetInstructionCallConv(call);
                            if fn_is_callee_pop {
                                if call_cc != fn_cc {
                                    ffi::LLVMSetTailCallKind(call, ffi::LLVM_TAIL_CALL_KIND_NOTAIL);
                                }
                            } else if preserve_caller_fp && call_cc == ffi::LLVM_TAIL_CALL_CONV {
                                ffi::LLVMAddTargetDependentFunctionAttr(
                                    func,
                                    c"frame-pointer".as_ptr(),
                                    c"all".as_ptr(),
                                );
                            }
                        }
                        inst = LLVMGetNextInstruction(inst);
                    }
                    bb = LLVMGetNextBasicBlock(bb);
                }
            }
            func = LLVMGetNextFunction(func);
        }
    }
}

/// Checks whether `call` is a `musttail` call or a retired `tailcc`/`ghccc` `tail` call immediately
/// followed by `ret` of `call` inside an `alloca`-free function.
///
/// # Arguments
/// * `call` - Non-null `CallInst` `LLVMValueRef`.
/// * `no_entry_allocas` - Whether the enclosing function has zero entry `alloca`s.
///
/// # Returns
/// `true` iff the caller frame is retired at `call` and needs no `gc.statepoint` wrapper.
///
/// # Safety
/// Caller must pass a valid `CallInst` `LLVMValueRef`.
unsafe fn is_retired_tail_call_for_statepoints(
    call: mlir_sys::LLVMValueRef,
    no_entry_allocas: bool,
) -> bool {
    // SAFETY: Caller guarantees `call` is a valid `CallInst`.
    unsafe {
        let tk = ffi::LLVMGetTailCallKind(call);
        if tk == ffi::LLVM_TAIL_CALL_KIND_MUSTTAIL {
            return true;
        }
        let cc = ffi::LLVMGetInstructionCallConv(call);
        if tk != ffi::LLVM_TAIL_CALL_KIND_TAIL
            || !no_entry_allocas
            || (cc != ffi::LLVM_TAIL_CALL_CONV && cc != ffi::LLVM_GHC_CALL_CONV)
        {
            return false;
        }
        let next = LLVMGetNextInstruction(call);
        if LLVMIsAReturnInst(next).is_null() {
            return false;
        }
        LLVMGetNumOperands(next) == 0 || LLVMGetOperand(next, 0) == call
    }
}

/// Marks `musttail` and retired `tailcc`/`ghccc` `tail` call sites with `"gc-leaf-function"` so
/// `RewriteStatepointsForGC` preserves constant-space mutual tail calls across differing arities.
///
/// # Arguments
/// * `llvm_ctx` - Owning `LLVMContextRef`.
/// * `llvm_mod` - Target `LLVMModuleRef`.
fn mark_musttail_calls_gc_leaf(llvm_ctx: LLVMContextRef, llvm_mod: LLVMModuleRef) {
    let key = "gc-leaf-function";
    // SAFETY: `llvm_ctx` and `llvm_mod` are valid live LLVM 23 handles; walks every instruction
    // of every defined function and attaches `"gc-leaf-function"` on retired tail `CallInst`s.
    unsafe {
        let leaf_attr = ffi::LLVMCreateStringAttribute(
            llvm_ctx,
            key.as_ptr().cast::<c_char>(),
            16,
            std::ptr::null(),
            0,
        );
        let mut func = LLVMGetFirstFunction(llvm_mod);
        while !func.is_null() {
            if LLVMIsDeclaration(func) == 0 {
                let no_allocas = function_has_no_entry_allocas(func);
                let mut bb = LLVMGetFirstBasicBlock(func);
                while !bb.is_null() {
                    let mut inst = LLVMGetFirstInstruction(bb);
                    while !inst.is_null() {
                        let call = ffi::LLVMIsACallInst(inst);
                        if !call.is_null() && is_retired_tail_call_for_statepoints(call, no_allocas)
                        {
                            ffi::LLVMAddCallSiteAttribute(
                                call,
                                ffi::LLVM_ATTRIBUTE_FUNCTION_INDEX,
                                leaf_attr,
                            );
                        }
                        inst = LLVMGetNextInstruction(inst);
                    }
                    bb = LLVMGetNextBasicBlock(bb);
                }
            }
            func = LLVMGetNextFunction(func);
        }
    }
}

/// Checks whether `llvm_mod` declares any `@llvm.experimental.gc.statepoint.*` intrinsic.
///
/// # Arguments
/// * `llvm_mod` - Inspected `LLVMModuleRef`.
///
/// # Returns
/// `true` if `AsmPrinter` will emit a local `__LLVM_StackMaps` table for `llvm_mod`.
fn module_contains_gc_statepoints(llvm_mod: LLVMModuleRef) -> bool {
    const PREFIX: &[u8] = b"llvm.experimental.gc.statepoint";
    // SAFETY: `llvm_mod` is a valid `LLVMModuleRef`; `LLVMGetValueName2` borrows context-owned UTF-8 bytes.
    unsafe {
        let mut func = LLVMGetFirstFunction(llvm_mod);
        while !func.is_null() {
            let mut len: usize = 0;
            let ptr = LLVMGetValueName2(func, &raw mut len);
            if len >= PREFIX.len()
                && std::slice::from_raw_parts(ptr.cast::<u8>(), PREFIX.len()) == PREFIX
            {
                return true;
            }
            func = LLVMGetNextFunction(func);
        }
    }
    false
}

/// Attaches `"frame-pointer"="none"`, `"frame-pointer"="all"`, or `"frame-pointer"="non-leaf"`
/// to every defined function in `llvm_mod`.
///
/// # Arguments
/// * `llvm_mod` - Target `LLVMModuleRef`.
/// * `mode` - Requested [`FramePointerMode`].
fn apply_frame_pointer_attributes(llvm_mod: LLVMModuleRef, mode: FramePointerMode) {
    let val_cstr = frame_pointer_attr_cstr(mode);
    // SAFETY: Iterates LLVM's intrusive function list from `LLVMGetFirstFunction` until null;
    // `LLVMAddTargetDependentFunctionAttr` copies both static NUL-terminated strings into context storage.
    unsafe {
        let mut func = LLVMGetFirstFunction(llvm_mod);
        while !func.is_null() {
            if LLVMIsDeclaration(func) == 0 {
                ffi::LLVMAddTargetDependentFunctionAttr(
                    func,
                    c"frame-pointer".as_ptr(),
                    val_cstr.as_ptr(),
                );
            }
            func = LLVMGetNextFunction(func);
        }
    }
}

/// 8-byte ASCII magic `"OLANGBTS"` (`0x5354_4247_4E41_4C4F`) identifying `@__olang_backtrace_sites`.
const BACKTRACE_SITES_MAGIC: u64 = 0x5354_4247_4E41_4C4F;

/// Collected per-function metadata emitted into `@__olang_backtrace_sites`.
struct UnitBacktraceFnSite {
    /// Defined LLVM function value handle.
    func_val: mlir_sys::LLVMValueRef,
    /// Byte offset of this function's name inside the unit string pool.
    def_off: u32,
    /// Byte length of this function's name inside the unit string pool.
    def_len: u32,
    /// Resolved 1-based `.ml` source line number.
    line: u32,
}

/// Resolves the 1-based `.ml` definition line for `fn_name` from `request` and `mlir_locs`.
///
/// # Arguments
/// * `fn_name` - LLVM function symbol name.
/// * `request` - [`CodegenRequest`] carrying source line mappings.
/// * `mlir_locs` - Extracted MLIR `FileLineCol` debug locations keyed by function symbol name.
///
/// # Returns
/// 1-based source line number.
fn resolve_fn_backtrace_line(
    fn_name: &str,
    request: &CodegenRequest,
    mlir_locs: &HashMap<String, ExtractedFnDebugLocs>,
) -> u32 {
    let base_line = u32::try_from(request.source_unit.default_line.get()).unwrap_or(1);
    let line_map = request
        .source_unit
        .function_lines
        .get(fn_name)
        .cloned()
        .or_else(|| lookup_lowered_function_lines(fn_name));
    let mlir_fn = mlir_locs.get(fn_name);
    line_map.map_or_else(
        || {
            mlir_fn
                .and_then(|m| m.fn_line().or_else(|| m.first_inst_line()))
                .unwrap_or(base_line)
        },
        |fmap| u32::try_from(fmap.definition_line.get()).unwrap_or(base_line),
    )
}

/// Builds the 48-byte `{ ptr, i32 x 10 }` constant struct value for a single [`UnitBacktraceFnSite`].
///
/// # Arguments
/// * `llvm_ctx` - Active `LLVMContextRef`.
/// * `i32_ty` - Cached `i32` `LLVMTypeRef`.
/// * `site` - [`UnitBacktraceFnSite`] descriptor.
/// * `file_len` - Byte length of `source_filename` at offset `0` in `pool`.
/// * `pool_len` - Total byte length of `pool`.
///
/// # Returns
/// Constant 48-byte `OLANGBTS` site record `LLVMValueRef`.
///
/// # Safety
/// Caller must pass valid handles belonging to `llvm_ctx`.
unsafe fn build_backtrace_site_const_record(
    llvm_ctx: LLVMContextRef,
    i32_ty: mlir_sys::LLVMTypeRef,
    site: &UnitBacktraceFnSite,
    file_len: u32,
    pool_len: u32,
) -> mlir_sys::LLVMValueRef {
    // SAFETY: Caller guarantees `llvm_ctx`, `i32_ty`, and `site.func_val` belong to the same context.
    unsafe {
        let mut fields = [
            site.func_val,
            LLVMConstInt(i32_ty, 0, 0),
            LLVMConstInt(i32_ty, 0, 0),
            LLVMConstInt(i32_ty, 0, 0),
            LLVMConstInt(i32_ty, u64::from(file_len), 0),
            LLVMConstInt(i32_ty, u64::from(site.def_off), 0),
            LLVMConstInt(i32_ty, u64::from(site.def_len), 0),
            LLVMConstInt(i32_ty, u64::from(site.line), 0),
            LLVMConstInt(i32_ty, 1, 0),
            LLVMConstInt(i32_ty, 1, 0),
            LLVMConstInt(i32_ty, u64::from(pool_len), 0),
        ];
        LLVMConstStructInContext(llvm_ctx, fields.as_mut_ptr(), 11, 0)
    }
}

/// Returns `true` for compiler-synthesized startup or closure-ABI shim functions (`*__init`, `@__olang_*shim_*`)
/// that carry DWARF `DISubprogram` coverage at `line = 0` so they are omitted from `.ml` exception backtraces.
///
/// # Arguments
/// * `fn_name` - LLVM IR function symbol name.
///
/// # Returns
/// `true` when `fn_name` is a synthetic startup or closure/ABI shim wrapper.
fn is_synthetic_backtrace_wrapper(fn_name: &str) -> bool {
    fn_name.ends_with("__init")
        || ["__olang_cshim_", "__olang_ushim_", "__olang_fpshim_"]
            .iter()
            .any(|prefix| fn_name.starts_with(prefix))
}

/// Scans defined functions in `llvm_mod`, collecting [`UnitBacktraceFnSite`]s, the unit string pool,
/// and any defined `@<Unit>__init` function handle.
///
/// # Arguments
/// * `llvm_mod` - Target `LLVMModuleRef`.
/// * `request` - [`CodegenRequest`] carrying `.ml` source filename and line maps.
/// * `mlir_locs` - Extracted MLIR `FileLineCol` debug locations keyed by function symbol name.
///
/// # Returns
/// `Some((init_fn, sites, pool, file_len))` if `llvm_mod` defines a `*__init` function, else `None`.
///
/// # Safety
/// Caller must pass a valid live `llvm_mod` handle.
unsafe fn collect_unit_backtrace_sites(
    llvm_mod: LLVMModuleRef,
    request: &CodegenRequest,
    mlir_locs: &HashMap<String, ExtractedFnDebugLocs>,
) -> Option<(
    mlir_sys::LLVMValueRef,
    Vec<UnitBacktraceFnSite>,
    Vec<u8>,
    u32,
)> {
    let mut pool = request
        .source_unit
        .source_filename
        .as_str()
        .as_bytes()
        .to_vec();
    let file_len = u32::try_from(pool.len()).unwrap_or(0);
    let mut sites = Vec::new();
    let mut init_fn_opt = None;
    // SAFETY: Iterating defined functions in `llvm_mod`.
    unsafe {
        let mut func = LLVMGetFirstFunction(llvm_mod);
        while !func.is_null() {
            if LLVMIsDeclaration(func) == 0 {
                let mut nlen: usize = 0;
                let nptr = LLVMGetValueName2(func, &raw mut nlen);
                let fn_name =
                    String::from_utf8_lossy(std::slice::from_raw_parts(nptr.cast::<u8>(), nlen));
                if fn_name.ends_with("__init") {
                    init_fn_opt = Some(func);
                }
                let def_off = u32::try_from(pool.len()).unwrap_or(0);
                let name_bytes = fn_name.as_bytes();
                pool.extend_from_slice(name_bytes);
                let def_len = u32::try_from(name_bytes.len()).unwrap_or(0);
                let line = if is_synthetic_backtrace_wrapper(fn_name.as_ref()) {
                    0
                } else {
                    resolve_fn_backtrace_line(fn_name.as_ref(), request, mlir_locs)
                };
                sites.push(UnitBacktraceFnSite {
                    func_val: func,
                    def_off,
                    def_len,
                    line,
                });
            }
            func = LLVMGetNextFunction(func);
        }
    }
    init_fn_opt.map(|init_fn| (init_fn, sites, pool, file_len))
}

/// Emits `@__olang_backtrace_sites` (`OLANGBTS` v1) and injects `@olang_rt_register_backtrace_sites`
/// into `@<Unit>__init` whenever `llvm_mod` defines a compilation-unit initializer.
///
/// # Arguments
/// * `llvm_ctx` - Owning `LLVMContextRef`.
/// * `llvm_mod` - Target `LLVMModuleRef`.
/// * `request` - [`CodegenRequest`] carrying `.ml` source filename and line maps.
/// * `mlir_locs` - Extracted MLIR `FileLineCol` debug locations keyed by function symbol name.
///
/// # Safety
/// Caller must pass valid live `llvm_ctx` and `llvm_mod` handles in the same context.
unsafe fn emit_unit_backtrace_sites_table(
    llvm_ctx: LLVMContextRef,
    llvm_mod: LLVMModuleRef,
    request: &CodegenRequest,
    mlir_locs: &HashMap<String, ExtractedFnDebugLocs>,
) {
    // SAFETY: Caller guarantees live `llvm_ctx` and `llvm_mod` handles in the same context.
    unsafe {
        let Some((init_fn, sites, pool, file_len)) =
            collect_unit_backtrace_sites(llvm_mod, request, mlir_locs)
        else {
            return;
        };
        let void_ty = LLVMVoidTypeInContext(llvm_ctx);
        let i8_ty = LLVMInt8TypeInContext(llvm_ctx);
        let i32_ty = LLVMInt32TypeInContext(llvm_ctx);
        let i64_ty = LLVMInt64TypeInContext(llvm_ctx);
        let ptr_ty = LLVMPointerTypeInContext(llvm_ctx, 0);
        let mut site_field_tys = [
            ptr_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty,
        ];
        let site_ty = LLVMStructTypeInContext(llvm_ctx, site_field_tys.as_mut_ptr(), 11, 0);
        let pool_len_u32 = u32::try_from(pool.len()).unwrap_or(0);
        let mut rec_vals: Vec<mlir_sys::LLVMValueRef> = sites
            .iter()
            .map(|s| build_backtrace_site_const_record(llvm_ctx, i32_ty, s, file_len, pool_len_u32))
            .collect();
        let rec_cnt = u64::try_from(rec_vals.len()).unwrap_or(0);
        let recs_arr = LLVMConstArray2(site_ty, rec_vals.as_mut_ptr(), rec_cnt);
        let mut pool_vals: Vec<mlir_sys::LLVMValueRef> = pool
            .iter()
            .map(|&b| LLVMConstInt(i8_ty, u64::from(b), 0))
            .collect();
        let pool_cnt = u64::try_from(pool_vals.len()).unwrap_or(0);
        let pool_arr = LLVMConstArray2(i8_ty, pool_vals.as_mut_ptr(), pool_cnt);
        let mut top_vals = [
            LLVMConstInt(i64_ty, BACKTRACE_SITES_MAGIC, 0),
            LLVMConstInt(i64_ty, 1_u64 | (rec_cnt << 32), 0),
            recs_arr,
            pool_arr,
        ];
        let top_init = LLVMConstStructInContext(llvm_ctx, top_vals.as_mut_ptr(), 4, 0);
        let bts_gv = LLVMAddGlobal(
            llvm_mod,
            LLVMTypeOf(top_init),
            c"__olang_backtrace_sites".as_ptr(),
        );
        LLVMSetGlobalConstant(bts_gv, 1);
        LLVMSetInitializer(bts_gv, top_init);
        ffi::LLVMSetLinkage(bts_gv, ffi::LLVM_INTERNAL_LINKAGE);
        LLVMSetAlignment(bts_gv, 8);

        let mut reg_params = [ptr_ty];
        let reg_ty = LLVMFunctionType(void_ty, reg_params.as_mut_ptr(), 1, 0);
        let reg_fn = LLVMAddFunction(
            llvm_mod,
            c"olang_rt_register_backtrace_sites".as_ptr(),
            reg_ty,
        );
        let entry_bb = LLVMGetFirstBasicBlock(init_fn);
        let mut insert_before = LLVMGetFirstInstruction(entry_bb);
        while !LLVMIsAAllocaInst(insert_before).is_null() {
            insert_before = LLVMGetNextInstruction(insert_before);
        }
        let builder = OwnedLlvmBuilder(LLVMCreateBuilderInContext(llvm_ctx));
        LLVMPositionBuilderBefore(builder.0, insert_before);
        let mut call_args = [bts_gv];
        let _ = LLVMBuildCall2(
            builder.0,
            reg_ty,
            reg_fn,
            call_args.as_mut_ptr(),
            1,
            c"".as_ptr(),
        );
    }
}

/// Attaches `"Dwarf Version"` (`4`) and `"Debug Info Version"` (`3`) module flags to `llvm_mod`.
///
/// # Arguments
/// * `llvm_ctx` - Owning `LLVMContextRef`.
/// * `llvm_mod` - Target `LLVMModuleRef`.
fn add_dwarf_module_flags(llvm_ctx: LLVMContextRef, llvm_mod: LLVMModuleRef) {
    let dwarf_ver_key = "Dwarf Version";
    let debug_info_ver_key = "Debug Info Version";
    // SAFETY: `llvm_ctx` and `llvm_mod` are valid live LLVM 23 handles; module flags are required
    // by LLVM's IR Verifier so DWARF line tables are preserved during optimization and codegen.
    unsafe {
        let i32_ty = LLVMInt32TypeInContext(llvm_ctx);
        let dwarf_v4 = LLVMValueAsMetadata(LLVMConstInt(i32_ty, 4, 0));
        let debug_schema_ver = LLVMValueAsMetadata(LLVMConstInt(
            i32_ty,
            u64::from(ffi::LLVMDebugMetadataVersion()),
            0,
        ));
        mlir_sys::LLVMAddModuleFlag(
            llvm_mod,
            LLVMModuleFlagBehavior_LLVMModuleFlagBehaviorWarning,
            dwarf_ver_key.as_ptr().cast::<c_char>(),
            dwarf_ver_key.len(),
            dwarf_v4,
        );
        mlir_sys::LLVMAddModuleFlag(
            llvm_mod,
            LLVMModuleFlagBehavior_LLVMModuleFlagBehaviorWarning,
            debug_info_ver_key.as_ptr().cast::<c_char>(),
            debug_info_ver_key.len(),
            debug_schema_ver,
        );
    }
}

/// Attaches `"CodeView"` (`1`), `"CodeViewGHash"` (`1`), and `"Debug Info Version"` (`3`) module flags.
///
/// # Arguments
/// * `llvm_ctx` - Owning `LLVMContextRef`.
/// * `llvm_mod` - Target `LLVMModuleRef`.
fn add_codeview_module_flags(llvm_ctx: LLVMContextRef, llvm_mod: LLVMModuleRef) {
    let cv_key = "CodeView";
    let ghash_key = "CodeViewGHash";
    let debug_info_ver_key = "Debug Info Version";
    // SAFETY: `llvm_ctx` and `llvm_mod` are valid live LLVM 23 handles; enables `.debug$S`,
    // `.debug$T`, and `.debug$H` GHASH emission for `lld-link /DEBUG:GHASH` without DWARF flags.
    unsafe {
        let i32_ty = LLVMInt32TypeInContext(llvm_ctx);
        let one_md = LLVMValueAsMetadata(LLVMConstInt(i32_ty, 1, 0));
        let debug_schema_ver = LLVMValueAsMetadata(LLVMConstInt(
            i32_ty,
            u64::from(ffi::LLVMDebugMetadataVersion()),
            0,
        ));
        for (key, md) in [
            (cv_key, one_md),
            (ghash_key, one_md),
            (debug_info_ver_key, debug_schema_ver),
        ] {
            mlir_sys::LLVMAddModuleFlag(
                llvm_mod,
                LLVMModuleFlagBehavior_LLVMModuleFlagBehaviorWarning,
                key.as_ptr().cast::<c_char>(),
                key.len(),
                md,
            );
        }
    }
}

/// Attribute key carrying encoded DWARF local/parameter bindings from `oml_to_llvm`.
const DBG_VARS_ATTR_KEY: &[u8] = b"olang.dbg.vars";

/// Removes `"olang.dbg.vars"` function string attributes across `llvm_mod` when debug info is disabled.
///
/// # Arguments
/// * `llvm_mod` - Target `LLVMModuleRef`.
fn strip_all_debug_var_attributes(llvm_mod: LLVMModuleRef) {
    let klen = c_uint::try_from(DBG_VARS_ATTR_KEY.len()).unwrap_or(14);
    // SAFETY: `llvm_mod` is a valid live `LLVMModuleRef`; `LLVMRemoveStringAttributeAtIndex` is a no-op if absent.
    unsafe {
        let mut func = LLVMGetFirstFunction(llvm_mod);
        while !func.is_null() {
            ffi::LLVMRemoveStringAttributeAtIndex(
                func,
                ffi::LLVM_ATTRIBUTE_FUNCTION_INDEX,
                DBG_VARS_ATTR_KEY.as_ptr().cast::<c_char>(),
                klen,
            );
            func = LLVMGetNextFunction(func);
        }
    }
}

/// Decoded variable value binding from `"olang.dbg.vars"`.
enum DecodedDbgBinding {
    /// 0-based LLVM formal parameter ordinal (`LLVMGetParam(func, idx)`).
    Param(c_uint),
    /// Signed 64-bit immediate constant (`LLVMConstInt(i64_ty, bits, 0)`).
    ConstI64(i64),
    /// `(bb_idx, non_phi_inst_idx)` non-PHI instruction coordinate in `func`.
    Inst(usize, usize),
    /// Fallback `Val_unit = 1 : i64` immediate at function entry.
    UnitFallback,
}

/// Decoded OCaml DWARF variable entry from `"olang.dbg.vars"`.
struct DecodedDbgVar {
    /// Optional 1-based formal parameter number (`None` for `let`-bound local variables).
    param_arg_no: Option<c_uint>,
    /// Decoded UTF-8 variable identifier.
    name: String,
    /// 1-based declaration line.
    line: c_uint,
    /// 1-based declaration column.
    col: c_uint,
    /// Value binding descriptor.
    binding: DecodedDbgBinding,
}

/// Decodes a hex-encoded ASCII byte string back into UTF-8.
///
/// # Arguments
/// * `hex` - Even-length hexadecimal string.
///
/// # Returns
/// Decoded UTF-8 `String` (`None` if malformed or empty).
fn decode_hex_ident(hex: &str) -> Option<String> {
    if hex.is_empty() || !hex.len().is_multiple_of(2) {
        return None;
    }
    let mut bytes = Vec::with_capacity(hex.len() / 2);
    for pair in hex.as_bytes().as_chunks::<2>().0 {
        let s = std::str::from_utf8(pair).ok()?;
        bytes.push(u8::from_str_radix(s, 16).ok()?);
    }
    String::from_utf8(bytes).ok()
}

/// Extracts, decodes, and strips the `"olang.dbg.vars"` attribute on `func`.
///
/// # Arguments
/// * `func` - Defined LLVM function `LLVMValueRef`.
///
/// # Returns
/// Ordered [`DecodedDbgVar`] vector (empty if `"olang.dbg.vars"` was absent).
///
/// # Safety
/// Caller must pass a valid defined function `LLVMValueRef`.
unsafe fn take_decoded_fn_debug_vars(func: mlir_sys::LLVMValueRef) -> Vec<DecodedDbgVar> {
    let klen = c_uint::try_from(DBG_VARS_ATTR_KEY.len()).unwrap_or(14);
    // SAFETY: Queries and removes `"olang.dbg.vars"` on live function `func`.
    let raw_opt = unsafe {
        let attr = ffi::LLVMGetStringAttributeAtIndex(
            func,
            ffi::LLVM_ATTRIBUTE_FUNCTION_INDEX,
            DBG_VARS_ATTR_KEY.as_ptr().cast::<c_char>(),
            klen,
        );
        if attr.is_null() {
            None
        } else {
            let mut vlen: c_uint = 0;
            let vptr = ffi::LLVMGetStringAttributeValue(attr, &raw mut vlen);
            let slice =
                std::slice::from_raw_parts(vptr.cast::<u8>(), usize::try_from(vlen).unwrap_or(0));
            let text = String::from_utf8_lossy(slice).into_owned();
            ffi::LLVMRemoveStringAttributeAtIndex(
                func,
                ffi::LLVM_ATTRIBUTE_FUNCTION_INDEX,
                DBG_VARS_ATTR_KEY.as_ptr().cast::<c_char>(),
                klen,
            );
            Some(text)
        }
    };
    let Some(raw) = raw_opt else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in raw.split(';').filter(|s| !s.is_empty()) {
        let mut parts = entry.split(',');
        let (Some(kind_s), Some(hex_nm), Some(line_s), Some(col_s), Some(bind_s)) = (
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
        ) else {
            continue;
        };
        let Some(name) = decode_hex_ident(hex_nm) else {
            continue;
        };
        let param_arg_no = kind_s
            .strip_prefix('P')
            .and_then(|n| n.parse::<c_uint>().ok())
            .filter(|&n| n >= 1);
        let line = line_s.parse::<c_uint>().unwrap_or(1).max(1);
        let col = col_s.parse::<c_uint>().unwrap_or(1).max(1);
        let binding = if let Some(ps) = bind_s.strip_prefix('p')
            && let Ok(pi) = ps.parse::<c_uint>()
        {
            DecodedDbgBinding::Param(pi)
        } else if let Some(cs) = bind_s.strip_prefix('c')
            && let Ok(imm) = cs.parse::<i64>()
        {
            DecodedDbgBinding::ConstI64(imm)
        } else if let Some(is) = bind_s.strip_prefix('i')
            && let Some((bs, os)) = is.split_once('.')
            && let (Ok(bi), Ok(oi)) = (bs.parse::<usize>(), os.parse::<usize>())
        {
            DecodedDbgBinding::Inst(bi, oi)
        } else {
            DecodedDbgBinding::UnitFallback
        };
        out.push(DecodedDbgVar {
            param_arg_no,
            name,
            line,
            col,
            binding,
        });
    }
    out
}

/// Shared module-level DWARF type/file/cache context passed into [`attach_function_debug_locations`].
struct ModuleDwarfBuildCtx<'a> {
    /// Owning `LLVMContextRef`.
    llvm_ctx: LLVMContextRef,
    /// Active `LLVMDIBuilderRef`.
    dib: LLVMDIBuilderRef,
    /// Primary compilation-unit `DIFile`.
    di_file: mlir_sys::LLVMMetadataRef,
    ///Compilation-unit source directory string.
    dir_str: &'a str,
    /// Shared `DISubroutineType`.
    subr_ty: mlir_sys::LLVMMetadataRef,
    /// `DIDerivedType` typedef `ocaml_value` -> 64-bit `DIBasicType` `ocaml_word`.
    ocaml_val_ty: mlir_sys::LLVMMetadataRef,
    /// Shared empty `DIExpression` (`!DIExpression()`).
    empty_expr: mlir_sys::LLVMMetadataRef,
    /// Cached `(file, line) -> inlined DISubprogram` scopes for `InlinedAt` `DILocation` chains.
    inlined_scopes: HashMap<(String, c_uint), mlir_sys::LLVMMetadataRef>,
}

/// Materializes an [`ExtractedMlirLoc`] (including recursive `inlined_at` caller chains) into a `DILocation`.
///
/// Outermost frame is always scoped to `root_sp` (`func`'s `DISubprogram`), while inner inlined frames
/// receive cached local `DISubprogram` scopes so LLVM's `Verifier::visitDILocation` invariants hold.
///
/// # Arguments
/// * `dctx` - Mutable [`ModuleDwarfBuildCtx`].
/// * `loc` - Extracted MLIR operation location chain.
/// * `root_sp` - Enclosing function's `DISubprogram`.
/// * `is_optimized` - `1` when optimization level `!= O0`, else `0`.
///
/// # Returns
/// Scoped `DILocation` `LLVMMetadataRef`.
///
/// # Safety
/// Caller must ensure `dctx` and `root_sp` belong to the active module and context.
unsafe fn materialize_di_location_chain(
    dctx: &mut ModuleDwarfBuildCtx<'_>,
    loc: &ExtractedMlirLoc,
    root_sp: mlir_sys::LLVMMetadataRef,
    is_optimized: LLVMBool,
) -> mlir_sys::LLVMMetadataRef {
    // SAFETY: Caller guarantees live `dctx` and `root_sp` handles in the same LLVM context.
    unsafe {
        let Some(parent) = loc.inlined_at.as_deref() else {
            return ffi::LLVMDIBuilderCreateDebugLocation(
                dctx.llvm_ctx,
                loc.line,
                loc.col,
                root_sp,
                std::ptr::null_mut(),
            );
        };
        let parent_dl = materialize_di_location_chain(dctx, parent, root_sp, is_optimized);
        let key = (loc.file.clone(), loc.line);
        let inlined_sp = if let Some(&cached) = dctx.inlined_scopes.get(&key) {
            cached
        } else {
            let inl_file = ffi::LLVMDIBuilderCreateFile(
                dctx.dib,
                loc.file.as_ptr().cast::<c_char>(),
                loc.file.len(),
                dctx.dir_str.as_ptr().cast::<c_char>(),
                dctx.dir_str.len(),
            );
            let inl_name = format!("__olang_inlined_{}_{}", loc.file, loc.line);
            let sp = ffi::LLVMDIBuilderCreateFunction(
                dctx.dib,
                inl_file,
                inl_name.as_ptr().cast::<c_char>(),
                inl_name.len(),
                inl_name.as_ptr().cast::<c_char>(),
                inl_name.len(),
                inl_file,
                loc.line,
                dctx.subr_ty,
                1,
                1,
                loc.line,
                0,
                is_optimized,
            );
            let _ = dctx.inlined_scopes.insert(key, sp);
            sp
        };
        ffi::LLVMDIBuilderCreateDebugLocation(
            dctx.llvm_ctx,
            loc.line,
            loc.col,
            inlined_sp,
            parent_dl,
        )
    }
}

/// Emits `DIParameterVariable` / `DILocalVariable` descriptors and `#dbg_value` records for `vars` on `func`.
///
/// # Arguments
/// * `dctx` - Active [`ModuleDwarfBuildCtx`].
/// * `func` - Defined LLVM function `LLVMValueRef`.
/// * `sp` - `func`'s `DISubprogram`.
/// * `non_phi_by_bb` - Per-block `(inst, after_inst)` pairs collected prior to `DbgRecord` insertion.
/// * `vars` - Decoded [`DecodedDbgVar`] slice.
///
/// # Safety
/// Caller must pass valid handles for a non-declaration `func` belonging to `dctx.llvm_ctx`.
unsafe fn attach_function_debug_variables(
    dctx: &ModuleDwarfBuildCtx<'_>,
    func: mlir_sys::LLVMValueRef,
    sp: mlir_sys::LLVMMetadataRef,
    non_phi_by_bb: &[Vec<(mlir_sys::LLVMValueRef, mlir_sys::LLVMValueRef)>],
    vars: &[DecodedDbgVar],
) {
    // SAFETY: Caller guarantees `func` is a non-declaration function (`LLVMIsDeclaration(func) == 0`)
    // whose entry block has at least one non-PHI instruction, and all handles belong to `dctx.llvm_ctx`.
    unsafe {
        let entry_first_inst = LLVMGetFirstInstruction(LLVMGetFirstBasicBlock(func));
        let void_ty = LLVMVoidTypeInContext(dctx.llvm_ctx);
        let i64_ty = LLVMInt64TypeInContext(dctx.llvm_ctx);
        let param_cnt = ffi::LLVMCountParams(func);
        let mut seen_arg_nos = HashSet::new();
        for var in vars {
            let di_var = if let Some(arg_no) = var.param_arg_no
                && seen_arg_nos.insert(arg_no)
            {
                ffi::LLVMDIBuilderCreateParameterVariable(
                    dctx.dib,
                    sp,
                    var.name.as_ptr().cast::<c_char>(),
                    var.name.len(),
                    arg_no,
                    dctx.di_file,
                    var.line,
                    dctx.ocaml_val_ty,
                    1,
                    0,
                )
            } else {
                ffi::LLVMDIBuilderCreateAutoVariable(
                    dctx.dib,
                    sp,
                    var.name.as_ptr().cast::<c_char>(),
                    var.name.len(),
                    dctx.di_file,
                    var.line,
                    dctx.ocaml_val_ty,
                    1,
                    0,
                    64,
                )
            };
            let var_dl = ffi::LLVMDIBuilderCreateDebugLocation(
                dctx.llvm_ctx,
                var.line,
                var.col,
                sp,
                std::ptr::null_mut(),
            );
            let mut before_inst = entry_first_inst;
            let val = match var.binding {
                DecodedDbgBinding::Param(p_idx) if p_idx < param_cnt => LLVMGetParam(func, p_idx),
                DecodedDbgBinding::ConstI64(imm) => LLVMConstInt(i64_ty, imm.cast_unsigned(), 0),
                DecodedDbgBinding::Inst(bb_i, inst_i) => {
                    if let Some(&(inst, after_inst)) =
                        non_phi_by_bb.get(bb_i).and_then(|v| v.get(inst_i))
                        && LLVMTypeOf(inst) != void_ty
                    {
                        before_inst = after_inst;
                        inst
                    } else {
                        LLVMConstInt(i64_ty, 1, 0)
                    }
                }
                DecodedDbgBinding::Param(_) | DecodedDbgBinding::UnitFallback => {
                    LLVMConstInt(i64_ty, 1, 0)
                }
            };
            let _ = ffi::LLVMDIBuilderInsertDbgValueRecordBefore(
                dctx.dib,
                val,
                di_var,
                dctx.empty_expr,
                var_dl,
                before_inst,
            );
        }
    }
}

/// Resolves the `DISubprogram` declaration line for `fn_name` (`0` for synthetic startup/shim wrappers).
///
/// # Arguments
/// * `fn_name` - LLVM IR function symbol name.
/// * `line_map` - Optional proportional [`FunctionLineMap`].
/// * `mlir_fn` - Optional extracted MLIR [`ExtractedFnDebugLocs`].
/// * `base_line` - Fallback compilation-unit line number.
///
/// # Returns
/// DWARF subprogram line number (`0` for synthetic wrappers).
fn resolve_dwarf_subprogram_line(
    fn_name: &str,
    line_map: Option<&FunctionLineMap>,
    mlir_fn: Option<&ExtractedFnDebugLocs>,
    base_line: c_uint,
) -> c_uint {
    if is_synthetic_backtrace_wrapper(fn_name) {
        return 0;
    }
    line_map.map_or_else(
        || {
            mlir_fn
                .and_then(ExtractedFnDebugLocs::fn_line)
                .or_else(|| mlir_fn.and_then(ExtractedFnDebugLocs::first_inst_line))
                .unwrap_or(base_line)
        },
        |fmap| u32::try_from(fmap.definition_line.get()).unwrap_or(u32::MAX),
    )
}

/// Resolves fallback `(line, col)` for an instruction without an explicit MLIR location (`(0, 0)` on synthetic wrappers).
///
/// # Arguments
/// * `fn_name` - LLVM IR function symbol name.
/// * `line_map` - Optional proportional [`FunctionLineMap`].
/// * `mlir_fn` - Optional extracted MLIR [`ExtractedFnDebugLocs`].
/// * `inst_pos` - `(global_inst_idx, total_insts)` instruction coordinates.
/// * `default_line` - Source unit [`LineNumber`] fallback.
///
/// # Returns
/// `(inst_line, inst_col)` DWARF coordinates.
fn resolve_dwarf_fallback_inst_loc(
    fn_name: &str,
    line_map: Option<&FunctionLineMap>,
    mlir_fn: Option<&ExtractedFnDebugLocs>,
    inst_pos: (usize, usize),
    default_line: LineNumber,
) -> (c_uint, c_uint) {
    if is_synthetic_backtrace_wrapper(fn_name) {
        return (0, 0);
    }
    let base_line: c_uint = u32::try_from(default_line.get()).unwrap_or(u32::MAX);
    line_map.map_or_else(
        || {
            let fl = mlir_fn.and_then(|m| m.fn_loc.as_ref());
            (fl.map_or(base_line, |l| l.line), fl.map_or(1, |l| l.col))
        },
        |fmap| {
            let resolved = fmap.resolve_instruction_line(inst_pos.0, inst_pos.1, default_line);
            (u32::try_from(resolved.get()).unwrap_or(u32::MAX), 1)
        },
    )
}

/// Attaches `DISubprogram`, per-instruction `DILocation` (with column & `InlinedAt`), and local variable `#dbg_value`s to `func`.
///
/// # Arguments
/// * `dctx` - Mutable [`ModuleDwarfBuildCtx`].
/// * `func` - Defined function `LLVMValueRef`.
/// * `request` - [`CodegenRequest`] carrying source line mappings and optimization level.
/// * `mlir_locs` - Extracted MLIR debug locations keyed by function symbol name.
///
/// # Safety
/// Caller must pass valid live LLVM handles belonging to the same `LLVMModuleRef` and `LLVMContextRef`.
unsafe fn attach_function_debug_locations(
    dctx: &mut ModuleDwarfBuildCtx<'_>,
    func: mlir_sys::LLVMValueRef,
    request: &CodegenRequest,
    mlir_locs: &HashMap<String, ExtractedFnDebugLocs>,
) {
    let base_line: c_uint =
        u32::try_from(request.source_unit.default_line.get()).unwrap_or(u32::MAX);
    let is_optimized: LLVMBool = i32::from(request.opt_level != OptimizationLevel::O0);
    // SAFETY: Caller guarantees live handles; attaches `DISubprogram`, scoped `DILocation`s, and `#dbg_value`s.
    unsafe {
        let decoded_vars = take_decoded_fn_debug_vars(func);
        let mut name_len: usize = 0;
        let name_ptr = LLVMGetValueName2(func, std::ptr::from_mut(&mut name_len));
        let name_bytes = std::slice::from_raw_parts(name_ptr.cast::<u8>(), name_len);
        let fn_name = String::from_utf8_lossy(name_bytes);
        let is_synth = is_synthetic_backtrace_wrapper(fn_name.as_ref());
        let line_map = request
            .source_unit
            .function_lines
            .get(fn_name.as_ref())
            .cloned()
            .or_else(|| lookup_lowered_function_lines(fn_name.as_ref()));
        let mlir_fn = mlir_locs.get(fn_name.as_ref());
        let fn_line =
            resolve_dwarf_subprogram_line(fn_name.as_ref(), line_map.as_ref(), mlir_fn, base_line);
        let sp = ffi::LLVMDIBuilderCreateFunction(
            dctx.dib,
            dctx.di_file,
            name_ptr,
            name_len,
            name_ptr,
            name_len,
            dctx.di_file,
            fn_line,
            dctx.subr_ty,
            0,
            1,
            fn_line,
            0,
            is_optimized,
        );
        ffi::LLVMSetSubprogram(func, sp);

        let total_insts = count_defined_fn_instructions(func);
        let (mut global_inst_idx, mut bb_idx, mut non_phi_by_bb) = (0_usize, 0_usize, Vec::new());
        let mut bb = LLVMGetFirstBasicBlock(func);
        while !bb.is_null() {
            let (mut bb_non_phis, mut non_phi_in_bb) = (Vec::new(), 0_usize);
            let mut inst = LLVMGetFirstInstruction(bb);
            while !inst.is_null() {
                let next_inst = LLVMGetNextInstruction(inst);
                let mlir_inst_loc = if LLVMIsAPHINode(inst).is_null() {
                    let cur_non_phi = non_phi_in_bb;
                    non_phi_in_bb = non_phi_in_bb.saturating_add(1);
                    let after_inst = if next_inst.is_null() { inst } else { next_inst };
                    bb_non_phis.push((inst, after_inst));
                    (!is_synth)
                        .then(|| mlir_fn.and_then(|m| m.loc_at(bb_idx, cur_non_phi)))
                        .flatten()
                } else {
                    None
                };
                let loc = if let Some(explicit_loc) = mlir_inst_loc {
                    materialize_di_location_chain(dctx, explicit_loc, sp, is_optimized)
                } else {
                    let (inst_line, inst_col) = resolve_dwarf_fallback_inst_loc(
                        fn_name.as_ref(),
                        line_map.as_ref(),
                        mlir_fn,
                        (global_inst_idx, total_insts),
                        request.source_unit.default_line,
                    );
                    ffi::LLVMDIBuilderCreateDebugLocation(
                        dctx.llvm_ctx,
                        inst_line,
                        inst_col,
                        sp,
                        std::ptr::null_mut(),
                    )
                };
                ffi::LLVMInstructionSetDebugLoc(inst, loc);
                global_inst_idx = global_inst_idx.saturating_add(1);
                inst = next_inst;
            }
            non_phi_by_bb.push(bb_non_phis);
            bb_idx = bb_idx.saturating_add(1);
            bb = LLVMGetNextBasicBlock(bb);
        }
        if !decoded_vars.is_empty() {
            attach_function_debug_variables(dctx, func, sp, &non_phi_by_bb, &decoded_vars);
        }
    }
}

/// Synthesizes `FullDebug` `DIFile`, `DICompileUnit`, `DIBasicType`/`DIDerivedType`, `DISubprogram`,
/// exact `DILocation`s, and `DIParameterVariable`/`DILocalVariable` `#dbg_value` records.
///
/// # Arguments
/// * `llvm_ctx` - Owning `LLVMContextRef`.
/// * `llvm_mod` - Target `LLVMModuleRef`.
/// * `file_and_dir` - `(source_filename, source_directory)` pair.
/// * `request` - [`CodegenRequest`] carrying line and opt-level metadata.
/// * `mlir_locs` - Extracted MLIR debug locations keyed by function symbol name.
fn populate_debug_line_tables(
    llvm_ctx: LLVMContextRef,
    llvm_mod: LLVMModuleRef,
    file_and_dir: (&str, &str),
    request: &CodegenRequest,
    mlir_locs: &HashMap<String, ExtractedFnDebugLocs>,
) {
    let (file_str, dir_str) = file_and_dir;
    let producer = concat!("olang ", env!("CARGO_PKG_VERSION"), " (LLVM 23)");
    let is_optimized: LLVMBool = i32::from(request.opt_level != OptimizationLevel::O0);

    // SAFETY: `llvm_ctx` and `llvm_mod` are valid live LLVM 23 handles. Ensures `NewDbgInfoFormat`
    // is active prior to `#dbg_value` insertion, attaches `FullDebug` OCaml compile unit + types,
    // and finalizes `OwnedDIBuilder` on drop.
    unsafe {
        ffi::LLVMSetIsNewDbgInfoFormat(llvm_mod, 1);
        let dib = OwnedDIBuilder(ffi::LLVMCreateDIBuilder(llvm_mod));
        let di_file = ffi::LLVMDIBuilderCreateFile(
            dib.0,
            file_str.as_ptr().cast::<c_char>(),
            file_str.len(),
            dir_str.as_ptr().cast::<c_char>(),
            dir_str.len(),
        );
        let _di_cu = ffi::LLVMDIBuilderCreateCompileUnit(
            dib.0,
            ffi::LLVM_DWARF_SOURCE_LANGUAGE_OCAML,
            di_file,
            producer.as_ptr().cast::<c_char>(),
            producer.len(),
            is_optimized,
            std::ptr::null(),
            0,
            0,
            std::ptr::null(),
            0,
            ffi::LLVM_DWARF_EMISSION_FULL,
            0,
            0,
            1,
            std::ptr::null(),
            0,
            std::ptr::null(),
            0,
        );
        let word_name = b"ocaml_word";
        let ocaml_word_ty = ffi::LLVMDIBuilderCreateBasicType(
            dib.0,
            word_name.as_ptr().cast::<c_char>(),
            word_name.len(),
            64,
            ffi::DW_ATE_SIGNED,
            0,
        );
        let val_name = b"ocaml_value";
        let ocaml_val_ty = ffi::LLVMDIBuilderCreateTypedef(
            dib.0,
            ocaml_word_ty,
            val_name.as_ptr().cast::<c_char>(),
            val_name.len(),
            di_file,
            1,
            di_file,
            64,
        );
        let mut subr_params = [ocaml_val_ty];
        let subr_ty =
            ffi::LLVMDIBuilderCreateSubroutineType(dib.0, di_file, subr_params.as_mut_ptr(), 1, 0);
        let empty_expr = ffi::LLVMDIBuilderCreateExpression(dib.0, std::ptr::null_mut(), 0);
        let mut dctx = ModuleDwarfBuildCtx {
            llvm_ctx,
            dib: dib.0,
            di_file,
            dir_str,
            subr_ty,
            ocaml_val_ty,
            empty_expr,
            inlined_scopes: HashMap::new(),
        };

        let mut func = LLVMGetFirstFunction(llvm_mod);
        while !func.is_null() {
            if LLVMIsDeclaration(func) == 0 {
                attach_function_debug_locations(&mut dctx, func, request, mlir_locs);
            }
            func = LLVMGetNextFunction(func);
        }
    }
}

/// Synthesizes DWARF v4 OCaml compile-unit, file, subprogram, and instruction line-table metadata.
///
/// # Arguments
/// * `llvm_ctx` - Owning `LLVMContextRef`.
/// * `llvm_mod` - Target `LLVMModuleRef`.
/// * `request` - [`CodegenRequest`] carrying source unit file, directory, line, and opt-level metadata.
/// * `mlir_locs` - Extracted MLIR `FileLineCol` debug locations keyed by function symbol name.
fn attach_dwarf_line_tables(
    llvm_ctx: LLVMContextRef,
    llvm_mod: LLVMModuleRef,
    request: &CodegenRequest,
    mlir_locs: &HashMap<String, ExtractedFnDebugLocs>,
) {
    add_dwarf_module_flags(llvm_ctx, llvm_mod);
    let file_str = request.source_unit.source_filename.as_str();
    let raw_dir = request.source_unit.source_directory.to_string_lossy();
    let cwd_buf = std::env::current_dir().unwrap_or_default();
    let cwd_lossy = cwd_buf.to_string_lossy();
    let dir_ref = if raw_dir.is_empty() {
        cwd_lossy.as_ref()
    } else {
        raw_dir.as_ref()
    };
    populate_debug_line_tables(llvm_ctx, llvm_mod, (file_str, dir_ref), request, mlir_locs);
}

/// Synthesizes Microsoft `CodeView` + `.debug$H` GHASH debug tables with normalized Windows source paths.
///
/// # Arguments
/// * `llvm_ctx` - Owning `LLVMContextRef`.
/// * `llvm_mod` - Target `LLVMModuleRef`.
/// * `request` - [`CodegenRequest`] carrying source unit file, directory, line, and opt-level metadata.
/// * `mlir_locs` - Extracted MLIR `FileLineCol` debug locations keyed by function symbol name.
fn attach_codeview_debug_tables(
    llvm_ctx: LLVMContextRef,
    llvm_mod: LLVMModuleRef,
    request: &CodegenRequest,
    mlir_locs: &HashMap<String, ExtractedFnDebugLocs>,
) {
    add_codeview_module_flags(llvm_ctx, llvm_mod);
    let raw_file = request.source_unit.source_filename.as_str();
    let raw_dir = request.source_unit.source_directory.to_string_lossy();
    let (norm_file, norm_dir) = normalize_codeview_source_path(raw_file, raw_dir.as_ref());
    populate_debug_line_tables(
        llvm_ctx,
        llvm_mod,
        (&norm_file, &norm_dir),
        request,
        mlir_locs,
    );
}

impl Llvm23TargetBackend {
    /// Translates an in-memory `MlirModule` to an `LLVMModuleRef`, attaches target/debug metadata,
    /// and executes `LLVMRunPasses` once.
    ///
    /// # Arguments
    /// * `raw_module` - Live borrowed `MlirModule` handle.
    /// * `purity` - [`MlirDialectPurity`] conversion requirement.
    /// * `req` - Target, optimization, debug, and GC configuration.
    ///
    /// # Returns
    /// Optimized [`LlvmIrModule`] ready for one or more artifact emissions.
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmCodegen`] if `raw_module` is null, conversion fails, or passes fail.
    fn translate_and_optimize_in_memory_mlir(
        &self,
        raw_module: MlirModule,
        purity: MlirDialectPurity,
        req: &CodegenRequest,
    ) -> OlangResult<LlvmIrModule> {
        let artifact = req.source_unit.source_filename.as_str();
        let triple_str = req.target_triple.as_str();
        if raw_module.ptr.is_null() {
            return Err(OlangError::LlvmCodegen {
                target_triple: triple_str.to_owned(),
                artifact: artifact.to_owned(),
                reason: String::from("null MlirModule supplied to compile_in_memory_mlir_module"),
            });
        }
        let (c_triple, dl_cstr) =
            self.resolve_target_data_layout_cstr(&req.target_triple, artifact)?;
        // SAFETY: `raw_module.ptr` was verified non-null above; `mlirModuleGetContext` borrows the
        // owning MLIR context and `mlirRegisterAllLLVMTranslations` is idempotent on that context.
        let mod_ctx = unsafe {
            let ctx = mlirModuleGetContext(raw_module);
            mlirRegisterAllLLVMTranslations(ctx);
            ctx
        };
        if purity == MlirDialectPurity::RequiresStandardConversion {
            let conv_res = run_mlir_to_llvm_dialect_passes(mod_ctx, raw_module, self.fault);
            if conv_res.value == 0 {
                return Err(OlangError::LlvmCodegen {
                    target_triple: triple_str.to_owned(),
                    artifact: artifact.to_owned(),
                    reason: String::from("MLIR func/cf/arith-to-llvm conversion pipeline failed"),
                });
            }
        }
        let mlir_locs = extract_mlir_module_debug_locs(raw_module);
        // SAFETY: `LLVMContextCreate` allocates a fresh owned LLVM context, and
        // `mlirTranslateModuleToLLVMIR` translates `raw_module` without taking ownership of `raw_module`.
        let (llvm_ctx, llvm_mod) = unsafe {
            let ctx = LLVMContextCreate();
            let op = mlirModuleGetOperation(raw_module);
            let module = mlirTranslateModuleToLLVMIR(op, ctx);
            (ctx, module)
        };
        let mut ir_module = finalize_translated_llvm_module(
            llvm_ctx, llvm_mod, &c_triple, &dl_cstr, req, &mlir_locs,
        )?;
        self.run_llvm_passes(&mut ir_module, req)?;
        Ok(ir_module)
    }
}

impl LlvmTargetPort for Llvm23TargetBackend {
    fn host_target_triple(&self) -> OlangResult<TargetTriple> {
        if self.fault != BackendFault::EmptyHostTriple
            && let Some(cached) = self.cached_host_triple.get()
        {
            return Ok(cached.clone());
        }
        initialize_llvm_23_targets();
        let raw_triple = if self.fault == BackendFault::EmptyHostTriple {
            String::new()
        } else {
            // SAFETY: `LLVMGetDefaultTargetTriple` allocates a fresh NUL-terminated C string owned
            // by the caller and freed inside `take_llvm_c_message` via `LLVMDisposeMessage`.
            unsafe { take_llvm_c_message(ffi::LLVMGetDefaultTargetTriple(), "") }
        };
        let parsed = TargetTriple::new(raw_triple)?;
        let _ = self.cached_host_triple.set(parsed.clone());
        Ok(parsed)
    }

    fn translate_mlir_to_llvm(
        &self,
        mlir: &VerifiedMlirText,
        request: &CodegenRequest,
    ) -> OlangResult<LlvmIrModule> {
        let artifact = request.source_unit.source_filename.as_str();
        let triple_str = request.target_triple.as_str();
        let (c_triple, dl_cstr) =
            self.resolve_target_data_layout_cstr(&request.target_triple, artifact)?;

        let mlir_bytes = mlir.as_str().as_bytes();
        let str_ref = MlirStringRef {
            data: mlir_bytes.as_ptr().cast::<c_char>(),
            length: mlir_bytes.len(),
        };

        let (llvm_ctx, llvm_mod, mlir_locs) = {
            let lease = self.checkout_mlir_context();
            let mlir_ctx = lease.raw_context();
            // SAFETY: `mlir_ctx` is exclusively leased from `self.mlir_ctx_pool` and `str_ref` borrows `mlir`.
            let raw_mlir_mod = unsafe { mlirModuleCreateParse(mlir_ctx, str_ref) };
            if raw_mlir_mod.ptr.is_null() {
                return Err(OlangError::LlvmCodegen {
                    target_triple: triple_str.to_owned(),
                    artifact: artifact.to_owned(),
                    reason: String::from("failed to parse MLIR module prior to LLVM translation"),
                });
            }
            let mlir_mod = OwnedMlirModule(raw_mlir_mod);

            let conv_res = run_mlir_to_llvm_dialect_passes(mlir_ctx, mlir_mod.0, self.fault);
            if conv_res.value == 0 {
                return Err(OlangError::LlvmCodegen {
                    target_triple: triple_str.to_owned(),
                    artifact: artifact.to_owned(),
                    reason: String::from("MLIR func/cf/arith-to-llvm conversion pipeline failed"),
                });
            }
            let locs = extract_mlir_module_debug_locs(mlir_mod.0);

            // SAFETY: `LLVMContextCreate` allocates a fresh owned LLVM context, and
            // `mlirTranslateModuleToLLVMIR` translates `mlir_mod.0` into an `LLVMModuleRef` in `ctx`.
            unsafe {
                let ctx = LLVMContextCreate();
                let op = mlirModuleGetOperation(mlir_mod.0);
                let module = mlirTranslateModuleToLLVMIR(op, ctx);
                (ctx, module, locs)
            }
        };

        finalize_translated_llvm_module(
            llvm_ctx, llvm_mod, &c_triple, &dl_cstr, request, &mlir_locs,
        )
    }

    fn run_llvm_passes(
        &self,
        module: &mut LlvmIrModule,
        request: &CodegenRequest,
    ) -> OlangResult<()> {
        initialize_llvm_23_targets();
        let artifact = request.source_unit.source_filename.as_str();
        let triple_str = request.target_triple.as_str();

        let native = match &mut module.0 {
            LlvmIrModuleInner::Native(native) => native,
            LlvmIrModuleInner::Synthetic(_) => {
                return Err(OlangError::LlvmCodegen {
                    target_triple: triple_str.to_owned(),
                    artifact: artifact.to_owned(),
                    reason: String::from(
                        "Llvm23TargetBackend cannot run passes on synthetic mock module",
                    ),
                });
            }
        };

        let spec = CodegenPassSpec {
            triple: &request.target_triple,
            opt_level: request.opt_level,
            cpu_policy: &request.cpu_policy,
            wasm_features_override: request.wasm_features_override.as_ref(),
            gc_mode: request.gc_mode,
            lto_mode: request.lto_mode,
            pgo_mode: &request.pgo_mode,
            artifact,
        };
        self.run_llvm_passes_raw(native.module, &spec)
    }

    fn emit_machine_artifact(
        &self,
        module: &LlvmIrModule,
        request: &CodegenRequest,
    ) -> OlangResult<CodegenOutput> {
        initialize_llvm_23_targets();
        let artifact = request.source_unit.source_filename.as_str();
        let triple_str = request.target_triple.as_str();

        let native = match &module.0 {
            LlvmIrModuleInner::Native(native) => native,
            LlvmIrModuleInner::Synthetic(_) => {
                return Err(OlangError::LlvmCodegen {
                    target_triple: triple_str.to_owned(),
                    artifact: artifact.to_owned(),
                    reason: String::from(
                        "Llvm23TargetBackend cannot emit from synthetic mock module",
                    ),
                });
            }
        };

        match request.artifact_kind {
            CodegenArtifactKind::LlvmIrText => {
                // SAFETY: `native.module` is a valid `LLVMModuleRef`; `LLVMPrintModuleToString`
                // returns a newly allocated NUL-terminated string freed by `take_llvm_c_message`.
                let ir_text =
                    unsafe { take_llvm_c_message(LLVMPrintModuleToString(native.module), "") };
                Ok(CodegenOutput::LlvmIrText(ir_text))
            }
            CodegenArtifactKind::TargetAssembly => {
                let tm_spec = TargetMachineSpec {
                    triple: &request.target_triple,
                    opt_level: request.opt_level,
                    cpu_policy: &request.cpu_policy,
                    wasm_features_override: request.wasm_features_override.as_ref(),
                };
                let raw_bytes = self.emit_target_buffer_raw(
                    native.module,
                    &tm_spec,
                    artifact,
                    ffi::LLVM_ASSEMBLY_FILE,
                )?;
                let candidate = if self.fault == BackendFault::InvalidAssemblyUtf8 {
                    vec![0xFF_u8]
                } else {
                    raw_bytes
                };
                let asm_text = String::from_utf8(candidate)
                    .map_err(|err| OlangError::utf8_owned(artifact, err))?;
                Ok(CodegenOutput::TargetAssembly(asm_text))
            }
            CodegenArtifactKind::NativeObject => {
                if request.gc_mode == GcRootLoweringMode::StatepointStackmaps
                    && request.target_triple.object_format() == ObjectContainerFormat::MachO
                    && module_contains_gc_statepoints(native.module)
                {
                    const MACHO_KEEP_STACKMAPS_ASM: &[u8] = b".no_dead_strip __LLVM_StackMaps\n";
                    // SAFETY: `native.module` is a live `LLVMModuleRef`; `LLVMAppendModuleInlineAsm`
                    // copies `MACHO_KEEP_STACKMAPS_ASM.len()` bytes into the module's inline-asm string.
                    unsafe {
                        mlir_sys::LLVMAppendModuleInlineAsm(
                            native.module,
                            MACHO_KEEP_STACKMAPS_ASM.as_ptr().cast::<c_char>(),
                            MACHO_KEEP_STACKMAPS_ASM.len(),
                        );
                    }
                }
                let tm_spec = TargetMachineSpec {
                    triple: &request.target_triple,
                    opt_level: request.opt_level,
                    cpu_policy: &request.cpu_policy,
                    wasm_features_override: request.wasm_features_override.as_ref(),
                };
                let obj_bytes = match request.lto_mode {
                    LtoMode::Disabled => self.emit_target_buffer_raw(
                        native.module,
                        &tm_spec,
                        artifact,
                        ffi::LLVM_OBJECT_FILE,
                    )?,
                    LtoMode::ThinLto | LtoMode::FullLto => self.emit_bitcode_buffer_raw(
                        native.module,
                        &request.target_triple,
                        artifact,
                    )?,
                };
                Ok(CodegenOutput::NativeObject(obj_bytes))
            }
        }
    }

    fn compile_in_memory_mlir_module(
        &self,
        raw_module: MlirModule,
        purity: MlirDialectPurity,
        fallback_text: Option<&VerifiedMlirText>,
        req: &CodegenRequest,
    ) -> OlangResult<CodegenOutput> {
        let _ = fallback_text;
        let ir_module = self.translate_and_optimize_in_memory_mlir(raw_module, purity, req)?;
        self.emit_machine_artifact(&ir_module, req)
    }

    fn compile_in_memory_mlir_module_object_and_asm(
        &self,
        raw_module: MlirModule,
        purity: MlirDialectPurity,
        fallback_text: Option<&VerifiedMlirText>,
        object_req: &CodegenRequest,
    ) -> OlangResult<(CodegenOutput, CodegenOutput)> {
        let _ = fallback_text;
        let ir_module =
            self.translate_and_optimize_in_memory_mlir(raw_module, purity, object_req)?;
        let mut asm_req = object_req.clone();
        asm_req.artifact_kind = CodegenArtifactKind::TargetAssembly;
        let asm_out = self.emit_machine_artifact(&ir_module, &asm_req)?;
        let obj_out = self.emit_machine_artifact(&ir_module, object_req)?;
        Ok((obj_out, asm_out))
    }

    fn emit_startup_entry_object(&self, spec: &StartupEntrySpec) -> OlangResult<CodegenOutput> {
        let owned = self.build_startup_llvm_module(spec)?;
        let tm_spec = TargetMachineSpec {
            triple: &spec.target_triple,
            opt_level: OptimizationLevel::O1,
            cpu_policy: &TargetCpuPolicy::GenericBaseline,
            wasm_features_override: None,
        };
        match spec.lto_mode {
            LtoMode::Disabled => self
                .emit_target_buffer_raw(
                    owned.module,
                    &tm_spec,
                    STARTUP_ARTIFACT_NAME,
                    ffi::LLVM_OBJECT_FILE,
                )
                .map(CodegenOutput::NativeObject),
            LtoMode::ThinLto | LtoMode::FullLto => {
                let pass_spec = CodegenPassSpec {
                    triple: &spec.target_triple,
                    opt_level: OptimizationLevel::O1,
                    cpu_policy: &TargetCpuPolicy::GenericBaseline,
                    wasm_features_override: None,
                    gc_mode: GcRootLoweringMode::ShadowStackFallback,
                    lto_mode: spec.lto_mode,
                    pgo_mode: &PgoMode::Disabled,
                    artifact: STARTUP_ARTIFACT_NAME,
                };
                self.run_llvm_passes_raw(owned.module, &pass_spec)?;
                self.emit_bitcode_buffer_raw(
                    owned.module,
                    &spec.target_triple,
                    STARTUP_ARTIFACT_NAME,
                )
                .map(CodegenOutput::NativeObject)
            }
        }
    }
}
