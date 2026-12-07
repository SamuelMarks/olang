// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Production [`Llvm23TargetBackend`] implementing [`LlvmTargetPort`] over LLVM/MLIR 23 C APIs.
//!
//! Translates verified MLIR `llvm` (and `func`/`cf`/`arith` + `llvm`) dialect modules via
//! `mlirTranslateModuleToLLVMIR`, configures target data layouts and PIC relocation, attaches
//! `"frame-pointer"` function attributes (`"all"` / `"non-leaf"`), synthesizes OCaml DWARF v4
//! debug line tables (`-g`), executes LLVM 23 new `PassManager` pipelines (`LLVMRunPasses`), and
//! emits `.ll`, `.s`, and `.o` (Mach-O, ELF, COFF) machine artifacts.

use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_uint};
use std::mem::ManuallyDrop;
use std::sync::{Mutex, Once, OnceLock};

use mlir_sys::{
    LLVMAddAttributeAtIndex, LLVMAddFunction, LLVMAddGlobal, LLVMAppendBasicBlockInContext,
    LLVMArrayType2, LLVMBool, LLVMBuildCall2, LLVMBuildExtractElement, LLVMBuildInsertElement,
    LLVMBuildIntToPtr, LLVMBuildRet, LLVMBuilderRef, LLVMConstArray2, LLVMConstInt,
    LLVMContextCreate, LLVMContextDispose, LLVMContextRef, LLVMCreateBuilderInContext,
    LLVMCreateEnumAttribute, LLVMDIBuilderRef, LLVMDisposeBuilder, LLVMDisposeMemoryBuffer,
    LLVMDisposeMessage, LLVMDisposeModule, LLVMFunctionType, LLVMGetBufferSize, LLVMGetBufferStart,
    LLVMGetElementType, LLVMGetEnumAttributeKindForName, LLVMGetFirstBasicBlock,
    LLVMGetFirstFunction, LLVMGetFirstGlobal, LLVMGetFirstInstruction, LLVMGetModuleContext,
    LLVMGetNextBasicBlock, LLVMGetNextFunction, LLVMGetNextGlobal, LLVMGetNextInstruction,
    LLVMGetOperand, LLVMGetParam, LLVMGetPoison, LLVMGetTypeKind, LLVMGetValueName2,
    LLVMGetVectorSize, LLVMInstructionEraseFromParent, LLVMInt8TypeInContext,
    LLVMInt32TypeInContext, LLVMInt64TypeInContext, LLVMIsAIntToPtrInst, LLVMIsDeclaration,
    LLVMIsGlobalConstant, LLVMMemoryBufferRef, LLVMModuleCreateWithNameInContext,
    LLVMModuleFlagBehavior_LLVMModuleFlagBehaviorWarning, LLVMModuleRef, LLVMPointerTypeInContext,
    LLVMPositionBuilderAtEnd, LLVMPositionBuilderBefore, LLVMPrintModuleToString,
    LLVMReplaceAllUsesWith, LLVMSetAlignment, LLVMSetDataLayout, LLVMSetGlobalConstant,
    LLVMSetInitializer, LLVMSetSection, LLVMSetSourceFileName, LLVMSetTarget,
    LLVMTypeKind_LLVMVectorTypeKind, LLVMTypeOf, LLVMValueAsMetadata, LLVMVoidTypeInContext,
    MlirContext, MlirLogicalResult, MlirModule, MlirPassManager, MlirStringRef,
    mlirContextAppendDialectRegistry, mlirContextCreate, mlirContextDestroy,
    mlirCreateConversionArithToLLVMConversionPass,
    mlirCreateConversionConvertControlFlowToLLVMPass, mlirCreateConversionConvertFuncToLLVMPass,
    mlirCreateConversionReconcileUnrealizedCastsPass, mlirDialectHandleInsertDialect,
    mlirDialectHandleLoadDialect, mlirDialectRegistryCreate, mlirDialectRegistryDestroy,
    mlirGetDialectHandle__arith__, mlirGetDialectHandle__cf__, mlirGetDialectHandle__func__,
    mlirGetDialectHandle__llvm__, mlirModuleCreateParse, mlirModuleDestroy, mlirModuleGetContext,
    mlirModuleGetOperation, mlirPassManagerAddOwnedPass, mlirPassManagerCreate,
    mlirPassManagerDestroy, mlirPassManagerRunOnOp, mlirRegisterAllLLVMTranslations,
    mlirTranslateModuleToLLVMIR,
};
use olang_error::{OlangError, OlangResult};
use olang_mlir::VerifiedMlirText;
use olang_types::compiler::{OptimizationLevel, TargetTriple};

use crate::port::{
    CodegenArtifactKind, CodegenOutput, CodegenRequest, DebugInfoMode, FramePointerMode,
    GcRootLoweringMode, LlvmIrModule, LlvmIrModuleInner, LlvmTargetPort, LtoMode,
    MlirDialectPurity, StartupEntrySpec,
};

/// LLVM 23 target, pass-builder, error, and DWARF C-API declarations not re-exported by `mlir-sys`.
mod ffi {
    use std::ffi::{c_char, c_uint};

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

    /// `LLVMDWARFEmissionLineTablesOnly` discriminant (`2`) from `llvm-c/DebugInfo.h`.
    pub(super) const LLVM_DWARF_EMISSION_LINE_TABLES_ONLY: c_uint = 2;

    /// `LLVMTailCallKindMustTail` discriminant (`2`) from `llvm-c/Core.h`.
    pub(super) const LLVM_TAIL_CALL_KIND_MUSTTAIL: c_uint = 2;

    /// `LLVMAttributeFunctionIndex` (`(unsigned)-1`) for call-site and function attributes.
    pub(super) const LLVM_ATTRIBUTE_FUNCTION_INDEX: c_uint = c_uint::MAX;

    /// `LLVMInternalLinkage` discriminant (`8`) from `llvm-c/Core.h`.
    pub(super) const LLVM_INTERNAL_LINKAGE: c_uint = 8;

    /// `LLVMPrivateLinkage` discriminant (`9`) from `llvm-c/Core.h`.
    pub(super) const LLVM_PRIVATE_LINKAGE: c_uint = 9;

    /// `LLVMExternalWeakLinkage` discriminant (`12`) from `llvm-c/Core.h`.
    pub(super) const LLVM_EXTERNAL_WEAK_LINKAGE: c_uint = 12;

    /// `LLVMGlobalUnnamedAddr` discriminant (`2`) from `llvm-c/Core.h`.
    pub(super) const LLVM_GLOBAL_UNNAMED_ADDR: c_uint = 2;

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

        /// Returns a heap-allocated default host target triple string (dispose via `LLVMDisposeMessage`).
        pub(super) fn LLVMGetDefaultTargetTriple() -> *mut c_char;

        /// Looks up a registered `LLVMTargetRef` matching `Triple`.
        pub(super) fn LLVMGetTargetFromTriple(
            Triple: *const c_char,
            T: *mut LLVMTargetRef,
            ErrorMessage: *mut *mut c_char,
        ) -> LLVMBool;

        /// Creates a configured `LLVMTargetMachineRef` for `T` and `Triple`.
        pub(super) fn LLVMCreateTargetMachine(
            T: LLVMTargetRef,
            Triple: *const c_char,
            CPU: *const c_char,
            Features: *const c_char,
            Level: c_uint,
            Reloc: c_uint,
            CodeModel: c_uint,
        ) -> LLVMTargetMachineRef;

        /// Destroys an `LLVMTargetMachineRef` created by [`LLVMCreateTargetMachine`].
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
    }
}

/// Thread-safe one-time LLVM 23 target registry initialization guard.
static INIT_LLVM_23_TARGETS: Once = Once::new();

/// Initializes `AArch64`, `X86`, and `RISCV` LLVM 23 targets, MC layers, and asm printers/parsers once.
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
        let (tm, triple_cstr) =
            self.create_target_machine(triple, OptimizationLevel::O0, artifact)?;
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

    /// Resolves `triple` and constructs a PIC [`OwnedTargetMachine`] paired with its [`CString`].
    ///
    /// # Arguments
    /// * `triple` - Validated [`TargetTriple`].
    /// * `opt_level` - Compiler [`OptimizationLevel`].
    /// * `artifact` - Source unit filename for diagnostic context.
    ///
    /// # Returns
    /// Pair of non-null [`OwnedTargetMachine`] and NUL-checked target triple [`CString`].
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmCodegen`] on interior NUL bytes, unknown target triple, or null machine.
    fn create_target_machine(
        &self,
        triple: &TargetTriple,
        opt_level: OptimizationLevel,
        artifact: &str,
    ) -> OlangResult<(OwnedTargetMachine, CString)> {
        let triple_cstr = cstring_for_codegen(triple.as_str(), triple.as_str(), artifact)?;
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

        let cg_opt = codegen_opt_level(opt_level);
        let tm_ptr = if self.fault == BackendFault::NullTargetMachine {
            std::ptr::null_mut()
        } else {
            // SAFETY: `target_ref` was populated by `LLVMGetTargetFromTriple` above; CPU and feature
            // strings are static NUL-terminated C strings; PIC relocation is used across all targets.
            unsafe {
                ffi::LLVMCreateTargetMachine(
                    target_ref,
                    triple_cstr.as_ptr(),
                    c"".as_ptr(),
                    c"".as_ptr(),
                    cg_opt,
                    ffi::LLVM_RELOC_PIC,
                    ffi::LLVM_CODE_MODEL_DEFAULT,
                )
            }
        };

        if tm_ptr.is_null() {
            return Err(OlangError::LlvmCodegen {
                target_triple: triple.as_str().to_owned(),
                artifact: artifact.to_owned(),
                reason: String::from("LLVMCreateTargetMachine returned null"),
            });
        }
        Ok((OwnedTargetMachine(tm_ptr), triple_cstr))
    }

    /// Runs LLVM 23's `PassBuilder` pipeline on `llvm_mod` with vectorization/unrolling enabled at `O2`/`O3`.
    ///
    /// # Arguments
    /// * `llvm_mod` - Validated `LLVMModuleRef` to optimize in place.
    /// * `triple` - Validated [`TargetTriple`].
    /// * `opt_level` - Compiler [`OptimizationLevel`].
    /// * `gc_mode` - Active [`GcRootLoweringMode`].
    /// * `lto_mode` - Active [`LtoMode`].
    /// * `artifact` - Source unit filename for diagnostics.
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmCodegen`] if target machine creation or `LLVMRunPasses` fails.
    fn run_llvm_passes_raw(
        &self,
        llvm_mod: LLVMModuleRef,
        triple: &TargetTriple,
        opt_level: OptimizationLevel,
        gc_mode: GcRootLoweringMode,
        lto_mode: LtoMode,
        artifact: &str,
    ) -> OlangResult<()> {
        let (tm, _triple_cstr) = self.create_target_machine(triple, opt_level, artifact)?;
        let opt_passes = if self.fault == BackendFault::InvalidPassPipeline {
            c"not-a-valid-llvm-23-pass"
        } else {
            opt_pipeline_cstr(opt_level, lto_mode)
        };

        // SAFETY: `tm.0` is a valid non-null LLVM 23 target machine; `pb_opts` is RAII disposed.
        let pb_opts = unsafe {
            let opts = OwnedPassBuilderOptions(ffi::LLVMCreatePassBuilderOptions());
            if VECTORIZED_OPT_LEVELS.contains(&opt_level) {
                ffi::LLVMPassBuilderOptionsSetLoopVectorization(opts.0, 1);
                ffi::LLVMPassBuilderOptionsSetSLPVectorization(opts.0, 1);
                ffi::LLVMPassBuilderOptionsSetLoopUnrolling(opts.0, 1);
            }
            opts
        };

        run_single_pass_pipeline(llvm_mod, opt_passes, tm.0, pb_opts.0, triple, artifact)?;
        if gc_mode == GcRootLoweringMode::StatepointStackmaps {
            scalarize_vector_inttoptrs_for_statepoints(llvm_mod);
            run_single_pass_pipeline(
                llvm_mod,
                c"rewrite-statepoints-for-gc,function(dce)",
                tm.0,
                pb_opts.0,
                triple,
                artifact,
            )?;
        }
        Ok(())
    }

    /// Emits raw bytes from `LLVMTargetMachineEmitToMemoryBuffer` for assembly or object output.
    ///
    /// # Arguments
    /// * `llvm_mod` - Validated `LLVMModuleRef` to emit.
    /// * `triple` - Validated [`TargetTriple`].
    /// * `opt_level` - Compiler [`OptimizationLevel`].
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
        triple: &TargetTriple,
        opt_level: OptimizationLevel,
        artifact: &str,
        file_type: c_uint,
    ) -> OlangResult<Vec<u8>> {
        let (tm, _triple_cstr) = self.create_target_machine(triple, opt_level, artifact)?;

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

    /// Synthesizes `@olang_program_entry` and `@main` directly in an [`OwnedLlvmModule`] via LLVM C APIs.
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
        let bin_fmt = StartupBinaryFormat::from_triple(triple_str);
        let c_stackmap_sym = match &spec.stackmap_symbol {
            Some(sym) => {
                let ir_sym = if bin_fmt == StartupBinaryFormat::MachO && sym == "__LLVM_StackMaps" {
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
            None => None,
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
            populate_startup_functions(
                llvm_ctx,
                llvm_mod,
                bin_fmt,
                c_stackmap_sym.as_deref(),
                &c_init_syms,
                at_exit_policy,
            );
            apply_frame_pointer_attributes(
                owned.module,
                FramePointerMode::default_for_target(&spec.target_triple),
            );
            owned
        };
        Ok(owned)
    }
}

/// Binary object container family governing `StackMap` symbol mangling and section sentinels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StartupBinaryFormat {
    /// Apple Darwin/macOS Mach-O container (`_` symbol prefixing).
    MachO,
    /// Non-Mach-O (ELF/COFF) container with verbatim symbol names.
    NonMachO,
}

impl StartupBinaryFormat {
    /// Classifies `raw_triple` into [`Self::MachO`] or [`Self::NonMachO`].
    ///
    /// # Arguments
    /// * `raw_triple` - Target triple string slice.
    ///
    /// # Returns
    /// [`Self::MachO`] for Darwin/macOS triples, otherwise [`Self::NonMachO`].
    fn from_triple(raw_triple: &str) -> Self {
        if ["darwin", "macos"]
            .iter()
            .any(|os_tag| raw_triple.contains(os_tag))
        {
            Self::MachO
        } else {
            Self::NonMachO
        }
    }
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
/// * `bin_fmt` - Target [`StartupBinaryFormat`].
/// * `sm_cstr` - Validated `StackMap` start symbol name.
///
/// # Safety
/// Caller must pass valid non-null `llvm_ctx`, `llvm_mod`, and positioned `builder` handles.
unsafe fn emit_startup_stackmap_registration(
    llvm_ctx: LLVMContextRef,
    llvm_mod: LLVMModuleRef,
    builder: LLVMBuilderRef,
    bin_fmt: StartupBinaryFormat,
    sm_cstr: &CStr,
) {
    // SAFETY: Caller guarantees live `llvm_ctx`, `llvm_mod`, and `builder` handles in the same context.
    unsafe {
        let void_ty = LLVMVoidTypeInContext(llvm_ctx);
        let i8_ty = LLVMInt8TypeInContext(llvm_ctx);
        let i64_ty = LLVMInt64TypeInContext(llvm_ctx);
        let ptr_ty = LLVMPointerTypeInContext(llvm_ctx, 0);

        if bin_fmt == StartupBinaryFormat::NonMachO {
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

/// Populates `@olang_program_entry` and `@main` inside `llvm_mod` via LLVM 23 C-API builder calls.
///
/// # Arguments
/// * `llvm_ctx` - Owning `LLVMContextRef`.
/// * `llvm_mod` - Target `LLVMModuleRef`.
/// * `bin_fmt` - Target [`StartupBinaryFormat`].
/// * `stackmap_sym` - Optional validated `StackMap` symbol name.
/// * `c_init_syms` - Ordered `@<Unit>__init` function names.
/// * `at_exit_policy` - [`StdlibAtExitPolicy`] controlling `@olang_prim_Stdlib_do_at_exit`.
///
/// # Safety
/// Caller must pass valid non-null `llvm_ctx` and `llvm_mod` handles belonging to the same context.
unsafe fn populate_startup_functions(
    llvm_ctx: LLVMContextRef,
    llvm_mod: LLVMModuleRef,
    bin_fmt: StartupBinaryFormat,
    stackmap_sym: Option<&CStr>,
    c_init_syms: &[CString],
    at_exit_policy: StdlibAtExitPolicy,
) {
    // SAFETY: Caller guarantees valid `llvm_ctx` and `llvm_mod`; `OwnedLlvmBuilder` disposes on return.
    unsafe {
        let void_ty = LLVMVoidTypeInContext(llvm_ctx);
        let i32_ty = LLVMInt32TypeInContext(llvm_ctx);
        let i64_ty = LLVMInt64TypeInContext(llvm_ctx);
        let ptr_ty = LLVMPointerTypeInContext(llvm_ctx, 0);

        let mut init_argv_params = [i32_ty, ptr_ty];
        let init_argv_ty = LLVMFunctionType(void_ty, init_argv_params.as_mut_ptr(), 2, 0);
        let init_argv_fn = LLVMAddFunction(llvm_mod, c"olang_rt_init_argv".as_ptr(), init_argv_ty);

        let mut run_main_params = [ptr_ty];
        let run_main_ty = LLVMFunctionType(i32_ty, run_main_params.as_mut_ptr(), 1, 0);
        let run_main_fn = LLVMAddFunction(llvm_mod, c"olang_rt_run_main".as_ptr(), run_main_ty);

        let mut unit_init_params = [ptr_ty];
        let unit_init_ty = LLVMFunctionType(i64_ty, unit_init_params.as_mut_ptr(), 1, 0);
        let entry_fn = LLVMAddFunction(llvm_mod, c"olang_program_entry".as_ptr(), unit_init_ty);
        let entry_bb = LLVMAppendBasicBlockInContext(llvm_ctx, entry_fn, c"entry".as_ptr());

        let builder = OwnedLlvmBuilder(LLVMCreateBuilderInContext(llvm_ctx));
        LLVMPositionBuilderAtEnd(builder.0, entry_bb);

        if let Some(sm_cstr) = stackmap_sym {
            emit_startup_stackmap_registration(llvm_ctx, llvm_mod, builder.0, bin_fmt, sm_cstr);
        }

        let ds_param = LLVMGetParam(entry_fn, 0);
        for init_cstr in c_init_syms {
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
        if at_exit_policy == StdlibAtExitPolicy::FlushAtExit {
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

        let mut main_params = [i32_ty, ptr_ty];
        let main_ty = LLVMFunctionType(i32_ty, main_params.as_mut_ptr(), 2, 0);
        let main_fn = LLVMAddFunction(llvm_mod, c"main".as_ptr(), main_ty);
        let main_bb = LLVMAppendBasicBlockInContext(llvm_ctx, main_fn, c"entry".as_ptr());
        LLVMPositionBuilderAtEnd(builder.0, main_bb);

        let arg_count = LLVMGetParam(main_fn, 0);
        let arg_ptrs = LLVMGetParam(main_fn, 1);
        let mut argv_args = [arg_count, arg_ptrs];
        let _ = LLVMBuildCall2(
            builder.0,
            init_argv_ty,
            init_argv_fn,
            argv_args.as_mut_ptr(),
            2,
            c"".as_ptr(),
        );
        let mut run_args = [entry_fn];
        let exit_code = LLVMBuildCall2(
            builder.0,
            run_main_ty,
            run_main_fn,
            run_args.as_mut_ptr(),
            1,
            c"code".as_ptr(),
        );
        let _ = LLVMBuildRet(builder.0, exit_code);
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
        (LtoMode::Disabled | LtoMode::ThinLto, OptimizationLevel::O0) => c"default<O0>",
        (LtoMode::Disabled, OptimizationLevel::O1) => c"default<O1>",
        (LtoMode::Disabled, OptimizationLevel::O2) => c"default<O2>",
        (LtoMode::Disabled, OptimizationLevel::O3) => c"default<O3>",
        (LtoMode::ThinLto, OptimizationLevel::O1) => c"thinlto-pre-link<O1>",
        (LtoMode::ThinLto, OptimizationLevel::O2) => c"thinlto-pre-link<O2>",
        (LtoMode::ThinLto, OptimizationLevel::O3) => c"thinlto-pre-link<O3>",
    }
}

/// Runs a single NUL-terminated LLVM 23 `PassBuilder` pipeline over `llvm_mod`.
///
/// # Arguments
/// * `llvm_mod` - Target `LLVMModuleRef`.
/// * `passes` - Static NUL-terminated pass pipeline string.
/// * `tm` - Target `LLVMTargetMachineRef`.
/// * `pb_opts` - Configured `LLVMPassBuilderOptionsRef`.
/// * `triple` - Validated [`TargetTriple`] for diagnostics.
/// * `artifact` - Source unit filename for diagnostics.
///
/// # Errors
/// Returns [`OlangError::LlvmCodegen`] if `LLVMRunPasses` returns a non-null `LLVMErrorRef`.
fn run_single_pass_pipeline(
    llvm_mod: LLVMModuleRef,
    passes: &CStr,
    tm: ffi::LLVMTargetMachineRef,
    pb_opts: ffi::LLVMPassBuilderOptionsRef,
    triple: &TargetTriple,
    artifact: &str,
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
                target_triple: triple.as_str().to_owned(),
                artifact: artifact.to_owned(),
                reason,
            });
        }
    }
    Ok(())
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

/// Normalizes Darwin kernel triples (`*-apple-darwin*`) to Apple `ld`-compatible `*-apple-macosx*`
/// triples before writing Mach-O `ThinLTO` bitcode wrappers.
///
/// # Arguments
/// * `raw_triple` - Target triple string (e.g. `"arm64-apple-darwin27.2.0"` or `"aarch64-apple-darwin"`).
///
/// # Returns
/// Normalized triple string accepted by both LLVM `libLTO` and Apple `ld`.
#[must_use]
pub fn normalize_bitcode_triple(raw_triple: &str) -> String {
    if let Some((arch_vendor, darwin_ver)) = raw_triple.split_once("-apple-darwin") {
        let ver = if darwin_ver.is_empty() {
            "14.0.0"
        } else {
            darwin_ver
        };
        format!("{arch_vendor}-apple-macosx{ver}")
    } else {
        raw_triple.to_owned()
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

/// Marks `internal` and `private` constant globals with `LLVMGlobalUnnamedAddr` (`unnamed_addr`)
/// so identical literals merge and Mach-O `-dead_strip` / ELF `--gc-sections` prune dead constants.
///
/// # Arguments
/// * `llvm_mod` - Target `LLVMModuleRef`.
fn apply_unnamed_addr_to_local_constants(llvm_mod: LLVMModuleRef) {
    // SAFETY: Iterates `llvm_mod`'s global variable list from `LLVMGetFirstGlobal` until null.
    unsafe {
        let mut gv = LLVMGetFirstGlobal(llvm_mod);
        while !gv.is_null() {
            let linkage = ffi::LLVMGetLinkage(gv);
            if LOCAL_CONSTANT_LINKAGES.contains(&linkage) && LLVMIsGlobalConstant(gv) != 0 {
                ffi::LLVMSetUnnamedAddress(gv, ffi::LLVM_GLOBAL_UNNAMED_ADDR);
            }
            gv = LLVMGetNextGlobal(gv);
        }
    }
}

/// Validates and configures a newly translated `(llvm_ctx, llvm_mod)` pair with target layout,
/// frame pointers, `cold` slow-path attributes, `unnamed_addr` constants, GC leaf tags, and DWARF.
///
/// # Arguments
/// * `llvm_ctx` - Newly created `LLVMContextRef` owning `llvm_mod`.
/// * `llvm_mod` - Result of `mlirTranslateModuleToLLVMIR` (may be null on translation failure).
/// * `triple_cstr` - Validated NUL-terminated target triple string.
/// * `dl_cstr` - Cached NUL-terminated LLVM ABI data-layout string.
/// * `request` - Codegen configuration for frame pointers, GC mode, and DWARF debug info.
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

    configure_module_target_and_source(
        owned.module,
        triple_cstr,
        dl_cstr,
        request.source_unit.source_filename.as_str(),
    );
    apply_frame_pointer_attributes(owned.module, request.frame_pointer);
    apply_slow_path_cold_attributes(owned.context, owned.module);
    apply_unnamed_addr_to_local_constants(owned.module);
    if request.gc_mode == GcRootLoweringMode::StatepointStackmaps {
        mark_musttail_calls_gc_leaf(owned.context, owned.module);
    }
    if request.debug_info == DebugInfoMode::DwarfLineTables {
        attach_dwarf_line_tables(owned.context, owned.module, request);
    }

    Ok(LlvmIrModule(LlvmIrModuleInner::Native(owned)))
}

/// Marks `musttail` call sites with `"gc-leaf-function"` so `RewriteStatepointsForGC` preserves
/// constant-space mutual tail calls (the caller frame is already retired at a `musttail` jump).
///
/// # Arguments
/// * `llvm_ctx` - Owning `LLVMContextRef`.
/// * `llvm_mod` - Target `LLVMModuleRef`.
fn mark_musttail_calls_gc_leaf(llvm_ctx: LLVMContextRef, llvm_mod: LLVMModuleRef) {
    let key = "gc-leaf-function";
    // SAFETY: `llvm_ctx` and `llvm_mod` are valid live LLVM 23 handles; walks every instruction
    // of every defined function and attaches `"gc-leaf-function"` only on `musttail` `CallInst`s.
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
                let mut bb = LLVMGetFirstBasicBlock(func);
                while !bb.is_null() {
                    let mut inst = LLVMGetFirstInstruction(bb);
                    while !inst.is_null() {
                        let call = ffi::LLVMIsACallInst(inst);
                        if !call.is_null()
                            && ffi::LLVMGetTailCallKind(call) == ffi::LLVM_TAIL_CALL_KIND_MUSTTAIL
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

/// Synthesizes DWARF v4 OCaml compile-unit, file, subprogram, and instruction line-table metadata.
///
/// # Arguments
/// * `llvm_ctx` - Owning `LLVMContextRef`.
/// * `llvm_mod` - Target `LLVMModuleRef`.
/// * `request` - [`CodegenRequest`] carrying source unit file, directory, line, and opt-level metadata.
fn attach_dwarf_line_tables(
    llvm_ctx: LLVMContextRef,
    llvm_mod: LLVMModuleRef,
    request: &CodegenRequest,
) {
    add_dwarf_module_flags(llvm_ctx, llvm_mod);
    let producer = concat!("olang ", env!("CARGO_PKG_VERSION"), " (LLVM 23)");
    let file_str = request.source_unit.source_filename.as_str();
    let dir_str = request.source_unit.source_directory.to_string_lossy();
    let base_line: c_uint =
        u32::try_from(request.source_unit.default_line.get()).unwrap_or(u32::MAX);
    let is_optimized: LLVMBool = i32::from(request.opt_level != OptimizationLevel::O0);

    // SAFETY: `llvm_ctx` and `llvm_mod` are valid live LLVM 23 handles. Every instruction inside
    // each defined function receives a `DILocation` scoped to that function's `DISubprogram`,
    // satisfying LLVM's inlinable-call debug-location invariant. `OwnedDIBuilder` finalizes on drop.
    unsafe {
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
            ffi::LLVM_DWARF_EMISSION_LINE_TABLES_ONLY,
            0,
            0,
            1,
            std::ptr::null(),
            0,
            std::ptr::null(),
            0,
        );
        let subr_ty =
            ffi::LLVMDIBuilderCreateSubroutineType(dib.0, di_file, std::ptr::null_mut(), 0, 0);

        let mut func = LLVMGetFirstFunction(llvm_mod);
        let mut fn_line = base_line;
        while !func.is_null() {
            if LLVMIsDeclaration(func) == 0 {
                let mut name_len: usize = 0;
                let name_ptr = LLVMGetValueName2(func, std::ptr::from_mut(&mut name_len));
                let sp = ffi::LLVMDIBuilderCreateFunction(
                    dib.0,
                    di_file,
                    name_ptr,
                    name_len,
                    name_ptr,
                    name_len,
                    di_file,
                    fn_line,
                    subr_ty,
                    0,
                    1,
                    fn_line,
                    0,
                    is_optimized,
                );
                ffi::LLVMSetSubprogram(func, sp);

                let mut inst_line = fn_line;
                let mut bb = LLVMGetFirstBasicBlock(func);
                while !bb.is_null() {
                    let mut inst = LLVMGetFirstInstruction(bb);
                    while !inst.is_null() {
                        let loc = ffi::LLVMDIBuilderCreateDebugLocation(
                            llvm_ctx,
                            inst_line,
                            1,
                            sp,
                            std::ptr::null_mut(),
                        );
                        ffi::LLVMInstructionSetDebugLoc(inst, loc);
                        inst_line = inst_line.saturating_add(1);
                        inst = LLVMGetNextInstruction(inst);
                    }
                    bb = LLVMGetNextBasicBlock(bb);
                }
                fn_line = inst_line.saturating_add(1);
            }
            func = LLVMGetNextFunction(func);
        }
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

        let (llvm_ctx, llvm_mod) = {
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

            // SAFETY: `LLVMContextCreate` allocates a fresh owned LLVM context, and
            // `mlirTranslateModuleToLLVMIR` translates `mlir_mod.0` into an `LLVMModuleRef` in `ctx`.
            unsafe {
                let ctx = LLVMContextCreate();
                let op = mlirModuleGetOperation(mlir_mod.0);
                let module = mlirTranslateModuleToLLVMIR(op, ctx);
                (ctx, module)
            }
        };

        finalize_translated_llvm_module(llvm_ctx, llvm_mod, &c_triple, &dl_cstr, request)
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

        self.run_llvm_passes_raw(
            native.module,
            &request.target_triple,
            request.opt_level,
            request.gc_mode,
            request.lto_mode,
            artifact,
        )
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
                let raw_bytes = self.emit_target_buffer_raw(
                    native.module,
                    &request.target_triple,
                    request.opt_level,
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
                    && StartupBinaryFormat::from_triple(triple_str) == StartupBinaryFormat::MachO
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
                let obj_bytes = match request.lto_mode {
                    LtoMode::Disabled => self.emit_target_buffer_raw(
                        native.module,
                        &request.target_triple,
                        request.opt_level,
                        artifact,
                        ffi::LLVM_OBJECT_FILE,
                    )?,
                    LtoMode::ThinLto => self.emit_bitcode_buffer_raw(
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
        // SAFETY: `LLVMContextCreate` allocates a fresh owned LLVM context, and
        // `mlirTranslateModuleToLLVMIR` translates `raw_module` without taking ownership of `raw_module`.
        let (llvm_ctx, llvm_mod) = unsafe {
            let ctx = LLVMContextCreate();
            let op = mlirModuleGetOperation(raw_module);
            let module = mlirTranslateModuleToLLVMIR(op, ctx);
            (ctx, module)
        };
        let mut ir_module =
            finalize_translated_llvm_module(llvm_ctx, llvm_mod, &c_triple, &dl_cstr, req)?;
        self.run_llvm_passes(&mut ir_module, req)?;
        self.emit_machine_artifact(&ir_module, req)
    }

    fn emit_startup_entry_object(&self, spec: &StartupEntrySpec) -> OlangResult<CodegenOutput> {
        let owned = self.build_startup_llvm_module(spec)?;
        match spec.lto_mode {
            LtoMode::Disabled => self
                .emit_target_buffer_raw(
                    owned.module,
                    &spec.target_triple,
                    OptimizationLevel::O1,
                    STARTUP_ARTIFACT_NAME,
                    ffi::LLVM_OBJECT_FILE,
                )
                .map(CodegenOutput::NativeObject),
            LtoMode::ThinLto => {
                self.run_llvm_passes_raw(
                    owned.module,
                    &spec.target_triple,
                    OptimizationLevel::O1,
                    GcRootLoweringMode::ShadowStackFallback,
                    LtoMode::ThinLto,
                    STARTUP_ARTIFACT_NAME,
                )?;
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
