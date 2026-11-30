// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Production [`Llvm23TargetBackend`] implementing [`LlvmTargetPort`] over LLVM/MLIR 23 C APIs.
//!
//! Translates verified MLIR `llvm` (and `func`/`cf`/`arith` + `llvm`) dialect modules via
//! `mlirTranslateModuleToLLVMIR`, configures target data layouts and PIC relocation, attaches
//! `"frame-pointer"` function attributes (`"all"` / `"non-leaf"`), synthesizes OCaml DWARF v4
//! debug line tables (`-g`), executes LLVM 23 new `PassManager` pipelines (`LLVMRunPasses`), and
//! emits `.ll`, `.s`, and `.o` (Mach-O, ELF, COFF) machine artifacts.

use std::ffi::{CStr, CString, c_char, c_uint};
use std::sync::Once;

use mlir_sys::{
    LLVMBool, LLVMConstInt, LLVMContextCreate, LLVMContextDispose, LLVMContextRef,
    LLVMDIBuilderRef, LLVMDisposeMemoryBuffer, LLVMDisposeMessage, LLVMDisposeModule,
    LLVMGetBufferSize, LLVMGetBufferStart, LLVMGetFirstBasicBlock, LLVMGetFirstFunction,
    LLVMGetFirstInstruction, LLVMGetNextBasicBlock, LLVMGetNextFunction, LLVMGetNextInstruction,
    LLVMGetValueName2, LLVMInt32TypeInContext, LLVMIsDeclaration, LLVMMemoryBufferRef,
    LLVMModuleFlagBehavior_LLVMModuleFlagBehaviorWarning, LLVMModuleRef, LLVMPrintModuleToString,
    LLVMSetDataLayout, LLVMSetSourceFileName, LLVMSetTarget, LLVMValueAsMetadata, MlirContext,
    MlirDialectRegistry, MlirLogicalResult, MlirModule, MlirPassManager, MlirStringRef,
    mlirContextAppendDialectRegistry, mlirContextCreate, mlirContextDestroy,
    mlirContextLoadAllAvailableDialects, mlirCreateConversionArithToLLVMConversionPass,
    mlirCreateConversionConvertControlFlowToLLVMPass, mlirCreateConversionConvertFuncToLLVMPass,
    mlirCreateConversionReconcileUnrealizedCastsPass, mlirDialectRegistryCreate,
    mlirDialectRegistryDestroy, mlirModuleCreateParse, mlirModuleDestroy, mlirModuleGetOperation,
    mlirPassManagerAddOwnedPass, mlirPassManagerCreate, mlirPassManagerDestroy,
    mlirPassManagerRunOnOp, mlirRegisterAllDialects, mlirRegisterAllLLVMTranslations,
    mlirTranslateModuleToLLVMIR,
};
use olang_error::{OlangError, OlangResult};
use olang_mlir::VerifiedMlirText;
use olang_types::compiler::{OptimizationLevel, TargetTriple};

use crate::port::{
    CodegenArtifactKind, CodegenOutput, CodegenRequest, DebugInfoMode, FramePointerMode,
    LlvmIrModule, LlvmIrModuleInner, LlvmTargetPort,
};

/// LLVM 23 target, pass-builder, error, and DWARF C-API declarations not re-exported by `mlir-sys`.
mod ffi {
    use std::ffi::{c_char, c_uint};

    use mlir_sys::{
        LLVMBool, LLVMContextRef, LLVMDIBuilderRef, LLVMMemoryBufferRef, LLVMMetadataRef,
        LLVMModuleRef, LLVMValueRef,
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

        /// Allocates default options for the LLVM 23 new `PassManager` (`LLVMRunPasses`).
        pub(super) fn LLVMCreatePassBuilderOptions() -> LLVMPassBuilderOptionsRef;

        /// Disposes `LLVMPassBuilderOptionsRef` allocated by [`LLVMCreatePassBuilderOptions`].
        pub(super) fn LLVMDisposePassBuilderOptions(Options: LLVMPassBuilderOptionsRef);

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

/// RAII guard owning an `MlirDialectRegistry` and `MlirContext` configured for LLVM IR translation.
struct OwnedMlirTranslationContext {
    /// Registered MLIR dialect registry.
    registry: MlirDialectRegistry,
    /// Owning MLIR context with all dialects and LLVM translations loaded.
    context: MlirContext,
}

impl OwnedMlirTranslationContext {
    /// Allocates a fresh MLIR context with upstream dialects and LLVM IR translations registered.
    ///
    /// # Returns
    /// Initialized [`OwnedMlirTranslationContext`].
    fn new() -> Self {
        // SAFETY: Standard MLIR C-API lifecycle creating an isolated context and dialect registry,
        // registering upstream dialects and LLVM translation interfaces on that context.
        unsafe {
            let registry = mlirDialectRegistryCreate();
            mlirRegisterAllDialects(registry);
            let context = mlirContextCreate();
            mlirContextAppendDialectRegistry(context, registry);
            mlirContextLoadAllAvailableDialects(context);
            mlirRegisterAllLLVMTranslations(context);
            Self { registry, context }
        }
    }
}

impl Drop for OwnedMlirTranslationContext {
    fn drop(&mut self) {
        // SAFETY: `context` and `registry` are uniquely owned C-API handles created in `Self::new`.
        unsafe {
            mlirContextDestroy(self.context);
            mlirDialectRegistryDestroy(self.registry);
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

/// Production [`LlvmTargetPort`] adapter backed by LLVM 23 and MLIR 23 C APIs.
#[derive(Clone, Copy, Debug, Default)]
pub struct Llvm23TargetBackend {
    /// Active low-level C-API fault mode (`BackendFault::None` in production).
    fault: BackendFault,
}

impl Llvm23TargetBackend {
    /// Initializes LLVM 23 target registries (once per process) and returns a ready [`Llvm23TargetBackend`].
    ///
    /// # Returns
    /// Configured [`Llvm23TargetBackend`].
    #[must_use]
    pub fn new() -> Self {
        initialize_llvm_23_targets();
        Self {
            fault: BackendFault::None,
        }
    }

    /// Configures deterministic [`BackendFault`] injection for defensive C-API branch coverage tests.
    ///
    /// # Arguments
    /// * `fault` - [`BackendFault`] mode to activate on this backend value.
    pub const fn set_fault(&mut self, fault: BackendFault) {
        self.fault = fault;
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

    /// Emits raw bytes from `LLVMTargetMachineEmitToMemoryBuffer` for assembly or object output.
    ///
    /// # Arguments
    /// * `llvm_mod` - Validated `LLVMModuleRef` to emit.
    /// * `request` - Codegen configuration specifying target triple and optimization level.
    /// * `file_type` - `LLVM_ASSEMBLY_FILE` or `LLVM_OBJECT_FILE`.
    ///
    /// # Returns
    /// Owned byte vector copied from the emitted `LLVMMemoryBufferRef`.
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmCodegen`] if target machine creation or buffer emission fails.
    fn emit_target_buffer(
        &self,
        llvm_mod: LLVMModuleRef,
        request: &CodegenRequest,
        file_type: c_uint,
    ) -> OlangResult<Vec<u8>> {
        let artifact = request.source_unit.source_filename.as_str();
        let (tm, _triple_cstr) =
            self.create_target_machine(&request.target_triple, request.opt_level, artifact)?;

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
                target_triple: request.target_triple.as_str().to_owned(),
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

/// Maps [`OptimizationLevel`] to its static NUL-terminated LLVM 23 `PassBuilder` pipeline string.
///
/// # Arguments
/// * `opt_level` - Compiler [`OptimizationLevel`].
///
/// # Returns
/// Static `&'static CStr` (`c"default<O0>"`..`c"default<O3>"`).
const fn pass_pipeline_cstr(opt_level: OptimizationLevel) -> &'static CStr {
    match opt_level {
        OptimizationLevel::O0 => c"default<O0>",
        OptimizationLevel::O1 => c"default<O1>",
        OptimizationLevel::O2 => c"default<O2>",
        OptimizationLevel::O3 => c"default<O3>",
    }
}

/// Maps [`FramePointerMode`] to its static NUL-terminated `"frame-pointer"` attribute value.
///
/// # Arguments
/// * `mode` - Selected [`FramePointerMode`].
///
/// # Returns
/// `c"all"` or `c"non-leaf"`.
const fn frame_pointer_attr_cstr(mode: FramePointerMode) -> &'static CStr {
    match mode {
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

/// Applies target triple, `TargetMachine` ABI data layout, and source file metadata to `llvm_mod`.
///
/// # Arguments
/// * `llvm_mod` - Target `LLVMModuleRef`.
/// * `tm` - Configured [`OwnedTargetMachine`].
/// * `triple_cstr` - Validated NUL-terminated target triple string.
/// * `source_filename` - Source filename string slice.
fn configure_module_target_and_source(
    llvm_mod: LLVMModuleRef,
    tm: &OwnedTargetMachine,
    triple_cstr: &CStr,
    source_filename: &str,
) {
    let src_bytes = source_filename.as_bytes();
    // SAFETY: `llvm_mod` and `tm.0` are valid non-null LLVM handles; `dl_str` and `td` are
    // disposed immediately after copying the layout into `llvm_mod`.
    unsafe {
        LLVMSetTarget(llvm_mod, triple_cstr.as_ptr());
        let td = ffi::LLVMCreateTargetDataLayout(tm.0);
        let dl_str = ffi::LLVMCopyStringRepOfTargetData(td);
        LLVMSetDataLayout(llvm_mod, dl_str);
        LLVMDisposeMessage(dl_str);
        ffi::LLVMDisposeTargetData(td);
        LLVMSetSourceFileName(
            llvm_mod,
            src_bytes.as_ptr().cast::<c_char>(),
            src_bytes.len(),
        );
    }
}

/// Attaches `"frame-pointer"="all"` or `"frame-pointer"="non-leaf"` to every defined function in `llvm_mod`.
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
        initialize_llvm_23_targets();
        let raw_triple = if self.fault == BackendFault::EmptyHostTriple {
            String::new()
        } else {
            // SAFETY: `LLVMGetDefaultTargetTriple` allocates a fresh NUL-terminated C string owned
            // by the caller and freed inside `take_llvm_c_message` via `LLVMDisposeMessage`.
            unsafe { take_llvm_c_message(ffi::LLVMGetDefaultTargetTriple(), "") }
        };
        TargetTriple::new(raw_triple)
    }

    fn translate_mlir_to_llvm(
        &self,
        mlir: &VerifiedMlirText,
        request: &CodegenRequest,
    ) -> OlangResult<LlvmIrModule> {
        initialize_llvm_23_targets();
        let artifact = request.source_unit.source_filename.as_str();
        let triple_str = request.target_triple.as_str();
        let (tm, c_triple) =
            self.create_target_machine(&request.target_triple, request.opt_level, artifact)?;

        let mlir_env = OwnedMlirTranslationContext::new();
        let mlir_bytes = mlir.as_str().as_bytes();
        let str_ref = MlirStringRef {
            data: mlir_bytes.as_ptr().cast::<c_char>(),
            length: mlir_bytes.len(),
        };

        // SAFETY: `mlir_env.context` is live and `str_ref` borrows `mlir` for the duration of parsing.
        let raw_mlir_mod = unsafe { mlirModuleCreateParse(mlir_env.context, str_ref) };
        if raw_mlir_mod.ptr.is_null() {
            return Err(OlangError::LlvmCodegen {
                target_triple: triple_str.to_owned(),
                artifact: artifact.to_owned(),
                reason: String::from("failed to parse MLIR module prior to LLVM translation"),
            });
        }
        let mlir_mod = OwnedMlirModule(raw_mlir_mod);

        let conv_res = run_mlir_to_llvm_dialect_passes(mlir_env.context, mlir_mod.0, self.fault);
        if conv_res.value == 0 {
            return Err(OlangError::LlvmCodegen {
                target_triple: triple_str.to_owned(),
                artifact: artifact.to_owned(),
                reason: String::from("MLIR func/cf/arith-to-llvm conversion pipeline failed"),
            });
        }

        // SAFETY: `LLVMContextCreate` allocates a fresh owned LLVM context, and
        // `mlirTranslateModuleToLLVMIR` translates `mlir_mod.0` into an `LLVMModuleRef` in `llvm_ctx`
        // (or returns null on untranslatable dialect operations).
        let (llvm_ctx, llvm_mod) = unsafe {
            let ctx = LLVMContextCreate();
            let op = mlirModuleGetOperation(mlir_mod.0);
            let module = mlirTranslateModuleToLLVMIR(op, ctx);
            (ctx, module)
        };

        if llvm_mod.is_null() {
            // SAFETY: `llvm_mod` failed to materialize, so `llvm_ctx` has no live modules and must be disposed.
            unsafe {
                LLVMContextDispose(llvm_ctx);
            }
            return Err(OlangError::LlvmCodegen {
                target_triple: triple_str.to_owned(),
                artifact: artifact.to_owned(),
                reason: String::from("mlirTranslateModuleToLLVMIR failed on non-LLVM dialect IR"),
            });
        }

        let owned = OwnedLlvmModule {
            context: llvm_ctx,
            module: llvm_mod,
        };

        configure_module_target_and_source(
            owned.module,
            &tm,
            &c_triple,
            request.source_unit.source_filename.as_str(),
        );
        apply_frame_pointer_attributes(owned.module, request.frame_pointer);
        if request.debug_info == DebugInfoMode::DwarfLineTables {
            attach_dwarf_line_tables(owned.context, owned.module, request);
        }

        Ok(LlvmIrModule(LlvmIrModuleInner::Native(owned)))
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

        let (tm, _triple_cstr) =
            self.create_target_machine(&request.target_triple, request.opt_level, artifact)?;
        let passes = if self.fault == BackendFault::InvalidPassPipeline {
            c"not-a-valid-llvm-23-pass"
        } else {
            pass_pipeline_cstr(request.opt_level)
        };

        // SAFETY: `native.module` and `tm.0` are valid non-null LLVM 23 handles; `pb_opts` is RAII
        // disposed; non-null `LLVMErrorRef` is consumed by `LLVMGetErrorMessage` + `LLVMDisposeErrorMessage`.
        unsafe {
            let pb_opts = OwnedPassBuilderOptions(ffi::LLVMCreatePassBuilderOptions());
            let err_ref = ffi::LLVMRunPasses(native.module, passes.as_ptr(), tm.0, pb_opts.0);
            if !err_ref.is_null() {
                let err_ptr = ffi::LLVMGetErrorMessage(err_ref);
                let reason = CStr::from_ptr(err_ptr).to_string_lossy().into_owned();
                ffi::LLVMDisposeErrorMessage(err_ptr);
                return Err(OlangError::LlvmCodegen {
                    target_triple: triple_str.to_owned(),
                    artifact: artifact.to_owned(),
                    reason,
                });
            }
        }
        Ok(())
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
                let raw_bytes =
                    self.emit_target_buffer(native.module, request, ffi::LLVM_ASSEMBLY_FILE)?;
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
                let obj_bytes =
                    self.emit_target_buffer(native.module, request, ffi::LLVM_OBJECT_FILE)?;
                Ok(CodegenOutput::NativeObject(obj_bytes))
            }
        }
    }
}
