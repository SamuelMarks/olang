// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Production [`Llvm23TargetBackend`] implementing [`LlvmTargetPort`] over LLVM/MLIR 23 C APIs.
//!
//! Translates verified MLIR `llvm` (and `func`/`cf`/`arith` + `llvm`) dialect modules via
//! `mlirTranslateModuleToLLVMIR`, configures target data layouts and PIC relocation, attaches
//! `"frame-pointer"` function attributes (`"all"` / `"non-leaf"`), synthesizes OCaml DWARF v4
//! debug line tables (`-g`), executes LLVM 23 new `PassManager` pipelines (`LLVMRunPasses`), and
//! emits `.ll`, `.s`, and `.o` (Mach-O, ELF, COFF) machine artifacts.

/// Per-unit `@olang_backtrace_sites_<unit>` tables and DWARF v4 / CodeView `DIBuilder` debug line & variable emission.
mod dwarf_and_backtrace;
/// LLVM 23 PassBuilder pipelines, PGO, `addrspace(1)` statepoint shields, COFF `uwtable`/comdats, and `tailcc`.
mod statepoints_and_opt;
/// Target CPU/feature sanitization, CodeView path normalization, `Llvm23TargetBackend`, and triple helpers.
mod target_config;
/// Native C `main` and WebAssembly command/reactor/fiber-bridge startup LLVM IR synthesis.
mod wasm_and_coff_ir;

use crate::port::CodegenArtifactKind;
use crate::port::CodegenOutput;
use crate::port::CodegenRequest;
use crate::port::GcRootLoweringMode;
use crate::port::LlvmIrModule;
use crate::port::LlvmIrModuleInner;
use crate::port::LlvmTargetPort;
use crate::port::LtoMode;
use crate::port::MlirDialectPurity;
use crate::port::StartupEntrySpec;
use mlir_sys::LLVMBuilderRef;
use mlir_sys::LLVMContextCreate;
use mlir_sys::LLVMContextDispose;
use mlir_sys::LLVMContextRef;
use mlir_sys::LLVMDIBuilderRef;
use mlir_sys::LLVMDisposeBuilder;
use mlir_sys::LLVMDisposeModule;
use mlir_sys::LLVMModuleRef;
use mlir_sys::LLVMPrintModuleToString;
use mlir_sys::MlirContext;
use mlir_sys::MlirModule;
use mlir_sys::MlirPassManager;
use mlir_sys::MlirStringRef;
use mlir_sys::mlirContextAppendDialectRegistry;
use mlir_sys::mlirContextCreate;
use mlir_sys::mlirContextDestroy;
use mlir_sys::mlirDialectHandleInsertDialect;
use mlir_sys::mlirDialectHandleLoadDialect;
use mlir_sys::mlirDialectRegistryCreate;
use mlir_sys::mlirDialectRegistryDestroy;
use mlir_sys::mlirGetDialectHandle__arith__;
use mlir_sys::mlirGetDialectHandle__cf__;
use mlir_sys::mlirGetDialectHandle__func__;
use mlir_sys::mlirGetDialectHandle__llvm__;
use mlir_sys::mlirModuleCreateParse;
use mlir_sys::mlirModuleDestroy;
use mlir_sys::mlirModuleGetContext;
use mlir_sys::mlirModuleGetOperation;
use mlir_sys::mlirPassManagerDestroy;
use mlir_sys::mlirRegisterAllLLVMTranslations;
use mlir_sys::mlirTranslateModuleToLLVMIR;
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_mlir::VerifiedMlirText;
use olang_ports::fs::FsPort;
use olang_types::compiler::ObjectContainerFormat;
use olang_types::compiler::OptimizationLevel;
use olang_types::compiler::PgoMode;
use olang_types::compiler::TargetArchFamily;
use olang_types::compiler::TargetCpuPolicy;
use olang_types::compiler::TargetTriple;
use std::ffi::c_char;
use std::ffi::c_uint;
use std::mem::ManuallyDrop;
use std::path::Path;
use std::sync::Mutex;
use std::sync::Once;

use self::statepoints_and_opt::{
    extract_mlir_module_debug_locs, finalize_translated_llvm_module,
    module_contains_gc_statepoints, run_mlir_to_llvm_dialect_passes, take_llvm_c_message,
};
use self::target_config::{CodegenPassSpec, TargetMachineSpec};
pub use self::target_config::{
    Llvm23TargetBackend, normalize_bitcode_triple, normalize_codeview_source_path,
    normalize_llvm_target_triple, resolve_cpu_and_features_strings,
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

        /// Returns the pointee value `LLVMTypeRef` of a global object (`Function` or `GlobalVariable`).
        pub(super) fn LLVMGlobalGetValueType(Global: LLVMValueRef) -> mlir_sys::LLVMTypeRef;

        /// Returns the 64-bit element count of an `LLVMArrayTypeKind` `LLVMTypeRef`.
        pub(super) fn LLVMGetArrayLength2(ArrayTy: mlir_sys::LLVMTypeRef) -> u64;

        /// Returns the initializer constant of `GlobalVar`, or `NULL` if uninitialized.
        pub(super) fn LLVMGetInitializer(GlobalVar: LLVMValueRef) -> LLVMValueRef;

        /// Extracts constant element `Idx` from an aggregate constant (`ConstantArray` / `ConstantDataArray`).
        pub(super) fn LLVMGetAggregateElement(C: LLVMValueRef, Idx: c_uint) -> LLVMValueRef;

        /// Downcasts `Val` to a `ConstantInt` (`NULL` if `Val` is not a `ConstantInt`).
        pub(super) fn LLVMIsAConstantInt(Val: LLVMValueRef) -> LLVMValueRef;

        /// Returns the zero-extended 64-bit integer value of `ConstantVal`.
        pub(super) fn LLVMConstIntGetZExtValue(ConstantVal: LLVMValueRef) -> u64;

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

pub use olang_error::BackendFault;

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
