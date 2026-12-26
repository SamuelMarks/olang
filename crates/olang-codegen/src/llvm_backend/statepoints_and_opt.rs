// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! LLVM 23 PassBuilder pipelines, PGO, `addrspace(1)` statepoint shields, COFF `uwtable`/comdats, and `tailcc`.

use super::dwarf_and_backtrace::{
    attach_codeview_debug_tables, attach_dwarf_line_tables, emit_unit_backtrace_sites_table,
    strip_all_debug_var_attributes,
};
use super::target_config::{
    CodegenPassSpec, NativeArchKind, apply_slow_path_cold_attributes,
    apply_unnamed_addr_to_local_constants, classify_other_native_arch,
    configure_module_target_and_source,
};
use super::{
    BackendFault, ODR_ANY_COMDAT_LINKAGES, OwnedLlvmModule, OwnedMlirPassManager, PGO_CLI_LOCK, ffi,
};
use crate::port::CodegenRequest;
use crate::port::DebugInfoMode;
use crate::port::FramePointerMode;
use crate::port::GcRootLoweringMode;
use crate::port::LlvmIrModule;
use crate::port::LlvmIrModuleInner;
use crate::port::LtoMode;
use crate::port::target_supports_llvm_statepoints;
use mlir_sys::LLVMAddAttributeAtIndex;
use mlir_sys::LLVMAddFunction;
use mlir_sys::LLVMBuildCall2;
use mlir_sys::LLVMBuildExtractElement;
use mlir_sys::LLVMBuildInsertElement;
use mlir_sys::LLVMBuildIntToPtr;
use mlir_sys::LLVMConstArray2;
use mlir_sys::LLVMConstInt;
use mlir_sys::LLVMContextDispose;
use mlir_sys::LLVMContextRef;
use mlir_sys::LLVMCreateBuilderInContext;
use mlir_sys::LLVMCreateEnumAttribute;
use mlir_sys::LLVMDeleteFunction;
use mlir_sys::LLVMDisposeBuilder;
use mlir_sys::LLVMDisposeMessage;
use mlir_sys::LLVMFunctionType;
use mlir_sys::LLVMGetCalledValue;
use mlir_sys::LLVMGetElementType;
use mlir_sys::LLVMGetEnumAttributeKindForName;
use mlir_sys::LLVMGetFirstBasicBlock;
use mlir_sys::LLVMGetFirstFunction;
use mlir_sys::LLVMGetFirstGlobal;
use mlir_sys::LLVMGetFirstInstruction;
use mlir_sys::LLVMGetModuleContext;
use mlir_sys::LLVMGetNamedFunction;
use mlir_sys::LLVMGetNextBasicBlock;
use mlir_sys::LLVMGetNextFunction;
use mlir_sys::LLVMGetNextGlobal;
use mlir_sys::LLVMGetNextInstruction;
use mlir_sys::LLVMGetNumOperands;
use mlir_sys::LLVMGetOperand;
use mlir_sys::LLVMGetPoison;
use mlir_sys::LLVMGetSection;
use mlir_sys::LLVMGetTypeKind;
use mlir_sys::LLVMGetValueName2;
use mlir_sys::LLVMGetVectorSize;
use mlir_sys::LLVMInstructionEraseFromParent;
use mlir_sys::LLVMInt32TypeInContext;
use mlir_sys::LLVMInt64TypeInContext;
use mlir_sys::LLVMIsAAllocaInst;
use mlir_sys::LLVMIsACallInst;
use mlir_sys::LLVMIsAIntToPtrInst;
use mlir_sys::LLVMIsAReturnInst;
use mlir_sys::LLVMIsDeclaration;
use mlir_sys::LLVMIsGlobalConstant;
use mlir_sys::LLVMModuleRef;
use mlir_sys::LLVMPointerTypeInContext;
use mlir_sys::LLVMPositionBuilderBefore;
use mlir_sys::LLVMReplaceAllUsesWith;
use mlir_sys::LLVMSetInitializer;
use mlir_sys::LLVMTypeKind_LLVMArrayTypeKind;
use mlir_sys::LLVMTypeKind_LLVMVectorTypeKind;
use mlir_sys::LLVMTypeOf;
use mlir_sys::MlirBlock;
use mlir_sys::MlirContext;
use mlir_sys::MlirLocation;
use mlir_sys::MlirLogicalResult;
use mlir_sys::MlirModule;
use mlir_sys::MlirOperation;
use mlir_sys::MlirStringRef;
use mlir_sys::mlirBlockGetFirstOperation;
use mlir_sys::mlirBlockGetNextInRegion;
use mlir_sys::mlirCreateConversionArithToLLVMConversionPass;
use mlir_sys::mlirCreateConversionConvertControlFlowToLLVMPass;
use mlir_sys::mlirCreateConversionConvertFuncToLLVMPass;
use mlir_sys::mlirCreateConversionReconcileUnrealizedCastsPass;
use mlir_sys::mlirIdentifierStr;
use mlir_sys::mlirLocationCallSiteGetCallee;
use mlir_sys::mlirLocationCallSiteGetCaller;
use mlir_sys::mlirLocationFileLineColRangeGetFilename;
use mlir_sys::mlirLocationFileLineColRangeGetStartColumn;
use mlir_sys::mlirLocationFileLineColRangeGetStartLine;
use mlir_sys::mlirLocationIsACallSite;
use mlir_sys::mlirLocationIsAFileLineColRange;
use mlir_sys::mlirModuleGetBody;
use mlir_sys::mlirModuleGetOperation;
use mlir_sys::mlirOperationGetAttributeByName;
use mlir_sys::mlirOperationGetLocation;
use mlir_sys::mlirOperationGetName;
use mlir_sys::mlirOperationGetNextInBlock;
use mlir_sys::mlirOperationGetRegion;
use mlir_sys::mlirPassManagerAddOwnedPass;
use mlir_sys::mlirPassManagerCreate;
use mlir_sys::mlirPassManagerRunOnOp;
use mlir_sys::mlirRegionGetFirstBlock;
use mlir_sys::mlirStringAttrGetValue;
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_types::compiler::ObjectContainerFormat;
use olang_types::compiler::OptimizationLevel;
use olang_types::compiler::TargetArchFamily;
use std::collections::HashMap;
use std::ffi::CStr;
use std::ffi::CString;
use std::ffi::c_char;
use std::ffi::c_uint;
use std::path::Path;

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
pub(super) fn cstring_for_codegen(
    raw: &str,
    target_triple: &str,
    artifact: &str,
) -> OlangResult<CString> {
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
pub(super) fn take_llvm_c_message(msg_ptr: *mut c_char, fallback: &'static str) -> String {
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
pub(super) const fn codegen_opt_level(opt_level: OptimizationLevel) -> c_uint {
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
pub(super) const fn opt_pipeline_cstr(
    opt_level: OptimizationLevel,
    lto_mode: LtoMode,
) -> &'static CStr {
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
pub(super) fn run_pgo_instr_use_pass(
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
pub(super) fn run_single_pass_pipeline(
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
pub(super) const GC_I64_TO_PTR1_SHIELD_SYM: &CStr = c"__olang_gc_i64_to_ptr1";

/// Bitfield payload `Ref << (InaccessibleMem * 2)` (`1 << 2 = 4`) for LLVM 23's `memory` enum
/// attribute (`memory(inaccessiblemem: read)`), keeping `@__olang_gc_i64_to_ptr1` pure/dead-code-eliminable
/// and non-aliasing with heap memory while preventing `SinkPass` from sinking it past GC safepoint branches.
pub(super) const LLVM_MEMORY_INACCESSIBLEMEM_READ: u64 = 4;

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
pub(super) unsafe fn declare_gc_i64_to_ptr1_shield(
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
pub(super) fn shield_addrspace1_inttoptrs_before_opt(llvm_mod: LLVMModuleRef) {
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
pub(super) fn unshield_addrspace1_inttoptrs_for_statepoints(llvm_mod: LLVMModuleRef) {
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
pub(super) fn scalarize_vector_inttoptrs_for_statepoints(llvm_mod: LLVMModuleRef) {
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
pub(super) const fn frame_pointer_attr_cstr(mode: FramePointerMode) -> &'static CStr {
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
pub(super) fn run_mlir_to_llvm_dialect_passes(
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

/// Extracted MLIR `FileLineCol` / `CallSiteLoc` debug location chain for a single operation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ExtractedMlirLoc {
    /// Logical source filename (`!= "-"`).
    pub(super) file: String,
    /// 1-based source line number (`>= 1`).
    pub(super) line: c_uint,
    /// 1-based source column number (`>= 1`).
    pub(super) col: c_uint,
    /// Optional enclosing `InlinedAt` caller location chain.
    pub(super) inlined_at: Option<Box<Self>>,
}

impl ExtractedMlirLoc {
    /// Appends `caller` at the outermost tail of `self.inlined_at`.
    ///
    /// # Arguments
    /// * `caller` - Enclosing caller [`ExtractedMlirLoc`].
    ///
    /// # Returns
    /// Chained [`ExtractedMlirLoc`].
    pub(super) fn with_outer_caller(mut self, caller: Self) -> Self {
        self.inlined_at = Some(match self.inlined_at {
            Some(inner) => Box::new(inner.with_outer_caller(caller)),
            None => Box::new(caller),
        });
        self
    }
}

/// Extracted MLIR `FileLineCol` / `CallSiteLoc` debug location metadata for a single defined `llvm.func`.
pub(super) struct ExtractedFnDebugLocs {
    /// Explicit location from the `llvm.func` operation header, when present.
    pub(super) fn_loc: Option<ExtractedMlirLoc>,
    /// Per-basic-block instruction locations (excluding `llvm.mlir.*` constant ops).
    pub(super) block_inst_locs: Vec<Vec<Option<ExtractedMlirLoc>>>,
}

impl ExtractedFnDebugLocs {
    /// Returns the explicit 1-based function header line when present.
    ///
    /// # Returns
    /// `Some(line)` or `None`.
    pub(super) fn fn_line(&self) -> Option<c_uint> {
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
    pub(super) fn loc_at(&self, bb_idx: usize, non_phi_idx: usize) -> Option<&ExtractedMlirLoc> {
        self.block_inst_locs
            .get(bb_idx)
            .and_then(|blk| blk.get(non_phi_idx))
            .and_then(Option::as_ref)
    }

    /// Returns the first explicit 1-based instruction line anywhere in this function, if any.
    ///
    /// # Returns
    /// First `Some(line)` in `self.block_inst_locs`, or `None`.
    pub(super) fn first_inst_line(&self) -> Option<c_uint> {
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
pub(super) unsafe fn extract_explicit_mlir_loc(loc: MlirLocation) -> Option<ExtractedMlirLoc> {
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
pub(super) fn extract_mlir_module_debug_locs(
    mlir_mod: MlirModule,
) -> HashMap<String, ExtractedFnDebugLocs> {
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
pub(super) unsafe fn count_defined_fn_instructions(func: mlir_sys::LLVMValueRef) -> usize {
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
pub(super) fn finalize_translated_llvm_module(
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
    if dl_cstr.to_bytes().first() == Some(&b'E') {
        byte_swap_big_endian_static_string_globals(owned.context, owned.module);
    }
    apply_frame_pointer_attributes(
        owned.module,
        request
            .frame_pointer
            .clamp_for_target(&request.target_triple),
    );
    apply_slow_path_cold_attributes(owned.context, owned.module);
    apply_unnamed_addr_to_local_constants(owned.module, obj_fmt);
    let is_ppc64le = matches!(
        classify_other_native_arch(&request.target_triple),
        NativeArchKind::PowerPc64Le
    );
    if obj_fmt == ObjectContainerFormat::CoffPe {
        apply_coff_uwtable_attributes(owned.context, owned.module);
        if request.target_triple.arch_family() == TargetArchFamily::X86_64 {
            remap_tailcc_calling_conv(owned.module, ffi::LLVM_GHC_CALL_CONV);
        }
    } else if obj_fmt == ObjectContainerFormat::Wasm
        || request.target_triple.arch_family() == TargetArchFamily::Riscv64
        || is_ppc64le
    {
        remap_tailcc_calling_conv(owned.module, ffi::LLVM_C_CALL_CONV);
    }
    if is_ppc64le {
        downgrade_musttail_to_tail_calls(owned.module);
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
pub(super) fn apply_coff_uwtable_attributes(llvm_ctx: LLVMContextRef, llvm_mod: LLVMModuleRef) {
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

/// Downgrades `musttail` call sites to opportunistic `tail` calls on `PowerPC64` `ELFv2` PIC targets.
///
/// Under `PowerPC64` `ELFv2` PIC, indirect (`bctrl`) and external/PLT calls save and restore the
/// caller TOC pointer `r2` at `24(r1)` after the call returns and therefore cannot satisfy LLVM's
/// hard `musttail` contract.
///
/// # Arguments
/// * `llvm_mod` - Target `LLVMModuleRef`.
pub(super) fn downgrade_musttail_to_tail_calls(llvm_mod: LLVMModuleRef) {
    // SAFETY: `llvm_mod` is a valid live `LLVMModuleRef`; inspects every `CallInst` and replaces
    // `LLVM_TAIL_CALL_KIND_MUSTTAIL` with `LLVM_TAIL_CALL_KIND_TAIL` in place.
    unsafe {
        let mut func = LLVMGetFirstFunction(llvm_mod);
        while !func.is_null() {
            let mut bb = LLVMGetFirstBasicBlock(func);
            while !bb.is_null() {
                let mut inst = LLVMGetFirstInstruction(bb);
                while !inst.is_null() {
                    let call = ffi::LLVMIsACallInst(inst);
                    if !call.is_null()
                        && ffi::LLVMGetTailCallKind(call) == ffi::LLVM_TAIL_CALL_KIND_MUSTTAIL
                    {
                        ffi::LLVMSetTailCallKind(call, ffi::LLVM_TAIL_CALL_KIND_TAIL);
                    }
                    inst = LLVMGetNextInstruction(inst);
                }
                bb = LLVMGetNextBasicBlock(bb);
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
pub(super) fn remap_tailcc_calling_conv(llvm_mod: LLVMModuleRef, target_cc: c_uint) {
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
pub(super) unsafe fn attach_self_named_comdat(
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
pub(super) enum ExternalComdatPolicy {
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
pub(super) fn apply_object_comdats(llvm_mod: LLVMModuleRef, obj_fmt: ObjectContainerFormat) {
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
pub(super) unsafe fn function_has_no_entry_allocas(func: mlir_sys::LLVMValueRef) -> bool {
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
pub(super) fn forbid_cross_cconv_callee_pop_tail_calls(
    llvm_mod: LLVMModuleRef,
    preserve_caller_fp: bool,
) {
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
pub(super) unsafe fn is_retired_tail_call_for_statepoints(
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
pub(super) fn mark_musttail_calls_gc_leaf(llvm_ctx: LLVMContextRef, llvm_mod: LLVMModuleRef) {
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
pub(super) fn module_contains_gc_statepoints(llvm_mod: LLVMModuleRef) -> bool {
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
pub(super) fn apply_frame_pointer_attributes(llvm_mod: LLVMModuleRef, mode: FramePointerMode) {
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
pub(super) const BACKTRACE_SITES_MAGIC: u64 = 0x5354_4247_4E41_4C4F;

/// Byte-swaps the `i64` byte-stream payload words (`1..len`) of static OCaml `String_tag` (`252`)
/// constant `[len x i64]` globals when targeting a big-endian data layout (`"E-..."`, e.g. `s390x`),
/// preserving native big-endian 64-bit integer order on word `0` (`GcHeaderWord`) while keeping
/// raw string bytes and trailing pad byte in ascending memory address order.
///
/// # Arguments
/// * `llvm_ctx` - Owning `LLVMContextRef`.
/// * `llvm_mod` - Translated `LLVMModuleRef`.
pub(super) fn byte_swap_big_endian_static_string_globals(
    llvm_ctx: LLVMContextRef,
    llvm_mod: LLVMModuleRef,
) {
    // SAFETY: `llvm_ctx` and `llvm_mod` are live handles in the same LLVM context; inspects only
    // defined constant `[K x i64]` (`K >= 2`) globals carrying an OCaml `String_tag` (`252`) header.
    unsafe {
        let i64_ty = LLVMInt64TypeInContext(llvm_ctx);
        let mut gv = LLVMGetFirstGlobal(llvm_mod);
        while !gv.is_null() {
            if LLVMIsDeclaration(gv) == 0 && LLVMIsGlobalConstant(gv) != 0 {
                let val_ty = ffi::LLVMGlobalGetValueType(gv);
                if LLVMGetTypeKind(val_ty) == LLVMTypeKind_LLVMArrayTypeKind
                    && LLVMGetElementType(val_ty) == i64_ty
                {
                    let arr_len = ffi::LLVMGetArrayLength2(val_ty);
                    let init = ffi::LLVMGetInitializer(gv);
                    if arr_len >= 2 {
                        let e0 = ffi::LLVMGetAggregateElement(init, 0);
                        if !ffi::LLVMIsAConstantInt(e0).is_null() {
                            let w0 = ffi::LLVMConstIntGetZExtValue(e0);
                            if (w0 & 0xFF) == 252
                                && ((w0 >> 8) & 3) == 3
                                && (w0 >> 10) == arr_len.saturating_sub(1)
                            {
                                let cap = usize::try_from(arr_len).unwrap_or(0);
                                let mut swapped = Vec::with_capacity(cap);
                                swapped.push(LLVMConstInt(i64_ty, w0, 0));
                                let mut idx: u64 = 1;
                                let mut all_ints = true;
                                while idx < arr_len {
                                    let idx_u32 = c_uint::try_from(idx).unwrap_or(c_uint::MAX);
                                    let ei = ffi::LLVMGetAggregateElement(init, idx_u32);
                                    if ffi::LLVMIsAConstantInt(ei).is_null() {
                                        all_ints = false;
                                        break;
                                    }
                                    let wi = ffi::LLVMConstIntGetZExtValue(ei);
                                    swapped.push(LLVMConstInt(i64_ty, wi.swap_bytes(), 0));
                                    idx = idx.saturating_add(1);
                                }
                                if all_ints {
                                    let new_init =
                                        LLVMConstArray2(i64_ty, swapped.as_mut_ptr(), arr_len);
                                    LLVMSetInitializer(gv, new_init);
                                }
                            }
                        }
                    }
                }
            }
            gv = LLVMGetNextGlobal(gv);
        }
    }
}
