// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Native C `main` and WebAssembly command/reactor/fiber-bridge startup LLVM IR synthesis.

use super::{OwnedLlvmBuilder, ffi};
use crate::port::RtOptionalSubsystem;
use crate::port::StartupBinaryFormat;
use crate::port::StartupRuntimeMode;
use crate::port::WasmStartupCrtMode;
use crate::port::WasmStartupEffectsMode;
use mlir_sys::LLVMAddAttributeAtIndex;
use mlir_sys::LLVMAddFunction;
use mlir_sys::LLVMAddGlobal;
use mlir_sys::LLVMAppendBasicBlockInContext;
use mlir_sys::LLVMArrayType2;
use mlir_sys::LLVMBuildBr;
use mlir_sys::LLVMBuildCall2;
use mlir_sys::LLVMBuildCondBr;
use mlir_sys::LLVMBuildICmp;
use mlir_sys::LLVMBuildLoad2;
use mlir_sys::LLVMBuildRet;
use mlir_sys::LLVMBuildRetVoid;
use mlir_sys::LLVMBuildStore;
use mlir_sys::LLVMBuildUnreachable;
use mlir_sys::LLVMBuilderRef;
use mlir_sys::LLVMConstArray2;
use mlir_sys::LLVMConstInt;
use mlir_sys::LLVMContextRef;
use mlir_sys::LLVMCreateBuilderInContext;
use mlir_sys::LLVMFunctionType;
use mlir_sys::LLVMGetParam;
use mlir_sys::LLVMInt1TypeInContext;
use mlir_sys::LLVMInt8TypeInContext;
use mlir_sys::LLVMInt32TypeInContext;
use mlir_sys::LLVMInt64TypeInContext;
use mlir_sys::LLVMIntPredicate_LLVMIntNE;
use mlir_sys::LLVMModuleRef;
use mlir_sys::LLVMPointerTypeInContext;
use mlir_sys::LLVMPositionBuilderAtEnd;
use mlir_sys::LLVMSetAlignment;
use mlir_sys::LLVMSetGlobalConstant;
use mlir_sys::LLVMSetInitializer;
use mlir_sys::LLVMSetSection;
use mlir_sys::LLVMVoidTypeInContext;
use olang_types::compiler::ObjectContainerFormat;
use olang_types::compiler::PointerBitWidth;
use olang_types::compiler::WasmExecModel;
use std::ffi::CStr;
use std::ffi::CString;
use std::ffi::c_char;
use std::ffi::c_uint;

/// Configuration bundle passed to [`populate_startup_functions`].
pub(super) struct StartupModuleConfig<'a> {
    /// Target [`StartupBinaryFormat`] (`MachO64`, `Elf64`, `CoffPe64`, or `Wasm`).
    pub(super) bin_fmt: StartupBinaryFormat,
    /// Target [`ObjectContainerFormat`].
    pub(super) obj_fmt: ObjectContainerFormat,
    /// `WebAssembly` command `_start` synthesis policy.
    pub(super) wasm_crt_mode: WasmStartupCrtMode,
    /// `WebAssembly` child-fiber bridge policy (`ElidedNoop` vs `DirectFiberDriver`).
    pub(super) wasm_effects_mode: WasmStartupEffectsMode,
    /// `WebAssembly` multicore domain threading startup policy.
    pub(super) wasm_threading: WasmStartupThreadingMode,
    /// Optional validated `StackMap` symbol name (`None` on `CoffPe` and `Wasm`).
    pub(super) stackmap_sym: Option<&'a CStr>,
    /// Ordered `@<Unit>__init` function names.
    pub(super) c_init_syms: &'a [CString],
    /// Optional heavy runtime subsystems registered before unit initializers run.
    pub(super) enabled_subsystems: &'a [RtOptionalSubsystem],
    /// Policy controlling `@olang_prim_Stdlib_do_at_exit`.
    pub(super) at_exit_policy: StdlibAtExitPolicy,
    /// Selected `@olang_rt_run_main` vs `@olang_rt_run_leaf_main` startup driver mode.
    pub(super) runtime_mode: StartupRuntimeMode,
}

/// Policy governing whether `@olang_program_entry` invokes `@olang_prim_Stdlib_do_at_exit`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum StdlibAtExitPolicy {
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
pub(super) unsafe fn emit_startup_stackmap_registration(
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
pub(super) unsafe fn attach_function_string_attr(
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
pub(super) unsafe fn emit_c_main_startup_entry(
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
pub(super) const WASM32_STARTUP_EH_AND_SP_ASM: &str = "\t.text\n\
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
pub(super) const WASM64_STARTUP_EH_AND_SP_ASM: &str = "\t.text\n\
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
pub(super) enum WasmStartupThreadingMode {
    /// Standard single-domain `WebAssembly` runtime startup.
    SingleDomain,
    /// `wasm32-wasip1-threads` shared-memory multicore `Domain.spawn` startup.
    WasiMulticoreThreads,
}

/// Declared LLVM function handles for inline-assembly Wasm EH and `__stack_pointer` trampolines.
pub(super) struct WasmStartupTrampolineDecls {
    /// `@__olang_wasm_eh_try_trampoline` function handle.
    pub(super) try_tramp: mlir_sys::LLVMValueRef,
    /// `@__olang_wasm_eh_throw_trampoline` function handle.
    pub(super) throw_tramp: mlir_sys::LLVMValueRef,
    /// `@__olang_wasm_get_sp` function handle.
    pub(super) get_sp: mlir_sys::LLVMValueRef,
    /// `@__olang_wasm_set_sp` function handle.
    pub(super) set_sp: mlir_sys::LLVMValueRef,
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
pub(super) unsafe fn declare_wasm_startup_trampolines(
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
pub(super) unsafe fn emit_wasm_startup_hooks_fn(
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
pub(super) unsafe fn emit_wasm_argc_argv_wrapper(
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
pub(super) unsafe fn emit_wasm_command_entries(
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
pub(super) unsafe fn emit_wasm_reactor_entry(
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
pub(super) unsafe fn populate_startup_functions(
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
pub(super) unsafe fn emit_wasm_child_fiber_bridge_fn(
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
pub(super) unsafe fn dispatch_startup_target_entrypoints(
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
