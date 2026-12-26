// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Per-unit `@olang_backtrace_sites_<unit>` tables and DWARF v4 / CodeView `DIBuilder` debug line & variable emission.

use super::statepoints_and_opt::{
    BACKTRACE_SITES_MAGIC, ExtractedFnDebugLocs, ExtractedMlirLoc, count_defined_fn_instructions,
};
use super::target_config::normalize_codeview_source_path;
use super::{OwnedDIBuilder, OwnedLlvmBuilder, ffi};
use crate::port::CodegenRequest;
use crate::port::FunctionLineMap;
use crate::port::lookup_lowered_function_lines;
use mlir_sys::LLVMAddFunction;
use mlir_sys::LLVMAddGlobal;
use mlir_sys::LLVMBool;
use mlir_sys::LLVMBuildCall2;
use mlir_sys::LLVMConstArray2;
use mlir_sys::LLVMConstInt;
use mlir_sys::LLVMConstStructInContext;
use mlir_sys::LLVMContextRef;
use mlir_sys::LLVMCreateBuilderInContext;
use mlir_sys::LLVMDIBuilderRef;
use mlir_sys::LLVMFunctionType;
use mlir_sys::LLVMGetFirstBasicBlock;
use mlir_sys::LLVMGetFirstFunction;
use mlir_sys::LLVMGetFirstInstruction;
use mlir_sys::LLVMGetNextBasicBlock;
use mlir_sys::LLVMGetNextFunction;
use mlir_sys::LLVMGetNextInstruction;
use mlir_sys::LLVMGetParam;
use mlir_sys::LLVMGetValueName2;
use mlir_sys::LLVMInt8TypeInContext;
use mlir_sys::LLVMInt32TypeInContext;
use mlir_sys::LLVMInt64TypeInContext;
use mlir_sys::LLVMIsAAllocaInst;
use mlir_sys::LLVMIsAPHINode;
use mlir_sys::LLVMIsDeclaration;
use mlir_sys::LLVMModuleFlagBehavior_LLVMModuleFlagBehaviorWarning;
use mlir_sys::LLVMModuleRef;
use mlir_sys::LLVMPointerTypeInContext;
use mlir_sys::LLVMPositionBuilderBefore;
use mlir_sys::LLVMSetAlignment;
use mlir_sys::LLVMSetGlobalConstant;
use mlir_sys::LLVMSetInitializer;
use mlir_sys::LLVMStructTypeInContext;
use mlir_sys::LLVMTypeOf;
use mlir_sys::LLVMValueAsMetadata;
use mlir_sys::LLVMVoidTypeInContext;
use olang_types::compiler::OptimizationLevel;
use olang_types::span::LineNumber;
use std::collections::HashMap;
use std::collections::HashSet;
use std::ffi::c_char;
use std::ffi::c_uint;

/// Collected per-function metadata emitted into `@__olang_backtrace_sites`.
pub(super) struct UnitBacktraceFnSite {
    /// Defined LLVM function value handle.
    pub(super) func_val: mlir_sys::LLVMValueRef,
    /// Byte offset of this function's name inside the unit string pool.
    pub(super) def_off: u32,
    /// Byte length of this function's name inside the unit string pool.
    pub(super) def_len: u32,
    /// Resolved 1-based `.ml` source line number.
    pub(super) line: u32,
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
pub(super) fn resolve_fn_backtrace_line(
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
pub(super) unsafe fn build_backtrace_site_const_record(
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
pub(super) fn is_synthetic_backtrace_wrapper(fn_name: &str) -> bool {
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
pub(super) unsafe fn collect_unit_backtrace_sites(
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
pub(super) unsafe fn emit_unit_backtrace_sites_table(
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
pub(super) fn add_dwarf_module_flags(llvm_ctx: LLVMContextRef, llvm_mod: LLVMModuleRef) {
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
pub(super) fn add_codeview_module_flags(llvm_ctx: LLVMContextRef, llvm_mod: LLVMModuleRef) {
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
pub(super) const DBG_VARS_ATTR_KEY: &[u8] = b"olang.dbg.vars";

/// Removes `"olang.dbg.vars"` function string attributes across `llvm_mod` when debug info is disabled.
///
/// # Arguments
/// * `llvm_mod` - Target `LLVMModuleRef`.
pub(super) fn strip_all_debug_var_attributes(llvm_mod: LLVMModuleRef) {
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
pub(super) enum DecodedDbgBinding {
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
pub(super) struct DecodedDbgVar {
    /// Optional 1-based formal parameter number (`None` for `let`-bound local variables).
    pub(super) param_arg_no: Option<c_uint>,
    /// Decoded UTF-8 variable identifier.
    pub(super) name: String,
    /// 1-based declaration line.
    pub(super) line: c_uint,
    /// 1-based declaration column.
    pub(super) col: c_uint,
    /// Value binding descriptor.
    pub(super) binding: DecodedDbgBinding,
}

/// Decodes a hex-encoded ASCII byte string back into UTF-8.
///
/// # Arguments
/// * `hex` - Even-length hexadecimal string.
///
/// # Returns
/// Decoded UTF-8 `String` (`None` if malformed or empty).
pub(super) fn decode_hex_ident(hex: &str) -> Option<String> {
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
pub(super) unsafe fn take_decoded_fn_debug_vars(
    func: mlir_sys::LLVMValueRef,
) -> Vec<DecodedDbgVar> {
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
pub(super) struct ModuleDwarfBuildCtx<'a> {
    /// Owning `LLVMContextRef`.
    pub(super) llvm_ctx: LLVMContextRef,
    /// Active `LLVMDIBuilderRef`.
    pub(super) dib: LLVMDIBuilderRef,
    /// Primary compilation-unit `DIFile`.
    pub(super) di_file: mlir_sys::LLVMMetadataRef,
    ///Compilation-unit source directory string.
    pub(super) dir_str: &'a str,
    /// Shared `DISubroutineType`.
    pub(super) subr_ty: mlir_sys::LLVMMetadataRef,
    /// `DIDerivedType` typedef `ocaml_value` -> 64-bit `DIBasicType` `ocaml_word`.
    pub(super) ocaml_val_ty: mlir_sys::LLVMMetadataRef,
    /// Shared empty `DIExpression` (`!DIExpression()`).
    pub(super) empty_expr: mlir_sys::LLVMMetadataRef,
    /// Cached `(file, line) -> inlined DISubprogram` scopes for `InlinedAt` `DILocation` chains.
    pub(super) inlined_scopes: HashMap<(String, c_uint), mlir_sys::LLVMMetadataRef>,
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
pub(super) unsafe fn materialize_di_location_chain(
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
pub(super) unsafe fn attach_function_debug_variables(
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
pub(super) fn resolve_dwarf_subprogram_line(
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
pub(super) fn resolve_dwarf_fallback_inst_loc(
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
pub(super) unsafe fn attach_function_debug_locations(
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
pub(super) fn populate_debug_line_tables(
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

/// Selects `cwd_fallback` whenever `raw_dir` is empty or `"."`, returning `raw_dir` otherwise.
///
/// # Arguments
/// * `raw_dir` - Source directory recorded on [`CodegenRequest`].
/// * `cwd_fallback` - Process current working directory fallback string.
///
/// # Returns
/// Non-empty directory slice when `cwd_fallback` is available.
fn resolve_debug_source_dir<'a>(raw_dir: &'a str, cwd_fallback: &'a str) -> &'a str {
    if raw_dir.is_empty() || raw_dir == "." {
        cwd_fallback
    } else {
        raw_dir
    }
}

/// Synthesizes DWARF v4 OCaml compile-unit, file, subprogram, and instruction line-table metadata.
///
/// # Arguments
/// * `llvm_ctx` - Owning `LLVMContextRef`.
/// * `llvm_mod` - Target `LLVMModuleRef`.
/// * `request` - [`CodegenRequest`] carrying source unit file, directory, line, and opt-level metadata.
/// * `mlir_locs` - Extracted MLIR `FileLineCol` debug locations keyed by function symbol name.
pub(super) fn attach_dwarf_line_tables(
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
    let dir_ref = resolve_debug_source_dir(raw_dir.as_ref(), cwd_lossy.as_ref());
    populate_debug_line_tables(llvm_ctx, llvm_mod, (file_str, dir_ref), request, mlir_locs);
}

/// Synthesizes Microsoft `CodeView` + `.debug$H` GHASH debug tables with normalized Windows source paths.
///
/// # Arguments
/// * `llvm_ctx` - Owning `LLVMContextRef`.
/// * `llvm_mod` - Target `LLVMModuleRef`.
/// * `request` - [`CodegenRequest`] carrying source unit file, directory, line, and opt-level metadata.
/// * `mlir_locs` - Extracted MLIR `FileLineCol` debug locations keyed by function symbol name.
pub(super) fn attach_codeview_debug_tables(
    llvm_ctx: LLVMContextRef,
    llvm_mod: LLVMModuleRef,
    request: &CodegenRequest,
    mlir_locs: &HashMap<String, ExtractedFnDebugLocs>,
) {
    add_codeview_module_flags(llvm_ctx, llvm_mod);
    let raw_file = request.source_unit.source_filename.as_str();
    let raw_dir = request.source_unit.source_directory.to_string_lossy();
    let cwd_buf = std::env::current_dir().unwrap_or_default();
    let cwd_lossy = cwd_buf.to_string_lossy();
    let dir_ref = resolve_debug_source_dir(raw_dir.as_ref(), cwd_lossy.as_ref());
    let (norm_file, norm_dir) = normalize_codeview_source_path(raw_file, dir_ref);
    populate_debug_line_tables(
        llvm_ctx,
        llvm_mod,
        (&norm_file, &norm_dir),
        request,
        mlir_locs,
    );
}
