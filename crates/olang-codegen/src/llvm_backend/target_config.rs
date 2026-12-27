// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Target CPU/feature sanitization, CodeView path normalization, `Llvm23TargetBackend`, and triple helpers.

use super::statepoints_and_opt::{
    apply_coff_uwtable_attributes, apply_frame_pointer_attributes, apply_object_comdats,
    codegen_opt_level, cstring_for_codegen, opt_pipeline_cstr, run_pgo_instr_use_pass,
    run_single_pass_pipeline, scalarize_vector_inttoptrs_for_statepoints,
    shield_addrspace1_inttoptrs_before_opt, take_llvm_c_message,
    unshield_addrspace1_inttoptrs_for_statepoints,
};
use super::wasm_and_coff_ir::{
    StartupModuleConfig, StdlibAtExitPolicy, WasmStartupThreadingMode, populate_startup_functions,
};
use super::{
    BackendFault, COLD_RUNTIME_DECLARATIONS, LOCAL_CONSTANT_LINKAGES, MlirContextLease,
    OwnedLlvmModule, OwnedPassBuilderOptions, OwnedTargetMachine, OwnedTargetMachineOptions,
    ReusableMlirTranslationContext, STARTUP_ARTIFACT_NAME, VECTORIZED_OPT_LEVELS, ffi,
    host_compile_arch_family, initialize_llvm_23_targets, validate_pgo_profdata,
};
use crate::port::FramePointerMode;
use crate::port::GcRootLoweringMode;
use crate::port::LtoMode;
use crate::port::StartupEntrySpec;
use crate::port::target_supports_llvm_statepoints;
use mlir_sys::LLVMAddAttributeAtIndex;
use mlir_sys::LLVMContextCreate;
use mlir_sys::LLVMContextRef;
use mlir_sys::LLVMCreateEnumAttribute;
use mlir_sys::LLVMDisposeMemoryBuffer;
use mlir_sys::LLVMDisposeMessage;
use mlir_sys::LLVMGetBufferSize;
use mlir_sys::LLVMGetBufferStart;
use mlir_sys::LLVMGetEnumAttributeKindForName;
use mlir_sys::LLVMGetFirstFunction;
use mlir_sys::LLVMGetFirstGlobal;
use mlir_sys::LLVMGetModuleContext;
use mlir_sys::LLVMGetNextFunction;
use mlir_sys::LLVMGetNextGlobal;
use mlir_sys::LLVMGetValueName2;
use mlir_sys::LLVMIsDeclaration;
use mlir_sys::LLVMIsGlobalConstant;
use mlir_sys::LLVMMemoryBufferRef;
use mlir_sys::LLVMModuleCreateWithNameInContext;
use mlir_sys::LLVMModuleRef;
use mlir_sys::LLVMPrintModuleToString;
use mlir_sys::LLVMSetDataLayout;
use mlir_sys::LLVMSetSourceFileName;
use mlir_sys::LLVMSetTarget;
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_ports::fs::StdFs;
use olang_types::compiler::ObjectContainerFormat;
use olang_types::compiler::OptimizationLevel;
use olang_types::compiler::PgoMode;
use olang_types::compiler::TargetAbiEnv;
use olang_types::compiler::TargetArchFamily;
use olang_types::compiler::TargetCpuPolicy;
use olang_types::compiler::TargetTriple;
use olang_types::compiler::WasmFeatureSet;
use std::collections::HashMap;
use std::ffi::CStr;
use std::ffi::CString;
use std::ffi::c_char;
use std::ffi::c_uint;
use std::mem::ManuallyDrop;
use std::sync::Mutex;
use std::sync::OnceLock;

/// Non-`WebAssembly` native architecture classification for generic baseline CPU selection.
#[derive(Clone, Copy)]
pub(super) enum NativeArchKind {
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
pub(super) fn classify_other_native_arch(triple: &TargetTriple) -> NativeArchKind {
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
pub(super) fn generic_native_cpu_pair(arch: NativeArchKind) -> (String, String) {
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
pub(super) fn resolve_wasm_cpu_and_features(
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
pub(super) fn resolve_cpu_and_features_for_target(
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
pub(super) fn sanitize_llvm23_target_features(
    triple: &TargetTriple,
    raw_features: String,
) -> String {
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
pub(super) struct TargetMachineSpec<'a> {
    /// Target [`TargetTriple`].
    pub(super) triple: &'a TargetTriple,
    /// Compiler [`OptimizationLevel`].
    pub(super) opt_level: OptimizationLevel,
    /// Microarchitectural [`TargetCpuPolicy`].
    pub(super) cpu_policy: &'a TargetCpuPolicy,
    /// Optional explicit [`WasmFeatureSet`] override.
    pub(super) wasm_features_override: Option<&'a WasmFeatureSet>,
}

/// Bundles pass-execution configuration forwarded to [`Llvm23TargetBackend::run_llvm_passes_raw`].
pub(super) struct CodegenPassSpec<'a> {
    /// Target [`TargetTriple`].
    pub(super) triple: &'a TargetTriple,
    /// Compiler [`OptimizationLevel`].
    pub(super) opt_level: OptimizationLevel,
    /// Target [`TargetCpuPolicy`].
    pub(super) cpu_policy: &'a TargetCpuPolicy,
    /// Optional explicit [`WasmFeatureSet`] override.
    pub(super) wasm_features_override: Option<&'a WasmFeatureSet>,
    /// Active [`GcRootLoweringMode`].
    pub(super) gc_mode: GcRootLoweringMode,
    /// Active [`LtoMode`].
    pub(super) lto_mode: LtoMode,
    /// Active [`PgoMode`].
    pub(super) pgo_mode: &'a PgoMode,
    /// Diagnostic artifact filename.
    pub(super) artifact: &'a str,
}

/// Production [`crate::port::LlvmTargetPort`] adapter backed by LLVM 23 and MLIR 23 C APIs with persistent context/layout caches.
pub struct Llvm23TargetBackend {
    /// Active low-level C-API fault mode (`BackendFault::None` in production).
    pub(super) fault: BackendFault,
    /// Pool of reusable initialized [`ReusableMlirTranslationContext`] instances.
    pub(super) mlir_ctx_pool: Mutex<Vec<ReusableMlirTranslationContext>>,
    /// Cached validated host [`TargetTriple`] populated on first non-faulted query.
    pub(super) cached_host_triple: OnceLock<TargetTriple>,
    /// Cached `(triple_cstr, data_layout_cstr)` pairs keyed by [`TargetTriple`].
    pub(super) cached_data_layouts: Mutex<HashMap<TargetTriple, (CString, CString)>>,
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
    pub(super) fn checkout_mlir_context(&self) -> MlirContextLease<'_> {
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
    pub(super) fn resolve_target_data_layout_cstr(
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
    pub(super) fn create_target_machine(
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
    pub(super) fn run_llvm_passes_raw(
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
    pub(super) fn emit_target_buffer_raw(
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

    /// Serializes `llvm_mod` into LLVM `ThinLTO`/`FullLTO` bitcode bytes via `LLVMWriteBitcodeToMemoryBuffer`
    /// after stamping `"target-cpu"` and `"target-features"` function attributes onto `llvm_mod`.
    ///
    /// # Arguments
    /// * `llvm_mod` - Validated `LLVMModuleRef` to serialize as bitcode.
    /// * `tm_spec` - [`TargetMachineSpec`] providing target triple, CPU policy, and Wasm feature overrides.
    /// * `artifact` - Diagnostic artifact filename.
    ///
    /// # Returns
    /// Owned LLVM bitcode byte vector (`BC\xC0\xDE` magic).
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmCodegen`] if bitcode buffer allocation fails.
    pub(super) fn emit_bitcode_buffer_raw(
        &self,
        llvm_mod: LLVMModuleRef,
        tm_spec: &TargetMachineSpec<'_>,
        artifact: &str,
    ) -> OlangResult<Vec<u8>> {
        let triple = tm_spec.triple;
        let (raw_cpu, raw_features) = resolve_cpu_and_features_for_target(
            triple,
            tm_spec.cpu_policy,
            tm_spec.wasm_features_override,
        );
        let llvm_features = sanitize_llvm23_target_features(triple, raw_features);
        stamp_lto_target_cpu_and_features(llvm_mod, &raw_cpu, &llvm_features);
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
    pub(super) fn build_startup_llvm_module(
        &self,
        spec: &StartupEntrySpec,
    ) -> OlangResult<OwnedLlvmModule> {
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
pub(super) fn configure_module_target_and_source(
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

/// Stamps `"target-cpu"` and `"target-features"` string attributes onto every function in `llvm_mod`
/// so link-time codegen (`wasm-ld` / `ld.lld` / `lld-link` `ThinLTO` & `FullLTO`) preserves target ISA
/// features such as `+atomics,+bulk-memory,+simd128,+tail-call`.
///
/// # Arguments
/// * `llvm_mod` - Target `LLVMModuleRef` about to be serialized as LTO bitcode.
/// * `cpu` - Target CPU identifier string.
/// * `features` - Sanitized comma-separated `+feature` string (may be empty).
fn stamp_lto_target_cpu_and_features(llvm_mod: LLVMModuleRef, cpu: &str, features: &str) {
    let cpu_key = "target-cpu";
    let feat_key = "target-features";
    let cpu_key_len = c_uint::try_from(cpu_key.len()).unwrap_or(0);
    let cpu_str_len = c_uint::try_from(cpu.len()).unwrap_or(0);
    let feat_key_len = c_uint::try_from(feat_key.len()).unwrap_or(0);
    let feat_str_len = c_uint::try_from(features.len()).unwrap_or(0);
    // SAFETY: `llvm_mod` is a valid non-null LLVM 23 module; `LLVMCreateStringAttribute` copies
    // both key and value byte slices into context-owned storage.
    unsafe {
        let llvm_ctx = LLVMGetModuleContext(llvm_mod);
        let cpu_attr = ffi::LLVMCreateStringAttribute(
            llvm_ctx,
            cpu_key.as_ptr().cast::<c_char>(),
            cpu_key_len,
            cpu.as_ptr().cast::<c_char>(),
            cpu_str_len,
        );
        let feat_attr = (!features.is_empty()).then(|| {
            ffi::LLVMCreateStringAttribute(
                llvm_ctx,
                feat_key.as_ptr().cast::<c_char>(),
                feat_key_len,
                features.as_ptr().cast::<c_char>(),
                feat_str_len,
            )
        });
        let mut func = LLVMGetFirstFunction(llvm_mod);
        while !func.is_null() {
            LLVMAddAttributeAtIndex(func, ffi::LLVM_ATTRIBUTE_FUNCTION_INDEX, cpu_attr);
            if let Some(fa) = feat_attr {
                LLVMAddAttributeAtIndex(func, ffi::LLVM_ATTRIBUTE_FUNCTION_INDEX, fa);
            }
            func = LLVMGetNextFunction(func);
        }
    }
}

/// Attaches the LLVM `cold` enum attribute to slow-path runtime declarations (`@olang_rt_call_gc`,
/// `@olang_rt_raise_value`, `@caml_array_bound_error`, `@olang_rt_reperform_unhandled`,
/// `@olang_rt_discontinue_fiber`) so LLVM 23 sinks register spills out of hot loops.
///
/// # Arguments
/// * `llvm_ctx` - Owning `LLVMContextRef`.
/// * `llvm_mod` - Target `LLVMModuleRef`.
pub(super) fn apply_slow_path_cold_attributes(llvm_ctx: LLVMContextRef, llvm_mod: LLVMModuleRef) {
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
pub(super) fn apply_unnamed_addr_to_local_constants(
    llvm_mod: LLVMModuleRef,
    obj_fmt: ObjectContainerFormat,
) {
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
