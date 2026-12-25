// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Single-unit `.ml` compilation, `.ocmx` summary refresh, and `oml` effect/startup classification.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use olang_codegen::{
    CodegenArtifactKind, CodegenRequest, CrossModuleInlineMode, DebugInfoMode, ImportedOcmxTable,
    InlinableHlomlSnippet, LlvmTargetPort, LtoMode, MlirDialectPurity, OcmxArtifactCache,
    OcmxExportSymbol, OcmxSummary, SourceUnitMetadata, StartupRuntimeMode,
    classify_hloml_fn_purity,
};
use olang_error::OlangResult;
use olang_lower_hloml::{
    lower_typed_module_with_ocmx,
    wasm_ffi::{WasmModuleBindingsSpec, extract_wasm_module_bindings},
};
use olang_lower_oml::{
    GcRootLoweringMode, hloml_passes::optimize_hloml, hloml_to_oml::convert_hloml_to_oml,
    oml_passes::optimize_oml, oml_to_llvm::convert_oml_to_llvm_in_memory,
};
use olang_mlir::{
    PersistentMlirSession, VerifiedMlirText,
    builder::{FunctionSpec, MlirAttr, MlirModuleSpec, OpKind, SymbolVisibility},
    raw_mlir_module,
};
use olang_ports::fs::FsPort;
use olang_sema::{SemaConfig, check_implementation, emit_verified_cmi};
use olang_types::{
    WasmFeatureSet,
    compiler::{OptimizationLevel, PgoMode, TargetCpuPolicy, TargetTriple, UpperIdent},
    paths::NonEmptyText,
    span::LineNumber,
};

use crate::{
    archive::{
        discover_packed_siblings_in_dirs, mangle_for_pack_unit_name, rewrite_mlir_spec_for_pack,
        rewrite_ocmx_exports_for_pack,
    },
    startup::{
        LinkedUnitSpec, append_unit_export_wrappers_in_memory_with_c_calls,
        collect_nested_slot_paths, extract_oml_c_call_arities, stackmap_symbol_for_triple,
    },
};

/// Output of [`ensure_stdlib_artifacts`](super::ensure_stdlib_artifacts) providing `.ocmi` search dir, `.a` archive, and startup units.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreparedStdlib {
    /// Cache directory containing compiled `.ocmi` interface files.
    pub cmi_dir: PathBuf,
    /// Static archive `libolang_stdlib.a` bundling all required `stdlib` `.o` objects.
    pub archive_path: PathBuf,
    /// Ordered `stdlib` [`LinkedUnitSpec`]s to initialize before user units.
    pub linked_units: Vec<LinkedUnitSpec>,
}

/// Indicates whether a post-optimization compilation unit retains live `Effect` runtime/module uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EffectRuntimeUsage {
    /// Unit still invokes `Effect` module symbols or low-level `oml` fiber operations.
    RetainsEffectRuntime,
    /// Unit references no `Effect` symbols or fiber operations (e.g. fused away by `hloml-fuse-local-effects`).
    NoneOrFusedAway,
}

/// Complete compilation output for a single `.ml` implementation unit.
pub struct CompiledMlUnit {
    /// Startup initialization descriptor (`@<Unit>__init`).
    pub unit_spec: LinkedUnitSpec,
    /// Native object or `ThinLTO` bitcode `.o` bytes.
    pub object_bytes: Vec<u8>,
    /// Cross-module `.ocmx` optimization summary (`@<Unit>__<fn>` direct entries & snippets).
    pub ocmx_summary: OcmxSummary,
    /// Non-fatal semantic diagnostics emitted while checking the unit.
    pub warnings: Vec<olang_sema::checker::SemaDiagnostic>,
    /// Whether post-optimization `oml` IR retains live `Effect` runtime or module references.
    pub effect_usage: EffectRuntimeUsage,
    /// Whether this unit is proven 100% free of GC, exception, `Stdlib`, and C FFI runtime calls.
    pub startup_runtime_mode: StartupRuntimeMode,
    /// Extracted `[@@wasm_export]` and `[@@wasm_import]` bindings for `.mjs`/`.d.ts`/`.wit` generation.
    pub wasm_bindings: WasmModuleBindingsSpec,
}

/// Proves whether an optimized `oml` [`MlirModuleSpec`] with `slot_paths` is completely runtime-free.
///
/// Requires `0` GC allocations/safepoints, `0` exception traps/raises, `0` external calls, and `0` dynamic slot wrappers.
///
/// # Arguments
/// * `oml_spec` - Post-optimization `oml` [`MlirModuleSpec`].
/// * `slot_paths` - Exported dynamic slot index chains for the unit.
///
/// # Returns
/// [`StartupRuntimeMode::LeafBootstrap`] when provably runtime-free, else [`StartupRuntimeMode::FullRuntime`].
#[must_use]
pub fn classify_oml_startup_runtime_mode(
    oml_spec: &MlirModuleSpec,
    slot_paths: &[(String, Vec<usize>)],
) -> StartupRuntimeMode {
    if !slot_paths.is_empty() {
        return StartupRuntimeMode::FullRuntime;
    }
    let defined_fns: BTreeSet<&str> = oml_spec
        .functions
        .iter()
        .filter(|f| !f.blocks.is_empty())
        .map(|f| f.sym_name.as_str())
        .collect();
    for f in &oml_spec.functions {
        if f.blocks.is_empty() {
            return StartupRuntimeMode::FullRuntime;
        }
        for blk in &f.blocks {
            for op in &blk.ops {
                let is_pure = match op {
                    OpKind::FuncCall { callee, .. } => defined_fns.contains(callee.as_str()),
                    OpKind::CfBr { .. }
                    | OpKind::CfCondBr { .. }
                    | OpKind::CfSwitch { .. }
                    | OpKind::FuncReturn { .. } => true,
                    OpKind::Generic { op_name, .. } => matches!(
                        op_name.as_str(),
                        "arith.constant"
                            | "oml.tag_int"
                            | "oml.untag_int"
                            | "oml.make_header"
                            | "oml.header_tag"
                            | "oml.header_wosize"
                            | "oml.alloc_stack_block"
                            | "oml.load_field"
                            | "oml.store_init"
                            | "llvm.fneg"
                            | "llvm.fadd"
                            | "llvm.fsub"
                            | "llvm.fmul"
                            | "llvm.fdiv"
                            | "llvm.add"
                            | "llvm.sub"
                            | "llvm.mul"
                            | "llvm.and"
                            | "llvm.or"
                            | "llvm.xor"
                            | "llvm.shl"
                            | "llvm.lshr"
                            | "llvm.ashr"
                            | "llvm.icmp"
                    ),
                };
                if !is_pure {
                    return StartupRuntimeMode::FullRuntime;
                }
            }
        }
    }
    StartupRuntimeMode::LeafBootstrap
}

/// Checks whether a symbol or primitive name references the `Effect` stdlib unit or fiber runtime.
///
/// # Arguments
/// * `sym` - Candidate symbol or C primitive string.
///
/// # Returns
/// `true` if `sym` requires `@Effect__init` registration at startup.
fn symbol_requires_effect_init(sym: &str) -> bool {
    sym.starts_with("Effect__")
        || sym.starts_with("olang_global_Effect_")
        || sym.starts_with("olang_prim_Effect_")
        || sym.starts_with("caml_effect_")
        || matches!(sym, "caml_alloc_stack" | "caml_continuation_use")
}

/// Classifies whether a post-optimization `oml` [`MlirModuleSpec`] retains any `Effect` fiber/module uses.
///
/// # Arguments
/// * `oml_spec` - Optimized `oml` [`MlirModuleSpec`].
///
/// # Returns
/// [`EffectRuntimeUsage::RetainsEffectRuntime`] if any fiber op or `Effect` symbol remains,
/// otherwise [`EffectRuntimeUsage::NoneOrFusedAway`].
#[must_use]
pub fn classify_oml_effect_usage(oml_spec: &MlirModuleSpec) -> EffectRuntimeUsage {
    for func in &oml_spec.functions {
        for blk in &func.blocks {
            for op in &blk.ops {
                match op {
                    OpKind::FuncCall { callee, .. } if symbol_requires_effect_init(callee) => {
                        return EffectRuntimeUsage::RetainsEffectRuntime;
                    }
                    OpKind::Generic { op_name, attrs, .. } => {
                        if matches!(
                            op_name.as_str(),
                            "oml.alloc_fiber"
                                | "oml.runstack"
                                | "oml.perform_switch"
                                | "oml.resume_fiber"
                                | "oml.discontinue_fiber"
                                | "oml.reperform_unhandled"
                        ) {
                            return EffectRuntimeUsage::RetainsEffectRuntime;
                        }
                        for (_, attr) in attrs {
                            if let MlirAttr::SymRef(s) | MlirAttr::Str(s) = attr
                                && symbol_requires_effect_init(s)
                            {
                                return EffectRuntimeUsage::RetainsEffectRuntime;
                            }
                        }
                    }
                    OpKind::FuncCall { .. }
                    | OpKind::CfBr { .. }
                    | OpKind::CfCondBr { .. }
                    | OpKind::CfSwitch { .. }
                    | OpKind::FuncReturn { .. } => {}
                }
            }
        }
    }
    EffectRuntimeUsage::NoneOrFusedAway
}

/// Refreshes exported `.ocmx` purity classifications and `<= 24`-op inlineable snippets from
/// the post-`optimize_hloml` [`MlirModuleSpec`].
///
/// # Arguments
/// * `hloml_spec` - Optimized `hloml` [`MlirModuleSpec`] containing public `@<Unit>__<fn>` bodies.
/// * `exports` - Mutable slice of [`OcmxExportSymbol`] descriptors emitted during `hloml` lowering.
pub fn refresh_ocmx_exports_from_optimized_hloml(
    hloml_spec: &MlirModuleSpec,
    exports: &mut [OcmxExportSymbol],
) {
    let public_syms: BTreeSet<String> = hloml_spec
        .functions
        .iter()
        .filter(|f| f.visibility == SymbolVisibility::Public)
        .map(|f| f.sym_name.clone())
        .collect();
    let fn_by_sym: BTreeMap<&str, &FunctionSpec> = hloml_spec
        .functions
        .iter()
        .map(|f| (f.sym_name.as_str(), f))
        .collect();
    for exp in exports {
        if let Some(&fspec) = fn_by_sym.get(exp.direct_entry_symbol.as_str()) {
            exp.purity = classify_hloml_fn_purity(fspec);
            exp.inline_snippet = InlinableHlomlSnippet::try_from_module_fn(fspec, &public_syms);
        }
    }
}

/// Linkage role of a compiled `.ml` unit within the current driver invocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnitLinkRole {
    /// Library or intermediate multi-unit module whose `.ocmx` and dynamic slot wrappers may be imported downstream.
    LibraryOrIntermediate,
    /// Final entry `.ml` unit of a linked executable with zero downstream OCaml importers.
    ExecutableLeaf,
}

/// Cross-module `.ocmx` optimization boundary policy (`-opaque`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum OpaqueMode {
    /// Load `.ocmx` cross-module summaries and export inlineable `hloml` bodies (default).
    #[default]
    StandardCrossModule,
    /// Disable `.ocmx` cross-module body loading and omit exported inline summaries (`-opaque`).
    Opaque,
}

/// Complete per-unit codegen configuration for [`compile_ml_unit_with_config`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnitCodegenConfig {
    /// Optimization pipeline level (`O0`..`O3`).
    pub opt_level: OptimizationLevel,
    /// Debug info emission mode (`Disabled`, `DwarfLineTables`, `CodeViewPdb`).
    pub debug_info: DebugInfoMode,
    /// Link-time optimization mode (`Disabled`, `ThinLto`, `FullLto`).
    pub lto_mode: LtoMode,
    /// Target CPU microarchitecture vectorization/atomics policy.
    pub cpu_policy: TargetCpuPolicy,
    /// Profile-guided optimization mode.
    pub pgo_mode: PgoMode,
    /// Unit linkage role within the driver invocation.
    pub role: UnitLinkRole,
    /// Cross-module `.ocmx` opacity policy (`-opaque`).
    pub opaque_mode: OpaqueMode,
    /// Optional `-for-pack <Prefix>` enclosing packed-module path for symbol mangling.
    pub for_pack_prefix: Option<String>,
}

/// Compiles a single `.ml` implementation into native/`ThinLTO` `.o` bytes alongside its [`OcmxSummary`].
///
/// # Arguments
/// * `ml_path` - Source `.ml` path.
/// * `source_text` - UTF-8 OCaml implementation text.
/// * `sema_cfg` - [`SemaConfig`] supplying `-I` search directories and optional `.ocmi` output.
/// * `codegen_modes` - `(opt_level, debug_info, lto_mode)` configuration tuple.
/// * `triple` - Target [`TargetTriple`].
/// * `ports` - `(fs, mlir_session, llvm_target)` ports.
///
/// # Returns
/// [`CompiledMlUnit`] containing [`LinkedUnitSpec`], `.o` bytes, [`OcmxSummary`], and warnings.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on frontend, `.ocmx` load, lowering, verification, or codegen failure.
pub fn compile_ml_unit_with_ocmx(
    ml_path: &Path,
    source_text: &str,
    sema_cfg: &SemaConfig,
    codegen_modes: (OptimizationLevel, DebugInfoMode, LtoMode),
    triple: &TargetTriple,
    ports: (&dyn FsPort, &PersistentMlirSession, &dyn LlvmTargetPort),
) -> OlangResult<CompiledMlUnit> {
    compile_ml_unit_for_role(
        ml_path,
        source_text,
        sema_cfg,
        (
            codegen_modes.0,
            codegen_modes.1,
            codegen_modes.2,
            UnitLinkRole::LibraryOrIntermediate,
        ),
        triple,
        ports,
    )
}

/// Compiles a single `.ml` implementation under an explicit [`UnitLinkRole`].
///
/// # Arguments
/// * `ml_path` - Source `.ml` path.
/// * `source_text` - UTF-8 OCaml implementation text.
/// * `sema_cfg` - [`SemaConfig`] supplying `-I` search directories and optional `.ocmi` output.
/// * `codegen_modes` - `(opt_level, debug_info, lto_mode, role)` configuration tuple.
/// * `triple` - Target [`TargetTriple`].
/// * `ports` - `(fs, mlir_session, llvm_target)` ports.
///
/// # Returns
/// [`CompiledMlUnit`] containing [`LinkedUnitSpec`], `.o` bytes, [`OcmxSummary`], and warnings.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on frontend, `.ocmx` load, lowering, verification, or codegen failure.
pub fn compile_ml_unit_for_role(
    ml_path: &Path,
    source_text: &str,
    sema_cfg: &SemaConfig,
    codegen_modes: (OptimizationLevel, DebugInfoMode, LtoMode, UnitLinkRole),
    triple: &TargetTriple,
    ports: (&dyn FsPort, &PersistentMlirSession, &dyn LlvmTargetPort),
) -> OlangResult<CompiledMlUnit> {
    let cfg = UnitCodegenConfig {
        opt_level: codegen_modes.0,
        debug_info: codegen_modes.1,
        lto_mode: codegen_modes.2,
        cpu_policy: TargetCpuPolicy::GenericBaseline,
        pgo_mode: PgoMode::Disabled,
        role: codegen_modes.3,
        opaque_mode: OpaqueMode::StandardCrossModule,
        for_pack_prefix: None,
    };
    compile_ml_unit_with_config(ml_path, source_text, sema_cfg, &cfg, triple, ports)
}

/// Compiles a single `.ml` implementation under a complete [`UnitCodegenConfig`].
///
/// # Arguments
/// * `ml_path` - Source `.ml` path.
/// * `source_text` - UTF-8 OCaml implementation text.
/// * `sema_cfg` - [`SemaConfig`] supplying `-I` search directories and optional `.ocmi` output.
/// * `cfg` - [`UnitCodegenConfig`] carrying optimization, debug, LTO, CPU, PGO, and role settings.
/// * `triple` - Target [`TargetTriple`].
/// * `ports` - `(fs, mlir_session, llvm_target)` ports.
///
/// # Returns
/// [`CompiledMlUnit`] containing [`LinkedUnitSpec`], object/bitcode bytes, [`OcmxSummary`], and warnings.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on frontend, `.ocmx` load, lowering, verification, or codegen failure.
pub fn compile_ml_unit_with_config(
    ml_path: &Path,
    source_text: &str,
    sema_cfg: &SemaConfig,
    cfg: &UnitCodegenConfig,
    triple: &TargetTriple,
    ports: (&dyn FsPort, &PersistentMlirSession, &dyn LlvmTargetPort),
) -> OlangResult<CompiledMlUnit> {
    compile_ml_unit_with_config_and_cache(ml_path, source_text, sema_cfg, cfg, triple, None, ports)
}

/// Compiles a single `.ml` implementation under [`UnitCodegenConfig`] using an optional shared
/// [`OcmxArtifactCache`] for `O(1)` lazy `.ocmx`/`.cmx` demand-loading.
///
/// # Arguments
/// * `ml_path` - Source `.ml` path.
/// * `source_text` - UTF-8 OCaml implementation text.
/// * `sema_cfg` - [`SemaConfig`] supplying `-I` search directories and optional `.ocmi` output.
/// * `cfg` - [`UnitCodegenConfig`] carrying optimization, debug, LTO, CPU, PGO, role, and `-for-pack` settings.
/// * `triple` - Target [`TargetTriple`].
/// * `ocmx_cache` - Optional thread-safe [`OcmxArtifactCache`] shared across parallel unit builds.
/// * `ports` - `(fs, mlir_session, llvm_target)` ports.
///
/// # Returns
/// [`CompiledMlUnit`] containing [`LinkedUnitSpec`], object/bitcode bytes, [`OcmxSummary`], and warnings.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on frontend, `.ocmx` load, lowering, verification, or codegen failure.
pub fn compile_ml_unit_with_config_and_cache(
    ml_path: &Path,
    source_text: &str,
    sema_cfg: &SemaConfig,
    cfg: &UnitCodegenConfig,
    triple: &TargetTriple,
    ocmx_cache: Option<&OcmxArtifactCache>,
    ports: (&dyn FsPort, &PersistentMlirSession, &dyn LlvmTargetPort),
) -> OlangResult<CompiledMlUnit> {
    let (fs, mlir_session, llvm_target) = ports;
    let typed = check_implementation(ml_path, source_text, sema_cfg, Some(fs))?;
    let wasm_bindings = extract_wasm_module_bindings(&typed)?;
    if sema_cfg.emit_ocmi_output.is_some() {
        let _ = emit_verified_cmi(&typed, ml_path, sema_cfg, Some(fs))?;
    }
    let referenced_units: BTreeSet<String> = typed.external_modules.keys().cloned().collect();
    let local_cache = OcmxArtifactCache::new();
    let active_cache: &OcmxArtifactCache = ocmx_cache.unwrap_or(&local_cache);
    let imported = match cfg.opaque_mode {
        OpaqueMode::Opaque => ImportedOcmxTable::default(),
        OpaqueMode::StandardCrossModule => active_cache.load_referenced_units(
            &sema_cfg.include_dirs,
            &referenced_units,
            fs,
            Some(triple),
            CrossModuleInlineMode::from_opt_level(cfg.opt_level),
        )?,
    };
    let effective_unit_name = cfg.for_pack_prefix.as_deref().map_or_else(
        || typed.unit_name.clone(),
        |pfx| mangle_for_pack_unit_name(pfx, &typed.unit_name),
    );
    let (mut oml_spec, mut ocmx_exports, leaf_needs_global_slots) =
        lower_and_optimize_unit_to_oml(&typed, &imported, cfg)?;
    if let Some(ref pack_pfx) = cfg.for_pack_prefix {
        let sibs = discover_packed_siblings_in_dirs(
            pack_pfx,
            &referenced_units,
            &sema_cfg.include_dirs,
            fs,
        );
        let sib_pairs: Vec<(String, String)> = sibs
            .into_iter()
            .map(|s| {
                let m = mangle_for_pack_unit_name(pack_pfx, &s);
                (s, m)
            })
            .collect();
        rewrite_mlir_spec_for_pack(
            &mut oml_spec,
            &typed.unit_name,
            &effective_unit_name,
            &sib_pairs,
        );
        rewrite_ocmx_exports_for_pack(&mut ocmx_exports, &typed.unit_name, &effective_unit_name);
    }
    let leaf_slots_need = if leaf_needs_global_slots {
        LeafGlobalSlotsNeed::Retain
    } else {
        LeafGlobalSlotsNeed::Elide
    };
    finish_compiled_ml_unit_codegen(
        ml_path,
        &typed,
        &effective_unit_name,
        (oml_spec, ocmx_exports, wasm_bindings, leaf_slots_need),
        cfg,
        triple,
        (mlir_session, llvm_target),
    )
}

/// Whether an [`UnitLinkRole::ExecutableLeaf`] unit still requires `@olang_unit_mod_*` slot wrappers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LeafGlobalSlotsNeed {
    /// Leaf unit makes zero `@olang_global_*` references; elide `pack_module` and slot wrappers.
    Elide,
    /// Leaf unit references `@olang_global_*`; retain `pack_module` and slot wrappers.
    Retain,
}

/// Completes `oml -> llvm` conversion, export wrapper attachment, and LLVM 23 native object emission.
///
/// # Arguments
/// * `ml_path` - Source `.ml` path.
/// * `typed` - Elaborated [`olang_sema::TypedModule`].
/// * `effective_unit_name` - Raw or `-for-pack`-mangled unit identifier.
/// * `lowered` - `(oml_spec, ocmx_exports, wasm_bindings, leaf_slots_need)` tuple.
/// * `cfg` - [`UnitCodegenConfig`].
/// * `triple` - Target [`TargetTriple`].
/// * `ports` - `(mlir_session, llvm_target)` ports.
///
/// # Returns
/// Assembled [`CompiledMlUnit`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on MLIR `llvm`-dialect construction or LLVM 23 codegen failure.
fn finish_compiled_ml_unit_codegen(
    ml_path: &Path,
    typed: &olang_sema::TypedModule,
    effective_unit_name: &str,
    lowered: (
        MlirModuleSpec,
        Vec<OcmxExportSymbol>,
        WasmModuleBindingsSpec,
        LeafGlobalSlotsNeed,
    ),
    cfg: &UnitCodegenConfig,
    triple: &TargetTriple,
    ports: (&PersistentMlirSession, &dyn LlvmTargetPort),
) -> OlangResult<CompiledMlUnit> {
    let (oml_spec, ocmx_exports, wasm_bindings, leaf_slots_need) = lowered;
    let (mlir_session, llvm_target) = ports;
    let gc_mode = GcRootLoweringMode::default_for_target(triple);
    let c_call_arities = extract_oml_c_call_arities(&oml_spec);
    let base_mod =
        convert_oml_to_llvm_in_memory(effective_unit_name, &oml_spec, gc_mode, mlir_session)?;
    let slot_paths = if cfg.role == UnitLinkRole::ExecutableLeaf
        && leaf_slots_need == LeafGlobalSlotsNeed::Elide
    {
        Vec::new()
    } else {
        collect_nested_slot_paths(&typed.sig_body, &typed.arena)
    };
    let wrapped_mod = append_unit_export_wrappers_in_memory_with_c_calls(
        mlir_session,
        base_mod,
        effective_unit_name,
        (&slot_paths, &c_call_arities),
        gc_mode,
        stackmap_symbol_for_triple(triple),
    )?;

    let src_name = ml_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("unit.ml");
    let dot_dir = Path::new(".");
    let src_dir = ml_path.parent().unwrap_or(dot_dir);
    let meta = SourceUnitMetadata::new(
        NonEmptyText::new(effective_unit_name)?,
        NonEmptyText::new(src_name)?,
        src_dir,
        LineNumber::ONE,
    );
    let req = CodegenRequest::new(
        triple.clone(),
        cfg.opt_level,
        CodegenArtifactKind::NativeObject,
        meta,
    )
    .with_debug_info(cfg.debug_info)
    .with_lto_mode(cfg.lto_mode)
    .with_cpu_policy(cfg.cpu_policy.clone())
    .with_pgo_mode(cfg.pgo_mode.clone());
    let mock_fallback = VerifiedMlirText::new(String::new());
    let out = llvm_target.compile_in_memory_mlir_module(
        raw_mlir_module(&wrapped_mod),
        MlirDialectPurity::PureLlvmDialect,
        Some(&mock_fallback),
        &req,
    )?;
    let effect_usage = classify_oml_effect_usage(&oml_spec);
    let startup_runtime_mode = classify_oml_startup_runtime_mode(&oml_spec, &slot_paths);
    let ocmx_summary = OcmxSummary::from_exports(
        UpperIdent::new(effective_unit_name.to_owned())?,
        triple.clone(),
        cfg.opt_level,
        ocmx_exports,
    );
    let mut unit_spec = LinkedUnitSpec::from_unit_name_for_target(effective_unit_name, triple);
    unit_spec.unit_name.clone_from(&typed.unit_name);
    Ok(CompiledMlUnit {
        unit_spec,
        object_bytes: out.as_bytes().to_vec(),
        ocmx_summary,
        warnings: typed.warnings.clone(),
        effect_usage,
        startup_runtime_mode,
        wasm_bindings,
    })
}

/// Lowers `typed` to `hloml` and `oml`, eliding dead `pack_module` tuple allocation on leaf units.
///
/// # Arguments
/// * `typed` - Elaborated [`olang_sema::TypedModule`].
/// * `imported` - Imported `.ocmx` table.
/// * `cfg` - [`UnitCodegenConfig`].
///
/// # Returns
/// Triple `(oml_spec, ocmx_exports, leaf_needs_global_slots)`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on `hloml` or `oml` lowering failure.
fn lower_and_optimize_unit_to_oml(
    typed: &olang_sema::TypedModule,
    imported: &ImportedOcmxTable,
    cfg: &UnitCodegenConfig,
) -> OlangResult<(MlirModuleSpec, Vec<OcmxExportSymbol>, bool)> {
    let (mut raw_hloml, mut ocmx_exports) = lower_typed_module_with_ocmx(typed, imported)?;
    let leaf_needs_global_slots =
        cfg.role == UnitLinkRole::ExecutableLeaf && hloml_calls_olang_global(&raw_hloml);
    if cfg.role == UnitLinkRole::ExecutableLeaf {
        ocmx_exports.clear();
        if !leaf_needs_global_slots {
            elide_leaf_entry_pack_module(&mut raw_hloml);
        }
    }
    let hloml_spec = if cfg.opt_level == OptimizationLevel::O0 {
        raw_hloml
    } else {
        optimize_hloml(&raw_hloml)
    };
    if cfg.opaque_mode == OpaqueMode::Opaque {
        ocmx_exports.clear();
    } else if cfg.role == UnitLinkRole::LibraryOrIntermediate {
        refresh_ocmx_exports_from_optimized_hloml(&hloml_spec, &mut ocmx_exports);
    }
    let raw_oml = convert_hloml_to_oml(&hloml_spec)?;
    let oml_spec = if cfg.opt_level == OptimizationLevel::O0 {
        raw_oml
    } else {
        optimize_oml(&raw_oml)
    };
    Ok((oml_spec, ocmx_exports, leaf_needs_global_slots))
}

/// Checks whether any function in `spec` references an `@olang_global_*` module-slot getter.
///
/// # Arguments
/// * `spec` - `hloml` [`MlirModuleSpec`].
///
/// # Returns
/// `true` when at least one `"olang_global_*"` string attribute is present.
fn hloml_calls_olang_global(spec: &MlirModuleSpec) -> bool {
    spec.functions
        .iter()
        .flat_map(|f| f.blocks.iter())
        .flat_map(|b| b.ops.iter())
        .any(|op| {
            matches!(
                op,
                OpKind::Generic { attrs, .. }
                    if attrs.iter().any(|(_, v)| {
                        matches!(v, MlirAttr::Str(s) if s.starts_with("olang_global_"))
                    })
            )
        })
}

/// Replaces the outer `FuncReturn` `hloml.pack_module` in `__entry` with `hloml.const_unit` on leaf units.
///
/// Preserves any inner submodule `hloml.pack_module` operations (`module M = struct ... end`) while
/// eliminating the dead top-level module-export heap allocation on executable leaves.
///
/// # Arguments
/// * `spec` - Mutable `hloml` [`MlirModuleSpec`].
fn elide_leaf_entry_pack_module(spec: &mut MlirModuleSpec) {
    for func in &mut spec.functions {
        if func.sym_name.ends_with("__entry") {
            let ret_id = func
                .blocks
                .iter()
                .flat_map(|blk| blk.ops.iter())
                .find_map(|op| {
                    if let OpKind::FuncReturn { operands } = op {
                        operands.first().map(|v| v.id)
                    } else {
                        None
                    }
                });
            for blk in &mut func.blocks {
                for op in &mut blk.ops {
                    if let OpKind::Generic {
                        op_name,
                        operands,
                        results,
                        ..
                    } = op
                        && op_name == "hloml.pack_module"
                        && results.first().map(|r| r.id) == ret_id
                    {
                        *op_name = String::from("hloml.const_unit");
                        operands.clear();
                    }
                }
            }
        }
    }
}

/// Compiles a single `.ml` implementation into native `.o` object bytes (with unit export wrappers).
///
/// # Arguments
/// * `ml_path` - Source `.ml` path.
/// * `source_text` - UTF-8 OCaml implementation text.
/// * `sema_cfg` - [`SemaConfig`] supplying `-I` search directories and optional `.ocmi` output.
/// * `opt_level` - [`OptimizationLevel`].
/// * `debug_info` - [`DebugInfoMode`].
/// * `triple` - Target [`TargetTriple`].
/// * `ports` - `(fs, mlir_session, llvm_target)` ports.
///
/// # Returns
/// Pair `(LinkedUnitSpec, object_bytes, warnings)`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on frontend, lowering, verification, or codegen failure.
pub fn compile_ml_unit_to_object(
    ml_path: &Path,
    source_text: &str,
    sema_cfg: &SemaConfig,
    opt_level: OptimizationLevel,
    debug_info: DebugInfoMode,
    triple: &TargetTriple,
    ports: (&dyn FsPort, &PersistentMlirSession, &dyn LlvmTargetPort),
) -> OlangResult<(
    LinkedUnitSpec,
    Vec<u8>,
    Vec<olang_sema::checker::SemaDiagnostic>,
)> {
    let compiled = compile_ml_unit_with_ocmx(
        ml_path,
        source_text,
        sema_cfg,
        (opt_level, debug_info, LtoMode::Disabled),
        triple,
        ports,
    )?;
    Ok((compiled.unit_spec, compiled.object_bytes, compiled.warnings))
}

/// Cache profile parameters keying `stdlib` `.ocmi`/`.ocmx`/`.o`/`.obj` and static library archives.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StdlibCacheProfile<'a> {
    /// Optimization level (`O0`..`O3`).
    pub opt_level: OptimizationLevel,
    /// Debug metadata mode (`Disabled`, `DwarfLineTables`, `CodeViewPdb`).
    pub debug_info: DebugInfoMode,
    /// Link-time optimization mode (`Disabled`, `ThinLto`, `FullLto`).
    pub lto_mode: LtoMode,
    /// Target CPU microarchitecture vectorization/atomics policy.
    pub cpu_policy: &'a TargetCpuPolicy,
}

impl StdlibCacheProfile<'_> {
    /// Returns the deterministic debug-info cache slug (`"nodbg"`, `"dwarf"`, or `"codeview"`).
    ///
    /// # Returns
    /// Static debug-info cache token.
    #[must_use]
    pub const fn debug_slug(&self) -> &'static str {
        match self.debug_info {
            DebugInfoMode::Disabled => "nodbg",
            DebugInfoMode::DwarfLineTables => "dwarf",
            DebugInfoMode::CodeViewPdb => "codeview",
        }
    }

    /// Returns the deterministic LTO cache slug (`"nolto"`, `"thinlto"`, or `"fulllto"`).
    ///
    /// # Returns
    /// Static LTO cache token.
    #[must_use]
    pub const fn lto_slug(&self) -> &'static str {
        match self.lto_mode {
            LtoMode::Disabled => "nolto",
            LtoMode::ThinLto => "thinlto",
            LtoMode::FullLto => "fulllto",
        }
    }

    /// Computes the target feature slug disambiguating `WebAssembly` proposal sets in `Stdlib` cache directories.
    ///
    /// # Arguments
    /// * `triple` - Target [`TargetTriple`].
    ///
    /// # Returns
    /// [`WasmFeatureSet::cache_key_token`] on `WebAssembly` targets, or `"host"` on native targets.
    #[must_use]
    pub fn wasm_features_slug(&self, triple: &TargetTriple) -> String {
        if triple.is_wasm() {
            WasmFeatureSet::for_target_and_cpu(triple, self.cpu_policy).cache_key_token()
        } else {
            String::from("host")
        }
    }
}
