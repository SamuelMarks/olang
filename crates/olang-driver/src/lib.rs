// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Top-level `olang` compiler driver, `stdlib` archive builder, and native linker.
//!
//! Orchestrates preprocessing, lexical/AST inspection, `.mli`/`.ml` topological ordering,
//! `hloml -> oml -> llvm` MLIR lowering, LLVM 23 native code generation, `.c` FFI stub
//! compilation, synthetic `@olang_program_entry` startup generation, and system linking
//! exclusively against clean-room `libolang_rt.a` and `stdlib`.

/// `.cmxa` library archive manifests, `.ocmt` binary annotations, `-config` probes, and packaging MLIR stubs.
///
pub mod archive;
/// Strongly typed CLI flag parser (`OlangDriverCommand`, `OlangDriverArgs`, `DriverInput`).
///
pub mod cli;
/// Multi-unit OCaml module dependency DAG extractor and Kahn topological sorter.
///
pub mod dep_graph;
/// Mixed C/OCaml library packager (`olang-mklib` / `ocamlmklib`) and `--install-opam-aliases` installer.
///
pub mod mklib;
/// Port-abstracted Windows MSVC (`vswhere` / Windows SDK) and LLVM 23 COFF (`lld-link` / `llvm-lib`) discovery.
///
pub mod msvc_toolchain;
/// Per-unit dynamic slot wrappers and `@olang_program_entry` (`main`) startup MLIR synthesis.
///
pub mod startup;
/// Relocatable `stdlib/` + `libolang_rt.a`/`olang_rt.lib` discovery and `.ocmi`/`.o`/`.obj` caching.
///
pub mod stdlib_cache;
/// Deterministic `.mjs`, `.d.ts`, and `.wit` `WebAssembly` host bindings generators.
///
pub mod wasm_bindings;
/// `wasm-ld` link builder, `Binaryen` `wasm-opt` (`--asyncify`), Split-DWARF, and Wasm validator.
///
pub mod wasm_postlink;
/// Port-abstracted `WebAssembly` linker, archiver, WASI CRT, `clang`, and `Binaryen` discovery.
///
pub mod wasm_toolchain;

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use olang_codegen::{
    CodegenArtifactKind, CodegenRequest, CrossModuleInlineMode, DebugInfoMode, ImportedOcmxTable,
    Llvm23TargetBackend, LlvmTargetPort, LtoMode, MlirDialectPurity, OcmxArtifactCache,
    OcmxSummary, RtOptionalSubsystem, SourceUnitMetadata, StartupEntrySpec, StartupRuntimeMode,
    WasmStartupCrtMode, WasmStartupEffectsMode, compile_llvm_dialect_module, sha256_payload,
};
use olang_error::{
    OlangError, OlangResult,
    warnings::{OcamlWarningNumber, WarningDisposition},
};
use olang_fc1::{PpxSyntaxKind, load_filtered_source_with_cookies};
use olang_lower_hloml::{
    lower_implementation_to_hloml, lower_interface_to_hloml, lower_typed_module_with_ocmx,
    sanitize_symbol, wasm_ffi::WasmModuleBindingsSpec,
};
use olang_lower_oml::{
    GcRootLoweringMode, hloml_passes::optimize_hloml, hloml_to_oml::convert_hloml_to_oml,
    lower_hloml_spec_to_llvm_dialect_with_mode, lower_hloml_spec_to_oml, oml_passes::optimize_oml,
    oml_to_llvm::convert_oml_to_llvm_in_memory,
};
use olang_mlir::{
    MeliorBackend, MlirBackendPort, PersistentMlirSession, VerifiedMlirText,
    builder::MlirModuleSpec, raw_mlir_module,
};
use olang_opt as _;
use olang_ports::{
    fs::FsPort,
    process::{CommandSpec, OSProcessRunner, ProcessPort},
};
use olang_rt as _;
use olang_sema::{
    SemaAliasDepsMode, SemaConfig, TypedModule, check_implementation, check_interface,
    checker::SemaDiagnostic, cmi::format_sig_body_canonical, emit_verified_cmi,
};
use olang_syntax::{
    lexer::tokenize_and_format,
    parser::{parse_implementation, parse_interface},
    preprocess::{PreprocessConfig, preprocess_source},
    unparse::{parse_and_unparse_implementation, parse_and_unparse_interface},
};
use olang_types::{
    WasmExecModel, WasmFeatureFlag, WasmFeatureSet, WasmOptMode,
    compiler::{
        ArtifactNamingConvention, CCompilerFlavor, DriverOutputKind, MsvcCrtLinkage,
        NativeLinkerFlavor, ObjectContainerFormat, OptimizationLevel, PgoMode, TargetAbiEnv,
        TargetArchFamily, TargetTriple, UpperIdent,
    },
    modes::TimeoutMillis,
    paths::NonEmptyText,
    span::LineNumber,
};

pub use archive::{
    CMXA_MAGIC, CmxaArchiveManifest, CmxaUnitEntry, ConfigMagicStyle, OCMT_MAGIC, OcmtSummary,
    VirtualMliOverlayFs, build_ocaml_config_entries, build_ocaml_config_entries_with_style,
    discover_packed_siblings_in_dirs, find_companion_ocaml_metadata, format_ocaml_config_table,
    format_ocaml_config_table_with_style, inject_packed_child_inits_into_mlir,
    lookup_ocaml_config_var, lookup_ocaml_config_var_with_style, mangle_for_pack_unit_name,
    resolve_compiled_unit_object, resolve_plus_include_dir, resolve_user_cmxa_path,
    resolve_virtual_mli_overlay, rewrite_mlir_spec_for_pack, rewrite_ocmx_exports_for_pack,
    synthesize_embedded_obj_startup_llvm_mlir, synthesize_packed_module_ml_source,
    synthesize_shared_plugin_entry_llvm_mlir,
};
pub use cli::{
    AbsnameMode, ArtifactExtensionStyle, BinAnnotMode, BinAnnotOccurrencesMode, CompanionLibrary,
    CompilerDumpFlags, CustomRuntimeMode, DebugFlagOrigin, DiagnosticColorMode,
    DiagnosticErrorStyle, DriverInput, DriverPersona, DriverProbeQuery, DumpIrFlag,
    ExplicitSourceOverride, FunctionSectionsMode, KeepAsmMode, KeepDocsMode, KeepLocsMode,
    LabelsMode, LinkAllMode, LinkArtifactMode, LinkerOverride, OlangDriverArgs, OlangDriverCommand,
    PervasivesOpenMode, PieLinkMode, PrincipalTypingMode, PrintInferredIntfMode, RectypesMode,
    ShortPathsMode, StdlibLinkMode, StopAfterStage, StrictFormatsMode, StrictSequenceMode,
    SymbolStripMode, TextAnnotMode, ThreadFlagMode, UnboxedTypesPolicy, WasmDwarfSplitMode,
    WasmExportPolicy, WasmWatEmitMode,
};
pub use dep_graph::{
    AliasDepsMode, UnitDepNode, stdlib_build_waves, toposort_unit_waves, toposort_units,
    unit_name_from_path,
};
pub use mklib::{
    MklibCustomMode, MklibDebugMode, MklibFailsafeMode, MklibInput, MklibVerboseMode,
    OlangMklibArgs, OlangMklibCommand, build_mklib_shared_dll_spec, bundle_bytecode_units_to_cma,
    encode_prebuilt_stdlib_cma_bytes, execute_mklib_with_ports, install_opam_aliases,
};
pub use startup::{
    FrametableRegistrationMode, LinkedUnitSpec, UnitWrapperExportsAndCCalls,
    append_unit_export_wrappers, append_unit_export_wrappers_in_memory,
    append_unit_export_wrappers_in_memory_with_c_calls, append_unit_export_wrappers_nested,
    append_unit_export_wrappers_with_mode, collect_nested_slot_paths, dynamic_slot_names,
    extract_oml_c_call_arities, stackmap_symbol_for_triple, synthesize_startup_llvm_mlir,
    synthesize_startup_llvm_mlir_for_target,
    synthesize_startup_llvm_mlir_for_target_with_subsystems,
    synthesize_wasi_crt_reactor_startup_llvm_mlir,
    synthesize_wasi_crt_reactor_startup_llvm_mlir_with_subsystems,
    synthesize_wasm_noop_asyncify_stubs_mlir,
};
pub use stdlib_cache::{
    CompiledMlUnit, DriverToolchainPaths, EffectRuntimeUsage, HOST_TOOLCHAIN_ENV_KEYS, OpaqueMode,
    PreparedStdlib, STDLIB_STAT_INDEX_FILENAME, StdlibCacheProfile, TargetToolchainQuery,
    UnitCodegenConfig, UnitLinkRole, archive_stdlib_objects, classify_oml_effect_usage,
    compile_ml_unit_for_role, compile_ml_unit_to_object, compile_ml_unit_with_config,
    compile_ml_unit_with_config_and_cache, compile_ml_unit_with_ocmx,
    discover_runtime_archive_with, discover_stdlib_dir_fallback,
    discover_stdlib_dir_fallback_with_env, ensure_stdlib_artifacts_with_profile,
    host_toolchain_env, push_target_runtime_lib_candidates,
    refresh_ocmx_exports_from_optimized_hloml, resolve_stdlib_stat_index,
};
pub use wasm_bindings::{
    EmittedWasmBindings, emit_wasm_host_bindings, generate_esm_mjs_source,
    generate_typescript_dts_source, generate_wit_source, merge_wasm_module_bindings,
    sanitize_wit_ident, wasm_profile_label,
};
pub use wasm_postlink::{
    AsyncifyImportCheck, BINARYEN_ASYNCIFY_IMPORTS_ARG, WASM_COMPONENT_VERSION,
    WASM_CORE_V1_VERSION, WASM_MAGIC, WasmAsyncifyPassPolicy, WasmBinaryInspection,
    WasmEffectRetention, WasmLdLinkRequest, WasmStripCoordination, build_wasm_ld_link_spec,
    build_wasm_opt_spec, compute_wat_asyncify_onlylist, desugar_wat_return_calls,
    desugar_wat_return_calls_for_onlylist, emit_wasm_wat_disassembly,
    finalize_postlink_wasm_artifacts, format_binaryen_asyncify_onlylist_arg,
    requires_postlink_asyncify, rewrite_wat_for_binaryen_asyncify, split_wasm_dwarf_sections,
    verify_wasm_binary_sections, wire_wat_asyncify_get_state,
};
pub use wasm_toolchain::{
    CStubRequirement, ResolvedWasmCCompiler, ResolvedWasmToolchain, WasiCrtArtifacts,
    WasmCCompilerPair, WasmDiscoveryRequest, resolve_wasm_toolchain,
};

/// Returns the canonical Cargo package identifier for [`olang_driver`](crate).
///
/// # Returns
/// Static `"olang-driver"` package identifier string.
#[must_use]
pub const fn crate_id() -> &'static str {
    "olang-driver"
}

/// Captured `stdout` and `stderr` diagnostics emitted by [`execute_driver_with_ports`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DriverExecution {
    /// Standard output text (`-version`, `-E`, `-dump-tokens`, `-emit-hloml`, etc.).
    pub stdout: String,
    /// Non-fatal compiler warning lines formatted for standard error.
    pub stderr: String,
}

/// Formats an [`OlangError`] for `olang` standard error output.
///
/// # Arguments
/// * `err` - Driver, frontend, codegen, or linker [`OlangError`].
///
/// # Returns
/// `<file>:<line>:<col>: error: ...` for source errors, or `olang error: ...` otherwise.
#[must_use]
pub fn format_driver_error(err: &OlangError) -> String {
    err.format_compiler_diagnostic()
        .unwrap_or_else(|| format!("olang error: {err}"))
}

/// Initialization state of [`LazyMeliorBackend`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeliorInitState {
    /// `MeliorBackend::new()` has not been invoked (zero IRDL parsing overhead).
    Uninitialized,
    /// `MeliorBackend` was allocated on demand for textual IRDL verification.
    Initialized,
}

/// Demand-initialized [`MlirBackendPort`] wrapper skipping `MeliorBackend::new()` and IRDL parsing
/// unless textual IRDL verification (`-emit-hloml`, `-emit-oml`, `-emit-llvm-dialect`) is requested.
#[derive(Debug, Default)]
pub struct LazyMeliorBackend {
    /// Lazily materialized [`MeliorBackend`] instance.
    inner: Option<MeliorBackend>,
}

impl LazyMeliorBackend {
    /// Creates an uninitialized [`LazyMeliorBackend`] with zero MLIR context or IRDL allocation.
    ///
    /// # Returns
    /// Uninitialized [`LazyMeliorBackend`].
    #[must_use]
    pub const fn new() -> Self {
        Self { inner: None }
    }

    /// Queries whether the underlying [`MeliorBackend`] was materialized.
    ///
    /// # Returns
    /// [`MeliorInitState::Initialized`] if `register_irdl_dialect` ran, or [`MeliorInitState::Uninitialized`].
    #[must_use]
    pub const fn init_state(&self) -> MeliorInitState {
        match &self.inner {
            Some(_) => MeliorInitState::Initialized,
            None => MeliorInitState::Uninitialized,
        }
    }
}

impl MlirBackendPort for LazyMeliorBackend {
    fn register_irdl_dialect(&mut self, dialect_name: &str, irdl_source: &str) -> OlangResult<()> {
        self.inner
            .get_or_insert_with(MeliorBackend::new)
            .register_irdl_dialect(dialect_name, irdl_source)
    }

    fn parse_and_verify(
        &self,
        artifact_name: &str,
        mlir_source: &str,
    ) -> OlangResult<VerifiedMlirText> {
        self.inner.as_ref().map_or_else(
            || {
                Err(OlangError::MlirParse {
                    artifact: artifact_name.to_owned(),
                    diagnostic: String::from("LazyMeliorBackend dialects not yet registered"),
                })
            },
            |backend| backend.parse_and_verify(artifact_name, mlir_source),
        )
    }

    fn build_and_verify_module(
        &self,
        artifact_name: &str,
        module_spec: &MlirModuleSpec,
    ) -> OlangResult<VerifiedMlirText> {
        self.inner.as_ref().map_or_else(
            || {
                Err(OlangError::MlirVerification {
                    artifact: artifact_name.to_owned(),
                    diagnostic: String::from("LazyMeliorBackend dialects not yet registered"),
                })
            },
            |backend| backend.build_and_verify_module(artifact_name, module_spec),
        )
    }

    fn registered_dialects(&self) -> &[String] {
        match &self.inner {
            Some(backend) => backend.registered_dialects(),
            None => &[],
        }
    }
}

/// Bundle of hexagonal infrastructure ports injected into [`execute_driver_with_ports`].
pub struct DriverPorts<'a> {
    /// Filesystem port.
    pub fs: &'a dyn FsPort,
    /// Subprocess runner port (`cc`, `ar`, `-pp`).
    pub runner: &'a dyn ProcessPort,
    /// MLIR 23 textual IRDL verification port (lazily instantiated in production).
    pub mlir_backend: &'a mut dyn MlirBackendPort,
    /// Persistent non-IRDL MLIR 23 context shared across all in-memory unit lowerings.
    pub mlir_session: &'a PersistentMlirSession,
    /// LLVM 23 native codegen port.
    pub llvm_target: &'a dyn LlvmTargetPort,
}

/// Filters [`SemaDiagnostic`] warnings via `args.warning_filters` (`-w` / `-warn-error`).
///
/// Formats emitted diagnostics as `<file>:<line>:<col>: Warning <code>: <msg>` and promotes
/// [`WarningDisposition::FatalError`] warnings to errors.
///
/// # Arguments
/// * `warnings` - Semantic diagnostics emitted for a unit.
/// * `args` - Driver CLI configuration (`-w` / `-warn-error`).
/// * `file` - Source file path for fatal warning promotion.
///
/// # Returns
/// Formatted warning text (empty when all warnings are suppressed).
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `-warn-error` or `-w @N` promotes an active warning to a fatal error.
pub fn process_unit_warnings(
    warnings: &[SemaDiagnostic],
    args: &OlangDriverArgs,
    file: &Path,
) -> OlangResult<String> {
    let mut text = String::new();
    let mut has_fatal = false;
    for w in warnings {
        let code = w
            .warning_number()
            .unwrap_or(OcamlWarningNumber::PARTIAL_MATCH);
        let disp = args.warning_filters.disposition(code);
        match disp {
            WarningDisposition::Suppressed => {}
            WarningDisposition::EmitWarning | WarningDisposition::FatalError => {
                if disp == WarningDisposition::FatalError {
                    has_fatal = true;
                }
                let detail = w
                    .message
                    .split_once("] ")
                    .map_or(w.message.as_str(), |(_, rest)| rest);
                let disp_path = if args.absname_mode == AbsnameMode::CanonicalAbsolute
                    && w.file.is_relative()
                {
                    std::env::current_dir().unwrap_or_default().join(&w.file)
                } else {
                    w.file.clone()
                };
                let warn_tag = match args.color_mode {
                    DiagnosticColorMode::Always => {
                        format!("\x1b[1;33mWarning {}\x1b[0m", code.code())
                    }
                    DiagnosticColorMode::Auto | DiagnosticColorMode::Never => {
                        format!("Warning {}", code.code())
                    }
                };
                let _ = writeln!(
                    text,
                    "{}:{}:{}: {warn_tag}: {detail}",
                    disp_path.display(),
                    w.line,
                    w.column,
                );
            }
        }
    }
    if has_fatal {
        return Err(OlangError::CliUsage {
            tool: "olang",
            message: format!(
                "warning promoted to fatal error in '{}': {}",
                file.display(),
                text.trim()
            ),
        });
    }
    Ok(text)
}

/// Reads and optionally filters (`-pp <cmd>` and `-ppx <cmd>`) a `.ml` or `.mli` source file.
///
/// # Arguments
/// * `path` - Source `.ml` or `.mli` path.
/// * `flavor` - [`SourceFlavor`] (`Impl` vs `Intf`).
/// * `args` - Driver CLI configuration (`-pp`, `-ppx`).
/// * `fs` - [`FsPort`].
/// * `runner` - [`ProcessPort`].
///
/// # Returns
/// UTF-8 source text.
///
/// # Errors
/// Returns [`OlangError`] on file read, `-pp`, or `-ppx` subprocess failure.
fn load_source_with_filters(
    path: &Path,
    flavor: SourceFlavor,
    args: &OlangDriverArgs,
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
) -> OlangResult<String> {
    let ppx_kind = match flavor {
        SourceFlavor::Impl => PpxSyntaxKind::Implementation,
        SourceFlavor::Intf => PpxSyntaxKind::Interface,
    };
    load_filtered_source_with_cookies(
        path,
        ppx_kind,
        args.preprocessor_cmd.as_deref(),
        &args.ppx_cmds,
        &args.ppx_cookies,
        fs,
        runner,
    )
}

/// Resolves the effective [`TargetTriple`] from `args.target_triple` (`--target`) or `llvm_target`.
///
/// # Arguments
/// * `args` - Driver CLI configuration.
/// * `llvm_target` - [`LlvmTargetPort`] queried when `--target` is omitted.
///
/// # Returns
/// Effective [`TargetTriple`].
///
/// # Errors
/// Returns [`OlangError`] if `host_target_triple` fails.
fn resolve_effective_triple(
    args: &OlangDriverArgs,
    llvm_target: &dyn LlvmTargetPort,
) -> OlangResult<TargetTriple> {
    args.target_triple.as_ref().map_or_else(
        || llvm_target.host_target_triple(),
        |explicit| Ok(explicit.clone()),
    )
}

/// Resolves optional [`DriverToolchainPaths`] required by `cmd`, propagating [`OlangError::MsvcToolchainDiscovery`].
///
/// # Arguments
/// * `cmd` - Parsed [`OlangDriverCommand`].
/// * `exe_hint` - Optional running `olang` executable path.
/// * `env` - Environment variable snapshot.
/// * `fs` - [`FsPort`] implementation.
/// * `runner` - [`ProcessPort`] implementation.
/// * `llvm_target` - [`LlvmTargetPort`] queried when `--target` is omitted.
///
/// # Returns
/// `Ok(Some(toolchain))` when discovered, or `Ok(None)` when not required or `stdlib/` is absent.
///
/// # Errors
/// Returns [`OlangError::MsvcToolchainDiscovery`] (or [`OlangError`] from target triple lookup) on failure.
pub fn resolve_driver_toolchain(
    cmd: &OlangDriverCommand,
    exe_hint: Option<&Path>,
    env: &BTreeMap<String, String>,
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
    llvm_target: &dyn LlvmTargetPort,
) -> OlangResult<Option<DriverToolchainPaths>> {
    let args = match cmd {
        OlangDriverCommand::ShowVersion
        | OlangDriverCommand::Probe(DriverProbeQuery::VersionNumber) => {
            return Ok(None);
        }
        OlangDriverCommand::Probe(
            DriverProbeQuery::WhereStdlib
            | DriverProbeQuery::FullConfig { .. }
            | DriverProbeQuery::ConfigVar { .. },
        )
        | OlangDriverCommand::InstallOpamAliases { .. } => {
            return Ok(DriverToolchainPaths::discover(exe_hint, fs).ok());
        }
        OlangDriverCommand::Mklib(mk_cmd) => {
            return match mk_cmd.as_ref() {
                OlangMklibCommand::ShowVersion => Ok(None),
                OlangMklibCommand::Build(_) => {
                    Ok(DriverToolchainPaths::discover(exe_hint, fs).ok())
                }
            };
        }
        OlangDriverCommand::Compile(a) => a,
    };
    let has_c = args
        .inputs
        .iter()
        .any(|i| matches!(i, DriverInput::CSource(_)));
    let needs_native_link_or_c =
        matches!(args.output_kind, DriverOutputKind::NativeExecutable) || has_c;
    let profile = stdlib_cache::RuntimeBuildProfile::from_opt_level(args.opt_level);
    if !needs_native_link_or_c && args.stdlib_mode != StdlibLinkMode::LinkStdlib {
        return Ok(None);
    }
    let triple = resolve_effective_triple(args, llvm_target)?;
    let c_stub_req = if has_c {
        CStubRequirement::RequiresCCompiler
    } else {
        CStubRequirement::NoCStubs
    };
    let query = TargetToolchainQuery {
        exe_hint,
        profile,
        target_triple: &triple,
        lto_mode: args.lto_mode,
        linker_override: args.linker_override,
        wasi_sysroot: args.wasi_sysroot.as_deref(),
        wasm_exec_model: args.wasm_exec_model,
        c_stub_req,
        env,
    };
    match DriverToolchainPaths::discover_for_target(&query, fs, runner) {
        Ok(tc) => Ok(Some(tc)),
        Err(
            err @ (OlangError::MsvcToolchainDiscovery { .. }
            | OlangError::WasmToolchainDiscovery { .. }),
        ) if needs_native_link_or_c => Err(err),
        Err(OlangError::WasmToolchainDiscovery { .. }) => Ok(None),
        Err(_) => Ok(DriverToolchainPaths::discover_with_profile(exe_hint, profile, fs).ok()),
    }
}

/// Executes an [`OlangDriverCommand`] using production host ports (`OSProcessRunner`, `MeliorBackend`, `Llvm23TargetBackend`).
///
/// # Arguments
/// * `cmd` - Validated [`OlangDriverCommand`].
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// [`DriverExecution`] containing `stdout` and `stderr`.
///
/// # Errors
/// Returns [`OlangError`] on frontend, lowering, codegen, toolchain discovery, or native linking failure.
pub fn execute_driver(cmd: &OlangDriverCommand, fs: &dyn FsPort) -> OlangResult<DriverExecution> {
    let runner = OSProcessRunner;
    let mut mlir_backend = LazyMeliorBackend::new();
    let mlir_session = PersistentMlirSession::new();
    let llvm_target = Llvm23TargetBackend::new();
    let exe_path = std::env::current_exe().ok();
    let env = host_toolchain_env();
    let toolchain =
        resolve_driver_toolchain(cmd, exe_path.as_deref(), &env, fs, &runner, &llvm_target)?;
    let mut ports = DriverPorts {
        fs,
        runner: &runner,
        mlir_backend: &mut mlir_backend,
        mlir_session: &mlir_session,
        llvm_target: &llvm_target,
    };
    if let OlangDriverCommand::InstallOpamAliases { bin_dir } = cmd {
        return install_opam_aliases(bin_dir, exe_path.as_deref(), toolchain.as_ref(), &mut ports);
    }
    execute_driver_with_ports(cmd, toolchain.as_ref(), &mut ports)
}

/// Executes an [`OlangDriverCommand`] over injected [`DriverPorts`] and optional [`DriverToolchainPaths`].
///
/// # Arguments
/// * `cmd` - Validated [`OlangDriverCommand`].
/// * `toolchain` - Optional resolved [`DriverToolchainPaths`].
/// * `ports` - Mutable [`DriverPorts`] bundle.
///
/// # Returns
/// [`DriverExecution`] containing `stdout` and `stderr`.
///
/// # Errors
/// Returns [`OlangError`] on frontend, dependency-cycle, C compilation, codegen, or native link failure.
pub fn execute_driver_with_ports(
    cmd: &OlangDriverCommand,
    toolchain: Option<&DriverToolchainPaths>,
    ports: &mut DriverPorts<'_>,
) -> OlangResult<DriverExecution> {
    match cmd {
        OlangDriverCommand::ShowVersion => Ok(DriverExecution {
            stdout: String::from(concat!(
                "olang ",
                env!("CARGO_PKG_VERSION"),
                " (clean-room OCaml 5.5.2 LLVM 23 native compiler)\n"
            )),
            stderr: String::new(),
        }),
        OlangDriverCommand::Probe(probe) => execute_driver_probe(probe, toolchain, ports),
        OlangDriverCommand::Mklib(mk_cmd) => execute_mklib_with_ports(mk_cmd, toolchain, ports),
        OlangDriverCommand::InstallOpamAliases { bin_dir } => {
            install_opam_aliases(bin_dir, None, toolchain, ports)
        }
        OlangDriverCommand::Compile(args) => {
            if let Some(early) = try_execute_early_pipeline_stage(args, toolchain, ports)? {
                return Ok(early);
            }
            match args.output_kind {
                DriverOutputKind::PreprocessedSource
                | DriverOutputKind::TokenDump
                | DriverOutputKind::UnparsedSource
                | DriverOutputKind::CompiledInterface
                | DriverOutputKind::HlomlMlir
                | DriverOutputKind::OmlMlir
                | DriverOutputKind::LlvmDialectMlir => {
                    run_textual_or_cmi_mode(args, toolchain, ports)
                }
                DriverOutputKind::LlvmIrText
                | DriverOutputKind::NativeAssembly
                | DriverOutputKind::NativeObject => run_single_codegen_mode(args, toolchain, ports),
                DriverOutputKind::NativeExecutable => {
                    run_native_link_pipeline(args, toolchain, ports)
                }
            }
        }
    }
}

/// Formats `-dsource`, `-dparsetree`, and `-dtypedtree` debug dumps requested on `args`.
///
/// # Arguments
/// * `args` - [`OlangDriverArgs`].
/// * `src_path` - Source `.ml` or `.mli` path.
/// * `source` - Filtered UTF-8 source text.
/// * `flavor` - [`SourceFlavor`].
/// * `typed` - Optional elaborated [`TypedModule`].
///
/// # Returns
/// Formatted compiler dump lines (empty when no `-d*` flags are active).
///
/// # Errors
/// Returns [`OlangError`] on AST parse failure during `-dsource` or `-dparsetree`.
fn format_requested_compiler_dumps(
    args: &OlangDriverArgs,
    src_path: &Path,
    source: &str,
    flavor: SourceFlavor,
    typed: Option<&TypedModule>,
) -> OlangResult<String> {
    let mut dump = String::new();
    if args.dump_flags.source == DumpIrFlag::Enabled {
        let unparsed = match flavor {
            SourceFlavor::Impl => parse_and_unparse_implementation(src_path, source)?,
            SourceFlavor::Intf => parse_and_unparse_interface(src_path, source)?,
        };
        dump.push_str(unparsed.trim_end_matches('\n'));
        dump.push('\n');
    }
    if args.dump_flags.parsetree == DumpIrFlag::Enabled {
        let summary = match flavor {
            SourceFlavor::Impl => {
                let u = parse_implementation(src_path, source)?;
                format!("parsetree(structure_items={})\n", u.items.len())
            }
            SourceFlavor::Intf => {
                let u = parse_interface(src_path, source)?;
                format!("parsetree(signature_items={})\n", u.items.len())
            }
        };
        dump.push_str(&summary);
    }
    if args.dump_flags.typedtree == DumpIrFlag::Enabled
        && let Some(tm) = typed
    {
        let sig_txt = format_sig_body_canonical(&tm.arena, &tm.sig_body);
        let sym_txt = tm.symbols.format_dump(&tm.arena);
        let _ = writeln!(dump, "typedtree({}):\n{sig_txt}\n{sym_txt}", tm.unit_name);
    }
    Ok(dump)
}

/// Writes `<base_path>.annot` textual type annotations when `-annot` is enabled.
///
/// # Arguments
/// * `args` - [`OlangDriverArgs`].
/// * `base_path` - Base `.cmi` or source path whose extension is replaced with `"annot"`.
/// * `typed` - Elaborated [`TypedModule`].
/// * `fs` - [`FsPort`] implementation.
///
/// # Errors
/// Returns [`OlangError::Io`] if writing `<stem>.annot` fails.
fn maybe_write_text_annot(
    args: &OlangDriverArgs,
    base_path: &Path,
    typed: &TypedModule,
    fs: &dyn FsPort,
) -> OlangResult<()> {
    if args.text_annot == TextAnnotMode::EmitTextAnnot {
        let annot_body = format!(
            "\"{}\"\ntype(\n  {}\n)\n{}\n",
            base_path.display(),
            format_sig_body_canonical(&typed.arena, &typed.sig_body),
            typed.symbols.format_dump(&typed.arena)
        );
        fs.write_bytes(&base_path.with_extension("annot"), annot_body.as_bytes())?;
    }
    Ok(())
}

/// Handles `-stop-after {parsing|typing}` and `-i` (print inferred `.mli`) before LLVM codegen.
///
/// # Arguments
/// * `args` - [`OlangDriverArgs`].
/// * `toolchain` - Optional [`DriverToolchainPaths`].
/// * `ports` - Mutable [`DriverPorts`].
///
/// # Returns
/// `Ok(Some(DriverExecution))` when early stop or `-i` handled the invocation, else `Ok(None)`.
///
/// # Errors
/// Returns [`OlangError`] on lexical, syntax, or semantic failure.
fn try_execute_early_pipeline_stage(
    args: &OlangDriverArgs,
    toolchain: Option<&DriverToolchainPaths>,
    ports: &DriverPorts<'_>,
) -> OlangResult<Option<DriverExecution>> {
    if args.stop_after == StopAfterStage::FullPipeline
        && args.print_inferred_intf == PrintInferredIntfMode::Disabled
    {
        return Ok(None);
    }
    let (src_path, flavor) = require_single_ml_or_mli(args)?;
    let source = load_source_with_filters(src_path, flavor, args, ports.fs, ports.runner)?;
    if args.stop_after == StopAfterStage::Parsing {
        match flavor {
            SourceFlavor::Impl => {
                let _ = parse_implementation(src_path, &source)?;
            }
            SourceFlavor::Intf => {
                let _ = parse_interface(src_path, &source)?;
            }
        }
        let dumps = format_requested_compiler_dumps(args, src_path, &source, flavor, None)?;
        return Ok(Some(DriverExecution {
            stdout: String::new(),
            stderr: dumps,
        }));
    }
    execute_early_typing_or_intf_stage(args, src_path, &source, flavor, toolchain, ports).map(Some)
}

/// Executes `-stop-after typing` and `-i` (print inferred `.mli` signature) after loading `source`.
///
/// # Arguments
/// * `args` - [`OlangDriverArgs`].
/// * `src_path` - Source `.ml` or `.mli` path.
/// * `source` - Loaded UTF-8 source text.
/// * `flavor` - [`SourceFlavor`].
/// * `toolchain` - Optional [`DriverToolchainPaths`].
/// * `ports` - [`DriverPorts`].
///
/// # Returns
/// [`DriverExecution`] carrying optional `-i` `stdout` and warnings/dumps on `stderr`.
///
/// # Errors
/// Returns [`OlangError`] on semantic or file write failure.
fn execute_early_typing_or_intf_stage(
    args: &OlangDriverArgs,
    src_path: &Path,
    source: &str,
    flavor: SourceFlavor,
    toolchain: Option<&DriverToolchainPaths>,
    ports: &DriverPorts<'_>,
) -> OlangResult<DriverExecution> {
    let mut refs = match flavor {
        SourceFlavor::Impl => {
            stdlib_cache::extract_unit_stdlib_refs_ml_with_mode(src_path, source, args.alias_deps)?
        }
        SourceFlavor::Intf => {
            stdlib_cache::extract_unit_stdlib_refs_mli_with_mode(src_path, source, args.alias_deps)?
        }
    };
    let cap = unit_name_from_path(src_path)?;
    insert_opened_module_roots(&cap, args, &mut refs);
    let (inc_dirs, _) = resolve_include_dirs_and_stdlib(args, &refs, toolchain, ports)?;
    let effective_src =
        with_implicit_stdlib_open(src_path, source, flavor, args, &inc_dirs, ports.fs);
    let dot_dir = Path::new(".");
    let default_cmi = src_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(dot_dir)
        .join(format!(
            "{}.{}",
            cap.to_ascii_lowercase(),
            args.artifact_ext_style.cmi_ext()
        ));
    let emit_cmi = (args.output_kind == DriverOutputKind::NativeObject && args.cmi_file.is_none())
        .then(|| {
            args.output_path
                .clone()
                .unwrap_or_else(|| default_cmi.clone())
        });
    let sema_cfg = SemaConfig {
        include_dirs: inc_dirs,
        emit_ocmi_output: emit_cmi,
        alias_deps: sema_alias_mode(args.alias_deps),
        ..SemaConfig::default()
    };
    let typed = typecheck_by_flavor_with_args(
        src_path,
        src_path,
        &effective_src,
        flavor,
        args,
        &sema_cfg,
        ports.fs,
    )?;
    let mut stderr = process_unit_warnings(&typed.warnings, args, src_path)?;
    if sema_cfg.emit_ocmi_output.is_some() {
        let _ = emit_verified_cmi(&typed, src_path, &sema_cfg, Some(ports.fs))?;
    }
    if args.bin_annot == BinAnnotMode::EmitOcmt {
        let cmt_ext = match flavor {
            SourceFlavor::Impl => args.artifact_ext_style.cmt_impl_ext(),
            SourceFlavor::Intf => args.artifact_ext_style.cmt_intf_ext(),
        };
        OcmtSummary::from_typed_module(&typed, src_path)
            .write_to_fs(ports.fs, &default_cmi.with_extension(cmt_ext))?;
    }
    maybe_write_text_annot(args, &default_cmi, &typed, ports.fs)?;
    stderr.push_str(&format_requested_compiler_dumps(
        args,
        src_path,
        source,
        flavor,
        Some(&typed),
    )?);
    let stdout = if args.print_inferred_intf == PrintInferredIntfMode::PrintMliToStdout {
        let s = format_sig_body_canonical(&typed.arena, &typed.sig_body);
        if s.is_empty() { s } else { format!("{s}\n") }
    } else {
        String::new()
    };
    Ok(DriverExecution { stdout, stderr })
}

/// Executes `-vnum`, `-where`, `-config`, and `-config-var <key>` toolchain probes.
///
/// # Arguments
/// * `probe` - [`DriverProbeQuery`] variant.
/// * `toolchain` - Optional resolved [`DriverToolchainPaths`].
/// * `ports` - [`DriverPorts`] bundle.
///
/// # Returns
/// [`DriverExecution`] carrying probe output on `stdout`.
///
/// # Errors
/// Returns [`OlangError`] on unknown `-config-var` keys or host target lookup failure.
fn execute_driver_probe(
    probe: &DriverProbeQuery,
    toolchain: Option<&DriverToolchainPaths>,
    ports: &DriverPorts<'_>,
) -> OlangResult<DriverExecution> {
    let stdout = match probe {
        DriverProbeQuery::VersionNumber => String::from("5.5.2\n"),
        DriverProbeQuery::WhereStdlib => {
            let stdlib_dir = toolchain.map_or_else(
                || discover_stdlib_dir_fallback(None, ports.fs),
                |tc| tc.stdlib_src_dir.clone(),
            );
            format!("{}\n", stdlib_dir.display())
        }
        DriverProbeQuery::FullConfig {
            target_triple,
            magic_style,
        } => {
            let stdlib_dir = toolchain.map_or_else(
                || discover_stdlib_dir_fallback(None, ports.fs),
                |tc| tc.stdlib_src_dir.clone(),
            );
            let triple = match target_triple {
                Some(t) => t.clone(),
                None => ports.llvm_target.host_target_triple()?,
            };
            format_ocaml_config_table_with_style(&stdlib_dir, &triple, *magic_style)
        }
        DriverProbeQuery::ConfigVar {
            key,
            target_triple,
            magic_style,
        } => {
            let stdlib_dir = toolchain.map_or_else(
                || discover_stdlib_dir_fallback(None, ports.fs),
                |tc| tc.stdlib_src_dir.clone(),
            );
            let triple = match target_triple {
                Some(t) => t.clone(),
                None => ports.llvm_target.host_target_triple()?,
            };
            lookup_ocaml_config_var_with_style(key, &stdlib_dir, &triple, *magic_style)?
        }
    };
    Ok(DriverExecution {
        stdout,
        stderr: String::new(),
    })
}

/// Resolves the effective `-I` and `-H` search path list (expanding `+<subdir>`), appending cached `stdlib` `.ocmi`s when enabled.
///
/// # Arguments
/// * `args` - Driver CLI arguments.
/// * `seed_refs` - Referenced external modules for selective `stdlib` `.ocmi` preparation.
/// * `toolchain` - Optional [`DriverToolchainPaths`].
/// * `ports` - [`DriverPorts`] bundle.
///
/// # Returns
/// Pair `(include_dirs, optional_prepared_stdlib)`.
///
/// # Errors
/// Returns [`OlangError`] if `stdlib` `.ocmi`/archive preparation fails.
fn resolve_include_dirs_and_stdlib(
    args: &OlangDriverArgs,
    seed_refs: &BTreeSet<String>,
    toolchain: Option<&DriverToolchainPaths>,
    ports: &DriverPorts<'_>,
) -> OlangResult<(Vec<PathBuf>, Option<PreparedStdlib>)> {
    let has_plus = args
        .include_dirs
        .iter()
        .chain(&args.hidden_include_dirs)
        .any(|p| p.to_string_lossy().starts_with('+'));
    let stdlib_base = toolchain.map_or_else(
        || has_plus.then(|| discover_stdlib_dir_fallback(None, ports.fs)),
        |tc| Some(tc.stdlib_src_dir.clone()),
    );
    let mut dirs: Vec<PathBuf> = args
        .include_dirs
        .iter()
        .chain(&args.hidden_include_dirs)
        .map(|d| resolve_plus_include_dir(d, stdlib_base.as_deref()))
        .collect();
    if args.stdlib_mode == StdlibLinkMode::LinkStdlib
        && let Some(tc) = toolchain
    {
        let mut companions: Vec<CompanionLibrary> = args
            .inputs
            .iter()
            .filter_map(|i| match i {
                DriverInput::CompanionArchive(c) => Some(*c),
                DriverInput::Interface(_)
                | DriverInput::Implementation(_)
                | DriverInput::CSource(_)
                | DriverInput::NativeObject(_)
                | DriverInput::OcamlCompiledUnit(_)
                | DriverInput::LibraryArchive(_)
                | DriverInput::WitInterface(_) => None,
            })
            .collect();
        if args.thread_mode == ThreadFlagMode::SysthreadsEnabled
            && !companions.contains(&CompanionLibrary::Threads)
        {
            companions.push(CompanionLibrary::Threads);
        }
        let triple = resolve_effective_triple(args, ports.llvm_target)?;
        let cache_profile = StdlibCacheProfile {
            opt_level: args.opt_level,
            debug_info: args.effective_debug_info(&triple),
            lto_mode: args.lto_mode,
            cpu_policy: &args.cpu_policy,
        };
        let prep = ensure_stdlib_artifacts_with_profile(
            tc,
            seed_refs,
            &companions,
            &cache_profile,
            &triple,
            (
                ports.fs,
                ports.runner,
                ports.mlir_session,
                ports.llvm_target,
            ),
        )?;
        dirs.push(prep.cmi_dir.clone());
        return Ok((dirs, Some(prep)));
    }
    Ok((dirs, None))
}

/// Writes `text` to `-o <path>` when set, or returns it in `DriverExecution::stdout`.
///
/// # Arguments
/// * `output_path` - Optional `-o` path.
/// * `text` - Generated text artifact.
/// * `stderr` - Accumulated warning stderr.
/// * `fs` - [`FsPort`].
///
/// # Returns
/// [`DriverExecution`].
///
/// # Errors
/// Returns [`OlangError::Io`] if writing `output_path` fails.
fn deliver_text_output(
    output_path: Option<&Path>,
    text: String,
    stderr: String,
    fs: &dyn FsPort,
) -> OlangResult<DriverExecution> {
    if let Some(dest) = output_path {
        fs.write_bytes(dest, text.as_bytes())?;
        Ok(DriverExecution {
            stdout: String::new(),
            stderr,
        })
    } else {
        Ok(DriverExecution {
            stdout: text,
            stderr,
        })
    }
}

/// Extracts `(path, SourceFlavor)` for single-source textual/interface emission modes.
///
/// # Arguments
/// * `args` - Driver CLI arguments.
///
/// # Returns
/// Pair `(source_path, SourceFlavor)`.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if no `.ml` or `.mli` input was supplied.
fn require_single_ml_or_mli(args: &OlangDriverArgs) -> OlangResult<(&Path, SourceFlavor)> {
    for inp in &args.inputs {
        match inp {
            DriverInput::Implementation(p) => return Ok((p.as_path(), SourceFlavor::Impl)),
            DriverInput::Interface(p) => return Ok((p.as_path(), SourceFlavor::Intf)),
            DriverInput::CSource(_)
            | DriverInput::NativeObject(_)
            | DriverInput::OcamlCompiledUnit(_)
            | DriverInput::LibraryArchive(_)
            | DriverInput::WitInterface(_)
            | DriverInput::CompanionArchive(_) => {}
        }
    }
    Err(OlangError::CliUsage {
        tool: "olang",
        message: String::from("requested output mode requires a .ml or .mli source input"),
    })
}

/// Maps [`dep_graph::AliasDepsMode`] to [`SemaAliasDepsMode`].
///
/// # Arguments
/// * `mode` - Driver [`dep_graph::AliasDepsMode`].
///
/// # Returns
/// Corresponding [`SemaAliasDepsMode`].
const fn sema_alias_mode(mode: AliasDepsMode) -> SemaAliasDepsMode {
    match mode {
        AliasDepsMode::TrackAliasDeps => SemaAliasDepsMode::TrackAliasDeps,
        AliasDepsMode::NoAliasDeps => SemaAliasDepsMode::NoAliasDeps,
    }
}

/// Source unit kind selector avoiding raw `bool` flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SourceFlavor {
    /// `.ml` implementation unit.
    Impl,
    /// `.mli` interface unit.
    Intf,
}

/// Appends root module names from `args.opened_modules` (`-open <Module>`) excluding `self_unit`.
///
/// # Arguments
/// * `self_unit` - Capitalized name of the compilation unit being compiled.
/// * `args` - Driver CLI configuration.
/// * `deps` - Mutable dependency/seed module set.
fn insert_opened_module_roots(
    self_unit: &str,
    args: &OlangDriverArgs,
    deps: &mut BTreeSet<String>,
) {
    for opened in &args.opened_modules {
        let root = opened.split('.').next().unwrap_or(opened.as_str());
        if root != self_unit {
            deps.insert(root.to_owned());
        }
    }
}

/// Builds the synthesized prelude prefix (`[@@@ocaml.warning ...]`, `open Stdlib`, and `-open <Module>`).
///
/// # Arguments
/// * `self_unit` - Capitalized name of the unit being compiled.
/// * `flavor` - [`SourceFlavor`] (`Impl` vs `Intf`).
/// * `args` - Driver CLI configuration.
/// * `inc_dirs` - Active `.ocmi` search directories.
/// * `fs` - [`FsPort`] used to check for `stdlib.ocmi`.
///
/// # Returns
/// Synthesized prelude lines (empty when no implicit opens or `-w` attributes apply).
fn build_driver_prelude_lines(
    self_unit: &str,
    flavor: SourceFlavor,
    args: &OlangDriverArgs,
    inc_dirs: &[PathBuf],
    fs: &dyn FsPort,
) -> String {
    let term = match flavor {
        SourceFlavor::Impl => ";;",
        SourceFlavor::Intf => "",
    };
    let mut prefix = String::new();
    for w_spec in &args.warning_specs_ordered {
        let sema_spec = w_spec.replace('@', "+").replace('"', "");
        let _ = writeln!(prefix, "[@@@ocaml.warning \"{sema_spec}\"]{term}");
    }
    if args.stdlib_mode == StdlibLinkMode::LinkStdlib
        && args.pervasives_mode == PervasivesOpenMode::ImplicitStdlibOpen
        && inc_dirs
            .iter()
            .any(|d| fs.exists(&d.join("stdlib.ocmi")) || fs.exists(&d.join("stdlib.cmi")))
    {
        let _ = writeln!(prefix, "open Stdlib{term}");
    }
    for m in &args.opened_modules {
        if m != self_unit {
            let _ = writeln!(prefix, "open {m}{term}");
        }
    }
    prefix
}

/// Prepends `[@@@ocaml.warning ...]`, `open Stdlib`, and repeatable `-open <Module>` items while preserving
/// `# 1 "<path>"` line locations.
///
/// # Arguments
/// * `src_path` - Source `.ml` or `.mli` path.
/// * `source` - Loaded UTF-8 source text.
/// * `flavor` - [`SourceFlavor`].
/// * `args` - Driver CLI configuration.
/// * `inc_dirs` - Active `-I` `.ocmi` search directories.
/// * `fs` - [`FsPort`] used to check for `stdlib.ocmi`.
///
/// # Returns
/// Source text with implicit pervasive `open Stdlib` and `-open` directives.
fn with_implicit_stdlib_open(
    src_path: &Path,
    source: &str,
    flavor: SourceFlavor,
    args: &OlangDriverArgs,
    inc_dirs: &[PathBuf],
    fs: &dyn FsPort,
) -> String {
    let self_unit = unit_name_from_path(src_path).unwrap_or_default();
    let prefix = build_driver_prelude_lines(&self_unit, flavor, args, inc_dirs, fs);
    if prefix.is_empty() {
        return source.to_owned();
    }
    let clean_path = src_path.display().to_string().replace('"', "");
    format!("{prefix}# 1 \"{clean_path}\"\n{source}")
}

/// Executes `-E`, `-dump-tokens`, `-fdebug-unparse`, `-emit-cmi`, `-emit-hloml`, `-emit-oml`, and `-emit-llvm-dialect`.
///
/// # Arguments
/// * `args` - Driver CLI configuration.
/// * `toolchain` - Optional [`DriverToolchainPaths`].
/// * `ports` - Mutable [`DriverPorts`].
///
/// # Returns
/// [`DriverExecution`].
///
/// # Errors
/// Returns [`OlangError`] on frontend or MLIR lowering failure.
fn run_textual_or_cmi_mode(
    args: &OlangDriverArgs,
    toolchain: Option<&DriverToolchainPaths>,
    ports: &mut DriverPorts<'_>,
) -> OlangResult<DriverExecution> {
    let (src_path, flavor) = require_single_ml_or_mli(args)?;
    let source = load_source_with_filters(src_path, flavor, args, ports.fs, ports.runner)?;

    match args.output_kind {
        DriverOutputKind::PreprocessedSource => {
            let pp = preprocess_source(src_path, &source, &PreprocessConfig::default(), None)?;
            return deliver_text_output(
                args.output_path.as_deref(),
                pp.text,
                String::new(),
                ports.fs,
            );
        }
        DriverOutputKind::TokenDump => {
            let tok = tokenize_and_format(src_path, &source)?;
            return deliver_text_output(args.output_path.as_deref(), tok, String::new(), ports.fs);
        }
        DriverOutputKind::UnparsedSource => {
            let unparsed = match flavor {
                SourceFlavor::Impl => parse_and_unparse_implementation(src_path, &source)?,
                SourceFlavor::Intf => parse_and_unparse_interface(src_path, &source)?,
            };
            return deliver_text_output(
                args.output_path.as_deref(),
                unparsed,
                String::new(),
                ports.fs,
            );
        }
        DriverOutputKind::CompiledInterface
        | DriverOutputKind::HlomlMlir
        | DriverOutputKind::OmlMlir
        | DriverOutputKind::LlvmDialectMlir
        | DriverOutputKind::LlvmIrText
        | DriverOutputKind::NativeAssembly
        | DriverOutputKind::NativeObject
        | DriverOutputKind::NativeExecutable => {}
    }

    run_sema_or_mlir_text_mode(args, src_path, &source, flavor, toolchain, ports)
}

/// Executes `-emit-cmi`, `-emit-hloml`, `-emit-oml`, and `-emit-llvm-dialect` after syntax loading.
///
/// # Arguments
/// * `args` - Driver CLI configuration.
/// * `src_path` - Source `.ml` or `.mli` path.
/// * `source` - Preprocessed UTF-8 source text.
/// * `flavor` - [`SourceFlavor`].
/// * `toolchain` - Optional [`DriverToolchainPaths`].
/// * `ports` - Mutable [`DriverPorts`].
///
/// # Returns
/// [`DriverExecution`].
///
/// # Errors
/// Returns [`OlangError`] on semantic or MLIR lowering failure.
fn run_sema_or_mlir_text_mode(
    args: &OlangDriverArgs,
    src_path: &Path,
    source: &str,
    flavor: SourceFlavor,
    toolchain: Option<&DriverToolchainPaths>,
    ports: &mut DriverPorts<'_>,
) -> OlangResult<DriverExecution> {
    let mut refs = match flavor {
        SourceFlavor::Impl => {
            stdlib_cache::extract_unit_stdlib_refs_ml_with_mode(src_path, source, args.alias_deps)?
        }
        SourceFlavor::Intf => {
            stdlib_cache::extract_unit_stdlib_refs_mli_with_mode(src_path, source, args.alias_deps)?
        }
    };
    let self_unit = unit_name_from_path(src_path).unwrap_or_default();
    insert_opened_module_roots(&self_unit, args, &mut refs);
    let (inc_dirs, _) = resolve_include_dirs_and_stdlib(args, &refs, toolchain, ports)?;
    let effective_src =
        with_implicit_stdlib_open(src_path, source, flavor, args, &inc_dirs, ports.fs);
    let sema_cfg = SemaConfig {
        include_dirs: inc_dirs,
        emit_ocmi_output: (args.output_kind == DriverOutputKind::CompiledInterface)
            .then(|| args.output_path.clone())
            .flatten(),
        alias_deps: sema_alias_mode(args.alias_deps),
        ..SemaConfig::default()
    };

    if args.output_kind == DriverOutputKind::CompiledInterface {
        let typed = typecheck_by_flavor_with_args(
            src_path,
            src_path,
            &effective_src,
            flavor,
            args,
            &sema_cfg,
            ports.fs,
        )?;
        let warn_s = process_unit_warnings(&typed.warnings, args, src_path)?;
        let mut cmi_txt = emit_verified_cmi(&typed, src_path, &sema_cfg, Some(ports.fs))?;
        if args.bin_annot == BinAnnotMode::EmitOcmt
            && let Some(ref cmi_dest) = sema_cfg.emit_ocmi_output
        {
            let cmt_ext = match flavor {
                SourceFlavor::Impl => args.artifact_ext_style.cmt_impl_ext(),
                SourceFlavor::Intf => args.artifact_ext_style.cmt_intf_ext(),
            };
            OcmtSummary::from_typed_module(&typed, src_path)
                .write_to_fs(ports.fs, &cmi_dest.with_extension(cmt_ext))?;
        }
        cmi_txt.push('\n');
        return Ok(DriverExecution {
            stdout: cmi_txt,
            stderr: warn_s,
        });
    }

    if args.output_kind == DriverOutputKind::HlomlMlir {
        let (verified, warnings) = match flavor {
            SourceFlavor::Impl => lower_implementation_to_hloml(
                src_path,
                &effective_src,
                &sema_cfg,
                Some(ports.fs),
                ports.mlir_backend,
            )?,
            SourceFlavor::Intf => lower_interface_to_hloml(
                src_path,
                &effective_src,
                &sema_cfg,
                Some(ports.fs),
                ports.mlir_backend,
            )?,
        };
        let warn_s = process_unit_warnings(&warnings, args, src_path)?;
        return deliver_text_output(
            args.output_path.as_deref(),
            verified.as_str().to_owned(),
            warn_s,
            ports.fs,
        );
    }

    emit_oml_or_llvm_dialect_text(args, src_path, &effective_src, flavor, &sema_cfg, ports)
}

/// Lowers and delivers textual `-emit-oml` or `-emit-llvm-dialect` MLIR output.
///
/// # Arguments
/// * `args` - Driver CLI configuration.
/// * `src_path` - Source `.ml` or `.mli` path.
/// * `effective_src` - Preprocessed UTF-8 source text with implicit opens.
/// * `flavor` - [`SourceFlavor`].
/// * `sema_cfg` - [`SemaConfig`].
/// * `ports` - Mutable [`DriverPorts`].
///
/// # Returns
/// [`DriverExecution`].
///
/// # Errors
/// Returns [`OlangError`] on semantic or MLIR lowering failure.
fn emit_oml_or_llvm_dialect_text(
    args: &OlangDriverArgs,
    src_path: &Path,
    effective_src: &str,
    flavor: SourceFlavor,
    sema_cfg: &SemaConfig,
    ports: &mut DriverPorts<'_>,
) -> OlangResult<DriverExecution> {
    let typed = typecheck_by_flavor_with_args(
        src_path,
        src_path,
        effective_src,
        flavor,
        args,
        sema_cfg,
        ports.fs,
    )?;
    let warn_s = process_unit_warnings(&typed.warnings, args, src_path)?;
    let effective_triple = resolve_effective_triple(args, ports.llvm_target).ok();
    let referenced_units: BTreeSet<String> = typed.external_modules.keys().cloned().collect();
    let ocmx_cache = OcmxArtifactCache::new();
    let imported = match args.opaque_mode {
        OpaqueMode::Opaque => ImportedOcmxTable::default(),
        OpaqueMode::StandardCrossModule => ocmx_cache.load_referenced_units(
            &sema_cfg.include_dirs,
            &referenced_units,
            ports.fs,
            effective_triple.as_ref(),
            CrossModuleInlineMode::from_opt_level(args.opt_level),
        )?,
    };
    let (hloml_spec, _) = lower_typed_module_with_ocmx(&typed, &imported)?;
    let verified = if args.output_kind == DriverOutputKind::OmlMlir {
        lower_hloml_spec_to_oml(&typed.unit_name, &hloml_spec, ports.mlir_backend)?
    } else {
        let gc_mode = effective_triple.as_ref().map_or(
            GcRootLoweringMode::StatepointStackmaps,
            GcRootLoweringMode::default_for_target,
        );
        lower_hloml_spec_to_llvm_dialect_with_mode(
            &typed.unit_name,
            &hloml_spec,
            gc_mode,
            ports.mlir_backend,
        )?
    };
    deliver_text_output(
        args.output_path.as_deref(),
        verified.as_str().to_owned(),
        warn_s,
        ports.fs,
    )
}

/// Type-checks `logical_path` (backed by `raw_path` for `-cmi-file` / `-intf-suffix` overlays) as `.ml` or `.mli`.
///
/// # Arguments
/// * `logical_path` - Logical `.ml` or `.mli` path naming the unit.
/// * `raw_path` - Physical input path on `fs`.
/// * `source` - UTF-8 source text.
/// * `flavor` - [`SourceFlavor`].
/// * `args` - Driver CLI configuration (`-cmi-file`, `-intf-suffix`).
/// * `sema_cfg` - [`SemaConfig`].
/// * `fs` - [`FsPort`].
///
/// # Returns
/// Elaborated [`TypedModule`].
///
/// # Errors
/// Returns [`OlangError`] on frontend or semantic failure.
fn typecheck_by_flavor_with_args(
    logical_path: &Path,
    raw_path: &Path,
    source: &str,
    flavor: SourceFlavor,
    args: &OlangDriverArgs,
    sema_cfg: &SemaConfig,
    fs: &dyn FsPort,
) -> OlangResult<TypedModule> {
    match flavor {
        SourceFlavor::Intf => check_interface(logical_path, source, sema_cfg, Some(fs)),
        SourceFlavor::Impl => {
            let self_unit = unit_name_from_path(logical_path).unwrap_or_default();
            let intf_prelude = build_driver_prelude_lines(
                &self_unit,
                SourceFlavor::Intf,
                args,
                &sema_cfg.include_dirs,
                fs,
            );
            if let Some((v_mli, v_text)) =
                resolve_virtual_mli_overlay(logical_path, raw_path, args, &intf_prelude, fs)?
            {
                let mut eff_cfg = sema_cfg.clone();
                if eff_cfg.include_dirs.is_empty() {
                    let dot_dir = Path::new(".");
                    let parent_dir = logical_path
                        .parent()
                        .filter(|p| !p.as_os_str().is_empty())
                        .unwrap_or(dot_dir);
                    eff_cfg.include_dirs.push(parent_dir.to_path_buf());
                }
                let overlay = VirtualMliOverlayFs::new(fs, v_mli, v_text);
                check_implementation(logical_path, source, &eff_cfg, Some(&overlay))
            } else {
                check_implementation(logical_path, source, sema_cfg, Some(fs))
            }
        }
    }
}

/// Compiles a `.c` FFI stub file into `out_obj` via POSIX `cc` or Windows `cl.exe` / `clang-cl.exe`.
///
/// # Arguments
/// * `c_path` - Input `.c` source path.
/// * `out_obj` - Destination `.o` / `.obj` object path.
/// * `args` - Driver CLI configuration (`opt_level`, `debug_info`, `lto_mode`, `msvc_crt`).
/// * `triple` - Resolved target [`TargetTriple`].
/// * `toolchain` - Optional [`DriverToolchainPaths`] providing C compiler and `include/` paths.
/// * `runner` - [`ProcessPort`].
///
/// # Errors
/// Returns [`OlangError::NativeLink`] if C stub compilation exits non-zero.
pub fn compile_c_stub_to_object(
    c_path: &Path,
    out_obj: &Path,
    args: &OlangDriverArgs,
    triple: &TargetTriple,
    toolchain: Option<&DriverToolchainPaths>,
    runner: &dyn ProcessPort,
) -> OlangResult<()> {
    let spec = build_c_stub_compile_spec(c_path, out_obj, args, triple, toolchain);
    let out = runner.run_command(&spec)?;
    if !out.exit_code.is_success() {
        return Err(OlangError::NativeLink {
            executable: out_obj.to_path_buf(),
            reason: format!(
                "C stub compilation failed for '{}' (exit {}): {}",
                c_path.display(),
                out.exit_code.raw_code(),
                out.stderr_utf8()?
            ),
        });
    }
    Ok(())
}

/// Builds the [`CommandSpec`] compiling `c_path` into `out_obj` for `PosixCc`, `MsvcCl`, or `ClangCl`.
///
/// # Arguments
/// * `c_path` - Input `.c` source path.
/// * `out_obj` - Destination `.o` / `.obj` object path.
/// * `args` - Driver CLI configuration.
/// * `triple` - Target [`TargetTriple`].
/// * `toolchain` - Optional [`DriverToolchainPaths`].
///
/// # Returns
/// Configured C compiler [`CommandSpec`].
#[must_use]
pub fn build_c_stub_compile_spec(
    c_path: &Path,
    out_obj: &Path,
    args: &OlangDriverArgs,
    triple: &TargetTriple,
    toolchain: Option<&DriverToolchainPaths>,
) -> CommandSpec {
    let (cc_bin, cc_args) = toolchain.map_or_else(
        || {
            let mut base = vec![
                OsString::from("-c"),
                OsString::from("-fPIC"),
                OsString::from(args.opt_level.as_cli_flag()),
            ];
            for opt in &args.ccopts {
                base.push(OsString::from(opt));
            }
            base.push(c_path.as_os_str().to_owned());
            base.push(OsString::from("-o"));
            base.push(out_obj.as_os_str().to_owned());
            (PathBuf::from("cc"), base)
        },
        |tc| {
            let (flavor, bin) = if tc.c_compiler.0 == CCompilerFlavor::PosixCc {
                (CCompilerFlavor::PosixCc, tc.cc_bin.clone())
            } else {
                tc.c_compiler.clone()
            };
            let v = match flavor {
                CCompilerFlavor::MsvcCl | CCompilerFlavor::ClangCl => {
                    build_msvc_cl_args(c_path, out_obj, flavor, args, triple, tc)
                }
                CCompilerFlavor::WasiClang | CCompilerFlavor::FreestandingWasmClang => {
                    build_wasm_clang_args(c_path, out_obj, flavor, args, triple, tc)
                }
                CCompilerFlavor::PosixCc => {
                    let mut posix = vec![
                        OsString::from("-c"),
                        OsString::from("-fPIC"),
                        OsString::from(args.opt_level.as_cli_flag()),
                        OsString::from("-I"),
                        tc.rt_include_dir.as_os_str().to_owned(),
                    ];
                    for opt in &args.ccopts {
                        posix.push(OsString::from(opt));
                    }
                    posix.push(c_path.as_os_str().to_owned());
                    posix.push(OsString::from("-o"));
                    posix.push(out_obj.as_os_str().to_owned());
                    posix
                }
            };
            (bin, v)
        },
    );
    CommandSpec {
        binary: cc_bin,
        args: cc_args,
        working_dir: None,
        env: host_toolchain_env(),
        timeout: TimeoutMillis::ONE_HUNDRED_TWENTY_SECONDS,
    }
}

/// Builds `cl.exe` / `clang-cl.exe` flags (`/nologo /c /TC /std:c17 /utf-8 /MD /O2 /Oi /Ot /Gy /Gw /Zc:inline /Z7 /Fo`).
///
/// # Arguments
/// * `c_path` - Input `.c` source path.
/// * `out_obj` - Destination `.obj` path.
/// * `flavor` - [`CCompilerFlavor`] (`MsvcCl` or `ClangCl`).
/// * `args` - Driver CLI configuration.
/// * `triple` - Target [`TargetTriple`].
/// * `tc` - Resolved [`DriverToolchainPaths`].
///
/// # Returns
/// Ordered `OsString` argument vector.
fn build_msvc_cl_args(
    c_path: &Path,
    out_obj: &Path,
    flavor: CCompilerFlavor,
    args: &OlangDriverArgs,
    triple: &TargetTriple,
    tc: &DriverToolchainPaths,
) -> Vec<OsString> {
    let mut v = vec![
        OsString::from("/nologo"),
        OsString::from("/c"),
        OsString::from("/TC"),
        OsString::from("/std:c17"),
        OsString::from("/utf-8"),
        OsString::from(args.msvc_crt.cl_flag()),
    ];
    match args.opt_level {
        OptimizationLevel::O0 => v.push(OsString::from("/Od")),
        OptimizationLevel::O1 => v.push(OsString::from("/O1")),
        OptimizationLevel::O2 | OptimizationLevel::O3 => {
            for flag in ["/O2", "/Oi", "/Ot", "/Gy", "/Gw", "/Zc:inline"] {
                v.push(OsString::from(flag));
            }
        }
    }
    if args.effective_debug_info(triple) == DebugInfoMode::CodeViewPdb {
        v.push(OsString::from("/Z7"));
    }
    if flavor == CCompilerFlavor::ClangCl {
        match args.lto_mode {
            LtoMode::Disabled => {}
            LtoMode::ThinLto => v.push(OsString::from("/clang:-flto=thin")),
            LtoMode::FullLto => v.push(OsString::from("/clang:-flto=full")),
        }
    }
    let mut rt_inc = OsString::from("/I");
    rt_inc.push(tc.rt_include_dir.as_os_str());
    v.push(rt_inc);
    for inc in &tc.msvc_include_dirs {
        let mut flag = OsString::from("/I");
        flag.push(inc.as_os_str());
        v.push(flag);
    }
    for opt in &args.ccopts {
        v.push(OsString::from(opt));
    }
    v.push(c_path.as_os_str().to_owned());
    let mut fo = OsString::from("/Fo");
    fo.push(out_obj.as_os_str());
    v.push(fo);
    v
}

/// Builds LLVM `clang` cross-compilation flags for `WasiClang` and `FreestandingWasmClang` `.c` FFI stubs.
///
/// # Arguments
/// * `c_path` - Input `.c` source path.
/// * `out_obj` - Destination `.o` object path.
/// * `flavor` - [`CCompilerFlavor`] (`WasiClang` or `FreestandingWasmClang`).
/// * `args` - Driver CLI configuration.
/// * `triple` - Target [`TargetTriple`].
/// * `tc` - Resolved [`DriverToolchainPaths`].
///
/// # Returns
/// Ordered `OsString` argument vector for `clang`.
fn build_wasm_clang_args(
    c_path: &Path,
    out_obj: &Path,
    flavor: CCompilerFlavor,
    args: &OlangDriverArgs,
    triple: &TargetTriple,
    tc: &DriverToolchainPaths,
) -> Vec<OsString> {
    let mut v = vec![
        OsString::from("-c"),
        OsString::from(format!("--target={}", triple.as_str())),
        OsString::from(args.opt_level.as_cli_flag()),
        OsString::from("-msimd128"),
        OsString::from("-mtail-call"),
        OsString::from("-mbulk-memory"),
    ];
    let features = WasmFeatureSet::for_target_and_cpu(triple, &args.cpu_policy);
    if features.contains(WasmFeatureFlag::RelaxedSimd) {
        v.push(OsString::from("-mrelaxed-simd"));
    }
    if features.contains(WasmFeatureFlag::Atomics) {
        v.push(OsString::from("-matomics"));
    }
    if args.effective_debug_info(triple) == DebugInfoMode::DwarfLineTables {
        v.push(OsString::from("-gdwarf-4"));
    }
    match args.lto_mode {
        LtoMode::Disabled => {}
        LtoMode::ThinLto => v.push(OsString::from("-flto=thin")),
        LtoMode::FullLto => v.push(OsString::from("-flto=full")),
    }
    if flavor == CCompilerFlavor::WasiClang {
        if let Some(sr) = tc.wasi_crt.wasi_sysroot_dir.as_deref() {
            v.push(OsString::from(format!("--sysroot={}", sr.display())));
        }
    } else {
        v.push(OsString::from("-ffreestanding"));
        v.push(OsString::from("-nostdlib"));
        if let Some(res_inc) = tc.clang_resource_include_dir.as_deref() {
            v.push(OsString::from("-isystem"));
            v.push(res_inc.as_os_str().to_owned());
        }
    }
    v.push(OsString::from("-I"));
    v.push(tc.rt_include_dir.as_os_str().to_owned());
    for opt in &args.ccopts {
        v.push(OsString::from(opt));
    }
    v.push(c_path.as_os_str().to_owned());
    v.push(OsString::from("-o"));
    v.push(out_obj.as_os_str().to_owned());
    v
}

/// Executes `-emit-llvm` (`.ll`), `-S` (`.s`/`.asm`), and `-c` (`.o`/`.obj` / `.ocmi` separate compilation).
///
/// # Arguments
/// * `args` - Driver CLI configuration.
/// * `toolchain` - Optional [`DriverToolchainPaths`].
/// * `ports` - [`DriverPorts`] bundle.
///
/// # Returns
/// [`DriverExecution`].
///
/// # Errors
/// Returns [`OlangError`] on frontend, C compilation, or LLVM codegen failure.
fn run_single_codegen_mode(
    args: &OlangDriverArgs,
    toolchain: Option<&DriverToolchainPaths>,
    ports: &DriverPorts<'_>,
) -> OlangResult<DriverExecution> {
    if args.output_kind == DriverOutputKind::NativeObject
        && let Some(DriverInput::CSource(c_path)) = args.inputs.first()
    {
        let triple = resolve_effective_triple(args, ports.llvm_target)?;
        let naming = ArtifactNamingConvention::for_object_format(triple.object_format());
        let out_obj = args
            .output_path
            .clone()
            .unwrap_or_else(|| c_path.with_extension(naming.object_extension()));
        compile_c_stub_to_object(c_path, &out_obj, args, &triple, toolchain, ports.runner)?;
        return Ok(DriverExecution::default());
    }

    let (src_path, flavor) = require_single_ml_or_mli(args)?;
    let source = load_source_with_filters(src_path, flavor, args, ports.fs, ports.runner)?;
    let out_is_cmx = args
        .output_path
        .as_ref()
        .and_then(|p| p.extension())
        .is_some_and(|e| e.eq_ignore_ascii_case("cmx") || e.eq_ignore_ascii_case("ocmx"));
    let logical_path = if args.output_kind == DriverOutputKind::NativeObject
        && (args.explicit_source_override == ExplicitSourceOverride::ExplicitImplOrIntf
            || out_is_cmx)
    {
        args.output_path.as_ref().map_or_else(
            || src_path.to_path_buf(),
            |op| {
                op.with_extension(match flavor {
                    SourceFlavor::Impl => "ml",
                    SourceFlavor::Intf => "mli",
                })
            },
        )
    } else {
        src_path.to_path_buf()
    };
    let mut refs = match flavor {
        SourceFlavor::Impl => stdlib_cache::extract_unit_stdlib_refs_ml_with_mode(
            &logical_path,
            &source,
            args.alias_deps,
        )?,
        SourceFlavor::Intf => stdlib_cache::extract_unit_stdlib_refs_mli_with_mode(
            &logical_path,
            &source,
            args.alias_deps,
        )?,
    };
    let cap = unit_name_from_path(&logical_path)?;
    insert_opened_module_roots(&cap, args, &mut refs);
    let (inc_dirs, _) = resolve_include_dirs_and_stdlib(args, &refs, toolchain, ports)?;
    let effective_src =
        with_implicit_stdlib_open(&logical_path, &source, flavor, args, &inc_dirs, ports.fs);
    let dot_dir = Path::new(".");
    let default_cmi = logical_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(dot_dir)
        .join(format!(
            "{}.{}",
            cap.to_ascii_lowercase(),
            args.artifact_ext_style.cmi_ext()
        ));

    if flavor == SourceFlavor::Intf && args.output_kind == DriverOutputKind::NativeObject {
        return emit_single_intf_cmi_artifact(
            args,
            (src_path, &logical_path),
            (&source, &effective_src),
            inc_dirs,
            default_cmi,
            ports.fs,
        );
    }

    emit_single_unit_llvm_artifact(
        args,
        (src_path, &logical_path),
        &effective_src,
        flavor,
        inc_dirs,
        &default_cmi,
        ports,
    )
}

/// Type-checks a single `.mli` interface under `-c` and emits `.cmi`/`.ocmi` + optional `.cmti`/`.annot`.
///
/// # Arguments
/// * `args` - Driver CLI configuration.
/// * `src_paths` - `(raw_src_path, logical_path)` pair.
/// * `sources` - `(raw_source, effective_src)` pair.
/// * `inc_dirs` - Resolved `-I` directories.
/// * `default_cmi` - Default `.cmi`/`.ocmi` destination path.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// [`DriverExecution`] carrying warnings and optional compiler dumps.
///
/// # Errors
/// Returns [`OlangError`] on interface typechecking or serialization failure.
fn emit_single_intf_cmi_artifact(
    args: &OlangDriverArgs,
    src_paths: (&Path, &Path),
    sources: (&str, &str),
    inc_dirs: Vec<PathBuf>,
    default_cmi: PathBuf,
    fs: &dyn FsPort,
) -> OlangResult<DriverExecution> {
    let (src_path, logical_path) = src_paths;
    let (source, effective_src) = sources;
    let cmi_dest = args.output_path.clone().unwrap_or(default_cmi);
    let sema_cfg = SemaConfig {
        include_dirs: inc_dirs,
        emit_ocmi_output: Some(cmi_dest.clone()),
        alias_deps: sema_alias_mode(args.alias_deps),
        ..SemaConfig::default()
    };
    let typed = check_interface(logical_path, effective_src, &sema_cfg, Some(fs))?;
    let mut warn_s = process_unit_warnings(&typed.warnings, args, src_path)?;
    let _ = emit_verified_cmi(&typed, logical_path, &sema_cfg, Some(fs))?;
    if args.bin_annot == BinAnnotMode::EmitOcmt {
        OcmtSummary::from_typed_module(&typed, src_path).write_to_fs(
            fs,
            &cmi_dest.with_extension(args.artifact_ext_style.cmt_intf_ext()),
        )?;
    }
    maybe_write_text_annot(args, &cmi_dest, &typed, fs)?;
    warn_s.push_str(&format_requested_compiler_dumps(
        args,
        src_path,
        source,
        SourceFlavor::Intf,
        Some(&typed),
    )?);
    Ok(DriverExecution {
        stdout: String::new(),
        stderr: warn_s,
    })
}

/// Maps [`DriverOutputKind`] to [`CodegenArtifactKind`] for single-unit LLVM codegen.
///
/// # Arguments
/// * `kind` - Requested [`DriverOutputKind`].
///
/// # Returns
/// Corresponding [`CodegenArtifactKind`].
const fn codegen_artifact_for_driver_output(kind: DriverOutputKind) -> CodegenArtifactKind {
    match kind {
        DriverOutputKind::LlvmIrText => CodegenArtifactKind::LlvmIrText,
        DriverOutputKind::NativeAssembly => CodegenArtifactKind::TargetAssembly,
        DriverOutputKind::PreprocessedSource
        | DriverOutputKind::TokenDump
        | DriverOutputKind::UnparsedSource
        | DriverOutputKind::CompiledInterface
        | DriverOutputKind::HlomlMlir
        | DriverOutputKind::OmlMlir
        | DriverOutputKind::LlvmDialectMlir
        | DriverOutputKind::NativeObject
        | DriverOutputKind::NativeExecutable => CodegenArtifactKind::NativeObject,
    }
}
/// Persists `.ocmi`/`.cmi`, `.ocmt`/`.cmt` (`-bin-annot`), `.annot`, and `.ocmx`/`.cmx` summaries during `-c`.
///
/// # Arguments
/// * `args` - Driver CLI configuration.
/// * `paths` - `(raw_src_path, logical_src_path, default_cmi)` paths.
/// * `typed` - Elaborated [`TypedModule`].
/// * `unit_target` - `(effective_unit_name, sema_cfg, triple)` metadata tuple.
/// * `ocmx_exports` - Exported `.ocmx` direct-call symbols.
/// * `fs` - [`FsPort`] implementation.
///
/// # Errors
/// Returns [`OlangError`] on `.ocmi`, `.ocmt`, or `.ocmx` serialization/write failure.
fn persist_single_unit_sidecar_artifacts(
    args: &OlangDriverArgs,
    paths: (&Path, &Path, &Path),
    typed: &TypedModule,
    unit_target: (&str, &SemaConfig, &TargetTriple),
    ocmx_exports: Vec<olang_codegen::OcmxExportSymbol>,
    fs: &dyn FsPort,
) -> OlangResult<()> {
    let (raw_src_path, logical_src_path, default_cmi) = paths;
    let (effective_unit_name, sema_cfg, triple) = unit_target;
    if sema_cfg.emit_ocmi_output.is_some() {
        let _ = emit_verified_cmi(typed, logical_src_path, sema_cfg, Some(fs))?;
    }
    if args.bin_annot == BinAnnotMode::EmitOcmt {
        OcmtSummary::from_typed_module(typed, raw_src_path).write_to_fs(
            fs,
            &default_cmi.with_extension(args.artifact_ext_style.cmt_impl_ext()),
        )?;
    }
    maybe_write_text_annot(args, default_cmi, typed, fs)?;
    if args.output_kind == DriverOutputKind::NativeObject {
        let summary = OcmxSummary::from_exports(
            UpperIdent::new(effective_unit_name.to_owned())?,
            triple.clone(),
            args.opt_level,
            ocmx_exports,
        );
        let default_ocmx = default_cmi.with_extension(args.artifact_ext_style.cmx_ext());
        summary.write_to_fs(fs, &default_ocmx)?;
        if let Some(ref out_p) = args.output_path
            && out_p
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("cmx") || e.eq_ignore_ascii_case("ocmx"))
        {
            summary.write_to_fs(fs, out_p)?;
        }
    }
    Ok(())
}

/// Lowers and emits `.ll`, `.s`/`.asm`, or `.o`/`.obj` (plus optional `-c -S` assembly) for a single unit.
///
/// # Arguments
/// * `args` - Driver CLI configuration.
/// * `src_paths` - `(raw_src_path, logical_src_path)` pair.
/// * `source` - UTF-8 source text.
/// * `flavor` - [`SourceFlavor`].
/// * `inc_dirs` - Resolved `-I` search directories.
/// * `default_cmi` - Companion `.ocmi`/`.cmi` path for `-c`.
/// * `ports` - [`DriverPorts`] bundle.
///
/// # Returns
/// [`DriverExecution`].
///
/// # Errors
/// Returns [`OlangError`] on lowering or LLVM codegen failure.
fn emit_single_unit_llvm_artifact(
    args: &OlangDriverArgs,
    src_paths: (&Path, &Path),
    source: &str,
    flavor: SourceFlavor,
    inc_dirs: Vec<PathBuf>,
    default_cmi: &Path,
    ports: &DriverPorts<'_>,
) -> OlangResult<DriverExecution> {
    let (raw_src_path, logical_src_path) = src_paths;
    let sema_cfg = SemaConfig {
        include_dirs: inc_dirs,
        emit_ocmi_output: (args.output_kind == DriverOutputKind::NativeObject
            && args.cmi_file.is_none())
        .then(|| default_cmi.to_path_buf()),
        alias_deps: sema_alias_mode(args.alias_deps),
        ..SemaConfig::default()
    };
    let typed = typecheck_by_flavor_with_args(
        logical_src_path,
        raw_src_path,
        source,
        flavor,
        args,
        &sema_cfg,
        ports.fs,
    )?;
    let mut warn_s = process_unit_warnings(&typed.warnings, args, raw_src_path)?;
    warn_s.push_str(&format_requested_compiler_dumps(
        args,
        raw_src_path,
        source,
        flavor,
        Some(&typed),
    )?);
    let triple = resolve_effective_triple(args, ports.llvm_target)?;
    let referenced_units: BTreeSet<String> = typed.external_modules.keys().cloned().collect();
    let ocmx_cache = OcmxArtifactCache::new();
    let imported = match args.opaque_mode {
        OpaqueMode::Opaque => ImportedOcmxTable::default(),
        OpaqueMode::StandardCrossModule => ocmx_cache.load_referenced_units(
            &sema_cfg.include_dirs,
            &referenced_units,
            ports.fs,
            Some(&triple),
            CrossModuleInlineMode::from_opt_level(args.opt_level),
        )?,
    };
    let effective_unit_name = args.for_pack_prefix.as_deref().map_or_else(
        || typed.unit_name.clone(),
        |pfx| mangle_for_pack_unit_name(pfx, &typed.unit_name),
    );
    let oml_spec = lower_single_unit_and_persist_sidecars(
        args,
        (raw_src_path, logical_src_path, default_cmi),
        (&typed, &effective_unit_name, &referenced_units),
        (&sema_cfg, &imported, &triple),
        ports.fs,
    )?;
    let gc_mode = GcRootLoweringMode::default_for_target(&triple);
    let base_mod = convert_oml_to_llvm_in_memory(
        &effective_unit_name,
        &oml_spec,
        gc_mode,
        ports.mlir_session,
    )?;
    let slot_paths = collect_nested_slot_paths(&typed.sig_body, &typed.arena);
    let final_mod = if flavor == SourceFlavor::Impl {
        let c_calls = extract_oml_c_call_arities(&oml_spec);
        append_unit_export_wrappers_in_memory_with_c_calls(
            ports.mlir_session,
            base_mod,
            &effective_unit_name,
            (&slot_paths, &c_calls),
            gc_mode,
            stackmap_symbol_for_triple(&triple),
        )?
    } else {
        base_mod
    };

    write_single_unit_llvm_outputs(
        args,
        (raw_src_path, logical_src_path),
        &effective_unit_name,
        &final_mod,
        triple,
        ports,
    )?;
    Ok(DriverExecution {
        stdout: String::new(),
        stderr: warn_s,
    })
}

/// Lowers `typed` to optimized `oml` (applying `-for-pack` mangling when requested) and writes sidecars.
///
/// # Arguments
/// * `args` - [`OlangDriverArgs`].
/// * `paths` - `(raw_src_path, logical_src_path, default_cmi)` paths.
/// * `unit_ctx` - `(typed, effective_unit_name, referenced_units)` tuple.
/// * `sema_and_ocmx` - `(sema_cfg, imported, triple)` tuple.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Optimized `oml` [`MlirModuleSpec`].
///
/// # Errors
/// Returns [`OlangError`] on lowering or sidecar serialization failure.
fn lower_single_unit_and_persist_sidecars(
    args: &OlangDriverArgs,
    paths: (&Path, &Path, &Path),
    unit_ctx: (&TypedModule, &str, &BTreeSet<String>),
    sema_and_ocmx: (&SemaConfig, &ImportedOcmxTable, &TargetTriple),
    fs: &dyn FsPort,
) -> OlangResult<MlirModuleSpec> {
    let (typed, effective_unit_name, referenced_units) = unit_ctx;
    let (sema_cfg, imported, triple) = sema_and_ocmx;
    let (raw_hloml, mut ocmx_exports) = lower_typed_module_with_ocmx(typed, imported)?;
    let hloml_spec = if args.opt_level == OptimizationLevel::O0 {
        raw_hloml
    } else {
        optimize_hloml(&raw_hloml)
    };
    if args.opaque_mode == OpaqueMode::Opaque {
        ocmx_exports.clear();
    } else {
        refresh_ocmx_exports_from_optimized_hloml(&hloml_spec, &mut ocmx_exports);
    }
    let raw_oml = convert_hloml_to_oml(&hloml_spec)?;
    let mut oml_spec = if args.opt_level == OptimizationLevel::O0 {
        raw_oml
    } else {
        optimize_oml(&raw_oml)
    };
    if let Some(ref pack_pfx) = args.for_pack_prefix {
        let sibs = discover_packed_siblings_in_dirs(
            pack_pfx,
            referenced_units,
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
            effective_unit_name,
            &sib_pairs,
        );
        rewrite_ocmx_exports_for_pack(&mut ocmx_exports, &typed.unit_name, effective_unit_name);
    }
    if args.output_kind == DriverOutputKind::NativeObject
        || args.bin_annot == BinAnnotMode::EmitOcmt
        || args.text_annot == TextAnnotMode::EmitTextAnnot
    {
        persist_single_unit_sidecar_artifacts(
            args,
            paths,
            typed,
            (effective_unit_name, sema_cfg, triple),
            ocmx_exports,
            fs,
        )?;
    }
    Ok(oml_spec)
}

/// Translates `final_mod` to LLVM IR / assembly / object code and writes `-o` (plus `-c -S` companion `.s`).
///
/// # Arguments
/// * `args` - Driver CLI configuration.
/// * `src_paths` - `(raw_src_path, logical_src_path)` pair.
/// * `unit_name` - Capitalized OCaml unit name.
/// * `final_mod` - Verified in-memory MLIR `llvm`-dialect module.
/// * `triple` - Target [`TargetTriple`].
/// * `ports` - [`DriverPorts`] bundle.
///
/// # Errors
/// Returns [`OlangError`] on LLVM codegen or filesystem write failure.
fn write_single_unit_llvm_outputs(
    args: &OlangDriverArgs,
    src_paths: (&Path, &Path),
    unit_name: &str,
    final_mod: &olang_mlir::InMemoryModule<'_>,
    triple: TargetTriple,
    ports: &DriverPorts<'_>,
) -> OlangResult<()> {
    let (raw_src_path, logical_src_path) = src_paths;
    let artifact_kind = codegen_artifact_for_driver_output(args.output_kind);
    let src_name = raw_src_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("unit.ml");
    let dot_dir = Path::new(".");
    let meta = SourceUnitMetadata::new(
        NonEmptyText::new(unit_name)?,
        NonEmptyText::new(src_name)?,
        raw_src_path.parent().unwrap_or(dot_dir),
        LineNumber::ONE,
    );
    let obj_fmt = triple.object_format();
    let effective_dbg = args.effective_debug_info(&triple);
    let req = CodegenRequest::new(triple, args.opt_level, artifact_kind, meta)
        .with_debug_info(effective_dbg)
        .with_lto_mode(args.lto_mode)
        .with_cpu_policy(args.cpu_policy.clone())
        .with_pgo_mode(args.pgo_mode.clone());
    let mock_fallback = VerifiedMlirText::new(String::new());
    let ext_str = artifact_kind.file_extension_for_format(obj_fmt);
    let dest = match &args.output_path {
        Some(op)
            if op.extension().is_some_and(|e| {
                e.eq_ignore_ascii_case("cmx") || e.eq_ignore_ascii_case("ocmx")
            }) =>
        {
            op.with_extension(ext_str)
        }
        Some(op) => op.clone(),
        None => logical_src_path.with_extension(ext_str),
    };
    if args.output_kind == DriverOutputKind::NativeObject
        && args.keep_asm == KeepAsmMode::EmitAssemblyAlongsideObject
    {
        let (emitted_obj, emitted_asm) = ports
            .llvm_target
            .compile_in_memory_mlir_module_object_and_asm(
                raw_mlir_module(final_mod),
                MlirDialectPurity::PureLlvmDialect,
                Some(&mock_fallback),
                &req,
            )?;
        ports.fs.write_bytes(&dest, emitted_obj.as_bytes())?;
        let asm_ext = CodegenArtifactKind::TargetAssembly.file_extension_for_format(obj_fmt);
        ports
            .fs
            .write_bytes(&dest.with_extension(asm_ext), emitted_asm.as_bytes())?;
    } else {
        let emitted = ports.llvm_target.compile_in_memory_mlir_module(
            raw_mlir_module(final_mod),
            MlirDialectPurity::PureLlvmDialect,
            Some(&mock_fallback),
            &req,
        )?;
        ports.fs.write_bytes(&dest, emitted.as_bytes())?;
    }
    Ok(())
}

/// Computes the default output path when `-o` is omitted for `args.link_artifact_mode`.
///
/// # Arguments
/// * `mode` - Active [`LinkArtifactMode`].
/// * `naming` - Target [`ArtifactNamingConvention`].
///
/// # Returns
/// Default output filename [`PathBuf`].
fn default_link_output_path(mode: LinkArtifactMode, naming: ArtifactNamingConvention) -> PathBuf {
    match mode {
        LinkArtifactMode::Executable | LinkArtifactMode::OutputCompleteExe => {
            PathBuf::from(naming.default_executable_name())
        }
        LinkArtifactMode::LibraryArchive => PathBuf::from("library.cmxa"),
        LinkArtifactMode::SharedPlugin => PathBuf::from("plugin.cmxs"),
        LinkArtifactMode::PackedModule => {
            PathBuf::from(format!("pack.{}", naming.object_extension()))
        }
        LinkArtifactMode::OutputObj | LinkArtifactMode::OutputCompleteObj => {
            PathBuf::from(format!("camlprog.{}", naming.object_extension()))
        }
    }
}

/// Compiles `.mli`, topologically sorted `.ml`, `.c` stubs, and dispatches executable, `.cmxa` (`-a`),
/// `.cmxs` (`-shared`), `-pack`, or `-output-obj` / `-output-complete-obj` packaging.
///
/// # Arguments
/// * `args` - Driver CLI configuration.
/// * `toolchain` - Optional [`DriverToolchainPaths`].
/// * `ports` - [`DriverPorts`] bundle.
///
/// # Returns
/// [`DriverExecution`].
///
/// # Errors
/// Returns [`OlangError`] on cycle, frontend, codegen, or `OlangError::NativeLink` failure.
fn run_native_link_pipeline(
    args: &OlangDriverArgs,
    toolchain: Option<&DriverToolchainPaths>,
    ports: &DriverPorts<'_>,
) -> OlangResult<DriverExecution> {
    let naming = resolve_effective_triple(args, ports.llvm_target)
        .map_or(ArtifactNamingConvention::Posix, |t| {
            ArtifactNamingConvention::for_object_format(t.object_format())
        });
    let exe_out = args
        .output_path
        .clone()
        .unwrap_or_else(|| default_link_output_path(args.link_artifact_mode, naming));
    let Some(tc) = toolchain else {
        return Err(OlangError::NativeLink {
            executable: exe_out,
            reason: String::from("native executable linking requires DriverToolchainPaths"),
        });
    };

    let dot_dir = Path::new(".");
    let work_dir = exe_out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(dot_dir)
        .join(format!(
            ".olang_build_{}",
            exe_out
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("exe")
        ));
    ports.fs.create_dir_all(&work_dir)?;

    let result = build_and_link_in_workdir(args, tc, &exe_out, &work_dir, ports);
    let _ = ports.fs.remove_dir_all(&work_dir);
    result
}

/// Partitioned inputs collected before native build, archive creation, or linking.
struct PartitionedLinkInputs {
    /// Loaded `(path, source)` `.mli` units.
    mli_inputs: Vec<(PathBuf, String)>,
    /// Dependency nodes for `.ml` units.
    ml_nodes: Vec<UnitDepNode>,
    /// Loaded `.ml` source strings parallel to `ml_nodes`.
    ml_sources: Vec<String>,
    /// `.c` FFI stub paths.
    c_inputs: Vec<PathBuf>,
    /// Precompiled `.o`/`.a` paths.
    precompiled_objs: Vec<PathBuf>,
    /// Startup specs inferred from precompiled OCaml `.o`, `.cmx`, `.ocmx`, and `.cmxa` units.
    precompiled_units: Vec<LinkedUnitSpec>,
    /// Additional `.ocmi`/`.ocmx` include directories discovered from user `.cmxa` archives.
    archive_inc_dirs: Vec<PathBuf>,
    /// Forwarded `-ccopt` flags inherited from user `.cmxa` archives.
    manifest_ccopts: Vec<String>,
    /// Forwarded `-cclib` flags inherited from user `.cmxa` archives.
    manifest_cclibs: Vec<String>,
    /// Union of external module references across all `.mli`/`.ml` units.
    all_ext_refs: BTreeSet<String>,
}

/// Loads and partitions positional `args.inputs` for [`build_and_link_in_workdir`].
///
/// # Arguments
/// * `args` - Driver CLI configuration.
/// * `tc` - Resolved [`DriverToolchainPaths`].
/// * `triple` - Target [`TargetTriple`].
/// * `obj_ext` - Target object extension (`"o"` or `"obj"`).
/// * `ports` - [`DriverPorts`].
///
/// # Returns
/// [`PartitionedLinkInputs`].
///
/// # Errors
/// Returns [`OlangError`] on source load, `.cmxa` decode, missing `.o` companion, or dependency scan failure.
fn collect_link_inputs(
    args: &OlangDriverArgs,
    tc: &DriverToolchainPaths,
    triple: &TargetTriple,
    obj_ext: &str,
    ports: &DriverPorts<'_>,
) -> OlangResult<PartitionedLinkInputs> {
    let search_dirs: Vec<PathBuf> = args
        .include_dirs
        .iter()
        .chain(&args.hidden_include_dirs)
        .map(|d| resolve_plus_include_dir(d, Some(&tc.stdlib_src_dir)))
        .collect();
    let mut part = PartitionedLinkInputs {
        mli_inputs: Vec::new(),
        ml_nodes: Vec::new(),
        ml_sources: Vec::new(),
        c_inputs: Vec::new(),
        precompiled_objs: Vec::new(),
        precompiled_units: Vec::new(),
        archive_inc_dirs: Vec::new(),
        manifest_ccopts: Vec::new(),
        manifest_cclibs: Vec::new(),
        all_ext_refs: BTreeSet::new(),
    };
    for inp in &args.inputs {
        collect_single_link_input(inp, args, &search_dirs, triple, obj_ext, ports, &mut part)?;
    }
    Ok(part)
}

/// Folds one positional [`DriverInput`] into `part`.
///
/// # Arguments
/// * `inp` - Positional [`DriverInput`].
/// * `args` - Driver CLI configuration.
/// * `search_dirs` - Expanded `-I` and `-H` search paths.
/// * `triple` - Target [`TargetTriple`].
/// * `obj_ext` - Target object extension (`"o"` or `"obj"`).
/// * `ports` - [`DriverPorts`].
/// * `part` - Mutable [`PartitionedLinkInputs`] accumulator.
///
/// # Errors
/// Returns [`OlangError`] on I/O, preprocess, `.cmxa` decode, or dependency extraction failure.
fn collect_single_link_input(
    inp: &DriverInput,
    args: &OlangDriverArgs,
    search_dirs: &[PathBuf],
    triple: &TargetTriple,
    obj_ext: &str,
    ports: &DriverPorts<'_>,
    part: &mut PartitionedLinkInputs,
) -> OlangResult<()> {
    match inp {
        DriverInput::Interface(p) => {
            let s = load_source_with_filters(p, SourceFlavor::Intf, args, ports.fs, ports.runner)?;
            let uname = unit_name_from_path(p)?;
            part.all_ext_refs
                .extend(stdlib_cache::extract_unit_stdlib_refs_mli_with_mode(
                    p,
                    &s,
                    args.alias_deps,
                )?);
            insert_opened_module_roots(&uname, args, &mut part.all_ext_refs);
            part.mli_inputs.push((p.clone(), s));
        }
        DriverInput::Implementation(p) => {
            let s = load_source_with_filters(p, SourceFlavor::Impl, args, ports.fs, ports.runner)?;
            let uname = unit_name_from_path(p)?;
            let mut deps =
                dep_graph::extract_free_module_refs_ml_with_mode(p, &s, args.alias_deps)?;
            insert_opened_module_roots(&uname, args, &mut deps);
            part.all_ext_refs
                .extend(stdlib_cache::extract_unit_stdlib_refs_ml_with_mode(
                    p,
                    &s,
                    args.alias_deps,
                )?);
            insert_opened_module_roots(&uname, args, &mut part.all_ext_refs);
            part.ml_nodes.push(UnitDepNode {
                unit_name: uname,
                path: p.clone(),
                deps,
            });
            part.ml_sources.push(s);
        }
        DriverInput::CSource(c) => part.c_inputs.push(c.clone()),
        DriverInput::NativeObject(o) => {
            let is_reloc_obj = o.extension().is_some_and(|ext| {
                ext.eq_ignore_ascii_case("o") || ext.eq_ignore_ascii_case("obj")
            });
            if is_reloc_obj
                && let Some(meta_cand) = find_companion_ocaml_metadata(o, search_dirs, ports.fs)
                && let Ok(uname) = unit_name_from_path(o)
            {
                part.precompiled_units.push(linked_unit_spec_from_metadata(
                    &uname, &meta_cand, triple, ports.fs,
                ));
            }
            part.precompiled_objs.push(o.clone());
        }
        DriverInput::OcamlCompiledUnit(meta_p) => {
            let obj_p = resolve_compiled_unit_object(meta_p, obj_ext, ports.fs)?;
            let uname = unit_name_from_path(meta_p)?;
            part.precompiled_units.push(linked_unit_spec_from_metadata(
                &uname, meta_p, triple, ports.fs,
            ));
            part.precompiled_objs.push(obj_p);
        }
        DriverInput::LibraryArchive(cmxa_raw) => {
            let cmxa_p = resolve_user_cmxa_path(cmxa_raw, search_dirs, ports.fs)?;
            let manifest = CmxaArchiveManifest::read_from_fs(ports.fs, &cmxa_p)?;
            let dot_dir = Path::new(".");
            let cmxa_dir = cmxa_p
                .parent()
                .filter(|d| !d.as_os_str().is_empty())
                .unwrap_or(dot_dir);
            part.archive_inc_dirs.push(cmxa_dir.to_path_buf());
            part.precompiled_objs
                .push(cmxa_dir.join(&manifest.archive_filename));
            for u in &manifest.units {
                part.precompiled_units
                    .push(LinkedUnitSpec::from_unit_name_for_target(
                        &u.unit_name,
                        triple,
                    ));
            }
            part.manifest_ccopts.extend(manifest.ccopts);
            part.manifest_cclibs.extend(manifest.cclibs);
        }
        DriverInput::WitInterface(_) | DriverInput::CompanionArchive(_) => {}
    }
    Ok(())
}

/// Builds a [`LinkedUnitSpec`] preserving logical `unit_name` while adopting `-for-pack` mangled
/// `unit_sym` / `frametable_sym` when `meta_path` is a `.cmx`/`.ocmx` recording `<Pack>__<Unit>`.
///
/// # Arguments
/// * `logical_unit_name` - Capitalized unit name derived from filename stem.
/// * `meta_path` - Companion `.cmx`, `.ocmx`, `.cmi`, or `.ocmi` path.
/// * `triple` - Target [`TargetTriple`].
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Resolved [`LinkedUnitSpec`].
fn linked_unit_spec_from_metadata(
    logical_unit_name: &str,
    meta_path: &Path,
    triple: &TargetTriple,
    fs: &dyn FsPort,
) -> LinkedUnitSpec {
    if let Ok(sum) = OcmxSummary::read_from_fs(fs, meta_path) {
        let mut spec = LinkedUnitSpec::from_unit_name_for_target(sum.unit_name.as_str(), triple);
        logical_unit_name.clone_into(&mut spec.unit_name);
        return spec;
    }
    LinkedUnitSpec::from_unit_name_for_target(logical_unit_name, triple)
}

/// Staged `.ocmi`/`.cmi` `(unit_name, path, source)` backing one node in [`typecheck_mli_link_inputs`].
#[derive(Clone)]
enum StagedInterfaceSource<'a> {
    /// Explicit `.mli` interface unit.
    Mli(String, PathBuf, &'a str),
    /// `.ml` unit without an explicit `.mli` whose signature is referenced by a `.mli` unit.
    MlWithoutMli(String, PathBuf, &'a str),
}

/// Orders `.mli` units and any transitively referenced `.ml`-without-`.mli` units in Kahn dependency
/// order while propagating `.mli` dependencies onto matching `.ml` nodes.
///
/// # Arguments
/// * `mli_inputs` - Loaded `(path, source)` `.mli` units.
/// * `ml_nodes` - Mutable `.ml` [`UnitDepNode`] slice receiving propagated `.mli` dependencies.
/// * `ml_sources` - `.ml` UTF-8 source slice parallel to `ml_nodes`.
/// * `args` - Driver CLI configuration.
///
/// # Returns
/// Topologically ordered [`StagedInterfaceSource`] sequence.
///
/// # Errors
/// Returns [`OlangError`] on `.mli` syntax scan or interface cycle failure.
fn build_interface_staging_plan<'a>(
    mli_inputs: &'a [(PathBuf, String)],
    ml_nodes: &mut [UnitDepNode],
    ml_sources: &'a [String],
    args: &OlangDriverArgs,
) -> OlangResult<Vec<StagedInterfaceSource<'a>>> {
    if mli_inputs.is_empty() {
        return Ok(Vec::new());
    }
    let mut mli_unit_names = BTreeSet::new();
    let mut queue = Vec::new();
    let mut dag_nodes = Vec::with_capacity(mli_inputs.len());
    let mut dag_sources = Vec::with_capacity(mli_inputs.len());
    for (mli_path, mli_src) in mli_inputs {
        let uname = unit_name_from_path(mli_path).unwrap_or_default();
        let mut deps =
            dep_graph::extract_free_module_refs_mli_with_mode(mli_path, mli_src, args.alias_deps)?;
        insert_opened_module_roots(&uname, args, &mut deps);
        for node in ml_nodes.iter_mut().filter(|n| n.unit_name == uname) {
            node.deps.extend(deps.iter().cloned());
        }
        mli_unit_names.insert(uname.clone());
        queue.extend(deps.iter().cloned());
        dag_nodes.push(UnitDepNode {
            unit_name: uname.clone(),
            path: mli_path.clone(),
            deps,
        });
        dag_sources.push(StagedInterfaceSource::Mli(
            uname,
            mli_path.clone(),
            mli_src.as_str(),
        ));
    }
    let mut visited_ml_only = BTreeSet::new();
    while let Some(dep_name) = queue.pop() {
        if mli_unit_names.contains(&dep_name) || !visited_ml_only.insert(dep_name.clone()) {
            continue;
        }
        if let Some((node, ml_src)) = ml_nodes
            .iter()
            .zip(ml_sources.iter())
            .find(|(n, _)| n.unit_name == dep_name)
        {
            queue.extend(node.deps.iter().cloned());
            dag_nodes.push(node.clone());
            dag_sources.push(StagedInterfaceSource::MlWithoutMli(
                node.unit_name.clone(),
                node.path.clone(),
                ml_src.as_str(),
            ));
        }
    }
    let sorted = toposort_units(&dag_nodes)?;
    Ok(sorted
        .into_iter()
        .filter_map(|idx| dag_sources.get(idx).cloned())
        .collect())
}

/// Type-checks staged `.mli` (and interface-referenced `.ml`-without-`.mli`) inputs in `work_dir`
/// and emits `.ocmi`/`.cmi` interfaces prior to `.ml` wave compilation.
///
/// # Arguments
/// * `staged_sources` - Topologically ordered [`StagedInterfaceSource`] units.
/// * `args` - Driver CLI configuration.
/// * `inc_dirs` - Resolved `-I` search directories.
/// * `work_dir` - Ephemeral build directory.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Accumulated formatted warning output.
///
/// # Errors
/// Returns [`OlangError`] on semantic or `.ocmi` emission failure.
fn typecheck_mli_link_inputs(
    staged_sources: &[StagedInterfaceSource<'_>],
    args: &OlangDriverArgs,
    inc_dirs: &[PathBuf],
    work_dir: &Path,
    fs: &dyn FsPort,
) -> OlangResult<String> {
    let mut stderr_acc = String::new();
    for item in staged_sources {
        match item {
            StagedInterfaceSource::Mli(cap, mli_path, mli_src) => {
                let eff_mli = with_implicit_stdlib_open(
                    mli_path,
                    mli_src,
                    SourceFlavor::Intf,
                    args,
                    inc_dirs,
                    fs,
                );
                let cmi_dest = work_dir.join(format!(
                    "{}.{}",
                    cap.to_ascii_lowercase(),
                    args.artifact_ext_style.cmi_ext()
                ));
                let cfg = SemaConfig {
                    include_dirs: inc_dirs.to_vec(),
                    emit_ocmi_output: Some(cmi_dest.clone()),
                    alias_deps: sema_alias_mode(args.alias_deps),
                    ..SemaConfig::default()
                };
                let typed = check_interface(mli_path, &eff_mli, &cfg, Some(fs))?;
                stderr_acc.push_str(&process_unit_warnings(&typed.warnings, args, mli_path)?);
                let _ = emit_verified_cmi(&typed, mli_path, &cfg, Some(fs))?;
                if args.bin_annot == BinAnnotMode::EmitOcmt {
                    OcmtSummary::from_typed_module(&typed, mli_path).write_to_fs(
                        fs,
                        &cmi_dest.with_extension(args.artifact_ext_style.cmt_intf_ext()),
                    )?;
                }
            }
            StagedInterfaceSource::MlWithoutMli(cap, ml_path, ml_src) => {
                let eff_ml = with_implicit_stdlib_open(
                    ml_path,
                    ml_src,
                    SourceFlavor::Impl,
                    args,
                    inc_dirs,
                    fs,
                );
                let cmi_dest = work_dir.join(format!(
                    "{}.{}",
                    cap.to_ascii_lowercase(),
                    args.artifact_ext_style.cmi_ext()
                ));
                let cfg = SemaConfig {
                    include_dirs: inc_dirs.to_vec(),
                    emit_ocmi_output: Some(cmi_dest),
                    alias_deps: sema_alias_mode(args.alias_deps),
                    ..SemaConfig::default()
                };
                let typed = check_implementation(ml_path, &eff_ml, &cfg, Some(fs))?;
                let _ = emit_verified_cmi(&typed, ml_path, &cfg, Some(fs))?;
            }
        }
    }
    Ok(stderr_acc)
}

/// Extracts the core `Stdlib` runtime units (`Effect`, `Unix`, `Domain`) seeded into executable startup.
///
/// # Arguments
/// * `prepared_stdlib` - Optional prepared `Stdlib` archive metadata.
///
/// # Returns
/// Vector of [`LinkedUnitSpec`] entries for startup ordering.
fn initial_stdlib_linked_units(prepared_stdlib: Option<&PreparedStdlib>) -> Vec<LinkedUnitSpec> {
    prepared_stdlib.map_or_else(Vec::new, |ps| {
        ps.linked_units
            .iter()
            .filter(|u| {
                matches!(
                    u.unit_name.as_str(),
                    "Effect" | "Unix" | "Domain" | "Thread"
                )
            })
            .cloned()
            .collect()
    })
}

/// Executes the staged build, archive creation, or link steps inside `work_dir`.
///
/// # Arguments
/// * `args` - Driver CLI configuration.
/// * `tc` - Resolved [`DriverToolchainPaths`].
/// * `exe_out` - Target output executable, `.cmxa`, `.cmxs`, or `.o` path.
/// * `work_dir` - Ephemeral build directory for `.ocmi` and `.o` intermediates.
/// * `ports` - [`DriverPorts`] bundle.
///
/// # Returns
/// [`DriverExecution`].
///
/// # Errors
/// Returns [`OlangError`] on frontend, dependency cycle, C compile, codegen, or link failure.
fn build_and_link_in_workdir(
    args: &OlangDriverArgs,
    tc: &DriverToolchainPaths,
    exe_out: &Path,
    work_dir: &Path,
    ports: &DriverPorts<'_>,
) -> OlangResult<DriverExecution> {
    let triple = resolve_effective_triple(args, ports.llvm_target)?;
    let obj_ext =
        ArtifactNamingConvention::for_object_format(triple.object_format()).object_extension();
    let mut part = collect_link_inputs(args, tc, &triple, obj_ext, ports)?;
    let intf_plan =
        build_interface_staging_plan(&part.mli_inputs, &mut part.ml_nodes, &part.ml_sources, args)?;
    let sorted_ml_indices = toposort_units(&part.ml_nodes)?;
    let ml_waves = toposort_unit_waves(&part.ml_nodes)?;
    let (mut inc_dirs, prepared_stdlib) =
        resolve_include_dirs_and_stdlib(args, &part.all_ext_refs, Some(tc), ports)?;
    for arch_dir in &part.archive_inc_dirs {
        if !inc_dirs.contains(arch_dir) {
            inc_dirs.push(arch_dir.clone());
        }
    }
    inc_dirs.insert(0, work_dir.to_path_buf());

    let mut stderr_acc =
        typecheck_mli_link_inputs(&intf_plan, args, &inc_dirs, work_dir, ports.fs)?;

    let effective_dbg = args.effective_debug_info(&triple);
    let mut any_unit_retains_effects = !part.precompiled_units.is_empty();
    let mut all_units_runtime_free = !triple.is_wasm()
        && effective_dbg == DebugInfoMode::Disabled
        && args.link_all == LinkAllMode::DefaultDeadStrip
        && part.precompiled_units.is_empty()
        && part.precompiled_objs.is_empty()
        && part.c_inputs.is_empty();
    let mut user_units = part.precompiled_units;
    let mut link_objects: Vec<PathBuf> = part.precompiled_objs;
    let mut wasm_unit_bindings: Vec<WasmModuleBindingsSpec> = Vec::new();
    let compiled_by_idx = compile_ml_link_waves_parallel(
        (
            &part.ml_nodes,
            &part.ml_sources,
            &ml_waves,
            &sorted_ml_indices,
        ),
        (args, &triple, effective_dbg, obj_ext),
        (&inc_dirs, work_dir),
        ports,
    )?;
    for (compiled, warn_text, obj_path) in sorted_ml_indices
        .into_iter()
        .filter_map(|idx| compiled_by_idx.get(&idx))
    {
        if compiled.effect_usage == EffectRuntimeUsage::RetainsEffectRuntime {
            any_unit_retains_effects = true;
        }
        if compiled.startup_runtime_mode != StartupRuntimeMode::LeafBootstrap {
            all_units_runtime_free = false;
        }
        stderr_acc.push_str(warn_text);
        wasm_unit_bindings.push(compiled.wasm_bindings.clone());
        user_units.push(compiled.unit_spec.clone());
        link_objects.push(obj_path.clone());
    }

    let mut merged_args = args.clone();
    merged_args.ccopts.extend(part.manifest_ccopts);
    merged_args.cclibs.extend(part.manifest_cclibs);
    let enabled_subsystems = required_optional_subsystems(
        &merged_args,
        prepared_stdlib.as_ref(),
        &user_units,
        &part.ml_sources,
    );
    let mut startup_stdlib_units = initial_stdlib_linked_units(prepared_stdlib.as_ref());
    if !any_unit_retains_effects {
        startup_stdlib_units.retain(|u| u.unit_name != "Effect");
    }
    let runtime_mode = if all_units_runtime_free
        && enabled_subsystems.is_empty()
        && startup_stdlib_units.is_empty()
    {
        StartupRuntimeMode::LeafBootstrap
    } else {
        StartupRuntimeMode::FullRuntime
    };

    dispatch_workdir_packaging(
        (&part.c_inputs, &user_units, &mut link_objects),
        &FinalLinkPlan {
            prepared_stdlib: prepared_stdlib.as_ref(),
            exe_out,
            work_dir,
            obj_ext,
            wasm_unit_bindings: &wasm_unit_bindings,
            any_unit_retains_effects,
            enabled_subsystems: &enabled_subsystems,
            runtime_mode,
        },
        &merged_args,
        &triple,
        tc,
        ports,
    )?;

    Ok(DriverExecution {
        stdout: String::new(),
        stderr: stderr_acc,
    })
}

/// Compiled `(CompiledMlUnit, warnings_stderr, object_path)` payload for one `.ml` wave node.
type CompiledWaveUnitTriple = (CompiledMlUnit, String, PathBuf);

/// Indexed `(node_idx, CompiledWaveUnitTriple)` pair produced by a parallel wave worker.
type IndexedCompiledWaveUnit = (usize, CompiledWaveUnitTriple);

/// Map from `.ml` input index to [`CompiledWaveUnitTriple`].
type CompiledWaveUnitMap = BTreeMap<usize, CompiledWaveUnitTriple>;

/// Borrowed `(ml_nodes, ml_sources, ml_waves, sorted_ml_indices)` Kahn dependency wave schedule.
type WaveDagSchedule<'a> = (
    &'a [UnitDepNode],
    &'a [String],
    &'a [Vec<usize>],
    &'a [usize],
);

/// Compiles `.ml` Kahn dependency waves in parallel across `std::thread::scope` worker threads,
/// each worker owning a thread-local [`PersistentMlirSession`] and sharing [`OcmxArtifactCache`].
///
/// # Arguments
/// * `dag` - `(ml_nodes, ml_sources, ml_waves, sorted_ml_indices)` DAG schedule.
/// * `target_cfg` - `(args, triple, effective_dbg, obj_ext)` configuration tuple.
/// * `dirs` - `(inc_dirs, work_dir)` search and output directories.
/// * `ports` - [`DriverPorts`] bundle.
///
/// # Returns
/// [`CompiledWaveUnitMap`] indexed by original `.ml` node index.
///
/// # Errors
/// Returns [`OlangError`] on semantic, lowering, codegen, or fatal-warning failure in any unit.
fn compile_ml_link_waves_parallel(
    dag: WaveDagSchedule<'_>,
    target_cfg: (&OlangDriverArgs, &TargetTriple, DebugInfoMode, &str),
    dirs: (&[PathBuf], &Path),
    ports: &DriverPorts<'_>,
) -> OlangResult<CompiledWaveUnitMap> {
    let (ml_nodes, ml_sources, ml_waves, sorted_ml_indices) = dag;
    let args = target_cfg.0;
    let is_exe_mode = matches!(
        args.link_artifact_mode,
        LinkArtifactMode::Executable | LinkArtifactMode::OutputCompleteExe
    );
    let leaf_node_idx = is_exe_mode
        .then(|| sorted_ml_indices.last().copied())
        .flatten();
    let mut ord_by_idx: BTreeMap<usize, usize> = BTreeMap::new();
    for (ord, &idx) in sorted_ml_indices.iter().enumerate() {
        let _ = ord_by_idx.insert(idx, ord);
    }
    let ocmx_cache = Arc::new(OcmxArtifactCache::new());
    let mut results: CompiledWaveUnitMap = BTreeMap::new();
    let max_threads = std::thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get);

    for wave in ml_waves {
        if wave.len() <= 1 {
            for (idx, (node, src)) in wave.iter().copied().filter_map(|idx| {
                ml_nodes
                    .get(idx)
                    .zip(ml_sources.get(idx))
                    .map(|pair| (idx, pair))
            }) {
                let ord = ord_by_idx.get(&idx).copied().unwrap_or(idx);
                let role = if Some(idx) == leaf_node_idx {
                    UnitLinkRole::ExecutableLeaf
                } else {
                    UnitLinkRole::LibraryOrIntermediate
                };
                let triple_out = compile_ordered_ml_link_unit(
                    (ord, node, src, role),
                    target_cfg,
                    dirs,
                    &ocmx_cache,
                    (ports.fs, ports.mlir_session, ports.llvm_target),
                )?;
                let _ = results.insert(idx, triple_out);
            }
            continue;
        }
        let chunk_size = wave.len().div_ceil(max_threads.max(1)).max(1);
        let fs_ref = ports.fs;
        let llvm_ref = ports.llvm_target;
        let ord_map_ref = &ord_by_idx;
        let wave_pairs =
            std::thread::scope(|scope| -> OlangResult<Vec<IndexedCompiledWaveUnit>> {
                let mut handles = Vec::new();
                for chunk in wave.chunks(chunk_size) {
                    let cache_ref = Arc::clone(&ocmx_cache);
                    handles.push(scope.spawn(
                        move || -> OlangResult<Vec<IndexedCompiledWaveUnit>> {
                            let worker_session = PersistentMlirSession::new();
                            let mut local_out = Vec::with_capacity(chunk.len());
                            for (idx, (node, src)) in chunk.iter().copied().filter_map(|idx| {
                                ml_nodes
                                    .get(idx)
                                    .zip(ml_sources.get(idx))
                                    .map(|pair| (idx, pair))
                            }) {
                                let ord = ord_map_ref.get(&idx).copied().unwrap_or(idx);
                                let role = if Some(idx) == leaf_node_idx {
                                    UnitLinkRole::ExecutableLeaf
                                } else {
                                    UnitLinkRole::LibraryOrIntermediate
                                };
                                let out = compile_ordered_ml_link_unit(
                                    (ord, node, src, role),
                                    target_cfg,
                                    dirs,
                                    &cache_ref,
                                    (fs_ref, &worker_session, llvm_ref),
                                )?;
                                local_out.push((idx, out));
                            }
                            Ok(local_out)
                        },
                    ));
                }
                let mut merged = Vec::with_capacity(wave.len());
                for handle in handles {
                    let chunk_res = handle.join().unwrap_or(Ok(Vec::new()))?;
                    merged.extend(chunk_res);
                }
                Ok(merged)
            })?;
        for (idx, item) in wave_pairs {
            let _ = results.insert(idx, item);
        }
    }
    Ok(results)
}

/// Compiles one topologically ordered `.ml` unit into `work_dir`, writing `.ocmi`/`.cmi`, `.ocmx`/`.cmx`, and `.o`.
///
/// # Arguments
/// * `unit` - `(ord, node, src, role)` tuple for the ordered `.ml` compilation unit.
/// * `target_cfg` - `(args, triple, effective_dbg, obj_ext)` compiler configuration tuple.
/// * `dirs` - `(inc_dirs, work_dir)` include directories and scratch directory.
/// * `ocmx_cache` - Shared thread-safe [`OcmxArtifactCache`].
/// * `ports` - `(fs, mlir_session, llvm_target)` thread-safe compilation ports.
///
/// # Returns
/// `(compiled, warn_text, obj_path)` containing the [`CompiledMlUnit`], rendered warnings, and `.o` path.
///
/// # Errors
/// Returns [`OlangError`] on semantic, lowering, codegen, warning-as-error, or filesystem write failure.
fn compile_ordered_ml_link_unit(
    unit: (usize, &UnitDepNode, &str, UnitLinkRole),
    target_cfg: (&OlangDriverArgs, &TargetTriple, DebugInfoMode, &str),
    dirs: (&[PathBuf], &Path),
    ocmx_cache: &OcmxArtifactCache,
    ports: (&dyn FsPort, &PersistentMlirSession, &dyn LlvmTargetPort),
) -> OlangResult<(CompiledMlUnit, String, PathBuf)> {
    let (ord, node, src, role) = unit;
    let (args, triple, effective_dbg, obj_ext) = target_cfg;
    let (inc_dirs, work_dir) = dirs;
    let (fs, mlir_session, llvm_target) = ports;
    let is_leaf = role == UnitLinkRole::ExecutableLeaf;
    let eff_ml = with_implicit_stdlib_open(&node.path, src, SourceFlavor::Impl, args, inc_dirs, fs);
    let unit_lower = node.unit_name.to_ascii_lowercase();
    let cmi_out = work_dir.join(format!(
        "{unit_lower}.{}",
        args.artifact_ext_style.cmi_ext()
    ));
    let has_cmi = fs.exists(&work_dir.join(format!("{unit_lower}.ocmi")))
        || fs.exists(&work_dir.join(format!("{unit_lower}.cmi")));
    let cfg = SemaConfig {
        include_dirs: inc_dirs.to_vec(),
        emit_ocmi_output: (!is_leaf && !has_cmi).then_some(cmi_out),
        alias_deps: sema_alias_mode(args.alias_deps),
        ..SemaConfig::default()
    };
    let unit_cfg = UnitCodegenConfig {
        opt_level: args.opt_level,
        debug_info: effective_dbg,
        lto_mode: args.lto_mode,
        cpu_policy: args.cpu_policy.clone(),
        pgo_mode: args.pgo_mode.clone(),
        role,
        opaque_mode: args.opaque_mode,
        for_pack_prefix: args.for_pack_prefix.clone(),
    };
    let compiled = compile_ml_unit_with_config_and_cache(
        &node.path,
        &eff_ml,
        &cfg,
        &unit_cfg,
        triple,
        Some(ocmx_cache),
        (fs, mlir_session, llvm_target),
    )?;
    let warn_text = process_unit_warnings(&compiled.warnings, args, &node.path)?;
    if role == UnitLinkRole::LibraryOrIntermediate {
        let ocmx_path = work_dir.join(format!(
            "{unit_lower}.{}",
            args.artifact_ext_style.cmx_ext()
        ));
        compiled.ocmx_summary.write_to_fs(fs, &ocmx_path)?;
        ocmx_cache.insert_cached(ocmx_path, Arc::new(compiled.ocmx_summary.clone()));
    }
    let obj_path = work_dir.join(format!(
        "unit_{ord}_{}.{obj_ext}",
        compiled.unit_spec.unit_sym
    ));
    fs.write_bytes(&obj_path, &compiled.object_bytes)?;
    Ok((compiled, warn_text, obj_path))
}

/// Artifact paths and `WebAssembly` post-link state threaded through final linking helpers.
struct FinalLinkPlan<'a> {
    /// Optional prepared `Stdlib` archive metadata.
    prepared_stdlib: Option<&'a PreparedStdlib>,
    /// Final destination executable or `.wasm` output path.
    exe_out: &'a Path,
    /// Ephemeral build directory.
    work_dir: &'a Path,
    /// Target object extension (`"o"` or `"obj"`).
    obj_ext: &'a str,
    /// Extracted `[@@wasm_export]` / `[@@wasm_import]` descriptors across compiled `.ml` units.
    wasm_unit_bindings: &'a [WasmModuleBindingsSpec],
    /// Whether any compiled `.ml` unit or `Stdlib` module retains non-local algebraic effect fibers.
    any_unit_retains_effects: bool,
    /// Optional `olang-rt` FFI subsystems enabled at startup (`Unix`, `Dynlink`, `ModOo`, `Bigarray`, `Marshal`, `RuntimeEvents`).
    enabled_subsystems: &'a [RtOptionalSubsystem],
    /// Selected [`StartupRuntimeMode`] (`FullRuntime` vs `LeafBootstrap`).
    runtime_mode: StartupRuntimeMode,
}

/// Declarative `(subsystem, unit_names, companion_archives, source_substrings)` activation rule.
type SubsystemRule = (
    RtOptionalSubsystem,
    &'static [&'static str],
    &'static [CompanionLibrary],
    &'static [&'static str],
);

/// Ordered optional `olang-rt` subsystem activation rules evaluated by [`required_optional_subsystems`].
const SUBSYSTEM_RULES: &[SubsystemRule] = &[
    (
        RtOptionalSubsystem::Unix,
        &["Unix", "UnixLabels", "Thread", "Event"],
        &[CompanionLibrary::Unix, CompanionLibrary::Threads],
        &["caml_unix_", "unix_", "caml_thread_"],
    ),
    (
        RtOptionalSubsystem::Dynlink,
        &["Dynlink"],
        &[CompanionLibrary::Dynlink],
        &["caml_dynlink_"],
    ),
    (
        RtOptionalSubsystem::ModOo,
        &["CamlinternalMod", "CamlinternalOO", "Oo"],
        &[],
        &[
            "caml_oo_",
            "caml_mod_",
            "caml_alloc_dummy",
            "caml_update_dummy",
            "class ",
            "object",
            "module rec ",
        ],
    ),
    (
        RtOptionalSubsystem::Bigarray,
        &[
            "Unix",
            "UnixLabels",
            "Thread",
            "Event",
            "Bigarray",
            "Stdlib__Bigarray",
        ],
        &[CompanionLibrary::Unix, CompanionLibrary::Threads],
        &["caml_unix_", "unix_", "caml_thread_", "caml_ba_", ".{"],
    ),
    (
        RtOptionalSubsystem::Marshal,
        &["Marshal", "Stdlib__Marshal"],
        &[],
        &["caml_marshal_", "caml_output_value", "caml_input_value"],
    ),
    (
        RtOptionalSubsystem::RuntimeEvents,
        &["Runtime_events"],
        &[CompanionLibrary::RuntimeEvents],
        &["caml_runtime_events_", "caml_eventlog_"],
    ),
];

/// Computes the minimal set of [`RtOptionalSubsystem`] hooks required by an executable link.
///
/// Allows unused `olang-rt` subsystems (`Unix`, `Dynlink`, `Bigarray`, `Marshal`, `Runtime_events`, `ModOo`)
/// to dead-strip cleanly under `-Wl,-dead_strip` / `-Wl,--gc-sections`.
///
/// # Arguments
/// * `args` - Driver CLI configuration (`-linkall`, companion archives, precompiled inputs).
/// * `prepared_stdlib` - Optional [`PreparedStdlib`] carrying the transitive `stdlib` unit closure.
/// * `user_units` - Linked user compilation units.
/// * `ml_sources` - Loaded user `.ml` source texts inspected for direct `external` primitives and `.{...}` indexing.
///
/// # Returns
/// Deduplicated [`RtOptionalSubsystem`] vector in canonical startup order.
fn required_optional_subsystems(
    args: &OlangDriverArgs,
    prepared_stdlib: Option<&PreparedStdlib>,
    user_units: &[LinkedUnitSpec],
    ml_sources: &[String],
) -> Vec<RtOptionalSubsystem> {
    let has_opaque_binary_inputs = args.inputs.iter().any(|inp| match inp {
        DriverInput::CSource(_)
        | DriverInput::NativeObject(_)
        | DriverInput::OcamlCompiledUnit(_)
        | DriverInput::LibraryArchive(_) => true,
        DriverInput::Interface(_)
        | DriverInput::Implementation(_)
        | DriverInput::WitInterface(_)
        | DriverInput::CompanionArchive(_) => false,
    });
    if args.link_all == LinkAllMode::LinkAll || has_opaque_binary_inputs {
        return RtOptionalSubsystem::ALL.to_vec();
    }

    let mut unit_names: BTreeSet<&str> = user_units.iter().map(|u| u.unit_name.as_str()).collect();
    if let Some(ps) = prepared_stdlib {
        for u in &ps.linked_units {
            unit_names.insert(u.unit_name.as_str());
        }
    }
    let mut out = Vec::new();
    for &(subsys, units, companions, patterns) in SUBSYSTEM_RULES {
        let unit_hit = units.iter().any(|u| unit_names.contains(u));
        let comp_hit = args
            .inputs
            .iter()
            .any(|inp| matches!(inp, DriverInput::CompanionArchive(c) if companions.contains(c)));
        let src_hit = ml_sources
            .iter()
            .any(|s| patterns.iter().any(|p| s.contains(p)));
        if (unit_hit, comp_hit, src_hit) != (false, false, false) {
            out.push(subsys);
        }
    }
    out
}

/// Dispatches `.c` compilation and final packaging across `Executable`, `LibraryArchive` (`-a`),
/// `SharedPlugin` (`-shared`), `PackedModule` (`-pack`), and `OutputObj` / `OutputCompleteObj`.
///
/// # Arguments
/// * `inputs` - `(c_inputs, user_units, link_objects)` tuple.
/// * `plan` - [`FinalLinkPlan`] describing output paths, `Stdlib`, and `WebAssembly` metadata.
/// * `args` - Driver CLI configuration (including inherited `.cmxa` `-ccopt` / `-cclib` flags).
/// * `triple` - Target triple.
/// * `tc` - Resolved [`DriverToolchainPaths`].
/// * `ports` - [`DriverPorts`] bundle.
///
/// # Errors
/// Returns [`OlangError`] on C stub compile, archive build, startup synthesis, or linker failure.
fn dispatch_workdir_packaging(
    inputs: (&[PathBuf], &[LinkedUnitSpec], &mut Vec<PathBuf>),
    plan: &FinalLinkPlan<'_>,
    args: &OlangDriverArgs,
    triple: &TargetTriple,
    tc: &DriverToolchainPaths,
    ports: &DriverPorts<'_>,
) -> OlangResult<()> {
    let (c_inputs, user_units, link_objects) = inputs;
    for (c_idx, c_path) in c_inputs.iter().enumerate() {
        let c_obj = plan
            .work_dir
            .join(format!("cstub_{c_idx}.{}", plan.obj_ext));
        compile_c_stub_to_object(c_path, &c_obj, args, triple, Some(tc), ports.runner)?;
        link_objects.push(c_obj);
    }
    match args.link_artifact_mode {
        LinkArtifactMode::Executable | LinkArtifactMode::OutputCompleteExe => {
            let mut linked_units = initial_stdlib_linked_units(plan.prepared_stdlib);
            linked_units.extend(user_units.iter().cloned());
            if !plan.any_unit_retains_effects {
                linked_units.retain(|u| u.unit_name != "Effect");
            }
            finalize_executable_link(&linked_units, link_objects, plan, args, triple, tc, ports)
        }
        LinkArtifactMode::LibraryArchive => {
            finalize_library_archive_mode(user_units, link_objects, plan, args, triple, tc, ports)
        }
        LinkArtifactMode::SharedPlugin => {
            finalize_shared_plugin_mode(user_units, link_objects, plan, args, triple, tc, ports)
        }
        LinkArtifactMode::PackedModule => {
            finalize_packed_module_mode(user_units, link_objects, plan, args, triple, tc, ports)
        }
        LinkArtifactMode::OutputObj | LinkArtifactMode::OutputCompleteObj => {
            finalize_output_obj_mode(user_units, link_objects, plan, args, triple, tc, ports)
        }
    }
}

/// Synthesizes executable startup and invokes the native or `WebAssembly` linker.
///
/// # Arguments
/// * `linked_units` - Ordered stdlib and user OCaml units to initialize.
/// * `link_objects` - Mutable object and archive path vector.
/// * `plan` - [`FinalLinkPlan`].
/// * `args` - Driver CLI configuration.
/// * `triple` - Target triple.
/// * `tc` - Resolved [`DriverToolchainPaths`].
/// * `ports` - [`DriverPorts`] bundle.
///
/// # Errors
/// Returns [`OlangError`] on startup synthesis, native link, `wasm-opt`, or bindings failure.
fn finalize_executable_link(
    linked_units: &[LinkedUnitSpec],
    link_objects: &mut Vec<PathBuf>,
    plan: &FinalLinkPlan<'_>,
    args: &OlangDriverArgs,
    triple: &TargetTriple,
    tc: &DriverToolchainPaths,
    ports: &DriverPorts<'_>,
) -> OlangResult<()> {
    let wasm_effects_mode = if requires_postlink_asyncify(
        args,
        WasmEffectRetention::from_bool(plan.any_unit_retains_effects),
    )
    .is_asyncify_required()
    {
        WasmStartupEffectsMode::DirectFiberDriver
    } else {
        WasmStartupEffectsMode::ElidedNoop
    };
    let startup_obj = compile_startup_object_with_wasm_effects(
        linked_units,
        args,
        plan.work_dir,
        triple,
        Some(tc),
        (
            wasm_effects_mode,
            plan.enabled_subsystems,
            plan.runtime_mode,
        ),
        ports,
    )?;
    link_objects.insert(0, startup_obj);
    if triple.object_format() == ObjectContainerFormat::Wasm {
        let exec_model = args.effective_wasm_exec_model(triple);
        if let Some((crt1_obj, _)) = tc.wasi_crt.crt1_for_exec_model(exec_model)
            && ports.fs.exists(crt1_obj)
        {
            link_objects.insert(0, crt1_obj.to_path_buf());
        }
    }
    invoke_native_linker(tc, link_objects, plan, args, triple, ports)
}

/// Builds a `<out>.cmxa` library manifest alongside static archive `<dir>/lib<stem>.a` (or `.lib`) for `-a`.
///
/// # Arguments
/// * `user_units` - Ordered OCaml units packaged into the library archive.
/// * `link_objects` - Compiled `.o`/`.obj` files to archive.
/// * `plan` - [`FinalLinkPlan`] carrying `exe_out` (the `.cmxa` path) and `work_dir`.
/// * `args` - Driver CLI configuration (`-ccopt`, `-cclib`).
/// * `triple` - Target [`TargetTriple`].
/// * `tc` - [`DriverToolchainPaths`] providing `ar` / `llvm-ar` / `llvm-lib`.
/// * `ports` - [`DriverPorts`] bundle.
///
/// # Errors
/// Returns [`OlangError`] on archiver failure or filesystem write failure.
fn finalize_library_archive_mode(
    user_units: &[LinkedUnitSpec],
    link_objects: &[PathBuf],
    plan: &FinalLinkPlan<'_>,
    args: &OlangDriverArgs,
    triple: &TargetTriple,
    tc: &DriverToolchainPaths,
    ports: &DriverPorts<'_>,
) -> OlangResult<()> {
    let cmxa_out = plan.exe_out;
    let dot_dir = Path::new(".");
    let out_dir = cmxa_out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(dot_dir);
    ports.fs.create_dir_all(out_dir)?;
    let naming = ArtifactNamingConvention::for_object_format(triple.object_format());
    let archive_filename = CmxaArchiveManifest::companion_static_archive_filename(cmxa_out, naming);
    let archive_path = out_dir.join(&archive_filename);
    if !link_objects.is_empty() {
        let effective_ar = if tc.archiver.0 == olang_types::compiler::StaticArchiverFlavor::PosixAr
        {
            (
                olang_types::compiler::StaticArchiverFlavor::PosixAr,
                tc.ar_bin.as_path(),
            )
        } else {
            (tc.archiver.0, tc.archiver.1.as_path())
        };
        archive_stdlib_objects(
            effective_ar,
            &archive_path,
            link_objects,
            ports.fs,
            ports.runner,
        )?;
    }

    let intf_cmi_ext = args.artifact_ext_style.cmi_ext();
    let native_cmx_ext = args.artifact_ext_style.cmx_ext();
    let mut manifest_units = Vec::with_capacity(user_units.len());
    for u in user_units {
        let lower = u.unit_name.to_ascii_lowercase();
        for ext in [intf_cmi_ext, native_cmx_ext, "ocmi", "ocmx"] {
            let staged = plan.work_dir.join(format!("{lower}.{ext}"));
            let pub_dest = out_dir.join(format!("{lower}.{ext}"));
            if ports.fs.exists(&staged) {
                let bytes = ports.fs.read_bytes(&staged)?;
                ports.fs.write_bytes(&pub_dest, &bytes)?;
            }
        }
        let ocmx_fname = format!("{lower}.{native_cmx_ext}");
        let ocmx_cand = out_dir.join(&ocmx_fname);
        let (rec_fname, rec_sha) = if ports.fs.exists(&ocmx_cand) {
            let raw = ports.fs.read_bytes(&ocmx_cand)?;
            (ocmx_fname, sha256_payload(&raw).to_hex_string())
        } else {
            (String::new(), String::new())
        };
        manifest_units.push(CmxaUnitEntry {
            unit_name: u.unit_name.clone(),
            init_symbol: format!("{}__init", u.unit_sym),
            ocmx_filename: rec_fname,
            ocmx_sha256_hex: rec_sha,
        });
    }

    CmxaArchiveManifest {
        archive_filename,
        units: manifest_units,
        ccopts: args.ccopts.clone(),
        cclibs: args.cclibs.clone(),
    }
    .write_to_fs(ports.fs, cmxa_out)
}

/// Compiles textual `llvm`-dialect `mlir_text` into `dest_obj` via `ports.llvm_target`.
///
/// # Arguments
/// * `unit_label` - Logical unit identifier for codegen metadata.
/// * `mlir_text` - Textual MLIR `llvm`-dialect module source.
/// * `dest_obj` - Destination `.o`/`.obj` file path.
/// * `work_dir` - Build working directory.
/// * `args` - Driver CLI configuration.
/// * `triple` - Target [`TargetTriple`].
/// * `ports` - [`DriverPorts`] bundle.
///
/// # Errors
/// Returns [`OlangError`] on LLVM codegen or I/O failure.
fn compile_synthetic_mlir_stub_object(
    unit_label: &str,
    mlir_text: String,
    dest_obj: &Path,
    work_dir: &Path,
    args: &OlangDriverArgs,
    triple: &TargetTriple,
    ports: &DriverPorts<'_>,
) -> OlangResult<()> {
    let meta = SourceUnitMetadata::new(
        NonEmptyText::new(unit_label)?,
        NonEmptyText::new(format!("{unit_label}.ml"))?,
        work_dir,
        LineNumber::ONE,
    );
    let opt = match args.lto_mode {
        LtoMode::Disabled => OptimizationLevel::O0,
        LtoMode::ThinLto | LtoMode::FullLto => args.opt_level,
    };
    let req = CodegenRequest::new(triple.clone(), opt, CodegenArtifactKind::NativeObject, meta)
        .with_lto_mode(args.lto_mode);
    let out =
        compile_llvm_dialect_module(ports.llvm_target, &VerifiedMlirText::new(mlir_text), &req)?;
    ports.fs.write_bytes(dest_obj, out.as_bytes())
}

/// Invokes a shared/relocatable linker command (`cc -shared` / `cc -r -nostdlib` / `lld-link /DLL`).
///
/// # Arguments
/// * `spec` - Prepared [`CommandSpec`].
/// * `out_path` - Target artifact path for error reporting.
/// * `runner` - [`ProcessPort`] implementation.
///
/// # Errors
/// Returns [`OlangError::NativeLink`] if `spec` exits non-zero.
fn run_checked_link_command(
    spec: &CommandSpec,
    out_path: &Path,
    runner: &dyn ProcessPort,
) -> OlangResult<()> {
    let res = runner.run_command(spec)?;
    if !res.exit_code.is_success() {
        return Err(OlangError::NativeLink {
            executable: out_path.to_path_buf(),
            reason: format!(
                "linker exited with code {}: {}",
                res.exit_code.raw_code(),
                res.stderr_utf8()?
            ),
        });
    }
    Ok(())
}

/// Links a native `.cmxs` shared plugin (`-shared`) exporting `@olang_plugin_init`.
///
/// # Arguments
/// * `user_units` - Ordered plugin OCaml units.
/// * `link_objects` - Compiled unit and C stub `.o`/`.obj` paths.
/// * `plan` - [`FinalLinkPlan`].
/// * `args` - Driver CLI configuration.
/// * `triple` - Target [`TargetTriple`].
/// * `tc` - [`DriverToolchainPaths`].
/// * `ports` - [`DriverPorts`] bundle.
///
/// # Errors
/// Returns [`OlangError`] on plugin entry codegen or shared-library link failure.
fn finalize_shared_plugin_mode(
    user_units: &[LinkedUnitSpec],
    link_objects: &[PathBuf],
    plan: &FinalLinkPlan<'_>,
    args: &OlangDriverArgs,
    triple: &TargetTriple,
    tc: &DriverToolchainPaths,
    ports: &DriverPorts<'_>,
) -> OlangResult<()> {
    let entry_obj = plan
        .work_dir
        .join(format!("olang_plugin_entry.{}", plan.obj_ext));
    let stub_mlir = synthesize_shared_plugin_entry_llvm_mlir(user_units, triple);
    compile_synthetic_mlir_stub_object(
        "olang_plugin_entry",
        stub_mlir,
        &entry_obj,
        plan.work_dir,
        args,
        triple,
        ports,
    )?;

    let mut cmd_args = Vec::new();
    let binary = if triple.object_format() == ObjectContainerFormat::CoffPe {
        cmd_args.push(OsString::from("/NOLOGO"));
        cmd_args.push(OsString::from("/DLL"));
        cmd_args.push(OsString::from("/EXPORT:olang_plugin_init"));
        let mut out_flag = OsString::from("/OUT:");
        out_flag.push(plan.exe_out.as_os_str());
        cmd_args.push(out_flag);
        let mut implib_flag = OsString::from("/IMPLIB:");
        implib_flag.push(plan.exe_out.with_extension("lib").as_os_str());
        cmd_args.push(implib_flag);
        for lib_dir in &tc.msvc_lib_dirs {
            let mut lp = OsString::from("/LIBPATH:");
            lp.push(lib_dir.as_os_str());
            cmd_args.push(lp);
        }
        cmd_args.push(entry_obj.as_os_str().to_owned());
        for obj in link_objects {
            cmd_args.push(obj.as_os_str().to_owned());
        }
        if let Some(ps) = plan.prepared_stdlib
            && ports.fs.exists(&ps.archive_path)
        {
            cmd_args.push(ps.archive_path.as_os_str().to_owned());
        }
        if ports.fs.exists(&tc.libolang_rt_path) {
            cmd_args.push(tc.libolang_rt_path.as_os_str().to_owned());
        }
        for extra in args.ccopts.iter().chain(&args.cclibs) {
            cmd_args.push(OsString::from(extra));
        }
        append_coff_import_libraries(&mut cmd_args, tc, args, triple);
        tc.linker.1.clone()
    } else {
        cmd_args.push(OsString::from("-shared"));
        if triple.object_format() == ObjectContainerFormat::MachO {
            cmd_args.push(OsString::from("-Wl,-undefined,dynamic_lookup"));
        } else {
            cmd_args.push(OsString::from("-Wl,-z,notext"));
        }
        cmd_args.push(entry_obj.as_os_str().to_owned());
        for obj in link_objects {
            cmd_args.push(obj.as_os_str().to_owned());
        }
        for extra in args.ccopts.iter().chain(&args.cclibs) {
            cmd_args.push(OsString::from(extra));
        }
        cmd_args.push(OsString::from("-o"));
        cmd_args.push(plan.exe_out.as_os_str().to_owned());
        tc.cc_bin.clone()
    };
    let spec = CommandSpec {
        binary,
        args: cmd_args,
        working_dir: None,
        env: host_toolchain_env(),
        timeout: TimeoutMillis::ONE_HUNDRED_TWENTY_SECONDS,
    };
    run_checked_link_command(&spec, plan.exe_out, ports.runner)
}

/// Type-checks the synthesized `-pack` wrapper module and writes its `.cmi`/`.ocmi`, `.cmt`/`.ocmt`,
/// and `.cmx`/`.ocmx` sidecars.
///
/// # Arguments
/// * `user_units` - Ordered packed child units.
/// * `plan` - [`FinalLinkPlan`].
/// * `args` - [`OlangDriverArgs`].
/// * `triple` - Target [`TargetTriple`].
/// * `tc` - [`DriverToolchainPaths`].
/// * `ports` - [`DriverPorts`].
///
/// # Returns
/// Tuple `(pack_lower, typed, out_is_cmx)`.
///
/// # Errors
/// Returns [`OlangError`] on semantic or filesystem write failure.
fn emit_packed_module_sidecars_and_typecheck(
    user_units: &[LinkedUnitSpec],
    plan: &FinalLinkPlan<'_>,
    args: &OlangDriverArgs,
    triple: &TargetTriple,
    tc: &DriverToolchainPaths,
    ports: &DriverPorts<'_>,
) -> OlangResult<(String, TypedModule, bool)> {
    let pack_cap = unit_name_from_path(plan.exe_out)?;
    let pack_lower = pack_cap.to_ascii_lowercase();
    let dot_dir = Path::new(".");
    let out_dir = plan
        .exe_out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(dot_dir);
    ports.fs.create_dir_all(out_dir)?;

    let mut search_dirs: Vec<PathBuf> = vec![plan.work_dir.to_path_buf(), out_dir.to_path_buf()];
    for inp in &args.inputs {
        if let DriverInput::OcamlCompiledUnit(p)
        | DriverInput::NativeObject(p)
        | DriverInput::Implementation(p)
        | DriverInput::Interface(p) = inp
            && let Some(parent) = p.parent().filter(|d| !d.as_os_str().is_empty())
        {
            let dir_buf = parent.to_path_buf();
            if !search_dirs.contains(&dir_buf) {
                search_dirs.push(dir_buf);
            }
        }
    }
    for d in args.include_dirs.iter().chain(&args.hidden_include_dirs) {
        search_dirs.push(resolve_plus_include_dir(d, Some(&tc.stdlib_src_dir)));
    }
    if let Some(ps) = plan.prepared_stdlib {
        search_dirs.push(ps.cmi_dir.clone());
    }
    let pack_cmi = out_dir.join(format!(
        "{pack_lower}.{}",
        args.artifact_ext_style.cmi_ext()
    ));
    let pack_ml_path = out_dir.join(format!("{pack_lower}.ml"));
    let pack_src = synthesize_packed_module_ml_source(user_units);
    let sema_cfg = SemaConfig {
        include_dirs: search_dirs,
        emit_ocmi_output: Some(pack_cmi.clone()),
        ..SemaConfig::default()
    };
    let typed = check_implementation(&pack_ml_path, &pack_src, &sema_cfg, Some(ports.fs))?;
    let _ = emit_verified_cmi(&typed, &pack_ml_path, &sema_cfg, Some(ports.fs))?;
    if args.bin_annot == BinAnnotMode::EmitOcmt {
        OcmtSummary::from_typed_module(&typed, &pack_ml_path).write_to_fs(
            ports.fs,
            &pack_cmi.with_extension(args.artifact_ext_style.cmt_impl_ext()),
        )?;
    }
    let summary = OcmxSummary {
        unit_name: UpperIdent::new(typed.unit_name.clone())?,
        target_triple: triple.clone(),
        opt_level: args.opt_level,
        exported_symbols: Vec::new(),
        constant_closures: Vec::new(),
        inlineable_functions: Vec::new(),
    };
    summary.write_to_fs(
        ports.fs,
        &pack_cmi.with_extension(args.artifact_ext_style.cmx_ext()),
    )?;
    let out_is_cmx = plan
        .exe_out
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("cmx") || e.eq_ignore_ascii_case("ocmx"));
    if out_is_cmx {
        summary.write_to_fs(ports.fs, plan.exe_out)?;
    }
    Ok((pack_lower, typed, out_is_cmx))
}

/// Builds a packed composite OCaml module (`-pack`) emitting `<out>.ocmi`/`.cmi`, `<out>.ocmx`/`.cmx`, and merged `<out>.o`.
///
/// # Arguments
/// * `user_units` - Ordered child units packed into the composite module.
/// * `link_objects` - Child `.o`/`.obj` object paths.
/// * `plan` - [`FinalLinkPlan`].
/// * `args` - Driver CLI configuration.
/// * `triple` - Target [`TargetTriple`].
/// * `tc` - [`DriverToolchainPaths`].
/// * `ports` - [`DriverPorts`] bundle.
///
/// # Errors
/// Returns [`OlangError`] on packed wrapper compilation or relocatable object merge failure.
fn finalize_packed_module_mode(
    user_units: &[LinkedUnitSpec],
    link_objects: &[PathBuf],
    plan: &FinalLinkPlan<'_>,
    args: &OlangDriverArgs,
    triple: &TargetTriple,
    tc: &DriverToolchainPaths,
    ports: &DriverPorts<'_>,
) -> OlangResult<()> {
    let (pack_lower, typed, out_is_cmx) =
        emit_packed_module_sidecars_and_typecheck(user_units, plan, args, triple, tc, ports)?;
    let (mut hloml_spec, _) = lower_typed_module_with_ocmx(&typed, &ImportedOcmxTable::default())?;
    let child_rewrites: Vec<(String, String)> = user_units
        .iter()
        .filter(|u| u.unit_sym != sanitize_symbol(&u.unit_name))
        .map(|u| (u.unit_name.clone(), u.unit_sym.clone()))
        .collect();
    if !child_rewrites.is_empty() {
        rewrite_mlir_spec_for_pack(
            &mut hloml_spec,
            &typed.unit_name,
            &typed.unit_name,
            &child_rewrites,
        );
    }
    let gc_mode = GcRootLoweringMode::default_for_target(triple);
    let mut mlir_be = MeliorBackend::new();
    let base_mlir = lower_hloml_spec_to_llvm_dialect_with_mode(
        &typed.unit_name,
        &hloml_spec,
        gc_mode,
        &mut mlir_be,
    )?;
    let slot_paths = collect_nested_slot_paths(&typed.sig_body, &typed.arena);
    let wrapped = append_unit_export_wrappers_with_mode(
        base_mlir.as_str(),
        &typed.unit_name,
        &slot_paths,
        gc_mode,
        stackmap_symbol_for_triple(triple),
    );
    let pack_sym = LinkedUnitSpec::from_unit_name(&typed.unit_name).unit_sym;
    let augmented = inject_packed_child_inits_into_mlir(&wrapped, &pack_sym, user_units);
    let wrapper_obj = plan
        .work_dir
        .join(format!("pack_wrapper_{pack_lower}.{}", plan.obj_ext));
    compile_synthetic_mlir_stub_object(
        &typed.unit_name,
        augmented,
        &wrapper_obj,
        plan.work_dir,
        args,
        triple,
        ports,
    )?;

    let mut all_objs = vec![wrapper_obj];
    all_objs.extend(link_objects.iter().cloned());
    let obj_dest = if out_is_cmx {
        plan.exe_out.with_extension(plan.obj_ext)
    } else {
        plan.exe_out.to_path_buf()
    };
    merge_relocatable_objects(&all_objs, &obj_dest, triple, tc, ports)
}

/// Merges `objs` into a single relocatable object `dest` via `cc -r -nostdlib` (or COFF static archiver).
///
/// # Arguments
/// * `objs` - Member `.o`/`.obj` paths.
/// * `dest` - Destination relocatable `.o`/`.obj` path.
/// * `triple` - Target [`TargetTriple`].
/// * `tc` - [`DriverToolchainPaths`].
/// * `ports` - [`DriverPorts`] bundle.
///
/// # Errors
/// Returns [`OlangError`] if merging fails.
fn merge_relocatable_objects(
    objs: &[PathBuf],
    dest: &Path,
    triple: &TargetTriple,
    tc: &DriverToolchainPaths,
    ports: &DriverPorts<'_>,
) -> OlangResult<()> {
    if triple.object_format() == ObjectContainerFormat::CoffPe {
        return archive_stdlib_objects(
            (tc.archiver.0, tc.archiver.1.as_path()),
            dest,
            objs,
            ports.fs,
            ports.runner,
        );
    }
    let mut cmd_args = vec![OsString::from("-r"), OsString::from("-nostdlib")];
    for o in objs {
        cmd_args.push(o.as_os_str().to_owned());
    }
    cmd_args.push(OsString::from("-o"));
    cmd_args.push(dest.as_os_str().to_owned());
    let spec = CommandSpec {
        binary: tc.cc_bin.clone(),
        args: cmd_args,
        working_dir: None,
        env: host_toolchain_env(),
        timeout: TimeoutMillis::ONE_HUNDRED_TWENTY_SECONDS,
    };
    run_checked_link_command(&spec, dest, ports.runner)
}

/// Packages C-embeddable OCaml objects or libraries for `-output-obj` and `-output-complete-obj`.
///
/// # Arguments
/// * `user_units` - Ordered user and precompiled OCaml units.
/// * `link_objects` - Compiled unit and C stub `.o`/`.obj` paths.
/// * `plan` - [`FinalLinkPlan`].
/// * `args` - Driver CLI configuration.
/// * `triple` - Target [`TargetTriple`].
/// * `tc` - [`DriverToolchainPaths`].
/// * `ports` - [`DriverPorts`] bundle.
///
/// # Errors
/// Returns [`OlangError`] on embedded startup codegen, archiving, or linker failure.
fn finalize_output_obj_mode(
    user_units: &[LinkedUnitSpec],
    link_objects: &[PathBuf],
    plan: &FinalLinkPlan<'_>,
    args: &OlangDriverArgs,
    triple: &TargetTriple,
    tc: &DriverToolchainPaths,
    ports: &DriverPorts<'_>,
) -> OlangResult<()> {
    let is_complete = args.link_artifact_mode == LinkArtifactMode::OutputCompleteObj;
    let mut all_units = initial_stdlib_linked_units(plan.prepared_stdlib);
    all_units.extend(user_units.iter().cloned());
    if !plan.any_unit_retains_effects {
        all_units.retain(|u| u.unit_name != "Effect");
    }
    let startup_obj = plan
        .work_dir
        .join(format!("olang_embedded_startup.{}", plan.obj_ext));
    let stub_mlir = synthesize_embedded_obj_startup_llvm_mlir(&all_units, args.stdlib_mode, triple);
    compile_synthetic_mlir_stub_object(
        "olang_embedded_init",
        stub_mlir,
        &startup_obj,
        plan.work_dir,
        args,
        triple,
        ports,
    )?;

    let mut inputs = vec![startup_obj];
    inputs.extend(link_objects.iter().cloned());
    if is_complete {
        if let Some(ps) = plan.prepared_stdlib
            && ports.fs.exists(&ps.archive_path)
        {
            inputs.push(ps.archive_path.clone());
        }
        inputs.push(tc.libolang_rt_path.clone());
    }

    let is_static_lib = plan
        .exe_out
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("a") || e.eq_ignore_ascii_case("lib"));
    if is_static_lib {
        let effective_ar = if tc.archiver.0 == olang_types::compiler::StaticArchiverFlavor::PosixAr
        {
            (
                olang_types::compiler::StaticArchiverFlavor::PosixAr,
                tc.ar_bin.as_path(),
            )
        } else {
            (tc.archiver.0, tc.archiver.1.as_path())
        };
        return archive_stdlib_objects(effective_ar, plan.exe_out, &inputs, ports.fs, ports.runner);
    }
    let is_shared_lib = plan.exe_out.extension().is_some_and(|e| {
        e.eq_ignore_ascii_case("so")
            || e.eq_ignore_ascii_case("dylib")
            || e.eq_ignore_ascii_case("dll")
            || e.eq_ignore_ascii_case("cmxs")
    });
    if is_shared_lib {
        let mut cmd_args = vec![OsString::from("-shared")];
        if !is_complete && triple.object_format() == ObjectContainerFormat::MachO {
            cmd_args.push(OsString::from("-Wl,-undefined,dynamic_lookup"));
        }
        for p in &inputs {
            cmd_args.push(p.as_os_str().to_owned());
        }
        if is_complete {
            cmd_args.push(OsString::from("-lm"));
            cmd_args.push(OsString::from("-lpthread"));
        }
        for extra in args.ccopts.iter().chain(&args.cclibs) {
            cmd_args.push(OsString::from(extra));
        }
        cmd_args.push(OsString::from("-o"));
        cmd_args.push(plan.exe_out.as_os_str().to_owned());
        let spec = CommandSpec {
            binary: tc.cc_bin.clone(),
            args: cmd_args,
            working_dir: None,
            env: host_toolchain_env(),
            timeout: TimeoutMillis::ONE_HUNDRED_TWENTY_SECONDS,
        };
        return run_checked_link_command(&spec, plan.exe_out, ports.runner);
    }
    merge_relocatable_objects(&inputs, plan.exe_out, triple, tc, ports)
}

/// Synthesizes and emits `@olang_program_entry` (`main`) into `olang_startup.o` without an explicit toolchain.
///
/// # Arguments
/// * `linked_units` - Ordered linked OCaml compilation units.
/// * `args` - Driver CLI configuration.
/// * `work_dir` - Ephemeral build directory.
/// * `triple` - Target [`TargetTriple`].
/// * `ports` - [`DriverPorts`] bundle.
///
/// # Returns
/// Path to written `olang_startup.o`.
///
/// # Errors
/// Returns [`OlangError`] on LLVM codegen or I/O failure.
pub fn compile_startup_object(
    linked_units: &[LinkedUnitSpec],
    args: &OlangDriverArgs,
    work_dir: &Path,
    triple: &TargetTriple,
    ports: &DriverPorts<'_>,
) -> OlangResult<PathBuf> {
    compile_startup_object_with_toolchain(linked_units, args, work_dir, triple, None, ports)
}

/// Synthesizes `olang_startup.o`, adapting `WebAssembly` startup generation to discovered WASI `crt1` objects.
///
/// # Arguments
/// * `linked_units` - Ordered linked OCaml compilation units.
/// * `args` - Driver CLI configuration.
/// * `work_dir` - Ephemeral build directory.
/// * `triple` - Target [`TargetTriple`].
/// * `tc` - Optional [`DriverToolchainPaths`] inspected for WASI `crt1` / `libc.a`.
/// * `ports` - [`DriverPorts`] bundle.
///
/// # Returns
/// Path to written `olang_startup.o`.
///
/// # Errors
/// Returns [`OlangError`] on LLVM codegen or I/O failure.
pub fn compile_startup_object_with_toolchain(
    linked_units: &[LinkedUnitSpec],
    args: &OlangDriverArgs,
    work_dir: &Path,
    triple: &TargetTriple,
    tc: Option<&DriverToolchainPaths>,
    ports: &DriverPorts<'_>,
) -> OlangResult<PathBuf> {
    compile_startup_object_with_wasm_effects(
        linked_units,
        args,
        work_dir,
        triple,
        tc,
        (
            WasmStartupEffectsMode::ElidedNoop,
            &RtOptionalSubsystem::ALL,
            StartupRuntimeMode::FullRuntime,
        ),
        ports,
    )
}

/// Synthesizes `olang_startup.o` with an explicit [`WasmStartupEffectsMode`], [`RtOptionalSubsystem`] slice, and [`StartupRuntimeMode`].
///
/// # Arguments
/// * `linked_units` - Ordered linked OCaml compilation units.
/// * `args` - Driver CLI configuration.
/// * `work_dir` - Ephemeral build directory.
/// * `triple` - Target [`TargetTriple`].
/// * `tc` - Optional [`DriverToolchainPaths`] inspected for WASI `crt1` / `libc.a`.
/// * `startup_opts` - `(wasm_effects_mode, enabled_subsystems, runtime_mode)` startup options tuple.
/// * `ports` - [`DriverPorts`] bundle.
///
/// # Returns
/// Path to written `olang_startup.o`.
///
/// # Errors
/// Returns [`OlangError`] on LLVM codegen or I/O failure.
fn compile_startup_object_with_wasm_effects(
    linked_units: &[LinkedUnitSpec],
    args: &OlangDriverArgs,
    work_dir: &Path,
    triple: &TargetTriple,
    tc: Option<&DriverToolchainPaths>,
    startup_opts: (
        WasmStartupEffectsMode,
        &[RtOptionalSubsystem],
        StartupRuntimeMode,
    ),
    ports: &DriverPorts<'_>,
) -> OlangResult<PathBuf> {
    let (wasm_effects_mode, enabled_subsystems, runtime_mode) = startup_opts;
    let naming = ArtifactNamingConvention::for_object_format(triple.object_format());
    let startup_obj = work_dir.join(format!("olang_startup.{}", naming.object_extension()));
    let exec_model = args.effective_wasm_exec_model(triple);
    let has_wasi_crt = triple.object_format() == ObjectContainerFormat::Wasm
        && tc
            .and_then(|t| t.wasi_crt.crt1_for_exec_model(exec_model))
            .is_some_and(|(crt1, libc)| ports.fs.exists(crt1) && ports.fs.exists(libc));
    let requires_shadow_stack_fallback = linked_units
        .iter()
        .any(|u| u.frametable_mode == FrametableRegistrationMode::ShadowStackTable);
    let use_wasi_crt_reactor_ctors = has_wasi_crt && exec_model == WasmExecModel::Reactor;

    if requires_shadow_stack_fallback || use_wasi_crt_reactor_ctors {
        let startup_mlir = if use_wasi_crt_reactor_ctors {
            synthesize_wasi_crt_reactor_startup_llvm_mlir_with_subsystems(
                linked_units,
                enabled_subsystems,
            )
        } else {
            synthesize_startup_llvm_mlir_for_target_with_subsystems(
                linked_units,
                args.stdlib_mode,
                triple,
                enabled_subsystems,
            )
        };
        let verified_startup = VerifiedMlirText::new(startup_mlir);
        let startup_meta = SourceUnitMetadata::new(
            NonEmptyText::new("olang_program_entry")?,
            NonEmptyText::new("olang_startup.ml")?,
            work_dir,
            LineNumber::ONE,
        );
        let entry_opt_level = match args.lto_mode {
            LtoMode::Disabled => OptimizationLevel::O0,
            LtoMode::ThinLto | LtoMode::FullLto => args.opt_level,
        };
        let startup_req = CodegenRequest::new(
            triple.clone(),
            entry_opt_level,
            CodegenArtifactKind::NativeObject,
            startup_meta,
        )
        .with_lto_mode(args.lto_mode);
        let startup_out =
            compile_llvm_dialect_module(ports.llvm_target, &verified_startup, &startup_req)?;
        ports.fs.write_bytes(&startup_obj, startup_out.as_bytes())?;
        return Ok(startup_obj);
    }

    let startup_stackmap_symbol = match triple.object_format() {
        ObjectContainerFormat::MachO
        | ObjectContainerFormat::CoffPe
        | ObjectContainerFormat::Wasm => None,
        ObjectContainerFormat::Elf => {
            let sym = stackmap_symbol_for_triple(triple);
            (!sym.is_empty()).then(|| sym.to_owned())
        }
    };
    let wasm_crt_mode = if has_wasi_crt {
        WasmStartupCrtMode::ExternalCrtMain
    } else {
        WasmStartupCrtMode::StandaloneWasiStart
    };
    let startup_lto_mode = if triple.is_wasm() {
        LtoMode::Disabled
    } else {
        args.lto_mode
    };
    let mut startup_spec = StartupEntrySpec::new(
        triple.clone(),
        startup_lto_mode,
        startup_stackmap_symbol,
        linked_units
            .iter()
            .map(|u| format!("{}__init", u.unit_sym))
            .collect(),
    )
    .with_wasm_crt_mode(wasm_crt_mode)
    .with_wasm_effects_mode(wasm_effects_mode)
    .with_enabled_subsystems(enabled_subsystems.to_vec())
    .with_runtime_mode(runtime_mode);
    if triple.object_format() == ObjectContainerFormat::Wasm {
        startup_spec = startup_spec.with_wasm_exec_model(exec_model);
    }
    let startup_out = ports.llvm_target.emit_startup_entry_object(&startup_spec)?;
    ports.fs.write_bytes(&startup_obj, startup_out.as_bytes())?;
    Ok(startup_obj)
}

/// Reports whether `triple` targets an ELF POSIX/BSD operating system (`linux`, `freebsd`, `openbsd`,
/// `netbsd`, `dragonfly`, `illumos`, or `solaris`).
///
/// # Arguments
/// * `triple` - Target [`TargetTriple`].
///
/// # Returns
/// `true` when `triple` matches a recognized ELF POSIX/BSD system.
#[must_use]
pub fn is_elf_posix_triple(triple: &TargetTriple) -> bool {
    let raw = triple.as_str().to_ascii_lowercase();
    raw.contains("linux")
        || raw.contains("freebsd")
        || raw.contains("openbsd")
        || raw.contains("netbsd")
        || raw.contains("dragonfly")
        || raw.contains("illumos")
        || raw.contains("solaris")
}

/// Computes platform-appropriate stack-size, dead-symbol stripping, and `ThinLTO` flags for the native linker
/// under default PIE and dead-strip policies.
///
/// # Arguments
/// * `triple` - Target [`TargetTriple`] (`aarch64-apple-darwin`, `x86_64-unknown-linux-gnu`, etc.).
/// * `debug_info` - [`DebugInfoMode`] (omits dead-symbol stripping when DWARF line tables are requested).
/// * `lto_mode` - [`LtoMode`] (`Disabled` or `ThinLto`).
/// * `lto_dylib_candidates` - Candidate paths to LLVM 23's `libLTO.dylib` probed via `fs` on Mach-O targets.
/// * `fs` - [`FsPort`] used to check `libLTO.dylib` existence.
///
/// # Returns
/// Ordered linker `OsString` flags.
#[must_use]
pub fn native_linker_platform_flags(
    triple: &TargetTriple,
    debug_info: DebugInfoMode,
    lto_mode: LtoMode,
    lto_dylib_candidates: &[PathBuf],
    fs: &dyn FsPort,
) -> Vec<OsString> {
    native_linker_platform_flags_with_options(
        triple,
        debug_info,
        lto_mode,
        (LinkAllMode::DefaultDeadStrip, PieLinkMode::DefaultPie),
        lto_dylib_candidates,
        fs,
    )
}

/// Computes platform-appropriate linker flags honoring `-linkall` (`LinkAllMode`) and `-no-pie` (`PieLinkMode`).
///
/// ELF targets emit ASLR-hardened PIE executables by default (omitting `-no-pie` unless
/// [`PieLinkMode::ExplicitNoPie`] is requested), and [`LinkAllMode::LinkAll`] omits
/// `-Wl,-dead_strip` on Mach-O and `-Wl,--gc-sections` on ELF.
///
/// # Arguments
/// * `triple` - Target [`TargetTriple`].
/// * `debug_info` - [`DebugInfoMode`].
/// * `lto_mode` - [`LtoMode`].
/// * `policies` - `(LinkAllMode, PieLinkMode)` tuple.
/// * `lto_dylib_candidates` - Candidate `libLTO.dylib` or `ld.lld` paths.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Ordered linker `OsString` flags.
#[must_use]
pub fn native_linker_platform_flags_with_options(
    triple: &TargetTriple,
    debug_info: DebugInfoMode,
    lto_mode: LtoMode,
    policies: (LinkAllMode, PieLinkMode),
    lto_dylib_candidates: &[PathBuf],
    fs: &dyn FsPort,
) -> Vec<OsString> {
    native_linker_platform_flags_with_strip(
        triple,
        debug_info,
        lto_mode,
        (policies.0, policies.1, SymbolStripMode::RetainSymbols),
        lto_dylib_candidates,
        fs,
    )
}

/// Computes platform-appropriate linker flags honoring `-linkall`, `-no-pie`, and `-s` (`SymbolStripMode`).
///
/// Function symbol names are retained by default (`SymbolStripMode::RetainSymbols`); `-Wl,-x -Wl,-S`
/// on Mach-O and `-Wl,-s` on ELF are emitted only when [`SymbolStripMode::StripSymbols`] (`-s`) is
/// explicitly requested and debug metadata is disabled.
///
/// # Arguments
/// * `triple` - Target [`TargetTriple`].
/// * `debug_info` - [`DebugInfoMode`].
/// * `lto_mode` - [`LtoMode`].
/// * `policies` - `(LinkAllMode, PieLinkMode, SymbolStripMode)` tuple.
/// * `lto_dylib_candidates` - Candidate `libLTO.dylib` or `ld.lld` paths.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Ordered linker `OsString` flags.
#[must_use]
pub fn native_linker_platform_flags_with_strip(
    triple: &TargetTriple,
    debug_info: DebugInfoMode,
    lto_mode: LtoMode,
    policies: (LinkAllMode, PieLinkMode, SymbolStripMode),
    lto_dylib_candidates: &[PathBuf],
    fs: &dyn FsPort,
) -> Vec<OsString> {
    let (link_all, pie_mode, symbol_strip) = policies;
    let raw = triple.as_str();
    let is_macho = raw.contains("darwin") || raw.contains("macos");
    let is_elf = is_elf_posix_triple(triple);
    let mut flags = Vec::new();
    if is_macho {
        flags.push(OsString::from("-Wl,-stack_size,0x4000000"));
        if debug_info == DebugInfoMode::Disabled {
            if link_all == LinkAllMode::DefaultDeadStrip {
                flags.push(OsString::from("-Wl,-dead_strip"));
                flags.push(OsString::from("-Wl,-exported_symbol,_main"));
            }
            if symbol_strip == SymbolStripMode::StripSymbols {
                flags.push(OsString::from("-Wl,-x"));
                flags.push(OsString::from("-Wl,-S"));
            }
        }
        if matches!(lto_mode, LtoMode::ThinLto | LtoMode::FullLto) {
            let lto_flag = if lto_mode == LtoMode::ThinLto {
                "-flto=thin"
            } else {
                "-flto"
            };
            flags.push(OsString::from(lto_flag));
            if let Some(dylib) = lto_dylib_candidates.iter().find(|p| fs.exists(p)) {
                flags.push(OsString::from(format!(
                    "-Wl,-lto_library,{}",
                    dylib.display()
                )));
            }
        }
    } else if is_elf {
        if pie_mode == PieLinkMode::ExplicitNoPie {
            flags.push(OsString::from("-no-pie"));
        } else {
            flags.push(OsString::from("-Wl,-z,notext"));
        }
        flags.push(OsString::from("-Wl,-z,stack-size=67108864"));
        if debug_info == DebugInfoMode::Disabled {
            if link_all == LinkAllMode::DefaultDeadStrip {
                flags.push(OsString::from("-Wl,--gc-sections"));
            }
            if symbol_strip == SymbolStripMode::StripSymbols {
                flags.push(OsString::from("-Wl,-s"));
            }
        }
        if matches!(lto_mode, LtoMode::ThinLto | LtoMode::FullLto) {
            let lto_flag = if lto_mode == LtoMode::ThinLto {
                "-flto=thin"
            } else {
                "-flto"
            };
            flags.push(OsString::from(lto_flag));
            if lto_dylib_candidates.iter().any(|p| fs.exists(p)) {
                flags.push(OsString::from("-fuse-ld=lld"));
            }
        }
    }
    flags
}

/// Returns ordered candidate paths for LLVM 23's `libLTO.dylib` on macOS hosts or `ld.lld` on ELF hosts.
///
/// # Arguments
/// * `triple` - Target [`TargetTriple`] selecting Mach-O `libLTO.dylib` vs ELF `ld.lld` paths.
///
/// # Returns
/// Candidate LTO support binary/library filesystem paths.
#[must_use]
pub fn default_llvm23_lto_candidates_for_triple(triple: &TargetTriple) -> Vec<PathBuf> {
    let prefix = Path::new(option_env!("MLIR_SYS_230_PREFIX").unwrap_or("/usr/lib/llvm-23"));
    match triple.object_format() {
        ObjectContainerFormat::MachO => vec![
            prefix.join("lib").join("libLTO.dylib"),
            PathBuf::from("/opt/homebrew/opt/llvm@23/lib/libLTO.dylib"),
            PathBuf::from("/usr/local/opt/llvm@23/lib/libLTO.dylib"),
        ],
        ObjectContainerFormat::Elf | ObjectContainerFormat::CoffPe => vec![
            prefix.join("bin").join("ld.lld"),
            PathBuf::from("/usr/lib/llvm-23/bin/ld.lld"),
            PathBuf::from("/usr/bin/ld.lld-23"),
            PathBuf::from("/usr/bin/ld.lld"),
        ],
        ObjectContainerFormat::Wasm => Vec::new(),
    }
}

/// Ordered `(ld_binary, macos_sdk_root)` candidate pairs probed on Darwin hosts to bypass `/usr/bin/cc` `xcrun` overhead.
const MACHO_DIRECT_LD_SDK_CANDIDATES: [(&str, &str); 2] = [
    (
        "/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/ld",
        "/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk",
    ),
    (
        "/Library/Developer/CommandLineTools/usr/bin/ld",
        "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk",
    ),
];

/// Derives the `-platform_version macos <ver>` string matching `triple` (e.g. `"arm64-apple-darwin27.2.0"` -> `"27.2.0"`).
///
/// # Arguments
/// * `raw_triple` - Target triple string.
///
/// # Returns
/// Version string accepted by `ld -platform_version macos` without object-version mismatch warnings.
fn macho_platform_version_from_triple(raw_triple: &str) -> String {
    if let Some((_, after_darwin)) = raw_triple.split_once("darwin") {
        let ver: String = after_darwin
            .chars()
            .take_while(|c| c.is_ascii_digit() || *c == '.')
            .collect();
        if let Some((maj_s, rest)) = ver.split_once('.')
            && let Ok(darwin_maj) = maj_s.parse::<u32>()
        {
            let macos_maj = if darwin_maj >= 25 {
                darwin_maj
            } else {
                darwin_maj.saturating_sub(9).max(11)
            };
            return format!("{macos_maj}.{rest}");
        }
    }
    String::from("15.0.0")
}

/// Builds a direct Mach-O `ld` [`CommandSpec`] on Darwin when debug info and LTO are disabled.
///
/// Falls back to `None` unless `tc.cc_bin` is `"cc"` and a local `(ld, MacOSX.sdk)` pair exists on `fs`.
///
/// # Arguments
/// * `tc` - [`DriverToolchainPaths`].
/// * `link_objects` - Ordered `.o` and `.a` inputs.
/// * `prepared_stdlib` - Optional [`PreparedStdlib`] archive.
/// * `exe_out` - Destination executable path.
/// * `args` - Driver CLI configuration.
/// * `triple` - Target [`TargetTriple`].
/// * `fs` - [`FsPort`] probed for `ld` and `MacOSX.sdk`.
///
/// # Returns
/// `Some(CommandSpec)` invoking `ld` directly, or `None` to fall back to `tc.cc_bin`.
#[must_use]
pub fn try_build_direct_macho_ld_spec(
    tc: &DriverToolchainPaths,
    link_objects: &[PathBuf],
    prepared_stdlib: Option<&PreparedStdlib>,
    exe_out: &Path,
    args: &OlangDriverArgs,
    triple: &TargetTriple,
    fs: &dyn FsPort,
) -> Option<CommandSpec> {
    let raw = triple.as_str();
    let is_macho = raw.contains("darwin") || raw.contains("macos");
    let has_dynlink = args
        .inputs
        .iter()
        .any(|i| matches!(i, DriverInput::CompanionArchive(CompanionLibrary::Dynlink)));
    if !is_macho
        || args.effective_debug_info(triple) != DebugInfoMode::Disabled
        || args.lto_mode != LtoMode::Disabled
        || args.link_all == LinkAllMode::LinkAll
        || !args.ccopts.is_empty()
        || !args.cclibs.is_empty()
        || !args.dllibs.is_empty()
        || !args.dllpaths.is_empty()
        || has_dynlink
        || tc.cc_bin != Path::new("cc")
    {
        return None;
    }
    let (ld_str, sdk_str) = MACHO_DIRECT_LD_SDK_CANDIDATES
        .into_iter()
        .find(|(ld_p, sdk_p)| fs.exists(Path::new(ld_p)) && fs.exists(Path::new(sdk_p)))?;
    let arch = if raw.starts_with("x86_64") {
        "x86_64"
    } else {
        "arm64"
    };
    let macos_ver = macho_platform_version_from_triple(raw);
    let mut ld_args: Vec<OsString> = vec![
        OsString::from("-dynamic"),
        OsString::from("-arch"),
        OsString::from(arch),
        OsString::from("-platform_version"),
        OsString::from("macos"),
        OsString::from(&macos_ver),
        OsString::from(&macos_ver),
        OsString::from("-syslibroot"),
        OsString::from(sdk_str),
        OsString::from("-stack_size"),
        OsString::from("0x4000000"),
        OsString::from("-dead_strip"),
        OsString::from("-exported_symbol"),
        OsString::from("_main"),
    ];
    if args.symbol_strip == SymbolStripMode::StripSymbols {
        ld_args.push(OsString::from("-x"));
        ld_args.push(OsString::from("-S"));
    }
    for obj in link_objects {
        ld_args.push(obj.as_os_str().to_owned());
    }
    if let Some(ps) = prepared_stdlib
        && fs.exists(&ps.archive_path)
    {
        ld_args.push(ps.archive_path.as_os_str().to_owned());
    }
    ld_args.push(tc.libolang_rt_path.as_os_str().to_owned());
    ld_args.push(OsString::from("-lSystem"));
    ld_args.push(OsString::from("-o"));
    ld_args.push(exe_out.as_os_str().to_owned());
    Some(CommandSpec {
        binary: PathBuf::from(ld_str),
        args: ld_args,
        working_dir: None,
        env: host_toolchain_env(),
        timeout: TimeoutMillis::ONE_HUNDRED_TWENTY_SECONDS,
    })
}

/// Constructs the portable `cc`-driven link [`CommandSpec`] when direct Mach-O `ld` is bypassed.
///
/// # Arguments
/// * `tc` - [`DriverToolchainPaths`].
/// * `link_objects` - Ordered `.o` and `.a` inputs.
/// * `prepared_stdlib` - Optional [`PreparedStdlib`] archive.
/// * `exe_out` - Destination executable path.
/// * `args` - Driver CLI configuration.
/// * `triple` - Target [`TargetTriple`].
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// `cc` linker [`CommandSpec`].
fn build_cc_fallback_link_spec(
    tc: &DriverToolchainPaths,
    link_objects: &[PathBuf],
    prepared_stdlib: Option<&PreparedStdlib>,
    exe_out: &Path,
    args: &OlangDriverArgs,
    triple: &TargetTriple,
    fs: &dyn FsPort,
) -> CommandSpec {
    let mut link_args: Vec<OsString> = link_objects
        .iter()
        .map(|o| o.as_os_str().to_owned())
        .collect();
    if let Some(ps) = prepared_stdlib
        && fs.exists(&ps.archive_path)
    {
        link_args.push(ps.archive_path.as_os_str().to_owned());
    }
    link_args.push(tc.libolang_rt_path.as_os_str().to_owned());
    link_args.push(OsString::from("-lm"));
    link_args.push(OsString::from("-lpthread"));
    let has_dynlink = args
        .inputs
        .iter()
        .any(|i| matches!(i, DriverInput::CompanionArchive(CompanionLibrary::Dynlink)));
    let effective_link_all = if has_dynlink {
        LinkAllMode::LinkAll
    } else {
        args.link_all
    };
    link_args.extend(native_linker_platform_flags_with_strip(
        triple,
        args.effective_debug_info(triple),
        args.lto_mode,
        (effective_link_all, args.pie_mode, args.symbol_strip),
        &default_llvm23_lto_candidates_for_triple(triple),
        fs,
    ));
    if has_dynlink && is_elf_posix_triple(triple) {
        link_args.push(OsString::from("-Wl,--export-dynamic"));
    }
    for rp in &args.dllpaths {
        link_args.push(OsString::from(format!("-L{}", rp.display())));
        link_args.push(OsString::from(format!("-Wl,-rpath,{}", rp.display())));
    }
    for dl in &args.dllibs {
        let normalized = dl
            .strip_prefix("dll")
            .map_or_else(|| dl.clone(), |rest| format!("-l{rest}"));
        link_args.push(OsString::from(normalized));
    }
    for extra in args.ccopts.iter().chain(&args.cclibs) {
        link_args.push(OsString::from(extra));
    }
    if args.linker_override == LinkerOverride::ForceLld
        && !link_args.contains(&OsString::from("-fuse-ld=lld"))
    {
        link_args.push(OsString::from("-fuse-ld=lld"));
    }
    link_args.push(OsString::from("-o"));
    link_args.push(exe_out.as_os_str().to_owned());

    CommandSpec {
        binary: tc.cc_bin.clone(),
        args: link_args,
        working_dir: None,
        env: host_toolchain_env(),
        timeout: TimeoutMillis::ONE_HUNDRED_TWENTY_SECONDS,
    }
}

/// Maximum aggregate COFF linker command-line length before spilling arguments into `@<work_dir>/link_args.rsp`.
pub const COFF_RSP_THRESHOLD_CHARS: usize = 8_000;

/// Spills `link_args` into `@<work_dir>/link_args.rsp` when aggregate length exceeds [`COFF_RSP_THRESHOLD_CHARS`].
///
/// # Arguments
/// * `link_args` - Prepared COFF linker arguments.
/// * `work_dir` - Build directory for `link_args.rsp`.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Either `link_args` directly or a 1-element `["@<work_dir>/link_args.rsp"]` vector.
///
/// # Errors
/// Returns [`OlangError::Io`] if writing `link_args.rsp` fails.
fn maybe_spill_coff_rsp_args(
    link_args: Vec<OsString>,
    work_dir: &Path,
    fs: &dyn FsPort,
) -> OlangResult<Vec<OsString>> {
    let total_chars: usize = link_args.iter().map(|a| a.len().saturating_add(1)).sum();
    if total_chars <= COFF_RSP_THRESHOLD_CHARS {
        return Ok(link_args);
    }
    let rsp_path = work_dir.join("link_args.rsp");
    let mut rsp_body = String::with_capacity(total_chars.saturating_add(64));
    for item in &link_args {
        let s = item.to_string_lossy();
        rsp_body.push_str(&quote_coff_rsp_arg(&s));
        rsp_body.push('\n');
    }
    fs.write_bytes(&rsp_path, rsp_body.as_bytes())?;
    let mut at_arg = OsString::from("@");
    at_arg.push(rsp_path.as_os_str());
    Ok(vec![at_arg])
}
///
/// Quotes a single COFF response-file argument when whitespace or double quotes appear.
///
/// # Arguments
/// * `raw` - Raw UTF-8 argument string.
///
/// # Returns
/// Response-file token accepted by both `lld-link.exe` and Microsoft `link.exe`.
fn quote_coff_rsp_arg(raw: &str) -> String {
    if !raw.contains([' ', '\t', '"']) {
        return raw.to_owned();
    }
    let escaped = raw.replace('"', "\\\"");
    format!("\"{escaped}\"")
}

/// Appends CRT (`msvcrt.lib` vs `libcmt.lib`), PGO runtime, and Win32 import libraries onto `link_args`.
///
/// # Arguments
/// * `link_args` - Mutable COFF linker argument accumulator.
/// * `tc` - [`DriverToolchainPaths`].
/// * `args` - Driver CLI configuration.
/// * `triple` - Target [`TargetTriple`].
fn append_coff_import_libraries(
    link_args: &mut Vec<OsString>,
    tc: &DriverToolchainPaths,
    args: &OlangDriverArgs,
    triple: &TargetTriple,
) {
    if matches!(args.pgo_mode, PgoMode::InstrumentGenerate(_)) {
        if let Some(prof_lib) = &tc.msvc_profile_rt_lib {
            link_args.push(prof_lib.as_os_str().to_owned());
        } else {
            let arch_tok = match triple.arch_family() {
                TargetArchFamily::Aarch64 => "aarch64",
                TargetArchFamily::X86_64
                | TargetArchFamily::Riscv64
                | TargetArchFamily::Wasm32
                | TargetArchFamily::Wasm64
                | TargetArchFamily::Other => "x86_64",
            };
            link_args.push(OsString::from(format!("clang_rt.profile-{arch_tok}.lib")));
        }
    }
    let crt_libs: [&str; 4] = match args.msvc_crt {
        MsvcCrtLinkage::DynamicMd => ["msvcrt.lib", "vcruntime.lib", "ucrt.lib", "oldnames.lib"],
        MsvcCrtLinkage::StaticMt => [
            "libcmt.lib",
            "libvcruntime.lib",
            "libucrt.lib",
            "oldnames.lib",
        ],
    };
    for lib in crt_libs {
        link_args.push(OsString::from(lib));
    }
    for sys_lib in [
        "kernel32.lib",
        "ntdll.lib",
        "advapi32.lib",
        "bcrypt.lib",
        "userenv.lib",
        "ws2_32.lib",
        "synchronization.lib",
    ] {
        link_args.push(OsString::from(sys_lib));
    }
}

/// Appends COFF `/DEBUG` and `lld-link` LTO flags onto `link_args`.
///
/// # Arguments
/// * `link_args` - Mutable linker argument vector.
/// * `linker_flavor` - Resolved COFF [`NativeLinkerFlavor`].
/// * `exe_out` - Output executable path (used to derive `<exe>.pdb`).
/// * `tc` - [`DriverToolchainPaths`].
/// * `args` - [`OlangDriverArgs`].
/// * `triple` - Target [`TargetTriple`].
/// * `fs` - [`FsPort`] implementation.
fn append_coff_debug_and_lto_flags(
    link_args: &mut Vec<OsString>,
    linker_flavor: NativeLinkerFlavor,
    exe_out: &Path,
    tc: &DriverToolchainPaths,
    args: &OlangDriverArgs,
    triple: &TargetTriple,
    fs: &dyn FsPort,
) {
    if args.effective_debug_info(triple) == DebugInfoMode::CodeViewPdb {
        let dbg_flag = if linker_flavor == NativeLinkerFlavor::LldLinkCoff {
            "/DEBUG:GHASH"
        } else {
            "/DEBUG:FULL"
        };
        link_args.push(OsString::from(dbg_flag));
        let mut pdb_flag = OsString::from("/PDB:");
        pdb_flag.push(exe_out.with_extension("pdb").as_os_str());
        link_args.push(pdb_flag);
        link_args.push(OsString::from("/PDBALTPATH:%_PDB%"));
    }
    if linker_flavor == NativeLinkerFlavor::LldLinkCoff && args.lto_mode != LtoMode::Disabled {
        let opt_num: u8 = match args.opt_level {
            OptimizationLevel::O0 => 0,
            OptimizationLevel::O1 => 1,
            OptimizationLevel::O2 => 2,
            OptimizationLevel::O3 => 3,
        };
        link_args.push(OsString::from(format!("/opt:lldlto={opt_num}")));
        link_args.push(OsString::from("/opt:lldltojobs=all"));
        if args.lto_mode == LtoMode::ThinLto {
            let cache_dir = tc.cache_root_dir.join("thinlto-coff");
            let _ = fs.create_dir_all(&cache_dir);
            let mut cache_flag = OsString::from("/lldltocache:");
            cache_flag.push(cache_dir.as_os_str());
            link_args.push(cache_flag);
        }
    }
}

/// Constructs a direct COFF/PE `lld-link.exe` or Microsoft `link.exe` [`CommandSpec`].
///
/// Spills to `@<work_dir>/link_args.rsp` whenever total argument length exceeds [`COFF_RSP_THRESHOLD_CHARS`].
///
/// # Arguments
/// * `tc` - [`DriverToolchainPaths`].
/// * `link_objects` - Ordered `.obj` and `.lib` inputs.
/// * `prepared_stdlib` - Optional [`PreparedStdlib`] archive (`olang_stdlib_<mask>.lib`).
/// * `paths` - `(exe_out, work_dir)` destination executable and build directory paths.
/// * `args` - Driver CLI configuration.
/// * `triple` - Target [`TargetTriple`].
/// * `fs` - [`FsPort`] used to inspect archives, create `ThinLTO` cache dirs, and write `.rsp` files.
///
/// # Returns
/// Configured COFF native linker [`CommandSpec`].
///
/// # Errors
/// Returns [`OlangError`] if writing `@<work_dir>/link_args.rsp` fails.
pub fn build_coff_msvc_link_spec(
    tc: &DriverToolchainPaths,
    link_objects: &[PathBuf],
    prepared_stdlib: Option<&PreparedStdlib>,
    paths: (&Path, &Path),
    args: &OlangDriverArgs,
    triple: &TargetTriple,
    fs: &dyn FsPort,
) -> OlangResult<CommandSpec> {
    let (exe_out, work_dir) = paths;
    let (linker_flavor, linker_bin) = match tc.linker.0 {
        NativeLinkerFlavor::LldLinkCoff | NativeLinkerFlavor::MsvcLinkExe => tc.linker.clone(),
        NativeLinkerFlavor::MachODirectLd
        | NativeLinkerFlavor::PosixCcDriver
        | NativeLinkerFlavor::WasmLd
        | NativeLinkerFlavor::WasmComponentLd => (
            NativeLinkerFlavor::LldLinkCoff,
            PathBuf::from("lld-link.exe"),
        ),
    };
    let arch = triple.arch_family();
    let machine_flag = if arch == TargetArchFamily::Aarch64 {
        "/MACHINE:ARM64"
    } else {
        "/MACHINE:X64"
    };
    let mut out_flag = OsString::from("/OUT:");
    out_flag.push(exe_out.as_os_str());
    let mut link_args: Vec<OsString> = vec![
        OsString::from("/NOLOGO"),
        OsString::from("/SUBSYSTEM:CONSOLE"),
        OsString::from(machine_flag),
        OsString::from("/STACK:67108864"),
        out_flag,
        OsString::from("/INCLUDE:OLANG_COFF_STACKMAP_SENTINEL"),
        OsString::from("/HIGHENTROPYVA"),
        OsString::from("/DYNAMICBASE"),
        OsString::from("/NXCOMPAT"),
    ];
    for flag in ["/BREPRO", "/INCREMENTAL:NO"] {
        link_args.push(OsString::from(flag));
    }
    if args.link_all == LinkAllMode::DefaultDeadStrip {
        link_args.push(OsString::from("/OPT:REF"));
        link_args.push(OsString::from("/OPT:ICF"));
    } else {
        link_args.push(OsString::from("/OPT:NOREF"));
    }
    append_coff_debug_and_lto_flags(&mut link_args, linker_flavor, exe_out, tc, args, triple, fs);
    for lib_dir in &tc.msvc_lib_dirs {
        let mut lp = OsString::from("/LIBPATH:");
        lp.push(lib_dir.as_os_str());
        link_args.push(lp);
    }
    for obj in link_objects {
        link_args.push(obj.as_os_str().to_owned());
    }
    if let Some(ps) = prepared_stdlib
        && fs.exists(&ps.archive_path)
    {
        link_args.push(ps.archive_path.as_os_str().to_owned());
    }
    link_args.push(tc.libolang_rt_path.as_os_str().to_owned());
    for rp in &args.dllpaths {
        let mut lp = OsString::from("/LIBPATH:");
        lp.push(rp.as_os_str());
        link_args.push(lp);
    }
    for dl in &args.dllibs {
        let normalized = dl
            .strip_prefix("-l")
            .or_else(|| dl.strip_prefix("dll"))
            .map_or_else(|| dl.clone(), |base| format!("{base}.lib"));
        link_args.push(OsString::from(normalized));
    }
    for extra in args.ccopts.iter().chain(&args.cclibs) {
        link_args.push(OsString::from(extra));
    }
    append_coff_import_libraries(&mut link_args, tc, args, triple);

    let final_args = maybe_spill_coff_rsp_args(link_args, work_dir, fs)?;

    Ok(CommandSpec {
        binary: linker_bin,
        args: final_args,
        working_dir: None,
        env: host_toolchain_env(),
        timeout: TimeoutMillis::ONE_HUNDRED_TWENTY_SECONDS,
    })
}

/// Anchors a relative path against `cwd` when the anchored path exists in `fs`, preserving
/// Mach-O `N_OSO` stabs entries so `dsymutil` locates `.o` DWARF even for relative `-o <exe>`.
///
/// # Arguments
/// * `path` - Candidate object or executable [`Path`].
/// * `cwd` - Host working directory [`Path`].
/// * `fs` - [`FsPort`] queried for path existence.
///
/// # Returns
/// Absolute `cwd.join(path)` when `path.is_relative()` and `fs.exists(&abs)`, otherwise `path.to_path_buf()`.
fn anchor_macho_debug_path(path: &Path, cwd: &Path, fs: &dyn FsPort) -> PathBuf {
    if path.is_relative() {
        let abs = cwd.join(path);
        if fs.exists(&abs) {
            return std::fs::canonicalize(&abs).unwrap_or(abs);
        }
    }
    path.to_path_buf()
}

/// Invokes `wasm-ld`/`wasm-component-ld`, COFF `lld-link.exe`/`link.exe`, Mach-O `ld`, or POSIX `cc`.
///
/// Invokes the platform linker (`ld`, `cc`, `lld-link`, `wasm-ld`, or `wasm-component-ld`).
///
/// # Arguments
/// * `tc` - [`DriverToolchainPaths`].
/// * `link_objects` - Ordered `.o`/`.obj` and `.a`/`.lib`/`.wasm` inputs.
/// * `plan` - [`FinalLinkPlan`] containing `Stdlib`, output paths, and `WebAssembly` post-link state.
/// * `args` - Driver CLI configuration.
/// * `triple` - Target [`TargetTriple`].
/// * `ports` - [`DriverPorts`].
///
/// # Errors
/// Returns [`OlangError`] on non-zero linker exit, post-link `wasm-opt` failure, or bindings error.
fn invoke_native_linker(
    tc: &DriverToolchainPaths,
    link_objects: &[PathBuf],
    plan: &FinalLinkPlan<'_>,
    args: &OlangDriverArgs,
    triple: &TargetTriple,
    ports: &DriverPorts<'_>,
) -> OlangResult<()> {
    let exe_out = plan.exe_out;
    let work_dir = plan.work_dir;
    let prepared_stdlib = plan.prepared_stdlib;
    if triple.object_format() == ObjectContainerFormat::Wasm {
        return invoke_wasm_linker_and_postlink(tc, link_objects, plan, args, triple, ports);
    }
    let is_macho_dwarf = triple.object_format() == ObjectContainerFormat::MachO
        && args.effective_debug_info(triple) == DebugInfoMode::DwarfLineTables;
    let cwd_buf = std::env::current_dir().unwrap_or_default();
    let anchored_objects: Vec<PathBuf>;
    let effective_objects: &[PathBuf] = if is_macho_dwarf {
        anchored_objects = link_objects
            .iter()
            .map(|obj| anchor_macho_debug_path(obj, &cwd_buf, ports.fs))
            .collect();
        &anchored_objects
    } else {
        link_objects
    };
    let link_spec = if triple.object_format() == ObjectContainerFormat::CoffPe {
        build_coff_msvc_link_spec(
            tc,
            effective_objects,
            prepared_stdlib,
            (exe_out, work_dir),
            args,
            triple,
            ports.fs,
        )?
    } else {
        try_build_direct_macho_ld_spec(
            tc,
            effective_objects,
            prepared_stdlib,
            exe_out,
            args,
            triple,
            ports.fs,
        )
        .unwrap_or_else(|| {
            build_cc_fallback_link_spec(
                tc,
                effective_objects,
                prepared_stdlib,
                exe_out,
                args,
                triple,
                ports.fs,
            )
        })
    };
    let link_res = ports.runner.run_command(&link_spec)?;
    if !link_res.exit_code.is_success() {
        return Err(OlangError::NativeLink {
            executable: exe_out.to_path_buf(),
            reason: format!(
                "linker exited with code {}: {}",
                link_res.exit_code.raw_code(),
                link_res.stderr_utf8()?
            ),
        });
    }
    if ports.fs.exists(exe_out) && !ports.fs.is_executable(exe_out) {
        ports.fs.set_executable(exe_out)?;
    }
    if is_macho_dwarf {
        let dsymutil_bin = Path::new("/usr/bin/dsymutil");
        if ports.fs.exists(dsymutil_bin) {
            let dsym_target = anchor_macho_debug_path(exe_out, &cwd_buf, ports.fs);
            let dsym_spec = CommandSpec {
                binary: dsymutil_bin.to_path_buf(),
                args: vec![dsym_target.into_os_string()],
                working_dir: None,
                env: BTreeMap::new(),
                timeout: TimeoutMillis::ONE_HUNDRED_TWENTY_SECONDS,
            };
            let _ = ports.runner.run_command(&dsym_spec);
        }
    }
    Ok(())
}

/// Links a `WebAssembly` module or Component and runs post-link `wasm-opt`, DWARF, and bindings.
///
/// # Arguments
/// * `tc` - [`DriverToolchainPaths`].
/// * `link_objects` - Ordered `.o` and `.wasm` inputs.
/// * `plan` - [`FinalLinkPlan`] containing `Stdlib`, output paths, and `WebAssembly` metadata.
/// * `args` - Driver CLI configuration.
/// * `triple` - Target [`TargetTriple`].
/// * `ports` - [`DriverPorts`].
///
/// # Errors
/// Returns [`OlangError`] on `wasm-ld` failure, `wasm-opt` failure, validation error, or bindings collision.
fn invoke_wasm_linker_and_postlink(
    tc: &DriverToolchainPaths,
    link_objects: &[PathBuf],
    plan: &FinalLinkPlan<'_>,
    args: &OlangDriverArgs,
    triple: &TargetTriple,
    ports: &DriverPorts<'_>,
) -> OlangResult<()> {
    let exe_out = plan.exe_out;
    let work_dir = plan.work_dir;
    let prepared_stdlib = plan.prepared_stdlib;
    let wasm_unit_bindings = plan.wasm_unit_bindings;
    let any_unit_retains_effects = plan.any_unit_retains_effects;
    let extra_exports = collect_wasm_extra_exports(wasm_unit_bindings);
    let asyncify_policy = requires_postlink_asyncify(
        args,
        WasmEffectRetention::from_bool(any_unit_retains_effects),
    );
    let needs_asyncify = asyncify_policy.is_asyncify_required();
    let is_wasip2 = triple.abi_env() == TargetAbiEnv::WasiPreview2;

    let (strip_coord, linker_out) = if is_wasip2 && needs_asyncify {
        (
            WasmStripCoordination::CorePreAsyncifyForComponent,
            work_dir.join("wasip2_pre_component_core.wasm"),
        )
    } else {
        let explicit_opt = !matches!(
            args.wasm_opt_mode,
            WasmOptMode::AutoByOptLevel | WasmOptMode::Disabled
        );
        let will_run_opt = !is_wasip2
            && (needs_asyncify
                || (args
                    .wasm_opt_mode
                    .resolve_binaryen_level_flag(args.opt_level)
                    .is_some()
                    && (tc.wasm_opt_bin.is_some() || explicit_opt)));
        let coord = if will_run_opt || args.wasm_dwarf_mode == WasmDwarfSplitMode::SplitDebugFile {
            WasmStripCoordination::DeferStripToPostLink
        } else {
            WasmStripCoordination::StripInLinker
        };
        (coord, exe_out.to_path_buf())
    };

    let mut effective_objs = link_objects.to_vec();
    if !needs_asyncify
        && let Some(noop_obj) =
            maybe_compile_wasm_noop_asyncify_object(tc, work_dir, args, triple, ports)?
    {
        effective_objs.push(noop_obj);
    }

    let link_spec = build_wasm_ld_link_spec(
        &WasmLdLinkRequest {
            tc,
            link_objects: &effective_objs,
            prepared_stdlib,
            extra_exports: &extra_exports,
            exe_out: &linker_out,
            args,
            triple,
            strip_coord,
        },
        ports.fs,
    )?;
    let link_res = ports.runner.run_command(&link_spec)?;
    if !link_res.exit_code.is_success() {
        return Err(OlangError::NativeLink {
            executable: exe_out.to_path_buf(),
            reason: format!(
                "wasm linker exited with code {}: {}",
                link_res.exit_code.raw_code(),
                link_res.stderr_utf8()?
            ),
        });
    }

    finalize_postlink_wasm_artifacts(
        tc,
        (&linker_out, exe_out, work_dir),
        args,
        triple,
        asyncify_policy,
        (ports.fs, ports.runner),
    )?;
    let _ = emit_wasm_host_bindings(
        wasm_unit_bindings,
        exe_out,
        args.wasm_bindings_mode,
        triple,
        ports.fs,
    )?;
    Ok(())
}

/// Returns `true` when an FFI return type or any parameter type uses the `olang_wasm_*` string/bytes bridge.
///
/// # Arguments
/// * `return_kind` - FFI return [`olang_lower_hloml::wasm_ffi::WasmAbiValueKind`].
/// * `params` - FFI parameter descriptors.
///
/// # Returns
/// `true` when `return_kind` or any entry in `params` is `String` or `Bytes`.
fn wasm_sig_uses_string_bridge(
    return_kind: olang_lower_hloml::wasm_ffi::WasmAbiValueKind,
    params: &[olang_lower_hloml::wasm_ffi::WasmParamSpec],
) -> bool {
    use olang_lower_hloml::wasm_ffi::WasmAbiValueKind;
    matches!(
        return_kind,
        WasmAbiValueKind::String | WasmAbiValueKind::Bytes
    ) || params
        .iter()
        .any(|p| matches!(p.kind, WasmAbiValueKind::String | WasmAbiValueKind::Bytes))
}

/// Collects `[@@wasm_export]` symbol names plus `olang_wasm_*` string bridge helpers when required.
///
/// # Arguments
/// * `wasm_unit_bindings` - Extracted `[@@wasm_export]` / `[@@wasm_import]` descriptors across units.
///
/// # Returns
/// Ordered symbol names to export via `wasm-ld --export`.
#[must_use]
pub fn collect_wasm_extra_exports(wasm_unit_bindings: &[WasmModuleBindingsSpec]) -> Vec<String> {
    let mut extra_exports: Vec<String> = Vec::new();
    let mut uses_string_bridge = false;
    for spec in wasm_unit_bindings {
        for exp in &spec.exports {
            extra_exports.push(exp.export_name.clone());
            uses_string_bridge |= wasm_sig_uses_string_bridge(exp.return_kind, &exp.params);
        }
        for imp in &spec.imports {
            uses_string_bridge |= wasm_sig_uses_string_bridge(imp.return_kind, &imp.params);
        }
    }
    if uses_string_bridge {
        for sym in [
            "olang_wasm_alloc",
            "olang_wasm_free",
            "olang_wasm_alloc_ocaml_string",
            "olang_wasm_ocaml_string_ptr",
            "olang_wasm_ocaml_string_len",
        ] {
            extra_exports.push(String::from(sym));
        }
    }
    extra_exports
}

/// Emits weak no-op `wasm_asyncify_leaf` definitions into `work_dir` when `--asyncify` is not required.
///
/// # Arguments
/// * `tc` - [`DriverToolchainPaths`] referencing `libolang_rt.a`.
/// * `work_dir` - Ephemeral build directory.
/// * `args` - Driver CLI configuration.
/// * `triple` - Target [`TargetTriple`].
/// * `ports` - [`DriverPorts`].
///
/// # Returns
/// `Ok(Some(obj_path))` when `libolang_rt.a` contains `wasm_asyncify_leaf` symbols, or `Ok(None)`.
///
/// # Errors
/// Returns [`OlangError`] on I/O or LLVM codegen failure.
fn maybe_compile_wasm_noop_asyncify_object(
    tc: &DriverToolchainPaths,
    work_dir: &Path,
    args: &OlangDriverArgs,
    triple: &TargetTriple,
    ports: &DriverPorts<'_>,
) -> OlangResult<Option<PathBuf>> {
    if !ports.fs.exists(&tc.libolang_rt_path) {
        return Ok(None);
    }
    let rt_bytes = ports.fs.read_bytes(&tc.libolang_rt_path)?;
    let Some(stub_mlir) = synthesize_wasm_noop_asyncify_stubs_mlir(&rt_bytes) else {
        return Ok(None);
    };
    let obj_out = work_dir.join("olang_asyncify_noop.o");
    let meta = SourceUnitMetadata::new(
        NonEmptyText::new("olang_asyncify_noop")?,
        NonEmptyText::new("olang_asyncify_noop.ml")?,
        work_dir,
        LineNumber::ONE,
    );
    let opt = match args.lto_mode {
        LtoMode::Disabled => OptimizationLevel::O0,
        LtoMode::ThinLto | LtoMode::FullLto => args.opt_level,
    };
    let req = CodegenRequest::new(triple.clone(), opt, CodegenArtifactKind::NativeObject, meta)
        .with_lto_mode(args.lto_mode);
    let compiled =
        compile_llvm_dialect_module(ports.llvm_target, &VerifiedMlirText::new(stub_mlir), &req)?;
    ports.fs.write_bytes(&obj_out, compiled.as_bytes())?;
    Ok(Some(obj_out))
}
