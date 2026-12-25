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

/// `-a` `.cmxa`/`.cma` library archive, `-shared` `.cmxs` plugin, `-pack`, and `-output-obj` packaging.
pub mod archive_and_shared;
/// Single-unit textual, `-emit-cmi`, `-emit-hloml`/`-emit-oml`, `-S`, and `-c` codegen pipelines.
pub mod early_phases;
/// Platform-native ELF, Mach-O, COFF/MSVC `lld-link` `.rsp`, and `WebAssembly` final link orchestration.
pub mod native_linker;
/// Multi-unit dependency partitioning, interface staging, and topological DAG wave compilation.
pub mod parallel_schedule;

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use olang_codegen::{Llvm23TargetBackend, LlvmTargetPort};
use olang_error::{
    OlangError, OlangResult,
    warnings::{OcamlWarningNumber, WarningDisposition},
};
use olang_fc1::{PpxSyntaxKind, load_filtered_source_with_cookies};
use olang_mlir::{
    MeliorBackend, MlirBackendPort, PersistentMlirSession, VerifiedMlirText,
    builder::MlirModuleSpec,
};
use olang_opt as _;
use olang_ports::{
    fs::FsPort,
    process::{OSProcessRunner, ProcessPort},
};
use olang_rt as _;
use olang_sema::{
    SemaConfig, TypedModule, checker::SemaDiagnostic, cmi::format_sig_body_canonical,
    emit_verified_cmi,
};
use olang_syntax::{
    parser::{parse_implementation, parse_interface},
    unparse::{parse_and_unparse_implementation, parse_and_unparse_interface},
};
use olang_types::compiler::{DriverOutputKind, TargetTriple};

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
pub use archive_and_shared::{compile_startup_object, compile_startup_object_with_toolchain};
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
pub use native_linker::{
    COFF_RSP_THRESHOLD_CHARS, build_coff_msvc_link_spec, collect_wasm_extra_exports,
    default_llvm23_lto_candidates_for_triple, is_elf_posix_triple, native_linker_platform_flags,
    native_linker_platform_flags_with_options, native_linker_platform_flags_with_strip,
    try_build_direct_macho_ld_spec,
};
pub use parallel_schedule::{build_c_stub_compile_spec, compile_c_stub_to_object};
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

use early_phases::{
    SourceFlavor, insert_opened_module_roots, require_single_ml_or_mli, run_single_codegen_mode,
    run_textual_or_cmi_mode, sema_alias_mode, typecheck_by_flavor_with_args,
    with_implicit_stdlib_open,
};
use parallel_schedule::run_native_link_pipeline;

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
