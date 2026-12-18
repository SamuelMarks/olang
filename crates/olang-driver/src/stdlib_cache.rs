// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Relocatable toolchain discovery and cached `stdlib` `.ocmi` + `.o`/`.a` archive builder.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use olang_codegen::{
    CodegenArtifactKind, CodegenRequest, CrossModuleInlineMode, DebugInfoMode, ImportedOcmxTable,
    InlinableHlomlSnippet, LlvmTargetPort, LtoMode, MlirDialectPurity, OCMX_MAGIC,
    OcmxArtifactCache, OcmxExportSymbol, OcmxSummary, SourceUnitMetadata, StartupRuntimeMode,
    classify_hloml_fn_purity,
};
use olang_error::{OlangError, OlangResult};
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
use olang_ports::{
    fs::{FileStatMetadata, FsPort},
    process::{CommandSpec, ProcessPort},
};
use olang_sema::{
    SemaAliasDepsMode, SemaConfig, check_implementation, check_interface, cmi::OCMI_V2_MAGIC,
    emit_verified_cmi,
};
use olang_syntax::{
    ast::{ModExpr, ModPath, StructItem},
    lexer::{TokenKind, tokenize},
    parser::parse_implementation,
};
use olang_types::{
    WasmExecModel, WasmFeatureSet,
    compiler::{
        ArtifactNamingConvention, CCompilerFlavor, NativeLinkerFlavor, ObjectContainerFormat,
        OptimizationLevel, PgoMode, StaticArchiverFlavor, TargetCpuPolicy, TargetTriple,
        UpperIdent,
    },
    modes::TimeoutMillis,
    paths::NonEmptyText,
    span::LineNumber,
};

use crate::{
    archive::{
        discover_packed_siblings_in_dirs, mangle_for_pack_unit_name, rewrite_mlir_spec_for_pack,
        rewrite_ocmx_exports_for_pack,
    },
    cli::{CompanionLibrary, LinkerOverride},
    dep_graph::{
        AliasDepsMode, STDLIB_BUILD_ORDER, extract_free_module_refs_ml_with_mode,
        extract_free_module_refs_mli_with_mode, stdlib_build_waves, unit_name_from_path,
    },
    msvc_toolchain::{MsvcDiscoveryRequest, resolve_msvc_toolchain},
    startup::{
        LinkedUnitSpec, append_unit_export_wrappers_in_memory_with_c_calls,
        collect_nested_slot_paths, extract_oml_c_call_arities, stackmap_symbol_for_triple,
    },
    wasm_toolchain::{
        CStubRequirement, WasiCrtArtifacts, WasmDiscoveryRequest, resolve_wasm_toolchain,
    },
};

/// Environment variable names forwarded to native C compiler, archiver, and linker subprocesses.
pub const HOST_TOOLCHAIN_ENV_KEYS: [&str; 35] = [
    "OLANG_OPAM_WHERE",
    "PATH",
    "PATHEXT",
    "SystemRoot",
    "WINDIR",
    "SystemDrive",
    "COMSPEC",
    "TEMP",
    "TMP",
    "TMPDIR",
    "HOME",
    "USERPROFILE",
    "LOCALAPPDATA",
    "SDKROOT",
    "DEVELOPER_DIR",
    "INCLUDE",
    "LIB",
    "LIBPATH",
    "VCINSTALLDIR",
    "VCToolsInstallDir",
    "WindowsSdkDir",
    "WindowsSDKVersion",
    "UniversalCRTSdkDir",
    "UCRTVersion",
    "MLIR_SYS_230_PREFIX",
    "ProgramFiles(x86)",
    "PROCESSOR_ARCHITECTURE",
    "OLANG_WASM_LD",
    "OLANG_WASM_COMPONENT_LD",
    "OLANG_RUSTC_SYSROOT",
    "WASI_SDK_PATH",
    "WASI_SYSROOT",
    "BINARYEN_ROOT",
    "CARGO_TARGET_DIR",
    "RUSTC",
];

/// Builds a subprocess environment map forwarding essential POSIX, Windows OS, and MSVC/LLVM toolchain keys.
///
/// # Returns
/// Populated environment map for `cc`/`cl`/`clang-cl`, `ar`/`llvm-lib`/`lib`, and `ld`/`lld-link`/`link` invocations.
#[must_use]
pub fn host_toolchain_env() -> BTreeMap<String, String> {
    let mut env = BTreeMap::new();
    for key in HOST_TOOLCHAIN_ENV_KEYS {
        if let Ok(val) = std::env::var(key) {
            env.insert(String::from(key), val);
        }
    }
    env
}

/// Preferred Cargo build profile when probing fallback `target/{release,debug}/libolang_rt.a` paths.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuntimeBuildProfile {
    /// Probe `target/debug/libolang_rt.a` ahead of `target/release/libolang_rt.a` (`-O0` / debug test harnesses).
    DebugPreferred,
    /// Probe `target/release/libolang_rt.a` ahead of `target/debug/libolang_rt.a` (`-O1` / `-O2` / `-O3`).
    ReleasePreferred,
}

impl RuntimeBuildProfile {
    /// Selects the preferred `libolang_rt.a` fallback order from [`OptimizationLevel`].
    ///
    /// # Arguments
    /// * `opt_level` - Active compiler [`OptimizationLevel`].
    ///
    /// # Returns
    /// [`Self::DebugPreferred`] for [`OptimizationLevel::O0`], or [`Self::ReleasePreferred`] for `O1`..`O3`.
    #[must_use]
    pub const fn from_opt_level(opt_level: OptimizationLevel) -> Self {
        match opt_level {
            OptimizationLevel::O0 => Self::DebugPreferred,
            OptimizationLevel::O1 | OptimizationLevel::O2 | OptimizationLevel::O3 => {
                Self::ReleasePreferred
            }
        }
    }
}

/// Resolved filesystem paths to `stdlib/`, `<caml/*.h>`, `libolang_rt.a`/`olang_rt.lib`, cache dir, and native tools.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DriverToolchainPaths {
    /// Directory containing clean-room `stdlib/*.{mli,ml}` sources.
    pub stdlib_src_dir: PathBuf,
    /// Directory containing clean-room `<caml/*.h>` C FFI headers (`crates/olang-rt/include`).
    pub rt_include_dir: PathBuf,
    /// Path to static runtime archive (`libolang_rt.a` on POSIX, `olang_rt.lib` on Windows MSVC).
    pub libolang_rt_path: PathBuf,
    /// Persistent cache directory storing precompiled `stdlib` `.ocmi`, `.o`/`.obj`, and static archives.
    pub cache_root_dir: PathBuf,
    /// Legacy/POSIX system C compiler / linker driver path (`cc`, `cl.exe`, or `clang-cl.exe`).
    pub cc_bin: PathBuf,
    /// Legacy/POSIX static archive indexer path (`ar`, `llvm-lib.exe`, or `lib.exe`).
    pub ar_bin: PathBuf,
    /// Strongly typed C compiler flavor and executable path.
    pub c_compiler: (CCompilerFlavor, PathBuf),
    /// Strongly typed static archiver flavor and executable path.
    pub archiver: (StaticArchiverFlavor, PathBuf),
    /// Strongly typed native executable linker flavor and executable path.
    pub linker: (NativeLinkerFlavor, PathBuf),
    /// Ordered MSVC + Windows SDK `/LIBPATH:` library directories on COFF/PE targets.
    pub msvc_lib_dirs: Vec<PathBuf>,
    /// Ordered MSVC + Windows SDK `/I` header directories on COFF/PE targets.
    pub msvc_include_dirs: Vec<PathBuf>,
    /// Optional `clang_rt.profile-<arch>.lib` path linked under `-fprofile-generate` on COFF/PE.
    pub msvc_profile_rt_lib: Option<PathBuf>,
    /// Optional core `wasm-ld` binary path used directly or via `wasm-component-ld --wasm-ld-path`.
    pub wasm_ld_bin: Option<PathBuf>,
    /// Optional `clang` builtin resource `include/` directory for freestanding `WebAssembly` `.c` stubs.
    pub clang_resource_include_dir: Option<PathBuf>,
    /// Discovered WASI sysroot, `crt1-command.o`, `crt1-reactor.o`, and `libc.a` paths.
    pub wasi_crt: WasiCrtArtifacts,
    /// Optional `Binaryen` `wasm-opt` binary path for post-link optimization and `--asyncify`.
    pub wasm_opt_bin: Option<PathBuf>,
    /// Optional `WABT` `wasm2wat` binary path for `--emit-wat`.
    pub wasm2wat_bin: Option<PathBuf>,
    /// Optional `wasm-tools` binary path for `wasip2` componentization and `--emit-wat`.
    pub wasm_tools_bin: Option<PathBuf>,
    /// Optional WASI Preview 2 `wasi_snapshot_preview1.{command,reactor}.wasm` adapter path.
    pub wasi_adapter_wasm: Option<PathBuf>,
}

/// Appends `<base>/{release,debug}/<rt_filename>` onto `out` ordered by `profile`.
///
/// # Arguments
/// * `out` - Candidate path accumulator.
/// * `base` - Parent directory containing `release/` and `debug/`.
/// * `profile` - [`RuntimeBuildProfile`] ordering `debug` vs `release`.
/// * `rt_filename` - `"libolang_rt.a"` or `"olang_rt.lib"`.
fn push_profile_pair(
    out: &mut Vec<PathBuf>,
    base: &Path,
    profile: RuntimeBuildProfile,
    rt_filename: &str,
) {
    let debug_rt = base.join("debug").join(rt_filename);
    let release_rt = base.join("release").join(rt_filename);
    match profile {
        RuntimeBuildProfile::DebugPreferred => {
            out.push(debug_rt);
            out.push(release_rt);
        }
        RuntimeBuildProfile::ReleasePreferred => {
            out.push(release_rt);
            out.push(debug_rt);
        }
    }
}

/// Appends target-scoped runtime static archive paths (`lib/<triple>/...` and `target/<triple>/...`) onto `out`.
///
/// # Arguments
/// * `out` - Candidate path accumulator.
/// * `exe_hint` - Optional running `olang` executable path.
/// * `repo_root` - Resolved repository or SDK root directory.
/// * `triple` - Target [`TargetTriple`].
/// * `profile` - [`RuntimeBuildProfile`] ordering `debug` vs `release`.
/// * `env` - Optional environment variable map probed for `CARGO_TARGET_DIR`.
/// * `rt_filename` - `"libolang_rt.a"` or `"olang_rt.lib"`.
pub fn push_target_runtime_lib_candidates(
    out: &mut Vec<PathBuf>,
    exe_hint: Option<&Path>,
    repo_root: &Path,
    triple: &TargetTriple,
    profile: RuntimeBuildProfile,
    env: Option<&BTreeMap<String, String>>,
    rt_filename: &str,
) {
    let triple_str = triple.as_str();
    if let Some(exe_dir) = exe_hint.and_then(Path::parent) {
        if let Some(exe_parent) = exe_dir.parent() {
            out.push(exe_parent.join("lib").join(triple_str).join(rt_filename));
        }
        out.push(exe_dir.join("lib").join(triple_str).join(rt_filename));
        if let Some(exe_parent) = exe_dir.parent() {
            push_profile_pair(out, &exe_parent.join(triple_str), profile, rt_filename);
        }
    }
    if let Some(cargo_tgt) = env
        .and_then(|m| m.get("CARGO_TARGET_DIR"))
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
    {
        push_profile_pair(
            out,
            &Path::new(cargo_tgt).join(triple_str),
            profile,
            rt_filename,
        );
    }
    out.push(repo_root.join("lib").join(triple_str).join(rt_filename));
    push_profile_pair(
        out,
        &repo_root.join("target").join(triple_str),
        profile,
        rt_filename,
    );
}

/// Appends flat host runtime static archive paths under `exe_hint` and `repo_root` for `rt_filename`.
///
/// # Arguments
/// * `out` - Candidate path accumulator.
/// * `exe_hint` - Optional running `olang` executable path.
/// * `repo_root` - Resolved repository or SDK root directory.
/// * `profile` - [`RuntimeBuildProfile`] ordering `debug` vs `release`.
/// * `rt_filename` - `"olang_rt.lib"` or `"libolang_rt.a"`.
fn push_runtime_lib_candidates(
    out: &mut Vec<PathBuf>,
    exe_hint: Option<&Path>,
    repo_root: &Path,
    profile: RuntimeBuildProfile,
    rt_filename: &str,
) {
    if let Some(exe_dir) = exe_hint.and_then(Path::parent) {
        out.push(exe_dir.join(rt_filename));
        out.extend(exe_dir.parent().into_iter().flat_map(|parent_dir| {
            [
                parent_dir.join(rt_filename),
                parent_dir.join("lib").join(rt_filename),
            ]
        }));
    }
    out.push(repo_root.join("lib").join(rt_filename));
    push_profile_pair(out, &repo_root.join("target"), profile, rt_filename);
}

/// Searches `bin_dirs` in order for the first existing executable matching any name in `tool_names`.
///
/// # Arguments
/// * `bin_dirs` - Ordered directory candidates.
/// * `tool_names` - Ordered executable basename candidates (e.g. `["clang-23", "clang"]`).
/// * `fs` - [`FsPort`] probed via [`FsPort::exists`].
///
/// # Returns
/// `Some(PathBuf)` of the first discovered binary, or `None` when none exist on `fs`.
fn find_first_tool_in_dirs(
    bin_dirs: &[PathBuf],
    tool_names: &[&str],
    fs: &dyn FsPort,
) -> Option<PathBuf> {
    for dir in bin_dirs {
        for &name in tool_names {
            let candidate = dir.join(name);
            if fs.exists(&candidate) {
                return Some(candidate);
            }
        }
    }
    None
}

/// Resolves LLVM 23 `clang` and `llvm-ar` binary paths on ELF targets when LTO or `lld` is active.
///
/// Probes `MLIR_SYS_230_PREFIX/bin` (from `env` and compile-time configuration), `/usr/lib/llvm-23/bin`,
/// and colon-delimited `PATH` entries for `clang-23` / `clang` and `llvm-ar-23` / `llvm-ar`,
/// falling back to `"cc"` and `"ar"` when absent on `fs`.
///
/// # Arguments
/// * `env` - Host environment variable map (`MLIR_SYS_230_PREFIX`, `PATH`).
/// * `fs` - [`FsPort`] probed for candidate tool binaries.
///
/// # Returns
/// Pair `(cc_driver_path, archiver_path)`.
#[must_use]
pub fn resolve_elf_lto_tools(
    env: &BTreeMap<String, String>,
    fs: &dyn FsPort,
) -> (PathBuf, PathBuf) {
    let mut bin_dirs = Vec::new();
    if let Some(rt_prefix) = env.get("MLIR_SYS_230_PREFIX").filter(|s| !s.is_empty()) {
        bin_dirs.push(Path::new(rt_prefix).join("bin"));
    }
    let ct_prefix = option_env!("MLIR_SYS_230_PREFIX").unwrap_or("/usr/lib/llvm-23");
    bin_dirs.push(Path::new(ct_prefix).join("bin"));
    bin_dirs.push(PathBuf::from("/usr/lib/llvm-23/bin"));
    if let Some(path_var) = env.get("PATH") {
        for entry in path_var.split(':').filter(|s| !s.is_empty()) {
            bin_dirs.push(PathBuf::from(entry));
        }
    }
    let cc_bin = find_first_tool_in_dirs(&bin_dirs, &["clang-23", "clang"], fs)
        .unwrap_or_else(|| PathBuf::from("cc"));
    let ar_bin = find_first_tool_in_dirs(&bin_dirs, &["llvm-ar-23", "llvm-ar"], fs)
        .unwrap_or_else(|| PathBuf::from("ar"));
    (cc_bin, ar_bin)
}

/// Target-specific tool discovery configuration passed to [`DriverToolchainPaths::discover_for_target`].
pub struct TargetToolchainQuery<'a> {
    /// Optional path to the running `olang` binary (`std::env::current_exe()`).
    pub exe_hint: Option<&'a Path>,
    /// Debug vs release runtime library fallback preference.
    pub profile: RuntimeBuildProfile,
    /// Target triple (`CoffPe` triggers MSVC discovery; `Wasm` triggers `wasm-ld` / `llvm-ar` / WASI discovery).
    pub target_triple: &'a TargetTriple,
    /// Active LTO mode (`ThinLto` / `FullLto` require `lld-link.exe` and `llvm-lib.exe` on COFF).
    pub lto_mode: LtoMode,
    /// Explicit CLI `-fuse-ld=` override.
    pub linker_override: LinkerOverride,
    /// Optional explicit CLI `--wasi-sysroot=<dir>` override for `WebAssembly` targets.
    pub wasi_sysroot: Option<&'a Path>,
    /// Optional explicit CLI `--wasm-exec-model=command|reactor` override.
    pub wasm_exec_model: Option<WasmExecModel>,
    /// Whether `.c` FFI stub compilation is required during this driver invocation.
    pub c_stub_req: CStubRequirement,
    /// Host environment variable snapshot.
    pub env: &'a BTreeMap<String, String>,
}

impl DriverToolchainPaths {
    /// Relocatably discovers repository/installed `stdlib/` and `libolang_rt.a` relative to `exe_hint`.
    ///
    /// # Arguments
    /// * `exe_hint` - Optional path to the running `olang` binary (`std::env::current_exe()`).
    /// * `fs` - [`FsPort`] used to probe candidate directories and archives.
    ///
    /// # Returns
    /// Validated [`DriverToolchainPaths`].
    ///
    /// # Errors
    /// Returns [`OlangError::NativeLink`] if `stdlib/` or `libolang_rt.a`/`olang_rt.lib` cannot be located.
    pub fn discover(exe_hint: Option<&Path>, fs: &dyn FsPort) -> OlangResult<Self> {
        Self::discover_with_profile(exe_hint, RuntimeBuildProfile::DebugPreferred, fs)
    }

    /// Relocatably discovers `stdlib/` and `libolang_rt.a`/`olang_rt.lib` honoring `profile` fallback order.
    ///
    /// # Arguments
    /// * `exe_hint` - Optional path to the running `olang` binary (`std::env::current_exe()`).
    /// * `profile` - [`RuntimeBuildProfile`] controlling `target/{release,debug}` fallback precedence.
    /// * `fs` - [`FsPort`] used to probe candidate directories and archives.
    ///
    /// # Returns
    /// Validated [`DriverToolchainPaths`].
    ///
    /// # Errors
    /// Returns [`OlangError::NativeLink`] if `stdlib/` or runtime static archive cannot be located.
    pub fn discover_with_profile(
        exe_hint: Option<&Path>,
        profile: RuntimeBuildProfile,
        fs: &dyn FsPort,
    ) -> OlangResult<Self> {
        Self::discover_base_layout(
            exe_hint,
            profile,
            ArtifactNamingConvention::Posix,
            None,
            None,
            fs,
        )
    }

    /// Discovers `stdlib/`, runtime static library, and target-appropriate POSIX, Windows MSVC, or `WebAssembly` tools.
    ///
    /// # Arguments
    /// * `query` - [`TargetToolchainQuery`] describing target triple, LTO mode, linker override, and env.
    /// * `fs` - [`FsPort`] implementation.
    /// * `runner` - [`ProcessPort`] used for `vswhere.exe` or `rustc --print sysroot` fallback.
    ///
    /// # Returns
    /// Fully populated [`DriverToolchainPaths`].
    ///
    /// # Errors
    /// Returns [`OlangError::NativeLink`], [`OlangError::MsvcToolchainDiscovery`], or
    /// [`OlangError::WasmToolchainDiscovery`] on missing artifacts or tools.
    pub fn discover_for_target(
        query: &TargetToolchainQuery<'_>,
        fs: &dyn FsPort,
        runner: &dyn ProcessPort,
    ) -> OlangResult<Self> {
        let obj_fmt = query.target_triple.object_format();
        let naming = ArtifactNamingConvention::for_object_format(obj_fmt);
        let mut base = Self::discover_base_layout(
            query.exe_hint,
            query.profile,
            naming,
            Some(query.target_triple),
            Some(query.env),
            fs,
        )?;
        match obj_fmt {
            ObjectContainerFormat::CoffPe => {
                let msvc = resolve_msvc_toolchain(
                    &MsvcDiscoveryRequest {
                        target_triple: query.target_triple,
                        exe_hint: query.exe_hint,
                        lto_mode: query.lto_mode,
                        linker_override: query.linker_override,
                        env: query.env,
                    },
                    fs,
                    runner,
                )?;
                base.cc_bin.clone_from(&msvc.c_compiler.1);
                base.ar_bin.clone_from(&msvc.archiver.1);
                base.c_compiler = msvc.c_compiler;
                base.archiver = msvc.archiver;
                base.linker = msvc.linker;
                base.msvc_lib_dirs = msvc.lib_dirs;
                base.msvc_include_dirs = msvc.include_dirs;
                base.msvc_profile_rt_lib = msvc.profile_rt_lib;
            }
            ObjectContainerFormat::Wasm => {
                let repo_root = base.stdlib_src_dir.parent().and_then(|p| {
                    if p.ends_with("share/olang") {
                        p.parent().and_then(Path::parent)
                    } else {
                        Some(p)
                    }
                });
                let exec_model = query.wasm_exec_model.unwrap_or_else(|| {
                    WasmExecModel::default_for_abi(query.target_triple.abi_env())
                });
                let wasm_tc = resolve_wasm_toolchain(
                    &WasmDiscoveryRequest {
                        target_triple: query.target_triple,
                        exe_hint: query.exe_hint,
                        repo_or_sdk_root: repo_root,
                        wasi_sysroot_override: query.wasi_sysroot,
                        exec_model,
                        c_stub_req: query.c_stub_req,
                        env: query.env,
                    },
                    fs,
                    runner,
                )?;
                base.apply_resolved_wasm_toolchain(wasm_tc);
            }
            ObjectContainerFormat::MachO => {
                base.linker = (NativeLinkerFlavor::MachODirectLd, PathBuf::from("cc"));
            }
            ObjectContainerFormat::Elf => {
                if query.lto_mode != LtoMode::Disabled
                    || query.linker_override == LinkerOverride::ForceLld
                {
                    let (clang_bin, llvm_ar_bin) = resolve_elf_lto_tools(query.env, fs);
                    base.cc_bin.clone_from(&clang_bin);
                    base.ar_bin.clone_from(&llvm_ar_bin);
                    base.c_compiler = (CCompilerFlavor::PosixCc, clang_bin.clone());
                    base.archiver = (StaticArchiverFlavor::PosixAr, llvm_ar_bin);
                    base.linker = (NativeLinkerFlavor::PosixCcDriver, clang_bin);
                }
            }
        }
        Ok(base)
    }

    /// Populates `WebAssembly` linker, `llvm-ar`, WASI CRT, `clang`, and `Binaryen` paths onto `self`.
    ///
    /// # Arguments
    /// * `wasm_tc` - Discovered [`crate::wasm_toolchain::ResolvedWasmToolchain`].
    fn apply_resolved_wasm_toolchain(
        &mut self,
        wasm_tc: crate::wasm_toolchain::ResolvedWasmToolchain,
    ) {
        self.ar_bin.clone_from(&wasm_tc.archiver.1);
        self.archiver = wasm_tc.archiver;
        self.linker = wasm_tc.linker;
        if let Some(cc_pair) = wasm_tc.c_compiler {
            self.cc_bin.clone_from(&cc_pair.1);
            self.c_compiler = cc_pair;
        }
        self.wasm_ld_bin = Some(wasm_tc.wasm_ld_bin);
        self.clang_resource_include_dir = wasm_tc.clang_resource_include_dir;
        self.wasi_crt = wasm_tc.wasi_crt;
        self.wasm_opt_bin = wasm_tc.wasm_opt_bin;
        self.wasm2wat_bin = wasm_tc.wasm2wat_bin;
        self.wasm_tools_bin = wasm_tc.wasm_tools_bin;
        self.wasi_adapter_wasm = wasm_tc.wasi_adapter_wasm;
    }

    /// Discovers `stdlib/`, `include/caml`, and target or host `olang_rt.lib` / `libolang_rt.a` on `fs`.
    ///
    /// # Arguments
    /// * `exe_hint` - Optional running `olang` executable path.
    /// * `profile` - [`RuntimeBuildProfile`].
    /// * `naming` - Preferred [`ArtifactNamingConvention`].
    /// * `target_triple` - Optional target [`TargetTriple`] for target-scoped archive discovery.
    /// * `env` - Optional environment variable map probed for `CARGO_TARGET_DIR`.
    /// * `fs` - [`FsPort`] implementation.
    ///
    /// # Returns
    /// Baseline [`DriverToolchainPaths`] prior to MSVC or `WebAssembly` toolset discovery.
    ///
    /// # Errors
    /// Returns [`OlangError::WasmToolchainDiscovery`] when cross-compiling to `WebAssembly` without a target
    /// `libolang_rt.a`, or [`OlangError::NativeLink`] when `stdlib/` or native runtime archive is missing.
    fn discover_base_layout(
        exe_hint: Option<&Path>,
        profile: RuntimeBuildProfile,
        naming: ArtifactNamingConvention,
        target_triple: Option<&TargetTriple>,
        env: Option<&BTreeMap<String, String>>,
        fs: &dyn FsPort,
    ) -> OlangResult<Self> {
        let (repo_root, stdlib_src_dir) = discover_repo_and_stdlib_dir(exe_hint, fs)?;
        let libolang_rt_path = discover_runtime_archive_with(
            exe_hint,
            &repo_root,
            profile,
            naming,
            target_triple,
            env,
            fs,
        )?;

        let installed_inc = repo_root.join("include");
        let rt_include_dir = if fs.exists(&installed_inc.join("caml")) {
            installed_inc
        } else {
            repo_root.join("crates").join("olang-rt").join("include")
        };

        let default_cache_base = Path::new("target");
        let cache_base = libolang_rt_path.parent().unwrap_or(default_cache_base);
        let cc_bin = PathBuf::from("cc");
        let ar_bin = PathBuf::from("ar");
        Ok(Self {
            stdlib_src_dir,
            rt_include_dir,
            cache_root_dir: cache_base.join("olang-stdlib-cache"),
            libolang_rt_path,
            cc_bin: cc_bin.clone(),
            ar_bin: ar_bin.clone(),
            c_compiler: (CCompilerFlavor::PosixCc, cc_bin.clone()),
            archiver: (StaticArchiverFlavor::PosixAr, ar_bin),
            linker: (NativeLinkerFlavor::PosixCcDriver, cc_bin),
            msvc_lib_dirs: Vec::new(),
            msvc_include_dirs: Vec::new(),
            msvc_profile_rt_lib: None,
            wasm_ld_bin: None,
            clang_resource_include_dir: None,
            wasi_crt: WasiCrtArtifacts::default(),
            wasm_opt_bin: None,
            wasm2wat_bin: None,
            wasm_tools_bin: None,
            wasi_adapter_wasm: None,
        })
    }
}

/// Resolves the clean-room `stdlib/` directory path for `-where`, `-config`, and `-I +<subdir>` probes.
///
/// Falls back to the workspace `stdlib/` path when probing an empty in-memory test filesystem.
///
/// # Arguments
/// * `exe_hint` - Optional running `olang` executable path.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Resolved `stdlib/` [`PathBuf`].
#[must_use]
pub fn discover_stdlib_dir_fallback(exe_hint: Option<&Path>, fs: &dyn FsPort) -> PathBuf {
    let env = host_toolchain_env();
    discover_stdlib_dir_fallback_with_env(exe_hint, Some(&env), fs)
}

/// Resolves the `stdlib/` directory path honoring an explicit `OLANG_OPAM_WHERE` environment entry.
///
/// # Arguments
/// * `exe_hint` - Optional running `olang` executable path.
/// * `env` - Optional environment variable snapshot checked for `OLANG_OPAM_WHERE`.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Resolved `stdlib/` [`PathBuf`].
#[must_use]
pub fn discover_stdlib_dir_fallback_with_env(
    exe_hint: Option<&Path>,
    env: Option<&BTreeMap<String, String>>,
    fs: &dyn FsPort,
) -> PathBuf {
    if let Some(opam_where) = env.and_then(|m| m.get("OLANG_OPAM_WHERE")) {
        let where_path = PathBuf::from(opam_where);
        if fs.exists(&where_path) {
            return where_path;
        }
    }
    if let Ok((_, stdlib_dir)) = discover_repo_and_stdlib_dir(exe_hint, fs) {
        return stdlib_dir;
    }
    PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../stdlib"))
}

/// Discovers `(repo_root, stdlib_src_dir)` relative to `exe_hint` or `CARGO_MANIFEST_DIR`.
///
/// # Arguments
/// * `exe_hint` - Optional running `olang` executable path.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Pair `(repo_or_sdk_root, stdlib_src_dir)`.
///
/// # Errors
/// Returns [`OlangError::NativeLink`] if `stdlib/stdlib.ml` cannot be located.
fn discover_repo_and_stdlib_dir(
    exe_hint: Option<&Path>,
    fs: &dyn FsPort,
) -> OlangResult<(PathBuf, PathBuf)> {
    let mut candidate_roots = Vec::new();
    if let Some(exe) = exe_hint {
        let mut cur = exe.parent();
        while let Some(dir) = cur {
            candidate_roots.push(dir.to_path_buf());
            cur = dir.parent();
        }
    }
    let manifest_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent);
    candidate_roots.extend(manifest_root.map(Path::to_path_buf));

    candidate_roots
        .iter()
        .find_map(|r| {
            let repo_stdlib = r.join("stdlib");
            if fs.exists(&repo_stdlib.join("stdlib.ml")) {
                return Some((r.clone(), repo_stdlib));
            }
            let installed_stdlib = r.join("share").join("olang").join("stdlib");
            fs.exists(&installed_stdlib.join("stdlib.ml"))
                .then(|| (r.clone(), installed_stdlib))
        })
        .ok_or_else(|| OlangError::NativeLink {
            executable: PathBuf::from("olang"),
            reason: String::from("could not locate clean-room stdlib/ directory"),
        })
}

/// Discovers `libolang_rt.a` or `olang_rt.lib`, enforcing target-scoped lookup on `WebAssembly` triples.
///
/// # Arguments
/// * `exe_hint` - Optional running `olang` executable path.
/// * `repo_root` - Resolved repository or SDK root directory.
/// * `profile` - [`RuntimeBuildProfile`].
/// * `naming` - [`ArtifactNamingConvention`].
/// * `target_triple` - Optional target [`TargetTriple`].
/// * `env` - Optional environment variable map.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Path to the verified target runtime static archive.
///
/// # Errors
/// Returns [`OlangError::WasmToolchainDiscovery`] if `target_triple` is `WebAssembly` and no target
/// `libolang_rt.a` exists, or [`OlangError::NativeLink`] on missing host runtime archives.
pub fn discover_runtime_archive_with(
    exe_hint: Option<&Path>,
    repo_root: &Path,
    profile: RuntimeBuildProfile,
    naming: ArtifactNamingConvention,
    target_triple: Option<&TargetTriple>,
    env: Option<&BTreeMap<String, String>>,
    fs: &dyn FsPort,
) -> OlangResult<PathBuf> {
    let primary_rt = naming.runtime_static_lib_filename();
    let secondary_rt = match naming {
        ArtifactNamingConvention::Posix | ArtifactNamingConvention::Wasm => "olang_rt.lib",
        ArtifactNamingConvention::WindowsMsvc => "libolang_rt.a",
    };
    let mut rt_candidates = Vec::new();
    if let Some(triple) = target_triple {
        push_target_runtime_lib_candidates(
            &mut rt_candidates,
            exe_hint,
            repo_root,
            triple,
            profile,
            env,
            primary_rt,
        );
        if triple.is_wasm() {
            let searched = rt_candidates
                .iter()
                .map(|p| p.display().to_string())
                .collect::<Vec<String>>()
                .join("; ");
            return rt_candidates.into_iter().find(|p| fs.exists(p)).ok_or_else(|| {
                OlangError::WasmToolchainDiscovery {
                    component: "libolang_rt.a",
                    target_triple: triple.as_str().to_owned(),
                    searched_locations: searched,
                    reason: format!(
                        "cross-compiled runtime archive 'lib/{0}/libolang_rt.a' not found (run `cargo build -p olang-rt --release --target {0}`)",
                        triple.as_str()
                    ),
                }
            });
        }
        push_target_runtime_lib_candidates(
            &mut rt_candidates,
            exe_hint,
            repo_root,
            triple,
            profile,
            env,
            secondary_rt,
        );
    }
    push_runtime_lib_candidates(&mut rt_candidates, exe_hint, repo_root, profile, primary_rt);
    push_runtime_lib_candidates(
        &mut rt_candidates,
        exe_hint,
        repo_root,
        profile,
        secondary_rt,
    );
    rt_candidates
        .into_iter()
        .find(|p| fs.exists(p))
        .ok_or_else(|| OlangError::NativeLink {
            executable: PathBuf::from("olang"),
            reason: format!(
                "could not locate clean-room {primary_rt} (or {secondary_rt}) static library"
            ),
        })
}

/// Output of [`ensure_stdlib_artifacts`] providing `.ocmi` search dir, `.a` archive, and startup units.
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
/// Returns [`OlangError`] on frontend, `.ocmx` load, lowering, verification, or codegen failure.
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
/// Returns [`OlangError`] on frontend, `.ocmx` load, lowering, verification, or codegen failure.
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
/// Returns [`OlangError`] on frontend, `.ocmx` load, lowering, verification, or codegen failure.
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
/// Returns [`OlangError`] on frontend, `.ocmx` load, lowering, verification, or codegen failure.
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
/// Returns [`OlangError`] on MLIR `llvm`-dialect construction or LLVM 23 codegen failure.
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
/// Returns [`OlangError`] on `hloml` or `oml` lowering failure.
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
/// Returns [`OlangError`] on frontend, lowering, verification, or codegen failure.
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

/// 4-byte binary magic prefix (`"OLSI"`) for `stdlib-stat-index.bin`.
const STDLIB_STAT_INDEX_MAGIC: [u8; 4] = *b"OLSI";

/// Salted binary wire format version (`v30`) for `stdlib-stat-index.bin`.
///
/// Mixes `CARGO_PKG_VERSION`, [`OCMI_V2_MAGIC`], and [`OCMX_MAGIC`] so compiler or format upgrades
/// deterministically invalidate stale cached `stdlib` artifacts.
pub const STDLIB_STAT_INDEX_VERSION: u32 = {
    let mut hash: u32 = 0x811c_9dc5_u32 ^ 0x001f_u32;
    let mut pkg = env!("CARGO_PKG_VERSION").as_bytes();
    while let Some((&b, rest)) = pkg.split_first() {
        hash = (hash ^ u32::from_le_bytes([b, 0, 0, 0])).wrapping_mul(0x0100_0193);
        pkg = rest;
    }
    let mut cmi = OCMI_V2_MAGIC.as_slice();
    while let Some((&b, rest)) = cmi.split_first() {
        hash = (hash ^ u32::from_le_bytes([b, 0, 0, 0])).wrapping_mul(0x0100_0193);
        cmi = rest;
    }
    let mut ocmx = OCMX_MAGIC.as_slice();
    while let Some((&b, rest)) = ocmx.split_first() {
        hash = (hash ^ u32::from_le_bytes([b, 0, 0, 0])).wrapping_mul(0x0100_0193);
        ocmx = rest;
    }
    hash
};

/// Filename of the metadata-indexed `stdlib` tree manifest inside `cache_root_dir`.
pub const STDLIB_STAT_INDEX_FILENAME: &str = "stdlib-stat-index.bin";

/// Readiness stamp written inside `cmi_dir` once all required `.ocmi` and `.ocmx` artifacts are staged.
pub const STDLIB_READY_STAMP_FILENAME: &str = "cmi-ocmx-ready.stamp";

/// Outcome of validating `stdlib-stat-index.bin` against filesystem `stat` metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StatCacheOutcome {
    /// Cached `stdlib-stat-index.bin` matched all `stdlib/*.{mli,ml}` `stat` entries with zero source reads.
    WarmHit,
    /// Manifest was missing, stale, or corrupted and was rebuilt from `stdlib/*.{mli,ml}` sources.
    ColdRebuild,
}

/// Decoded `stdlib-stat-index.bin` manifest mapping `(rel_path, stat)` -> `(tree_digest, stem_deps)`.
struct DecodedStdlibStatIndex {
    /// Cached 64-bit FNV-1a content digest of all `stdlib/*.{mli,ml}` files.
    tree_digest: u64,
    /// Ordered `(rel_filename, FileStatMetadata)` entries recorded when `tree_digest` was computed.
    file_stats: Vec<(String, FileStatMetadata)>,
    /// Cached runtime dependency lists keyed by `stdlib` stem.
    deps_by_stem: BTreeMap<String, Vec<String>>,
}

/// Appends a length-prefixed UTF-8 string (`u32` little-endian length + bytes) into `buf`.
///
/// # Arguments
/// * `buf` - Output byte buffer.
/// * `s` - UTF-8 string to append.
fn push_lp_str(buf: &mut Vec<u8>, s: &str) {
    let len = u32::try_from(s.len()).unwrap_or(0);
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

/// Reads a `u32` little-endian integer advancing `raw`.
///
/// # Arguments
/// * `raw` - Mutable slice cursor.
///
/// # Returns
/// Decoded `u32`, or `None` on EOF.
fn read_u32_le(raw: &mut &[u8]) -> Option<u32> {
    let (&arr, rest) = raw.split_first_chunk::<4>()?;
    *raw = rest;
    Some(u32::from_le_bytes(arr))
}

/// Reads a `u64` little-endian integer advancing `raw`.
///
/// # Arguments
/// * `raw` - Mutable slice cursor.
///
/// # Returns
/// Decoded `u64`, or `None` on EOF.
fn read_u64_le(raw: &mut &[u8]) -> Option<u64> {
    let (&arr, rest) = raw.split_first_chunk::<8>()?;
    *raw = rest;
    Some(u64::from_le_bytes(arr))
}

/// Reads a length-prefixed UTF-8 string advancing `raw`.
///
/// # Arguments
/// * `raw` - Mutable slice cursor.
///
/// # Returns
/// Decoded `String`, or `None` on EOF or invalid UTF-8.
fn read_lp_str(raw: &mut &[u8]) -> Option<String> {
    let len = usize::try_from(read_u32_le(raw)?).unwrap_or(usize::MAX);
    let (bytes, rest) = raw.split_at_checked(len)?;
    let text = std::str::from_utf8(bytes).ok()?.to_owned();
    *raw = rest;
    Some(text)
}

/// Serializes `(tree_digest, file_stats, deps_by_stem)` into `stdlib-stat-index.bin` bytes.
///
/// # Arguments
/// * `tree_digest` - Computed 64-bit FNV-1a digest.
/// * `file_stats` - Ordered `(rel_filename, FileStatMetadata)` slice.
/// * `deps_by_stem` - Map of `stem -> free_module_refs`.
///
/// # Returns
/// Serialized manifest byte vector.
fn encode_stdlib_stat_index(
    tree_digest: u64,
    file_stats: &[(String, FileStatMetadata)],
    deps_by_stem: &BTreeMap<String, Vec<String>>,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(2048);
    out.extend_from_slice(&STDLIB_STAT_INDEX_MAGIC);
    out.extend_from_slice(&STDLIB_STAT_INDEX_VERSION.to_le_bytes());
    out.extend_from_slice(&tree_digest.to_le_bytes());
    let fcount = u32::try_from(file_stats.len()).unwrap_or(0);
    out.extend_from_slice(&fcount.to_le_bytes());
    for (rel, st) in file_stats {
        push_lp_str(&mut out, rel);
        out.extend_from_slice(&st.byte_len.to_le_bytes());
        out.extend_from_slice(&st.mtime_secs.to_le_bytes());
        out.extend_from_slice(&st.mtime_nanos.to_le_bytes());
    }
    let dcount = u32::try_from(deps_by_stem.len()).unwrap_or(0);
    out.extend_from_slice(&dcount.to_le_bytes());
    for (stem, refs) in deps_by_stem {
        push_lp_str(&mut out, stem);
        let rcount = u32::try_from(refs.len()).unwrap_or(0);
        out.extend_from_slice(&rcount.to_le_bytes());
        for r in refs {
            push_lp_str(&mut out, r);
        }
    }
    out
}

/// Decodes `stdlib-stat-index.bin` bytes, returning `None` on magic/version mismatch, truncation, or trailing bytes.
///
/// # Arguments
/// * `raw` - Raw manifest byte slice.
///
/// # Returns
/// `Some(DecodedStdlibStatIndex)` when valid and trailing-byte-clean, else `None`.
fn decode_stdlib_stat_index(mut raw: &[u8]) -> Option<DecodedStdlibStatIndex> {
    let (&magic, rest) = raw.split_first_chunk::<4>()?;
    if magic != STDLIB_STAT_INDEX_MAGIC {
        return None;
    }
    raw = rest;
    if read_u32_le(&mut raw)? != STDLIB_STAT_INDEX_VERSION {
        return None;
    }
    let tree_digest = read_u64_le(&mut raw)?;
    let fcount = usize::try_from(read_u32_le(&mut raw)?).unwrap_or(0);
    let mut file_stats = Vec::with_capacity(fcount.min(256));
    for _ in 0..fcount {
        let rel = read_lp_str(&mut raw)?;
        let byte_len = read_u64_le(&mut raw)?;
        let mtime_secs = read_u64_le(&mut raw)?.cast_signed();
        let mtime_nanos = read_u32_le(&mut raw)?;
        file_stats.push((
            rel,
            FileStatMetadata {
                byte_len,
                mtime_secs,
                mtime_nanos,
            },
        ));
    }
    let dcount = usize::try_from(read_u32_le(&mut raw)?).unwrap_or(0);
    let mut deps_by_stem = BTreeMap::new();
    for _ in 0..dcount {
        let stem = read_lp_str(&mut raw)?;
        let rcount = usize::try_from(read_u32_le(&mut raw)?).unwrap_or(0);
        let mut refs = Vec::with_capacity(rcount.min(128));
        for _ in 0..rcount {
            refs.push(read_lp_str(&mut raw)?);
        }
        deps_by_stem.insert(stem, refs);
    }
    raw.is_empty().then_some(DecodedStdlibStatIndex {
        tree_digest,
        file_stats,
        deps_by_stem,
    })
}

/// Collects current `(rel_filename, FileStatMetadata)` entries across `STDLIB_BUILD_ORDER`.
///
/// # Arguments
/// * `stdlib_dir` - `stdlib/` source directory.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Ordered `(rel_filename, FileStatMetadata)` vector for all present `stdlib/*.{mli,ml}` files.
fn stat_stdlib_tree(stdlib_dir: &Path, fs: &dyn FsPort) -> Vec<(String, FileStatMetadata)> {
    let mut stats = Vec::with_capacity(STDLIB_BUILD_ORDER.len().saturating_mul(2));
    for &stem in &STDLIB_BUILD_ORDER {
        for ext in ["mli", "ml"] {
            let rel = format!("{stem}.{ext}");
            if let Ok(meta) = fs.file_stat(&stdlib_dir.join(&rel)) {
                stats.push((rel, meta));
            }
        }
    }
    stats
}

/// Scans `source` tokens for `Stdlib.<Upper>` qualified companion references, inserting `"Stdlib.<M>"` into `refs`.
///
/// # Arguments
/// * `path` - `.ml` or `.mli` file path.
/// * `source` - UTF-8 OCaml source text.
/// * `refs` - Mutable external module reference set.
///
/// # Errors
/// Returns [`OlangError`] on lexical errors.
fn append_qualified_stdlib_token_refs(
    path: &Path,
    source: &str,
    refs: &mut BTreeSet<String>,
) -> OlangResult<()> {
    let (tokens, _) = tokenize(path, source)?;
    for (idx, cur) in tokens.iter().enumerate() {
        if let TokenKind::Upper(u0) = &cur.kind
            && u0.as_str() == "Stdlib"
            && matches!(
                tokens.get(idx.saturating_add(1)).map(|t| &t.kind),
                Some(TokenKind::Dot)
            )
            && let Some(TokenKind::Upper(u1)) = tokens.get(idx.saturating_add(2)).map(|t| &t.kind)
        {
            refs.insert(format!("Stdlib.{}", u1.as_str()));
        }
    }
    Ok(())
}

/// Extracts free uppercase module references plus `Stdlib.<Module>` qualified companion references
/// from an OCaml `.ml` implementation unit.
///
/// # Arguments
/// * `path` - `.ml` file path.
/// * `source` - UTF-8 OCaml implementation text.
///
/// # Returns
/// Sorted set of referenced module names (`"Hashtbl"`, `"Stdlib.Hashtbl"`, etc.).
///
/// # Errors
/// Returns [`OlangError`] on lexical or syntax errors.
pub fn extract_unit_stdlib_refs_ml(path: &Path, source: &str) -> OlangResult<BTreeSet<String>> {
    extract_unit_stdlib_refs_ml_with_mode(path, source, AliasDepsMode::TrackAliasDeps)
}

/// Extracts `.ml` free uppercase and `Stdlib.<Module>` references honoring `alias_mode` (`-no-alias-deps`).
///
/// # Arguments
/// * `path` - `.ml` file path.
/// * `source` - UTF-8 OCaml implementation text.
/// * `alias_mode` - [`AliasDepsMode`].
///
/// # Returns
/// Sorted set of referenced module names.
///
/// # Errors
/// Returns [`OlangError`] on lexical or syntax errors.
pub fn extract_unit_stdlib_refs_ml_with_mode(
    path: &Path,
    source: &str,
    alias_mode: AliasDepsMode,
) -> OlangResult<BTreeSet<String>> {
    let mut refs = extract_free_module_refs_ml_with_mode(path, source, alias_mode)?;
    append_qualified_stdlib_token_refs(path, source, &mut refs)?;
    Ok(refs)
}

/// Extracts free uppercase module references plus `Stdlib.<Module>` qualified companion references
/// from an OCaml `.mli` interface unit.
///
/// # Arguments
/// * `path` - `.mli` file path.
/// * `source` - UTF-8 OCaml interface text.
///
/// # Returns
/// Sorted set of referenced module names (`"Hashtbl"`, `"Stdlib.Hashtbl"`, etc.).
///
/// # Errors
/// Returns [`OlangError`] on lexical or syntax errors.
pub fn extract_unit_stdlib_refs_mli(path: &Path, source: &str) -> OlangResult<BTreeSet<String>> {
    extract_unit_stdlib_refs_mli_with_mode(path, source, AliasDepsMode::TrackAliasDeps)
}

/// Extracts `.mli` free uppercase and `Stdlib.<Module>` references honoring `alias_mode` (`-no-alias-deps`).
///
/// # Arguments
/// * `path` - `.mli` file path.
/// * `source` - UTF-8 OCaml interface text.
/// * `alias_mode` - [`AliasDepsMode`].
///
/// # Returns
/// Sorted set of referenced module names.
///
/// # Errors
/// Returns [`OlangError`] on lexical or syntax errors.
pub fn extract_unit_stdlib_refs_mli_with_mode(
    path: &Path,
    source: &str,
    alias_mode: AliasDepsMode,
) -> OlangResult<BTreeSet<String>> {
    let mut refs = extract_free_module_refs_mli_with_mode(path, source, alias_mode)?;
    append_qualified_stdlib_token_refs(path, source, &mut refs)?;
    Ok(refs)
}

/// Blanks out top-level zero-side-effect companion module aliases (`module M = M` and `module M : S = M`)
/// inside `stdlib.ml` so only runtime-initializer dependencies remain.
///
/// # Arguments
/// * `ml_path` - Path to `stdlib.ml`.
/// * `ml_src` - UTF-8 contents of `stdlib.ml`.
///
/// # Returns
/// Space-masked UTF-8 source preserving all value/initializer items and line offsets.
///
/// # Errors
/// Returns [`OlangError`] on syntax or UTF-8 validation failure.
fn mask_stdlib_companion_aliases(ml_path: &Path, ml_src: &str) -> OlangResult<String> {
    let unit = parse_implementation(ml_path, ml_src)?;
    let mut alias_spans = Vec::new();
    for &item_id in &unit.items {
        let node = unit.arena.get(item_id)?;
        if let StructItem::Module(mb) = &node.kind {
            let mut expr_id = mb.expr;
            while let ModExpr::Constraint { expr, .. } = &unit.arena.get(expr_id)?.kind {
                expr_id = *expr;
            }
            if let Some(bound_name) = &mb.name
                && let ModExpr::Path(ModPath::Ident(target)) = &unit.arena.get(expr_id)?.kind
                && bound_name.as_str() == target.as_str()
            {
                alias_spans.push((node.span.start().get(), node.span.end().get()));
            }
        }
    }
    let mut masked = String::with_capacity(ml_src.len());
    for (byte_idx, ch) in ml_src.char_indices() {
        if alias_spans
            .iter()
            .any(|&(start, end)| byte_idx >= start && byte_idx < end)
        {
            masked.push(' ');
        } else {
            masked.push(ch);
        }
    }
    Ok(masked)
}

/// Extracts runtime link dependencies for a single `stdlib` unit stem, pruning pure `module M = M`
/// namespace aliases from `stdlib.ml`.
///
/// # Arguments
/// * `stem` - Lowercase `stdlib` stem (`"stdlib"`, `"hashtbl"`, etc.).
/// * `ml_path` - Path to `<stem>.ml`.
/// * `ml_src` - UTF-8 source text of `<stem>.ml`.
///
/// # Returns
/// Sorted set of runtime dependency module names.
///
/// # Errors
/// Returns [`OlangError`] on lexical or syntax errors.
fn extract_stdlib_stem_runtime_deps_ml(
    stem: &str,
    ml_path: &Path,
    ml_src: &str,
) -> OlangResult<BTreeSet<String>> {
    if stem == "stdlib" {
        let masked_src = mask_stdlib_companion_aliases(ml_path, ml_src)?;
        extract_unit_stdlib_refs_ml(ml_path, &masked_src)
    } else {
        extract_unit_stdlib_refs_ml(ml_path, ml_src)
    }
}

/// Resolves `(stdlib_tree_digest, deps_by_stem, StatCacheOutcome)` via `stdlib-stat-index.bin`
/// metadata validation, avoiding all `stdlib/*.{mli,ml}` reads on [`StatCacheOutcome::WarmHit`].
///
/// # Arguments
/// * `stdlib_dir` - `stdlib/` source directory.
/// * `cache_root_dir` - Persistent `olang-stdlib-cache` directory.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Triple `(tree_digest, deps_by_stem, outcome)`.
///
/// # Errors
/// Returns [`OlangError`] if reading or scanning a present `stdlib/*.ml` file fails during rebuild.
pub fn resolve_stdlib_stat_index_with_outcome(
    stdlib_dir: &Path,
    cache_root_dir: &Path,
    fs: &dyn FsPort,
) -> OlangResult<(u64, BTreeMap<String, Vec<String>>, StatCacheOutcome)> {
    let current_stats = stat_stdlib_tree(stdlib_dir, fs);
    let manifest_path = cache_root_dir.join(STDLIB_STAT_INDEX_FILENAME);
    if let Ok(raw) = fs.read_bytes(&manifest_path)
        && let Some(decoded) = decode_stdlib_stat_index(&raw)
        && decoded.file_stats.len() == current_stats.len()
        && decoded.file_stats == current_stats
    {
        return Ok((
            decoded.tree_digest,
            decoded.deps_by_stem,
            StatCacheOutcome::WarmHit,
        ));
    }

    let tree_digest = compute_stdlib_tree_digest(stdlib_dir, fs);
    let mut deps_by_stem = BTreeMap::new();
    for &stem in &STDLIB_BUILD_ORDER {
        let ml_path = stdlib_dir.join(format!("{stem}.ml"));
        if fs.exists(&ml_path) {
            let ml_src = fs.read_to_string(&ml_path)?;
            let refs = extract_stdlib_stem_runtime_deps_ml(stem, &ml_path, &ml_src)?;
            deps_by_stem.insert(stem.to_owned(), refs.into_iter().collect());
        }
    }
    let _ = fs.create_dir_all(cache_root_dir);
    let encoded = encode_stdlib_stat_index(tree_digest, &current_stats, &deps_by_stem);
    let _ = fs.write_bytes(&manifest_path, &encoded);
    Ok((tree_digest, deps_by_stem, StatCacheOutcome::ColdRebuild))
}

/// Resolves `(stdlib_tree_digest, deps_by_stem)` via `stdlib-stat-index.bin` metadata validation.
///
/// Falls back to full FNV-1a content hashing and AST dependency scanning on cold or invalidated runs.
///
/// # Arguments
/// * `stdlib_dir` - `stdlib/` source directory.
/// * `cache_root_dir` - Persistent `olang-stdlib-cache` directory.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Pair `(tree_digest, deps_by_stem)`.
///
/// # Errors
/// Returns [`OlangError`] if reading or scanning a present `stdlib/*.ml` file fails during rebuild.
pub fn resolve_stdlib_stat_index(
    stdlib_dir: &Path,
    cache_root_dir: &Path,
    fs: &dyn FsPort,
) -> OlangResult<(u64, BTreeMap<String, Vec<String>>)> {
    let (digest, deps, _outcome) =
        resolve_stdlib_stat_index_with_outcome(stdlib_dir, cache_root_dir, fs)?;
    Ok((digest, deps))
}

/// Normalizes an external module reference (`"Hashtbl"`, `"Stdlib.Hashtbl"`, or `"Stdlib.Hashtbl.Make"`)
/// to its top-level `stdlib` companion unit name (`"Hashtbl"`).
///
/// # Arguments
/// * `raw_ref` - Unqualified or `Stdlib.`-prefixed module path string.
///
/// # Returns
/// Canonical unit identifier candidate.
fn normalize_stdlib_unit_ref(raw_ref: &str) -> &str {
    let stripped = raw_ref.strip_prefix("Stdlib.").unwrap_or(raw_ref);
    match stripped.split_once('.') {
        Some((head, _)) => head,
        None => stripped,
    }
}

/// Resolves the minimal transitive closure of `stdlib` unit stems required by `seed_refs` and `companions`.
///
/// # Arguments
/// * `seed_refs` - External module names (`"Hashtbl"`, `"Stdlib.Hashtbl"`, etc.) referenced by user units.
/// * `companions` - Explicitly linked [`CompanionLibrary`] archives.
/// * `deps_by_stem` - Pre-indexed `stem -> runtime_module_refs` map from [`resolve_stdlib_stat_index`].
///
/// # Returns
/// Ordered vector of `stdlib/` stems following [`STDLIB_BUILD_ORDER`].
#[must_use]
pub fn compute_required_stdlib_stems(
    seed_refs: &BTreeSet<String>,
    companions: &[CompanionLibrary],
    deps_by_stem: &BTreeMap<String, Vec<String>>,
) -> Vec<String> {
    let mut cap_to_stem: BTreeMap<String, String> = BTreeMap::new();
    for &stem in &STDLIB_BUILD_ORDER {
        if deps_by_stem.contains_key(stem) {
            let fake_path = PathBuf::from(format!("{stem}.ml"));
            cap_to_stem.insert(
                unit_name_from_path(&fake_path).unwrap_or_default(),
                stem.to_owned(),
            );
        }
    }

    let mut needed_stems: BTreeSet<String> = BTreeSet::new();
    let mut worklist: Vec<String> = Vec::new();
    if deps_by_stem.contains_key("stdlib") {
        needed_stems.insert(String::from("stdlib"));
        worklist.push(String::from("stdlib"));
    }
    for comp in companions {
        for &st in comp.unit_stems() {
            if cap_to_stem.values().any(|v| v == st) && needed_stems.insert(st.to_owned()) {
                worklist.push(st.to_owned());
            }
        }
    }
    for r in seed_refs {
        let unit_key = normalize_stdlib_unit_ref(r);
        if let Some(stem) = cap_to_stem.get(unit_key)
            && needed_stems.insert(stem.clone())
        {
            worklist.push(stem.clone());
        }
    }

    while let Some(stem) = worklist.pop() {
        for dep_cap in deps_by_stem.get(&stem).into_iter().flatten() {
            let unit_key = normalize_stdlib_unit_ref(dep_cap);
            if let Some(dep_stem) = cap_to_stem.get(unit_key)
                && needed_stems.insert(dep_stem.clone())
            {
                worklist.push(dep_stem.clone());
            }
        }
    }

    let mut ordered = Vec::new();
    for &stem in &STDLIB_BUILD_ORDER {
        if needed_stems.contains(stem) {
            ordered.push(stem.to_owned());
        }
    }
    ordered
}

/// Computes a 64-bit FNV-1a content fingerprint across all present `stdlib/*.{mli,ml}` sources,
/// salted with [`STDLIB_STAT_INDEX_VERSION`].
///
/// # Arguments
/// * `stdlib_dir` - `stdlib/` source directory.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Deterministic 64-bit FNV-1a hash invalidating cached `.ocmi`/`.ocmx`/`.o` artifacts on any `stdlib` or compiler edit.
fn compute_stdlib_tree_digest(stdlib_dir: &Path, fs: &dyn FsPort) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325 ^ u64::from(STDLIB_STAT_INDEX_VERSION);
    hash = hash.wrapping_mul(0x0100_0000_01b3);
    for &stem in &STDLIB_BUILD_ORDER {
        for ext in ["mli", "ml"] {
            if let Ok(bytes) = fs.read_bytes(&stdlib_dir.join(format!("{stem}.{ext}"))) {
                for &b in &bytes {
                    hash ^= u64::from(b);
                    hash = hash.wrapping_mul(0x0100_0000_01b3);
                }
            }
        }
    }
    hash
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

/// Ensures `cmi_dir/<unit_lower>.ocmi` exists for `stem` whenever `<stem>.mli` is present.
///
/// # Arguments
/// * `stem` - Lowercase `stdlib` unit stem.
/// * `stdlib_src_dir` - `stdlib/` source directory.
/// * `cmi_dir` - Shared profile `cmi/` directory.
/// * `fs` - [`FsPort`] implementation.
///
/// # Errors
/// Returns [`OlangError`] if reading or typechecking `<stem>.mli` fails.
fn ensure_stdlib_stem_cmi(
    stem: &str,
    stdlib_src_dir: &Path,
    cmi_dir: &Path,
    fs: &dyn FsPort,
) -> OlangResult<()> {
    let mli_path = stdlib_src_dir.join(format!("{stem}.mli"));
    let ml_path = stdlib_src_dir.join(format!("{stem}.ml"));
    let cap_name = unit_name_from_path(&ml_path)?;
    let unit_lower = cap_name.to_ascii_lowercase();
    let pool_cmi = cmi_dir.join(format!("{unit_lower}.ocmi"));
    let stdlib_alias_mode = if stem == "stdlib" {
        SemaAliasDepsMode::NoAliasDeps
    } else {
        SemaAliasDepsMode::TrackAliasDeps
    };
    if fs.exists(&mli_path) && !fs.exists(&pool_cmi) {
        let mli_src = fs.read_to_string(&mli_path)?;
        let cfg = SemaConfig {
            include_dirs: vec![cmi_dir.to_path_buf()],
            emit_ocmi_output: Some(pool_cmi),
            alias_deps: stdlib_alias_mode,
            ..SemaConfig::default()
        };
        let typed_mli = check_interface(&mli_path, &mli_src, &cfg, Some(fs))?;
        let _ = emit_verified_cmi(&typed_mli, &mli_path, &cfg, Some(fs))?;
    }
    Ok(())
}

/// Compiles (when absent in `obj_dir` or `cmi_dir`) `<stem>.ml` into `obj_dir/<stem>.o` and `cmi_dir/<unit>.ocmx`.
///
/// # Arguments
/// * `stem` - Lowercase `stdlib` unit stem.
/// * `dirs` - `(stdlib_src_dir, cmi_dir, obj_dir)` paths.
/// * `profile` - [`StdlibCacheProfile`] governing optimization, LTO bitcode emission, and CPU tuning.
/// * `triple` - Target [`TargetTriple`].
/// * `ocmx_cache` - Shared [`OcmxArtifactCache`].
/// * `ports` - `(fs, mlir_session, llvm_target)` ports.
///
/// # Returns
/// Target `.o`/`.obj` path for `stem`.
///
/// # Errors
/// Returns [`OlangError`] on implementation compilation or filesystem failure.
fn compile_stdlib_stem_ml_if_needed(
    stem: &str,
    dirs: (&Path, &Path, &Path),
    profile: &StdlibCacheProfile<'_>,
    triple: &TargetTriple,
    ocmx_cache: &OcmxArtifactCache,
    ports: (&dyn FsPort, &PersistentMlirSession, &dyn LlvmTargetPort),
) -> OlangResult<PathBuf> {
    let (stdlib_src_dir, cmi_dir, obj_dir) = dirs;
    let (fs, mlir_session, llvm_target) = ports;
    let ml_path = stdlib_src_dir.join(format!("{stem}.ml"));
    let cap_name = unit_name_from_path(&ml_path)?;
    let unit_lower = cap_name.to_ascii_lowercase();
    let pool_cmi = cmi_dir.join(format!("{unit_lower}.ocmi"));
    let pool_ocmx = cmi_dir.join(format!("{unit_lower}.ocmx"));
    let naming = ArtifactNamingConvention::for_object_format(triple.object_format());
    let obj_path = obj_dir.join(format!("{stem}.{}", naming.object_extension()));
    if fs.exists(&obj_path) && fs.exists(&pool_ocmx) {
        return Ok(obj_path);
    }
    let stdlib_alias_mode = if stem == "stdlib" {
        SemaAliasDepsMode::NoAliasDeps
    } else {
        SemaAliasDepsMode::TrackAliasDeps
    };
    let ml_src = fs.read_to_string(&ml_path)?;
    let cfg = SemaConfig {
        include_dirs: vec![cmi_dir.to_path_buf()],
        emit_ocmi_output: (!fs.exists(&pool_cmi)).then_some(pool_cmi),
        alias_deps: stdlib_alias_mode,
        ..SemaConfig::default()
    };
    let unit_cfg = UnitCodegenConfig {
        opt_level: profile.opt_level,
        debug_info: profile.debug_info,
        lto_mode: profile.lto_mode,
        cpu_policy: profile.cpu_policy.clone(),
        pgo_mode: PgoMode::Disabled,
        role: UnitLinkRole::LibraryOrIntermediate,
        opaque_mode: OpaqueMode::StandardCrossModule,
        for_pack_prefix: None,
    };
    let compiled = compile_ml_unit_with_config_and_cache(
        &ml_path,
        &ml_src,
        &cfg,
        &unit_cfg,
        triple,
        Some(ocmx_cache),
        (fs, mlir_session, llvm_target),
    )?;
    compiled.ocmx_summary.write_to_fs(fs, &pool_ocmx)?;
    ocmx_cache.insert_cached(pool_ocmx, Arc::new(compiled.ocmx_summary.clone()));
    fs.write_bytes(&obj_path, &compiled.object_bytes)?;
    Ok(obj_path)
}

/// Compiles a single parallel Kahn wave of `stdlib` `.ml` stems across `std::thread::scope` workers.
///
/// Uses the caller's `mlir_session` directly for 1-unit waves (zero thread spawn overhead) and
/// spawns scoped worker threads (each owning a thread-local [`PersistentMlirSession`]) for multi-unit waves.
///
/// # Arguments
/// * `wave` - Independent `stdlib` stems whose `.ocmx` dependencies are already written.
/// * `dirs` - `(stdlib_src_dir, cmi_dir, obj_dir)` paths.
/// * `profile` - [`StdlibCacheProfile`].
/// * `triple` - Target [`TargetTriple`].
/// * `ocmx_cache` - Shared [`OcmxArtifactCache`].
/// * `ports` - `(fs, mlir_session, llvm_target)` ports.
///
/// # Errors
/// Returns [`OlangError`] if any stem in `wave` fails compilation.
fn compile_stdlib_wave_parallel(
    wave: &[String],
    dirs: (&Path, &Path, &Path),
    profile: &StdlibCacheProfile<'_>,
    triple: &TargetTriple,
    ocmx_cache: &Arc<OcmxArtifactCache>,
    ports: (&dyn FsPort, &PersistentMlirSession, &dyn LlvmTargetPort),
) -> OlangResult<()> {
    let (fs, mlir_session, llvm_target) = ports;
    if let [single] = wave {
        let _ = compile_stdlib_stem_ml_if_needed(
            single,
            dirs,
            profile,
            triple,
            ocmx_cache,
            (fs, mlir_session, llvm_target),
        )?;
        return Ok(());
    }
    let max_threads = std::thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get);
    let chunk_size = wave.len().div_ceil(max_threads.max(1)).max(1);
    std::thread::scope(|scope| -> OlangResult<()> {
        let mut handles = Vec::new();
        for chunk in wave.chunks(chunk_size) {
            let cache_ref = Arc::clone(ocmx_cache);
            handles.push(scope.spawn(move || -> OlangResult<()> {
                let worker_session = PersistentMlirSession::new();
                for stem in chunk {
                    let _ = compile_stdlib_stem_ml_if_needed(
                        stem,
                        dirs,
                        profile,
                        triple,
                        &cache_ref,
                        (fs, &worker_session, llvm_target),
                    )?;
                }
                Ok(())
            }));
        }
        for handle in handles {
            handle.join().unwrap_or(Ok(()))?;
        }
        Ok(())
    })
}

/// Builds and caches `.ocmi` interfaces, `.o`/`.obj` objects, and static `stdlib` archive (`LtoMode::Disabled`).
///
/// # Arguments
/// * `toolchain` - Resolved [`DriverToolchainPaths`].
/// * `seed_refs` - External module names referenced by user units.
/// * `companions` - Requested [`CompanionLibrary`] archives.
/// * `opt_level` - [`OptimizationLevel`].
/// * `triple` - Target [`TargetTriple`].
/// * `ports` - `(fs, runner, mlir_session, llvm_target)` ports.
///
/// # Returns
/// [`PreparedStdlib`] ready for typechecking and native linking.
///
/// # Errors
/// Returns [`OlangError`] on `stdlib` compilation or static archiving failure.
pub fn ensure_stdlib_artifacts(
    toolchain: &DriverToolchainPaths,
    seed_refs: &BTreeSet<String>,
    companions: &[CompanionLibrary],
    opt_level: OptimizationLevel,
    triple: &TargetTriple,
    ports: (
        &dyn FsPort,
        &dyn ProcessPort,
        &PersistentMlirSession,
        &dyn LlvmTargetPort,
    ),
) -> OlangResult<PreparedStdlib> {
    let profile = StdlibCacheProfile {
        opt_level,
        debug_info: DebugInfoMode::Disabled,
        lto_mode: LtoMode::Disabled,
        cpu_policy: &TargetCpuPolicy::GenericBaseline,
    };
    ensure_stdlib_artifacts_with_profile(toolchain, seed_refs, companions, &profile, triple, ports)
}

/// Builds and caches `stdlib` `.ocmi`/`.ocmx`/`.o`/`.obj` and `.a`/`.lib` archives for `profile`.
///
/// Keys cached archives by `(opt_level, lto_mode, cpu_policy, triple, tree_digest)`.
///
/// # Arguments
/// * `toolchain` - Resolved [`DriverToolchainPaths`].
/// * `seed_refs` - External module names referenced by user units.
/// * `companions` - Requested [`CompanionLibrary`] archives.
/// * `profile` - [`StdlibCacheProfile`] controlling optimization, LTO bitcode, and CPU tuning.
/// * `triple` - Target [`TargetTriple`].
/// * `ports` - `(fs, runner, mlir_session, llvm_target)` ports.
///
/// # Returns
/// [`PreparedStdlib`] ready for typechecking and native linking.
///
/// # Errors
/// Returns [`OlangError`] on `stdlib` compilation or static archiving failure.
pub fn ensure_stdlib_artifacts_with_profile(
    toolchain: &DriverToolchainPaths,
    seed_refs: &BTreeSet<String>,
    companions: &[CompanionLibrary],
    profile: &StdlibCacheProfile<'_>,
    triple: &TargetTriple,
    ports: (
        &dyn FsPort,
        &dyn ProcessPort,
        &PersistentMlirSession,
        &dyn LlvmTargetPort,
    ),
) -> OlangResult<PreparedStdlib> {
    let (fs, runner, mlir_session, llvm_target) = ports;
    let (tree_digest, deps_by_stem, _stat_outcome) = resolve_stdlib_stat_index_with_outcome(
        &toolchain.stdlib_src_dir,
        &toolchain.cache_root_dir,
        fs,
    )?;
    let profile_dir = toolchain.cache_root_dir.join(format!(
        "v13-{STDLIB_STAT_INDEX_VERSION:08x}-{}-{}-{}-{}-{}-{}-{tree_digest:016x}",
        profile.opt_level.as_cli_flag().trim_start_matches('-'),
        profile.debug_slug(),
        profile.lto_slug(),
        profile.cpu_policy.cache_key_token(),
        profile.wasm_features_slug(triple),
        triple.as_str()
    ));
    let cmi_dir = profile_dir.join("cmi");
    let obj_dir = profile_dir.join("obj");

    let required_stems = compute_required_stdlib_stems(seed_refs, companions, &deps_by_stem);
    let mut linked_units = Vec::with_capacity(required_stems.len());
    for stem in &required_stems {
        let cap_name =
            unit_name_from_path(&PathBuf::from(format!("{stem}.ml"))).unwrap_or_default();
        linked_units.push(LinkedUnitSpec::from_unit_name_for_target(&cap_name, triple));
    }

    let naming = ArtifactNamingConvention::for_object_format(triple.object_format());
    let ready_stamp = cmi_dir.join(STDLIB_READY_STAMP_FILENAME);
    let archive_path = profile_dir.join(naming.format_static_lib_filename("olang_stdlib"));
    if fs.exists(&archive_path) && fs.exists(&ready_stamp) {
        return Ok(PreparedStdlib {
            cmi_dir,
            archive_path,
            linked_units,
        });
    }

    fs.create_dir_all(&cmi_dir)?;
    fs.create_dir_all(&obj_dir)?;

    let present_stems: Vec<String> = STDLIB_BUILD_ORDER
        .iter()
        .copied()
        .filter(|stem| deps_by_stem.contains_key(*stem))
        .map(str::to_owned)
        .collect();
    for stem in &present_stems {
        ensure_stdlib_stem_cmi(stem, &toolchain.stdlib_src_dir, &cmi_dir, fs)?;
    }
    let ocmx_cache = Arc::new(OcmxArtifactCache::new());
    for wave in stdlib_build_waves(&present_stems, &deps_by_stem) {
        compile_stdlib_wave_parallel(
            &wave,
            (&toolchain.stdlib_src_dir, &cmi_dir, &obj_dir),
            profile,
            triple,
            &ocmx_cache,
            (fs, mlir_session, llvm_target),
        )?;
    }

    let obj_ext = naming.object_extension();
    let obj_paths: Vec<PathBuf> = present_stems
        .iter()
        .map(|stem| obj_dir.join(format!("{stem}.{obj_ext}")))
        .collect();
    if !obj_paths.is_empty() {
        let effective_ar = if toolchain.archiver.0 == StaticArchiverFlavor::PosixAr {
            (StaticArchiverFlavor::PosixAr, toolchain.ar_bin.as_path())
        } else {
            (toolchain.archiver.0, toolchain.archiver.1.as_path())
        };
        archive_stdlib_objects(effective_ar, &archive_path, &obj_paths, fs, runner)?;
    }
    fs.write_bytes(&ready_stamp, b"ready\n")?;

    Ok(PreparedStdlib {
        cmi_dir,
        archive_path,
        linked_units,
    })
}

/// Archives `obj_paths` into `archive_path` atomically via `ar rcs` or `llvm-lib.exe` / `lib.exe /NOLOGO /OUT:...`.
///
/// # Arguments
/// * `archiver` - `(StaticArchiverFlavor, executable_path)` pair.
/// * `archive_path` - Destination `.a` or `.lib` archive path.
/// * `obj_paths` - Member `.o` / `.obj` object paths.
/// * `fs` - [`FsPort`] used for atomic staging publication and cleanup.
/// * `runner` - [`ProcessPort`].
///
/// # Errors
/// Returns [`OlangError::NativeLink`] if the archiver exits non-zero.
pub fn archive_stdlib_objects(
    archiver: (StaticArchiverFlavor, &Path),
    archive_path: &Path,
    obj_paths: &[PathBuf],
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
) -> OlangResult<()> {
    let (ar_flavor, ar_bin) = archiver;
    let ar_ext = match ar_flavor {
        StaticArchiverFlavor::PosixAr | StaticArchiverFlavor::LlvmAr => "a",
        StaticArchiverFlavor::LlvmLib | StaticArchiverFlavor::MsvcLibExe => "lib",
    };
    let fname = archive_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("libolang_stdlib.a");
    let tmp_archive =
        archive_path.with_file_name(format!(".{fname}.tmp.{}.{ar_ext}", std::process::id()));
    let mut ar_args = match ar_flavor {
        StaticArchiverFlavor::PosixAr | StaticArchiverFlavor::LlvmAr => {
            vec![OsString::from("rcs"), tmp_archive.as_os_str().to_owned()]
        }
        StaticArchiverFlavor::LlvmLib | StaticArchiverFlavor::MsvcLibExe => {
            let mut out_arg = OsString::from("/OUT:");
            out_arg.push(tmp_archive.as_os_str());
            vec![OsString::from("/NOLOGO"), out_arg]
        }
    };
    for op in obj_paths {
        ar_args.push(op.as_os_str().to_owned());
    }
    let spec = CommandSpec {
        binary: ar_bin.to_path_buf(),
        args: ar_args,
        working_dir: None,
        env: host_toolchain_env(),
        timeout: TimeoutMillis::ONE_HUNDRED_TWENTY_SECONDS,
    };
    let out = runner.run_command(&spec)?;
    if !out.exit_code.is_success() {
        let _ = fs.remove_file(&tmp_archive);
        return Err(OlangError::NativeLink {
            executable: archive_path.to_path_buf(),
            reason: format!(
                "static archiver '{}' failed (exit {}): {}",
                ar_bin.display(),
                out.exit_code.raw_code(),
                out.stderr_utf8()?
            ),
        });
    }
    if fs.exists(&tmp_archive) {
        let ar_bytes = fs.read_bytes(&tmp_archive)?;
        fs.write_bytes(archive_path, &ar_bytes)?;
        let _ = fs.remove_file(&tmp_archive);
    }
    Ok(())
}
