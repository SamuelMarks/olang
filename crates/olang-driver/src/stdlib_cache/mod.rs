// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Relocatable toolchain discovery and cached `stdlib` `.ocmi` + `.o`/`.a` archive builder.

/// Metadata-indexed `stdlib-stat-index.bin`, transitive dead-module pruning, and parallel wave builder.
mod stat_index_and_reachability;
/// Single-unit `.ml` compilation, `.ocmx` export refresh, and effect/startup runtime classification.
mod unit_compile;

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};

use olang_codegen::LtoMode;
use olang_error::{OlangError, OlangResult};
use olang_ports::{
    fs::FsPort,
    process::{CommandSpec, ProcessPort},
};
use olang_types::{
    WasmExecModel,
    compiler::{
        ArtifactNamingConvention, CCompilerFlavor, NativeLinkerFlavor, ObjectContainerFormat,
        OptimizationLevel, StaticArchiverFlavor, TargetTriple,
    },
    modes::TimeoutMillis,
};

use crate::{
    cli::LinkerOverride,
    msvc_toolchain::{MsvcDiscoveryRequest, resolve_msvc_toolchain},
    wasm_toolchain::{
        CStubRequirement, WasiCrtArtifacts, WasmDiscoveryRequest, resolve_wasm_toolchain,
    },
};

pub use stat_index_and_reachability::{
    STDLIB_BUILD_LOCK_FILENAME, STDLIB_READY_STAMP_FILENAME, STDLIB_STAT_INDEX_FILENAME,
    STDLIB_STAT_INDEX_VERSION, StatCacheOutcome, compute_required_stdlib_stems,
    ensure_stdlib_artifacts, ensure_stdlib_artifacts_with_profile, extract_unit_stdlib_refs_ml,
    extract_unit_stdlib_refs_ml_with_mode, extract_unit_stdlib_refs_mli,
    extract_unit_stdlib_refs_mli_with_mode, resolve_stdlib_stat_index,
    resolve_stdlib_stat_index_with_outcome,
};
pub use unit_compile::{
    CompiledMlUnit, EffectRuntimeUsage, OpaqueMode, PreparedStdlib, StdlibCacheProfile,
    UnitCodegenConfig, UnitLinkRole, classify_oml_effect_usage, classify_oml_startup_runtime_mode,
    compile_ml_unit_for_role, compile_ml_unit_to_object, compile_ml_unit_with_config,
    compile_ml_unit_with_config_and_cache, compile_ml_unit_with_ocmx,
    refresh_ocmx_exports_from_optimized_hloml,
};

/// Environment variable names forwarded to native C compiler, archiver, and linker subprocesses.
pub const HOST_TOOLCHAIN_ENV_KEYS: [&str; 38] = [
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
    "CARGO_HOME",
    "RUSTUP_HOME",
    "RUSTUP_TOOLCHAIN",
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

/// Extracts a non-empty trimmed `CARGO_TARGET_DIR` path from `env`, if present.
///
/// # Arguments
/// * `env` - Optional environment variable map.
///
/// # Returns
/// `Some(&Path)` when `CARGO_TARGET_DIR` is set to a non-whitespace string, else `None`.
fn nonempty_cargo_target_dir(env: Option<&BTreeMap<String, String>>) -> Option<&Path> {
    env.and_then(|m| m.get("CARGO_TARGET_DIR"))
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(Path::new)
}

/// Appends `exe_hint`-relative and `CARGO_TARGET_DIR`-relative target-scoped runtime archive paths onto `out`.
///
/// # Arguments
/// * `out` - Candidate path accumulator.
/// * `exe_hint` - Optional running `olang` executable path.
/// * `triple` - Target [`TargetTriple`].
/// * `profile` - [`RuntimeBuildProfile`] ordering `debug` vs `release`.
/// * `env` - Optional environment variable map probed for `CARGO_TARGET_DIR`.
/// * `rt_filename` - `"libolang_rt.a"` or `"olang_rt.lib"`.
fn push_local_target_runtime_candidates(
    out: &mut Vec<PathBuf>,
    exe_hint: Option<&Path>,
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
            if let Some(exe_grandparent) = exe_parent.parent() {
                push_profile_pair(out, &exe_grandparent.join(triple_str), profile, rt_filename);
            }
        }
    }
    if let Some(cargo_tgt) = nonempty_cargo_target_dir(env) {
        push_profile_pair(out, &cargo_tgt.join(triple_str), profile, rt_filename);
    }
}

/// Appends `<repo_root>/lib/<triple>/...` and `<repo_root>/target/<triple>/...` runtime archive paths onto `out`.
///
/// # Arguments
/// * `out` - Candidate path accumulator.
/// * `repo_root` - Resolved repository or SDK root directory.
/// * `triple` - Target [`TargetTriple`].
/// * `profile` - [`RuntimeBuildProfile`] ordering `debug` vs `release`.
/// * `rt_filename` - `"libolang_rt.a"` or `"olang_rt.lib"`.
fn push_repo_target_runtime_candidates(
    out: &mut Vec<PathBuf>,
    repo_root: &Path,
    triple: &TargetTriple,
    profile: RuntimeBuildProfile,
    rt_filename: &str,
) {
    let triple_str = triple.as_str();
    out.push(repo_root.join("lib").join(triple_str).join(rt_filename));
    push_profile_pair(
        out,
        &repo_root.join("target").join(triple_str),
        profile,
        rt_filename,
    );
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
    push_local_target_runtime_candidates(out, exe_hint, triple, profile, env, rt_filename);
    push_repo_target_runtime_candidates(out, repo_root, triple, profile, rt_filename);
}

/// Appends flat host runtime static archive paths under `exe_hint` and `CARGO_TARGET_DIR` onto `out`.
///
/// Probes `exe_dir`, `exe_dir/..`, `exe_dir/../..` (resolving `<target>/debug` from
/// `<target>/llvm-cov-target/debug/olang`), and `CARGO_TARGET_DIR` prior to `<repo_root>/target`.
///
/// # Arguments
/// * `out` - Candidate path accumulator.
/// * `exe_hint` - Optional running `olang` executable path.
/// * `profile` - [`RuntimeBuildProfile`] ordering `debug` vs `release`.
/// * `env` - Optional environment variable map probed for `CARGO_TARGET_DIR`.
/// * `rt_filename` - `"olang_rt.lib"` or `"libolang_rt.a"`.
fn push_local_flat_runtime_candidates(
    out: &mut Vec<PathBuf>,
    exe_hint: Option<&Path>,
    profile: RuntimeBuildProfile,
    env: Option<&BTreeMap<String, String>>,
    rt_filename: &str,
) {
    if let Some(exe_dir) = exe_hint.and_then(Path::parent) {
        out.push(exe_dir.join(rt_filename));
        if let Some(parent_dir) = exe_dir.parent() {
            out.push(parent_dir.join(rt_filename));
            out.push(parent_dir.join("lib").join(rt_filename));
            if let Some(grandparent_dir) = parent_dir.parent() {
                push_profile_pair(out, grandparent_dir, profile, rt_filename);
            }
        }
    }
    if let Some(cargo_tgt) = nonempty_cargo_target_dir(env) {
        push_profile_pair(out, cargo_tgt, profile, rt_filename);
    }
}

/// Appends `<repo_root>/lib/<rt>` and `<repo_root>/target/{debug,release}/<rt>` fallback paths onto `out`.
///
/// # Arguments
/// * `out` - Candidate path accumulator.
/// * `repo_root` - Resolved repository or SDK root directory.
/// * `profile` - [`RuntimeBuildProfile`] ordering `debug` vs `release`.
/// * `rt_filename` - `"olang_rt.lib"` or `"libolang_rt.a"`.
fn push_repo_flat_runtime_candidates(
    out: &mut Vec<PathBuf>,
    repo_root: &Path,
    profile: RuntimeBuildProfile,
    rt_filename: &str,
) {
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
    if let Some(triple) = target_triple
        && triple.is_wasm()
    {
        push_target_runtime_lib_candidates(
            &mut rt_candidates,
            exe_hint,
            repo_root,
            triple,
            profile,
            env,
            primary_rt,
        );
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
    if let Some(triple) = target_triple {
        push_local_target_runtime_candidates(
            &mut rt_candidates,
            exe_hint,
            triple,
            profile,
            env,
            primary_rt,
        );
        push_local_target_runtime_candidates(
            &mut rt_candidates,
            exe_hint,
            triple,
            profile,
            env,
            secondary_rt,
        );
    }
    push_local_flat_runtime_candidates(&mut rt_candidates, exe_hint, profile, env, primary_rt);
    push_local_flat_runtime_candidates(&mut rt_candidates, exe_hint, profile, env, secondary_rt);
    if let Some(triple) = target_triple {
        push_repo_target_runtime_candidates(
            &mut rt_candidates,
            repo_root,
            triple,
            profile,
            primary_rt,
        );
        push_repo_target_runtime_candidates(
            &mut rt_candidates,
            repo_root,
            triple,
            profile,
            secondary_rt,
        );
    }
    push_repo_flat_runtime_candidates(&mut rt_candidates, repo_root, profile, primary_rt);
    push_repo_flat_runtime_candidates(&mut rt_candidates, repo_root, profile, secondary_rt);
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
