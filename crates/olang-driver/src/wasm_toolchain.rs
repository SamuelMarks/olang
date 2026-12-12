// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Port-abstracted `WebAssembly` linker, archiver, WASI CRT, `clang`, and `Binaryen` discovery.
//!
//! Unconditionally compiled on all host operating systems so discovery, sysroot fallback selection,
//! and actionable [`OlangError::WasmToolchainDiscovery`] diagnostics are verified deterministically
//! via `InMemoryFs` and `RecordedProcessRunner`.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_ports::{
    fs::FsPort,
    process::{CommandSpec, ProcessPort},
};
use olang_types::{
    WasmExecModel,
    compiler::{
        CCompilerFlavor, NativeLinkerFlavor, StaticArchiverFlavor, TargetAbiEnv, TargetTriple,
    },
    modes::TimeoutMillis,
};

use crate::msvc_toolchain::split_env_path_list;

/// Host triples probed under `<rustc_sysroot>/lib/rustlib/<host>/bin` without recursive directory scans.
const KNOWN_RUSTLIB_HOSTS: [&str; 6] = [
    "aarch64-apple-darwin",
    "x86_64-apple-darwin",
    "x86_64-unknown-linux-gnu",
    "aarch64-unknown-linux-gnu",
    "x86_64-pc-windows-msvc",
    "aarch64-pc-windows-msvc",
];

/// Policy governing whether `.c` FFI compiler discovery is mandatory for the current driver invocation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CStubRequirement {
    /// No `.c` FFI inputs were passed; `clang` discovery is best-effort and non-fatal.
    #[default]
    NoCStubs,
    /// At least one `.c` FFI stub input is present; missing `clang` raises [`OlangError::WasmToolchainDiscovery`].
    RequiresCCompiler,
}

/// Discovered WASI sysroot directory, `crt1` startup objects, and `libc.a` static archive.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WasiCrtArtifacts {
    /// Optional `wasi-sysroot` root directory containing `include/` and `lib/<triple>/`.
    pub wasi_sysroot_dir: Option<PathBuf>,
    /// Optional `crt1-command.o` startup object defining `_start` (and `component-type` on `wasip2`).
    pub crt1_command_obj: Option<PathBuf>,
    /// Optional `crt1-reactor.o` startup object defining `_initialize` (`__wasm_call_ctors`).
    pub crt1_reactor_obj: Option<PathBuf>,
    /// Optional `wasi-libc` `libc.a` archive satisfying `malloc`, `free`, and preopen symbols.
    pub libc_archive: Option<PathBuf>,
}

impl WasiCrtArtifacts {
    /// Returns `(crt1_obj, libc_archive)` when both exist for `exec_model`.
    ///
    /// # Arguments
    /// * `exec_model` - Active [`WasmExecModel`] (`Command` selects `crt1-command.o`, `Reactor` selects `crt1-reactor.o`).
    ///
    /// # Returns
    /// `Some((crt1_path, libc_path))` when a complete WASI CRT pair is available, or `None` otherwise.
    #[must_use]
    pub fn crt1_for_exec_model(&self, exec_model: WasmExecModel) -> Option<(&Path, &Path)> {
        let libc = self.libc_archive.as_deref()?;
        let crt1 = match exec_model {
            WasmExecModel::Command => self.crt1_command_obj.as_deref()?,
            WasmExecModel::Reactor => self.crt1_reactor_obj.as_deref()?,
        };
        Some((crt1, libc))
    }
}

/// Input parameters controlling [`resolve_wasm_toolchain`].
pub struct WasmDiscoveryRequest<'a> {
    /// Target `WebAssembly` triple (`wasm32-wasip1`, `wasm32-wasip2`, `wasm32-unknown-unknown`, etc.).
    pub target_triple: &'a TargetTriple,
    /// Optional path to the running `olang` executable.
    pub exe_hint: Option<&'a Path>,
    /// Optional resolved repository or relocatable SDK root directory.
    pub repo_or_sdk_root: Option<&'a Path>,
    /// Optional explicit CLI `--wasi-sysroot=<dir>` path.
    pub wasi_sysroot_override: Option<&'a Path>,
    /// Active [`WasmExecModel`] (`Command` vs `Reactor`).
    pub exec_model: WasmExecModel,
    /// Whether `.c` FFI stub compilation is required during this driver run.
    pub c_stub_req: CStubRequirement,
    /// Host environment variable snapshot (`OLANG_WASM_LD`, `WASI_SDK_PATH`, `BINARYEN_ROOT`, `PATH`, etc.).
    pub env: &'a BTreeMap<String, String>,
}

/// Fully resolved `WebAssembly` linker, archiver, WASI CRT, C compiler, and `Binaryen` tools.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedWasmToolchain {
    /// Resolved `wasm-ld` binary path (`ThinLTO` and core `WebAssembly` linking).
    pub wasm_ld_bin: PathBuf,
    /// Optional `wasm-component-ld` binary path (mandatory on `wasm32-wasip2`).
    pub wasm_component_ld_bin: Option<PathBuf>,
    /// Selected primary linker flavor and executable path (`WasmLd` or `WasmComponentLd`).
    pub linker: (NativeLinkerFlavor, PathBuf),
    /// Selected LLVM static archiver flavor and executable path (`(LlvmAr, llvm_ar)`).
    pub archiver: (StaticArchiverFlavor, PathBuf),
    /// Optional C FFI compiler flavor and executable path (`WasiClang` or `FreestandingWasmClang`).
    pub c_compiler: Option<(CCompilerFlavor, PathBuf)>,
    /// Optional LLVM `clang` builtin resource `include/` directory for `-ffreestanding` `<stdint.h>`.
    pub clang_resource_include_dir: Option<PathBuf>,
    /// Discovered WASI sysroot, `crt1-command.o`, `crt1-reactor.o`, and `libc.a` paths.
    pub wasi_crt: WasiCrtArtifacts,
    /// Optional `Binaryen` `wasm-opt` binary path.
    pub wasm_opt_bin: Option<PathBuf>,
    /// Optional `WABT` `wasm2wat` binary path for `--emit-wat`.
    pub wasm2wat_bin: Option<PathBuf>,
    /// Optional `Bytecode Alliance` `wasm-tools` binary path for componentization and `--emit-wat`.
    pub wasm_tools_bin: Option<PathBuf>,
    /// Optional bundled WASI Preview 2 `wasi_snapshot_preview1.{command,reactor}.wasm` adapter path.
    pub wasi_adapter_wasm: Option<PathBuf>,
}

/// Looks up an environment variable key case-insensitively in `env`, trimming surrounding whitespace.
///
/// # Arguments
/// * `env` - Environment variable map.
/// * `key` - Variable name to query.
///
/// # Returns
/// Non-empty trimmed `&str` value when present.
fn env_lookup<'a>(env: &'a BTreeMap<String, String>, key: &str) -> Option<&'a str> {
    if let Some(exact) = env.get(key)
        && !exact.trim().is_empty()
    {
        return Some(exact.trim());
    }
    env.iter()
        .find(|(k, v)| k.eq_ignore_ascii_case(key) && !v.trim().is_empty())
        .map(|(_, v)| v.trim())
}

/// Probes `dirs` in order for `<stem>.exe` or `<stem>` across all `stems`.
///
/// # Arguments
/// * `dirs` - Ordered candidate binary directories.
/// * `stems` - Ordered tool filename stems without `.exe` (e.g. `&["wasm-ld", "wasm-ld-23"]`).
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// First existing executable [`PathBuf`] on `fs`, if any.
fn probe_stems_in_dirs(dirs: &[PathBuf], stems: &[&str], fs: &dyn FsPort) -> Option<PathBuf> {
    for dir in dirs {
        for &stem in stems {
            let with_exe = dir.join(format!("{stem}.exe"));
            if fs.exists(&with_exe) {
                return Some(with_exe);
            }
            let plain = dir.join(stem);
            if fs.exists(&plain) {
                return Some(plain);
            }
        }
    }
    None
}

/// Pushes `dir` into `out` if `dir` is not already present.
///
/// # Arguments
/// * `out` - Destination directory accumulator.
/// * `dir` - Candidate directory path.
fn push_unique_dir(out: &mut Vec<PathBuf>, dir: PathBuf) {
    if !out.contains(&dir) {
        out.push(dir);
    }
}

/// Discovers the Rust toolchain sysroot via `OLANG_RUSTC_SYSROOT` or `rustc --print sysroot`.
///
/// # Arguments
/// * `env` - Environment variable map (`OLANG_RUSTC_SYSROOT`, `RUSTC`, `PATH`, `HOME`).
/// * `fs` - [`FsPort`] implementation.
/// * `runner` - [`ProcessPort`] used to invoke `rustc --print sysroot`.
///
/// # Returns
/// Existing Rust sysroot directory [`PathBuf`], if available.
#[must_use]
pub fn discover_rustc_sysroot(
    env: &BTreeMap<String, String>,
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
) -> Option<PathBuf> {
    if let Some(explicit) = env_lookup(env, "OLANG_RUSTC_SYSROOT") {
        let path = PathBuf::from(explicit);
        if fs.exists(&path) {
            return Some(path);
        }
    }
    let rustc_bin = resolve_rustc_binary(env, fs)?;
    let spec = CommandSpec {
        binary: rustc_bin,
        args: vec![OsString::from("--print"), OsString::from("sysroot")],
        working_dir: None,
        env: env.clone(),
        timeout: TimeoutMillis::TEN_SECONDS,
    };
    let out = runner.run_command(&spec).ok()?;
    if !out.exit_code.is_success() {
        return None;
    }
    let stdout = out.stdout_utf8().unwrap_or_default();
    let trimmed = stdout.trim();
    if trimmed.is_empty() {
        return None;
    }
    let sysroot = PathBuf::from(trimmed);
    fs.exists(&sysroot).then_some(sysroot)
}

/// Locates a `rustc` executable from `RUSTC`, `PATH`, or `$HOME/.cargo/bin`.
///
/// # Arguments
/// * `env` - Environment variable map.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Resolved `rustc` binary path, if present on `fs`.
fn resolve_rustc_binary(env: &BTreeMap<String, String>, fs: &dyn FsPort) -> Option<PathBuf> {
    if let Some(rustc_env) = env_lookup(env, "RUSTC") {
        let candidate = PathBuf::from(rustc_env);
        if fs.exists(&candidate) {
            return Some(candidate);
        }
    }
    let mut dirs = env_lookup(env, "PATH").map_or_default(split_env_path_list);
    if let Some(home) = env_lookup(env, "HOME").or_else(|| env_lookup(env, "USERPROFILE")) {
        push_unique_dir(&mut dirs, PathBuf::from(home).join(".cargo").join("bin"));
    }
    probe_stems_in_dirs(&dirs, &["rustc"], fs)
}

/// Collects existing `<sysroot>/lib/rustlib/<host>/bin` directories across known host triples.
///
/// # Arguments
/// * `sysroot` - Optional discovered Rust sysroot path.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Existing `rustlib/<host>/bin` directories.
fn collect_rustlib_host_bin_dirs(sysroot: Option<&Path>, fs: &dyn FsPort) -> Vec<PathBuf> {
    let Some(root) = sysroot else {
        return Vec::new();
    };
    let rustlib = root.join("lib").join("rustlib");
    let mut out = Vec::new();
    for host in KNOWN_RUSTLIB_HOSTS {
        let bin_dir = rustlib.join(host).join("bin");
        if fs.exists(&bin_dir) {
            out.push(bin_dir);
        }
    }
    out
}

/// Appends `MLIR_SYS_230_PREFIX/bin` (from runtime `env` and compile-time `option_env!`) onto `dirs`.
///
/// # Arguments
/// * `dirs` - Mutable directory accumulator.
/// * `searched` - Mutable diagnostic label list.
/// * `env` - Environment variable map.
fn append_mlir_prefix_bin_dirs(
    dirs: &mut Vec<PathBuf>,
    searched: &mut Vec<String>,
    env: &BTreeMap<String, String>,
) {
    if let Some(rt_prefix) = env_lookup(env, "MLIR_SYS_230_PREFIX") {
        let bin = PathBuf::from(rt_prefix).join("bin");
        searched.push(format!("MLIR_SYS_230_PREFIX={}", bin.display()));
        push_unique_dir(dirs, bin);
    }
    let ct_prefix = option_env!("MLIR_SYS_230_PREFIX").unwrap_or("/usr/lib/llvm-23");
    push_unique_dir(dirs, Path::new(ct_prefix).join("bin"));
}

/// Resolves the LLVM `wasm-ld` binary path (`NativeLinkerFlavor::WasmLd`).
///
/// # Arguments
/// * `req` - [`WasmDiscoveryRequest`].
/// * `rust_host_bins` - Discovered `<rust_sysroot>/lib/rustlib/<host>/bin` directories.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Validated `wasm-ld` executable [`PathBuf`].
///
/// # Errors
/// Returns [`OlangError::WasmToolchainDiscovery`] if `wasm-ld` cannot be found in any probed location.
pub fn resolve_wasm_ld(
    req: &WasmDiscoveryRequest<'_>,
    rust_host_bins: &[PathBuf],
    fs: &dyn FsPort,
) -> OlangResult<PathBuf> {
    let mut searched = Vec::new();
    if let Some(explicit) = env_lookup(req.env, "OLANG_WASM_LD") {
        let p = PathBuf::from(explicit);
        searched.push(format!("OLANG_WASM_LD={}", p.display()));
        if fs.exists(&p) {
            return Ok(p);
        }
    }
    let mut dirs = Vec::new();
    if let Some(exe_dir) = req.exe_hint.and_then(Path::parent) {
        searched.push(format!("exe_dir={}", exe_dir.display()));
        push_unique_dir(&mut dirs, exe_dir.to_path_buf());
    }
    append_mlir_prefix_bin_dirs(&mut dirs, &mut searched, req.env);
    for std_bin in [
        "/opt/homebrew/opt/lld@23/bin",
        "/opt/homebrew/opt/llvm@23/bin",
        "/usr/lib/llvm-23/bin",
    ] {
        push_unique_dir(&mut dirs, PathBuf::from(std_bin));
    }
    if let Some(wasi_sdk) = env_lookup(req.env, "WASI_SDK_PATH") {
        let bin = PathBuf::from(wasi_sdk).join("bin");
        searched.push(format!("WASI_SDK_PATH={}", bin.display()));
        push_unique_dir(&mut dirs, bin);
    }
    if let Some(path_raw) = env_lookup(req.env, "PATH") {
        searched.push(String::from("PATH"));
        for d in split_env_path_list(path_raw) {
            push_unique_dir(&mut dirs, d);
        }
    }
    if let Some(found) = probe_stems_in_dirs(&dirs, &["wasm-ld", "wasm-ld-23"], fs) {
        return Ok(found);
    }
    let gcc_ld_dirs: Vec<PathBuf> = rust_host_bins.iter().map(|b| b.join("gcc-ld")).collect();
    if !gcc_ld_dirs.is_empty() {
        searched.push(String::from("rustc_sysroot/gcc-ld"));
        if let Some(found) = probe_stems_in_dirs(&gcc_ld_dirs, &["wasm-ld"], fs) {
            return Ok(found);
        }
    }
    Err(OlangError::WasmToolchainDiscovery {
        component: "wasm-ld",
        target_triple: req.target_triple.as_str().to_owned(),
        searched_locations: searched.join("; "),
        reason: String::from(
            "LLVM wasm-ld not found; install lld 23, set OLANG_WASM_LD, or install a Rust wasm32 target",
        ),
    })
}

/// Resolves `wasm-component-ld` (`NativeLinkerFlavor::WasmComponentLd`), failing on `wasm32-wasip2` if absent.
///
/// # Arguments
/// * `req` - [`WasmDiscoveryRequest`].
/// * `rust_host_bins` - Discovered `<rust_sysroot>/lib/rustlib/<host>/bin` directories.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// `Ok(Some(path))` when found, or `Ok(None)` on non-`wasip2` targets when absent.
///
/// # Errors
/// Returns [`OlangError::WasmToolchainDiscovery`] if `req.target_triple` is `WasiPreview2` and `wasm-component-ld` is missing.
pub fn resolve_wasm_component_ld(
    req: &WasmDiscoveryRequest<'_>,
    rust_host_bins: &[PathBuf],
    fs: &dyn FsPort,
) -> OlangResult<Option<PathBuf>> {
    let mut searched = Vec::new();
    if let Some(explicit) = env_lookup(req.env, "OLANG_WASM_COMPONENT_LD") {
        let p = PathBuf::from(explicit);
        searched.push(format!("OLANG_WASM_COMPONENT_LD={}", p.display()));
        if fs.exists(&p) {
            return Ok(Some(p));
        }
    }
    let mut dirs = Vec::new();
    if let Some(exe_dir) = req.exe_hint.and_then(Path::parent) {
        searched.push(format!("exe_dir={}", exe_dir.display()));
        push_unique_dir(&mut dirs, exe_dir.to_path_buf());
    }
    append_mlir_prefix_bin_dirs(&mut dirs, &mut searched, req.env);
    if let Some(wasi_sdk) = env_lookup(req.env, "WASI_SDK_PATH") {
        push_unique_dir(&mut dirs, PathBuf::from(wasi_sdk).join("bin"));
    }
    if let Some(path_raw) = env_lookup(req.env, "PATH") {
        searched.push(String::from("PATH"));
        for d in split_env_path_list(path_raw) {
            push_unique_dir(&mut dirs, d);
        }
    }
    for b in rust_host_bins {
        searched.push(format!("rustlib_bin={}", b.display()));
        push_unique_dir(&mut dirs, b.clone());
    }
    if let Some(found) = probe_stems_in_dirs(&dirs, &["wasm-component-ld"], fs) {
        return Ok(Some(found));
    }
    if req.target_triple.abi_env() == TargetAbiEnv::WasiPreview2 {
        return Err(OlangError::WasmToolchainDiscovery {
            component: "wasm-component-ld",
            target_triple: req.target_triple.as_str().to_owned(),
            searched_locations: searched.join("; "),
            reason: String::from(
                "wasm32-wasip2 Component Model linking requires wasm-component-ld (install wasm-component-ld or `rustup target add wasm32-wasip2`)",
            ),
        });
    }
    Ok(None)
}

/// Resolves LLVM `llvm-ar` (`StaticArchiverFlavor::LlvmAr`) so `WebAssembly` and `ThinLTO` archives never invoke BSD `ar`.
///
/// # Arguments
/// * `req` - [`WasmDiscoveryRequest`].
/// * `rust_host_bins` - Discovered `<rust_sysroot>/lib/rustlib/<host>/bin` directories.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Validated `llvm-ar` executable [`PathBuf`].
///
/// # Errors
/// Returns [`OlangError::WasmToolchainDiscovery`] if `llvm-ar` is missing from all probed locations.
pub fn resolve_llvm_ar(
    req: &WasmDiscoveryRequest<'_>,
    rust_host_bins: &[PathBuf],
    fs: &dyn FsPort,
) -> OlangResult<PathBuf> {
    let mut searched = Vec::new();
    let mut dirs = Vec::new();
    append_mlir_prefix_bin_dirs(&mut dirs, &mut searched, req.env);
    if let Some(exe_dir) = req.exe_hint.and_then(Path::parent) {
        searched.push(format!("exe_dir={}", exe_dir.display()));
        push_unique_dir(&mut dirs, exe_dir.to_path_buf());
    }
    if let Some(wasi_sdk) = env_lookup(req.env, "WASI_SDK_PATH") {
        let bin = PathBuf::from(wasi_sdk).join("bin");
        searched.push(format!("WASI_SDK_PATH={}", bin.display()));
        push_unique_dir(&mut dirs, bin);
    }
    for std_bin in ["/opt/homebrew/opt/llvm@23/bin", "/usr/lib/llvm-23/bin"] {
        push_unique_dir(&mut dirs, PathBuf::from(std_bin));
    }
    if let Some(path_raw) = env_lookup(req.env, "PATH") {
        searched.push(String::from("PATH"));
        for d in split_env_path_list(path_raw) {
            push_unique_dir(&mut dirs, d);
        }
    }
    for b in rust_host_bins {
        searched.push(format!("rustlib_bin={}", b.display()));
        push_unique_dir(&mut dirs, b.clone());
    }
    probe_stems_in_dirs(&dirs, &["llvm-ar", "llvm-ar-23"], fs).ok_or_else(|| {
        OlangError::WasmToolchainDiscovery {
            component: "llvm-ar",
            target_triple: req.target_triple.as_str().to_owned(),
            searched_locations: searched.join("; "),
            reason: String::from(
                "llvm-ar not found; WebAssembly and LLVM ThinLTO stdlib archives require llvm-ar rather than system ar",
            ),
        }
    })
}

/// Discovers `wasi-sysroot`, `crt1-command.o`, `crt1-reactor.o`, and `libc.a` for WASI targets.
///
/// # Arguments
/// * `req` - [`WasmDiscoveryRequest`].
/// * `rust_sysroot` - Optional Rust sysroot path.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Populated [`WasiCrtArtifacts`].
///
/// # Errors
/// Returns [`OlangError::WasmToolchainDiscovery`] if an explicit `--wasi-sysroot` override directory does not exist.
pub fn discover_wasi_crt_and_sysroot(
    req: &WasmDiscoveryRequest<'_>,
    rust_sysroot: Option<&Path>,
    fs: &dyn FsPort,
) -> OlangResult<WasiCrtArtifacts> {
    let wasi_sysroot_dir = resolve_wasi_sysroot_dir(req, fs)?;
    if req.target_triple.abi_env() == TargetAbiEnv::WasmFreestanding {
        return Ok(WasiCrtArtifacts {
            wasi_sysroot_dir,
            crt1_command_obj: None,
            crt1_reactor_obj: None,
            libc_archive: None,
        });
    }

    let triple_str = req.target_triple.as_str();
    let mut lib_dirs = Vec::new();
    if let Some(exe_parent) = req.exe_hint.and_then(Path::parent).and_then(Path::parent) {
        push_unique_dir(&mut lib_dirs, exe_parent.join("lib").join(triple_str));
    }
    if let Some(sdk_root) = req.repo_or_sdk_root {
        push_unique_dir(&mut lib_dirs, sdk_root.join("lib").join(triple_str));
    }
    if let Some(sr) = &wasi_sysroot_dir {
        push_unique_dir(&mut lib_dirs, sr.join("lib").join(triple_str));
        if triple_str == "wasm32-wasi" {
            push_unique_dir(&mut lib_dirs, sr.join("lib").join("wasm32-wasip1"));
        }
    }
    if let Some(rs) = rust_sysroot {
        push_unique_dir(
            &mut lib_dirs,
            rs.join("lib")
                .join("rustlib")
                .join(triple_str)
                .join("lib")
                .join("self-contained"),
        );
    }

    let find_artifact = |fname: &str| -> Option<PathBuf> {
        lib_dirs
            .iter()
            .map(|d| d.join(fname))
            .find(|p| fs.exists(p))
    };

    Ok(WasiCrtArtifacts {
        wasi_sysroot_dir,
        crt1_command_obj: find_artifact("crt1-command.o"),
        crt1_reactor_obj: find_artifact("crt1-reactor.o"),
        libc_archive: find_artifact("libc.a"),
    })
}

/// Resolves the optional `wasi-sysroot` directory from CLI `--wasi-sysroot`, env vars, or SDK paths.
///
/// # Arguments
/// * `req` - [`WasmDiscoveryRequest`].
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// `Ok(Some(sysroot_dir))` when found on `fs`, or `Ok(None)` when absent and not explicitly overridden.
///
/// # Errors
/// Returns [`OlangError::WasmToolchainDiscovery`] if `req.wasi_sysroot_override` is set but missing on `fs`.
fn resolve_wasi_sysroot_dir(
    req: &WasmDiscoveryRequest<'_>,
    fs: &dyn FsPort,
) -> OlangResult<Option<PathBuf>> {
    if let Some(explicit) = req.wasi_sysroot_override {
        if fs.exists(explicit) {
            return Ok(Some(explicit.to_path_buf()));
        }
        return Err(OlangError::WasmToolchainDiscovery {
            component: "wasi-sysroot",
            target_triple: req.target_triple.as_str().to_owned(),
            searched_locations: format!("--wasi-sysroot={}", explicit.display()),
            reason: format!(
                "explicit --wasi-sysroot directory '{}' does not exist",
                explicit.display()
            ),
        });
    }
    let mut candidates = Vec::new();
    if let Some(ws) = env_lookup(req.env, "WASI_SYSROOT") {
        candidates.push(PathBuf::from(ws));
    }
    if let Some(sdk) = env_lookup(req.env, "WASI_SDK_PATH") {
        candidates.push(PathBuf::from(sdk).join("share").join("wasi-sysroot"));
    }
    if let Some(exe_parent) = req.exe_hint.and_then(Path::parent).and_then(Path::parent) {
        candidates.push(exe_parent.join("share").join("olang").join("wasi-sysroot"));
    }
    if let Some(root) = req.repo_or_sdk_root {
        candidates.push(root.join("share").join("olang").join("wasi-sysroot"));
    }
    candidates.push(PathBuf::from("/opt/wasi-sdk/share/wasi-sysroot"));
    Ok(candidates.into_iter().find(|p| fs.exists(p)))
}

/// Discovered `(CCompilerFlavor, PathBuf)` pair for cross-compiling `.c` FFI stubs to `WebAssembly`.
pub type WasmCCompilerPair = (CCompilerFlavor, PathBuf);

/// Optional `WebAssembly` C compiler pair and optional `<clang_resource_dir>/include` header directory.
pub type ResolvedWasmCCompiler = (Option<WasmCCompilerPair>, Option<PathBuf>);

/// Resolves LLVM `clang` (`WasiClang` vs `FreestandingWasmClang`) and optional builtin `include/`.
///
/// # Arguments
/// * `req` - [`WasmDiscoveryRequest`].
/// * `wasi_sysroot` - Optional discovered `wasi-sysroot` directory.
/// * `fs` - [`FsPort`] implementation.
/// * `runner` - [`ProcessPort`] queried for `clang --print-resource-dir` when needed.
///
/// # Returns
/// [`ResolvedWasmCCompiler`] pair `(optional_c_compiler, optional_clang_resource_include_dir)`.
///
/// # Errors
/// Returns [`OlangError::WasmToolchainDiscovery`] if `req.c_stub_req == RequiresCCompiler` and `clang` is missing.
pub fn resolve_wasm_c_compiler(
    req: &WasmDiscoveryRequest<'_>,
    wasi_sysroot: Option<&Path>,
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
) -> OlangResult<ResolvedWasmCCompiler> {
    let mut searched = Vec::new();
    let mut dirs = Vec::new();
    if let Some(wasi_sdk) = env_lookup(req.env, "WASI_SDK_PATH") {
        let bin = PathBuf::from(wasi_sdk).join("bin");
        searched.push(format!("WASI_SDK_PATH={}", bin.display()));
        push_unique_dir(&mut dirs, bin);
    }
    append_mlir_prefix_bin_dirs(&mut dirs, &mut searched, req.env);
    for std_bin in ["/opt/homebrew/opt/llvm@23/bin", "/usr/lib/llvm-23/bin"] {
        push_unique_dir(&mut dirs, PathBuf::from(std_bin));
    }
    if let Some(exe_dir) = req.exe_hint.and_then(Path::parent) {
        push_unique_dir(&mut dirs, exe_dir.to_path_buf());
    }
    if let Some(path_raw) = env_lookup(req.env, "PATH") {
        searched.push(String::from("PATH"));
        for d in split_env_path_list(path_raw) {
            push_unique_dir(&mut dirs, d);
        }
    }

    let Some(clang_bin) = probe_stems_in_dirs(&dirs, &["clang-23", "clang"], fs) else {
        if req.c_stub_req == CStubRequirement::RequiresCCompiler {
            return Err(OlangError::WasmToolchainDiscovery {
                component: "clang",
                target_triple: req.target_triple.as_str().to_owned(),
                searched_locations: searched.join("; "),
                reason: String::from(
                    "compiling .c FFI stubs for WebAssembly requires LLVM clang or wasi-sdk (set WASI_SDK_PATH or MLIR_SYS_230_PREFIX)",
                ),
            });
        }
        return Ok((None, None));
    };

    let has_wasi_headers = req.target_triple.abi_env() != TargetAbiEnv::WasmFreestanding
        && wasi_sysroot.is_some_and(|sr| fs.exists(&sr.join("include")));
    if has_wasi_headers {
        return Ok((Some((CCompilerFlavor::WasiClang, clang_bin)), None));
    }

    let resource_inc = if req.c_stub_req == CStubRequirement::RequiresCCompiler {
        discover_clang_resource_include(&clang_bin, req.env, fs, runner)
    } else {
        None
    };
    Ok((
        Some((CCompilerFlavor::FreestandingWasmClang, clang_bin)),
        resource_inc,
    ))
}

/// Resolves `clang`'s builtin `<resource_dir>/include` directory providing `<stdint.h>` and `<stddef.h>`.
///
/// # Arguments
/// * `clang_bin` - Discovered `clang` binary path.
/// * `env` - Environment variable map.
/// * `fs` - [`FsPort`] implementation.
/// * `runner` - [`ProcessPort`] fallback for `clang --print-resource-dir`.
///
/// # Returns
/// Existing builtin `include/` directory [`PathBuf`], if found.
fn discover_clang_resource_include(
    clang_bin: &Path,
    env: &BTreeMap<String, String>,
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
) -> Option<PathBuf> {
    if let Some(prefix) = clang_bin.parent().and_then(Path::parent) {
        let fast_inc = prefix.join("lib").join("clang").join("23").join("include");
        if fs.exists(&fast_inc) {
            return Some(fast_inc);
        }
    }
    let spec = CommandSpec {
        binary: clang_bin.to_path_buf(),
        args: vec![OsString::from("--print-resource-dir")],
        working_dir: None,
        env: env.clone(),
        timeout: TimeoutMillis::TEN_SECONDS,
    };
    let out = runner.run_command(&spec).ok()?;
    if !out.exit_code.is_success() {
        return None;
    }
    let stdout = out.stdout_utf8().unwrap_or_default();
    let trimmed = stdout.trim();
    if trimmed.is_empty() {
        return None;
    }
    let inc = PathBuf::from(trimmed).join("include");
    fs.exists(&inc).then_some(inc)
}

/// Discovers optional `Binaryen` `wasm-opt`, `WABT` `wasm2wat`, and `wasm-tools` binaries.
///
/// # Arguments
/// * `req` - [`WasmDiscoveryRequest`].
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Triple `(wasm_opt_bin, wasm2wat_bin, wasm_tools_bin)`.
#[must_use]
pub fn discover_binaryen_and_wat_tools(
    req: &WasmDiscoveryRequest<'_>,
    fs: &dyn FsPort,
) -> (Option<PathBuf>, Option<PathBuf>, Option<PathBuf>) {
    let mut opt_dirs = Vec::new();
    if let Some(bin_root) = env_lookup(req.env, "BINARYEN_ROOT") {
        push_unique_dir(&mut opt_dirs, PathBuf::from(bin_root).join("bin"));
    }
    let mut common_dirs = Vec::new();
    if let Some(exe_dir) = req.exe_hint.and_then(Path::parent) {
        push_unique_dir(&mut opt_dirs, exe_dir.to_path_buf());
        push_unique_dir(&mut common_dirs, exe_dir.to_path_buf());
    }
    if let Some(path_raw) = env_lookup(req.env, "PATH") {
        for d in split_env_path_list(path_raw) {
            push_unique_dir(&mut opt_dirs, d.clone());
            push_unique_dir(&mut common_dirs, d);
        }
    }
    push_unique_dir(&mut opt_dirs, PathBuf::from("/opt/homebrew/bin"));
    push_unique_dir(&mut common_dirs, PathBuf::from("/opt/homebrew/bin"));

    let wasm_opt = probe_stems_in_dirs(&opt_dirs, &["wasm-opt"], fs);
    let wasm2wat = probe_stems_in_dirs(&common_dirs, &["wasm2wat"], fs);
    let wasm_tools = probe_stems_in_dirs(&common_dirs, &["wasm-tools"], fs);
    (wasm_opt, wasm2wat, wasm_tools)
}

/// Probes optional WASI Preview 2 `wasi_snapshot_preview1.{command,reactor}.wasm` adapter modules.
///
/// # Arguments
/// * `req` - [`WasmDiscoveryRequest`].
/// * `wasi_sysroot` - Optional discovered `wasi-sysroot` directory.
/// * `rust_sysroot` - Optional discovered Rust sysroot directory.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Path to the matching WASI Preview 2 adapter `.wasm` module when staged on `fs`.
fn discover_wasip2_adapter(
    req: &WasmDiscoveryRequest<'_>,
    wasi_sysroot: Option<&Path>,
    rust_sysroot: Option<&Path>,
    fs: &dyn FsPort,
) -> Option<PathBuf> {
    if req.target_triple.abi_env() != TargetAbiEnv::WasiPreview2 {
        return None;
    }
    let fname = match req.exec_model {
        WasmExecModel::Command => "wasi_snapshot_preview1.command.wasm",
        WasmExecModel::Reactor => "wasi_snapshot_preview1.reactor.wasm",
    };
    let mut dirs = Vec::new();
    if let Some(exe_dir) = req.exe_hint.and_then(Path::parent) {
        push_unique_dir(&mut dirs, exe_dir.to_path_buf());
        if let Some(exe_parent) = exe_dir.parent() {
            push_unique_dir(&mut dirs, exe_parent.join("lib").join("wasm32-wasip2"));
        }
    }
    if let Some(root) = req.repo_or_sdk_root {
        push_unique_dir(&mut dirs, root.join("lib").join("wasm32-wasip2"));
    }
    if let Some(sr) = wasi_sysroot {
        push_unique_dir(&mut dirs, sr.join("lib").join("wasm32-wasip2"));
    }
    if let Some(rs) = rust_sysroot {
        push_unique_dir(
            &mut dirs,
            rs.join("lib")
                .join("rustlib")
                .join("wasm32-wasip2")
                .join("lib"),
        );
    }
    dirs.into_iter()
        .map(|d| d.join(fname))
        .find(|p| fs.exists(p))
}

/// Discovers and validates the complete `WebAssembly` linker, archiver, WASI CRT, `clang`, and `Binaryen` toolchain.
///
/// # Arguments
/// * `req` - [`WasmDiscoveryRequest`] specifying target triple, exec model, C stub requirement, and env map.
/// * `fs` - [`FsPort`] implementation.
/// * `runner` - [`ProcessPort`] implementation.
///
/// # Returns
/// Fully populated [`ResolvedWasmToolchain`].
///
/// # Errors
/// Returns [`OlangError::WasmToolchainDiscovery`] if `wasm-ld`, `llvm-ar`, `wasm-component-ld` (on `wasip2`),
/// an explicit `--wasi-sysroot`, or a required `clang` binary is missing.
pub fn resolve_wasm_toolchain(
    req: &WasmDiscoveryRequest<'_>,
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
) -> OlangResult<ResolvedWasmToolchain> {
    let rust_sysroot = discover_rustc_sysroot(req.env, fs, runner);
    let rust_host_bins = collect_rustlib_host_bin_dirs(rust_sysroot.as_deref(), fs);

    let wasm_ld_bin = resolve_wasm_ld(req, &rust_host_bins, fs)?;
    let wasm_component_ld_bin = resolve_wasm_component_ld(req, &rust_host_bins, fs)?;
    let llvm_ar_bin = resolve_llvm_ar(req, &rust_host_bins, fs)?;
    let wasi_crt = discover_wasi_crt_and_sysroot(req, rust_sysroot.as_deref(), fs)?;
    let (c_compiler, clang_resource_include_dir) =
        resolve_wasm_c_compiler(req, wasi_crt.wasi_sysroot_dir.as_deref(), fs, runner)?;
    let (wasm_opt_bin, wasm2wat_bin, wasm_tools_bin) = discover_binaryen_and_wat_tools(req, fs);
    let wasi_adapter_wasm = discover_wasip2_adapter(
        req,
        wasi_crt.wasi_sysroot_dir.as_deref(),
        rust_sysroot.as_deref(),
        fs,
    );

    let linker = wasm_component_ld_bin
        .as_ref()
        .filter(|_| req.target_triple.abi_env() == TargetAbiEnv::WasiPreview2)
        .map_or_else(
            || (NativeLinkerFlavor::WasmLd, wasm_ld_bin.clone()),
            |comp_ld| (NativeLinkerFlavor::WasmComponentLd, comp_ld.clone()),
        );

    Ok(ResolvedWasmToolchain {
        wasm_ld_bin,
        wasm_component_ld_bin,
        linker,
        archiver: (StaticArchiverFlavor::LlvmAr, llvm_ar_bin),
        c_compiler,
        clang_resource_include_dir,
        wasi_crt,
        wasm_opt_bin,
        wasm2wat_bin,
        wasm_tools_bin,
        wasi_adapter_wasm,
    })
}
