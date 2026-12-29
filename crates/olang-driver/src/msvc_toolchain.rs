// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Port-abstracted Windows MSVC (`vswhere.exe` / Windows SDK) and LLVM 23 COFF toolchain discovery.
//!
//! Unconditionally compiled on all host operating systems so discovery, version sorting, fallback
//! selection, and actionable [`OlangError::MsvcToolchainDiscovery`] diagnostics are verified
//! deterministically via `InMemoryFs` and `RecordedProcessRunner`.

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
    compiler::{
        CCompilerFlavor, NativeLinkerFlavor, StaticArchiverFlavor, TargetArchFamily, TargetTriple,
    },
    modes::TimeoutMillis,
};

use crate::cli::LinkerOverride;

/// Target COFF architecture selector mapping [`TargetArchFamily`] to MSVC/SDK directory tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MsvcTargetArch {
    /// 64-bit x86 (`x64`, `x86_64`).
    X64,
    /// 64-bit ARM (`arm64`, `aarch64`).
    Arm64,
}

impl MsvcTargetArch {
    /// Resolves [`MsvcTargetArch`] from a [`TargetTriple`].
    ///
    /// # Arguments
    /// * `triple` - Target [`TargetTriple`].
    ///
    /// # Returns
    /// Corresponding [`MsvcTargetArch`].
    ///
    /// # Errors
    /// Returns [`OlangError::MsvcToolchainDiscovery`] if `triple` is neither `x86_64` nor `aarch64`.
    pub fn from_triple(triple: &TargetTriple) -> OlangResult<Self> {
        match triple.arch_family() {
            TargetArchFamily::X86_64 => Ok(Self::X64),
            TargetArchFamily::Aarch64 => Ok(Self::Arm64),
            TargetArchFamily::Riscv64
            | TargetArchFamily::Wasm32
            | TargetArchFamily::Wasm64
            | TargetArchFamily::Other => Err(OlangError::MsvcToolchainDiscovery {
                component: "MSVC target architecture",
                searched_locations: triple.as_str().to_owned(),
                reason: format!(
                    "Windows MSVC COFF linking supports x86_64 and aarch64, got '{}'",
                    triple.as_str()
                ),
            }),
        }
    }

    /// Returns the MSVC/Windows SDK subdirectory token (`"x64"` or `"arm64"`).
    ///
    /// # Returns
    /// Static MSVC subdirectory token.
    #[must_use]
    pub const fn sdk_subdir(self) -> &'static str {
        match self {
            Self::X64 => "x64",
            Self::Arm64 => "arm64",
        }
    }

    /// Returns the LLVM compiler-rt profile library architecture suffix (`"x86_64"` or `"aarch64"`).
    ///
    /// # Returns
    /// Static LLVM profile runtime architecture token.
    #[must_use]
    pub const fn clang_rt_arch(self) -> &'static str {
        match self {
            Self::X64 => "x86_64",
            Self::Arm64 => "aarch64",
        }
    }

    /// Returns the Visual Studio Installer C++ toolset component ID (`-requires`) for `self`.
    ///
    /// # Returns
    /// `"Microsoft.VisualStudio.Component.VC.Tools.x86.x64"` on `X64`, or
    /// `"Microsoft.VisualStudio.Component.VC.Tools.ARM64"` on `Arm64`.
    #[must_use]
    pub const fn vswhere_component_id(self) -> &'static str {
        match self {
            Self::X64 => "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
            Self::Arm64 => "Microsoft.VisualStudio.Component.VC.Tools.ARM64",
        }
    }
}

/// Discovered Visual Studio C++ toolset paths (`cl.exe`, `link.exe`, `lib.exe`, `lib\<arch>`, `include`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisualStudioToolset {
    /// Optional `cl.exe` compiler binary.
    pub cl_exe: Option<PathBuf>,
    /// Optional Microsoft `link.exe` linker binary.
    pub link_exe: Option<PathBuf>,
    /// Optional Microsoft `lib.exe` static archiver binary.
    pub lib_exe: Option<PathBuf>,
    /// MSVC library directories containing `msvcrt.lib`, `libcmt.lib`, `vcruntime.lib`, and `oldnames.lib`.
    pub lib_dirs: Vec<PathBuf>,
    /// MSVC header directories (`VC\Tools\MSVC\<ver>\include`).
    pub include_dirs: Vec<PathBuf>,
}

/// Discovered Windows 10/11 SDK & Universal CRT library and header directories.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindowsSdkPaths {
    /// Selected 4-part SDK version string (e.g. `"10.0.26100.0"`).
    pub sdk_version: String,
    /// Ordered library directories (`ucrt\<arch>` and `um\<arch>`).
    pub lib_dirs: Vec<PathBuf>,
    /// Ordered SDK header directories (`ucrt`, `shared`, `um`).
    pub include_dirs: Vec<PathBuf>,
}

/// Discovered LLVM 23 COFF companion tools (`lld-link.exe`, `llvm-lib.exe`, `clang-cl.exe`, `llvm-profdata.exe`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LlvmCoffTools {
    /// Optional `lld-link.exe` / `lld-link` path.
    pub lld_link_exe: Option<PathBuf>,
    /// Optional `llvm-lib.exe` / `llvm-lib` path.
    pub llvm_lib_exe: Option<PathBuf>,
    /// Optional `clang-cl.exe` / `clang-cl` path.
    pub clang_cl_exe: Option<PathBuf>,
    /// Optional `llvm-profdata.exe` / `llvm-profdata` path.
    pub llvm_profdata_exe: Option<PathBuf>,
    /// Optional `clang_rt.profile-<arch>.lib` static PGO runtime archive path.
    pub profile_rt_lib: Option<PathBuf>,
}

/// Input parameters controlling [`resolve_msvc_toolchain`].
pub struct MsvcDiscoveryRequest<'a> {
    /// Target Windows MSVC triple (`x86_64-pc-windows-msvc` or `aarch64-pc-windows-msvc`).
    pub target_triple: &'a TargetTriple,
    /// Optional path to the running `olang.exe` binary.
    pub exe_hint: Option<&'a Path>,
    /// Requested LTO mode (`ThinLto`/`FullLto` require `lld-link.exe` and `llvm-lib.exe`).
    pub lto_mode: LtoMode,
    /// Explicit CLI `-fuse-ld=` linker selection override.
    pub linker_override: LinkerOverride,
    /// Environment variable snapshot (`VCToolsInstallDir`, `WindowsSdkDir`, `LIB`, `INCLUDE`, `PATH`, etc.).
    pub env: &'a BTreeMap<String, String>,
}

/// Fully resolved Windows MSVC + LLVM 23 COFF toolchain ready for compilation, archiving, and linking.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedMsvcToolchain {
    /// Selected C compiler flavor and executable path (`clang-cl.exe` or `cl.exe`).
    pub c_compiler: (CCompilerFlavor, PathBuf),
    /// Selected static library archiver flavor and executable path (`llvm-lib.exe` or `lib.exe`).
    pub archiver: (StaticArchiverFlavor, PathBuf),
    /// Selected COFF native linker flavor and executable path (`lld-link.exe` or `link.exe`).
    pub linker: (NativeLinkerFlavor, PathBuf),
    /// Ordered `/LIBPATH:` directories covering MSVC CRT, UCRT, and Windows `um` import libraries.
    pub lib_dirs: Vec<PathBuf>,
    /// Ordered `/I` header directories covering MSVC STL/CRT and Windows SDK headers.
    pub include_dirs: Vec<PathBuf>,
    /// Optional `clang_rt.profile-<arch>.lib` path linked under `-fprofile-generate`.
    pub profile_rt_lib: Option<PathBuf>,
    /// Optional `llvm-profdata.exe` binary path.
    pub llvm_profdata_exe: Option<PathBuf>,
}

/// Splits a semicolon- or colon-delimited environment path list (`PATH`, `LIB`, `INCLUDE`) portably.
///
/// Treats `;` as the separator whenever `;` appears or a Windows drive-letter prefix (`C:\` / `C:/`)
/// is present, falling back to `:` on POSIX path lists without drive letters.
///
/// # Arguments
/// * `raw` - Raw environment variable value.
///
/// # Returns
/// Non-empty [`PathBuf`] entries in original order.
#[must_use]
pub fn split_env_path_list(raw: &str) -> Vec<PathBuf> {
    let has_win_drive = raw.as_bytes().first().is_some_and(u8::is_ascii_alphabetic)
        && raw.as_bytes().get(1) == Some(&b':');
    let sep = if raw.contains(';') || has_win_drive {
        ';'
    } else {
        ':'
    };
    raw.split(sep)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .collect()
}

/// Looks up an environment variable key case-insensitively in `env`.
///
/// # Arguments
/// * `env` - Environment variable map.
/// * `key` - Desired variable name (e.g. `"PATH"`, `"ProgramFiles(x86)"`).
///
/// # Returns
/// Borrowed value slice when present and non-empty.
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

/// Searches `dirs` for `<stem>.exe` or `<stem>`, returning the first existing file on `fs`.
///
/// # Arguments
/// * `dirs` - Ordered directory candidates.
/// * `stem` - Tool filename stem without `.exe` (e.g. `"lld-link"`).
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// First matching executable [`PathBuf`], if any.
fn probe_tool_in_dirs(dirs: &[PathBuf], stem: &str, fs: &dyn FsPort) -> Option<PathBuf> {
    let exe_name = format!("{stem}.exe");
    for dir in dirs {
        let with_exe = dir.join(&exe_name);
        if fs.exists(&with_exe) {
            return Some(with_exe);
        }
        let plain = dir.join(stem);
        if fs.exists(&plain) {
            return Some(plain);
        }
    }
    None
}

/// Discovers LLVM 23 COFF tools (`lld-link`, `llvm-lib`, `clang-cl`, `llvm-profdata`, `clang_rt.profile`).
///
/// # Arguments
/// * `arch` - Target [`MsvcTargetArch`].
/// * `exe_hint` - Optional running `olang.exe` path.
/// * `env` - Environment variable map.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Populated [`LlvmCoffTools`].
#[must_use]
pub fn discover_llvm_coff_tools(
    arch: MsvcTargetArch,
    exe_hint: Option<&Path>,
    env: &BTreeMap<String, String>,
    fs: &dyn FsPort,
) -> LlvmCoffTools {
    let mut bin_dirs = Vec::new();
    let mut prefix_roots = Vec::new();
    if let Some(prefix) = env_lookup(env, "MLIR_SYS_230_PREFIX") {
        let root = PathBuf::from(prefix);
        bin_dirs.push(root.join("bin"));
        prefix_roots.push(root);
    }
    if let Some(exe_dir) = exe_hint.and_then(Path::parent) {
        bin_dirs.push(exe_dir.to_path_buf());
        if let Some(parent) = exe_dir.parent() {
            prefix_roots.push(parent.to_path_buf());
        }
    }
    if let Some(path_var) = env_lookup(env, "PATH") {
        for dir in split_env_path_list(path_var) {
            if let Some(parent) = dir.parent() {
                prefix_roots.push(parent.to_path_buf());
            }
            bin_dirs.push(dir);
        }
    }

    let prof_lib_name = format!("clang_rt.profile-{}.lib", arch.clang_rt_arch());
    let profile_rt_lib = find_clang_profile_rt_lib(&prefix_roots, &prof_lib_name, fs);

    LlvmCoffTools {
        lld_link_exe: probe_tool_in_dirs(&bin_dirs, "lld-link", fs),
        llvm_lib_exe: probe_tool_in_dirs(&bin_dirs, "llvm-lib", fs),
        clang_cl_exe: probe_tool_in_dirs(&bin_dirs, "clang-cl", fs),
        llvm_profdata_exe: probe_tool_in_dirs(&bin_dirs, "llvm-profdata", fs),
        profile_rt_lib,
    }
}

/// Locates `clang_rt.profile-<arch>.lib` inside candidate LLVM prefix `lib` directories.
///
/// # Arguments
/// * `prefix_roots` - Candidate LLVM installation prefixes (e.g. `C:/llvm23/Library`).
/// * `prof_lib_name` - Target profile archive filename (`"clang_rt.profile-x86_64.lib"`).
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Matching [`PathBuf`] when found on `fs`.
fn find_clang_profile_rt_lib(
    prefix_roots: &[PathBuf],
    prof_lib_name: &str,
    fs: &dyn FsPort,
) -> Option<PathBuf> {
    for root in prefix_roots {
        let direct = root.join("lib").join("windows").join(prof_lib_name);
        if fs.exists(&direct) {
            return Some(direct);
        }
        let clang_dir = root.join("lib").join("clang");
        if let Some(found) = fs
            .list_files_recursive(&clang_dir)
            .unwrap_or_default()
            .into_iter()
            .find(|p| p.file_name().and_then(|n| n.to_str()) == Some(prof_lib_name))
        {
            return Some(found);
        }
    }
    None
}

/// Builds a [`VisualStudioToolset`] rooted at `<vc_tools_dir>` (`VC\Tools\MSVC\<ver>`).
///
/// # Arguments
/// * `vc_tools_dir` - Root `VC\Tools\MSVC\<version>` directory.
/// * `arch` - Target [`MsvcTargetArch`].
/// * `env` - Environment map (checked for `PROCESSOR_ARCHITECTURE`, `LIB`, `INCLUDE`, `PATH`).
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// `Some(VisualStudioToolset)` if `lib\<arch>` exists under `vc_tools_dir`.
fn build_toolset_from_vc_dir(
    vc_tools_dir: &Path,
    arch: MsvcTargetArch,
    env: &BTreeMap<String, String>,
    fs: &dyn FsPort,
) -> Option<VisualStudioToolset> {
    let lib_arch_dir = vc_tools_dir.join("lib").join(arch.sdk_subdir());
    if !fs.exists(&lib_arch_dir) {
        return None;
    }
    let host_folder = match env_lookup(env, "PROCESSOR_ARCHITECTURE") {
        Some(pa) if pa.eq_ignore_ascii_case("ARM64") => "Hostarm64",
        _ => "Hostx64",
    };
    let mut bin_candidates = vec![
        vc_tools_dir
            .join("bin")
            .join(host_folder)
            .join(arch.sdk_subdir()),
        vc_tools_dir
            .join("bin")
            .join("Hostx64")
            .join(arch.sdk_subdir()),
    ];
    if let Some(path_var) = env_lookup(env, "PATH") {
        bin_candidates.extend(split_env_path_list(path_var));
    }

    let mut lib_dirs = vec![lib_arch_dir];
    if let Some(lib_env) = env_lookup(env, "LIB") {
        for dir in split_env_path_list(lib_env) {
            if fs.exists(&dir) && !lib_dirs.contains(&dir) {
                lib_dirs.push(dir);
            }
        }
    }
    let mut include_dirs = Vec::new();
    let vc_inc = vc_tools_dir.join("include");
    if fs.exists(&vc_inc) {
        include_dirs.push(vc_inc);
    }
    if let Some(inc_env) = env_lookup(env, "INCLUDE") {
        for dir in split_env_path_list(inc_env) {
            if fs.exists(&dir) && !include_dirs.contains(&dir) {
                include_dirs.push(dir);
            }
        }
    }

    Some(VisualStudioToolset {
        cl_exe: probe_tool_in_dirs(&bin_candidates, "cl", fs),
        link_exe: probe_tool_in_dirs(&bin_candidates, "link", fs),
        lib_exe: probe_tool_in_dirs(&bin_candidates, "lib", fs),
        lib_dirs,
        include_dirs,
    })
}

/// Discovers the Visual Studio C++ toolset via `VCToolsInstallDir`/`LIB` env vars or `vswhere.exe`.
///
/// # Arguments
/// * `arch` - Target [`MsvcTargetArch`].
/// * `env` - Environment variable map.
/// * `fs` - [`FsPort`] implementation.
/// * `runner` - [`ProcessPort`] used to query `vswhere.exe` when env vars are inactive.
///
/// # Returns
/// Validated [`VisualStudioToolset`].
///
/// # Errors
/// Returns [`OlangError::MsvcToolchainDiscovery`] if neither environment variables nor `vswhere.exe` yields a valid toolset.
pub fn discover_vs_toolset(
    arch: MsvcTargetArch,
    env: &BTreeMap<String, String>,
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
) -> OlangResult<VisualStudioToolset> {
    let mut searched = Vec::new();
    if let Some(vc_raw) = env_lookup(env, "VCToolsInstallDir") {
        let trimmed = vc_raw.trim_end_matches(['\\', '/']);
        let vc_path = PathBuf::from(trimmed);
        searched.push(format!("VCToolsInstallDir={}", vc_path.display()));
        if let Some(ts) = build_toolset_from_vc_dir(&vc_path, arch, env, fs) {
            return Ok(ts);
        }
    }

    if let Some(lib_raw) = env_lookup(env, "LIB") {
        let existing_libs: Vec<PathBuf> = split_env_path_list(lib_raw)
            .into_iter()
            .filter(|d| fs.exists(d))
            .collect();
        searched.push(format!("LIB={lib_raw}"));
        if existing_libs
            .iter()
            .any(|d| fs.exists(&d.join("msvcrt.lib")) || fs.exists(&d.join("libcmt.lib")))
        {
            let path_dirs = env_lookup(env, "PATH").map_or_default(split_env_path_list);
            let include_dirs = env_lookup(env, "INCLUDE")
                .map_or_default(split_env_path_list)
                .into_iter()
                .filter(|d| fs.exists(d))
                .collect();
            return Ok(VisualStudioToolset {
                cl_exe: probe_tool_in_dirs(&path_dirs, "cl", fs),
                link_exe: probe_tool_in_dirs(&path_dirs, "link", fs),
                lib_exe: probe_tool_in_dirs(&path_dirs, "lib", fs),
                lib_dirs: existing_libs,
                include_dirs,
            });
        }
    }

    discover_vs_via_vswhere(arch, env, &mut searched, fs, runner)
}

/// Queries `vswhere.exe` and `Microsoft.VCToolsVersion.default.txt` to locate the MSVC toolset.
///
/// # Arguments
/// * `arch` - Target [`MsvcTargetArch`].
/// * `env` - Environment variable map.
/// * `searched` - Mutable diagnostic list of probed locations.
/// * `fs` - [`FsPort`] implementation.
/// * `runner` - [`ProcessPort`] implementation.
///
/// # Returns
/// Validated [`VisualStudioToolset`].
///
/// # Errors
/// Returns [`OlangError::MsvcToolchainDiscovery`] if `vswhere.exe` is missing, fails, or points to an incomplete install.
fn discover_vs_via_vswhere(
    arch: MsvcTargetArch,
    env: &BTreeMap<String, String>,
    searched: &mut Vec<String>,
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
) -> OlangResult<VisualStudioToolset> {
    let pf86 = env_lookup(env, "ProgramFiles(x86)").unwrap_or(r"C:\Program Files (x86)");
    let vswhere_path = PathBuf::from(pf86)
        .join("Microsoft Visual Studio")
        .join("Installer")
        .join("vswhere.exe");
    searched.push(format!("vswhere={}", vswhere_path.display()));
    if !fs.exists(&vswhere_path) {
        return Err(OlangError::MsvcToolchainDiscovery {
            component: "Visual Studio C++ Toolset",
            searched_locations: searched.join("; "),
            reason: String::from(
                "vswhere.exe not found; install Visual Studio 2022 Build Tools (Desktop development with C++) or run inside VsDevCmd.bat",
            ),
        });
    }

    let required_component = arch.vswhere_component_id();
    let spec = CommandSpec {
        binary: vswhere_path,
        args: vec![
            OsString::from("-latest"),
            OsString::from("-products"),
            OsString::from("*"),
            OsString::from("-requires"),
            OsString::from(required_component),
            OsString::from("-property"),
            OsString::from("installationPath"),
        ],
        working_dir: None,
        env: env.clone(),
        timeout: TimeoutMillis::TEN_SECONDS,
    };
    let out = runner.run_command(&spec)?;
    let install_raw = out.stdout_utf8().unwrap_or_default();
    let install_trimmed = install_raw.trim();
    if !out.exit_code.is_success() || install_trimmed.is_empty() {
        return Err(OlangError::MsvcToolchainDiscovery {
            component: "Visual Studio C++ Toolset",
            searched_locations: searched.join("; "),
            reason: format!(
                "vswhere.exe returned no Visual Studio installation with {required_component}"
            ),
        });
    }

    let install_dir = PathBuf::from(install_trimmed);
    let default_ver_txt = install_dir
        .join("VC")
        .join("Auxiliary")
        .join("Build")
        .join("Microsoft.VCToolsVersion.default.txt");
    searched.push(format!("default_ver={}", default_ver_txt.display()));
    let ver_str =
        fs.read_to_string(&default_ver_txt)
            .map_err(|_| OlangError::MsvcToolchainDiscovery {
                component: "Visual Studio C++ Toolset",
                searched_locations: searched.join("; "),
                reason: String::from("could not read Microsoft.VCToolsVersion.default.txt"),
            })?;
    let vc_tools_dir = install_dir
        .join("VC")
        .join("Tools")
        .join("MSVC")
        .join(ver_str.trim());
    searched.push(format!("vc_tools={}", vc_tools_dir.display()));
    build_toolset_from_vc_dir(&vc_tools_dir, arch, env, fs).ok_or_else(|| {
        OlangError::MsvcToolchainDiscovery {
            component: "Visual Studio C++ Toolset",
            searched_locations: searched.join("; "),
            reason: format!(
                "MSVC library directory 'lib/{}' missing under '{}'",
                arch.sdk_subdir(),
                vc_tools_dir.display()
            ),
        }
    })
}

/// Parses a 4-part Windows SDK version (`"10.0.26100.0"`) into a comparable numeric tuple.
///
/// # Arguments
/// * `ver` - Candidate SDK version directory name.
///
/// # Returns
/// `Some((major, minor, build, rev))` when `ver` consists of 4 dot-separated `u32` integers.
fn parse_sdk_version_key(ver: &str) -> Option<(u32, u32, u32, u32)> {
    let mut parts = ver.split('.');
    let p0 = parts.next()?.parse::<u32>().ok()?;
    let p1 = parts.next()?.parse::<u32>().ok()?;
    let p2 = parts.next()?.parse::<u32>().ok()?;
    let p3 = parts.next()?.parse::<u32>().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some((p0, p1, p2, p3))
}

/// Validates `<sdk_root>/Lib/<ver>/{ucrt,um}/<arch>` for `ucrt.lib` and `kernel32.lib`.
///
/// # Arguments
/// * `sdk_root` - Windows Kits `10` root directory.
/// * `ver` - Clean SDK version string (`"10.0.26100.0"`).
/// * `arch` - Target [`MsvcTargetArch`].
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// `Some(WindowsSdkPaths)` when both `ucrt.lib` and `kernel32.lib` exist.
fn try_validate_sdk_version(
    sdk_root: &Path,
    ver: &str,
    arch: MsvcTargetArch,
    fs: &dyn FsPort,
) -> Option<WindowsSdkPaths> {
    let lib_ver = sdk_root.join("Lib").join(ver);
    let ucrt_lib = lib_ver.join("ucrt").join(arch.sdk_subdir());
    let um_lib = lib_ver.join("um").join(arch.sdk_subdir());
    if !fs.exists(&ucrt_lib.join("ucrt.lib")) || !fs.exists(&um_lib.join("kernel32.lib")) {
        return None;
    }
    let inc_ver = sdk_root.join("Include").join(ver);
    let mut include_dirs = Vec::new();
    for sub in ["ucrt", "shared", "um"] {
        let dir = inc_ver.join(sub);
        if fs.exists(&dir) {
            include_dirs.push(dir);
        }
    }
    Some(WindowsSdkPaths {
        sdk_version: ver.to_owned(),
        lib_dirs: vec![ucrt_lib, um_lib],
        include_dirs,
    })
}

/// Discovers the Windows 10/11 SDK and UCRT libraries via `WindowsSdkDir`/`LIB` env vars or descending kit probing.
///
/// # Arguments
/// * `arch` - Target [`MsvcTargetArch`].
/// * `env` - Environment variable map.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Validated [`WindowsSdkPaths`].
///
/// # Errors
/// Returns [`OlangError::MsvcToolchainDiscovery`] if `ucrt.lib` and `kernel32.lib` cannot be found.
pub fn discover_windows_sdk(
    arch: MsvcTargetArch,
    env: &BTreeMap<String, String>,
    fs: &dyn FsPort,
) -> OlangResult<WindowsSdkPaths> {
    let mut searched = Vec::new();
    if let Some(sdk_raw) =
        env_lookup(env, "WindowsSdkDir").or_else(|| env_lookup(env, "UniversalCRTSdkDir"))
    {
        let sdk_root = PathBuf::from(sdk_raw.trim_end_matches(['\\', '/']));
        if let Some(ver_raw) =
            env_lookup(env, "WindowsSDKVersion").or_else(|| env_lookup(env, "UCRTVersion"))
        {
            let clean_ver = ver_raw.trim_matches(['\\', '/']);
            searched.push(format!(
                "WindowsSdkDir={}/Lib/{clean_ver}",
                sdk_root.display()
            ));
            if let Some(paths) = try_validate_sdk_version(&sdk_root, clean_ver, arch, fs) {
                return Ok(paths);
            }
        }
        if let Some(paths) = probe_descending_sdk_versions(&sdk_root, arch, &mut searched, fs) {
            return Ok(paths);
        }
    }

    if let Some(lib_raw) = env_lookup(env, "LIB") {
        let dirs = split_env_path_list(lib_raw);
        let has_ucrt = dirs.iter().any(|d| fs.exists(&d.join("ucrt.lib")));
        let has_k32 = dirs.iter().any(|d| fs.exists(&d.join("kernel32.lib")));
        if has_ucrt && has_k32 {
            let lib_dirs = dirs.into_iter().filter(|d| fs.exists(d)).collect();
            let include_dirs = env_lookup(env, "INCLUDE")
                .map_or_default(split_env_path_list)
                .into_iter()
                .filter(|d| fs.exists(d))
                .collect();
            return Ok(WindowsSdkPaths {
                sdk_version: String::from("env-LIB"),
                lib_dirs,
                include_dirs,
            });
        }
    }

    let pf86 = env_lookup(env, "ProgramFiles(x86)").unwrap_or(r"C:\Program Files (x86)");
    let default_kits_root = PathBuf::from(pf86).join("Windows Kits").join("10");
    if let Some(paths) = probe_descending_sdk_versions(&default_kits_root, arch, &mut searched, fs)
    {
        return Ok(paths);
    }

    Err(OlangError::MsvcToolchainDiscovery {
        component: "Windows 10/11 SDK & UCRT",
        searched_locations: searched.join("; "),
        reason: format!(
            "ucrt.lib and kernel32.lib for '{}' not found; install the Windows 10/11 SDK component in Visual Studio Installer",
            arch.sdk_subdir()
        ),
    })
}

/// Probes `<sdk_root>/Lib/<10.0.*.0>` in descending numeric version order.
///
/// # Arguments
/// * `sdk_root` - Candidate `Windows Kits\10` directory.
/// * `arch` - Target [`MsvcTargetArch`].
/// * `searched` - Mutable diagnostic list of probed paths.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Highest-version valid [`WindowsSdkPaths`], if any.
fn probe_descending_sdk_versions(
    sdk_root: &Path,
    arch: MsvcTargetArch,
    searched: &mut Vec<String>,
    fs: &dyn FsPort,
) -> Option<WindowsSdkPaths> {
    let lib_root = sdk_root.join("Lib");
    searched.push(format!("sdk_lib={}", lib_root.display()));
    let files = fs.list_files_recursive(&lib_root).ok()?;
    let mut versions: Vec<((u32, u32, u32, u32), String)> = Vec::new();
    for file in files {
        let ver_key = file
            .strip_prefix(&lib_root)
            .ok()
            .and_then(|rel| rel.components().next())
            .and_then(|c| c.as_os_str().to_str())
            .and_then(|v| parse_sdk_version_key(v).map(|k| (k, v)));
        if let Some((key, ver_str)) = ver_key
            && !versions.iter().any(|(_, existing)| existing == ver_str)
        {
            versions.push((key, ver_str.to_owned()));
        }
    }
    versions.sort_by_key(|a| std::cmp::Reverse(a.0));
    for (_, ver) in versions {
        if let Some(paths) = try_validate_sdk_version(sdk_root, &ver, arch, fs) {
            return Some(paths);
        }
    }
    None
}

/// Selected `(CCompilerFlavor, Archiver, Linker)` binary tuples returned by [`select_coff_tools`].
struct SelectedCoffTools {
    /// Selected C compiler flavor and executable path.
    c_compiler: (CCompilerFlavor, PathBuf),
    /// Selected static archiver flavor and executable path.
    archiver: (StaticArchiverFlavor, PathBuf),
    /// Selected native linker flavor and executable path.
    linker: (NativeLinkerFlavor, PathBuf),
}

/// Selects `(CCompilerFlavor, Archiver, Linker)` from discovered VS + LLVM 23 COFF tools.
///
/// # Arguments
/// * `vs` - Discovered [`VisualStudioToolset`].
/// * `llvm` - Discovered [`LlvmCoffTools`].
/// * `lto_mode` - Active [`LtoMode`].
/// * `linker_override` - CLI [`LinkerOverride`].
///
/// # Returns
/// [`SelectedCoffTools`] bundle.
///
/// # Errors
/// Returns [`OlangError::MsvcToolchainDiscovery`] if required tools are absent or LTO is paired with `link.exe`.
fn select_coff_tools(
    vs: &VisualStudioToolset,
    llvm: &LlvmCoffTools,
    lto_mode: LtoMode,
    linker_override: LinkerOverride,
) -> OlangResult<SelectedCoffTools> {
    let requires_lto = lto_mode != LtoMode::Disabled;

    let linker = match linker_override {
        LinkerOverride::ForceLld => {
            let lld =
                llvm.lld_link_exe
                    .clone()
                    .ok_or_else(|| OlangError::MsvcToolchainDiscovery {
                        component: "lld-link.exe",
                        searched_locations: String::from(
                            "MLIR_SYS_230_PREFIX/bin; sibling_dir; PATH",
                        ),
                        reason: String::from(
                            "-fuse-ld=lld requested, but lld-link.exe was not found",
                        ),
                    })?;
            (NativeLinkerFlavor::LldLinkCoff, lld)
        }
        LinkerOverride::ForceMsvcLink => {
            if requires_lto {
                return Err(OlangError::MsvcToolchainDiscovery {
                    component: "lld-link.exe",
                    searched_locations: String::from("-fuse-ld=link"),
                    reason: String::from(
                        "LLVM ThinLTO/FullLTO on Windows MSVC requires lld-link.exe; Microsoft link.exe cannot link LLVM bitcode .obj files",
                    ),
                });
            }
            let link = vs
                .link_exe
                .clone()
                .ok_or_else(|| OlangError::MsvcToolchainDiscovery {
                    component: "link.exe",
                    searched_locations: String::from("VCToolsInstallDir/bin; PATH"),
                    reason: String::from(
                        "-fuse-ld=link requested, but Microsoft link.exe was not found",
                    ),
                })?;
            (NativeLinkerFlavor::MsvcLinkExe, link)
        }
        LinkerOverride::Auto => {
            if let Some(lld) = &llvm.lld_link_exe {
                (NativeLinkerFlavor::LldLinkCoff, lld.clone())
            } else if requires_lto {
                return Err(OlangError::MsvcToolchainDiscovery {
                    component: "lld-link.exe",
                    searched_locations: String::from("MLIR_SYS_230_PREFIX/bin; sibling_dir; PATH"),
                    reason: String::from(
                        "-flto=thin / -flto=full on Windows MSVC requires LLVM lld-link.exe (install lld 23 or pass -fno-lto to fall back to Microsoft link.exe)",
                    ),
                });
            } else if let Some(link) = &vs.link_exe {
                (NativeLinkerFlavor::MsvcLinkExe, link.clone())
            } else {
                return Err(OlangError::MsvcToolchainDiscovery {
                    component: "COFF native linker (lld-link.exe or link.exe)",
                    searched_locations: String::from(
                        "MLIR_SYS_230_PREFIX/bin; VCToolsInstallDir/bin; PATH",
                    ),
                    reason: String::from(
                        "neither LLVM lld-link.exe nor Microsoft link.exe was found",
                    ),
                });
            }
        }
    };

    let archiver = if let Some(llvm_lib) = &llvm.llvm_lib_exe {
        (StaticArchiverFlavor::LlvmLib, llvm_lib.clone())
    } else if requires_lto {
        return Err(OlangError::MsvcToolchainDiscovery {
            component: "llvm-lib.exe",
            searched_locations: String::from("MLIR_SYS_230_PREFIX/bin; sibling_dir; PATH"),
            reason: String::from(
                "LLVM ThinLTO/FullLTO stdlib archiving on Windows MSVC requires llvm-lib.exe to index LLVM bitcode symbol tables",
            ),
        });
    } else if let Some(msvc_lib) = &vs.lib_exe {
        (StaticArchiverFlavor::MsvcLibExe, msvc_lib.clone())
    } else {
        return Err(OlangError::MsvcToolchainDiscovery {
            component: "COFF static archiver (llvm-lib.exe or lib.exe)",
            searched_locations: String::from(
                "MLIR_SYS_230_PREFIX/bin; VCToolsInstallDir/bin; PATH",
            ),
            reason: String::from("neither LLVM llvm-lib.exe nor Microsoft lib.exe was found"),
        });
    };

    let c_compiler = select_coff_c_compiler(vs, llvm, requires_lto)?;

    Ok(SelectedCoffTools {
        c_compiler,
        archiver,
        linker,
    })
}

/// Selects `clang-cl.exe` or `cl.exe` according to LTO availability.
///
/// # Arguments
/// * `vs` - Discovered [`VisualStudioToolset`].
/// * `llvm` - Discovered [`LlvmCoffTools`].
/// * `requires_lto` - Whether LLVM LTO bitcode emission is active.
///
/// # Returns
/// Selected `(CCompilerFlavor, PathBuf)` pair.
///
/// # Errors
/// Returns [`OlangError::MsvcToolchainDiscovery`] if neither `clang-cl.exe` nor `cl.exe` is available.
fn select_coff_c_compiler(
    vs: &VisualStudioToolset,
    llvm: &LlvmCoffTools,
    requires_lto: bool,
) -> OlangResult<(CCompilerFlavor, PathBuf)> {
    let clang_pair = llvm
        .clang_cl_exe
        .as_ref()
        .map(|p| (CCompilerFlavor::ClangCl, p.clone()));
    let cl_pair = vs
        .cl_exe
        .as_ref()
        .map(|p| (CCompilerFlavor::MsvcCl, p.clone()));
    let preferred = if requires_lto {
        clang_pair.or(cl_pair)
    } else {
        cl_pair.or(clang_pair)
    };
    preferred.ok_or_else(missing_c_compiler_err)
}

/// Builds the standardized missing-C-compiler [`OlangError::MsvcToolchainDiscovery`].
///
/// # Returns
/// [`OlangError::MsvcToolchainDiscovery`] naming `clang-cl.exe` and `cl.exe`.
fn missing_c_compiler_err() -> OlangError {
    OlangError::MsvcToolchainDiscovery {
        component: "MSVC C compiler (clang-cl.exe or cl.exe)",
        searched_locations: String::from("MLIR_SYS_230_PREFIX/bin; VCToolsInstallDir/bin; PATH"),
        reason: String::from("neither clang-cl.exe nor cl.exe was found"),
    }
}

/// Discovers and validates the complete Windows MSVC + Windows SDK + LLVM 23 COFF toolchain.
///
/// # Arguments
/// * `req` - [`MsvcDiscoveryRequest`] specifying target triple, LTO mode, linker override, and env map.
/// * `fs` - [`FsPort`] implementation.
/// * `runner` - [`ProcessPort`] implementation.
///
/// # Returns
/// Fully populated [`ResolvedMsvcToolchain`].
///
/// # Errors
/// Returns [`OlangError::MsvcToolchainDiscovery`] when required Visual Studio, Windows SDK, or LLVM tools are absent.
pub fn resolve_msvc_toolchain(
    req: &MsvcDiscoveryRequest<'_>,
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
) -> OlangResult<ResolvedMsvcToolchain> {
    let arch = MsvcTargetArch::from_triple(req.target_triple)?;
    let vs = discover_vs_toolset(arch, req.env, fs, runner)?;
    let sdk = discover_windows_sdk(arch, req.env, fs)?;
    let llvm = discover_llvm_coff_tools(arch, req.exe_hint, req.env, fs);
    let selected = select_coff_tools(&vs, &llvm, req.lto_mode, req.linker_override)?;

    let mut lib_dirs = vs.lib_dirs;
    for dir in sdk.lib_dirs {
        if !lib_dirs.contains(&dir) {
            lib_dirs.push(dir);
        }
    }
    let mut include_dirs = vs.include_dirs;
    for dir in sdk.include_dirs {
        if !include_dirs.contains(&dir) {
            include_dirs.push(dir);
        }
    }

    Ok(ResolvedMsvcToolchain {
        c_compiler: selected.c_compiler,
        archiver: selected.archiver,
        linker: selected.linker,
        lib_dirs,
        include_dirs,
        profile_rt_lib: llvm.profile_rt_lib,
        llvm_profdata_exe: llvm.llvm_profdata_exe,
    })
}
