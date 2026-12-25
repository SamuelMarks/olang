// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Platform-native ELF, Mach-O, COFF/MSVC `lld-link` `.rsp`, and `WebAssembly` final link orchestration.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};

use olang_codegen::{
    CodegenArtifactKind, CodegenRequest, DebugInfoMode, LtoMode, RtOptionalSubsystem,
    SourceUnitMetadata, StartupRuntimeMode, compile_llvm_dialect_module,
};
use olang_error::{OlangError, OlangResult};
use olang_lower_hloml::wasm_ffi::WasmModuleBindingsSpec;
use olang_mlir::VerifiedMlirText;
use olang_ports::{fs::FsPort, process::CommandSpec};
use olang_types::{
    WasmOptMode,
    compiler::{
        MsvcCrtLinkage, NativeLinkerFlavor, ObjectContainerFormat, OptimizationLevel, PgoMode,
        TargetAbiEnv, TargetArchFamily, TargetTriple,
    },
    modes::TimeoutMillis,
    paths::NonEmptyText,
    span::LineNumber,
};

use crate::{
    CompanionLibrary, DriverInput, DriverPorts, DriverToolchainPaths, LinkAllMode, LinkerOverride,
    OlangDriverArgs, PieLinkMode, PreparedStdlib, SymbolStripMode, WasmDwarfSplitMode,
    WasmEffectRetention, WasmLdLinkRequest, WasmStripCoordination, build_wasm_ld_link_spec,
    emit_wasm_host_bindings, finalize_postlink_wasm_artifacts, host_toolchain_env,
    requires_postlink_asyncify, synthesize_wasm_noop_asyncify_stubs_mlir,
};

/// Artifact paths and `WebAssembly` post-link state threaded through final linking helpers.
pub(crate) struct FinalLinkPlan<'a> {
    /// Optional prepared `Stdlib` archive metadata.
    pub(crate) prepared_stdlib: Option<&'a PreparedStdlib>,
    /// Final destination executable or `.wasm` output path.
    pub(crate) exe_out: &'a Path,
    /// Ephemeral build directory.
    pub(crate) work_dir: &'a Path,
    /// Target object extension (`"o"` or `"obj"`).
    pub(crate) obj_ext: &'a str,
    /// Extracted `[@@wasm_export]` / `[@@wasm_import]` descriptors across compiled `.ml` units.
    pub(crate) wasm_unit_bindings: &'a [WasmModuleBindingsSpec],
    /// Whether any compiled `.ml` unit or `Stdlib` module retains non-local algebraic effect fibers.
    pub(crate) any_unit_retains_effects: bool,
    /// Optional `olang-rt` FFI subsystems enabled at startup (`Unix`, `Dynlink`, `ModOo`, `Bigarray`, `Marshal`, `RuntimeEvents`).
    pub(crate) enabled_subsystems: &'a [RtOptionalSubsystem],
    /// Selected [`StartupRuntimeMode`] (`FullRuntime` vs `LeafBootstrap`).
    pub(crate) runtime_mode: StartupRuntimeMode,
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
pub(crate) fn append_coff_import_libraries(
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
pub(crate) fn invoke_native_linker(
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
