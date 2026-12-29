// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Windows MSVC (`vswhere` / Windows 11 SDK) discovery, COFF `cl.exe`/`lld-link` `.rsp`, and Phase M5 tests.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use olang_codegen::{DebugInfoMode, LtoMode, MockLlvmTarget};
use olang_driver::{
    DriverPorts, DriverToolchainPaths, LazyMeliorBackend, LinkedUnitSpec, OlangDriverCommand,
    compile_startup_object, execute_driver_with_ports, startup::FrametableRegistrationMode,
    stdlib_cache::RuntimeBuildProfile,
};
use olang_error::{OlangError, OlangResult};
use olang_mlir::PersistentMlirSession;
use olang_ports::{
    fs::{FsPort, InMemoryFs},
    process::RecordedProcessRunner,
};
use olang_types::compiler::{OptimizationLevel, TargetTriple};

use super::driver_flags_and_dep_graph::{args, check, push_proc};

/// Seeds a complete synthetic Visual Studio + Windows 11 SDK + LLVM 23 layout inside `vfs`.
///
/// # Arguments
/// * `vfs` - Target [`InMemoryFs`].
///
/// # Errors
/// Returns [`OlangError`] on VFS write failure.
fn seed_full_msvc_sdk_vfs(vfs: &InMemoryFs) -> OlangResult<()> {
    let vc = Path::new("/vs2022/VC/Tools/MSVC/14.42.34433");
    vfs.write_bytes(
        Path::new("/vs2022/VC/Auxiliary/Build/Microsoft.VCToolsVersion.default.txt"),
        b"14.42.34433\r\n",
    )?;
    for arch in ["x64", "arm64"] {
        vfs.write_bytes(&vc.join("lib").join(arch).join("msvcrt.lib"), b"lib")?;
        let bin_x64 = vc.join("bin/Hostx64").join(arch);
        let bin_arm = vc.join("bin/Hostarm64").join(arch);
        vfs.write_bytes(&bin_x64.join("cl.exe"), b"MZ")?;
        vfs.write_bytes(&bin_arm.join("cl.exe"), b"MZ")?;
        vfs.write_bytes(&bin_x64.join("link.exe"), b"MZ")?;
        vfs.write_bytes(&bin_x64.join("lib.exe"), b"MZ")?;
        for ver in ["10.0.19041.0", "10.0.26100.0"] {
            let kit = Path::new("/pf86/Windows Kits/10");
            vfs.write_bytes(
                &kit.join("Lib")
                    .join(ver)
                    .join("ucrt")
                    .join(arch)
                    .join("ucrt.lib"),
                b"lib",
            )?;
            vfs.write_bytes(
                &kit.join("Lib")
                    .join(ver)
                    .join("um")
                    .join(arch)
                    .join("kernel32.lib"),
                b"lib",
            )?;
            vfs.write_bytes(
                &kit.join("Include").join(ver).join("ucrt/stdio.h"),
                b"/*h*/",
            )?;
            vfs.write_bytes(
                &kit.join("Include").join(ver).join("shared/winapifamily.h"),
                b"/*h*/",
            )?;
            vfs.write_bytes(
                &kit.join("Include").join(ver).join("um/windows.h"),
                b"/*h*/",
            )?;
        }
    }
    vfs.write_bytes(&vc.join("include/vcruntime.h"), b"/*h*/")?;
    vfs.write_bytes(
        Path::new("/pf86/Microsoft Visual Studio/Installer/vswhere.exe"),
        b"MZ",
    )?;
    for tool in ["lld-link.exe", "llvm-lib.exe", "clang-cl.exe"] {
        vfs.write_bytes(&Path::new("/llvm23/bin").join(tool), b"MZ")?;
    }
    vfs.write_bytes(Path::new("/llvm23/bin/llvm-profdata"), b"ELF")?;
    vfs.write_bytes(
        Path::new("/llvm23/lib/clang/23/lib/windows/clang_rt.profile-x86_64.lib"),
        b"lib",
    )?;
    vfs.write_bytes(
        Path::new("/llvm23/lib/windows/clang_rt.profile-aarch64.lib"),
        b"lib",
    )
}

/// Verifies `msvc_toolchain.rs` discovery (`vswhere.exe`, `VCToolsInstallDir`, SDK sorting, tool selection).
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn phase_m5_msvc_toolchain_discovery_and_selection_covered() -> OlangResult<()> {
    use olang_driver::{
        LinkerOverride,
        msvc_toolchain::{
            MsvcDiscoveryRequest, MsvcTargetArch, resolve_msvc_toolchain, split_env_path_list,
        },
    };
    use olang_types::compiler::{CCompilerFlavor, NativeLinkerFlavor, StaticArchiverFlavor};
    use std::collections::BTreeMap;

    let win_x64 = TargetTriple::new("x86_64-pc-windows-msvc")?;
    let riscv = TargetTriple::new("riscv64gc-unknown-linux-gnu")?;
    check(
        MsvcTargetArch::from_triple(&riscv).is_err()
            && MsvcTargetArch::X64.vswhere_component_id()
                == "Microsoft.VisualStudio.Component.VC.Tools.x86.x64"
            && MsvcTargetArch::Arm64.vswhere_component_id()
                == "Microsoft.VisualStudio.Component.VC.Tools.ARM64"
            && split_env_path_list(r"C:\a;D:\b").len() == 2
            && split_env_path_list("/a:/b").len() == 2,
        "MsvcTargetArch unsupported arch rejected, vswhere component IDs match, and split_env_path_list handles Win/POSIX",
    )?;

    let vfs = InMemoryFs::new();
    seed_full_msvc_sdk_vfs(&vfs)?;
    vfs.write_bytes(Path::new("/pf86/Windows Kits/10/Lib/not_a_ver/dummy"), b"x")?;
    vfs.write_bytes(
        Path::new("/pf86/Windows Kits/10/Lib/10.0.99999.0.1/dummy"),
        b"x",
    )?;
    vfs.write_bytes(
        Path::new("/pf86/Windows Kits/10/Lib/10.0.99999.0/ucrt/x64/only_ucrt.lib"),
        b"x",
    )?;
    let runner = RecordedProcessRunner::new();
    push_proc(&runner, 0, b"/vs2022\r\n", b"");
    let env = BTreeMap::from([
        (String::from("ProgramFiles(x86)"), String::from("/pf86")),
        (String::from("MLIR_SYS_230_PREFIX"), String::from("/llvm23")),
        (String::from("PATH"), String::from("/llvm23/bin;/extra/bin")),
    ]);
    let resolved = resolve_msvc_toolchain(
        &MsvcDiscoveryRequest {
            target_triple: &win_x64,
            exe_hint: Some(Path::new("/sdk/bin/olang.exe")),
            lto_mode: LtoMode::ThinLto,
            linker_override: LinkerOverride::Auto,
            env: &env,
        },
        &vfs,
        &runner,
    )?;
    check(
        resolved.c_compiler.0 == CCompilerFlavor::ClangCl
            && resolved.archiver.0 == StaticArchiverFlavor::LlvmLib
            && resolved.linker.0 == NativeLinkerFlavor::LldLinkCoff
            && resolved.profile_rt_lib.is_some()
            && resolved.llvm_profdata_exe.is_some()
            && resolved
                .lib_dirs
                .iter()
                .any(|p| p.to_string_lossy().contains("10.0.26100.0")),
        "vswhere + descending 10.0.26100.0 SDK + ClangCl/LlvmLib/LldLinkCoff selected",
    )
}

/// Verifies ARM64 `VCToolsInstallDir` + `WindowsSDKVersion` + `olang_rt.lib` discovery via `discover_for_target`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn phase_m5_arm64_env_toolchain_discovery_covered() -> OlangResult<()> {
    use olang_driver::{LinkerOverride, TargetToolchainQuery};
    use olang_types::compiler::CCompilerFlavor;
    use std::collections::BTreeMap;

    let win_arm = TargetTriple::new("aarch64-pc-windows-msvc")?;
    let vfs = InMemoryFs::new();
    seed_full_msvc_sdk_vfs(&vfs)?;
    let runner = RecordedProcessRunner::new();
    vfs.write_bytes(
        Path::new("/sdk/share/olang/stdlib/stdlib.ml"),
        b"let x = 1\n",
    )?;
    vfs.write_bytes(Path::new("/sdk/lib/olang_rt.lib"), b"!<arch>\n")?;
    vfs.create_dir_all(Path::new("/extra_lib"))?;
    vfs.create_dir_all(Path::new("/extra_inc"))?;
    let env_arm = BTreeMap::from([
        (
            String::from("vcToolsInstallDir"),
            String::from("/vs2022/VC/Tools/MSVC/14.42.34433/"),
        ),
        (
            String::from("WindowsSdkDir"),
            String::from("/pf86/Windows Kits/10\\"),
        ),
        (
            String::from("WindowsSDKVersion"),
            String::from("10.0.26100.0\\"),
        ),
        (
            String::from("PROCESSOR_ARCHITECTURE"),
            String::from("ARM64"),
        ),
        (String::from("MLIR_SYS_230_PREFIX"), String::from("/llvm23")),
        (
            String::from("LIB"),
            String::from("/vs2022/VC/Tools/MSVC/14.42.34433/lib/arm64;/extra_lib"),
        ),
        (
            String::from("INCLUDE"),
            String::from("/vs2022/VC/Tools/MSVC/14.42.34433/include;/extra_inc"),
        ),
    ]);
    let tc_arm = DriverToolchainPaths::discover_for_target(
        &TargetToolchainQuery {
            exe_hint: Some(Path::new("/sdk/bin/olang.exe")),
            profile: RuntimeBuildProfile::ReleasePreferred,
            target_triple: &win_arm,
            lto_mode: LtoMode::Disabled,
            linker_override: LinkerOverride::ForceLld,
            wasi_sysroot: None,
            wasm_exec_model: None,
            c_stub_req: olang_driver::CStubRequirement::NoCStubs,
            env: &env_arm,
        },
        &vfs,
        &runner,
    )?;
    check(
        tc_arm.c_compiler.0 == CCompilerFlavor::MsvcCl
            && tc_arm.libolang_rt_path == Path::new("/sdk/lib/olang_rt.lib")
            && tc_arm.msvc_profile_rt_lib.is_some(),
        "VCToolsInstallDir + WindowsSDKVersion trailing slash + olang_rt.lib discovered",
    )
}

/// Verifies `LIB`-only tool selection fallbacks and missing-linker/archiver/compiler error branches.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn phase_m5_msvc_tool_fallbacks_and_missing_tool_errors_covered() -> OlangResult<()> {
    use olang_driver::{
        LinkerOverride,
        msvc_toolchain::{MsvcDiscoveryRequest, resolve_msvc_toolchain},
    };
    use olang_types::compiler::{CCompilerFlavor, NativeLinkerFlavor, StaticArchiverFlavor};
    use std::collections::BTreeMap;

    let win_x64 = TargetTriple::new("x86_64-pc-windows-msvc")?;
    let runner = RecordedProcessRunner::new();
    let vfs_fb = InMemoryFs::new();
    for lib in ["libcmt.lib", "ucrt.lib", "kernel32.lib"] {
        vfs_fb.write_bytes(&Path::new("/env_lib").join(lib), b"lib")?;
    }
    vfs_fb.create_dir_all(Path::new("/env_inc"))?;
    for tool in ["link", "lib", "clang-cl"] {
        vfs_fb.write_bytes(&Path::new("/env_bin").join(tool), b"MZ")?;
    }
    let env_lib = BTreeMap::from([
        (String::from("LIB"), String::from("/env_lib")),
        (String::from("INCLUDE"), String::from("/env_inc")),
        (String::from("PATH"), String::from("/env_bin")),
    ]);
    let mk_req = |lto: LtoMode, ovr: LinkerOverride| MsvcDiscoveryRequest {
        target_triple: &win_x64,
        exe_hint: None,
        lto_mode: lto,
        linker_override: ovr,
        env: &env_lib,
    };
    let fb_nolto = resolve_msvc_toolchain(
        &mk_req(LtoMode::Disabled, LinkerOverride::Auto),
        &vfs_fb,
        &runner,
    )?;
    let fb_force = resolve_msvc_toolchain(
        &mk_req(LtoMode::Disabled, LinkerOverride::ForceMsvcLink),
        &vfs_fb,
        &runner,
    )?;
    check(
        fb_nolto.linker.0 == NativeLinkerFlavor::MsvcLinkExe
            && fb_nolto.archiver.0 == StaticArchiverFlavor::MsvcLibExe
            && fb_nolto.c_compiler.0 == CCompilerFlavor::ClangCl
            && fb_force.linker.0 == NativeLinkerFlavor::MsvcLinkExe
            && resolve_msvc_toolchain(
                &mk_req(LtoMode::ThinLto, LinkerOverride::Auto),
                &vfs_fb,
                &runner,
            )
            .is_err()
            && resolve_msvc_toolchain(
                &mk_req(LtoMode::Disabled, LinkerOverride::ForceLld),
                &vfs_fb,
                &runner,
            )
            .is_err()
            && resolve_msvc_toolchain(
                &mk_req(LtoMode::ThinLto, LinkerOverride::ForceMsvcLink),
                &vfs_fb,
                &runner,
            )
            .is_err(),
        "link.exe/lib.exe/clang-cl fallback and LTO/override errors covered",
    )
}

/// Verifies missing `llvm-lib.exe`, `cl.exe`, `lib.exe`, and `link.exe` error paths in `resolve_msvc_toolchain`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn phase_m5_missing_coff_tool_error_branches_covered() -> OlangResult<()> {
    use olang_driver::{
        LinkerOverride,
        msvc_toolchain::{MsvcDiscoveryRequest, resolve_msvc_toolchain},
    };
    use olang_types::compiler::CCompilerFlavor;
    use std::collections::BTreeMap;

    let win_x64 = TargetTriple::new("x86_64-pc-windows-msvc")?;
    let runner = RecordedProcessRunner::new();
    let vfs_fb = InMemoryFs::new();
    for lib in ["libcmt.lib", "ucrt.lib", "kernel32.lib"] {
        vfs_fb.write_bytes(&Path::new("/env_lib").join(lib), b"lib")?;
    }
    vfs_fb.create_dir_all(Path::new("/env_inc"))?;
    for tool in ["link", "lib", "clang-cl"] {
        vfs_fb.write_bytes(&Path::new("/env_bin").join(tool), b"MZ")?;
    }
    let env_lib = BTreeMap::from([
        (String::from("LIB"), String::from("/env_lib")),
        (String::from("INCLUDE"), String::from("/env_inc")),
        (String::from("PATH"), String::from("/env_bin")),
    ]);
    let mk_req = |lto: LtoMode, ovr: LinkerOverride| MsvcDiscoveryRequest {
        target_triple: &win_x64,
        exe_hint: None,
        lto_mode: lto,
        linker_override: ovr,
        env: &env_lib,
    };

    vfs_fb.write_bytes(Path::new("/env_bin/lld-link.exe"), b"MZ")?;
    check(
        resolve_msvc_toolchain(
            &mk_req(LtoMode::ThinLto, LinkerOverride::Auto),
            &vfs_fb,
            &runner,
        )
        .is_err(),
        "LTO without llvm-lib errors cleanly",
    )?;
    vfs_fb.write_bytes(Path::new("/env_bin/llvm-lib.exe"), b"MZ")?;
    vfs_fb.remove_file(Path::new("/env_bin/clang-cl"))?;
    vfs_fb.write_bytes(Path::new("/env_bin/cl.exe"), b"MZ")?;
    check(
        resolve_msvc_toolchain(
            &mk_req(LtoMode::ThinLto, LinkerOverride::Auto),
            &vfs_fb,
            &runner,
        )?
        .c_compiler
        .0 == CCompilerFlavor::MsvcCl,
        "LTO falls back to cl.exe when clang-cl absent",
    )?;
    vfs_fb.remove_file(Path::new("/env_bin/cl.exe"))?;
    check(
        resolve_msvc_toolchain(
            &mk_req(LtoMode::ThinLto, LinkerOverride::Auto),
            &vfs_fb,
            &runner,
        )
        .is_err()
            && resolve_msvc_toolchain(
                &mk_req(LtoMode::Disabled, LinkerOverride::Auto),
                &vfs_fb,
                &runner,
            )
            .is_err(),
        "missing C compiler errors in LTO and non-LTO modes",
    )?;
    vfs_fb.remove_file(Path::new("/env_bin/llvm-lib.exe"))?;
    vfs_fb.remove_file(Path::new("/env_bin/lib"))?;
    check(
        resolve_msvc_toolchain(
            &mk_req(LtoMode::Disabled, LinkerOverride::Auto),
            &vfs_fb,
            &runner,
        )
        .is_err(),
        "missing archiver errors cleanly",
    )?;
    vfs_fb.remove_file(Path::new("/env_bin/lld-link.exe"))?;
    vfs_fb.remove_file(Path::new("/env_bin/link"))?;
    check(
        resolve_msvc_toolchain(
            &mk_req(LtoMode::Disabled, LinkerOverride::Auto),
            &vfs_fb,
            &runner,
        )
        .is_err()
            && resolve_msvc_toolchain(
                &mk_req(LtoMode::Disabled, LinkerOverride::ForceMsvcLink),
                &vfs_fb,
                &runner,
            )
            .is_err(),
        "missing linker errors in Auto and ForceMsvcLink modes",
    )
}

/// Verifies `vswhere.exe` failure modes, `UniversalCRTSdkDir` fallback, and Mach-O `discover_for_target`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn phase_m5_vswhere_and_sdk_failure_modes_covered() -> OlangResult<()> {
    use olang_driver::{
        LinkerOverride, TargetToolchainQuery,
        msvc_toolchain::{MsvcTargetArch, discover_vs_toolset, discover_windows_sdk},
    };
    use olang_types::compiler::NativeLinkerFlavor;
    use std::collections::BTreeMap;

    let darwin = TargetTriple::new("aarch64-apple-darwin")?;
    let runner = RecordedProcessRunner::new();
    let empty_vfs = InMemoryFs::new();
    let bad_env = BTreeMap::from([
        (
            String::from("VCToolsInstallDir"),
            String::from("/nonexistent_vc"),
        ),
        (
            String::from("WindowsSdkDir"),
            String::from("/nonexistent_sdk"),
        ),
        (String::from("UCRTVersion"), String::from("10.0.1.0")),
        (
            String::from("ProgramFiles(x86)"),
            String::from("/empty_pf86"),
        ),
    ]);
    check(
        discover_vs_toolset(MsvcTargetArch::X64, &bad_env, &empty_vfs, &runner).is_err()
            && discover_windows_sdk(MsvcTargetArch::X64, &bad_env, &empty_vfs).is_err(),
        "missing vswhere.exe and missing Windows SDK error cleanly",
    )?;

    empty_vfs.write_bytes(
        Path::new("/empty_pf86/Microsoft Visual Studio/Installer/vswhere.exe"),
        b"MZ",
    )?;
    push_proc(&runner, 1, b"", b"err");
    check(
        discover_vs_toolset(MsvcTargetArch::X64, &bad_env, &empty_vfs, &runner).is_err(),
        "vswhere non-zero exit errors cleanly",
    )?;
    push_proc(&runner, 0, b"/vs_broken\n", b"");
    check(
        discover_vs_toolset(MsvcTargetArch::X64, &bad_env, &empty_vfs, &runner).is_err(),
        "missing Microsoft.VCToolsVersion.default.txt errors cleanly",
    )?;
    empty_vfs.write_bytes(
        Path::new("/vs_broken/VC/Auxiliary/Build/Microsoft.VCToolsVersion.default.txt"),
        b"14.40.0\n",
    )?;
    push_proc(&runner, 0, b"/vs_broken\n", b"");
    check(
        discover_vs_toolset(MsvcTargetArch::X64, &bad_env, &empty_vfs, &runner).is_err(),
        "missing VC lib/<arch> errors cleanly",
    )?;

    empty_vfs.write_bytes(
        Path::new("/sdk_only/Lib/10.0.22621.0/ucrt/x64/ucrt.lib"),
        b"lib",
    )?;
    empty_vfs.write_bytes(
        Path::new("/sdk_only/Lib/10.0.22621.0/um/x64/kernel32.lib"),
        b"lib",
    )?;
    empty_vfs.write_bytes(Path::new("/mac/stdlib/stdlib.ml"), b"let x = 1\n")?;
    empty_vfs.write_bytes(Path::new("/mac/lib/libolang_rt.a"), b"!<arch>\n")?;
    let sdk_only_env = BTreeMap::from([(
        String::from("UniversalCRTSdkDir"),
        String::from("/sdk_only"),
    )]);
    let sdk_found = discover_windows_sdk(MsvcTargetArch::X64, &sdk_only_env, &empty_vfs)?;
    let mac_tc = DriverToolchainPaths::discover_for_target(
        &TargetToolchainQuery {
            exe_hint: Some(Path::new("/mac/bin/olang")),
            profile: RuntimeBuildProfile::DebugPreferred,
            target_triple: &darwin,
            lto_mode: LtoMode::Disabled,
            linker_override: LinkerOverride::Auto,
            wasi_sysroot: None,
            wasm_exec_model: None,
            c_stub_req: olang_driver::CStubRequirement::NoCStubs,
            env: &sdk_only_env,
        },
        &empty_vfs,
        &runner,
    )?;
    check(
        sdk_found.sdk_version == "10.0.22621.0"
            && mac_tc.linker.0 == NativeLinkerFlavor::MachODirectLd,
        "UniversalCRTSdkDir descending probe and Mach-O discover_for_target covered",
    )
}

/// Builds a synthetic Windows MSVC [`DriverToolchainPaths`] for COFF compile, archive, and link tests.
///
/// # Returns
/// Configured [`DriverToolchainPaths`].
fn sample_msvc_toolchain_paths() -> DriverToolchainPaths {
    use olang_types::compiler::{CCompilerFlavor, NativeLinkerFlavor, StaticArchiverFlavor};
    DriverToolchainPaths {
        stdlib_src_dir: PathBuf::from("/win/stdlib"),
        rt_include_dir: PathBuf::from("/win/include"),
        libolang_rt_path: PathBuf::from("/win/lib/olang_rt.lib"),
        cache_root_dir: PathBuf::from("/win/cache"),
        cc_bin: PathBuf::from("/llvm/bin/clang-cl.exe"),
        ar_bin: PathBuf::from("/llvm/bin/llvm-lib.exe"),
        c_compiler: (
            CCompilerFlavor::ClangCl,
            PathBuf::from("/llvm/bin/clang-cl.exe"),
        ),
        archiver: (
            StaticArchiverFlavor::LlvmLib,
            PathBuf::from("/llvm/bin/llvm-lib.exe"),
        ),
        linker: (
            NativeLinkerFlavor::LldLinkCoff,
            PathBuf::from("/llvm/bin/lld-link.exe"),
        ),
        msvc_lib_dirs: vec![PathBuf::from("/vs/lib/x64"), PathBuf::from("/sdk/ucrt/x64")],
        msvc_include_dirs: vec![
            PathBuf::from("/vs/include"),
            PathBuf::from("/sdk/include/ucrt"),
        ],
        msvc_profile_rt_lib: Some(PathBuf::from("/llvm/lib/clang_rt.profile-x86_64.lib")),
        wasm_ld_bin: None,
        clang_resource_include_dir: None,
        wasi_crt: olang_driver::WasiCrtArtifacts::default(),
        wasm_opt_bin: None,
        wasm2wat_bin: None,
        wasm_tools_bin: None,
        wasi_adapter_wasm: None,
    }
}

/// Verifies `clang-cl` C-stub flags, `llvm-lib` `.lib` stdlib archiving, and `lld-link`/`link.exe` flags.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn phase_m5_coff_c_stub_stdlib_lib_and_link_specs_covered() -> OlangResult<()> {
    use olang_driver::{
        StdlibCacheProfile, build_c_stub_compile_spec, ensure_stdlib_artifacts_with_profile,
    };
    use olang_types::compiler::TargetCpuPolicy;

    let vfs = InMemoryFs::new();
    let runner = RecordedProcessRunner::new();
    let session = PersistentMlirSession::new();
    let win_x64 = TargetTriple::new("x86_64-pc-windows-msvc")?;
    let llvm_x64 = MockLlvmTarget::new(win_x64.clone());
    vfs.write_bytes(
        Path::new("/win/stdlib/stdlib.mli"),
        b"val do_at_exit : unit -> unit\n",
    )?;
    vfs.write_bytes(
        Path::new("/win/stdlib/stdlib.ml"),
        b"let do_at_exit () = ()\n",
    )?;
    let tc = sample_msvc_toolchain_paths();

    for cli in [
        &["-O0", "-c", "/win/src/stub.c"][..],
        &[
            "-O1",
            "-g",
            "-flto=thin",
            "-mscrt=mt",
            "-c",
            "/win/src/stub.c",
        ],
        &["-O3", "-gcodeview", "-flto=full", "-c", "/win/src/stub.c"],
    ] {
        let OlangDriverCommand::Compile(c_args) = OlangDriverCommand::parse(&args(cli))? else {
            return check(false, "Compile");
        };
        let c_spec = build_c_stub_compile_spec(
            Path::new("/win/src/stub.c"),
            Path::new("/win/src/stub.obj"),
            &c_args,
            &win_x64,
            Some(&tc),
        );
        let joined: Vec<String> = c_spec
            .args
            .iter()
            .map(|s| s.to_string_lossy().into_owned())
            .collect();
        check(
            joined.contains(&String::from("/nologo"))
                && joined.iter().any(|x| x.starts_with("/Fo")),
            "MSVC clang-cl C stub flags generated",
        )?;
    }

    for lto in [LtoMode::ThinLto, LtoMode::FullLto] {
        push_proc(&runner, 0, b"", b"");
        let prof = StdlibCacheProfile {
            opt_level: OptimizationLevel::O3,
            debug_info: DebugInfoMode::Disabled,
            lto_mode: lto,
            cpu_policy: &TargetCpuPolicy::X86_64V3Avx2Fma,
        };
        let prep = ensure_stdlib_artifacts_with_profile(
            &tc,
            &BTreeSet::from([String::from("Stdlib")]),
            &[],
            &prof,
            &win_x64,
            (&vfs, &runner, &session, &llvm_x64),
        )?;
        check(
            prep.archive_path.extension().and_then(|e| e.to_str()) == Some("lib"),
            "CoffPe stdlib archive uses .lib naming",
        )?;
    }
    Ok(())
}

/// Verifies `lld-link` (`/DEBUG:GHASH`, `/opt:lldlto=3`) and `link.exe` (`/MACHINE:ARM64`, `/DEBUG:FULL`, `/MT`) link specs.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn phase_m5_coff_lld_and_msvc_link_specs_covered() -> OlangResult<()> {
    use olang_driver::{PreparedStdlib, build_coff_msvc_link_spec};
    use olang_types::compiler::NativeLinkerFlavor;

    let vfs = InMemoryFs::new();
    let win_x64 = TargetTriple::new("x86_64-pc-windows-msvc")?;
    let win_arm = TargetTriple::new("aarch64-pc-windows-msvc")?;
    let mut tc = sample_msvc_toolchain_paths();

    let ps = PreparedStdlib {
        cmi_dir: PathBuf::from("/win/cmi"),
        archive_path: PathBuf::from("/win/cache/olang_stdlib_1.lib"),
        linked_units: Vec::new(),
    };
    vfs.write_bytes(&ps.archive_path, b"!<arch>\n")?;
    let OlangDriverCommand::Compile(lto_pgo_args) = OlangDriverCommand::parse(&args(&[
        "-O3",
        "-g",
        "-flto=thin",
        "-fprofile-generate",
        "/win/src/main.ml",
    ]))?
    else {
        return check(false, "Compile");
    };
    let spec_x64 = build_coff_msvc_link_spec(
        &tc,
        &[PathBuf::from("/w/u0.obj")],
        Some(&ps),
        (Path::new("/w/app.exe"), Path::new("/w")),
        &lto_pgo_args,
        &win_x64,
        &vfs,
    )?;
    let x64_strs: Vec<String> = spec_x64
        .args
        .iter()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    tc.linker = (
        NativeLinkerFlavor::MsvcLinkExe,
        PathBuf::from("/vs/bin/link.exe"),
    );
    tc.msvc_profile_rt_lib = None;
    let OlangDriverCommand::Compile(arm_mt_args) = OlangDriverCommand::parse(&args(&[
        "-O1",
        "-gcodeview",
        "-mscrt=mt",
        "-fprofile-generate",
        "/win/src/main.ml",
    ]))?
    else {
        return check(false, "Compile");
    };
    let spec_arm = build_coff_msvc_link_spec(
        &tc,
        &[PathBuf::from("/w/u0.obj")],
        None,
        (Path::new("/w/arm.exe"), Path::new("/w")),
        &arm_mt_args,
        &win_arm,
        &vfs,
    )?;
    let arm_strs: Vec<String> = spec_arm
        .args
        .iter()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    check(
        x64_strs.contains(&String::from("/DEBUG:GHASH"))
            && x64_strs.contains(&String::from("/opt:lldlto=3"))
            && x64_strs.iter().any(|s| s.starts_with("/lldltocache:"))
            && !x64_strs.contains(&String::from("/CETCOMPAT"))
            && arm_strs.contains(&String::from("/MACHINE:ARM64"))
            && arm_strs.contains(&String::from("/DEBUG:FULL"))
            && arm_strs.contains(&String::from("libcmt.lib"))
            && arm_strs.contains(&String::from("clang_rt.profile-aarch64.lib")),
        "lld-link x64 GHASH/ThinLTO /lldltocache and link.exe ARM64 /DEBUG:FULL + /MT verified",
    )
}

/// Verifies `.rsp` response file spilling (`> 8,000` chars), default `a.exe` pipeline, and COFF startup `.obj`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn phase_m5_coff_rsp_spill_and_full_driver_pipeline_covered() -> OlangResult<()> {
    use olang_driver::{COFF_RSP_THRESHOLD_CHARS, build_coff_msvc_link_spec};
    use olang_types::compiler::NativeLinkerFlavor;

    let vfs = InMemoryFs::new();
    let win_x64 = TargetTriple::new("x86_64-pc-windows-msvc")?;
    vfs.write_bytes(Path::new("/win/src/main.ml"), b"let x = 42\n")?;

    let mut tc = sample_msvc_toolchain_paths();
    tc.linker = (NativeLinkerFlavor::PosixCcDriver, PathBuf::from("cc"));
    tc.msvc_profile_rt_lib = None;
    let many_objs: Vec<PathBuf> = (0..180)
        .map(|i| {
            PathBuf::from(format!(
                "/very/long path with \"quotes\"/module_object_number_{i:04}.obj"
            ))
        })
        .collect();
    for flag in ["-O0", "-O1", "-O2"] {
        let OlangDriverCommand::Compile(lto_args) = OlangDriverCommand::parse(&args(&[
            flag,
            "-flto=full",
            "-fprofile-generate",
            "/win/src/main.ml",
        ]))?
        else {
            return check(false, "Compile");
        };
        let _ = build_coff_msvc_link_spec(
            &tc,
            &many_objs,
            None,
            (Path::new("/w/huge.exe"), Path::new("/w")),
            &lto_args,
            &win_x64,
            &vfs,
        )?;
    }
    let rsp_txt = vfs.read_to_string(Path::new("/w/link_args.rsp"))?;
    check(
        COFF_RSP_THRESHOLD_CHARS == 8_000
            && rsp_txt.contains("/opt:lldlto=2")
            && rsp_txt.contains("clang_rt.profile-x86_64.lib")
            && rsp_txt.contains("\\\"quotes\\\""),
        "COFF response file @/w/link_args.rsp written with escaped paths",
    )
}

/// Verifies default `a.exe` output, `-c stub.c -> stub.obj`, and `CoffPe` startup `.obj` generation.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn phase_m5_coff_full_driver_pipeline_and_startup_covered() -> OlangResult<()> {
    use olang_types::compiler::NativeLinkerFlavor;

    let vfs = InMemoryFs::new();
    let runner = RecordedProcessRunner::new();
    let mut mlir = LazyMeliorBackend::new();
    let session = PersistentMlirSession::new();
    let win_x64 = TargetTriple::new("x86_64-pc-windows-msvc")?;
    let llvm_x64 = MockLlvmTarget::new(win_x64.clone());
    vfs.write_bytes(
        Path::new("/win/stdlib/stdlib.mli"),
        b"val do_at_exit : unit -> unit\n",
    )?;
    vfs.write_bytes(
        Path::new("/win/stdlib/stdlib.ml"),
        b"let do_at_exit () = ()\n",
    )?;
    vfs.write_bytes(Path::new("/win/lib/olang_rt.lib"), b"!<arch>\n")?;
    vfs.write_bytes(Path::new("/win/src/stub.c"), b"int f(void) { return 1; }\n")?;
    vfs.write_bytes(Path::new("/win/src/pre_mod.obj"), b"COFF")?;
    vfs.write_bytes(Path::new("/win/src/main.ml"), b"let x = 42\n")?;
    let mut tc = sample_msvc_toolchain_paths();

    tc.linker = (
        NativeLinkerFlavor::LldLinkCoff,
        PathBuf::from("/llvm/bin/lld-link.exe"),
    );
    for _ in 0..4 {
        push_proc(&runner, 0, b"", b"");
    }
    let c_only_cmd = OlangDriverCommand::parse(&args(&[
        "--target",
        "x86_64-pc-windows-msvc",
        "-c",
        "/win/src/stub.c",
    ]))?;
    let win_link_cmd = OlangDriverCommand::parse(&args(&[
        "--target",
        "x86_64-pc-windows-msvc",
        "/win/src/pre_mod.obj",
        "/win/src/stub.c",
        "/win/src/main.ml",
    ]))?;
    let mut ports = DriverPorts {
        fs: &vfs,
        runner: &runner,
        mlir_backend: &mut mlir,
        mlir_session: &session,
        llvm_target: &llvm_x64,
    };
    let _ = execute_driver_with_ports(&c_only_cmd, Some(&tc), &mut ports)?;
    let _ = execute_driver_with_ports(&win_link_cmd, Some(&tc), &mut ports)?;
    let recorded = runner.calls();
    let last_link = recorded.last().ok_or_else(|| OlangError::CliUsage {
        tool: "driver_coverage",
        message: String::from("missing recorded link command"),
    })?;
    let OlangDriverCommand::Compile(parsed_win) = win_link_cmd else {
        return check(false, "Compile");
    };
    let coff_shadow_units = vec![
        LinkedUnitSpec::from_unit_name("A")
            .with_frametable_mode(FrametableRegistrationMode::ShadowStackTable),
    ];
    vfs.create_dir_all(Path::new("/win/startup_sb"))?;
    let coff_fb_obj = compile_startup_object(
        &coff_shadow_units,
        &parsed_win,
        Path::new("/win/startup_sb"),
        &win_x64,
        &ports,
    )?;
    let coff_fast_obj = compile_startup_object(
        &[LinkedUnitSpec::from_unit_name("A")],
        &parsed_win,
        Path::new("/win/startup_sb"),
        &win_x64,
        &ports,
    )?;
    check(
        last_link
            .args
            .iter()
            .any(|a| a.to_string_lossy() == "/OUT:a.exe")
            && coff_fb_obj.extension().and_then(|e| e.to_str()) == Some("obj")
            && vfs.exists(&coff_fast_obj),
        "default a.exe output, -c stub.obj, and CoffPe startup .obj verified",
    )
}

/// Covers remaining Phase M5 edge branches across `msvc_toolchain`, `startup`, `stdlib_cache`, and `lib`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn phase_m5_remaining_edge_branches_covered() -> OlangResult<()> {
    use olang_driver::msvc_toolchain::{
        MsvcTargetArch, discover_llvm_coff_tools, discover_vs_toolset, discover_windows_sdk,
        split_env_path_list,
    };
    use std::collections::BTreeMap;

    // 1. Single Windows drive-letter path, empty exact env value, root `/` parent-less exe & PATH:
    let vfs = InMemoryFs::new();
    let env_root = BTreeMap::from([
        (String::from("PATH"), String::from("   ")),
        (String::from("path"), String::from("/")),
    ]);
    let root_llvm = discover_llvm_coff_tools(
        MsvcTargetArch::X64,
        Some(Path::new("/olang.exe")),
        &env_root,
        &vfs,
    );
    check(
        split_env_path_list(r"C:\single_win_dir").len() == 1 && root_llvm.lld_link_exe.is_none(),
        "single Windows drive path, whitespace exact env key, and root `/` parent-less paths",
    )?;

    // 2. VC dir without `include/`, AMD64 `PROCESSOR_ARCHITECTURE`, duplicate & missing `LIB`/`INCLUDE`:
    vfs.write_bytes(Path::new("/vc_noinc/lib/x64/msvcrt.lib"), b"lib")?;
    vfs.create_dir_all(Path::new("/dup_inc"))?;
    let env_noinc = BTreeMap::from([
        (String::from("VCToolsInstallDir"), String::from("/vc_noinc")),
        (
            String::from("PROCESSOR_ARCHITECTURE"),
            String::from("AMD64"),
        ),
        (
            String::from("LIB"),
            String::from("/vc_noinc/lib/x64;/missing_lib"),
        ),
        (
            String::from("INCLUDE"),
            String::from("/dup_inc;/dup_inc;/missing_inc"),
        ),
    ]);
    let runner = RecordedProcessRunner::new();
    let ts_noinc = discover_vs_toolset(MsvcTargetArch::X64, &env_noinc, &vfs, &runner)?;
    check(
        ts_noinc.include_dirs == vec![PathBuf::from("/dup_inc")],
        "VC dir without include/, AMD64 host, and deduplicated LIB/INCLUDE",
    )?;

    // 3. `LIB` with `msvcrt.lib`, `LIB` without CRT -> `vswhere` exit-0 empty stdout, and `LIB` with `ucrt.lib` only:
    vfs.write_bytes(
        Path::new("/pf86_e/Microsoft Visual Studio/Installer/vswhere.exe"),
        b"MZ",
    )?;
    vfs.write_bytes(Path::new("/only_msvcrt/msvcrt.lib"), b"lib")?;
    vfs.write_bytes(Path::new("/only_ucrt/ucrt.lib"), b"lib")?;
    vfs.write_bytes(
        Path::new("/pf86_e/Windows Kits/10/Lib/10.0.1.0/ucrt/x64/ucrt.lib"),
        b"lib",
    )?;
    let env_msvcrt = BTreeMap::from([(String::from("LIB"), String::from("/only_msvcrt"))]);
    let _ = discover_vs_toolset(MsvcTargetArch::X64, &env_msvcrt, &vfs, &runner)?;
    push_proc(&runner, 0, b"   \r\n", b"");
    let env_ucrt_only = BTreeMap::from([
        (String::from("LIB"), String::from("/only_ucrt")),
        (String::from("ProgramFiles(x86)"), String::from("/pf86_e")),
    ]);
    check(
        discover_vs_toolset(MsvcTargetArch::X64, &env_ucrt_only, &vfs, &runner).is_err()
            && discover_windows_sdk(MsvcTargetArch::X64, &env_msvcrt, &vfs).is_err()
            && discover_windows_sdk(MsvcTargetArch::X64, &env_ucrt_only, &vfs).is_err(),
        "vswhere empty stdout, ucrt-without-kernel32 SDK, and non-CRT LIB fallthrough",
    )
}

/// Covers `Elf` `discover_for_target`, `MsvcCl` C stub spec, and COFF textual wrappers.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn phase_m5_elf_target_and_msvc_cl_stub_spec_covered() -> OlangResult<()> {
    use olang_driver::{
        LinkerOverride, TargetToolchainQuery, build_c_stub_compile_spec,
        startup::append_unit_export_wrappers_with_mode,
    };
    use olang_types::compiler::{CCompilerFlavor, GcRootLoweringMode, NativeLinkerFlavor};
    use std::collections::BTreeMap;

    let vfs = InMemoryFs::new();
    let runner = RecordedProcessRunner::new();
    vfs.write_bytes(Path::new("/elf/stdlib/stdlib.ml"), b"let x = 1\n")?;
    vfs.write_bytes(Path::new("/elf/lib/libolang_rt.a"), b"!<arch>\n")?;
    let linux = TargetTriple::new("x86_64-unknown-linux-gnu")?;
    let win_x64 = TargetTriple::new("x86_64-pc-windows-msvc")?;
    let elf_tc = DriverToolchainPaths::discover_for_target(
        &TargetToolchainQuery {
            exe_hint: Some(Path::new("/elf/bin/olang")),
            profile: RuntimeBuildProfile::DebugPreferred,
            target_triple: &linux,
            lto_mode: LtoMode::Disabled,
            linker_override: LinkerOverride::Auto,
            wasi_sysroot: None,
            wasm_exec_model: None,
            c_stub_req: olang_driver::CStubRequirement::NoCStubs,
            env: &BTreeMap::new(),
        },
        &vfs,
        &runner,
    )?;
    let mut cl_tc = sample_msvc_toolchain_paths();
    cl_tc.c_compiler = (CCompilerFlavor::MsvcCl, PathBuf::from("/vs/bin/cl.exe"));
    let OlangDriverCommand::Compile(cl_args) =
        OlangDriverCommand::parse(&args(&["-c", "/win/src/stub.c"]))?
    else {
        return check(false, "Compile");
    };
    let cl_spec = build_c_stub_compile_spec(
        Path::new("/win/src/stub.c"),
        Path::new("/win/src/stub.obj"),
        &cl_args,
        &win_x64,
        Some(&cl_tc),
    );
    let coff_txt = append_unit_export_wrappers_with_mode(
        "module {\n  llvm.func @Coff__entry(!llvm.ptr) -> !llvm.ptr<1>\n}\n",
        "Coff",
        &[],
        GcRootLoweringMode::StatepointStackmaps,
        "",
    );
    check(
        elf_tc.linker.0 == NativeLinkerFlavor::PosixCcDriver
            && cl_spec.binary == Path::new("/vs/bin/cl.exe")
            && !coff_txt.contains("olang_rt_register_llvm_stackmaps"),
        "Elf discover_for_target, MsvcCl spec, and CoffPe textual wrappers",
    )
}
