// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `WebAssembly` CLI flags, memory bounds, toolchain discovery, and `.mjs`/`.d.ts`/`.wit` bindings tests.

use std::collections::BTreeMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};

use olang_codegen::DebugInfoMode;
use olang_driver::{
    AsyncifyImportCheck, CStubRequirement, CompanionLibrary, DebugFlagOrigin, DriverInput,
    DriverToolchainPaths, EmittedWasmBindings, OlangDriverCommand, ResolvedWasmToolchain,
    StdlibLinkMode, WasiCrtArtifacts, WasmBinaryInspection, WasmDiscoveryRequest,
    WasmDwarfSplitMode, WasmExportPolicy, WasmStripCoordination, WasmWatEmitMode,
    collect_wasm_extra_exports, emit_wasm_host_bindings, generate_esm_mjs_source,
    generate_typescript_dts_source, generate_wit_source, merge_wasm_module_bindings,
    resolve_wasm_toolchain, sanitize_wit_ident, wasm_profile_label,
    wasm_toolchain::{
        discover_binaryen_and_wat_tools, discover_rustc_sysroot, discover_wasi_crt_and_sysroot,
        resolve_llvm_ar, resolve_wasm_c_compiler, resolve_wasm_component_ld, resolve_wasm_ld,
    },
};
use olang_error::{OlangError, OlangResult};
use olang_lower_hloml::wasm_ffi::{
    WasmAbiValueKind, WasmExportSpec, WasmImportSpec, WasmModuleBindingsSpec, WasmParamSpec,
};
use olang_ports::{
    fs::{FsPort, InMemoryFs},
    process::{CommandOutput, RecordedProcessRunner},
};
use olang_quality::{
    doc_audit::{audit_js_ts_module_source, audit_wit_source},
    spdx::audit_workspace_spdx,
};
use olang_types::{
    WasmBindingsMode, WasmEhMode, WasmExecModel, WasmFiberMode, WasmMemorySharing, WasmOptMode,
    compiler::{
        CCompilerFlavor, NativeLinkerFlavor, StaticArchiverFlavor, TargetCpuPolicy, TargetTriple,
    },
    modes::ProcessExitCode,
};

/// Non-panicking boolean assertion helper for Phase W6 tests.
///
/// # Arguments
/// * `cond` - Expected `true` condition.
/// * `msg` - Diagnostic message on failure.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `cond` is `false`.
pub(super) fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "wasm_driver_coverage",
            message: msg.to_owned(),
        })
    }
}

/// Converts string slices into an owned CLI `Vec<String>`.
///
/// # Arguments
/// * `raw` - Borrowed CLI flag slices.
///
/// # Returns
/// Owned `Vec<String>`.
pub(super) fn cli_vec(raw: &[&str]) -> Vec<String> {
    raw.iter().map(|s| (*s).to_owned()).collect()
}

/// Constructs a successful [`CommandOutput`] carrying `stdout`.
///
/// # Arguments
/// * `stdout` - UTF-8 standard output string.
///
/// # Returns
/// [`CommandOutput`] with exit code `0`.
pub(super) fn ok_cmd_out(stdout: &str) -> CommandOutput {
    CommandOutput {
        exit_code: ProcessExitCode::new(0),
        raw_stdout: stdout.as_bytes().to_vec(),
        raw_stderr: Vec::new(),
        duration_ms: 1,
    }
}

/// Constructs a failing [`CommandOutput`] with exit code `1` and `stderr`.
///
/// # Arguments
/// * `stderr` - UTF-8 standard error string.
///
/// # Returns
/// [`CommandOutput`] with exit code `1`.
pub(super) fn fail_cmd_out(stderr: &str) -> CommandOutput {
    CommandOutput {
        exit_code: ProcessExitCode::new(1),
        raw_stdout: Vec::new(),
        raw_stderr: stderr.as_bytes().to_vec(),
        duration_ms: 1,
    }
}

/// Clones `val` through a generic `T: Clone` bound to exercise derived `Clone` on `Copy` enums.
///
/// # Arguments
/// * `val` - Reference to a `Clone` value.
///
/// # Returns
/// Cloned `T`.
fn clone_via_generic<T: Clone>(val: &T) -> T {
    val.clone()
}

/// Hashes `val` using [`DefaultHasher`] to exercise derived `Hash` implementations.
///
/// # Arguments
/// * `val` - Hashable value reference.
///
/// # Returns
/// 64-bit hash digest.
fn hash_one<T: Hash>(val: &T) -> u64 {
    let mut h = DefaultHasher::new();
    val.hash(&mut h);
    h.finish()
}

/// Builds a synthetic `WebAssembly` [`DriverToolchainPaths`] fixture for unit tests.
///
/// # Returns
/// Baseline Wasm [`DriverToolchainPaths`].
pub(super) fn sample_wasm_toolchain() -> DriverToolchainPaths {
    DriverToolchainPaths {
        stdlib_src_dir: PathBuf::from("/w/stdlib"),
        rt_include_dir: PathBuf::from("/w/include"),
        libolang_rt_path: PathBuf::from("/w/lib/wasm32-wasip1/libolang_rt.a"),
        cache_root_dir: PathBuf::from("/w/cache"),
        cc_bin: PathBuf::from("/llvm/bin/clang"),
        ar_bin: PathBuf::from("/llvm/bin/llvm-ar"),
        c_compiler: (CCompilerFlavor::WasiClang, PathBuf::from("/llvm/bin/clang")),
        archiver: (
            StaticArchiverFlavor::LlvmAr,
            PathBuf::from("/llvm/bin/llvm-ar"),
        ),
        linker: (
            NativeLinkerFlavor::WasmLd,
            PathBuf::from("/llvm/bin/wasm-ld"),
        ),
        msvc_lib_dirs: Vec::new(),
        msvc_include_dirs: Vec::new(),
        msvc_profile_rt_lib: None,
        wasm_ld_bin: Some(PathBuf::from("/llvm/bin/wasm-ld")),
        clang_resource_include_dir: Some(PathBuf::from("/llvm/lib/clang/23/include")),
        wasi_crt: WasiCrtArtifacts {
            wasi_sysroot_dir: Some(PathBuf::from("/wasi-sysroot")),
            crt1_command_obj: Some(PathBuf::from(
                "/wasi-sysroot/lib/wasm32-wasip1/crt1-command.o",
            )),
            crt1_reactor_obj: Some(PathBuf::from(
                "/wasi-sysroot/lib/wasm32-wasip1/crt1-reactor.o",
            )),
            libc_archive: Some(PathBuf::from("/wasi-sysroot/lib/wasm32-wasip1/libc.a")),
        },
        wasm_opt_bin: Some(PathBuf::from("/bin/wasm-opt")),
        wasm2wat_bin: Some(PathBuf::from("/bin/wasm2wat")),
        wasm_tools_bin: Some(PathBuf::from("/bin/wasm-tools")),
        wasi_adapter_wasm: Some(PathBuf::from(
            "/w/lib/wasm32-wasip2/wasi_snapshot_preview1.command.wasm",
        )),
    }
}

/// Exercises all derived traits (`Clone`, `Copy`, `Debug`, `Default`, `PartialEq`, `Eq`, `Hash`, `Ord`) on Phase W6 types.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
#[test]
fn phase_w6_derived_traits_and_domain_types_covered() -> OlangResult<()> {
    let c0 = CStubRequirement::default();
    let c1 = c0;
    let c2 = CStubRequirement::RequiresCCompiler;
    check(
        c0 == c1 && c0 != c2 && hash_one(&c0) != hash_one(&c2) && !format!("{c2:?}").is_empty(),
        "CStubRequirement derived traits",
    )?;

    let crt_def = WasiCrtArtifacts::default();
    let tc = sample_wasm_toolchain();
    let crt_full = tc.wasi_crt.clone();
    check(
        crt_def == crt_def.clone()
            && crt_def != crt_full
            && !format!("{crt_full:?}").is_empty()
            && crt_def
                .crt1_for_exec_model(WasmExecModel::Command)
                .is_none()
            && crt_full
                .crt1_for_exec_model(WasmExecModel::Command)
                .is_some()
            && crt_full
                .crt1_for_exec_model(WasmExecModel::Reactor)
                .is_some(),
        "WasiCrtArtifacts derived traits and crt1_for_exec_model",
    )?;
    let mut crt_no_cmd = crt_full.clone();
    crt_no_cmd.crt1_command_obj = None;
    let mut crt_no_react = crt_full;
    crt_no_react.crt1_reactor_obj = None;
    check(
        crt_no_cmd
            .crt1_for_exec_model(WasmExecModel::Command)
            .is_none()
            && crt_no_react
                .crt1_for_exec_model(WasmExecModel::Reactor)
                .is_none(),
        "WasiCrtArtifacts missing crt1_command and crt1_reactor branches",
    )?;

    verify_enum_and_struct_derives(&tc)
}

/// Exercises derived traits on CLI, bindings, post-link, and resolved-toolchain structs/enums.
///
/// # Arguments
/// * `tc` - Sample [`DriverToolchainPaths`].
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn verify_enum_and_struct_derives(tc: &DriverToolchainPaths) -> OlangResult<()> {
    let ep0 = WasmExportPolicy::default();
    let ep1 = WasmExportPolicy::ExportAll;
    let ds0 = WasmDwarfSplitMode::default();
    let ds1 = WasmDwarfSplitMode::SplitDebugFile;
    let wm0 = WasmWatEmitMode::default();
    let wm1 = WasmWatEmitMode::EmitWat;
    let sc0 = WasmStripCoordination::StripInLinker;
    let sc1 = WasmStripCoordination::DeferStripToPostLink;
    let sc2 = WasmStripCoordination::CorePreAsyncifyForComponent;
    let ac0 = AsyncifyImportCheck::AllowPreOptimization;
    let ac1 = AsyncifyImportCheck::ForbidRemaining;
    let sl0 = StdlibLinkMode::default();
    let sl1 = StdlibLinkMode::NoStdlib;
    let df0 = DebugFlagOrigin::default();
    let df1 = DebugFlagOrigin::AutoFromDashG;
    let cl0 = CompanionLibrary::Unix;
    let cl1 = CompanionLibrary::RuntimeEvents;
    check(
        ep0 == clone_via_generic(&ep0)
            && ep0 != ep1
            && ds0 == clone_via_generic(&ds0)
            && ds0 != ds1
            && wm0 == clone_via_generic(&wm0)
            && wm0 != wm1
            && sc0 == clone_via_generic(&sc0)
            && sc0 != sc1
            && sc1 != sc2
            && ac0 == clone_via_generic(&ac0)
            && ac0 != ac1
            && sl0 == clone_via_generic(&sl0)
            && sl0 != sl1
            && df0 == clone_via_generic(&df0)
            && df0 != df1
            && cl0 < cl1
            && cl0.partial_cmp(&cl1).is_some()
            && hash_one(&ep1) != 0
            && hash_one(&ds1) != 0
            && hash_one(&wm1) != 0
            && hash_one(&sc2) != 0
            && hash_one(&ac1) != 0
            && hash_one(&sl1) != 0
            && hash_one(&df1) != 0
            && hash_one(&cl1) != 0
            && !format!("{ep1:?}{ds1:?}{wm1:?}{sc2:?}{ac1:?}{sl1:?}{df1:?}{cl1:?}").is_empty(),
        "Phase W6 enum derived traits",
    )?;

    let eb0 = EmittedWasmBindings::default();
    let mut eb1 = eb0.clone();
    eb1.wit_path = Some(PathBuf::from("a.wit"));
    let insp0 = WasmBinaryInspection::default();
    let mut insp1 = insp0.clone();
    insp1.is_component = true;
    let rtc = ResolvedWasmToolchain {
        wasm_ld_bin: PathBuf::from("wasm-ld"),
        wasm_component_ld_bin: None,
        linker: tc.linker.clone(),
        archiver: tc.archiver.clone(),
        c_compiler: Some(tc.c_compiler.clone()),
        clang_resource_include_dir: None,
        wasi_crt: tc.wasi_crt.clone(),
        wasm_opt_bin: None,
        wasm2wat_bin: None,
        wasm_tools_bin: None,
        wasi_adapter_wasm: None,
    };
    let mut rtc2 = rtc.clone();
    rtc2.wasm_ld_bin = PathBuf::from("other-wasm-ld");
    check(
        eb0 == eb0.clone()
            && eb0 != eb1
            && insp0 == insp0.clone()
            && insp0 != insp1
            && rtc == rtc.clone()
            && rtc != rtc2
            && !format!("{eb1:?}{insp1:?}{rtc:?}").is_empty(),
        "Phase W6 struct derived traits",
    )
}

/// Covers all `WebAssembly` CLI flags, memory bounds validations, and rejection branches in `cli.rs`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn phase_w6_cli_flags_and_memory_bounds_covered() -> OlangResult<()> {
    let cmd = OlangDriverCommand::parse(&cli_vec(&[
        "--target",
        "wasm32-wasip1",
        "-g",
        "--wasm-exec-model=reactor",
        "--wasm-stack-size=131072",
        "--wasm-initial-memory=262144",
        "--wasm-max-memory=524288",
        "--wasm-export=foo",
        "--wasm-export",
        "bar",
        "--wasm-export=foo",
        "--wasm-export-all",
        "--wasm-opt",
        "--wasm-opt=O4",
        "--wasm-effects=asyncify",
        "--wasm-eh=asyncify",
        "--wasm-relaxed-simd",
        "--wasm-split-dwarf",
        "--emit-js",
        "--emit-wit",
        "--emit-wat",
        "--wasi-sysroot=/sysroot",
        "pre.wasm",
        "iface.wit",
        "app.ml",
    ]))?;
    let OlangDriverCommand::Compile(a) = cmd else {
        return check(false, "expected Compile");
    };
    let wasip1 = TargetTriple::new("wasm32-wasip1")?;
    let bounds = a.effective_wasm_memory_bounds(&wasip1)?;
    check(
        a.debug_info == DebugInfoMode::DwarfLineTables
            && a.effective_wasm_exec_model(&wasip1) == WasmExecModel::Reactor
            && a.wasm_stack_bytes.bytes() == 131_072
            && bounds.initial().map(olang_types::WasmPageCount::byte_len) == Some(262_144)
            && bounds.maximum().map(olang_types::WasmPageCount::byte_len) == Some(524_288)
            && bounds.sharing() == WasmMemorySharing::Unshared
            && a.wasm_exports == vec![String::from("foo"), String::from("bar")]
            && a.wasm_export_policy == WasmExportPolicy::ExportAll
            && a.wasm_opt_mode == WasmOptMode::O4
            && a.wasm_fiber_mode == WasmFiberMode::AlwaysAsyncify
            && a.wasm_eh_mode == WasmEhMode::AsyncifyUnwind
            && a.cpu_policy == TargetCpuPolicy::WasmRelaxedSimd
            && a.wasm_dwarf_mode == WasmDwarfSplitMode::SplitDebugFile
            && a.wasm_bindings_mode == WasmBindingsMode::EsmTypeScriptAndWit
            && a.wasm_wat_mode == WasmWatEmitMode::EmitWat
            && a.wasi_sysroot == Some(PathBuf::from("/sysroot"))
            && matches!(a.inputs.first(), Some(DriverInput::NativeObject(_)))
            && matches!(a.inputs.get(1), Some(DriverInput::WitInterface(_))),
        "full WebAssembly CLI surface parsed",
    )?;
    verify_wasm_cli_alt_forms_and_errors()
}

/// Covers space-separated CLI forms, `WasiPreview1Threads` memory defaults, and CLI error cases.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_wasm_cli_alt_forms_and_errors() -> OlangResult<()> {
    let cmd2 = OlangDriverCommand::parse(&cli_vec(&[
        "-mexec-model=command",
        "--wasm-exec-model",
        "reactor",
        "--wasm-stack-size",
        "65536",
        "--wasm-initial-memory",
        "131072",
        "--wasm-max-memory",
        "262144",
        "--no-wasm-opt",
        "--wasm-effects",
        "wasmfx",
        "--wasm-eh",
        "native",
        "-march=wasm-simd128",
        "-march=wasm-relaxed-simd",
        "--emit-bindings",
        "--wasi-sysroot",
        "/sr2",
        "a.ml",
    ]))?;
    let OlangDriverCommand::Compile(a2) = cmd2 else {
        return check(false, "expected Compile");
    };
    let threads_t = TargetTriple::new("wasm32-wasip1-threads")?;
    let free_t = TargetTriple::new("wasm32-unknown-unknown")?;
    let cmd_def = OlangDriverCommand::parse(&cli_vec(&["a.ml"]))?;
    let OlangDriverCommand::Compile(adef) = cmd_def else {
        return check(false, "expected Compile");
    };
    let th_bounds = adef.effective_wasm_memory_bounds(&threads_t)?;
    check(
        a2.wasm_opt_mode == WasmOptMode::Disabled
            && a2.wasm_fiber_mode == WasmFiberMode::WasmFxCont
            && a2.wasm_eh_mode == WasmEhMode::NativeWasmTag
            && a2.cpu_policy == TargetCpuPolicy::WasmRelaxedSimd
            && a2.wasm_bindings_mode == WasmBindingsMode::EsmAndTypeScript
            && adef.effective_wasm_exec_model(&free_t) == WasmExecModel::Reactor
            && adef.effective_wasm_exec_model(&threads_t) == WasmExecModel::Command
            && th_bounds.sharing() == WasmMemorySharing::SharedThreads
            && th_bounds
                .initial()
                .map(olang_types::WasmPageCount::byte_len)
                == Some(16_777_216)
            && th_bounds
                .maximum()
                .map(olang_types::WasmPageCount::byte_len)
                == Some(268_435_456),
        "space-separated Wasm flags and WasiPreview1Threads shared memory defaults",
    )?;

    for bad in [
        &["--wasm-exec-model=bad", "a.ml"][..],
        &["--wasm-exec-model"],
        &["--wasm-initial-memory=abc", "a.ml"],
        &["--wasm-initial-memory=100", "a.ml"],
        &["--wasm-initial-memory=65536", "a.ml"],
        &[
            "--wasm-max-memory=65536",
            "--wasm-initial-memory=131072",
            "a.ml",
        ],
        &["--wasm-max-memory"],
        &["--wasm-stack-size=123", "a.ml"],
        &["--wasm-export=   ", "a.ml"],
        &["--wasm-export"],
        &["--wasm-opt=bad", "a.ml"],
        &["--wasm-effects=bad", "a.ml"],
        &["--wasm-eh=bad", "a.ml"],
        &["--wasi-sysroot=  ", "a.ml"],
        &["--wasi-sysroot"],
    ] {
        check(
            OlangDriverCommand::parse(&cli_vec(bad)).is_err(),
            "invalid WebAssembly CLI flag rejected",
        )?;
    }
    Ok(())
}

/// Covers `discover_rustc_sysroot`, `resolve_wasm_ld`, `resolve_wasm_component_ld`, and `resolve_llvm_ar`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn phase_w6_wasm_toolchain_discovery_all_branches() -> OlangResult<()> {
    let vfs = InMemoryFs::new();
    let runner = RecordedProcessRunner::new();
    vfs.create_dir_all(Path::new("/explicit_sr"))?;
    vfs.create_dir_all(Path::new("/rust_sr"))?;
    vfs.write_bytes(Path::new("/explicit_sr/lib/ok"), b"1")?;
    let env_exp = BTreeMap::from([(
        String::from("olang_rustc_sysroot"),
        String::from(" /explicit_sr "),
    )]);
    check(
        discover_rustc_sysroot(&env_exp, &vfs, &runner) == Some(PathBuf::from("/explicit_sr")),
        "case-insensitive OLANG_RUSTC_SYSROOT hit",
    )?;

    vfs.write_bytes(Path::new("/home/u/.cargo/bin/rustc"), b"bin")?;
    vfs.write_bytes(
        Path::new("/rust_sr/lib/rustlib/x86_64-unknown-linux-gnu/bin/llvm-ar"),
        b"ar",
    )?;
    vfs.write_bytes(
        Path::new("/rust_sr/lib/rustlib/x86_64-unknown-linux-gnu/bin/gcc-ld/wasm-ld"),
        b"ld",
    )?;
    vfs.write_bytes(
        Path::new("/rust_sr/lib/rustlib/x86_64-unknown-linux-gnu/bin/wasm-component-ld"),
        b"cld",
    )?;
    let env_miss_sr = BTreeMap::from([
        (
            String::from("OLANG_RUSTC_SYSROOT"),
            String::from("/missing"),
        ),
        (String::from("RUSTC"), String::from("/missing/rustc")),
        (String::from("USERPROFILE"), String::from("/home/u")),
    ]);
    // 1) Exhausted runner -> Err -> None; 2) non-zero exit -> None; 3) empty stdout -> None;
    // 4) missing path -> None; 5) valid /rust_sr -> Some!
    check(
        discover_rustc_sysroot(&env_miss_sr, &vfs, &runner).is_none(),
        "rustc spawn err -> None",
    )?;
    runner.push_response(Ok(fail_cmd_out("err")));
    runner.push_response(Ok(ok_cmd_out("   \n")));
    runner.push_response(Ok(ok_cmd_out("/nonexistent_sr\n")));
    runner.push_response(Ok(ok_cmd_out("/rust_sr\n")));
    check(
        discover_rustc_sysroot(&env_miss_sr, &vfs, &runner).is_none()
            && discover_rustc_sysroot(&env_miss_sr, &vfs, &runner).is_none()
            && discover_rustc_sysroot(&env_miss_sr, &vfs, &runner).is_none()
            && discover_rustc_sysroot(&env_miss_sr, &vfs, &runner)
                == Some(PathBuf::from("/rust_sr")),
        "discover_rustc_sysroot all runner response branches",
    )?;

    let env_no_rustc = BTreeMap::new();
    check(
        discover_rustc_sysroot(&env_no_rustc, &vfs, &runner).is_none(),
        "no rustc anywhere -> None",
    )?;
    vfs.write_bytes(Path::new("/custom/rustc"), b"bin")?;
    let env_custom_rustc = BTreeMap::from([(String::from("RUSTC"), String::from("/custom/rustc"))]);
    runner.push_response(Ok(ok_cmd_out("/rust_sr")));
    check(
        discover_rustc_sysroot(&env_custom_rustc, &vfs, &runner) == Some(PathBuf::from("/rust_sr")),
        "RUSTC direct path hit",
    )?;

    verify_wasm_ld_ar_and_component_ld_probing(&vfs)
}

/// Covers `wasm-ld`, `wasm-component-ld`, `llvm-ar`, WASI CRT, `clang`, and `Binaryen` discovery paths.
///
/// # Arguments
/// * `vfs` - Seeded [`InMemoryFs`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_wasm_ld_ar_and_component_ld_probing(vfs: &InMemoryFs) -> OlangResult<()> {
    let wasip1 = TargetTriple::new("wasm32-wasip1")?;
    let wasip2 = TargetTriple::new("wasm32-wasip2")?;
    let empty_fs = InMemoryFs::new();
    let empty_env = BTreeMap::new();
    let req_empty = WasmDiscoveryRequest {
        target_triple: &wasip1,
        exe_hint: None,
        repo_or_sdk_root: None,
        wasi_sysroot_override: None,
        exec_model: WasmExecModel::Command,
        c_stub_req: CStubRequirement::NoCStubs,
        env: &empty_env,
    };
    check(
        resolve_wasm_ld(&req_empty, &[], &empty_fs).is_err()
            && resolve_llvm_ar(&req_empty, &[], &empty_fs).is_err()
            && resolve_wasm_component_ld(&req_empty, &[], &empty_fs)?.is_none(),
        "missing wasm-ld/llvm-ar error and optional component-ld on wasip1",
    )?;
    let req_p2_empty = WasmDiscoveryRequest {
        target_triple: &wasip2,
        ..req_empty
    };
    check(
        resolve_wasm_component_ld(&req_p2_empty, &[], &empty_fs).is_err(),
        "missing wasm-component-ld errors on wasm32-wasip2",
    )?;

    let host_bins = vec![PathBuf::from(
        "/rust_sr/lib/rustlib/x86_64-unknown-linux-gnu/bin",
    )];
    let env_fallthrough = BTreeMap::from([
        (String::from("OLANG_WASM_LD"), String::from("/no/wasm-ld")),
        (
            String::from("OLANG_WASM_COMPONENT_LD"),
            String::from("/no/wasm-component-ld"),
        ),
        (
            String::from("MLIR_SYS_230_PREFIX"),
            String::from("/no_llvm"),
        ),
        (String::from("WASI_SDK_PATH"), String::from("/no_wasi_sdk")),
        (String::from("PATH"), String::from("/no_bin1:/no_bin2")),
    ]);
    let req_rustlib = WasmDiscoveryRequest {
        target_triple: &wasip2,
        exe_hint: Some(Path::new("/no_exe/bin/olang")),
        repo_or_sdk_root: Some(Path::new("/repo")),
        wasi_sysroot_override: None,
        exec_model: WasmExecModel::Command,
        c_stub_req: CStubRequirement::NoCStubs,
        env: &env_fallthrough,
    };
    check(
        resolve_wasm_ld(&req_rustlib, &host_bins, vfs)?
            == Path::new("/rust_sr/lib/rustlib/x86_64-unknown-linux-gnu/bin/gcc-ld/wasm-ld")
            && resolve_wasm_component_ld(&req_rustlib, &host_bins, vfs)?
                == Some(PathBuf::from(
                    "/rust_sr/lib/rustlib/x86_64-unknown-linux-gnu/bin/wasm-component-ld",
                ))
            && resolve_llvm_ar(&req_rustlib, &host_bins, vfs)?
                == Path::new("/rust_sr/lib/rustlib/x86_64-unknown-linux-gnu/bin/llvm-ar"),
        "rustlib sysroot fallback for wasm-ld, wasm-component-ld, and llvm-ar",
    )?;

    verify_wasm_explicit_env_wasi_crt_and_clang()
}

/// Covers explicit `OLANG_WASM_LD`, `.exe` suffixes, WASI sysroot/CRT tiers, `clang` resource dir, and `wasip2` adapters.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_wasm_explicit_env_wasi_crt_and_clang() -> OlangResult<()> {
    let vfs = InMemoryFs::new();
    let runner = RecordedProcessRunner::new();
    vfs.write_bytes(Path::new("/ov/wasm-ld.exe"), b"MZ")?;
    vfs.write_bytes(Path::new("/ov/wasm-component-ld.exe"), b"MZ")?;
    vfs.write_bytes(Path::new("/sdk/bin/llvm-ar.exe"), b"MZ")?;
    vfs.write_bytes(Path::new("/sdk/bin/clang.exe"), b"MZ")?;
    vfs.create_dir_all(Path::new("/sdk/share/wasi-sysroot"))?;
    vfs.write_bytes(Path::new("/sdk/share/wasi-sysroot/include/wasi.h"), b"h")?;
    vfs.write_bytes(
        Path::new("/sdk/share/wasi-sysroot/lib/wasm32-wasip1/libc.a"),
        b"a",
    )?;
    vfs.write_bytes(
        Path::new("/sdk/share/wasi-sysroot/lib/wasm32-wasip1/crt1-command.o"),
        b"o",
    )?;
    vfs.write_bytes(
        Path::new("/sdk/share/wasi-sysroot/lib/wasm32-wasip1/crt1-reactor.o"),
        b"o",
    )?;
    vfs.write_bytes(Path::new("/bin_root/bin/wasm-opt"), b"opt")?;
    vfs.write_bytes(Path::new("/exe_dir/wasm2wat"), b"w2w")?;
    vfs.write_bytes(Path::new("/exe_dir/wasm-tools"), b"wt")?;
    vfs.write_bytes(
        Path::new("/repo/lib/wasm32-wasip2/wasi_snapshot_preview1.reactor.wasm"),
        b"\0asm",
    )?;

    let env = BTreeMap::from([
        (
            String::from("OLANG_WASM_LD"),
            String::from("/ov/wasm-ld.exe"),
        ),
        (
            String::from("OLANG_WASM_COMPONENT_LD"),
            String::from("/ov/wasm-component-ld.exe"),
        ),
        (String::from("WASI_SDK_PATH"), String::from("/sdk")),
        (String::from("BINARYEN_ROOT"), String::from("/bin_root")),
        (String::from("PATH"), String::from("/exe_dir")),
    ]);
    let legacy_wasi = TargetTriple::new("wasm32-wasi")?;
    let wasip2 = TargetTriple::new("wasm32-wasip2")?;
    let free = TargetTriple::new("wasm32-unknown-unknown")?;

    let tc_wasi = resolve_wasm_toolchain(
        &WasmDiscoveryRequest {
            target_triple: &legacy_wasi,
            exe_hint: Some(Path::new("/app/bin/olang")),
            repo_or_sdk_root: Some(Path::new("/repo")),
            wasi_sysroot_override: None,
            exec_model: WasmExecModel::Command,
            c_stub_req: CStubRequirement::RequiresCCompiler,
            env: &env,
        },
        &vfs,
        &runner,
    )?;
    let tc_p2 = resolve_wasm_toolchain(
        &WasmDiscoveryRequest {
            target_triple: &wasip2,
            exe_hint: Some(Path::new("/app/bin/olang")),
            repo_or_sdk_root: Some(Path::new("/repo")),
            wasi_sysroot_override: Some(Path::new("/sdk/share/wasi-sysroot")),
            exec_model: WasmExecModel::Reactor,
            c_stub_req: CStubRequirement::NoCStubs,
            env: &env,
        },
        &vfs,
        &runner,
    )?;
    check(
        tc_wasi.linker == (NativeLinkerFlavor::WasmLd, PathBuf::from("/ov/wasm-ld.exe"))
            && tc_wasi.c_compiler
                == Some((
                    CCompilerFlavor::WasiClang,
                    PathBuf::from("/sdk/bin/clang.exe"),
                ))
            && tc_wasi.wasi_crt.libc_archive.is_some()
            && tc_p2.linker.0 == NativeLinkerFlavor::WasmComponentLd
            && tc_p2.wasi_adapter_wasm.is_some()
            && tc_p2.wasm_opt_bin == Some(PathBuf::from("/bin_root/bin/wasm-opt"))
            && tc_p2.wasm2wat_bin == Some(PathBuf::from("/exe_dir/wasm2wat"))
            && tc_p2.wasm_tools_bin == Some(PathBuf::from("/exe_dir/wasm-tools")),
        "explicit env overrides, wasm32-wasi -> wasip1 sysroot fallback, WasiClang, and wasip2 adapter",
    )?;

    verify_freestanding_clang_and_sysroot_errors(&free, &wasip2)
}

/// Covers `FreestandingWasmClang` resource-include branches, missing `clang` error, and missing `--wasi-sysroot` error.
///
/// # Arguments
/// * `free` - `wasm32-unknown-unknown` [`TargetTriple`].
/// * `wasip2` - `wasm32-wasip2` [`TargetTriple`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_freestanding_clang_and_sysroot_errors(
    free: &TargetTriple,
    wasip2: &TargetTriple,
) -> OlangResult<()> {
    let vfs = InMemoryFs::new();
    let runner = RecordedProcessRunner::new();
    let empty_env = BTreeMap::new();
    let bad_sr_req = WasmDiscoveryRequest {
        target_triple: wasip2,
        exe_hint: None,
        repo_or_sdk_root: None,
        wasi_sysroot_override: Some(Path::new("/does_not_exist")),
        exec_model: WasmExecModel::Command,
        c_stub_req: CStubRequirement::RequiresCCompiler,
        env: &empty_env,
    };
    check(
        discover_wasi_crt_and_sysroot(&bad_sr_req, None, &vfs).is_err()
            && resolve_wasm_c_compiler(&bad_sr_req, None, &vfs, &runner).is_err(),
        "missing explicit --wasi-sysroot and missing required clang error",
    )?;

    // Fast `<prefix>/lib/clang/23/include` hit:
    vfs.write_bytes(Path::new("/llvm23/bin/clang-23"), b"ELF")?;
    vfs.write_bytes(Path::new("/llvm23/lib/clang/23/include/stdint.h"), b"h")?;
    let env_fast = BTreeMap::from([(String::from("MLIR_SYS_230_PREFIX"), String::from("/llvm23"))]);
    let req_fast = WasmDiscoveryRequest {
        target_triple: free,
        exe_hint: None,
        repo_or_sdk_root: None,
        wasi_sysroot_override: None,
        exec_model: WasmExecModel::Reactor,
        c_stub_req: CStubRequirement::RequiresCCompiler,
        env: &env_fast,
    };
    let (cc_fast, inc_fast) = resolve_wasm_c_compiler(&req_fast, None, &vfs, &runner)?;
    check(
        cc_fast
            == Some((
                CCompilerFlavor::FreestandingWasmClang,
                PathBuf::from("/llvm23/bin/clang-23"),
            ))
            && inc_fast == Some(PathBuf::from("/llvm23/lib/clang/23/include"))
            && discover_wasi_crt_and_sysroot(&req_fast, None, &vfs)?
                .libc_archive
                .is_none(),
        "fast <prefix>/lib/clang/23/include hit and WasmFreestanding zero libc",
    )?;

    // Subprocess `clang --print-resource-dir` branches (using root `/clang` so parent.parent is None):
    let vfs_root_cc = InMemoryFs::new();
    vfs_root_cc.write_bytes(Path::new("/clang"), b"ELF")?;
    vfs_root_cc.write_bytes(Path::new("/res_ok/include/stddef.h"), b"h")?;
    let env_root = BTreeMap::from([(String::from("PATH"), String::from("/"))]);
    let req_root = WasmDiscoveryRequest {
        env: &env_root,
        ..req_fast
    };
    // 1) exhausted -> None; 2) non-zero -> None; 3) empty -> None; 4) missing dir -> None; 5) valid -> Some!
    check(
        resolve_wasm_c_compiler(&req_root, None, &vfs_root_cc, &runner)?
            .1
            .is_none(),
        "clang --print-resource-dir spawn error -> None",
    )?;
    runner.push_response(Ok(fail_cmd_out("err")));
    runner.push_response(Ok(ok_cmd_out("  ")));
    runner.push_response(Ok(ok_cmd_out("/res_missing\n")));
    runner.push_response(Ok(ok_cmd_out("/res_ok\n")));
    check(
        resolve_wasm_c_compiler(&req_root, None, &vfs_root_cc, &runner)?
            .1
            .is_none()
            && resolve_wasm_c_compiler(&req_root, None, &vfs_root_cc, &runner)?
                .1
                .is_none()
            && resolve_wasm_c_compiler(&req_root, None, &vfs_root_cc, &runner)?
                .1
                .is_none()
            && resolve_wasm_c_compiler(&req_root, None, &vfs_root_cc, &runner)?.1
                == Some(PathBuf::from("/res_ok/include")),
        "clang --print-resource-dir subprocess fallback branches",
    )?;

    let (b_opt, _, _) = discover_binaryen_and_wat_tools(&req_root, &vfs_root_cc);
    let _ = b_opt;
    Ok(())
}

/// Covers `.mjs`, `.d.ts`, and `.wit` host bindings generation, collision checks, and `doc_audit` verification.
///
/// # Errors
/// Returns [`OlangError`] on failure or `doc_audit` violation.
#[test]
fn phase_w6_wasm_bindings_mjs_dts_wit_and_doc_audit_covered() -> OlangResult<()> {
    let free = TargetTriple::new("wasm32-unknown-unknown")?;
    let wasip1 = TargetTriple::new("wasm32-wasip1")?;
    let threads = TargetTriple::new("wasm32-wasip1-threads")?;
    let wasip2 = TargetTriple::new("wasm32-wasip2")?;
    let linux = TargetTriple::new("x86_64-unknown-linux-gnu")?;
    check(
        wasm_profile_label(&free) == "wasm32-unknown-unknown"
            && wasm_profile_label(&wasip1) == "wasm32-wasip1"
            && wasm_profile_label(&threads) == "wasm32-wasip1-threads"
            && wasm_profile_label(&wasip2) == "wasm32-wasip2"
            && wasm_profile_label(&linux) == "native-non-wasm"
            && merge_wasm_module_bindings(&[], Path::new("a.wasm"), &free)?.unit_name
                == "OlangModule",
        "wasm_profile_label and empty merge_wasm_module_bindings",
    )?;

    let spec_a = sample_rich_bindings_spec_a();
    let spec_b = sample_rich_bindings_spec_b();
    let bytes_imp_spec = WasmModuleBindingsSpec {
        unit_name: String::from("BytesImp"),
        exports: Vec::new(),
        imports: vec![WasmImportSpec {
            ocaml_name: String::from("put_buf"),
            c_symbol: String::from("c_put_buf"),
            import_module: String::from("env"),
            import_name: String::from("put_buf"),
            params: vec![WasmParamSpec {
                name: String::from("buf"),
                kind: WasmAbiValueKind::Bytes,
            }],
            return_kind: WasmAbiValueKind::Unit,
        }],
    };
    check(
        collect_wasm_extra_exports(&[]).is_empty()
            && collect_wasm_extra_exports(&[spec_a.clone(), spec_b.clone()])
                .contains(&String::from("olang_wasm_alloc_ocaml_string"))
            && collect_wasm_extra_exports(&[bytes_imp_spec])
                .contains(&String::from("olang_wasm_alloc")),
        "collect_wasm_extra_exports covers exports, imports, String, Bytes, and empty bindings",
    )?;
    let merged =
        merge_wasm_module_bindings(&[spec_a.clone(), spec_b], Path::new("demo.wasm"), &free)?;

    // Duplicate export & conflicting import errors:
    let mut dup_exp = WasmModuleBindingsSpec {
        unit_name: String::from("Dup"),
        exports: vec![
            spec_a
                .exports
                .first()
                .cloned()
                .unwrap_or_else(|| WasmExportSpec {
                    ocaml_name: String::from("f"),
                    export_name: String::from("add_i63"),
                    params: Vec::new(),
                    return_kind: WasmAbiValueKind::Unit,
                }),
        ],
        imports: Vec::new(),
    };
    check(
        merge_wasm_module_bindings(
            &[spec_a.clone(), dup_exp.clone()],
            Path::new("a.wasm"),
            &free,
        )
        .is_err(),
        "duplicate [@@wasm_export] rejected",
    )?;
    dup_exp.exports.clear();
    dup_exp.imports.push(WasmImportSpec {
        ocaml_name: String::from("h"),
        c_symbol: String::from("h"),
        import_module: String::from("exports"),
        import_name: String::from("log_msg"),
        params: Vec::new(),
        return_kind: WasmAbiValueKind::Int32,
    });
    check(
        merge_wasm_module_bindings(&[spec_a, dup_exp], Path::new("a.wasm"), &free).is_err(),
        "conflicting [@@wasm_import] signature rejected",
    )?;
    verify_emitted_bindings_files_and_doc_audit(&merged, &free, &wasip2)
}

/// Emits `.mjs`, `.d.ts`, and `.wit` files across all [`WasmBindingsMode`]s and runs `olang-quality` audits.
///
/// # Arguments
/// * `merged` - Merged [`WasmModuleBindingsSpec`].
/// * `free` - `wasm32-unknown-unknown` triple.
/// * `wasip2` - `wasm32-wasip2` triple.
///
/// # Errors
/// Returns [`OlangError`] on failure or `doc_audit` violation.
fn verify_emitted_bindings_files_and_doc_audit(
    merged: &WasmModuleBindingsSpec,
    free: &TargetTriple,
    wasip2: &TargetTriple,
) -> OlangResult<()> {
    let vfs = InMemoryFs::new();
    let merged_slice = std::slice::from_ref(merged);
    check(
        emit_wasm_host_bindings(
            merged_slice,
            Path::new("/out/demo.wasm"),
            WasmBindingsMode::Disabled,
            free,
            &vfs,
        )? == EmittedWasmBindings::default(),
        "WasmBindingsMode::Disabled writes zero files",
    )?;
    let _ = emit_wasm_host_bindings(
        merged_slice,
        Path::new("/out/only_js.wasm"),
        WasmBindingsMode::EsmAndTypeScript,
        free,
        &vfs,
    )?;
    let _ = emit_wasm_host_bindings(
        merged_slice,
        Path::new("/out/only_wit.wasm"),
        WasmBindingsMode::WitOnly,
        wasip2,
        &vfs,
    )?;
    let emitted = emit_wasm_host_bindings(
        merged_slice,
        Path::new("/out/demo.wasm"),
        WasmBindingsMode::EsmTypeScriptAndWit,
        free,
        &vfs,
    )?;
    let mjs = vfs.read_to_string(&emitted.mjs_path.unwrap_or_default())?;
    let dts = vfs.read_to_string(&emitted.dts_path.unwrap_or_default())?;
    let wit = vfs.read_to_string(&emitted.wit_path.unwrap_or_default())?;

    // Audit 100% SPDX + JSDoc + TSDoc + WIT doc coverage directly via `olang-quality`!
    let spdx_fs = InMemoryFs::new();
    spdx_fs.write_bytes(Path::new("/b/demo.mjs"), mjs.as_bytes())?;
    spdx_fs.write_bytes(Path::new("/b/demo.d.ts"), dts.as_bytes())?;
    spdx_fs.write_bytes(Path::new("/b/demo.wit"), wit.as_bytes())?;
    let _ = audit_workspace_spdx(Path::new("/b"), &spdx_fs)?;
    audit_js_ts_module_source(Path::new("demo.mjs"), &mjs)?;
    audit_js_ts_module_source(Path::new("demo.d.ts"), &dts)?;
    audit_wit_source(Path::new("demo.wit"), &wit)?;

    let empty_wit = generate_wit_source(&WasmModuleBindingsSpec::default(), "---");
    audit_wit_source(Path::new("empty.wit"), &empty_wit)?;
    let _ = generate_esm_mjs_source(&WasmModuleBindingsSpec::default(), "q\"\\\n\r\t.wasm");
    let _ = generate_typescript_dts_source(&WasmModuleBindingsSpec::default(), "a.wasm");
    check(
        sanitize_wit_ident("123Type", "fb") == "x123-type"
            && sanitize_wit_ident("func", "fb") == "fn-func"
            && sanitize_wit_ident("...", "fb") == "fb",
        "sanitize_wit_ident edge cases",
    )
}

/// Builds the first rich [`WasmModuleBindingsSpec`] fixture covering all [`WasmAbiValueKind`] variants.
///
/// # Returns
/// Populated [`WasmModuleBindingsSpec`].
fn sample_rich_bindings_spec_a() -> WasmModuleBindingsSpec {
    WasmModuleBindingsSpec {
        unit_name: String::from("UnitA"),
        exports: vec![
            WasmExportSpec {
                ocaml_name: String::from("add_i63"),
                export_name: String::from("add_i63"),
                params: vec![
                    WasmParamSpec {
                        name: String::from("class"),
                        kind: WasmAbiValueKind::Int63,
                    },
                    WasmParamSpec {
                        name: String::from("_hidden"),
                        kind: WasmAbiValueKind::Int32,
                    },
                    WasmParamSpec {
                        name: String::from("arg0"),
                        kind: WasmAbiValueKind::Int64,
                    },
                    WasmParamSpec {
                        name: String::from("fVal"),
                        kind: WasmAbiValueKind::Float64,
                    },
                ],
                return_kind: WasmAbiValueKind::Int63,
            },
            WasmExportSpec {
                ocaml_name: String::from("greet"),
                export_name: String::from("greet-str"),
                params: vec![
                    WasmParamSpec {
                        name: String::from("msg"),
                        kind: WasmAbiValueKind::String,
                    },
                    WasmParamSpec {
                        name: String::from("msg"),
                        kind: WasmAbiValueKind::Bool,
                    },
                ],
                return_kind: WasmAbiValueKind::String,
            },
            WasmExportSpec {
                ocaml_name: String::from("echo_bytes"),
                export_name: String::from("type"),
                params: vec![
                    WasmParamSpec {
                        name: String::from("buf"),
                        kind: WasmAbiValueKind::Bytes,
                    },
                    WasmParamSpec {
                        name: String::new(),
                        kind: WasmAbiValueKind::Unit,
                    },
                    WasmParamSpec {
                        name: String::from("poly"),
                        kind: WasmAbiValueKind::TaggedValue,
                    },
                ],
                return_kind: WasmAbiValueKind::Bytes,
            },
        ],
        imports: vec![WasmImportSpec {
            ocaml_name: String::from("log_msg"),
            c_symbol: String::from("c_log_msg"),
            import_module: String::from("exports"),
            import_name: String::from("log_msg"),
            params: vec![
                WasmParamSpec {
                    name: String::from("s"),
                    kind: WasmAbiValueKind::String,
                },
                WasmParamSpec {
                    name: String::from("b"),
                    kind: WasmAbiValueKind::Bytes,
                },
                WasmParamSpec {
                    name: String::from("ok"),
                    kind: WasmAbiValueKind::Bool,
                },
            ],
            return_kind: WasmAbiValueKind::Unit,
        }],
    }
}

/// Builds the second [`WasmModuleBindingsSpec`] fixture exercising remaining return kinds and deduplicated imports.
///
/// # Returns
/// Populated [`WasmModuleBindingsSpec`].
fn sample_rich_bindings_spec_b() -> WasmModuleBindingsSpec {
    WasmModuleBindingsSpec {
        unit_name: String::from("UnitB"),
        exports: vec![
            WasmExportSpec {
                ocaml_name: String::from("ret_i32"),
                export_name: String::from("greet_str"),
                params: Vec::new(),
                return_kind: WasmAbiValueKind::Int32,
            },
            WasmExportSpec {
                ocaml_name: String::from("ret_f64"),
                export_name: String::from("ret_f64"),
                params: Vec::new(),
                return_kind: WasmAbiValueKind::Float64,
            },
            WasmExportSpec {
                ocaml_name: String::from("ret_bool"),
                export_name: String::from("ret_bool"),
                params: Vec::new(),
                return_kind: WasmAbiValueKind::Bool,
            },
            WasmExportSpec {
                ocaml_name: String::from("ret_unit"),
                export_name: String::from("ret_unit"),
                params: Vec::new(),
                return_kind: WasmAbiValueKind::Unit,
            },
        ],
        imports: vec![
            WasmImportSpec {
                ocaml_name: String::from("log_msg_dup"),
                c_symbol: String::from("c_log_msg"),
                import_module: String::from("exports"),
                import_name: String::from("log_msg"),
                params: vec![
                    WasmParamSpec {
                        name: String::from("s"),
                        kind: WasmAbiValueKind::String,
                    },
                    WasmParamSpec {
                        name: String::from("b"),
                        kind: WasmAbiValueKind::Bytes,
                    },
                    WasmParamSpec {
                        name: String::from("ok"),
                        kind: WasmAbiValueKind::Bool,
                    },
                ],
                return_kind: WasmAbiValueKind::Unit,
            },
            WasmImportSpec {
                ocaml_name: String::from("host_tick"),
                c_symbol: String::from("c_tick"),
                import_module: String::from("demo-world"),
                import_name: String::from("tick"),
                params: vec![WasmParamSpec {
                    name: String::from("n"),
                    kind: WasmAbiValueKind::Int63,
                }],
                return_kind: WasmAbiValueKind::Int64,
            },
            WasmImportSpec {
                ocaml_name: String::from("host_tick2"),
                c_symbol: String::from("c_tick2"),
                import_module: String::from("demo-world"),
                import_name: String::from("tick-1"),
                params: Vec::new(),
                return_kind: WasmAbiValueKind::Int32,
            },
            WasmImportSpec {
                ocaml_name: String::from("host_tick_collide"),
                c_symbol: String::from("c_tick3"),
                import_module: String::from("demo-world"),
                import_name: String::from("tick_1"),
                params: Vec::new(),
                return_kind: WasmAbiValueKind::Float64,
            },
        ],
    }
}
