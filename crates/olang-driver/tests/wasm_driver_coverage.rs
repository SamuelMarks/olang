// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Comprehensive Phase W6 `WebAssembly` driver, toolchain, post-link, and bindings coverage suite.

use std::collections::{BTreeMap, BTreeSet};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use olang_codegen::{DebugInfoMode, LtoMode, MockLlvmTarget};
use olang_driver::{
    AsyncifyImportCheck, BINARYEN_ASYNCIFY_IMPORTS_ARG, CStubRequirement, CompanionLibrary,
    DebugFlagOrigin, DriverInput, DriverPorts, DriverToolchainPaths, EmittedWasmBindings,
    FrametableRegistrationMode, LazyMeliorBackend, LinkedUnitSpec, LinkerOverride,
    OlangDriverCommand, ResolvedWasmToolchain, StdlibCacheProfile, StdlibLinkMode,
    TargetToolchainQuery, WASM_COMPONENT_VERSION, WASM_CORE_V1_VERSION, WASM_MAGIC,
    WasiCrtArtifacts, WasmAsyncifyPassPolicy, WasmBinaryInspection, WasmDiscoveryRequest,
    WasmDwarfSplitMode, WasmEffectRetention, WasmExportPolicy, WasmLdLinkRequest,
    WasmStripCoordination, WasmWatEmitMode, append_unit_export_wrappers_in_memory,
    append_unit_export_wrappers_in_memory_with_c_calls, append_unit_export_wrappers_with_mode,
    build_c_stub_compile_spec, build_wasm_ld_link_spec, build_wasm_opt_spec,
    collect_wasm_extra_exports, compile_startup_object_with_toolchain,
    default_llvm23_lto_candidates_for_triple, desugar_wat_return_calls,
    discover_runtime_archive_with, emit_wasm_host_bindings, emit_wasm_wat_disassembly,
    ensure_stdlib_artifacts_with_profile, execute_driver_with_ports, extract_oml_c_call_arities,
    finalize_postlink_wasm_artifacts, generate_esm_mjs_source, generate_typescript_dts_source,
    generate_wit_source, merge_wasm_module_bindings,
    msvc_toolchain::MsvcTargetArch,
    push_target_runtime_lib_candidates, requires_postlink_asyncify, resolve_driver_toolchain,
    resolve_wasm_toolchain, rewrite_wat_for_binaryen_asyncify, sanitize_wit_ident,
    split_wasm_dwarf_sections, stackmap_symbol_for_triple,
    stdlib_cache::RuntimeBuildProfile,
    synthesize_wasi_crt_reactor_startup_llvm_mlir, synthesize_wasm_noop_asyncify_stubs_mlir,
    verify_wasm_binary_sections, wasm_profile_label,
    wasm_toolchain::{
        discover_binaryen_and_wat_tools, discover_rustc_sysroot, discover_wasi_crt_and_sysroot,
        resolve_llvm_ar, resolve_wasm_c_compiler, resolve_wasm_component_ld, resolve_wasm_ld,
    },
    wire_wat_asyncify_get_state,
};
use olang_error::{OlangError, OlangResult};
use olang_lower_hloml::wasm_ffi::{
    WasmAbiValueKind, WasmExportSpec, WasmImportSpec, WasmModuleBindingsSpec, WasmParamSpec,
};
use olang_mlir::{
    MlirBlock, MlirLocation, MlirRegion, MlirRegionLike as _, PersistentMlirSession,
    builder::{
        BlockSpec, FunctionSpec, MlirAttr, MlirModuleSpec, MlirType, OmlType, OpKind, SsaVal,
        SymbolVisibility,
    },
    llvm_builder::{LlvmFuncConfig, LlvmGlobalMutability},
};
use olang_ports::{
    fs::{FsPort, InMemoryFs, StdFs},
    process::{CommandOutput, CommandSpec, ProcessPort, RecordedProcessRunner},
};
use olang_quality::{
    doc_audit::{audit_js_ts_module_source, audit_rust_source, audit_wit_source},
    hygiene::audit_rust_hygiene,
    spdx::audit_workspace_spdx,
};
use olang_types::{
    WasmBindingsMode, WasmEhMode, WasmExecModel, WasmFiberMode, WasmMemorySharing, WasmOptMode,
    compiler::{
        ArtifactNamingConvention, CCompilerFlavor, GcRootLoweringMode, NativeLinkerFlavor,
        OptimizationLevel, StaticArchiverFlavor, TargetCpuPolicy, TargetTriple,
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
fn check(cond: bool, msg: &str) -> OlangResult<()> {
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
fn cli_vec(raw: &[&str]) -> Vec<String> {
    raw.iter().map(|s| (*s).to_owned()).collect()
}

/// Constructs a successful [`CommandOutput`] carrying `stdout`.
///
/// # Arguments
/// * `stdout` - UTF-8 standard output string.
///
/// # Returns
/// [`CommandOutput`] with exit code `0`.
fn ok_cmd_out(stdout: &str) -> CommandOutput {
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
fn fail_cmd_out(stderr: &str) -> CommandOutput {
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
fn sample_wasm_toolchain() -> DriverToolchainPaths {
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

/// Encodes `val` as unsigned LEB128 into `out` for constructing synthetic `.wasm` test payloads.
///
/// # Arguments
/// * `mut_val` - Unsigned 32-bit value.
/// * `out` - Output byte buffer.
fn push_leb(mut mut_val: u32, out: &mut Vec<u8>) {
    loop {
        let low = u8::try_from(mut_val & 0x7F).unwrap_or(0);
        mut_val >>= 7;
        if mut_val == 0 {
            out.push(low);
            break;
        }
        out.push(low | 0x80);
    }
}

/// Appends a framed `WebAssembly` section `(sec_id, payload)` onto `wasm`.
///
/// # Arguments
/// * `wasm` - Target `.wasm` byte vector.
/// * `sec_id` - Section ID (`0..=13`).
/// * `payload` - Raw section payload bytes.
fn push_wasm_sec(wasm: &mut Vec<u8>, sec_id: u8, payload: &[u8]) {
    wasm.push(sec_id);
    push_leb(u32::try_from(payload.len()).unwrap_or(0), wasm);
    wasm.extend_from_slice(payload);
}

/// Appends a length-prefixed UTF-8 Wasm string onto `buf`.
///
/// # Arguments
/// * `buf` - Target payload buffer.
/// * `text` - UTF-8 string slice.
fn push_wasm_str(buf: &mut Vec<u8>, text: &str) {
    push_leb(u32::try_from(text.len()).unwrap_or(0), buf);
    buf.extend_from_slice(text.as_bytes());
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

/// Covers target-scoped `libolang_rt.a` discovery, Wasm missing-runtime rejection, and `LlvmAr` `stdlib` caching.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn phase_w6_target_runtime_discovery_and_llvm_ar_stdlib_cache() -> OlangResult<()> {
    let vfs = InMemoryFs::new();
    let wasip1 = TargetTriple::new("wasm32-wasip1")?;
    let free = TargetTriple::new("wasm32-unknown-unknown")?;
    let linux = TargetTriple::new("x86_64-unknown-linux-gnu")?;

    // Host `target/debug/libolang_rt.a` exists, but NO Wasm `libolang_rt.a` exists -> must error with WasmToolchainDiscovery!
    vfs.write_bytes(Path::new("/repo/stdlib/stdlib.ml"), b"let x = 1\n")?;
    vfs.write_bytes(Path::new("/repo/target/debug/libolang_rt.a"), b"!<arch>\n")?;
    let err = discover_runtime_archive_with(
        Some(Path::new("/repo/target/debug/olang")),
        Path::new("/repo"),
        RuntimeBuildProfile::DebugPreferred,
        ArtifactNamingConvention::Wasm,
        Some(&wasip1),
        None,
        &vfs,
    );
    check(
        matches!(
            err,
            Err(OlangError::WasmToolchainDiscovery {
                component: "libolang_rt.a",
                ..
            })
        ),
        "Wasm target never falls back to host Mach-O/ELF libolang_rt.a",
    )?;

    // `CARGO_TARGET_DIR` + root `/olang` `exe_hint` + `ReleasePreferred`:
    let env_ctd = BTreeMap::from([(
        String::from("CARGO_TARGET_DIR"),
        String::from("/shared_tgt"),
    )]);
    let mut cands = Vec::new();
    push_target_runtime_lib_candidates(
        &mut cands,
        Some(Path::new("/olang")),
        Path::new("/repo"),
        &free,
        RuntimeBuildProfile::ReleasePreferred,
        Some(&env_ctd),
        "libolang_rt.a",
    );
    vfs.write_bytes(
        Path::new("/shared_tgt/wasm32-unknown-unknown/release/libolang_rt.a"),
        b"!<arch>\n",
    )?;
    let found_wasm = discover_runtime_archive_with(
        None,
        Path::new("/repo"),
        RuntimeBuildProfile::ReleasePreferred,
        ArtifactNamingConvention::Wasm,
        Some(&free),
        Some(&env_ctd),
        &vfs,
    )?;
    check(
        found_wasm == Path::new("/shared_tgt/wasm32-unknown-unknown/release/libolang_rt.a"),
        "CARGO_TARGET_DIR Wasm libolang_rt.a discovered",
    )?;
    verify_llvm_ar_stdlib_cache_for_wasm(&wasip1, &linux)
}

/// Verifies `LlvmAr` `stdlib` archiving and Wasm feature-slug directory disambiguation.
///
/// # Arguments
/// * `wasip1` - `wasm32-wasip1` triple.
/// * `linux` - Non-Wasm host triple.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_llvm_ar_stdlib_cache_for_wasm(
    wasip1: &TargetTriple,
    linux: &TargetTriple,
) -> OlangResult<()> {
    let vfs_sdk = InMemoryFs::new();
    vfs_sdk.write_bytes(
        Path::new("/sdk/share/olang/stdlib/stdlib.ml"),
        b"let id (x : int) = x\n",
    )?;
    vfs_sdk.write_bytes(
        Path::new("/sdk/lib/wasm32-wasip1/libolang_rt.a"),
        b"!<arch>\n",
    )?;
    vfs_sdk.write_bytes(Path::new("/sdk/bin/wasm-ld"), b"ld")?;
    vfs_sdk.write_bytes(Path::new("/sdk/bin/llvm-ar"), b"ar")?;
    let runner = RecordedProcessRunner::new();
    let tc_sdk = DriverToolchainPaths::discover_for_target(
        &TargetToolchainQuery {
            exe_hint: Some(Path::new("/sdk/bin/olang")),
            profile: RuntimeBuildProfile::ReleasePreferred,
            target_triple: wasip1,
            lto_mode: LtoMode::ThinLto,
            linker_override: LinkerOverride::Auto,
            wasi_sysroot: None,
            wasm_exec_model: None,
            c_stub_req: CStubRequirement::NoCStubs,
            env: &BTreeMap::new(),
        },
        &vfs_sdk,
        &runner,
    )?;
    let prof_base = StdlibCacheProfile {
        opt_level: OptimizationLevel::O2,
        debug_info: DebugInfoMode::Disabled,
        lto_mode: LtoMode::Disabled,
        cpu_policy: &TargetCpuPolicy::GenericBaseline,
    };
    let prof_rel = StdlibCacheProfile {
        opt_level: OptimizationLevel::O3,
        debug_info: DebugInfoMode::DwarfLineTables,
        lto_mode: LtoMode::ThinLto,
        cpu_policy: &TargetCpuPolicy::WasmRelaxedSimd,
    };
    check(
        tc_sdk.archiver.0 == StaticArchiverFlavor::LlvmAr
            && prof_base.wasm_features_slug(wasip1) != prof_rel.wasm_features_slug(wasip1)
            && prof_base.wasm_features_slug(linux) == "host",
        "Wasm feature cache_key_token disambiguates baseline, relaxed-simd, and host",
    )?;

    runner.push_response(Ok(ok_cmd_out("")));
    let session = PersistentMlirSession::new();
    let mock_llvm = MockLlvmTarget::new(wasip1.clone());
    let prep = ensure_stdlib_artifacts_with_profile(
        &tc_sdk,
        &BTreeSet::new(),
        &[],
        &prof_rel,
        wasip1,
        (&vfs_sdk, &runner, &session, &mock_llvm),
    )?;
    check(
        runner
            .calls()
            .first()
            .is_some_and(|c| c.binary == Path::new("/sdk/bin/llvm-ar"))
            && prep.archive_path.to_string_lossy().contains("relaxed-simd"),
        "stdlib archive indexed via llvm-ar under feature-scoped directory",
    )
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

/// Covers `build_wasm_ld_link_spec`, `build_wasm_opt_spec`, WAT Asyncify rewriting, and startup helpers.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn phase_w6_wasm_ld_link_spec_opt_and_wat_rewriting_covered() -> OlangResult<()> {
    let wasip1 = TargetTriple::new("wasm32-wasip1")?;
    let threads = TargetTriple::new("wasm32-wasip1-threads")?;
    let wasip2 = TargetTriple::new("wasm32-wasip2")?;
    let wasm64 = TargetTriple::new("wasm64-unknown-unknown")?;
    check(
        MsvcTargetArch::from_triple(&wasip1).is_err()
            && MsvcTargetArch::from_triple(&wasm64).is_err()
            && stackmap_symbol_for_triple(&wasip1).is_empty()
            && default_llvm23_lto_candidates_for_triple(&wasip1).is_empty(),
        "Wasm MsvcTargetArch rejection, empty stackmap symbol, and empty LTO dylib list",
    )?;

    let mlir_w = append_unit_export_wrappers_with_mode(
        "module {\n  llvm.func @Demo__entry(%ds: !llvm.ptr) -> i64 {\n    %c = llvm.mlir.constant(1 : i64) : i64\n    llvm.return %c : i64\n  }\n}\n",
        "Demo",
        &[(String::from("v"), vec![0])],
        GcRootLoweringMode::WasmLinearShadowStack,
        "",
    );
    check(
        !mlir_w.contains("olang_rt_register_llvm_stackmaps"),
        "WasmLinearShadowStack textual wrapper omits statepoint stackmap call",
    )?;
    let session = PersistentMlirSession::new();
    let loc = MlirLocation::unknown(session.context());
    let b = session.new_llvm_builder()?;
    let er = MlirRegion::new();
    let eb = er.append_block(MlirBlock::new(&[(b.ptr_type(), loc)]));
    let one = b.const_i64(&eb, 1)?;
    b.return_val(&eb, one)?;
    b.define_func(
        "Demo2__entry",
        &[b.ptr_type()],
        Some(b.i64_type()),
        LlvmFuncConfig::default(),
        er,
    )?;
    let built_mod = b.finish_verified_module()?;
    let _in_mem = append_unit_export_wrappers_in_memory(
        &session,
        built_mod,
        "Demo2",
        &[(String::from("v"), vec![0])],
        GcRootLoweringMode::WasmLinearShadowStack,
        "",
    )?;
    let reactor_mlir = synthesize_wasi_crt_reactor_startup_llvm_mlir(&[
        LinkedUnitSpec::from_unit_name("Stdlib"),
        LinkedUnitSpec::from_unit_name("Demo"),
    ]);
    check(
        reactor_mlir.contains("llvm.mlir.global_ctors")
            && reactor_mlir.contains("@olang_rt_enable_exact_shadow_stack_gc"),
        "WASI crt1-reactor global_ctors startup MLIR synthesized",
    )?;

    verify_wasm_ld_and_opt_spec_variants(&wasip1, &threads, &wasip2, &wasm64)?;
    verify_wat_asyncify_rewriter_branches()
}

/// Exercises `build_wasm_ld_link_spec`, `requires_postlink_asyncify`, and `build_wasm_opt_spec` across all 5 Wasm profiles.
///
/// # Arguments
/// * `wasip1` - `wasm32-wasip1` triple.
/// * `threads` - `wasm32-wasip1-threads` triple.
/// * `wasip2` - `wasm32-wasip2` triple.
/// * `wasm64` - `wasm64-unknown-unknown` triple.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_wasm_ld_and_opt_spec_variants(
    wasip1: &TargetTriple,
    threads: &TargetTriple,
    wasip2: &TargetTriple,
    wasm64: &TargetTriple,
) -> OlangResult<()> {
    let vfs = InMemoryFs::new();
    let mut tc = sample_wasm_toolchain();
    vfs.write_bytes(
        Path::new("/wasi-sysroot/lib/wasm32-wasip1/crt1-command.o"),
        b"o",
    )?;
    vfs.write_bytes(Path::new("/wasi-sysroot/lib/wasm32-wasip1/libc.a"), b"a")?;
    vfs.write_bytes(Path::new("/w/stdlib.a"), b"a")?;
    let prep = olang_driver::PreparedStdlib {
        cmi_dir: PathBuf::from("/w/cmi"),
        archive_path: PathBuf::from("/w/stdlib.a"),
        linked_units: Vec::new(),
    };

    let OlangDriverCommand::Compile(a_lto) = OlangDriverCommand::parse(&cli_vec(&[
        "-O3",
        "-flto=thin",
        "--wasm-export-all",
        "--wasm-export=_start",
        "--wasm-export=user_fn",
        "iface.wit",
        "a.ml",
    ]))?
    else {
        return check(false, "Compile");
    };
    check(
        requires_postlink_asyncify(&a_lto, WasmEffectRetention::RetainsCapturedEffects)
            .is_asyncify_required()
            && !requires_postlink_asyncify(&a_lto, WasmEffectRetention::ZeroCapturedEffects)
                .is_asyncify_required(),
        "AutoDemandAsyncify tracks effect usage",
    )?;
    let mut a_trap = (*a_lto).clone();
    a_trap.wasm_fiber_mode = WasmFiberMode::DisabledTrap;
    let mut a_always = (*a_lto).clone();
    a_always.wasm_fiber_mode = WasmFiberMode::AlwaysAsyncify;
    let mut a_eh = (*a_lto).clone();
    a_eh.wasm_eh_mode = WasmEhMode::AsyncifyUnwind;
    check(
        !requires_postlink_asyncify(&a_trap, WasmEffectRetention::RetainsCapturedEffects)
            .is_asyncify_required()
            && requires_postlink_asyncify(&a_always, WasmEffectRetention::ZeroCapturedEffects)
                .is_asyncify_required()
            && requires_postlink_asyncify(&a_eh, WasmEffectRetention::ZeroCapturedEffects)
                .is_asyncify_required(),
        "requires_postlink_asyncify all modes",
    )?;

    let s_th = build_wasm_ld_link_spec(
        &WasmLdLinkRequest {
            tc: &tc,
            link_objects: &[PathBuf::from("u.o")],
            prepared_stdlib: Some(&prep),
            extra_exports: &[String::from("exp1")],
            exe_out: Path::new("out.wasm"),
            args: &a_lto,
            triple: threads,
            strip_coord: WasmStripCoordination::StripInLinker,
        },
        &vfs,
    )?;
    let s_64 = build_wasm_ld_link_spec(
        &WasmLdLinkRequest {
            tc: &tc,
            link_objects: &[PathBuf::from("u.o")],
            prepared_stdlib: None,
            extra_exports: &[String::from("_initialize"), String::from("exp64")],
            exe_out: Path::new("out64.wasm"),
            args: &a_lto,
            triple: wasm64,
            strip_coord: WasmStripCoordination::DeferStripToPostLink,
        },
        &vfs,
    )?;
    check(
        s_th.args.iter().any(|x| x == "--shared-memory")
            && s_th.args.iter().any(|x| x == "--strip-all")
            && s_64.args.iter().any(|x| x == "-mwasm64")
            && s_64.args.iter().any(|x| x == "--no-entry")
            && !s_64.args.iter().any(|x| x == "--strip-all"),
        "build_wasm_ld_link_spec threads and wasm64 flags verified",
    )?;
    verify_wasip2_component_ld_and_opt_specs(&mut tc, &a_lto, wasip1, threads, wasip2, &vfs)
}

/// Verifies `wasm-component-ld` flags and `build_wasm_opt_spec` arguments.
///
/// # Arguments
/// * `tc` - Mutable [`DriverToolchainPaths`].
/// * `a_lto` - Parsed [`olang_driver::OlangDriverArgs`].
/// * `wasip1` - `wasm32-wasip1` triple.
/// * `threads` - `wasm32-wasip1-threads` triple.
/// * `wasip2` - `wasm32-wasip2` triple.
/// * `vfs` - [`InMemoryFs`] store.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_wasip2_component_ld_and_opt_specs(
    tc: &mut DriverToolchainPaths,
    a_lto: &olang_driver::OlangDriverArgs,
    wasip1: &TargetTriple,
    threads: &TargetTriple,
    wasip2: &TargetTriple,
    vfs: &InMemoryFs,
) -> OlangResult<()> {
    tc.linker = (
        NativeLinkerFlavor::WasmComponentLd,
        PathBuf::from("/llvm/bin/wasm-component-ld"),
    );
    let mut a_dbg = a_lto.clone();
    a_dbg.debug_info = DebugInfoMode::DwarfLineTables;
    a_dbg.lto_mode = LtoMode::FullLto;
    a_dbg.wasm_opt_mode = WasmOptMode::O3;
    let s_p2 = build_wasm_ld_link_spec(
        &WasmLdLinkRequest {
            tc,
            link_objects: &[PathBuf::from("u.o")],
            prepared_stdlib: None,
            extra_exports: &[],
            exe_out: Path::new("comp.wasm"),
            args: &a_dbg,
            triple: wasip2,
            strip_coord: WasmStripCoordination::DeferStripToPostLink,
        },
        vfs,
    )?;
    tc.wasm_ld_bin = None;
    let mut a_split_nodbg = a_lto.clone();
    a_split_nodbg.lto_mode = LtoMode::FullLto;
    a_split_nodbg.wasm_dwarf_mode = WasmDwarfSplitMode::SplitDebugFile;
    let s_p2_core = build_wasm_ld_link_spec(
        &WasmLdLinkRequest {
            tc,
            link_objects: &[PathBuf::from("u.o")],
            prepared_stdlib: None,
            extra_exports: &[],
            exe_out: Path::new("core.wasm"),
            args: &a_split_nodbg,
            triple: wasip2,
            strip_coord: WasmStripCoordination::CorePreAsyncifyForComponent,
        },
        vfs,
    )?;
    let opt_a = build_wasm_opt_spec(
        Path::new("wasm-opt"),
        Path::new("in.wasm"),
        Path::new("out.wasm"),
        a_lto,
        wasip1,
        WasmAsyncifyPassPolicy::RunAsyncify,
    );
    let opt_b = build_wasm_opt_spec(
        Path::new("wasm-opt"),
        Path::new("in.wasm"),
        Path::new("out.wasm"),
        &a_dbg,
        threads,
        WasmAsyncifyPassPolicy::SkipAsyncify,
    );
    check(
        s_p2.binary == Path::new("/llvm/bin/wasm-component-ld")
            && s_p2.args.iter().any(|x| x == "--component-type")
            && s_p2_core.args.iter().any(|x| x == "--lto-O3")
            && opt_a
                .args
                .iter()
                .any(|x| x == BINARYEN_ASYNCIFY_IMPORTS_ARG)
            && opt_b.args.iter().any(|x| x == "--converge"),
        "build_wasm_ld_link_spec and build_wasm_opt_spec flags verified",
    )
}

/// Covers every branch of `rewrite_wat_for_binaryen_asyncify` and `wire_wat_asyncify_get_state`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_wat_asyncify_rewriter_branches() -> OlangResult<()> {
    let wat_full = "\
(module
 (import \"asyncify\" \"asyncify_start_unwind\" (func $su (param i32)))
 (import \"asyncify\" \"asyncify_stop_unwind\" (func $stu))
 (import \"asyncify\" \"asyncify_start_rewind\" (func $sr (param i32)))
 (import \"asyncify\" \"asyncify_stop_rewind\" (func $str))
 (import \"asyncify\" \"asyncify_get_state\" (func $gs (result i32)))
 (import \"asyncify\" \"unknown_fn\" (func $unk))
 (import \"asyncify\" \"asyncify_stop_unwind\" (func ))
 (func $use_direct
  (call $stu)
  (call $sr (i32.const 0))
  (call $su_other)
  (call $gs
 )
)
";
    let rewritten = rewrite_wat_for_binaryen_asyncify(wat_full);
    check(
        rewritten.contains("\"start_unwind\"")
            && rewritten.contains("\"stop_unwind\"")
            && rewritten.contains("\"start_rewind\"")
            && rewritten.contains("\"stop_rewind\"")
            && rewritten.contains("\"__olang_asyncify\" \"get_state\"")
            && rewritten.contains("(func $su (param $p i32)")
            && rewrite_wat_for_binaryen_asyncify("(module (func $f))\n") == "(module (func $f))\n"
            && rewrite_wat_for_binaryen_asyncify("(module (func $f))") == "(module (func $f))",
        "rewrite_wat_for_binaryen_asyncify all 5 intrinsics and edge cases",
    )?;
    // Also exercise missing standalone `)` closing line:
    let no_standalone_close =
        "(module\n (import \"asyncify\" \"asyncify_stop_unwind\" (func $stu)) )";
    let _ = rewrite_wat_for_binaryen_asyncify(no_standalone_close);

    let try_table_wat = "\
(module
 (export \"t\\\"\\\\q\" (func $f))
 (func $f (result i64)
  (block $blk (result i64)
   (try_table (catch $tag$0 $blk)
    (return (i64.const 7))
   )
   (unreachable)
  )
 )
 (func $g (result i64)
  (block $other (result i64)
   (try_table (catch $tag$0 $other)
    (return (i64.const 8))
   )
   (nop)
  )
 )
 (func $h (result i64)
  (block $other (result i64)
   (try_table (catch $tag$0 $mismatch)
    (return (i64.const 9))
   )
  )
 )
)\n";
    let desugared_try = rewrite_wat_for_binaryen_asyncify(try_table_wat);
    check(
        desugared_try.contains("(try (result i64)")
            && desugared_try.contains("(catch $tag$0)")
            && desugared_try.contains("(nop)"),
        "desugar_wat_try_table_for_asyncify all branches",
    )?;

    let post_wat = "\
(module
 (import \"__olang_asyncify\" \"get_state\" (func $bgs (result i32)))
 (import \"__olang_asyncify\" \"get_state\" (func ))
 (import \"__olang_asyncify\" \"get_state\" (global $g i32))
 (func $asyncify_get_state (result i32) (i32.const 0))
)
";
    let wired = wire_wat_asyncify_get_state(post_wat);
    let no_close_wired = wire_wat_asyncify_get_state(
        "(module\n (import \"__olang_asyncify\" \"get_state\" (func $g)) )",
    );
    check(
        wired.contains("(func $bgs (result i32) (call $asyncify_get_state))")
            && !wired.contains("(func $bgs (result i32))\n")
            && wire_wat_asyncify_get_state("(module)\n") == "(module)\n"
            && !no_close_wired.is_empty(),
        "wire_wat_asyncify_get_state all branches",
    )
}

/// Covers `verify_wasm_binary_sections` and `split_wasm_dwarf_sections` across all valid and malformed Wasm binaries.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn phase_w6_wasm_binary_validator_and_split_dwarf_all_branches() -> OlangResult<()> {
    let vfs = InMemoryFs::new();
    let wasip1 = TargetTriple::new("wasm32-wasip1")?;
    let wasip2 = TargetTriple::new("wasm32-wasip2")?;

    // Build a valid core Wasm binary with custom `.debug_info`, `.debug_line`, `name`, `external_debug_info`,
    // all 5 import descriptor kinds (`func`, `table` with `0x70` and `0x63 0x62`, `mem` with `0x00`, `0x01`, `0x08`,
    // `global`, `tag`), and 5-byte valid LEB128 section length + Export section!
    let mut valid = Vec::new();
    valid.extend_from_slice(&WASM_MAGIC);
    valid.extend_from_slice(&WASM_CORE_V1_VERSION);
    for cname in [".debug_info", ".debug_line", "name", "external_debug_info"] {
        let mut cp = Vec::new();
        push_wasm_str(&mut cp, cname);
        cp.extend_from_slice(&[b'p'; 200]);
        push_wasm_sec(&mut valid, 0, &cp);
    }

    let mut imp_p = Vec::new();
    push_leb(7, &mut imp_p);
    // 1) func import (0x00) with 5-byte valid LEB128 type index (`0x80, 0x80, 0x80, 0x80, 0x00`):
    push_wasm_str(&mut imp_p, "env");
    push_wasm_str(&mut imp_p, "f");
    imp_p.extend_from_slice(&[0x00, 0x80, 0x80, 0x80, 0x80, 0x00]);
    // 2) table import (0x01) funcref (0x70), limits 0x00:
    push_wasm_str(&mut imp_p, "env");
    push_wasm_str(&mut imp_p, "t1");
    imp_p.extend_from_slice(&[0x01, 0x70, 0x00, 0x01]);
    // 3) table import (0x01) exact typed ref (0x63, 0x62, 0x00), limits 0x01 (with max):
    push_wasm_str(&mut imp_p, "env");
    push_wasm_str(&mut imp_p, "t2");
    imp_p.extend_from_slice(&[0x01, 0x63, 0x62, 0x00, 0x01, 0x01, 0x04]);
    // 4) table import (0x01) non-exact typed ref (0x64, 0x00), limits 0x08 (custom page size):
    push_wasm_str(&mut imp_p, "env");
    push_wasm_str(&mut imp_p, "t3");
    imp_p.extend_from_slice(&[0x01, 0x64, 0x00, 0x09, 0x01, 0x02, 0x10]);
    // 5) memory import (0x02):
    push_wasm_str(&mut imp_p, "env");
    push_wasm_str(&mut imp_p, "memory");
    imp_p.extend_from_slice(&[0x02, 0x03, 0x10, 0x80, 0x02]);
    // 6) global import (0x03):
    push_wasm_str(&mut imp_p, "env");
    push_wasm_str(&mut imp_p, "g");
    imp_p.extend_from_slice(&[0x03, 0x7F, 0x01]);
    // 7) exception tag import (0x04):
    push_wasm_str(&mut imp_p, "asyncify");
    push_wasm_str(&mut imp_p, "tag0");
    imp_p.extend_from_slice(&[0x04, 0x00, 0x00]);
    push_wasm_sec(&mut valid, 2, &imp_p);

    // Code/Type dummy non-0/2/7 section (`section_id == 1`):
    push_wasm_sec(&mut valid, 1, &[0x00]);

    let mut exp_p = Vec::new();
    push_leb(2, &mut exp_p);
    push_wasm_str(&mut exp_p, "_start");
    exp_p.extend_from_slice(&[0x00, 0x00]);
    push_wasm_str(&mut exp_p, "memory");
    exp_p.extend_from_slice(&[0x02, 0x00]);
    push_wasm_sec(&mut valid, 7, &exp_p);

    let p_ok = Path::new("/v/ok.wasm");
    vfs.write_bytes(p_ok, &valid)?;
    let insp_pre = verify_wasm_binary_sections(
        p_ok,
        &wasip1,
        AsyncifyImportCheck::AllowPreOptimization,
        &vfs,
    )?;
    check(
        !insp_pre.is_component
            && insp_pre.imports.len() == 7
            && insp_pre.exports == vec![String::from("_start"), String::from("memory")]
            && verify_wasm_binary_sections(
                p_ok,
                &wasip1,
                AsyncifyImportCheck::ForbidRemaining,
                &vfs,
            )
            .is_err(),
        "valid core Wasm sections parsed and leftover asyncify import rejected under ForbidRemaining",
    )?;

    let dbg_path = split_wasm_dwarf_sections(p_ok, &vfs)?;
    let post_split = verify_wasm_binary_sections(
        p_ok,
        &wasip1,
        AsyncifyImportCheck::AllowPreOptimization,
        &vfs,
    )?;
    let dbg_insp = verify_wasm_binary_sections(
        &dbg_path,
        &wasip1,
        AsyncifyImportCheck::AllowPreOptimization,
        &vfs,
    )?;
    check(
        dbg_path == Path::new("/v/ok.debug.wasm")
            && post_split.custom_sections
                == vec![String::from("name"), String::from("external_debug_info")]
            && dbg_insp.custom_sections
                == vec![String::from(".debug_info"), String::from(".debug_line")],
        "Split-DWARF extracted .debug_* into .debug.wasm and wrote external_debug_info",
    )?;

    verify_malformed_wasm_binary_error_branches(&vfs, &wasip1, &wasip2)
}

/// Covers every malformed magic, version, LEB128, UTF-8, `GOT.*`, and truncated descriptor branch in `wasm_postlink.rs`.
///
/// # Arguments
/// * `vfs` - [`InMemoryFs`] test store.
/// * `wasip1` - Core Wasm target triple.
/// * `wasip2` - WASI 0.2 Component target triple.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_malformed_wasm_binary_error_branches(
    vfs: &InMemoryFs,
    wasip1: &TargetTriple,
    wasip2: &TargetTriple,
) -> OlangResult<()> {
    let mut comp = Vec::new();
    comp.extend_from_slice(&WASM_MAGIC);
    comp.extend_from_slice(&WASM_COMPONENT_VERSION);
    let p_comp = Path::new("/v/comp.wasm");
    vfs.write_bytes(p_comp, &comp)?;
    check(
        verify_wasm_binary_sections(p_comp, wasip2, AsyncifyImportCheck::ForbidRemaining, vfs)?
            .is_component
            && verify_wasm_binary_sections(
                p_comp,
                wasip1,
                AsyncifyImportCheck::ForbidRemaining,
                vfs,
            )
            .is_err()
            && split_wasm_dwarf_sections(p_comp, vfs).is_err(),
        "Component header accepted only on wasip2 and rejected by split_wasm_dwarf_sections",
    )?;

    // Split-DWARF bad magic, bad version, bad section ID, and out-of-bounds section length:
    for (idx, bad_split) in [
        b"bad!".to_vec(),
        b"\0asm\x02\x00\x00\x00".to_vec(),
        b"\0asm\x01\x00\x00\x00\x15".to_vec(),
        b"\0asm\x01\x00\x00\x00\x01\x09\x00".to_vec(),
    ]
    .into_iter()
    .enumerate()
    {
        let p = PathBuf::from(format!("/v/bad_split_{idx}.wasm"));
        vfs.write_bytes(&p, &bad_split)?;
        check(
            split_wasm_dwarf_sections(&p, vfs).is_err(),
            "split_wasm_dwarf_sections error branch",
        )?;
    }

    let cases: Vec<Vec<u8>> = vec![
        b"short".to_vec(),
        b"nope\x01\x00\x00\x00".to_vec(),
        b"\0asm\x02\x00\x00\x00".to_vec(),
        // Invalid section ID > 13:
        b"\0asm\x01\x00\x00\x00\x0E".to_vec(),
        // Truncated 1st..4th byte u32 LEB128:
        b"\0asm\x01\x00\x00\x00\x01".to_vec(),
        // Truncated 5th byte u32 LEB128:
        b"\0asm\x01\x00\x00\x00\x01\x80\x80\x80\x80".to_vec(),
        // Overflow 5th byte u32 LEB128 (`0x10`):
        b"\0asm\x01\x00\x00\x00\x01\x80\x80\x80\x80\x10".to_vec(),
        // Section payload exceeds EOF:
        b"\0asm\x01\x00\x00\x00\x01\x05\x00".to_vec(),
        // Custom section name exceeds payload bounds:
        b"\0asm\x01\x00\x00\x00\x00\x02\x09a".to_vec(),
        // Custom section invalid UTF-8 name:
        b"\0asm\x01\x00\x00\x00\x00\x02\x01\xFF".to_vec(),
        // Import truncated kind:
        b"\0asm\x01\x00\x00\x00\x02\x03\x01\x00\x00".to_vec(),
        // Import table truncated valtype:
        b"\0asm\x01\x00\x00\x00\x02\x04\x01\x00\x00\x01".to_vec(),
        // Import memory truncated limits flags:
        b"\0asm\x01\x00\x00\x00\x02\x04\x01\x00\x00\x02".to_vec(),
        // Import memory truncated LEB128 operand in skip_leb128_n:
        b"\0asm\x01\x00\x00\x00\x02\x05\x01\x00\x00\x02\x00".to_vec(),
        // Import memory overlong >10-byte LEB128 operand in skip_leb128_n:
        b"\0asm\x01\x00\x00\x00\x02\x10\x01\x00\x00\x02\x00\x80\x80\x80\x80\x80\x80\x80\x80\x80\x80\x01".to_vec(),
        // Import global truncated mutability:
        b"\0asm\x01\x00\x00\x00\x02\x05\x01\x00\x00\x03\x7F".to_vec(),
        // Import tag truncated attribute:
        b"\0asm\x01\x00\x00\x00\x02\x04\x01\x00\x00\x04".to_vec(),
        // Import unknown descriptor kind 0x05:
        b"\0asm\x01\x00\x00\x00\x02\x04\x01\x00\x00\x05".to_vec(),
        // Import GOT.mem dynamic PIC relocation rejected:
        b"\0asm\x01\x00\x00\x00\x02\x0D\x01\x07GOT.mem\x01x\x03\x7F\x01".to_vec(),
        // Import GOT.func rejected:
        b"\0asm\x01\x00\x00\x00\x02\x0E\x01\x08GOT.func\x01f\x03\x7F\x00".to_vec(),
        // Import __olang_asyncify rejected under ForbidRemaining:
        b"\0asm\x01\x00\x00\x00\x02\x16\x01\x10__olang_asyncify\x01g\x00\x00".to_vec(),
        // Export truncated kind:
        b"\0asm\x01\x00\x00\x00\x07\x03\x01\x01f".to_vec(),
        // Export invalid kind 0x05:
        b"\0asm\x01\x00\x00\x00\x07\x04\x01\x01f\x05".to_vec(),
    ];
    for (idx, raw_case) in cases.into_iter().enumerate() {
        let p = PathBuf::from(format!("/v/mal_{idx}.wasm"));
        vfs.write_bytes(&p, &raw_case)?;
        check(
            verify_wasm_binary_sections(&p, wasip1, AsyncifyImportCheck::ForbidRemaining, vfs)
                .is_err(),
            &format!("malformed Wasm case {idx} rejected"),
        )?;
    }
    Ok(())
}

/// Step callback signature used by [`ScriptedWasmRunner`].
type WasmStepFn = fn(&CommandSpec, &InMemoryFs) -> OlangResult<CommandOutput>;

/// Callback-backed [`ProcessPort`] writing staged `.wat` / `.wasm` outputs into an [`InMemoryFs`].
#[derive(Debug)]
struct ScriptedWasmRunner<'a> {
    /// Target virtual filesystem updated when simulated `wasm-opt` / `wasm-ld` commands run.
    fs: &'a InMemoryFs,
    /// Ordered step handler callbacks invoked on each `run_command`.
    steps: Mutex<Vec<WasmStepFn>>,
}

impl<'a> ScriptedWasmRunner<'a> {
    /// Creates an empty [`ScriptedWasmRunner`] bound to `fs`.
    ///
    /// # Arguments
    /// * `fs` - [`InMemoryFs`] instance.
    ///
    /// # Returns
    /// Empty [`ScriptedWasmRunner`].
    fn new(fs: &'a InMemoryFs) -> Self {
        Self {
            fs,
            steps: Mutex::new(Vec::new()),
        }
    }

    /// Appends a step callback onto the runner queue.
    ///
    /// # Arguments
    /// * `step` - Callback executed for the corresponding command invocation.
    fn push_step(&self, step: WasmStepFn) {
        self.steps
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(step);
    }
}

impl ProcessPort for ScriptedWasmRunner<'_> {
    fn run_command(&self, spec: &CommandSpec) -> OlangResult<CommandOutput> {
        let mut guard = self
            .steps
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.is_empty() {
            return Ok(fail_cmd_out("exhausted ScriptedWasmRunner"));
        }
        let step = guard.remove(0);
        drop(guard);
        step(spec, self.fs)
    }
}

/// Covers `finalize_postlink_wasm_artifacts`, bridged 3-step `--asyncify`, `wasip2` componentization, and `--emit-wat`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn phase_w6_postlink_asyncify_componentize_and_wat_all_branches() -> OlangResult<()> {
    let vfs = InMemoryFs::new();
    let wasip1 = TargetTriple::new("wasm32-wasip1")?;
    let wasip2 = TargetTriple::new("wasm32-wasip2")?;
    let OlangDriverCommand::Compile(base_args) =
        OlangDriverCommand::parse(&cli_vec(&["-O2", "--emit-wat", "a.ml"]))?
    else {
        return check(false, "Compile");
    };

    // 1) Missing `wasm-opt` when `needs_asyncify == true` -> Err, and explicit `--wasm-opt=O3` without `wasm-opt` -> Err,
    // while `AutoByOptLevel` without `wasm-opt` succeeds gracefully!
    let mut tc_no_opt = sample_wasm_toolchain();
    tc_no_opt.wasm_opt_bin = None;
    let runner = RecordedProcessRunner::new();
    let mut a_no_wat = (*base_args).clone();
    a_no_wat.wasm_wat_mode = WasmWatEmitMode::Disabled;
    check(
        finalize_postlink_wasm_artifacts(
            &tc_no_opt,
            (Path::new("/m.wasm"), Path::new("/m.wasm"), Path::new("/wd")),
            &a_no_wat,
            &wasip1,
            WasmAsyncifyPassPolicy::RunAsyncify,
            (&vfs, &runner),
        )
        .is_err(),
        "needs_asyncify without wasm-opt errors",
    )?;
    finalize_postlink_wasm_artifacts(
        &tc_no_opt,
        (Path::new("/m.wasm"), Path::new("/m.wasm"), Path::new("/wd")),
        &a_no_wat,
        &wasip1,
        WasmAsyncifyPassPolicy::SkipAsyncify,
        (&vfs, &runner),
    )?;
    let mut a_exp_opt = a_no_wat.clone();
    a_exp_opt.wasm_opt_mode = WasmOptMode::O3;
    check(
        finalize_postlink_wasm_artifacts(
            &tc_no_opt,
            (Path::new("/m.wasm"), Path::new("/m.wasm"), Path::new("/wd")),
            &a_exp_opt,
            &wasip1,
            WasmAsyncifyPassPolicy::SkipAsyncify,
            (&vfs, &runner),
        )
        .is_err(),
        "explicit --wasm-opt=O3 without wasm-opt errors",
    )?;

    verify_bridged_asyncify_and_wasip2_componentize(&vfs, &wasip1, &wasip2, &a_no_wat)?;
    verify_emit_wat_disassembler_fallbacks(&wasip1, &base_args)
}

/// Exercises the 3-step WAT-bridged `--asyncify` pipeline and `wasm32-wasip2` `wasm-tools component new` branches.
///
/// # Arguments
/// * `vfs` - [`InMemoryFs`] store.
/// * `wasip1` - `wasm32-wasip1` triple.
/// * `wasip2` - `wasm32-wasip2` triple.
/// * `a_no_wat` - Parsed [`olang_driver::OlangDriverArgs`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_bridged_asyncify_and_wasip2_componentize(
    vfs: &InMemoryFs,
    wasip1: &TargetTriple,
    wasip2: &TargetTriple,
    a_no_wat: &olang_driver::OlangDriverArgs,
) -> OlangResult<()> {
    let tc = sample_wasm_toolchain();
    // Pre-opt core `.wasm` containing `"asyncify"."asyncify_get_state"` triggers `run_bridged_binaryen_asyncify`!
    let mut pre_core = Vec::new();
    pre_core.extend_from_slice(&WASM_MAGIC);
    pre_core.extend_from_slice(&WASM_CORE_V1_VERSION);
    let mut imp = Vec::new();
    push_leb(1, &mut imp);
    push_wasm_str(&mut imp, "asyncify");
    push_wasm_str(&mut imp, "asyncify_get_state");
    imp.extend_from_slice(&[0x00, 0x00]);
    push_wasm_sec(&mut pre_core, 2, &imp);

    let core_p = Path::new("/wd/core.wasm");
    let comp_p = Path::new("/wd/comp.wasm");
    vfs.write_bytes(core_p, &pre_core)?;

    let scripted = ScriptedWasmRunner::new(vfs);
    // Step 1 (`wasm-opt -S`): write `asyncify_pre.wat`
    scripted.push_step(|_, fs| {
        fs.write_bytes(
            Path::new("/wd/asyncify_pre.wat"),
            b"(module\n (import \"asyncify\" \"asyncify_get_state\" (func $gs (result i32)))\n)\n",
        )?;
        Ok(ok_cmd_out(""))
    });
    // Step 2 (`wasm-opt --asyncify -S`): write `asyncify_stage1_out.wat`
    scripted.push_step(|_, fs| {
        fs.write_bytes(
            Path::new("/wd/asyncify_stage1_out.wat"),
            b"(module\n (import \"__olang_asyncify\" \"get_state\" (func $b (result i32)))\n (func $asyncify_get_state (result i32) (i32.const 0))\n)\n",
        )?;
        Ok(ok_cmd_out(""))
    });
    // Step 3 (`wasm-opt` final binary): write clean `\0asm\x01\0\0\0` onto `core_p`
    scripted.push_step(|_, fs| {
        let mut clean = Vec::new();
        clean.extend_from_slice(&WASM_MAGIC);
        clean.extend_from_slice(&WASM_CORE_V1_VERSION);
        fs.write_bytes(Path::new("/wd/core.wasm"), &clean)?;
        Ok(ok_cmd_out(""))
    });
    // Step 4 (`wasm-tools component new --adapt ...`): write Component header onto `comp_p`
    scripted.push_step(|_, fs| {
        let mut comp = Vec::new();
        comp.extend_from_slice(&WASM_MAGIC);
        comp.extend_from_slice(&WASM_COMPONENT_VERSION);
        fs.write_bytes(Path::new("/wd/comp.wasm"), &comp)?;
        Ok(ok_cmd_out(""))
    });

    let mut a_split = a_no_wat.clone();
    a_split.wasm_dwarf_mode = WasmDwarfSplitMode::InlineSections;
    finalize_postlink_wasm_artifacts(
        &tc,
        (core_p, comp_p, Path::new("/wd")),
        &a_split,
        wasip2,
        WasmAsyncifyPassPolicy::RunAsyncify,
        (vfs, &scripted),
    )?;
    check(
        vfs.exists(Path::new("/wd/asyncify_onlylist.txt")),
        "bridged asyncify spills onlylist patterns to response file to avoid E2BIG",
    )?;
    verify_postlink_opt_and_componentize_errors(&tc, vfs, comp_p, wasip1, wasip2, a_no_wat)
}

/// Verifies `wasm-opt` and `wasm-tools component new` failure propagation in `finalize_postlink_wasm_artifacts`.
///
/// # Arguments
/// * `tc` - [`DriverToolchainPaths`].
/// * `vfs` - [`InMemoryFs`] store.
/// * `comp_p` - Component output path.
/// * `wasip1` - `wasm32-wasip1` triple.
/// * `wasip2` - `wasm32-wasip2` triple.
/// * `a_no_wat` - Parsed [`olang_driver::OlangDriverArgs`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_postlink_opt_and_componentize_errors(
    tc: &DriverToolchainPaths,
    vfs: &InMemoryFs,
    comp_p: &Path,
    wasip1: &TargetTriple,
    wasip2: &TargetTriple,
    a_no_wat: &olang_driver::OlangDriverArgs,
) -> OlangResult<()> {
    let runner_err = RecordedProcessRunner::new();
    runner_err.push_response(Ok(fail_cmd_out("opt boom")));
    let mut a_o3_no_wat = a_no_wat.clone();
    a_o3_no_wat.opt_level = OptimizationLevel::O3;
    check(
        finalize_postlink_wasm_artifacts(
            tc,
            (
                Path::new("/none.wasm"),
                Path::new("/none.wasm"),
                Path::new("/wd"),
            ),
            &a_o3_no_wat,
            wasip1,
            WasmAsyncifyPassPolicy::SkipAsyncify,
            (vfs, &runner_err),
        )
        .is_err(),
        "wasm-opt non-zero exit propagates WasmOptimization",
    )?;

    let mut tc_no_wt = tc.clone();
    tc_no_wt.wasm_tools_bin = None;
    runner_err.push_response(Ok(ok_cmd_out("")));
    check(
        finalize_postlink_wasm_artifacts(
            &tc_no_wt,
            (Path::new("/none_c.wasm"), comp_p, Path::new("/wd")),
            a_no_wat,
            wasip2,
            WasmAsyncifyPassPolicy::RunAsyncify,
            (vfs, &runner_err),
        )
        .is_err(),
        "missing wasm-tools on wasip2 Asyncify errors",
    )?;

    let mut tc_no_adapt = tc.clone();
    tc_no_adapt.wasi_adapter_wasm = None;
    runner_err.push_response(Ok(ok_cmd_out("")));
    runner_err.push_response(Ok(fail_cmd_out("componentize failed")));
    check(
        finalize_postlink_wasm_artifacts(
            &tc_no_adapt,
            (Path::new("/none_c.wasm"), comp_p, Path::new("/wd")),
            a_no_wat,
            wasip2,
            WasmAsyncifyPassPolicy::RunAsyncify,
            (vfs, &runner_err),
        )
        .is_err(),
        "wasm-tools component new non-zero exit errors",
    )
}

/// Covers `emit_wasm_wat_disassembly` across `wasm2wat`, `wasm-tools print`, `wasm-opt -S`, missing tool, and failure.
///
/// # Arguments
/// * `wasip1` - Target [`TargetTriple`].
/// * `args` - Parsed [`olang_driver::OlangDriverArgs`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_emit_wat_disassembler_fallbacks(
    wasip1: &TargetTriple,
    args: &olang_driver::OlangDriverArgs,
) -> OlangResult<()> {
    let mut tc = sample_wasm_toolchain();
    let runner = RecordedProcessRunner::new();
    runner.push_response(Ok(ok_cmd_out("")));
    emit_wasm_wat_disassembly(&tc, Path::new("/o.wasm"), args, wasip1, &runner)?;

    tc.wasm2wat_bin = None;
    runner.push_response(Ok(ok_cmd_out("")));
    emit_wasm_wat_disassembly(&tc, Path::new("/o.wasm"), args, wasip1, &runner)?;

    tc.wasm_tools_bin = None;
    runner.push_response(Ok(ok_cmd_out("")));
    emit_wasm_wat_disassembly(&tc, Path::new("/o.wasm"), args, wasip1, &runner)?;

    runner.push_response(Ok(fail_cmd_out("bad wat")));
    check(
        emit_wasm_wat_disassembly(&tc, Path::new("/o.wasm"), args, wasip1, &runner).is_err(),
        "WAT disassembler non-zero exit errors",
    )?;

    tc.wasm_opt_bin = None;
    check(
        emit_wasm_wat_disassembly(&tc, Path::new("/o.wasm"), args, wasip1, &runner).is_err(),
        "missing all WAT disassemblers errors",
    )
}

/// Covers `execute_driver_with_ports`, `resolve_driver_toolchain`, `build_c_stub_compile_spec`, and startup synthesis on Wasm.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn phase_w6_end_to_end_driver_pipeline_and_c_stubs_covered() -> OlangResult<()> {
    let vfs = InMemoryFs::new();
    let runner = RecordedProcessRunner::new();
    let wasip1 = TargetTriple::new("wasm32-wasip1")?;
    let threads = TargetTriple::new("wasm32-wasip1-threads")?;
    let free = TargetTriple::new("wasm32-unknown-unknown")?;
    let session = PersistentMlirSession::new();
    let mock_llvm = MockLlvmTarget::new(wasip1.clone());

    // `resolve_driver_toolchain`: missing Wasm tools propagates `Err` on executable link / `.c` stub,
    // but returns `Ok(None)` on `-emit-llvm`!
    vfs.write_bytes(Path::new("/repo/stdlib/stdlib.ml"), b"let x = 1\n")?;
    let exe_h = Some(Path::new("/repo/bin/olang"));
    let cmd_link = OlangDriverCommand::parse(&cli_vec(&["--target=wasm32-wasip1", "a.ml"]))?;
    let cmd_ll =
        OlangDriverCommand::parse(&cli_vec(&["--target=wasm32-wasip1", "-emit-llvm", "a.ml"]))?;
    let empty_env = BTreeMap::new();
    check(
        resolve_driver_toolchain(&cmd_link, exe_h, &empty_env, &vfs, &runner, &mock_llvm).is_err()
            && resolve_driver_toolchain(&cmd_ll, exe_h, &empty_env, &vfs, &runner, &mock_llvm)?
                .is_none(),
        "resolve_driver_toolchain WasmToolchainDiscovery propagation vs non-link None",
    )?;

    verify_wasm_c_stub_specs(&wasip1, &threads, &free)?;
    verify_wasm_driver_link_modes(&vfs, &wasip1, &free, &session, &mock_llvm)
}

/// Covers `build_c_stub_compile_spec` for `WasiClang` and `FreestandingWasmClang` across LTO, DWARF, and SIMD/atomics.
///
/// # Arguments
/// * `wasip1` - `wasm32-wasip1` triple.
/// * `threads` - `wasm32-wasip1-threads` triple.
/// * `free` - `wasm32-unknown-unknown` triple.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_wasm_c_stub_specs(
    wasip1: &TargetTriple,
    threads: &TargetTriple,
    free: &TargetTriple,
) -> OlangResult<()> {
    let tc_wasi = sample_wasm_toolchain();
    let mut tc_free = tc_wasi.clone();
    tc_free.c_compiler = (
        CCompilerFlavor::FreestandingWasmClang,
        PathBuf::from("/llvm/bin/clang"),
    );

    let OlangDriverCommand::Compile(a_thin) = OlangDriverCommand::parse(&cli_vec(&[
        "-O3",
        "-g",
        "-flto=thin",
        "--wasm-relaxed-simd",
        "s.c",
    ]))?
    else {
        return check(false, "Compile");
    };
    let OlangDriverCommand::Compile(a_full) =
        OlangDriverCommand::parse(&cli_vec(&["-O2", "-flto=full", "s.c"]))?
    else {
        return check(false, "Compile");
    };

    let s1 = build_c_stub_compile_spec(
        Path::new("s.c"),
        Path::new("s.o"),
        &a_thin,
        threads,
        Some(&tc_wasi),
    );
    let mut tc_wasi_no_sr = tc_wasi;
    tc_wasi_no_sr.wasi_crt.wasi_sysroot_dir = None;
    let _ = build_c_stub_compile_spec(
        Path::new("s.c"),
        Path::new("s.o"),
        &a_thin,
        wasip1,
        Some(&tc_wasi_no_sr),
    );
    let s2 = build_c_stub_compile_spec(
        Path::new("s.c"),
        Path::new("s.o"),
        &a_full,
        free,
        Some(&tc_free),
    );
    tc_free.clang_resource_include_dir = None;
    let _ = build_c_stub_compile_spec(
        Path::new("s.c"),
        Path::new("s.o"),
        &a_full,
        free,
        Some(&tc_free),
    );
    check(
        s1.args.iter().any(|x| x == "--sysroot=/wasi-sysroot")
            && s1.args.iter().any(|x| x == "-matomics")
            && s1.args.iter().any(|x| x == "-mrelaxed-simd")
            && s1.args.iter().any(|x| x == "-gdwarf-4")
            && s1.args.iter().any(|x| x == "-flto=thin")
            && s2.args.iter().any(|x| x == "-ffreestanding")
            && s2.args.iter().any(|x| x == "-isystem")
            && s2.args.iter().any(|x| x == "-flto=full"),
        "WasiClang and FreestandingWasmClang C stub arguments verified",
    )
}

/// Exercises `execute_driver_with_ports` across WASI `Command`, WASI `Reactor`, freestanding `--emit-js`, and Split-DWARF.
///
/// # Arguments
/// * `vfs` - [`InMemoryFs`] store.
/// * `wasip1` - `wasm32-wasip1` triple.
/// * `free` - `wasm32-unknown-unknown` triple.
/// * `session` - Shared [`PersistentMlirSession`].
/// * `mock_llvm` - [`MockLlvmTarget`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_wasm_driver_link_modes(
    vfs: &InMemoryFs,
    wasip1: &TargetTriple,
    free: &TargetTriple,
    session: &PersistentMlirSession,
    mock_llvm: &MockLlvmTarget,
) -> OlangResult<()> {
    let tc = sample_wasm_toolchain();
    vfs.write_bytes(
        Path::new("/wasi-sysroot/lib/wasm32-wasip1/crt1-command.o"),
        b"\0asm\x01\x00\x00\x00",
    )?;
    vfs.write_bytes(
        Path::new("/wasi-sysroot/lib/wasm32-wasip1/crt1-reactor.o"),
        b"\0asm\x01\x00\x00\x00",
    )?;
    vfs.write_bytes(
        Path::new("/wasi-sysroot/lib/wasm32-wasip1/libc.a"),
        b"!<arch>\n",
    )?;
    vfs.write_bytes(
        Path::new("/src/app.ml"),
        b"module Sub = struct let s = 1 end\nlet add (a : int) (b : int) : int = a + b + Sub.s - 1 [@@wasm_export \"add\"]\n",
    )?;

    // 1) `-emit-llvm-dialect` and `-emit-llvm` on Wasm:
    let mut mlir_be = LazyMeliorBackend::new();
    let runner = RecordedProcessRunner::new();
    let mut ports = DriverPorts {
        fs: vfs,
        runner: &runner,
        mlir_backend: &mut mlir_be,
        mlir_session: session,
        llvm_target: mock_llvm,
    };
    let cmd_mlir = OlangDriverCommand::parse(&cli_vec(&[
        "-nostdlib",
        "--target=wasm32-wasip1",
        "-emit-llvm-dialect",
        "/src/app.ml",
    ]))?;
    let out_mlir = execute_driver_with_ports(&cmd_mlir, None, &mut ports)?;
    check(
        !out_mlir.stdout.contains("!llvm.ptr<1>"),
        "-emit-llvm-dialect uses WasmLinearShadowStack on Wasm",
    )?;

    // 2) WASI `Command` link with `crt1-command.o` + `--wasm-split-dwarf`, then WASI `Reactor` link with `crt1-reactor.o`:
    let scripted = ScriptedWasmRunner::new(vfs);
    scripted.push_step(|_, fs| {
        let mut w = Vec::new();
        w.extend_from_slice(&WASM_MAGIC);
        w.extend_from_slice(&WASM_CORE_V1_VERSION);
        fs.write_bytes(Path::new("/out/cmd.wasm"), &w)?;
        Ok(ok_cmd_out(""))
    });
    scripted.push_step(|_, _| Ok(ok_cmd_out("")));
    scripted.push_step(|_, _| Ok(ok_cmd_out("")));
    scripted.push_step(|_, _| Ok(fail_cmd_out("wasm-ld link boom")));

    let mut s_ports = DriverPorts {
        fs: vfs,
        runner: &scripted,
        mlir_backend: &mut mlir_be,
        mlir_session: session,
        llvm_target: mock_llvm,
    };
    let cmd_wasi_cmd = OlangDriverCommand::parse(&cli_vec(&[
        "-nostdlib",
        "--target=wasm32-wasip1",
        "-g",
        "--wasm-split-dwarf",
        "--no-wasm-opt",
        "/src/app.ml",
        "-o",
        "/out/cmd.wasm",
    ]))?;
    let _ = execute_driver_with_ports(&cmd_wasi_cmd, Some(&tc), &mut s_ports)?;
    check(
        vfs.exists(Path::new("/out/cmd.debug.wasm")),
        "--wasm-split-dwarf emitted /out/cmd.debug.wasm during link",
    )?;

    let cmd_wasi_react = OlangDriverCommand::parse(&cli_vec(&[
        "-nostdlib",
        "--target=wasm32-wasip1",
        "--wasm-exec-model=reactor",
        "--no-wasm-opt",
        "/src/app.ml",
        "-o",
        "/out/react.wasm",
    ]))?;
    let _ = execute_driver_with_ports(&cmd_wasi_react, Some(&tc), &mut s_ports)?;
    let _ = wasip1;
    verify_freestanding_wasm_link_and_lto_startup(&tc, free, &mut s_ports)
}

/// Verifies freestanding `wasm32-unknown-unknown --emit-js --emit-wit`, link failure, and `ThinLTO` startup.
///
/// # Arguments
/// * `tc` - [`DriverToolchainPaths`].
/// * `free` - `wasm32-unknown-unknown` triple.
/// * `s_ports` - Mutable [`DriverPorts`] wired to `ScriptedWasmRunner`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_freestanding_wasm_link_and_lto_startup(
    tc: &DriverToolchainPaths,
    free: &TargetTriple,
    s_ports: &mut DriverPorts<'_>,
) -> OlangResult<()> {
    let mut tc_free = tc.clone();
    tc_free.wasi_crt = WasiCrtArtifacts::default();
    let cmd_free = OlangDriverCommand::parse(&cli_vec(&[
        "-nostdlib",
        "--target=wasm32-unknown-unknown",
        "--no-wasm-opt",
        "--emit-js",
        "--emit-wit",
        "/src/app.ml",
        "-o",
        "/out/free.wasm",
    ]))?;
    s_ports.fs.write_bytes(
        Path::new("/src/app_str.ml"),
        b"let k = 1 [@@wasm_export \"k\"]\nlet id_s (s : string) : string = s [@@wasm_export \"id_s\"]\n",
    )?;
    let cmd_free_str = OlangDriverCommand::parse(&cli_vec(&[
        "-nostdlib",
        "--target=wasm32-unknown-unknown",
        "--no-wasm-opt",
        "--emit-js",
        "/src/app_str.ml",
        "-o",
        "/out/free_str.wasm",
    ]))?;
    let _ = execute_driver_with_ports(&cmd_free, Some(&tc_free), s_ports)?;
    check(
        s_ports.fs.exists(Path::new("/out/free.mjs"))
            && s_ports.fs.exists(Path::new("/out/free.d.ts"))
            && s_ports.fs.exists(Path::new("/out/free.wit")),
        "freestanding link emitted .mjs, .d.ts, and .wit",
    )?;

    check(
        execute_driver_with_ports(&cmd_free_str, Some(&tc_free), s_ports).is_err(),
        "non-zero wasm-ld exit errors with NativeLink after string-bridge + olang_global leaf export",
    )?;

    let OlangDriverCommand::Compile(a_lto) =
        OlangDriverCommand::parse(&cli_vec(&["-O3", "-flto=thin", "/src/app.ml"]))?
    else {
        return check(false, "Compile");
    };
    let u_shadow = LinkedUnitSpec::from_unit_name_with_frametable_mode(
        "App",
        FrametableRegistrationMode::ShadowStackTable,
    );
    let _ = compile_startup_object_with_toolchain(
        &[u_shadow],
        &a_lto,
        Path::new("/wd_s"),
        free,
        None,
        s_ports,
    )?;
    Ok(())
}

/// Covers `desugar_wat_return_calls`, `extract_oml_c_call_arities`, Harvard extern stub normalization, and `wasm_asyncify_leaf` no-op stubs.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn phase_w6_harvard_extern_normalization_return_calls_and_noop_asyncify_covered() -> OlangResult<()>
{
    let wat_in = "(module (data (i32.const 0) \"a\\\\\\\"(return_call $skip)\")\n (func $f (return_call $g (i32.const 1)) (return_call_indirect (type $t) (i32.const 0)) (return_call_ref $tr (ref.null func)) (return_call_other $x)))\n";
    let desugared = desugar_wat_return_calls(wat_in);
    check(
        desugared.contains("\"(return_call $skip)\"")
            && desugared.contains("(return (call $g (i32.const 1)))")
            && desugared.contains("(return (call_indirect (type $t) (i32.const 0)))")
            && desugared.contains("(return (call_ref $tr (ref.null func)))")
            && desugared.contains("(return_call_other $x)"),
        "desugar_wat_return_calls handles strings, escapes, and all 3 return_call forms",
    )?;

    check(
        synthesize_wasm_noop_asyncify_stubs_mlir(b"!<arch>\n").is_none()
            && synthesize_wasm_noop_asyncify_stubs_mlir(
                b"xx_8olang_rt4arch10wasm_fiber18wasm_asyncify_leaf",
            )
            .is_none()
            && synthesize_wasm_noop_asyncify_stubs_mlir(
                b"_RNvNtNtNtCs_8olang_rt4arch10wasm_fiber18wasm_asyncify_leaf",
            )
            .is_none()
            && synthesize_wasm_noop_asyncify_stubs_mlir(
                b"_RNvNtNtNtCs$bad_8olang_rt4arch10wasm_fiber18wasm_asyncify_leaf",
            )
            .is_none()
            && synthesize_wasm_noop_asyncify_stubs_mlir(
                b"!<arch>\n_RNvNtNtNtCsAb12_8olang_rt4arch10wasm_fiber18wasm_asyncify_leaf21asyncify_start_unwind",
            )
            .is_some_and(|m| m.contains("18asyncify_get_state")),
        "synthesize_wasm_noop_asyncify_stubs_mlir all branches",
    )?;

    verify_harvard_extern_stub_rewriting_and_oml_arities()?;
    verify_wasip2_native_crt_link_and_noop_asyncify_obj()
}

/// Covers `extract_oml_c_call_arities` and textual/in-memory Harvard extern function stub normalization.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_harvard_extern_stub_rewriting_and_oml_arities() -> OlangResult<()> {
    let vt = MlirType::Oml(OmlType::Value);
    let v = |id| SsaVal { id, ty: vt };
    let oml = MlirModuleSpec {
        functions: vec![FunctionSpec {
            debug: olang_mlir::builder::FunctionDebugInfo::empty(),
            sym_name: String::from("f"),
            visibility: SymbolVisibility::Public,
            arg_types: vec![],
            ret_types: vec![],
            num_ssa_vals: 6,
            blocks: vec![BlockSpec {
                args: vec![],
                ops: vec![
                    OpKind::Generic {
                        op_name: String::from("builtin.unrealized_conversion_cast"),
                        operands: vec![],
                        results: vec![],
                        attrs: vec![],
                    },
                    OpKind::Generic {
                        op_name: String::from("builtin.unrealized_conversion_cast"),
                        operands: vec![],
                        results: vec![v(1)],
                        attrs: vec![(String::from("other"), MlirAttr::SymRef(String::from("x")))],
                    },
                    OpKind::Generic {
                        op_name: String::from("builtin.unrealized_conversion_cast"),
                        operands: vec![],
                        results: vec![v(2)],
                        attrs: vec![(
                            String::from("sym_name"),
                            MlirAttr::Str(String::from("my_c_ext")),
                        )],
                    },
                    OpKind::Generic {
                        op_name: String::from("oml.c_call_gc"),
                        operands: vec![v(0)],
                        results: vec![v(3)],
                        attrs: vec![],
                    },
                    OpKind::Generic {
                        op_name: String::from("oml.c_call_gc"),
                        operands: vec![v(0), v(99), v(1)],
                        results: vec![v(4)],
                        attrs: vec![],
                    },
                    OpKind::Generic {
                        op_name: String::from("oml.c_call_gc"),
                        operands: vec![v(0), v(2), v(1), v(1), v(1)],
                        results: vec![v(5)],
                        attrs: vec![],
                    },
                    OpKind::Generic {
                        op_name: String::from("oml.nop"),
                        operands: vec![],
                        results: vec![],
                        attrs: vec![],
                    },
                    OpKind::FuncReturn { operands: vec![] },
                ],
            }],
        }],
    };
    let arities = extract_oml_c_call_arities(&oml);
    check(
        arities.get("my_c_ext") == Some(&3),
        "extract_oml_c_call_arities extracted 3-arg C external",
    )?;

    let txt_in = "\
module {
  llvm.mlir.global external @olang_global_M_x() {addr_space = 0 : i32} : i64
  llvm.mlir.global external @olang_prim_M_f() {addr_space = 0 : i32} : i64
  llvm.mlir.global external @olang_rt_stdlib_prim() {addr_space = 0 : i32} : i64
  llvm.mlir.global external @olang_rt_try_region() {addr_space = 0 : i32} : i64
  llvm.mlir.global external @caml_hash() {addr_space = 0 : i32} : i64
  llvm.mlir.global external @caml_copy_int32() {addr_space = 0 : i32} : i64
  llvm.mlir.global external @caml_domain_state_ptr() {addr_space = 0 : i32} : i64
  llvm.mlir.global external @olang_custom_int32_ops() {addr_space = 0 : i32} : i64
  llvm.func @T__entry(%ds: !llvm.ptr) -> i64 {
    %c = llvm.mlir.constant(1 : i64) : i64
    llvm.return %c : i64
  }
}
";
    let txt_out = append_unit_export_wrappers_with_mode(
        txt_in,
        "T",
        &[],
        GcRootLoweringMode::WasmLinearShadowStack,
        "",
    );
    check(
        txt_out.contains("llvm.func @olang_rt_stdlib_prim(i64, i64, !llvm.ptr) -> i64")
            && txt_out.contains("llvm.func @caml_copy_int32(i32) -> i64")
            && txt_out.contains("llvm.func @caml_domain_state_ptr() -> !llvm.ptr")
            && txt_out.contains("llvm.mlir.global external @olang_custom_int32_ops()"),
        "textual Wasm Harvard extern stub rewriting verified",
    )?;
    verify_in_memory_harvard_extern_stubs(&arities)
}

/// Covers every `WasmExternFnShape` branch in `rewrite_wasm_extern_fn_stubs_in_memory`.
///
/// # Arguments
/// * `arities` - Extracted `oml.c_call_gc` arities map.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_in_memory_harvard_extern_stubs(arities: &BTreeMap<String, usize>) -> OlangResult<()> {
    let session = PersistentMlirSession::new();
    let loc = MlirLocation::unknown(session.context());
    let b = session.new_llvm_builder()?;
    for g in [
        "olang_global_Ext_g",
        "olang_prim_Ext_p",
        "olang_rt_stdlib_prim",
        "olang_rt_try_region",
        "caml_hash",
        "caml_copy_int32",
        "caml_domain_state_ptr",
        "my_c_ext",
        "olang_custom_int64_ops",
    ] {
        b.declare_external_global(g, b.i64_type(), LlvmGlobalMutability::Mutable)?;
    }
    b.declare_external_func(
        "olang_rt_promote_shared",
        &[b.i64_type()],
        Some(b.i64_type()),
        olang_types::GcLeafStatus::MayTriggerGc,
    )?;
    let er = MlirRegion::new();
    let eb = er.append_block(MlirBlock::new(&[(b.ptr_type(), loc)]));
    let one = b.const_i64(&eb, 1)?;
    b.return_val(&eb, one)?;
    b.define_func(
        "Im__entry",
        &[b.ptr_type()],
        Some(b.i64_type()),
        LlvmFuncConfig::default(),
        er,
    )?;
    let m = b.finish_verified_module()?;
    let _wrapped = append_unit_export_wrappers_in_memory_with_c_calls(
        &session,
        m,
        "Im",
        (&[], arities),
        GcRootLoweringMode::WasmLinearShadowStack,
        "",
    )?;
    Ok(())
}

/// Covers native `wasm32-wasip2` `crt1` Component link spec and `maybe_compile_wasm_noop_asyncify_object` (`LtoMode` + missing `libolang_rt.a`).
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_wasip2_native_crt_link_and_noop_asyncify_obj() -> OlangResult<()> {
    let vfs = InMemoryFs::new();
    let wasip2 = TargetTriple::new("wasm32-wasip2")?;
    let mut tc = sample_wasm_toolchain();
    tc.linker = (
        NativeLinkerFlavor::WasmComponentLd,
        PathBuf::from("/llvm/bin/wasm-component-ld"),
    );
    tc.wasi_crt = WasiCrtArtifacts {
        wasi_sysroot_dir: None,
        crt1_command_obj: Some(PathBuf::from("/sr/crt1-command.o")),
        crt1_reactor_obj: None,
        libc_archive: Some(PathBuf::from("/sr/libc.a")),
    };
    vfs.write_bytes(Path::new("/sr/crt1-command.o"), b"o")?;
    vfs.write_bytes(Path::new("/sr/libc.a"), b"a")?;
    let OlangDriverCommand::Compile(a_p2) = OlangDriverCommand::parse(&cli_vec(&["-O2", "a.ml"]))?
    else {
        return check(false, "Compile");
    };
    let s_p2_crt = build_wasm_ld_link_spec(
        &WasmLdLinkRequest {
            tc: &tc,
            link_objects: &[PathBuf::from("u.o")],
            prepared_stdlib: None,
            extra_exports: &[],
            exe_out: Path::new("comp.wasm"),
            args: &a_p2,
            triple: &wasip2,
            strip_coord: WasmStripCoordination::StripInLinker,
        },
        &vfs,
    )?;
    check(
        !s_p2_crt.args.iter().any(|x| x == "--wasi-adapter")
            && !s_p2_crt.args.iter().any(|x| x == "--strip-all")
            && s_p2_crt.args.iter().any(|x| x == "--strip-debug"),
        "wasip2 with native crt1-command.o omits --wasi-adapter and uses --strip-debug",
    )?;

    // Exercise `maybe_compile_wasm_noop_asyncify_object` across missing rt, no-leaf rt, Disabled LTO, and ThinLTO:
    vfs.write_bytes(Path::new("/src/m.ml"), b"let x = 1\n")?;
    let scripted = ScriptedWasmRunner::new(&vfs);
    scripted.push_step(|_, _| Ok(ok_cmd_out("")));
    scripted.push_step(|_, _| Ok(ok_cmd_out("")));
    scripted.push_step(|_, _| Ok(ok_cmd_out("")));
    let mut mlir_be = LazyMeliorBackend::new();
    let session = PersistentMlirSession::new();
    let mock_llvm = MockLlvmTarget::new(wasip2);
    let mut ports = DriverPorts {
        fs: &vfs,
        runner: &scripted,
        mlir_backend: &mut mlir_be,
        mlir_session: &session,
        llvm_target: &mock_llvm,
    };
    let mut tc_free = sample_wasm_toolchain();
    tc_free.wasi_crt = WasiCrtArtifacts::default();
    let cmd_nolto = OlangDriverCommand::parse(&cli_vec(&[
        "-nostdlib",
        "--target=wasm32-unknown-unknown",
        "--no-wasm-opt",
        "/src/m.ml",
        "-o",
        "/out/m1.wasm",
    ]))?;
    // 1) `tc_free.libolang_rt_path` does NOT exist on `vfs` -> `Ok(None)`:
    let _ = execute_driver_with_ports(&cmd_nolto, Some(&tc_free), &mut ports)?;
    // 2) `libolang_rt.a` exists WITH `wasm_asyncify_leaf` under `LtoMode::Disabled` and `LtoMode::ThinLto`:
    vfs.write_bytes(
        &tc_free.libolang_rt_path,
        b"!<arch>\n_RNvNtNtNtCsZz99_8olang_rt4arch10wasm_fiber18wasm_asyncify_leaf21asyncify_start_unwind",
    )?;
    let _ = execute_driver_with_ports(&cmd_nolto, Some(&tc_free), &mut ports)?;
    let cmd_lto = OlangDriverCommand::parse(&cli_vec(&[
        "-nostdlib",
        "--target=wasm32-unknown-unknown",
        "-flto=thin",
        "--no-wasm-opt",
        "/src/m.ml",
        "-o",
        "/out/m2.wasm",
    ]))?;
    let _ = execute_driver_with_ports(&cmd_lto, Some(&tc_free), &mut ports)?;
    Ok(())
}

/// Covers remaining branch edges across `olang-driver` `WebAssembly` modules.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn phase_w6_remaining_branch_edges_covered() -> OlangResult<()> {
    // 1) `cli.rs`: `--wasm-max-memory` alone (valid & unaligned) + `effective_wasm_memory_bounds` unaligned initial/max:
    let wasip1 = TargetTriple::new("wasm32-wasip1")?;
    let wasip2 = TargetTriple::new("wasm32-wasip2")?;
    let free = TargetTriple::new("wasm32-unknown-unknown")?;
    let OlangDriverCommand::Compile(mut a_max_only) =
        OlangDriverCommand::parse(&cli_vec(&["--wasm-max-memory=262144", "a.ml"]))?
    else {
        return check(false, "Compile");
    };
    check(
        OlangDriverCommand::parse(&cli_vec(&["--wasm-max-memory=100", "a.ml"])).is_err(),
        "unaligned --wasm-max-memory alone rejected",
    )?;
    olang_rt::ffi::promote_current_domain_minor()?;
    let _ = olang_rt::ports::active_domain_threading_support();
    let _ = olang_rt::ports::active_wasm_host_io_port();
    a_max_only.wasm_max_memory_bytes = Some(100);
    check(
        a_max_only.effective_wasm_memory_bounds(&wasip1).is_err(),
        "unaligned max_pages rejected",
    )?;
    a_max_only.wasm_max_memory_bytes = Some(262_144);
    a_max_only.wasm_initial_memory_bytes = Some(9_000_000);
    check(
        a_max_only.effective_wasm_memory_bounds(&wasip1).is_err(),
        "unaligned init_pages rejected",
    )?;

    // 2) `wasm_bindings.rs`: digit-leading JS identifier (`ok_start == false`) + `sanitize_wit_ident` `"Abc"`:
    let digit_spec = WasmModuleBindingsSpec {
        unit_name: String::from("Abc"),
        exports: vec![WasmExportSpec {
            ocaml_name: String::from("f"),
            export_name: String::from("9bad"),
            params: vec![WasmParamSpec {
                name: String::from("0p"),
                kind: WasmAbiValueKind::Int32,
            }],
            return_kind: WasmAbiValueKind::Int32,
        }],
        imports: vec![],
    };
    let mjs_d = generate_esm_mjs_source(&digit_spec, "d.wasm");
    let dts_d = generate_typescript_dts_source(&digit_spec, "d.wasm");
    check(
        mjs_d.contains("\"9bad\"")
            && dts_d.contains("\"9bad\"")
            && sanitize_wit_ident("Abc", "fb") == "abc",
        "digit-leading JS property quoting and leading-uppercase WIT ident",
    )?;

    // 3) `stdlib_cache.rs`: repo layout (`!ends_with("share/olang")`) + discovered `clang` (`Some(cc_pair)`):
    let vfs_repo = InMemoryFs::new();
    vfs_repo.write_bytes(Path::new("/repo/stdlib/stdlib.ml"), b"let x = 1\n")?;
    vfs_repo.write_bytes(
        Path::new("/repo/lib/wasm32-wasip1/libolang_rt.a"),
        b"!<arch>\n",
    )?;
    vfs_repo.write_bytes(Path::new("/repo/bin/wasm-ld"), b"ld")?;
    vfs_repo.write_bytes(Path::new("/repo/bin/llvm-ar"), b"ar")?;
    vfs_repo.write_bytes(Path::new("/repo/bin/clang"), b"cc")?;
    let runner = RecordedProcessRunner::new();
    let tc_repo = DriverToolchainPaths::discover_for_target(
        &TargetToolchainQuery {
            exe_hint: Some(Path::new("/repo/bin/olang")),
            profile: RuntimeBuildProfile::ReleasePreferred,
            target_triple: &wasip1,
            lto_mode: LtoMode::Disabled,
            linker_override: LinkerOverride::Auto,
            wasi_sysroot: None,
            wasm_exec_model: None,
            c_stub_req: CStubRequirement::NoCStubs,
            env: &BTreeMap::new(),
        },
        &vfs_repo,
        &runner,
    )?;
    check(
        tc_repo.cc_bin == Path::new("/repo/bin/clang"),
        "discover_for_target applies discovered clang onto DriverToolchainPaths",
    )?;

    verify_remaining_wasm_toolchain_edges(&wasip2, &free)?;
    verify_remaining_wasm_postlink_edges(&wasip1, &wasip2)?;
    verify_remaining_wasm_driver_link_edges(&wasip1, &wasip2)
}

/// Covers remaining `wasm_toolchain.rs` sysroot, env, and `clang` branches.
///
/// # Arguments
/// * `wasip2` - `wasm32-wasip2` triple.
/// * `free` - `wasm32-unknown-unknown` triple.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_remaining_wasm_toolchain_edges(
    wasip2: &TargetTriple,
    free: &TargetTriple,
) -> OlangResult<()> {
    let vfs = InMemoryFs::new();
    let runner = RecordedProcessRunner::new();
    vfs.create_dir_all(Path::new("/rs"))?;
    vfs.create_dir_all(Path::new("/rs/lib/rustlib/x86_64-unknown-linux-gnu/bin"))?;
    vfs.write_bytes(
        Path::new("/rs/lib/rustlib/x86_64-unknown-linux-gnu/bin/gcc-ld/wasm-ld"),
        b"ld",
    )?;
    vfs.write_bytes(
        Path::new("/rs/lib/rustlib/x86_64-unknown-linux-gnu/bin/wasm-component-ld"),
        b"cld",
    )?;
    vfs.write_bytes(
        Path::new("/rs/lib/rustlib/x86_64-unknown-linux-gnu/bin/llvm-ar"),
        b"ar",
    )?;
    vfs.write_bytes(Path::new("/llvm_no_inc/bin/clang"), b"cc")?;

    let env = BTreeMap::from([
        (String::from("OLANG_WASM_LD"), String::from("   ")),
        (String::from("OLANG_RUSTC_SYSROOT"), String::from("/rs")),
        (String::from("WASI_SYSROOT"), String::from("/missing_wsr")),
        (String::from("PATH"), String::from("/llvm_no_inc/bin")),
    ]);
    // 1) `exe_hint = None`, `repo_or_sdk_root = None`, `wasi_sysroot = None`, `Some(rust_sysroot)`, `Command`, `NoCStubs`:
    let tc1 = resolve_wasm_toolchain(
        &WasmDiscoveryRequest {
            target_triple: wasip2,
            exe_hint: None,
            repo_or_sdk_root: None,
            wasi_sysroot_override: None,
            exec_model: WasmExecModel::Command,
            c_stub_req: CStubRequirement::NoCStubs,
            env: &env,
        },
        &vfs,
        &runner,
    )?;
    // 2) `exe_hint = Some("/olang")` (where `exe_dir = "/"` has `exe_dir.parent() == None`) + `RequiresCCompiler` (hits `fast_inc` miss):
    let tc2 = resolve_wasm_toolchain(
        &WasmDiscoveryRequest {
            target_triple: free,
            exe_hint: Some(Path::new("/olang")),
            repo_or_sdk_root: None,
            wasi_sysroot_override: None,
            exec_model: WasmExecModel::Reactor,
            c_stub_req: CStubRequirement::RequiresCCompiler,
            env: &env,
        },
        &vfs,
        &runner,
    )?;
    // 3) `wasip2` with `exe_hint = Some("/olang")` hits `exe_dir.parent() == None` in `resolve_wasi_preview1_adapter_wasm`:
    let _ = resolve_wasm_toolchain(
        &WasmDiscoveryRequest {
            target_triple: wasip2,
            exe_hint: Some(Path::new("/olang")),
            repo_or_sdk_root: None,
            wasi_sysroot_override: None,
            exec_model: WasmExecModel::Reactor,
            c_stub_req: CStubRequirement::NoCStubs,
            env: &env,
        },
        &vfs,
        &runner,
    )?;
    let empty_fs = InMemoryFs::new();
    let req_miss_gcc = WasmDiscoveryRequest {
        target_triple: free,
        exe_hint: None,
        repo_or_sdk_root: None,
        wasi_sysroot_override: None,
        exec_model: WasmExecModel::Reactor,
        c_stub_req: CStubRequirement::NoCStubs,
        env: &BTreeMap::new(),
    };
    check(
        tc1.c_compiler.is_some()
            && tc1.clang_resource_include_dir.is_none()
            && tc2.clang_resource_include_dir.is_none()
            && resolve_wasm_ld(&req_miss_gcc, &[PathBuf::from("/no_gcc")], &empty_fs).is_err(),
        "rust_sysroot, WASI_SYSROOT, whitespace env, NoCStubs clang, and missing gcc-ld covered",
    )
}

/// Covers remaining `wasm_postlink.rs` validator, linker, and `wasm-opt` branches.
///
/// # Arguments
/// * `wasip1` - `wasm32-wasip1` triple.
/// * `wasip2` - `wasm32-wasip2` triple.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_remaining_wasm_postlink_edges(
    wasip1: &TargetTriple,
    wasip2: &TargetTriple,
) -> OlangResult<()> {
    let vfs = InMemoryFs::new();
    for got_mod in ["GOT.mem", "GOT.func"] {
        let mut w = Vec::new();
        w.extend_from_slice(&WASM_MAGIC);
        w.extend_from_slice(&WASM_CORE_V1_VERSION);
        let mut imp = Vec::new();
        push_leb(1, &mut imp);
        push_wasm_str(&mut imp, got_mod);
        push_wasm_str(&mut imp, "sym");
        imp.extend_from_slice(&[0x00, 0x00]);
        push_wasm_sec(&mut w, 2, &imp);
        let p = PathBuf::from(format!("/got_{got_mod}.wasm"));
        vfs.write_bytes(&p, &w)?;
        check(
            verify_wasm_binary_sections(
                &p,
                wasip1,
                AsyncifyImportCheck::AllowPreOptimization,
                &vfs,
            )
            .is_err(),
            "GOT.mem / GOT.func dynamic relocation import rejected",
        )?;
    }

    // `build_wasm_ld_link_spec`: `wasip2` with `WasmLd` flavor, `WasmComponentLd` with `wasm_ld_bin = None` & `!has_wasi_crt`,
    // missing `prepared_stdlib.archive_path`, and missing `libc.a`:
    let mut tc = sample_wasm_toolchain();
    let OlangDriverCommand::Compile(mut a) = OlangDriverCommand::parse(&cli_vec(&[
        "-O2",
        "--wasm-split-dwarf",
        "--emit-wat",
        "a.ml",
    ]))?
    else {
        return check(false, "Compile");
    };
    let miss_prep = olang_driver::PreparedStdlib {
        cmi_dir: PathBuf::from("/no/cmi"),
        archive_path: PathBuf::from("/no/stdlib.a"),
        linked_units: vec![],
    };
    let _ = build_wasm_ld_link_spec(
        &WasmLdLinkRequest {
            tc: &tc,
            link_objects: &[],
            prepared_stdlib: Some(&miss_prep),
            extra_exports: &[],
            exe_out: Path::new("o.wasm"),
            args: &a,
            triple: wasip2,
            strip_coord: WasmStripCoordination::StripInLinker,
        },
        &vfs,
    )?;
    tc.linker = (
        NativeLinkerFlavor::WasmComponentLd,
        PathBuf::from("/llvm/bin/wasm-component-ld"),
    );
    tc.wasm_ld_bin = None;
    tc.wasi_crt = WasiCrtArtifacts::default();
    let s_ad = build_wasm_ld_link_spec(
        &WasmLdLinkRequest {
            tc: &tc,
            link_objects: &[],
            prepared_stdlib: None,
            extra_exports: &[],
            exe_out: Path::new("o.wasm"),
            args: &a,
            triple: wasip2,
            strip_coord: WasmStripCoordination::DeferStripToPostLink,
        },
        &vfs,
    )?;
    let s_opt_split = build_wasm_opt_spec(
        Path::new("wasm-opt"),
        Path::new("in.wasm"),
        Path::new("out.wasm"),
        &a,
        wasip1,
        WasmAsyncifyPassPolicy::SkipAsyncify,
    );
    check(
        s_ad.args.iter().any(|x| x == "--wasi-adapter")
            && !s_opt_split.args.iter().any(|x| x == "--strip-debug"),
        "--wasi-adapter without CRT and no --strip-debug when SplitDebugFile",
    )?;

    let mut big_dbg = Vec::new();
    big_dbg.extend_from_slice(&WASM_MAGIC);
    big_dbg.extend_from_slice(&WASM_CORE_V1_VERSION);
    let mut dbg_custom = Vec::new();
    push_wasm_str(&mut dbg_custom, ".debug_info");
    dbg_custom.extend_from_slice(&[0xAB; 160]);
    push_wasm_sec(&mut big_dbg, 0, &dbg_custom);
    let long_dwarf_path = PathBuf::from(format!("/{}.wasm", "x".repeat(120)));
    vfs.write_bytes(&long_dwarf_path, &big_dbg)?;
    let _ = split_wasm_dwarf_sections(&long_dwarf_path, &vfs)?;

    verify_remaining_finalize_postlink_edges(&vfs, &mut a, wasip1, wasip2)
}

/// Covers remaining `finalize_postlink_wasm_artifacts` branches for `Asyncify` and `SplitDebugFile`.
///
/// # Arguments
/// * `vfs` - Virtual filesystem fixture.
/// * `a` - Mutable driver CLI arguments.
/// * `wasip1` - `wasm32-wasip1` triple.
/// * `wasip2` - `wasm32-wasip2` triple.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_remaining_finalize_postlink_edges(
    vfs: &InMemoryFs,
    a: &mut olang_driver::OlangDriverArgs,
    wasip1: &TargetTriple,
    wasip2: &TargetTriple,
) -> OlangResult<()> {
    // (a) `wasip1` single-pass `--asyncify` on core `.wasm` with `("env","x")` + `("asyncify","start_unwind")` + `--emit-wat`:
    let mut pre1 = Vec::new();
    pre1.extend_from_slice(&WASM_MAGIC);
    pre1.extend_from_slice(&WASM_CORE_V1_VERSION);
    let mut imp1 = Vec::new();
    push_leb(2, &mut imp1);
    push_wasm_str(&mut imp1, "env");
    push_wasm_str(&mut imp1, "x");
    imp1.extend_from_slice(&[0x00, 0x00]);
    push_wasm_str(&mut imp1, "asyncify");
    push_wasm_str(&mut imp1, "start_unwind");
    imp1.extend_from_slice(&[0x00, 0x00]);
    push_wasm_sec(&mut pre1, 2, &imp1);
    vfs.write_bytes(Path::new("/wd/p1.wasm"), &pre1)?;
    let scripted = ScriptedWasmRunner::new(vfs);
    scripted.push_step(|_, fs| {
        let mut clean = Vec::new();
        clean.extend_from_slice(&WASM_MAGIC);
        clean.extend_from_slice(&WASM_CORE_V1_VERSION);
        fs.write_bytes(Path::new("/wd/p1.wasm"), &clean)?;
        Ok(ok_cmd_out(""))
    });
    scripted.push_step(|_, _| Ok(ok_cmd_out("")));
    a.wasm_dwarf_mode = WasmDwarfSplitMode::InlineSections;
    finalize_postlink_wasm_artifacts(
        &sample_wasm_toolchain(),
        (
            Path::new("/wd/p1.wasm"),
            Path::new("/wd/p1.wasm"),
            Path::new("/wd"),
        ),
        a,
        wasip1,
        WasmAsyncifyPassPolicy::RunAsyncify,
        (vfs, &scripted),
    )?;

    // (b) `("asyncify", "asyncify_start_unwind")` RHS match + `wasip2` `needs_asyncify == false` + `SplitDebugFile` on missing `exe_out`:
    let mut pre2 = Vec::new();
    pre2.extend_from_slice(&WASM_MAGIC);
    pre2.extend_from_slice(&WASM_CORE_V1_VERSION);
    let mut imp2 = Vec::new();
    push_leb(1, &mut imp2);
    push_wasm_str(&mut imp2, "asyncify");
    push_wasm_str(&mut imp2, "asyncify_start_unwind");
    imp2.extend_from_slice(&[0x00, 0x00]);
    push_wasm_sec(&mut pre2, 2, &imp2);
    vfs.write_bytes(Path::new("/wd/p2.wasm"), &pre2)?;
    scripted.push_step(|_, fs| {
        fs.write_bytes(Path::new("/wd/asyncify_pre.wat"), b"(module)\n")?;
        Ok(ok_cmd_out(""))
    });
    scripted.push_step(|_, fs| {
        fs.write_bytes(Path::new("/wd/asyncify_stage1_out.wat"), b"(module)\n")?;
        Ok(ok_cmd_out(""))
    });
    scripted.push_step(|_, fs| {
        let mut clean = Vec::new();
        clean.extend_from_slice(&WASM_MAGIC);
        clean.extend_from_slice(&WASM_CORE_V1_VERSION);
        fs.write_bytes(Path::new("/wd/p2.wasm"), &clean)?;
        Ok(ok_cmd_out(""))
    });
    a.wasm_wat_mode = WasmWatEmitMode::Disabled;
    finalize_postlink_wasm_artifacts(
        &sample_wasm_toolchain(),
        (
            Path::new("/wd/p2.wasm"),
            Path::new("/wd/p2.wasm"),
            Path::new("/wd"),
        ),
        a,
        wasip1,
        WasmAsyncifyPassPolicy::RunAsyncify,
        (vfs, &scripted),
    )?;
    a.wasm_dwarf_mode = WasmDwarfSplitMode::SplitDebugFile;
    finalize_postlink_wasm_artifacts(
        &sample_wasm_toolchain(),
        (
            Path::new("/no/p2.wasm"),
            Path::new("/no/p2.wasm"),
            Path::new("/wd"),
        ),
        a,
        wasip2,
        WasmAsyncifyPassPolicy::SkipAsyncify,
        (vfs, &scripted),
    )
}

/// Covers remaining `lib.rs` `WebAssembly` C-stub, CRT, and link branches.
///
/// # Arguments
/// * `wasip1` - `wasm32-wasip1` triple.
/// * `wasip2` - `wasm32-wasip2` triple.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_remaining_wasm_driver_link_edges(
    wasip1: &TargetTriple,
    wasip2: &TargetTriple,
) -> OlangResult<()> {
    let mut tc = sample_wasm_toolchain();
    let OlangDriverCommand::Compile(a_nolto_c) =
        OlangDriverCommand::parse(&cli_vec(&["-O2", "s.c"]))?
    else {
        return check(false, "Compile");
    };
    let _ = build_c_stub_compile_spec(
        Path::new("s.c"),
        Path::new("s.o"),
        &a_nolto_c,
        wasip1,
        Some(&tc),
    );

    let vfs = InMemoryFs::new();
    vfs.write_bytes(Path::new("/src/m.ml"), b"let x = 1\n")?;
    // `libolang_rt.a` WITHOUT `wasm_asyncify_leaf` hits `synthesize_wasm_noop_asyncify_stubs_mlir -> None` (line 2453)!
    vfs.write_bytes(&tc.libolang_rt_path, b"!<arch>\n")?;
    // `crt1-command.o` exists, `libc.a` does NOT exist -> hits `ports.fs.exists(crt1) && !ports.fs.exists(libc)`!
    vfs.write_bytes(
        Path::new("/wasi-sysroot/lib/wasm32-wasip1/crt1-command.o"),
        b"o",
    )?;
    let scripted = ScriptedWasmRunner::new(&vfs);
    for _ in 0..10 {
        scripted.push_step(|_, _| Ok(ok_cmd_out("")));
    }
    let mut mlir_be = LazyMeliorBackend::new();
    let session = PersistentMlirSession::new();
    let mock_llvm = MockLlvmTarget::new(wasip2.clone());
    let mut ports = DriverPorts {
        fs: &vfs,
        runner: &scripted,
        mlir_backend: &mut mlir_be,
        mlir_session: &session,
        llvm_target: &mock_llvm,
    };

    // 1) `wasip1 -O3` (`will_run_opt == true` via `tc.wasm_opt_bin.is_some()` + `crt1` exists without `libc.a` + plain `libolang_rt.a`):
    let cmd_p1_opt = OlangDriverCommand::parse(&cli_vec(&[
        "-nostdlib",
        "--target=wasm32-wasip1",
        "-O3",
        "/src/m.ml",
        "-o",
        "/out/p1_opt.wasm",
    ]))?;
    let _ = execute_driver_with_ports(&cmd_p1_opt, Some(&tc), &mut ports)?;

    // 2) `crt1` missing on `vfs` (`ports.fs.exists(crt1_obj) == false` on line 1643) + `wasip1 --wasm-effects=asyncify`:
    vfs.remove_file(Path::new("/wasi-sysroot/lib/wasm32-wasip1/crt1-command.o"))?;
    let cmd_p1_async = OlangDriverCommand::parse(&cli_vec(&[
        "-nostdlib",
        "--target=wasm32-wasip1",
        "--wasm-effects=asyncify",
        "/src/m.ml",
        "-o",
        "/out/p1_async.wasm",
    ]))?;
    let _ = execute_driver_with_ports(&cmd_p1_async, Some(&tc), &mut ports)?;

    // 3) `wasip2 -O2` (`is_wasip2 == true && needs_asyncify == false`) and `wasip2 --wasm-effects=asyncify` (`is_wasip2 && needs_asyncify`):
    let cmd_p2_plain = OlangDriverCommand::parse(&cli_vec(&[
        "-nostdlib",
        "--target=wasm32-wasip2",
        "-O2",
        "/src/m.ml",
        "-o",
        "/out/p2_plain.wasm",
    ]))?;
    let _ = execute_driver_with_ports(&cmd_p2_plain, Some(&tc), &mut ports)?;
    let cmd_p2_async = OlangDriverCommand::parse(&cli_vec(&[
        "-nostdlib",
        "--target=wasm32-wasip2",
        "--wasm-effects=asyncify",
        "/src/m.ml",
        "-o",
        "/out/p2_async.wasm",
    ]))?;
    let _ = execute_driver_with_ports(&cmd_p2_async, Some(&tc), &mut ports)?;

    // 4) `tc.wasm_opt_bin = None` with `-O2` (`AutoByOptLevel` -> `tc.wasm_opt_bin.is_some() || explicit_opt` both `false`)
    //    AND `--wasm-opt=O3` (`explicit_opt == true` when `tc.wasm_opt_bin.is_none()`):
    tc.wasm_opt_bin = None;
    let _ = execute_driver_with_ports(&cmd_p1_opt, Some(&tc), &mut ports)?;
    let cmd_p1_exp = OlangDriverCommand::parse(&cli_vec(&[
        "-nostdlib",
        "--target=wasm32-wasip1",
        "--wasm-opt=O3",
        "/src/m.ml",
        "-o",
        "/out/p1_exp.wasm",
    ]))?;
    check(
        execute_driver_with_ports(&cmd_p1_exp, Some(&tc), &mut ports).is_err(),
        "explicit --wasm-opt=O3 without wasm_opt_bin errors after link",
    )
}

/// Self-audits every `.rs` file in `crates/olang-driver` and `tests/lit/Driver/wasm_cross_codegen.ml`
/// against `spdx-audit`, `doc-audit`, and `hygiene-audit`.
///
/// # Errors
/// Returns [`OlangError`] on any SPDX, documentation, or hygiene violation.
#[test]
fn phase_w6_spdx_doc_and_hygiene_self_audit_passes() -> OlangResult<()> {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir
        .parent()
        .and_then(Path::parent)
        .unwrap_or(manifest_dir);
    let spdx_fs = InMemoryFs::new();
    let files = StdFs.list_files_recursive(manifest_dir)?;
    for full in files {
        let ext = full.extension().and_then(|e| e.to_str());
        if ext == Some("rs") || ext == Some("toml") {
            let src = StdFs.read_to_string(&full)?;
            let rel = full.strip_prefix(repo_root).unwrap_or(&full);
            spdx_fs.write_bytes(&Path::new("/ws").join(rel), src.as_bytes())?;
            if ext == Some("rs") {
                audit_rust_source(rel, &src)?;
                audit_rust_hygiene(rel, &src)?;
            }
        }
    }
    for rel_extra in [
        "specs/08-runtime-representation-and-ffi.md",
        "tests/lit/Driver/wasm_cross_codegen.ml",
    ] {
        let bytes = StdFs.read_bytes(&repo_root.join(rel_extra))?;
        spdx_fs.write_bytes(&Path::new("/ws").join(rel_extra), &bytes)?;
    }
    let count = audit_workspace_spdx(Path::new("/ws"), &spdx_fs)?;
    check(
        count >= 10,
        "audit_workspace_spdx verified all Phase W6 files",
    )
}
