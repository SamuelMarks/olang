// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `WebAssembly` driver link modes, C stubs, Harvard extern stub normalization, and remaining Wasm branch edges.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use olang_codegen::{LtoMode, MockLlvmTarget};
use olang_driver::{
    AsyncifyImportCheck, CStubRequirement, DriverPorts, DriverToolchainPaths,
    FrametableRegistrationMode, LazyMeliorBackend, LinkedUnitSpec, LinkerOverride,
    OlangDriverCommand, TargetToolchainQuery, WASM_CORE_V1_VERSION, WASM_MAGIC, WasiCrtArtifacts,
    WasmAsyncifyPassPolicy, WasmDiscoveryRequest, WasmDwarfSplitMode, WasmLdLinkRequest,
    WasmStripCoordination, WasmWatEmitMode, append_unit_export_wrappers_in_memory_with_c_calls,
    append_unit_export_wrappers_with_mode, build_c_stub_compile_spec, build_wasm_ld_link_spec,
    build_wasm_opt_spec, compile_startup_object_with_toolchain, desugar_wat_return_calls,
    execute_driver_with_ports, extract_oml_c_call_arities, finalize_postlink_wasm_artifacts,
    generate_esm_mjs_source, generate_typescript_dts_source, resolve_driver_toolchain,
    resolve_wasm_toolchain, sanitize_wit_ident, split_wasm_dwarf_sections,
    stdlib_cache::RuntimeBuildProfile, synthesize_wasm_noop_asyncify_stubs_mlir,
    verify_wasm_binary_sections, wasm_toolchain::resolve_wasm_ld,
};
use olang_error::OlangResult;
use olang_lower_hloml::wasm_ffi::{
    WasmAbiValueKind, WasmExportSpec, WasmModuleBindingsSpec, WasmParamSpec,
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
    fs::{FsPort, InMemoryFs},
    process::RecordedProcessRunner,
};
use olang_types::{
    WasmExecModel,
    compiler::{CCompilerFlavor, GcRootLoweringMode, NativeLinkerFlavor, TargetTriple},
};

use super::wasm_cli_and_bindings::{
    check, cli_vec, fail_cmd_out, ok_cmd_out, sample_wasm_toolchain,
};
use super::wasm_postlink_and_dwarf::{ScriptedWasmRunner, push_leb, push_wasm_sec, push_wasm_str};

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
