// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `wasm-ld` / `wasm-opt` specs, WAT Asyncify rewriting, Split-DWARF, binary validation, and SPDX/hygiene audit.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use olang_codegen::{DebugInfoMode, LtoMode, MockLlvmTarget};
use olang_driver::{
    AsyncifyImportCheck, BINARYEN_ASYNCIFY_IMPORTS_ARG, CStubRequirement, DriverToolchainPaths,
    LinkedUnitSpec, LinkerOverride, OlangDriverCommand, StdlibCacheProfile, TargetToolchainQuery,
    WASM_COMPONENT_VERSION, WASM_CORE_V1_VERSION, WASM_MAGIC, WasmAsyncifyPassPolicy,
    WasmDwarfSplitMode, WasmEffectRetention, WasmLdLinkRequest, WasmStripCoordination,
    WasmWatEmitMode, append_unit_export_wrappers_in_memory, append_unit_export_wrappers_with_mode,
    build_wasm_ld_link_spec, build_wasm_opt_spec, default_llvm23_lto_candidates_for_triple,
    discover_runtime_archive_with, emit_wasm_wat_disassembly, ensure_stdlib_artifacts_with_profile,
    finalize_postlink_wasm_artifacts, msvc_toolchain::MsvcTargetArch,
    push_target_runtime_lib_candidates, requires_postlink_asyncify,
    rewrite_wat_for_binaryen_asyncify, split_wasm_dwarf_sections, stackmap_symbol_for_triple,
    stdlib_cache::RuntimeBuildProfile, synthesize_wasi_crt_reactor_startup_llvm_mlir,
    verify_wasm_binary_sections, wire_wat_asyncify_get_state,
};
use olang_error::{OlangError, OlangResult};
use olang_mlir::{
    MlirBlock, MlirLocation, MlirRegion, MlirRegionLike as _, PersistentMlirSession,
    llvm_builder::LlvmFuncConfig,
};
use olang_ports::{
    fs::{FsPort, InMemoryFs, StdFs},
    process::{CommandOutput, CommandSpec, ProcessPort, RecordedProcessRunner},
};
use olang_quality::{
    doc_audit::audit_rust_source, hygiene::audit_rust_hygiene, spdx::audit_workspace_spdx,
};
use olang_types::{
    WasmEhMode, WasmFiberMode, WasmOptMode,
    compiler::{
        ArtifactNamingConvention, GcRootLoweringMode, NativeLinkerFlavor, OptimizationLevel,
        StaticArchiverFlavor, TargetCpuPolicy, TargetTriple,
    },
};

use super::wasm_cli_and_bindings::{
    check, cli_vec, fail_cmd_out, ok_cmd_out, sample_wasm_toolchain,
};

/// Encodes `val` as unsigned LEB128 into `out` for constructing synthetic `.wasm` test payloads.
///
/// # Arguments
/// * `mut_val` - Unsigned 32-bit value.
/// * `out` - Output byte buffer.
pub(super) fn push_leb(mut mut_val: u32, out: &mut Vec<u8>) {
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
pub(super) fn push_wasm_sec(wasm: &mut Vec<u8>, sec_id: u8, payload: &[u8]) {
    wasm.push(sec_id);
    push_leb(u32::try_from(payload.len()).unwrap_or(0), wasm);
    wasm.extend_from_slice(payload);
}

/// Appends a length-prefixed UTF-8 Wasm string onto `buf`.
///
/// # Arguments
/// * `buf` - Target payload buffer.
/// * `text` - UTF-8 string slice.
pub(super) fn push_wasm_str(buf: &mut Vec<u8>, text: &str) {
    push_leb(u32::try_from(text.len()).unwrap_or(0), buf);
    buf.extend_from_slice(text.as_bytes());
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
    verify_local_flat_and_llvm_cov_runtime_discovery(&vfs, &linux)?;
    verify_llvm_ar_stdlib_cache_for_wasm(&wasip1, &linux)
}

/// Verifies `exe_hint` grandparent (`llvm-cov-target/debug/olang` -> `<cov>/debug/libolang_rt.a`),
/// shallow `/dir/olang`, and `CARGO_TARGET_DIR` runtime archive precedence before `<repo_root>/target`.
///
/// # Arguments
/// * `vfs` - Shared [`InMemoryFs`] containing `/repo/target/debug/libolang_rt.a`.
/// * `linux` - Non-Wasm [`TargetTriple`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_local_flat_and_llvm_cov_runtime_discovery(
    vfs: &InMemoryFs,
    linux: &TargetTriple,
) -> OlangResult<()> {
    vfs.write_bytes(Path::new("/cov/debug/libolang_rt.a"), b"!<arch>\n")?;
    let blank_env = BTreeMap::from([(String::from("CARGO_TARGET_DIR"), String::from("   "))]);
    let cov_found = discover_runtime_archive_with(
        Some(Path::new("/cov/llvm-cov-target/debug/olang")),
        Path::new("/repo"),
        RuntimeBuildProfile::DebugPreferred,
        ArtifactNamingConvention::Posix,
        Some(linux),
        Some(&blank_env),
        vfs,
    )?;
    let shallow_found = discover_runtime_archive_with(
        Some(Path::new("/dir/olang")),
        Path::new("/repo"),
        RuntimeBuildProfile::DebugPreferred,
        ArtifactNamingConvention::Posix,
        Some(linux),
        None,
        vfs,
    )?;
    let root_exe_found = discover_runtime_archive_with(
        Some(Path::new("/olang")),
        Path::new("/repo"),
        RuntimeBuildProfile::DebugPreferred,
        ArtifactNamingConvention::Posix,
        None,
        None,
        vfs,
    )?;
    vfs.write_bytes(Path::new("/env_tgt/debug/libolang_rt.a"), b"!<arch>\n")?;
    let env_tgt = BTreeMap::from([(String::from("CARGO_TARGET_DIR"), String::from("/env_tgt"))]);
    let env_found = discover_runtime_archive_with(
        None,
        Path::new("/repo"),
        RuntimeBuildProfile::DebugPreferred,
        ArtifactNamingConvention::Posix,
        None,
        Some(&env_tgt),
        vfs,
    )?;
    check(
        cov_found == Path::new("/cov/debug/libolang_rt.a")
            && shallow_found == Path::new("/repo/target/debug/libolang_rt.a")
            && root_exe_found == Path::new("/repo/target/debug/libolang_rt.a")
            && env_found == Path::new("/env_tgt/debug/libolang_rt.a"),
        "llvm-cov grandparent and CARGO_TARGET_DIR win before repo_root/target fallback",
    )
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
        // Binaryen --enable-compact-imports / --all-features leading byte 0x7E rejected:
        b"\0asm\x01\x00\x00\x00\x02\x1F\x01\x16wasi_snapshot_preview1\x00\x7E\x00\x05\x01\x01a".to_vec(),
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
pub(super) type WasmStepFn = fn(&CommandSpec, &InMemoryFs) -> OlangResult<CommandOutput>;

/// Callback-backed [`ProcessPort`] writing staged `.wat` / `.wasm` outputs into an [`InMemoryFs`].
#[derive(Debug)]
pub(super) struct ScriptedWasmRunner<'a> {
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
    pub(super) fn new(fs: &'a InMemoryFs) -> Self {
        Self {
            fs,
            steps: Mutex::new(Vec::new()),
        }
    }

    /// Appends a step callback onto the runner queue.
    ///
    /// # Arguments
    /// * `step` - Callback executed for the corresponding command invocation.
    pub(super) fn push_step(&self, step: WasmStepFn) {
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
