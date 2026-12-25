// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Mocked driver phases, `LazyMeliorBackend`, in-memory export wrappers, and startup object mode tests.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use olang_codegen::{DebugInfoMode, MockCodegenFault, MockLlvmTarget, OcmxSummary};
use olang_driver::{
    CompanionLibrary, DriverPorts, DriverToolchainPaths, LazyMeliorBackend, LinkedUnitSpec,
    MeliorInitState, OlangDriverCommand, append_unit_export_wrappers_in_memory,
    compile_ml_unit_to_object, compile_startup_object, execute_driver_with_ports,
    startup::FrametableRegistrationMode,
    stdlib_cache::{
        RuntimeBuildProfile, STDLIB_READY_STAMP_FILENAME, ensure_stdlib_artifacts,
        extract_unit_stdlib_refs_mli,
    },
};
use olang_error::{OlangError, OlangResult};
use olang_mlir::{MeliorBackend, MlirBackendPort, PersistentMlirSession, builder::MlirModuleSpec};
use olang_ports::{
    fs::{FsPort, InMemoryFs},
    process::RecordedProcessRunner,
};
use olang_sema::SemaConfig;
use olang_types::compiler::{OptimizationLevel, TargetTriple};

use super::driver_e2e_native::{
    exercise_stdlib_stat_index_branches, verify_direct_macho_ld_branches,
};
use super::driver_flags_and_dep_graph::{SpyFsPort, args, check, push_proc};

/// Exercises mocked textual, codegen, stdlib cache, C stub, warning, and native link pipelines in `InMemoryFs`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn driver_mocked_phases_and_link_errors_cover_all_branches() -> OlangResult<()> {
    let vfs = InMemoryFs::new();
    let runner = RecordedProcessRunner::new();
    let mut mlir = MeliorBackend::new();
    let session = PersistentMlirSession::new();
    let triple = TargetTriple::new("aarch64-apple-darwin")?;
    let llvm = MockLlvmTarget::new(triple.clone());

    // Discovery error paths in empty VFS:
    check(
        DriverToolchainPaths::discover(None, &vfs).is_err(),
        "missing stdlib discover err",
    )?;
    vfs.write_bytes(
        Path::new("/fake/stdlib/stdlib.ml"),
        b"let do_at_exit () = ()\nlet v = 1\nmodule Sub = struct let nested = 2 end\nmodule Fun (X : sig end) = struct end\n",
    )?;
    vfs.write_bytes(
        Path::new("/fake/stdlib/stdlib.mli"),
        b"val do_at_exit : unit -> unit\nval v : int\nmodule Sub : sig val nested : int end\nmodule Fun (X : sig end) : sig end\n",
    )?;
    vfs.write_bytes(Path::new("/fake/stdlib/bytes.mli"), b"val b : int\n")?;
    vfs.write_bytes(
        Path::new("/fake/stdlib/bytes.ml"),
        b"let b = UnknownMod.ext\n",
    )?;
    vfs.write_bytes(Path::new("/fake/stdlib/str.mli"), b"val r : int\n")?;
    vfs.write_bytes(
        Path::new("/fake/stdlib/str.ml"),
        b"let b_ref = Bytes.b\nlet r = Stdlib.v\n",
    )?;
    vfs.write_bytes(Path::new("/fake/stdlib/unit.ml"), b"let u = ()\n")?;
    // Replace `bytes.ml` with valid standalone implementation after seeding test:
    vfs.write_bytes(
        Path::new("/fake/stdlib/bytes.ml"),
        b"let _ = UnknownMod.x\n",
    )?;
    vfs.write_bytes(Path::new("/fake/stdlib/bytes.ml"), b"let b = 1\n")?;
    check(
        DriverToolchainPaths::discover(Some(Path::new("/fake/bin/olang")), &vfs).is_err(),
        "missing libolang_rt.a discover err",
    )?;
    vfs.write_bytes(Path::new("/fake/target/debug/libolang_rt.a"), b"!<arch>\n")?;
    vfs.write_bytes(
        Path::new("/fake/target/release/libolang_rt.a"),
        b"!<arch>\n",
    )?;
    let tc =
        DriverToolchainPaths::discover(Some(Path::new("/fake/target/debug/deps/olang")), &vfs)?;
    let tc_rel = DriverToolchainPaths::discover_with_profile(
        Some(Path::new("/fake/bin/olang")),
        RuntimeBuildProfile::ReleasePreferred,
        &vfs,
    )?;
    check(
        RuntimeBuildProfile::from_opt_level(OptimizationLevel::O0)
            == RuntimeBuildProfile::DebugPreferred
            && RuntimeBuildProfile::from_opt_level(OptimizationLevel::O1)
                == RuntimeBuildProfile::ReleasePreferred
            && RuntimeBuildProfile::from_opt_level(OptimizationLevel::O2)
                == RuntimeBuildProfile::ReleasePreferred
            && RuntimeBuildProfile::from_opt_level(OptimizationLevel::O3)
                == RuntimeBuildProfile::ReleasePreferred
            && tc.libolang_rt_path == Path::new("/fake/target/debug/libolang_rt.a")
            && tc_rel.libolang_rt_path == Path::new("/fake/target/release/libolang_rt.a")
            && !format!("{:?}", RuntimeBuildProfile::ReleasePreferred).is_empty(),
        "RuntimeBuildProfile debug vs release precedence",
    )?;

    verify_discover_edge_layouts(&vfs, &runner, &session, &llvm, &triple)?;
    exercise_stdlib_cache_and_phases(&vfs, &runner, (&mut mlir, &session), &llvm, &tc, &triple)
}

/// Verifies `discover(None, ...)`, root-prefix `/olang`, empty `stdlib/`, and installed tarball layouts.
///
/// # Arguments
/// * `vfs` - Shared [`InMemoryFs`].
/// * `runner` - [`RecordedProcessRunner`].
/// * `session` - [`PersistentMlirSession`].
/// * `llvm` - [`MockLlvmTarget`].
/// * `triple` - Host [`TargetTriple`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_discover_edge_layouts(
    vfs: &InMemoryFs,
    runner: &RecordedProcessRunner,
    session: &PersistentMlirSession,
    llvm: &MockLlvmTarget,
    triple: &TargetTriple,
) -> OlangResult<()> {
    let vfs_manifest = InMemoryFs::new();
    if let Some(repo_root) = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
    {
        vfs_manifest.write_bytes(&repo_root.join("stdlib/stdlib.ml"), b"let v = 1\n")?;
        vfs_manifest.write_bytes(&repo_root.join("lib/libolang_rt.a"), b"!<arch>\n")?;
        let _ = DriverToolchainPaths::discover(None, &vfs_manifest)?;
    }
    let vfs_root = InMemoryFs::new();
    vfs_root.write_bytes(Path::new("/share/olang/stdlib/stdlib.ml"), b"let v = 1\n")?;
    vfs_root.write_bytes(Path::new("/libolang_rt.a"), b"!<arch>\n")?;
    let root_tc = DriverToolchainPaths::discover(Some(Path::new("/olang")), &vfs_root)?;
    let empty_std_tc = DriverToolchainPaths {
        stdlib_src_dir: PathBuf::from("/empty_stdlib"),
        ..root_tc
    };
    let _ = ensure_stdlib_artifacts(
        &empty_std_tc,
        &BTreeSet::new(),
        &[CompanionLibrary::Unix],
        OptimizationLevel::O2,
        triple,
        (&vfs_root, runner, session, llvm),
    )?;
    vfs.write_bytes(
        Path::new("/inst/share/olang/stdlib/stdlib.ml"),
        b"let do_at_exit () = ()\n",
    )?;
    vfs.write_bytes(Path::new("/inst/lib/libolang_rt.a"), b"!<arch>\n")?;
    vfs.write_bytes(Path::new("/inst/include/caml/mlvalues.h"), b"/* h */\n")?;
    let inst_tc = DriverToolchainPaths::discover(Some(Path::new("/inst/bin/olang")), vfs)?;
    check(
        inst_tc.rt_include_dir == Path::new("/inst/include"),
        "installed include/caml discovered",
    )
}

/// Exercises `ensure_stdlib_artifacts` (`ar` failure, success, cache hit) and mocked driver phases.
///
/// # Arguments
/// * `vfs` - [`InMemoryFs`].
/// * `runner` - [`RecordedProcessRunner`].
/// * `mlir_pair` - `(MeliorBackend, PersistentMlirSession)`.
/// * `llvm` - [`MockLlvmTarget`].
/// * `tc` - [`DriverToolchainPaths`].
/// * `triple` - [`TargetTriple`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_stdlib_cache_and_phases(
    vfs: &InMemoryFs,
    runner: &RecordedProcessRunner,
    mlir_pair: (&mut MeliorBackend, &PersistentMlirSession),
    llvm: &MockLlvmTarget,
    tc: &DriverToolchainPaths,
    triple: &TargetTriple,
) -> OlangResult<()> {
    let (mlir, session) = mlir_pair;
    // Test `ar` failure then success in `ensure_stdlib_artifacts`:
    vfs.write_bytes(
        Path::new("/fake/stdlib/bytes.ml"),
        b"let b = 1 [@@note GhostAttr.tag]\n",
    )?;
    vfs.write_bytes(
        Path::new("/fake/stdlib/unit.ml"),
        b"let u = let _ = \"\" in ()\n",
    )?;
    push_proc(runner, 1, b"", b"ar boom");
    let seed = BTreeSet::from([
        String::from("Stdlib"),
        String::from("Str"),
        String::from("Unit"),
        String::from("NonExistentMod"),
    ]);
    check(
        ensure_stdlib_artifacts(
            tc,
            &seed,
            &[CompanionLibrary::Str, CompanionLibrary::Str],
            OptimizationLevel::O2,
            triple,
            (vfs, runner, session, llvm),
        )
        .is_err(),
        "ar failure returns NativeLink",
    )?;
    push_proc(runner, 0, b"", b"");
    let prep = ensure_stdlib_artifacts(
        tc,
        &seed,
        &[CompanionLibrary::Str],
        OptimizationLevel::O2,
        triple,
        (vfs, runner, session, llvm),
    )?;
    let fname = prep
        .archive_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("libolang_stdlib.a");
    let tmp_ar = prep
        .archive_path
        .with_file_name(format!(".{fname}.tmp.{}.a", std::process::id()));
    vfs.write_bytes(&tmp_ar, b"!<arch>\n")?;
    push_proc(runner, 0, b"", b"");
    let _ = ensure_stdlib_artifacts(
        tc,
        &seed,
        &[CompanionLibrary::Str],
        OptimizationLevel::O2,
        triple,
        (vfs, runner, session, llvm),
    )?;
    // Cached hit via SpyFsPort (zero source/artifact reads, 2 `exists` checks, zero `ar` invocations):
    let cmi_dir = verify_warm_spy_stdlib_cache(tc, &seed, triple, vfs, runner, session, llvm)?;
    // Exercise `fs.exists(&archive_path) && !fs.exists(&ready_stamp)` rebuild branch:
    vfs.remove_dir_all(&cmi_dir)?;
    push_proc(runner, 0, b"", b"");
    let _ = ensure_stdlib_artifacts(
        tc,
        &seed,
        &[CompanionLibrary::Str],
        OptimizationLevel::O2,
        triple,
        (vfs, runner, session, llvm),
    )?;
    exercise_stdlib_stat_index_branches()?;
    let (compat_spec, compat_obj, _) = compile_ml_unit_to_object(
        Path::new("/fake/stdlib/unit.ml"),
        "let u = ()\n",
        &SemaConfig::default(),
        OptimizationLevel::O2,
        DebugInfoMode::Disabled,
        triple,
        (vfs, session, llvm),
    )?;
    check(
        compat_spec.unit_sym == "Unit" && !compat_obj.is_empty(),
        "compile_ml_unit_to_object wrapper",
    )?;

    exercise_textual_and_codegen_modes(vfs, runner, (mlir, session), llvm, tc)?;
    exercise_native_link_variants(vfs, runner, (mlir, session), llvm, tc)
}

/// Asserts warm `ensure_stdlib_artifacts` hits with `read_count == 0` via [`SpyFsPort`].
///
/// # Arguments
/// * `tc` - [`DriverToolchainPaths`].
/// * `seed` - Referenced module seed set.
/// * `triple` - [`TargetTriple`].
/// * `vfs` - Backing [`InMemoryFs`].
/// * `runner` - [`RecordedProcessRunner`].
/// * `session` - [`PersistentMlirSession`].
/// * `llvm` - [`MockLlvmTarget`].
///
/// # Returns
/// Cached `cmi_dir` [`PathBuf`].
///
/// # Errors
/// Returns [`OlangError`] on unexpected read count or `.ocmx` mismatch.
fn verify_warm_spy_stdlib_cache(
    tc: &DriverToolchainPaths,
    seed: &BTreeSet<String>,
    triple: &TargetTriple,
    vfs: &InMemoryFs,
    runner: &RecordedProcessRunner,
    session: &PersistentMlirSession,
    llvm: &MockLlvmTarget,
) -> OlangResult<PathBuf> {
    let spy_fs = SpyFsPort::new(vfs);
    let prep_cached = ensure_stdlib_artifacts(
        tc,
        seed,
        &[CompanionLibrary::Str],
        OptimizationLevel::O2,
        triple,
        (&spy_fs, runner, session, llvm),
    )?;
    let spy_snap = spy_fs.snapshot();
    check(
        spy_snap.read_count == 0
            && spy_snap.stat_index_reads == 1
            && spy_snap.exists_count == 2
            && spy_snap.stat_count > 0
            && vfs.exists(&prep_cached.cmi_dir.join(STDLIB_READY_STAMP_FILENAME)),
        "warm ensure_stdlib_artifacts performs zero source/artifact reads and checks 2 stamp/archive paths",
    )?;
    let stdlib_ocmx = OcmxSummary::read_from_fs(vfs, &prep_cached.cmi_dir.join("stdlib.ocmx"))?;
    check(
        stdlib_ocmx.unit_name.as_str() == "Stdlib",
        "stdlib.ocmx staged in mask_cmi_dir",
    )?;
    Ok(prep_cached.cmi_dir)
}

/// Covers `-Version`, `-E`, `-dump-tokens`, `-fdebug-unparse`, `-emit-cmi`, `-emit-hloml`, `-emit-oml`,
/// `-emit-llvm-dialect`, `-emit-llvm`, `-S`, `-c`, `-pp`, `-w`, and `-warn-error`.
///
/// # Arguments
/// * `vfs` - [`InMemoryFs`].
/// * `runner` - [`RecordedProcessRunner`].
/// * `mlir_pair` - `(MeliorBackend, PersistentMlirSession)`.
/// * `llvm` - [`MockLlvmTarget`].
/// * `tc` - [`DriverToolchainPaths`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_textual_and_codegen_modes(
    vfs: &InMemoryFs,
    runner: &RecordedProcessRunner,
    mlir_pair: (&mut MeliorBackend, &PersistentMlirSession),
    llvm: &MockLlvmTarget,
    tc: &DriverToolchainPaths,
) -> OlangResult<()> {
    let (mlir, session) = mlir_pair;
    vfs.write_bytes(Path::new("/src/empty.mli"), b"")?;
    vfs.write_bytes(Path::new("/src/m.mli"), b"val x : int\n")?;
    vfs.write_bytes(
        Path::new("/src/m.ml"),
        b"let f = function true -> 1\nlet x = f true\n",
    )?;
    vfs.write_bytes(Path::new("/src/s.c"), b"int stub(void) { return 0; }\n")?;

    let mut ports = DriverPorts {
        fs: vfs,
        runner,
        mlir_backend: mlir,
        mlir_session: session,
        llvm_target: llvm,
    };

    let ver = execute_driver_with_ports(&OlangDriverCommand::ShowVersion, None, &mut ports)?;
    check(ver.stdout.contains("olang 0.0.2"), "version banner")?;

    // Error when textual mode receives only a `.c` file:
    let bad_txt = OlangDriverCommand::parse(&args(&["-E", "/src/s.c"]))?;
    check(
        execute_driver_with_ports(&bad_txt, None, &mut ports).is_err(),
        "textual mode requires .ml/.mli",
    )?;

    for flag_set in [
        &["-E", "-nostdlib", "/src/m.ml"][..],
        &["-E", "-nostdlib", "-o", "/out/e.ml", "/src/m.ml"],
        &["-dump-tokens", "-nostdlib", "/src/m.ml"],
        &["-fdebug-unparse", "-nostdlib", "/src/m.ml"],
        &["-fdebug-unparse", "-nostdlib", "/src/m.mli"],
        &["-emit-cmi", "-nostdlib", "/src/m.mli"],
        &["-emit-cmi", "-nostdlib", "/src/empty.mli"],
        &["-emit-cmi", "-nostdlib", "-warn-error", "-a", "/src/m.ml"],
        &["-emit-hloml", "-nostdlib", "/src/m.ml"],
        &["-emit-hloml", "-nostdlib", "/src/m.mli"],
        &["-emit-oml", "-nostdlib", "/src/m.ml"],
        &["-emit-llvm-dialect", "-nostdlib", "/src/m.ml"],
        &["-emit-llvm", "-nostdlib", "/src/m.ml"],
        &["-S", "-O0", "-nostdlib", "/src/m.mli"],
        &["-c", "-nostdlib", "/src/m.mli"],
        &["-c", "-w", "-a", "-nostdlib", "/src/m.ml"],
    ] {
        let cmd = OlangDriverCommand::parse(&args(flag_set))?;
        let _ = execute_driver_with_ports(&cmd, Some(tc), &mut ports)?;
    }
    let m_ocmx = OcmxSummary::read_from_fs(vfs, Path::new("/src/m.ocmx"))?;
    check(m_ocmx.unit_name.as_str() == "M", "-c emitted m.ocmx")?;

    // Exercise `LinkStdlib` when `toolchain` is `None` (no `stdlib.ocmi` on `-I`):
    let cmi_no_tc = OlangDriverCommand::parse(&args(&["-emit-cmi", "/src/m.mli"]))?;
    let _ = execute_driver_with_ports(&cmi_no_tc, None, &mut ports)?;

    // `-pp` filter + `-warn-error +a`:
    push_proc(runner, 0, b"let f = function true -> 1\n", b"");
    let we_cmd = OlangDriverCommand::parse(&args(&[
        "-emit-cmi",
        "-nostdlib",
        "-pp",
        "cat",
        "-warn-error",
        "+a",
        "/src/m.ml",
    ]))?;
    check(
        execute_driver_with_ports(&we_cmd, None, &mut ports).is_err(),
        "-warn-error +a promotes non-exhaustive match warning",
    )?;
    let we_minus = OlangDriverCommand::parse(&args(&[
        "-emit-cmi",
        "-nostdlib",
        "-warn-error",
        "-a",
        "/src/m.ml",
    ]))?;
    let _ = execute_driver_with_ports(&we_minus, None, &mut ports)?;

    // `-c` on `.c` stub: failure then success (both with and without toolchain):
    push_proc(runner, 1, b"", b"cc error");
    let c_cmd = OlangDriverCommand::parse(&args(&["-c", "/src/s.c"]))?;
    check(
        execute_driver_with_ports(&c_cmd, Some(tc), &mut ports).is_err(),
        "C stub failure -> NativeLink",
    )?;
    push_proc(runner, 0, b"", b"");
    let _ = execute_driver_with_ports(&c_cmd, None, &mut ports)?;
    Ok(())
}

/// Covers `run_native_link_pipeline` across missing toolchain, multi-unit `.mli`/`.ml`/`.c`/`.o`/`.a`, and linker failure.
///
/// # Arguments
/// * `vfs` - [`InMemoryFs`].
/// * `runner` - [`RecordedProcessRunner`].
/// * `mlir_pair` - `(MeliorBackend, PersistentMlirSession)`.
/// * `llvm` - [`MockLlvmTarget`].
/// * `tc` - [`DriverToolchainPaths`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_native_link_variants(
    vfs: &InMemoryFs,
    runner: &RecordedProcessRunner,
    mlir_pair: (&mut MeliorBackend, &PersistentMlirSession),
    llvm: &MockLlvmTarget,
    tc: &DriverToolchainPaths,
) -> OlangResult<()> {
    let (mlir, session) = mlir_pair;
    vfs.write_bytes(Path::new("/app/a.mli"), b"val base : int\n")?;
    vfs.write_bytes(Path::new("/app/a.ml"), b"let base = 40\n")?;
    vfs.write_bytes(Path::new("/app/b.ml"), b"let res = A.base + 2\n")?;
    vfs.write_bytes(Path::new("/app/helper.c"), b"int h(void) { return 1; }\n")?;
    vfs.write_bytes(Path::new("/app/ext.o"), b"obj")?;
    vfs.write_bytes(Path::new("/app/123.o"), b"c_obj")?;
    vfs.write_bytes(Path::new("/app/libext.a"), b"arch")?;

    let mut ports = DriverPorts {
        fs: vfs,
        runner,
        mlir_backend: mlir,
        mlir_session: session,
        llvm_target: llvm,
    };

    let link_cmd = OlangDriverCommand::parse(&args(&[
        "str.cmxa",
        "/app/a.mli",
        "/app/b.ml",
        "/app/a.ml",
        "/app/helper.c",
        "/app/ext.o",
        "/app/123.o",
        "/app/libext.a",
        "-o",
        "/app/my_exe",
    ]))?;
    check(
        execute_driver_with_ports(&link_cmd, None, &mut ports).is_err(),
        "missing toolchain rejected",
    )?;

    // Warm profile-shared `libolang_stdlib.a` cache hit via `ensure_stdlib_artifacts` (zero `ar` subprocesses):
    let prep_link = ensure_stdlib_artifacts(
        tc,
        &BTreeSet::new(),
        &[CompanionLibrary::Str],
        OptimizationLevel::O2,
        &TargetTriple::new("aarch64-apple-darwin")?,
        (vfs, runner, ports.mlir_session, ports.llvm_target),
    )?;
    check(
        vfs.exists(&prep_link.archive_path),
        "profile-shared libolang_stdlib.a already warm in VFS",
    )?;

    // Warm `stdlib` cache + C stub compile ok + linker non-zero exit:
    push_proc(runner, 0, b"", b"");
    push_proc(runner, 1, b"", b"ld: undefined symbol");
    check(
        execute_driver_with_ports(&link_cmd, Some(tc), &mut ports).is_err(),
        "linker non-zero -> NativeLink",
    )?;

    // C stub compile ok + linker exit 0:
    vfs.write_bytes(Path::new("/app/my_exe"), b"exe")?;
    push_proc(runner, 0, b"", b"");
    push_proc(runner, 0, b"", b"");
    let _ = execute_driver_with_ports(&link_cmd, Some(tc), &mut ports)?;
    check(vfs.is_executable(Path::new("/app/my_exe")), "exe marked +x")?;

    // Default `a.out` with `-O0 -nostdlib` when output file isn't pre-populated in VFS:
    let nostd_cmd = OlangDriverCommand::parse(&args(&["-O0", "-nostdlib", "/app/a.ml"]))?;
    push_proc(runner, 0, b"", b"");
    let _ = execute_driver_with_ports(&nostd_cmd, Some(tc), &mut ports)?;

    // Unit retaining runtime effects (`EffectRuntimeUsage::RetainsEffectRuntime`):
    vfs.write_bytes(
        Path::new("/app/eff_retain.ml"),
        b"external use_k : 'a -> 'b = \"caml_continuation_use\"\nlet keep k = use_k k\n",
    )?;
    let eff_cmd = OlangDriverCommand::parse(&args(&["-O0", "-nostdlib", "/app/eff_retain.ml"]))?;
    push_proc(runner, 0, b"", b"");
    let _ = execute_driver_with_ports(&eff_cmd, Some(tc), &mut ports)?;

    // Faulty codegen propagation:
    let bad_llvm = MockLlvmTarget::with_fault(
        TargetTriple::new("aarch64-apple-darwin")?,
        MockCodegenFault::HostTripleLookup,
    );
    let mut bad_ports = DriverPorts {
        fs: vfs,
        runner,
        mlir_backend: mlir,
        mlir_session: session,
        llvm_target: &bad_llvm,
    };
    check(
        execute_driver_with_ports(&nostd_cmd, Some(tc), &mut bad_ports).is_err(),
        "host triple fault propagated",
    )?;

    verify_lazy_melior_and_in_memory_startup(vfs, runner, session, llvm, tc)
}

/// Covers [`LazyMeliorBackend`], [`append_unit_export_wrappers_in_memory`], and [`compile_startup_object`].
///
/// Exercises both the `emit_startup_entry_object` fast path and `ShadowStackTable` fallback.
///
/// # Arguments
/// * `vfs` - [`InMemoryFs`].
/// * `runner` - [`RecordedProcessRunner`].
/// * `session` - [`PersistentMlirSession`].
/// * `llvm` - [`MockLlvmTarget`].
/// * `tc` - [`DriverToolchainPaths`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_lazy_melior_and_in_memory_startup(
    vfs: &InMemoryFs,
    runner: &RecordedProcessRunner,
    session: &PersistentMlirSession,
    llvm: &MockLlvmTarget,
    tc: &DriverToolchainPaths,
) -> OlangResult<()> {
    let mut lazy = LazyMeliorBackend::default();
    check(
        lazy.init_state() == MeliorInitState::Uninitialized
            && lazy.registered_dialects().is_empty()
            && lazy.parse_and_verify("u.mlir", "module {}").is_err()
            && lazy
                .build_and_verify_module("u.mlir", &MlirModuleSpec::default())
                .is_err()
            && !format!("{lazy:?}").is_empty(),
        "LazyMeliorBackend uninitialized state and error branches",
    )?;

    // Native `-c` and executable linking must keep `LazyMeliorBackend` completely uninitialized!
    {
        let mut lazy_ports = DriverPorts {
            fs: vfs,
            runner,
            mlir_backend: &mut lazy,
            mlir_session: session,
            llvm_target: llvm,
        };
        let native_c = OlangDriverCommand::parse(&args(&["-c", "-nostdlib", "/app/a.ml"]))?;
        let _ = execute_driver_with_ports(&native_c, Some(tc), &mut lazy_ports)?;
    }
    check(
        lazy.init_state() == MeliorInitState::Uninitialized,
        "native -c compilation skips MeliorBackend::new() and IRDL parsing",
    )?;

    // Textual `-emit-hloml` initializes `LazyMeliorBackend` on demand:
    {
        let mut lazy_ports = DriverPorts {
            fs: vfs,
            runner,
            mlir_backend: &mut lazy,
            mlir_session: session,
            llvm_target: llvm,
        };
        let emit_hloml =
            OlangDriverCommand::parse(&args(&["-emit-hloml", "-nostdlib", "/app/a.ml"]))?;
        let _ = execute_driver_with_ports(&emit_hloml, Some(tc), &mut lazy_ports)?;
    }
    check(
        lazy.init_state() == MeliorInitState::Initialized
            && !lazy.registered_dialects().is_empty()
            && lazy.parse_and_verify("ok.mlir", "module {}").is_ok()
            && lazy
                .build_and_verify_module("ok.mlir", &MlirModuleSpec::default())
                .is_ok(),
        "textual -emit-hloml initializes LazyMeliorBackend on demand",
    )?;

    verify_startup_object_modes(vfs, runner, session, llvm)?;
    verify_in_memory_export_wrappers_branches(session)
}

/// Exercises `compile_startup_object` across `OmitUnderStatepoints` (`emit_startup_entry_object`) and `ShadowStackTable` (`Disabled` + `ThinLto`).
///
/// # Arguments
/// * `vfs` - [`InMemoryFs`].
/// * `runner` - [`RecordedProcessRunner`].
/// * `session` - [`PersistentMlirSession`].
/// * `llvm` - [`MockLlvmTarget`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_startup_object_modes(
    vfs: &InMemoryFs,
    runner: &RecordedProcessRunner,
    session: &PersistentMlirSession,
    llvm: &MockLlvmTarget,
) -> OlangResult<()> {
    let darwin_t = TargetTriple::new("aarch64-apple-darwin")?;
    let macos_t = TargetTriple::new("aarch64-apple-macos")?;
    let linux_t = TargetTriple::new("x86_64-unknown-linux-gnu")?;
    let mut lazy2 = LazyMeliorBackend::new();
    let ports = DriverPorts {
        fs: vfs,
        runner,
        mlir_backend: &mut lazy2,
        mlir_session: session,
        llvm_target: llvm,
    };
    let OlangDriverCommand::Compile(args_nolto) =
        OlangDriverCommand::parse(&args(&["-nostdlib", "/app/a.ml"]))?
    else {
        return Err(OlangError::CliUsage {
            tool: "olang",
            message: String::from("expected Compile"),
        });
    };
    let OlangDriverCommand::Compile(args_lto) =
        OlangDriverCommand::parse(&args(&["-flto=thin", "-nostdlib", "/app/a.ml"]))?
    else {
        return Err(OlangError::CliUsage {
            tool: "olang",
            message: String::from("expected Compile"),
        });
    };
    vfs.create_dir_all(Path::new("/startup_work"))?;
    let statepoint_units = vec![LinkedUnitSpec::from_unit_name("A")];
    let fast_obj = compile_startup_object(
        &statepoint_units,
        &args_nolto,
        Path::new("/startup_work"),
        &darwin_t,
        &ports,
    )?;
    let fast_macos_obj = compile_startup_object(
        &statepoint_units,
        &args_nolto,
        Path::new("/startup_work"),
        &macos_t,
        &ports,
    )?;
    let fast_linux_obj = compile_startup_object(
        &statepoint_units,
        &args_nolto,
        Path::new("/startup_work"),
        &linux_t,
        &ports,
    )?;
    let shadow_units = vec![
        LinkedUnitSpec::from_unit_name("A")
            .with_frametable_mode(FrametableRegistrationMode::ShadowStackTable),
    ];
    let fb_obj1 = compile_startup_object(
        &shadow_units,
        &args_nolto,
        Path::new("/startup_work"),
        &darwin_t,
        &ports,
    )?;
    let fb_obj2 = compile_startup_object(
        &shadow_units,
        &args_lto,
        Path::new("/startup_work"),
        &darwin_t,
        &ports,
    )?;
    verify_classify_oml_effect_usage()?;
    check(
        vfs.exists(&fast_obj)
            && vfs.exists(&fast_macos_obj)
            && vfs.exists(&fast_linux_obj)
            && vfs.exists(&fb_obj1)
            && vfs.exists(&fb_obj2),
        "compile_startup_object covers fast C-API and ShadowStackTable fallback paths",
    )
}

/// Covers every branch of [`olang_driver::stdlib_cache::classify_oml_effect_usage`].
///
/// # Errors
/// Returns [`OlangError`] on unexpected classification result.
fn verify_classify_oml_effect_usage() -> OlangResult<()> {
    use olang_driver::stdlib_cache::{EffectRuntimeUsage, classify_oml_effect_usage};
    use olang_mlir::builder::{BlockSpec, FunctionSpec, MlirAttr, OpKind, SymbolVisibility};

    let mk_mod = |op: OpKind| MlirModuleSpec {
        functions: vec![FunctionSpec {
            debug: olang_mlir::builder::FunctionDebugInfo::empty(),
            sym_name: String::from("f"),
            visibility: SymbolVisibility::Public,
            arg_types: Vec::new(),
            ret_types: Vec::new(),
            blocks: vec![BlockSpec {
                args: Vec::new(),
                ops: vec![
                    op,
                    OpKind::FuncReturn {
                        operands: Vec::new(),
                    },
                ],
            }],
            num_ssa_vals: 0,
        }],
    };
    for sym in [
        "Effect__run",
        "olang_global_Effect_Unhandled",
        "olang_prim_Effect_perform",
        "caml_effect_unhandled",
        "caml_alloc_stack",
        "caml_continuation_use",
    ] {
        let m_call = mk_mod(OpKind::FuncCall {
            callee: String::from(sym),
            args: Vec::new(),
            results: Vec::new(),
        });
        let m_attr = mk_mod(OpKind::Generic {
            op_name: String::from("oml.custom"),
            operands: Vec::new(),
            results: Vec::new(),
            attrs: vec![
                (String::from("n"), MlirAttr::I64(0)),
                (String::from("s"), MlirAttr::Str(String::from("plain"))),
                (String::from("c"), MlirAttr::SymRef(String::from(sym))),
            ],
        });
        check(
            classify_oml_effect_usage(&m_call) == EffectRuntimeUsage::RetainsEffectRuntime
                && classify_oml_effect_usage(&m_attr) == EffectRuntimeUsage::RetainsEffectRuntime,
            sym,
        )?;
    }
    let m_fib = mk_mod(OpKind::Generic {
        op_name: String::from("oml.alloc_fiber"),
        operands: Vec::new(),
        results: Vec::new(),
        attrs: Vec::new(),
    });
    let m_none = mk_mod(OpKind::FuncCall {
        callee: String::from("plain_helper"),
        args: Vec::new(),
        results: Vec::new(),
    });
    check(
        classify_oml_effect_usage(&m_fib) == EffectRuntimeUsage::RetainsEffectRuntime
            && classify_oml_effect_usage(&m_none) == EffectRuntimeUsage::NoneOrFusedAway,
        "fiber op and plain helper classified accurately",
    )
}

/// Exercises every branch of [`append_unit_export_wrappers_in_memory`] and [`extract_unit_stdlib_refs_mli`].
///
/// # Arguments
/// * `session` - Shared [`PersistentMlirSession`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_in_memory_export_wrappers_branches(session: &PersistentMlirSession) -> OlangResult<()> {
    use olang_mlir::{
        MlirBlock, MlirLocation, MlirRegion, MlirRegionLike as _,
        llvm_builder::{LlvmFuncConfig, LlvmGlobalMutability},
    };
    use olang_types::GcLeafStatus;
    use olang_types::compiler::GcRootLoweringMode;

    let mli_refs = extract_unit_stdlib_refs_mli(
        Path::new("client.mli"),
        "val tbl : (int, int) Stdlib.Hashtbl.t\n",
    )?;
    check(
        mli_refs.contains("Stdlib.Hashtbl"),
        "extract_unit_stdlib_refs_mli detects Stdlib.Hashtbl",
    )?;

    let b1 = session.new_llvm_builder()?;
    b1.declare_external_global(
        "_LLVM_StackMaps",
        b1.i8_type(),
        LlvmGlobalMutability::Constant,
    )?;
    for sym in [
        "olang_rt_register_llvm_stackmaps",
        "caml_register_global_root",
    ] {
        b1.declare_external_func(sym, &[b1.ptr_type()], None, GcLeafStatus::MayTriggerGc)?;
    }
    b1.declare_external_func(
        "caml_domain_state_ptr",
        &[],
        Some(b1.ptr_type()),
        GcLeafStatus::MayTriggerGc,
    )?;
    b1.declare_external_func(
        "olang_rt_apply1",
        &[b1.ptr_type(), b1.gc_ptr_type(), b1.gc_ptr_type()],
        Some(b1.gc_ptr_type()),
        GcLeafStatus::MayTriggerGc,
    )?;
    b1.declare_external_func(
        "olang_global_Stdlib_pre",
        &[],
        Some(b1.i64_type()),
        GcLeafStatus::MayTriggerGc,
    )?;
    b1.declare_external_func(
        "olang_prim_Stdlib_pre",
        &[b1.i64_type()],
        Some(b1.i64_type()),
        GcLeafStatus::MayTriggerGc,
    )?;
    b1.declare_external_global(
        "olang_prim_do_at_exit",
        b1.i64_type(),
        LlvmGlobalMutability::Mutable,
    )?;
    let loc = MlirLocation::unknown(b1.context());
    let er = MlirRegion::new();
    let eb = er.append_block(MlirBlock::new(&[(b1.ptr_type(), loc)]));
    let z1 = b1.const_i64(&eb, 1)?;
    let zp = b1.inttoptr(&eb, z1, b1.gc_ptr_type())?;
    b1.return_val(&eb, zp)?;
    b1.define_func(
        "Stdlib__entry",
        &[b1.ptr_type()],
        Some(b1.gc_ptr_type()),
        LlvmFuncConfig::default(),
        er,
    )?;
    let m1 = b1.finish_verified_module()?;
    let slots1 = vec![
        (String::from("do_at_exit"), vec![0_usize]),
        (String::from("pre"), vec![1_usize, 0_usize]),
    ];
    let wrapped1 = append_unit_export_wrappers_in_memory(
        session,
        m1,
        "Stdlib",
        &slots1,
        GcRootLoweringMode::StatepointStackmaps,
        "_LLVM_StackMaps",
    )?;
    check(
        !olang_mlir::raw_mlir_module(&wrapped1).ptr.is_null(),
        "Stdlib StatepointStackmaps in-memory wrappers verified",
    )?;

    verify_shadow_stack_in_memory_wrappers(session)
}

/// Exercises `ShadowStackFallback` non-`Stdlib` in-memory wrapper synthesis with fresh externs.
///
/// # Arguments
/// * `session` - Shared [`PersistentMlirSession`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_shadow_stack_in_memory_wrappers(session: &PersistentMlirSession) -> OlangResult<()> {
    use olang_mlir::{
        MlirBlock, MlirLocation, MlirRegion, MlirRegionLike as _, llvm_builder::LlvmFuncConfig,
    };
    use olang_types::compiler::GcRootLoweringMode;

    let b2 = session.new_llvm_builder()?;
    let loc = MlirLocation::unknown(b2.context());
    let er2 = MlirRegion::new();
    let eb2 = er2.append_block(MlirBlock::new(&[(b2.ptr_type(), loc)]));
    let z2 = b2.const_i64(&eb2, 1)?;
    b2.return_val(&eb2, z2)?;
    b2.define_func(
        "Demo__entry",
        &[b2.ptr_type()],
        Some(b2.i64_type()),
        LlvmFuncConfig::default(),
        er2,
    )?;
    let m2 = b2.finish_verified_module()?;
    let wrapped2 = append_unit_export_wrappers_in_memory(
        session,
        m2,
        "Demo",
        &[(String::from("f"), vec![0_usize])],
        GcRootLoweringMode::ShadowStackFallback,
        "_LLVM_StackMaps",
    )?;
    check(
        !olang_mlir::raw_mlir_module(&wrapped2).ptr.is_null(),
        "ShadowStackFallback in-memory wrappers verified",
    )?;
    verify_elf_wrappers_and_direct_macho_ld(session)
}

/// Covers ELF `__LLVM_StackMaps` wrappers and [`olang_driver::try_build_direct_macho_ld_spec`] branches.
///
/// # Arguments
/// * `session` - Shared [`PersistentMlirSession`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_elf_wrappers_and_direct_macho_ld(session: &PersistentMlirSession) -> OlangResult<()> {
    use olang_driver::startup::{append_unit_export_wrappers_with_mode, extract_first_block_arg};
    use olang_mlir::{
        MlirBlock, MlirLocation, MlirRegion, MlirRegionLike as _,
        llvm_builder::{LlvmFuncConfig, LlvmGlobalMutability},
    };
    use olang_types::{GcLeafStatus, compiler::GcRootLoweringMode};

    check(
        extract_first_block_arg(&MlirBlock::new(&[])).is_err(),
        "extract_first_block_arg errors on 0-arg block",
    )?;

    let loc = MlirLocation::unknown(session.context());
    for predeclare in [false, true] {
        let b = session.new_llvm_builder()?;
        if predeclare {
            b.declare_external_global(
                "__LLVM_StackMaps",
                b.i8_type(),
                LlvmGlobalMutability::Constant,
            )?;
            b.declare_external_func(
                "olang_rt_register_llvm_stackmaps",
                &[b.ptr_type()],
                None,
                GcLeafStatus::MayTriggerGc,
            )?;
        }
        let er = MlirRegion::new();
        let eb = er.append_block(MlirBlock::new(&[(b.ptr_type(), loc)]));
        let z = b.const_i64(&eb, 1)?;
        let zp = b.inttoptr(&eb, z, b.gc_ptr_type())?;
        b.return_val(&eb, zp)?;
        b.define_func(
            "Elf__entry",
            &[b.ptr_type()],
            Some(b.gc_ptr_type()),
            LlvmFuncConfig::default(),
            er,
        )?;
        let m = b.finish_verified_module()?;
        let specs: &[(String, Vec<usize>)] = if predeclare {
            &[]
        } else {
            &[(String::from("v"), vec![0_usize, 1_usize])]
        };
        let w = append_unit_export_wrappers_in_memory(
            session,
            m,
            "Elf",
            specs,
            GcRootLoweringMode::StatepointStackmaps,
            "__LLVM_StackMaps",
        )?;
        check(
            !olang_mlir::raw_mlir_module(&w).ptr.is_null(),
            "ELF wrapper ok",
        )?;
    }

    let txt_pre = concat!(
        "module {\n",
        "  llvm.mlir.global external constant @__LLVM_StackMaps() {addr_space = 0 : i32} : i8\n",
        "  llvm.func @olang_rt_register_llvm_stackmaps(!llvm.ptr)\n",
        "  llvm.func @Txt__entry(!llvm.ptr) -> !llvm.ptr<1>\n",
        "}\n",
    );
    let txt_empty = append_unit_export_wrappers_with_mode(
        txt_pre,
        "Txt",
        &[],
        GcRootLoweringMode::StatepointStackmaps,
        "__LLVM_StackMaps",
    );
    let txt_hop = append_unit_export_wrappers_with_mode(
        "module {\n  llvm.func @Stdlib__entry(!llvm.ptr) -> !llvm.ptr<1>\n}\n",
        "Stdlib",
        &[(String::from("sub_v"), vec![0_usize, 1_usize])],
        GcRootLoweringMode::StatepointStackmaps,
        "__LLVM_StackMaps",
    );
    check(
        txt_empty.contains("@Txt__init") && txt_hop.contains("%mv1"),
        "textual wrapper empty slots and Stdlib multi-hop path covered",
    )?;
    verify_direct_macho_ld_branches()
}
