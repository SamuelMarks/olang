// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Direct Mach-O `ld`, live native executable E2E, `stdlib-stat-index.bin`, and OCaml 5.5.2 Phase 3A E2E tests.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Command;

use olang_codegen::{DebugInfoMode, LtoMode, MockLlvmTarget};
use olang_driver::{
    DriverToolchainPaths, OlangDriverCommand, execute_driver, resolve_stdlib_stat_index,
    stdlib_cache::{
        STDLIB_BUILD_LOCK_FILENAME, STDLIB_READY_STAMP_FILENAME, STDLIB_STAT_INDEX_FILENAME,
        STDLIB_STAT_INDEX_VERSION, StatCacheOutcome, compute_required_stdlib_stems,
        ensure_stdlib_artifacts, extract_unit_stdlib_refs_ml,
        resolve_stdlib_stat_index_with_outcome,
    },
};
use olang_error::{OlangError, OlangResult};
use olang_ports::{
    fs::{FsPort, InMemoryFs, StdFs},
    process::RecordedProcessRunner,
};
use olang_types::compiler::TargetTriple;

use super::driver_flags_and_dep_graph::{SpyFsPort, args, check, clone_via_trait, push_proc};

/// Builds a baseline Mach-O [`DriverToolchainPaths`] fixture for [`verify_direct_macho_ld_branches`].
///
/// # Returns
/// Synthetic [`DriverToolchainPaths`] configured for direct Mach-O `ld` probing.
fn sample_direct_macho_toolchain() -> DriverToolchainPaths {
    DriverToolchainPaths {
        stdlib_src_dir: PathBuf::from("/stdlib"),
        libolang_rt_path: PathBuf::from("/lib/libolang_rt.a"),
        rt_include_dir: PathBuf::from("/inc"),
        cache_root_dir: PathBuf::from("/cache"),
        cc_bin: PathBuf::from("cc"),
        ar_bin: PathBuf::from("ar"),
        c_compiler: (
            olang_types::compiler::CCompilerFlavor::PosixCc,
            PathBuf::from("cc"),
        ),
        archiver: (
            olang_types::compiler::StaticArchiverFlavor::PosixAr,
            PathBuf::from("ar"),
        ),
        linker: (
            olang_types::compiler::NativeLinkerFlavor::MachODirectLd,
            PathBuf::from("cc"),
        ),
        msvc_lib_dirs: Vec::new(),
        msvc_include_dirs: Vec::new(),
        msvc_profile_rt_lib: None,
        wasm_ld_bin: None,
        clang_resource_include_dir: None,
        wasi_crt: olang_driver::WasiCrtArtifacts::default(),
        wasm_opt_bin: None,
        wasm2wat_bin: None,
        wasm_tools_bin: None,
        wasi_adapter_wasm: None,
    }
}

/// Covers every guard and version-parsing branch of [`olang_driver::try_build_direct_macho_ld_spec`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn verify_direct_macho_ld_branches() -> OlangResult<()> {
    use olang_driver::{stdlib_cache::PreparedStdlib, try_build_direct_macho_ld_spec};

    let fs = InMemoryFs::new();
    let mut tc = sample_direct_macho_toolchain();
    let objs = vec![PathBuf::from("/w/a.o")];
    let exe = Path::new("/w/a.out");
    let OlangDriverCommand::Compile(a_def) = OlangDriverCommand::parse(&args(&["/w/a.ml"]))? else {
        return check(false, "Compile");
    };
    let OlangDriverCommand::Compile(a_dbg) = OlangDriverCommand::parse(&args(&["-g", "/w/a.ml"]))?
    else {
        return check(false, "Compile");
    };
    let OlangDriverCommand::Compile(a_lto) =
        OlangDriverCommand::parse(&args(&["-flto=thin", "/w/a.ml"]))?
    else {
        return check(false, "Compile");
    };
    let linux_t = TargetTriple::new("x86_64-unknown-linux-gnu")?;
    let darwin23_x64 = TargetTriple::new("x86_64-apple-darwin23.4.0")?;
    check(
        try_build_direct_macho_ld_spec(&tc, &objs, None, exe, &a_def, &linux_t, &fs).is_none()
            && try_build_direct_macho_ld_spec(&tc, &objs, None, exe, &a_dbg, &darwin23_x64, &fs)
                .is_none()
            && try_build_direct_macho_ld_spec(&tc, &objs, None, exe, &a_lto, &darwin23_x64, &fs)
                .is_none()
            && try_build_direct_macho_ld_spec(&tc, &objs, None, exe, &a_def, &darwin23_x64, &fs)
                .is_none(),
        "non-macho, debug, lto, and missing-ld return None",
    )?;
    tc.cc_bin = PathBuf::from("/custom/clang");
    check(
        try_build_direct_macho_ld_spec(&tc, &objs, None, exe, &a_def, &darwin23_x64, &fs).is_none(),
        "custom cc_bin bypasses direct ld",
    )?;
    tc.cc_bin = PathBuf::from("cc");
    fs.write_bytes(
        Path::new("/Library/Developer/CommandLineTools/usr/bin/ld"),
        b"ld",
    )?;
    check(
        try_build_direct_macho_ld_spec(&tc, &objs, None, exe, &a_def, &darwin23_x64, &fs).is_none(),
        "ld without MacOSX.sdk returns None",
    )?;
    fs.write_bytes(
        Path::new("/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk"),
        b"sdk",
    )?;
    let missing_ps = PreparedStdlib {
        cmi_dir: PathBuf::from("/cmi"),
        archive_path: PathBuf::from("/missing/libstd.a"),
        linked_units: Vec::new(),
    };
    fs.write_bytes(Path::new("/cache/libstd.a"), b"!<arch>\n")?;
    let present_ps = PreparedStdlib {
        cmi_dir: PathBuf::from("/cmi"),
        archive_path: PathBuf::from("/cache/libstd.a"),
        linked_units: Vec::new(),
    };
    let with_std = try_build_direct_macho_ld_spec(
        &tc,
        &objs,
        Some(&present_ps),
        exe,
        &a_def,
        &darwin23_x64,
        &fs,
    );
    check(
        try_build_direct_macho_ld_spec(&tc, &objs, None, exe, &a_def, &darwin23_x64, &fs).is_some()
            && with_std.is_some_and(|s| {
                s.args
                    .contains(&std::ffi::OsString::from("/cache/libstd.a"))
            }),
        "direct Mach-O ld with and without stdlib archive",
    )?;
    for raw_t in [
        "x86_64-apple-darwin23.4.0",
        "arm64-apple-darwin27.2.0",
        "aarch64-apple-macos",
        "arm64-apple-darwin27",
        "arm64-apple-darwin.0",
    ] {
        let t = TargetTriple::new(raw_t)?;
        let spec =
            try_build_direct_macho_ld_spec(&tc, &objs, Some(&missing_ps), exe, &a_def, &t, &fs);
        check(spec.is_some(), raw_t)?;
    }
    Ok(())
}

/// Exercises in-process `execute_driver` across `ShowVersion`, `-nostdlib`, and `LinkStdlib`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_in_process_execute_driver() -> OlangResult<()> {
    let ver_cmd = OlangDriverCommand::ShowVersion;
    check(
        execute_driver(&ver_cmd, &StdFs)?
            .stdout
            .contains("olang 0.0.2"),
        "execute_driver ShowVersion",
    )?;
    let unit_ml = format!("{}/../../stdlib/unit.ml", env!("CARGO_MANIFEST_DIR"));
    let nostd_e = OlangDriverCommand::parse(&args(&["-E", "-nostdlib", &unit_ml]))?;
    check(
        !execute_driver(&nostd_e, &StdFs)?.stdout.is_empty(),
        "execute_driver -E -nostdlib",
    )?;
    let std_e = OlangDriverCommand::parse(&args(&["-E", &unit_ml]))?;
    check(
        !execute_driver(&std_e, &StdFs)?.stdout.is_empty(),
        "execute_driver -E with stdlib",
    )
}

/// End-to-end live compilation, execution, uncaught exception exit-code 2, and `olang` CLI binary test.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn end_to_end_native_executable_and_cli_binary_covered() -> OlangResult<()> {
    verify_in_process_execute_driver()?;

    let olang_bin = env!("CARGO_BIN_EXE_olang");
    let bad_run = Command::new(olang_bin)
        .status()
        .map_err(|e| OlangError::io("olang", e))?;
    check(!bad_run.success(), "empty args exits 1")?;

    let ver_run = Command::new(olang_bin)
        .arg("-version")
        .output()
        .map_err(|e| OlangError::io("olang", e))?;
    check(ver_run.status.success(), "olang -version exits 0")?;

    // Live multi-unit + C stub (`<caml/mlvalues.h>`) + Stdlib `at_exit` + uncaught exception test:
    let sb = std::env::temp_dir().join(format!("olang_e2e_drv_{}", std::process::id()));
    StdFs.create_dir_all(&sb)?;
    let exe_suffix = std::env::consts::EXE_SUFFIX;
    let stub_c = sb.join("c_inc.c");
    let helper_ml = sb.join("helper.ml");
    let main_ml = sb.join("main_prog.ml");
    let exn_ml = sb.join("uncaught_prog.ml");
    let ok_exe = sb.join(format!("ok_prog{exe_suffix}"));
    let exn_exe = sb.join(format!("exn_prog{exe_suffix}"));

    StdFs.write_bytes(
        &stub_c,
        b"#include <caml/mlvalues.h>\nCAMLprim value olang_test_c_inc(value x) { return Val_int(Int_val(x) + 1); }\n",
    )?;
    StdFs.write_bytes(
        &helper_ml,
        b"external c_inc : int -> int = \"olang_test_c_inc\"\nlet msg = \"olang e2e ok \" ^ string_of_int (c_inc 41)\n",
    )?;
    StdFs.write_bytes(
        &main_ml,
        b"let () = at_exit (fun () -> print_endline \"bye\"); print_endline Helper.msg\n",
    )?;
    StdFs.write_bytes(&exn_ml, b"let () = failwith \"kaboom\"\n")?;

    let build_ok = Command::new(olang_bin)
        .arg(&stub_c)
        .arg(&main_ml)
        .arg(&helper_ml)
        .arg("-o")
        .arg(&ok_exe)
        .output()
        .map_err(|e| OlangError::io("olang build ok", e))?;
    check(
        build_ok.status.success(),
        &format!(
            "olang build ok failed: {}",
            String::from_utf8_lossy(&build_ok.stderr)
        ),
    )?;
    let run_ok = Command::new(&ok_exe)
        .output()
        .map_err(|e| OlangError::io("run ok_exe", e))?;
    let ok_stdout = String::from_utf8_lossy(&run_ok.stdout).replace("\r\n", "\n");
    let ok_stderr = String::from_utf8_lossy(&run_ok.stderr);
    check(
        run_ok.status.code() == Some(0) && ok_stdout == "olang e2e ok 42\nbye\n",
        &format!(
            "unexpected ok_exe output: status={:?} stdout={ok_stdout:?} stderr={ok_stderr:?}",
            run_ok.status.code()
        ),
    )?;

    let build_exn = Command::new(olang_bin)
        .arg(&exn_ml)
        .arg("-o")
        .arg(&exn_exe)
        .output()
        .map_err(|e| OlangError::io("olang build exn", e))?;
    check(build_exn.status.success(), "olang build exn")?;
    let run_exn = Command::new(&exn_exe)
        .output()
        .map_err(|e| OlangError::io("run exn_exe", e))?;
    let exn_stderr = String::from_utf8_lossy(&run_exn.stderr).replace("\r\n", "\n");
    check(
        run_exn.status.code() == Some(2)
            && exn_stderr == "Fatal error: exception Failure(\"kaboom\")\n",
        &format!(
            "unexpected exn_exe outcome: code={:?} stderr={exn_stderr:?}",
            run_exn.status.code()
        ),
    )?;

    verify_thinlto_executable_e2e(olang_bin, &sb, &stub_c, &main_ml, &helper_ml)?;
    verify_stdlib_cross_process_build_lock_handoff(&sb)?;
    let _ = StdFs.remove_dir_all(&sb);
    Ok(())
}

/// Verifies cross-process `.stdlib-build.lock` serialization (waiting sibling wakes to warm hit with
/// zero `ar` invocations) and lock-open error propagation in [`ensure_stdlib_artifacts`].
///
/// # Arguments
/// * `sb` - Temporary sandbox directory on the host filesystem.
///
/// # Errors
/// Returns [`OlangError`] on lock serialization or error-propagation mismatch.
fn verify_stdlib_cross_process_build_lock_handoff(sb: &Path) -> OlangResult<()> {
    use olang_mlir::PersistentMlirSession;
    use olang_types::compiler::OptimizationLevel;

    let lock_sb = sb.join("stdlib_lock_test");
    let sdir = lock_sb.join("stdlib");
    let cdir = lock_sb.join("cache");
    StdFs.create_dir_all(&sdir)?;
    StdFs.create_dir_all(&cdir)?;
    StdFs.write_bytes(&sdir.join("unit.ml"), b"let equal () () = true\n")?;

    let triple = TargetTriple::new("x86_64-unknown-linux-gnu")?;
    let mut tc = sample_direct_macho_toolchain();
    tc.stdlib_src_dir = sdir;
    tc.cache_root_dir = cdir;
    let seed = BTreeSet::from([String::from("Unit")]);

    // Seed the real `profile_dir` path via one cold build, then remove `archive_path` + `ready_stamp`:
    let init_runner = RecordedProcessRunner::new();
    push_proc(&init_runner, 0, b"", b"");
    let init_session = PersistentMlirSession::new();
    let init_llvm = MockLlvmTarget::new(triple.clone());
    let prep0 = ensure_stdlib_artifacts(
        &tc,
        &seed,
        &[],
        OptimizationLevel::O0,
        &triple,
        (&StdFs, &init_runner, &init_session, &init_llvm),
    )?;
    let archive_path = prep0.archive_path;
    let ready_stamp = prep0.cmi_dir.join(STDLIB_READY_STAMP_FILENAME);
    let profile_dir = archive_path
        .parent()
        .map_or_else(|| lock_sb.clone(), Path::to_path_buf);
    let lock_path = profile_dir.join(STDLIB_BUILD_LOCK_FILENAME);
    let _ = StdFs.remove_file(&archive_path);
    StdFs.remove_file(&ready_stamp)?;

    // 1. Hold `.stdlib-build.lock` on the main thread while a worker enters cold `ensure_stdlib_artifacts`;
    //    populate `archive_path` + `ready_stamp` before dropping `held_lock` so the worker hits the
    //    post-lock warm check with zero `ar` invocations!
    let held_lock = StdFs.lock_exclusive(&lock_path)?;
    let tc_worker = tc.clone();
    let seed_worker = seed.clone();
    let triple_worker = triple.clone();
    let entered_tx = std::sync::Arc::new(std::sync::Barrier::new(2));
    let entered_rx = std::sync::Arc::clone(&entered_tx);
    let worker = std::thread::spawn(move || -> OlangResult<usize> {
        let runner = RecordedProcessRunner::new();
        let session = PersistentMlirSession::new();
        let llvm = MockLlvmTarget::new(triple_worker.clone());
        entered_rx.wait();
        let prep = ensure_stdlib_artifacts(
            &tc_worker,
            &seed_worker,
            &[],
            OptimizationLevel::O0,
            &triple_worker,
            (&StdFs, &runner, &session, &llvm),
        )?;
        check(
            StdFs.exists(&prep.archive_path),
            "post-lock warm archive exists",
        )?;
        Ok(runner.calls().len())
    });
    entered_tx.wait();
    std::thread::sleep(std::time::Duration::from_millis(15));
    StdFs.write_bytes(&archive_path, b"!<arch>\n")?;
    StdFs.write_bytes(&ready_stamp, b"ready\n")?;
    drop(held_lock);
    let worker_ar_calls = worker.join().map_err(|_| OlangError::CliUsage {
        tool: "driver_coverage",
        message: String::from("stdlib lock worker panicked"),
    })??;
    check(
        worker_ar_calls == 0,
        "waiting worker woke after lock release and skipped redundant stdlib build",
    )?;

    // 2. Replace `.stdlib-build.lock` with a directory and remove `ready_stamp` to cover `lock_exclusive` error propagation:
    StdFs.remove_file(&ready_stamp)?;
    StdFs.remove_file(&lock_path)?;
    StdFs.create_dir_all(&lock_path)?;
    let runner = RecordedProcessRunner::new();
    let session = PersistentMlirSession::new();
    let llvm = MockLlvmTarget::new(triple.clone());
    check(
        ensure_stdlib_artifacts(
            &tc,
            &seed,
            &[],
            OptimizationLevel::O0,
            &triple,
            (&StdFs, &runner, &session, &llvm),
        )
        .is_err(),
        "lock_exclusive failure on directory lock_path propagates Io error",
    )
}

/// Compiles and executes a multi-unit `-flto=thin` binary in `sb`.
///
/// # Arguments
/// * `olang_bin` - Path to `olang` CLI binary.
/// * `sb` - Temporary sandbox directory.
/// * `stub_c` - C stub path.
/// * `main_ml` - Main `.ml` path.
/// * `helper_ml` - Helper `.ml` path.
///
/// # Errors
/// Returns [`OlangError`] on build or execution failure.
fn verify_thinlto_executable_e2e(
    olang_bin: &str,
    sb: &Path,
    stub_c: &Path,
    main_ml: &Path,
    helper_ml: &Path,
) -> OlangResult<()> {
    let lto_exe = sb.join(format!("lto_prog{}", std::env::consts::EXE_SUFFIX));
    let build_lto = Command::new(olang_bin)
        .arg("-O2")
        .arg("-flto=thin")
        .arg(stub_c)
        .arg(main_ml)
        .arg(helper_ml)
        .arg("-o")
        .arg(&lto_exe)
        .output()
        .map_err(|e| OlangError::io("olang build thinlto", e))?;
    check(build_lto.status.success(), &{
        let err_txt = String::from_utf8_lossy(&build_lto.stderr);
        format!("olang -flto=thin build failed: {err_txt}")
    })?;
    let run_lto = Command::new(&lto_exe)
        .output()
        .map_err(|e| OlangError::io("run lto_exe", e))?;
    let lto_stdout = String::from_utf8_lossy(&run_lto.stdout).replace("\r\n", "\n");
    check(
        run_lto.status.code() == Some(0) && lto_stdout == "olang e2e ok 42\nbye\n",
        "thinlto executable runs cleanly",
    )
}

/// Exercises `resolve_stdlib_stat_index` warm hits and stat-metadata invalidation cases.
///
/// # Errors
/// Returns [`OlangError`] on unexpected test failure.
pub(super) fn exercise_stdlib_stat_index_branches() -> OlangResult<()> {
    let vfs = InMemoryFs::new();
    let sdir = Path::new("/stat_stdlib");
    let cdir = Path::new("/stat_cache");
    let manifest_path = cdir.join(STDLIB_STAT_INDEX_FILENAME);
    vfs.write_bytes(&sdir.join("stdlib.mli"), b"val id : 'a -> 'a\n")?;
    vfs.write_bytes(&sdir.join("stdlib.ml"), b"let id x = x\n")?;
    vfs.write_bytes(
        &sdir.join("list.ml"),
        b"let hd xs = let _ = Sys.word_size in xs\n",
    )?;
    vfs.write_bytes(&sdir.join("sys.ml"), b"let word_size = 64\n")?;

    let (d_cold, deps_cold, out_cold) = resolve_stdlib_stat_index_with_outcome(sdir, cdir, &vfs)?;
    let out_copy = out_cold;
    let out_clone = clone_via_trait(&out_copy);
    check(
        out_clone == StatCacheOutcome::ColdRebuild
            && out_clone != StatCacheOutcome::WarmHit
            && !format!("{out_clone:?}").is_empty()
            && STDLIB_STAT_INDEX_VERSION != 0,
        "StatCacheOutcome derived traits and salted version constant",
    )?;
    let valid_manifest = vfs.read_bytes(&manifest_path)?;
    let spy_warm = SpyFsPort::new(&vfs);
    let (d_warm, deps_warm, out_warm) =
        resolve_stdlib_stat_index_with_outcome(sdir, cdir, &spy_warm)?;
    check(
        out_warm == StatCacheOutcome::WarmHit
            && spy_warm.snapshot().read_count == 0
            && d_cold == d_warm
            && deps_cold == deps_warm
            && deps_warm.contains_key("list"),
        "warm stat index hit matches cold digest with zero stdlib source reads",
    )?;

    // `mtime_secs` mutation invalidation:
    vfs.set_virtual_mtime("/stat_stdlib/sys.ml", 1_900_000_000, 0);
    let (d_mtime_secs, _, out_secs) = resolve_stdlib_stat_index_with_outcome(sdir, cdir, &vfs)?;
    check(
        out_secs == StatCacheOutcome::ColdRebuild && d_mtime_secs == d_cold,
        "mtime_secs mutation invalidates stat index",
    )?;

    // `mtime_nanos` mutation invalidation:
    vfs.set_virtual_mtime("/stat_stdlib/sys.ml", 1_900_000_000, 777);
    let (d_mtime_nanos, _, out_nanos) = resolve_stdlib_stat_index_with_outcome(sdir, cdir, &vfs)?;
    check(
        out_nanos == StatCacheOutcome::ColdRebuild && d_mtime_nanos == d_cold,
        "mtime_nanos mutation invalidates stat index",
    )?;

    // `byte_len` mutation invalidation:
    vfs.write_bytes(&sdir.join("sys.ml"), b"let word_size = 64   \n")?;
    let (d_byte_len, _, out_len) = resolve_stdlib_stat_index_with_outcome(sdir, cdir, &vfs)?;
    check(
        out_len == StatCacheOutcome::ColdRebuild && d_byte_len != d_cold,
        "byte_len mutation invalidates stat index",
    )?;

    // Added `stdlib` file invalidation:
    vfs.write_bytes(&sdir.join("sys.ml"), b"let word_size = 32\n")?;
    vfs.write_bytes(&sdir.join("unit.ml"), b"let equal () () = true\n")?;
    let (d_changed, _, out_added) = resolve_stdlib_stat_index_with_outcome(sdir, cdir, &vfs)?;
    let manifest_with_unit = vfs.read_bytes(&manifest_path)?;
    check(
        out_added == StatCacheOutcome::ColdRebuild && d_changed != d_cold,
        "added stdlib file invalidates stat index",
    )?;

    // Removed `stdlib` file invalidation (manifest recorded 5 files, tree now has 4):
    let vfs_removed = InMemoryFs::new();
    vfs_removed.write_bytes(&sdir.join("stdlib.mli"), b"val id : 'a -> 'a\n")?;
    vfs_removed.write_bytes(&sdir.join("stdlib.ml"), b"let id x = x\n")?;
    vfs_removed.write_bytes(
        &sdir.join("list.ml"),
        b"let hd xs = let _ = Sys.word_size in xs\n",
    )?;
    vfs_removed.write_bytes(&sdir.join("sys.ml"), b"let word_size = 32\n")?;
    vfs_removed.write_bytes(&manifest_path, &manifest_with_unit)?;
    let (_, _, out_removed) = resolve_stdlib_stat_index_with_outcome(sdir, cdir, &vfs_removed)?;
    check(
        out_removed == StatCacheOutcome::ColdRebuild,
        "removed stdlib file invalidates stat index",
    )?;

    verify_stat_index_corruption_and_errors(
        sdir,
        cdir,
        &manifest_path,
        &vfs,
        valid_manifest,
        d_changed,
    )?;
    verify_stdlib_alias_pruning_and_minimal_core()
}

/// Verifies `stdlib-stat-index.bin` corruption recovery and `.ml` rebuild error propagation.
///
/// # Arguments
/// * `sdir` - Virtual `stdlib/` directory.
/// * `cdir` - Virtual cache directory.
/// * `manifest_path` - Path to `stdlib-stat-index.bin`.
/// * `vfs` - Backing [`InMemoryFs`].
/// * `valid_manifest` - Valid baseline manifest byte vector.
/// * `expected_digest` - Expected recomputed tree digest.
///
/// # Errors
/// Returns [`OlangError`] on unexpected test failure.
fn verify_stat_index_corruption_and_errors(
    sdir: &Path,
    cdir: &Path,
    manifest_path: &Path,
    vfs: &InMemoryFs,
    valid_manifest: Vec<u8>,
    expected_digest: u64,
) -> OlangResult<()> {
    // Exhaustive truncation across every byte boundary (covers truncated u32, u64, and UTF-8 string):
    for prefix_len in 0..valid_manifest.len() {
        let truncated = valid_manifest.get(..prefix_len).unwrap_or(&[]);
        vfs.write_bytes(manifest_path, truncated)?;
        let (d_rec, _, out_trunc) = resolve_stdlib_stat_index_with_outcome(sdir, cdir, vfs)?;
        check(
            out_trunc == StatCacheOutcome::ColdRebuild && d_rec == expected_digest,
            "truncated manifest gracefully rebuilt",
        )?;
    }

    // Bad magic `"XXXX"`:
    let mut bad_magic = valid_manifest.clone();
    for slot in bad_magic.iter_mut().take(4) {
        *slot = b'X';
    }
    vfs.write_bytes(manifest_path, &bad_magic)?;
    let (_, _, out_magic) = resolve_stdlib_stat_index_with_outcome(sdir, cdir, vfs)?;
    check(
        out_magic == StatCacheOutcome::ColdRebuild,
        "bad magic XXXX rejected",
    )?;

    // Bad version:
    let mut bad_ver = valid_manifest.clone();
    let bumped_ver = STDLIB_STAT_INDEX_VERSION.wrapping_add(1).to_le_bytes();
    for (dst, src) in bad_ver.iter_mut().skip(4).take(4).zip(bumped_ver) {
        *dst = src;
    }
    vfs.write_bytes(manifest_path, &bad_ver)?;
    let (_, _, out_ver) = resolve_stdlib_stat_index_with_outcome(sdir, cdir, vfs)?;
    check(
        out_ver == StatCacheOutcome::ColdRebuild,
        "bad version rejected",
    )?;

    // Invalid UTF-8 string bytes inside length-prefixed path:
    let mut bad_utf8 = valid_manifest.clone();
    if let Some(str_byte) = bad_utf8.get_mut(24) {
        *str_byte = 0xFF;
    }
    vfs.write_bytes(manifest_path, &bad_utf8)?;
    let (_, _, out_utf8) = resolve_stdlib_stat_index_with_outcome(sdir, cdir, vfs)?;
    check(
        out_utf8 == StatCacheOutcome::ColdRebuild,
        "invalid UTF-8 string rejected",
    )?;

    // Trailing-bytes rejection:
    let mut trailing = valid_manifest;
    trailing.push(0xAA);
    vfs.write_bytes(manifest_path, &trailing)?;
    let (_, _, out_trail) = resolve_stdlib_stat_index_with_outcome(sdir, cdir, vfs)?;
    check(
        out_trail == StatCacheOutcome::ColdRebuild,
        "trailing bytes rejected",
    )?;

    // Rebuild error propagation on invalid UTF-8 and syntax error in `.ml`:
    let err_vfs = InMemoryFs::new();
    err_vfs.write_bytes(&sdir.join("stdlib.ml"), &[0xFF_u8])?;
    check(
        resolve_stdlib_stat_index(sdir, cdir, &err_vfs).is_err(),
        "invalid UTF-8 in stdlib .ml propagates error",
    )?;
    err_vfs.write_bytes(&sdir.join("stdlib.ml"), b"let s = \"unterminated\n")?;
    check(
        resolve_stdlib_stat_index(sdir, cdir, &err_vfs).is_err(),
        "syntax error in stdlib .ml propagates error",
    )
}

/// Verifies `Stdlib` alias pruning, `Stdlib.Hashtbl` qualified masks, and `< 8` core units on `bench_01`.
///
/// # Errors
/// Returns [`OlangError`] on unexpected dependency closure mismatch.
fn verify_stdlib_alias_pruning_and_minimal_core() -> OlangResult<()> {
    let vfs = InMemoryFs::new();
    let sdir = Path::new("/alias_stdlib");
    let cdir = Path::new("/alias_cache");
    vfs.write_bytes(&sdir.join("unit.ml"), b"let equal () () = true\n")?;
    vfs.write_bytes(&sdir.join("sys.ml"), b"let word_size = 64\n")?;
    vfs.write_bytes(&sdir.join("bytes.ml"), b"let empty = \"\"\n")?;
    vfs.write_bytes(&sdir.join("callback.ml"), b"let register _ _ = ()\n")?;
    vfs.write_bytes(&sdir.join("list.ml"), b"let rev xs = xs\n")?;
    vfs.write_bytes(&sdir.join("array.ml"), b"let len _ = 0\n")?;
    vfs.write_bytes(&sdir.join("hashtbl.ml"), b"let create _ = Array.len ()\n")?;
    vfs.write_bytes(&sdir.join("format.ml"), b"let pp () = List.rev []\n")?;
    vfs.write_bytes(&sdir.join("scanf.ml"), b"let scan () = Format.pp ()\n")?;
    vfs.write_bytes(
        &sdir.join("stdlib.ml"),
        b"let ws = Sys.word_size\nlet () = Callback.register \"k\" 0\nmodule _ = Unit\nmodule Renamed = Bytes\nmodule Inline = struct let k = 1 end\nmodule List = List\nmodule Hashtbl = Hashtbl\nmodule Format = (Format : sig end)\nmodule Scanf = Scanf\n",
    )?;

    let (_, deps_by_stem) = resolve_stdlib_stat_index(sdir, cdir, &vfs)?;
    let pure_seed = BTreeSet::from([String::from("Stdlib")]);
    let pure_mask = compute_required_stdlib_stems(&pure_seed, &[], &deps_by_stem);
    check(
        pure_mask.contains(&String::from("stdlib"))
            && pure_mask.contains(&String::from("sys"))
            && pure_mask.contains(&String::from("callback"))
            && pure_mask.contains(&String::from("unit"))
            && pure_mask.contains(&String::from("bytes"))
            && !pure_mask.contains(&String::from("list"))
            && !pure_mask.contains(&String::from("hashtbl"))
            && !pure_mask.contains(&String::from("format"))
            && !pure_mask.contains(&String::from("scanf")),
        "pure print_int excludes aliased List/Hashtbl/Format/Scanf while keeping runtime initializers",
    )?;

    let mut qual_refs = extract_unit_stdlib_refs_ml(
        Path::new("client.ml"),
        "module AliasStd = Stdlib\nlet v = Stdlib.ws\nlet h = Stdlib.Hashtbl.create 16\n",
    )?;
    qual_refs.insert(String::from("Stdlib.Hashtbl.Make"));
    let qual_mask = compute_required_stdlib_stems(&qual_refs, &[], &deps_by_stem);
    let unqual_seed = BTreeSet::from([String::from("Stdlib"), String::from("Hashtbl")]);
    let unqual_mask = compute_required_stdlib_stems(&unqual_seed, &[], &deps_by_stem);
    check(
        qual_mask == unqual_mask
            && qual_mask.contains(&String::from("hashtbl"))
            && qual_mask.contains(&String::from("array"))
            && !qual_mask.contains(&String::from("format"))
            && !qual_mask.contains(&String::from("scanf")),
        "Stdlib.Hashtbl qualified access matches unqualified Hashtbl transitive closure",
    )?;

    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map_or_default(Path::to_path_buf);
    let real_stdlib = repo_root.join("stdlib");
    let bench_01 = repo_root.join("benchmarks/suite/bench_01_int63_scalar_collatz_crc.ml");
    let std_fs = StdFs;
    let bench_src = std_fs.read_to_string(&bench_01)?;
    let bench_refs = extract_unit_stdlib_refs_ml(&bench_01, &bench_src)?;
    let real_cache = InMemoryFs::new();
    for entry in std_fs.list_files_recursive(&real_stdlib)? {
        if let Ok(rel) = entry.strip_prefix(&real_stdlib) {
            let bytes = std_fs.read_bytes(&entry)?;
            real_cache.write_bytes(&Path::new("/repo_stdlib").join(rel), &bytes)?;
        }
    }
    let (_, real_deps) = resolve_stdlib_stat_index(
        Path::new("/repo_stdlib"),
        Path::new("/repo_cache"),
        &real_cache,
    )?;
    let bench_01_stems = compute_required_stdlib_stems(&bench_refs, &[], &real_deps);
    check(
        !bench_01_stems.is_empty() && bench_01_stems.len() < 8,
        "01_int63_scalar_collatz_crc links < 8 core stdlib units",
    )
}

/// Verifies Phase M5 CLI flags, target auto-debug, CPU/PGO/CRT modes, and `.obj`/`.lib` inputs.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn phase_m5_cli_flags_and_inputs_cover_all_branches() -> OlangResult<()> {
    use olang_driver::{DebugFlagOrigin, DriverInput, LinkerOverride};
    use olang_types::compiler::{MsvcCrtLinkage, PgoMode, TargetCpuPolicy};

    let win_cmd = OlangDriverCommand::parse(&args(&[
        "-g",
        "--target",
        "x86_64-pc-windows-msvc",
        "-flto",
        "-march=x86-64-v3",
        "-fprofile-generate",
        "-fuse-ld=lld",
        "-mscrt=mt",
        "UnitA.OBJ",
        "extra.LIB",
        "main.ML",
    ]))?;
    let OlangDriverCommand::Compile(w) = win_cmd else {
        return check(false, "expected Compile");
    };
    check(
        w.debug_info == DebugInfoMode::CodeViewPdb
            && w.debug_origin == DebugFlagOrigin::AutoFromDashG
            && w.lto_mode == LtoMode::FullLto
            && w.cpu_policy == TargetCpuPolicy::X86_64V3Avx2Fma
            && w.pgo_mode == PgoMode::InstrumentGenerate(None)
            && w.linker_override == LinkerOverride::ForceLld
            && w.msvc_crt == MsvcCrtLinkage::StaticMt
            && matches!(w.inputs.first(), Some(DriverInput::NativeObject(_))),
        "Windows MSVC CLI flags and case-insensitive .OBJ/.LIB/.ML parsed",
    )?;

    let alt_cmd = OlangDriverCommand::parse(&args(&[
        "--target=aarch64-pc-windows-msvc",
        "-gdwarf-4",
        "-gcodeview",
        "-gdwarf-4",
        "-flto=full",
        "-march=native",
        "-march=arm64-neon-lse",
        "-march=generic",
        "-mcpu=native",
        "-mcpu=znver4",
        "-fprofile-generate=/tmp/pgo",
        "-fprofile-use=/tmp/merged.profdata",
        "-fuse-ld=link",
        "-mscrt=md",
        "a.ml",
    ]))?;
    let OlangDriverCommand::Compile(a) = alt_cmd else {
        return check(false, "expected Compile");
    };
    let win_arm = TargetTriple::new("aarch64-pc-windows-msvc")?;
    check(
        a.effective_debug_info(&win_arm) == DebugInfoMode::DwarfLineTables
            && matches!(a.cpu_policy, TargetCpuPolicy::ExplicitCpu(_))
            && matches!(a.pgo_mode, PgoMode::ProfileUse(_))
            && a.linker_override == LinkerOverride::ForceMsvcLink
            && a.msvc_crt == MsvcCrtLinkage::DynamicMd,
        "explicit -gdwarf-4, -mcpu, -fprofile-use, -fuse-ld=link, and -mscrt=md parsed",
    )?;

    for bad in [
        &["--target"][..],
        &["--target=", "a.ml"],
        &["-march=bogus", "a.ml"],
        &["-mcpu=", "a.ml"],
        &["-fprofile-generate=", "a.ml"],
        &["-fprofile-use=   ", "a.ml"],
        &["-fuse-ld=gold", "a.ml"],
        &["-mscrt=bogus", "a.ml"],
    ] {
        check(
            OlangDriverCommand::parse(&args(bad)).is_err(),
            "bad Phase M5 CLI rejected",
        )?;
    }
    Ok(())
}

/// Covers `resolve_driver_toolchain` and `execute_driver` fallback and error branches.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn phase_m5_resolve_driver_toolchain_and_execute_driver_errors_covered() -> OlangResult<()> {
    use std::collections::BTreeMap;

    let vfs = InMemoryFs::new();
    let runner = RecordedProcessRunner::new();
    vfs.write_bytes(Path::new("/elf/stdlib/stdlib.ml"), b"let x = 1\n")?;
    vfs.write_bytes(Path::new("/elf/lib/libolang_rt.a"), b"!<arch>\n")?;
    let win_x64 = TargetTriple::new("x86_64-pc-windows-msvc")?;
    let empty_fs = InMemoryFs::new();
    let win_exe_cmd = OlangDriverCommand::parse(&args(&[
        "--target",
        "x86_64-pc-windows-msvc",
        "-nostdlib",
        "/no/such.ml",
    ]))?;
    let elf_exe_cmd = OlangDriverCommand::parse(&args(&[
        "--target",
        "x86_64-unknown-linux-gnu",
        "-nostdlib",
        "/no/such.ml",
    ]))?;
    let win_compile_only_cmd = OlangDriverCommand::parse(&args(&[
        "--target",
        "x86_64-pc-windows-msvc",
        "-c",
        "/no/such.ml",
    ]))?;
    let mock_win = MockLlvmTarget::new(win_x64);
    let no_vs = BTreeMap::from([(String::from("ProgramFiles(x86)"), String::from("/no_vs"))]);
    let bin_h = Some(Path::new("/elf/bin/olang"));
    let elf_ok_res = olang_driver::resolve_driver_toolchain(
        &elf_exe_cmd,
        bin_h,
        &BTreeMap::new(),
        &vfs,
        &runner,
        &mock_win,
    )?;
    let win_nonlink_fb_res = olang_driver::resolve_driver_toolchain(
        &win_compile_only_cmd,
        bin_h,
        &no_vs,
        &vfs,
        &runner,
        &mock_win,
    )?;
    let msvc_err_res = olang_driver::resolve_driver_toolchain(
        &win_exe_cmd,
        bin_h,
        &no_vs,
        &vfs,
        &runner,
        &mock_win,
    );
    check(
        elf_ok_res.is_some()
            && win_nonlink_fb_res.is_some()
            && matches!(msvc_err_res, Err(OlangError::MsvcToolchainDiscovery { .. }))
            && execute_driver(&elf_exe_cmd, &empty_fs).is_err(),
        "resolve_driver_toolchain and execute_driver error propagation",
    )
}

/// Returns the OCaml 5.5.2 Phase 3A end-to-end verification program source.
///
/// Exercises GADT `Bigarray`, `Stdlib.*` aliases, `Printf.Args`, `Format.Args`/`dprintf`/`stag`,
/// `Scanf` `%r`/`%n`/`%(...%)`, `Str` `> 9` groups, `Thread` + `Domain.DLS` + `Event`, `Unix`, and `Dynlink`.
///
/// # Returns
/// Static OCaml 5.5.2 program text.
const fn phase_3a_e2e_ocaml_source() -> &'static str {
    r#"
type Format.stag += Bold_tag

let check_bigarray () : float =
  let ba = Bigarray.Array1.create Bigarray.Float64 Bigarray.C_layout 2 in
  Bigarray.Array1.set ba 0 1.25;
  Bigarray.Array1.set ba 1 2.75;
  let step : type a b c. (a, b, c) Bigarray.Array1.t -> float = fun arr ->
    match (Bigarray.Array1.kind arr, Bigarray.Array1.layout arr) with
    | Bigarray.Float64, Bigarray.C_layout ->
        Bigarray.Array1.get arr 0 +. Bigarray.Array1.get arr 1
    | _ -> 0.0
  in
  step ba

let () =
  let ba_sum = check_bigarray () in
  assert (ba_sum = 4.0);
  let xs = Stdlib.List.map (fun x -> x + 1) [1; 2; 3] in
  let tbl = Stdlib.Hashtbl.create 4 in
  Stdlib.Hashtbl.add tbl "k" (Stdlib.List.fold_left ( + ) 0 xs);
  assert (Stdlib.Hashtbl.find tbl "k" = 9);
  let rv, suspended = Gc.ramp_up (fun () -> 55) in
  Gc.ramp_down suspended;
  assert (rv = 55);
  let joined_fmt = ("a=%d" ^^ ",b=%s") in
  assert (string_of_format joined_fmt = "a=%d%,,b=%s");
  assert (Printf.sprintf joined_fmt 1 "z" = "a=1,b=z");
  let p_args = Printf.lsprintf "%d-%s-%.3F-%.2F" [42; "ok"; 3.14159; 3.0] in
  assert (p_args = "42-ok-3.14-3.");
  let f_args = Format.lasprintf "@[<h>%d %s %.2F@]" [7; "box"; 2.0] in
  assert (f_args = "7 box 2.");
  let d_doc = Format.dprintf "<%s:%d>" "deferred" 9 in
  assert (Format.asprintf "%t" d_doc = "<deferred:9>");
  let stag_buf = Buffer.create 32 in
  let stag_ppf = Format.formatter_of_buffer stag_buf in
  Format.pp_set_mark_tags stag_ppf true;
  Format.pp_set_formatter_stag_functions stag_ppf
    { Format.mark_open_stag = (function Bold_tag -> "<b>" | _ -> "");
      mark_close_stag = (function Bold_tag -> "</b>" | _ -> "");
      print_open_stag = (fun _ -> ());
      print_close_stag = (fun _ -> ()) };
  Format.fprintf stag_ppf "@{<x>plain@}%!";
  Format.pp_open_stag stag_ppf Bold_tag;
  Format.pp_print_string stag_ppf "hi";
  Format.pp_close_stag stag_ppf ();
  Format.pp_print_flush stag_ppf ();
  assert (Buffer.contents stag_buf = "plain<b>hi</b>");
  let custom_rd ib = Scanf.bscanf ib "%d" (fun n -> n * 10) in
  let sc_out =
    Scanf.sscanf "12 abc 5" "%d %[a-c] %r%n" custom_rd
      (fun a cls r n -> Printf.sprintf "%d:%s:%d:%d" a cls r n)
  in
  assert (sc_out = "12:abc:50:8");
  let dyn_fmt = Scanf.format_from_string "%d:%s" "%d:%s" in
  let dyn_res = Scanf.sscanf "77:zed" dyn_fmt (fun n s -> Printf.sprintf "%s=%d" s n) in
  assert (dyn_res = "zed=77");
  let re12 =
    Str.regexp "\\(a\\)\\(b\\)\\(c\\)\\(d\\)\\(e\\)\\(f\\)\\(g\\)\\(h\\)\\(i\\)\\(j\\)\\(k\\)\\(l\\)"
  in
  assert (Str.string_match re12 "abcdefghijkl" 0);
  assert (Str.matched_group 12 "abcdefghijkl" = "l");
  let dls_k = Domain.DLS.new_key (fun () -> 100) in
  Domain.DLS.set dls_k 777;
  let ch = Event.new_channel () in
  let sender =
    Thread.create (fun () ->
      Thread.yield ();
      let observed_dls = Domain.DLS.get dls_k in
      Event.sync (Event.send ch (observed_dls, Thread.id (Thread.self ())))) ()
  in
  let recv_dls, child_tid = Event.sync (Event.receive ch) in
  Thread.join sender;
  assert (recv_dls = 777);
  assert (child_tid > 0 && child_tid <> Thread.id (Thread.self ()));
  let sock = Unix.socket Unix.PF_INET Unix.SOCK_STREAM 0 in
  let rcvbuf = Unix.getsockopt_int sock Unix.SO_RCVBUF in
  Unix.close sock;
  assert (rcvbuf > 0);
  Dynlink.prohibit ["Forbidden_plugin"];
  let units = Dynlink.main_program_units () in
  assert (Stdlib.List.length units > 0);
  print_string "P1|";
  Printf.printf "P2|";
  Format.printf "P3@."
"#
}

/// Compiles and executes the Phase 3A OCaml 5.5.2 standard-library verification binary end-to-end.
///
/// # Errors
/// Returns [`OlangError`] if compilation or runtime assertions fail.
#[test]
fn phase_3a_ocaml55_stdlib_gadt_printf_scanf_thread_unix_e2e() -> OlangResult<()> {
    let olang_bin = env!("CARGO_BIN_EXE_olang");
    let sb = std::env::temp_dir().join(format!("olang_p3a_e2e_{}", std::process::id()));
    StdFs.create_dir_all(&sb)?;
    let ml_path = sb.join("phase3a_check.ml");
    let exe_path = sb.join(format!("phase3a_check{}", std::env::consts::EXE_SUFFIX));
    StdFs.write_bytes(&ml_path, phase_3a_e2e_ocaml_source().as_bytes())?;

    let build = Command::new(olang_bin)
        .arg(&ml_path)
        .arg("-o")
        .arg(&exe_path)
        .output()
        .map_err(|e| OlangError::io("olang build phase3a", e))?;
    if !build.status.success() {
        let _ = StdFs.remove_dir_all(&sb);
        return check(
            false,
            &format!(
                "phase3a build failed: {}",
                String::from_utf8_lossy(&build.stderr)
            ),
        );
    }
    let run = Command::new(&exe_path)
        .output()
        .map_err(|e| OlangError::io("run phase3a", e))?;
    let stdout = String::from_utf8_lossy(&run.stdout).replace("\r\n", "\n");
    let stderr = String::from_utf8_lossy(&run.stderr);
    let _ = StdFs.remove_dir_all(&sb);
    check(
        run.status.code() == Some(0) && stdout == "P1|P2|P3\n",
        &format!(
            "phase3a runtime failed: code={:?} stdout={stdout:?} stderr={stderr:?}",
            run.status.code()
        ),
    )
}
