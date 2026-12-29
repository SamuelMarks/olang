// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Filesystem, baseline host environment, HTTPS archive, and shared mmap coverage tests for `olang-ports`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, UNIX_EPOCH};

use olang_error::{OlangError, OlangResult};
use olang_ports::{
    fs::{
        AtomicRenameRetryPolicy, FileStatMetadata, FsPort, InMemoryFs, PermissionDeniedPolicy,
        StdFs, current_process_nonce, has_wasm_binary_magic, is_pruned_walk_dir,
        is_transient_rename_lock_error, is_windows_executable_artifact,
        rename_with_transient_retry, system_time_to_epoch_parts,
    },
    http::{ArchiveUrl, CurlProcessFetcher, HttpArchivePort, StubArchiveFetcher},
    process::{
        BaselineEnvPolicy, CommandOutput, RecordedProcessRunner, apply_baseline_env_policy,
        merge_essential_host_env, merge_essential_host_env_from,
    },
};
use olang_types::modes::{ProcessExitCode, TimeoutMillis};

/// Verifies a boolean condition without panicking.
///
/// # Arguments
/// * `cond` - Expected `true` condition.
/// * `msg` - Failure label.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `cond` is `false`.
pub(super) fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "ports_coverage",
            message: msg.to_owned(),
        })
    }
}

/// Generic `Clone` helper avoiding `clippy::clone_on_copy`.
///
/// # Arguments
/// * `val` - Value to clone.
///
/// # Returns
/// Cloned value.
pub(super) fn clone_val<T: Clone>(val: &T) -> T {
    val.clone()
}

/// Tests `StdFs` across success, UTF-8 decode failure, file removal, permission error, and directory walk paths.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn std_fs_covers_all_success_and_error_branches() -> OlangResult<()> {
    let fs = StdFs;
    let fs_copy = clone_val(&fs);
    check(!format!("{fs_copy:?}").is_empty(), "StdFs debug/clone")?;

    let unique = format!("olang_stdfs_test_{}", std::process::id());
    let root = std::env::temp_dir().join(unique);
    let _ = fs.remove_dir_all(&root);
    fs.create_dir_all(&root.join("nested"))?;
    check(fs.exists(&root), "root exists")?;
    check(!fs.exists(&root.join("missing")), "missing does not exist")?;

    let txt_path = root.join("nested").join("hello.txt");
    fs.write_bytes(&txt_path, b"bonjour")?;
    let stat_ok = fs.file_stat(&txt_path)?;
    let stat_other = FileStatMetadata {
        byte_len: 99,
        mtime_secs: stat_ok.mtime_secs,
        mtime_nanos: stat_ok.mtime_nanos,
    };
    check(
        stat_ok.byte_len == 7
            && stat_ok == clone_val(&stat_ok)
            && stat_ok != stat_other
            && !format!("{stat_ok:?}").is_empty()
            && fs.file_stat(&root.join("nope")).is_err(),
        "StdFs::file_stat ok, missing err, and FileStatMetadata traits",
    )?;
    check(
        fs.read_to_string(&txt_path)? == "bonjour",
        "read_to_string ok",
    )?;
    let lock_file = root.join("nested").join(".build.lock");
    let lock_guard = fs.lock_exclusive(&lock_file)?;
    drop(lock_guard);
    check(
        fs.exists(&lock_file) && fs.lock_exclusive(&root.join("nested")).is_err(),
        "StdFs::lock_exclusive ok and directory open error branch",
    )?;

    let bin_path = root.join("bad_utf8.bin");
    fs.write_bytes(&bin_path, &[0xFF_u8, 0xFE_u8])?;
    check(
        fs.read_to_string(&bin_path).is_err()
            && fs.read_bytes(&root.join("nope")).is_err()
            && fs.read_to_string(&root.join("nope")).is_err()
            && fs
                .write_bytes(&root.join("no_parent").join("x"), b"1")
                .is_err()
            && fs.write_bytes(&root.join("nested"), b"1").is_err()
            && fs.create_dir_all(&txt_path.join("under_file")).is_err(),
        "StdFs read/write/mkdir error branches",
    )?;

    check(
        !fs.is_executable(&txt_path)
            && !fs.is_executable(&root)
            && !fs.is_executable(&root.join("nope")),
        "initially not executable",
    )?;
    fs.set_executable(&txt_path)?;
    #[cfg(unix)]
    check(fs.is_executable(&txt_path), "executable after Unix chmod")?;
    #[cfg(windows)]
    {
        let exe_path = root.join("sample.exe");
        fs.write_bytes(&exe_path, b"MZ\x90\x00")?;
        fs.set_executable(&exe_path)?;
        check(fs.is_executable(&exe_path), "Windows PE executable")?;
    }
    check(
        fs.set_executable(&root.join("nope")).is_err(),
        "chmod missing err",
    )?;

    verify_std_fs_recursive_walk_pruning(fs, &root)?;
    fs.remove_file(&bin_path)?;
    check(
        !fs.exists(&bin_path) && fs.remove_file(&bin_path).is_err(),
        "StdFs::remove_file ok and missing err",
    )?;
    exercise_unix_fs_permission_errors(fs, &root)?;

    fs.remove_dir_all(&root)?;
    check(
        fs.remove_dir_all(&root).is_err(),
        "remove already deleted dir err",
    )
}

/// Verifies [`is_pruned_walk_dir`] and [`StdFs::list_files_recursive`] pruning of `.git` and `target`.
///
/// # Arguments
/// * `fs` - [`StdFs`] adapter under test.
/// * `root` - Temporary directory containing nested test files.
///
/// # Errors
/// Returns an [`OlangError`] if recursive listing or pruning assertions fail.
fn verify_std_fs_recursive_walk_pruning(fs: StdFs, root: &Path) -> OlangResult<()> {
    fs.create_dir_all(&root.join(".git"))?;
    fs.write_bytes(&root.join(".git").join("HEAD"), b"ref: refs/heads/main\n")?;
    fs.create_dir_all(&root.join("target"))?;
    fs.write_bytes(&root.join("target").join("ignored.o"), b"obj")?;
    let listed = fs.list_files_recursive(root)?;
    check(
        !is_pruned_walk_dir(Path::new(""))
            && is_pruned_walk_dir(&root.join(".git"))
            && is_pruned_walk_dir(&root.join("target"))
            && !is_pruned_walk_dir(&root.join("nested"))
            && listed.len() >= 2
            && !listed
                .iter()
                .any(|p| p.ends_with("HEAD") || p.ends_with("ignored.o"))
            && fs.list_files_recursive(&root.join("nope")).is_err(),
        "recursive file list prunes .git/target and reports missing root err",
    )
}

/// Exercises Unix-specific chmod/`0o000` unreadable child-directory error paths on `StdFs`.
///
/// # Arguments
/// * `fs` - [`StdFs`] adapter under test.
/// * `root` - Temporary test directory.
///
/// # Errors
/// Returns an [`OlangError`] if expected permission errors are not observed.
#[cfg(unix)]
fn exercise_unix_fs_permission_errors(fs: StdFs, root: &Path) -> OlangResult<()> {
    use std::os::unix::fs::PermissionsExt as _;
    check(
        fs.write_bytes(Path::new("/"), b"1").is_err()
            && fs.set_executable(Path::new("/etc/hosts")).is_err(),
        "Unix root write and /etc/hosts chmod errors",
    )?;
    let locked_dir = root.join("locked");
    fs.create_dir_all(&locked_dir)?;
    std::fs::set_permissions(&locked_dir, std::fs::Permissions::from_mode(0o000))
        .map_err(|err| OlangError::io(&locked_dir, err))?;
    let locked_walk_res = fs.list_files_recursive(root);
    std::fs::set_permissions(&locked_dir, std::fs::Permissions::from_mode(0o755))
        .map_err(|err| OlangError::io(&locked_dir, err))?;
    check(locked_walk_res.is_err(), "unreadable child dir err")
}

/// Exercises missing-file error handling for [`FsPort::set_executable`] on Windows hosts.
///
/// # Arguments
/// * `fs` - [`StdFs`] adapter.
/// * `root` - Temporary test directory.
///
/// # Errors
/// Returns [`OlangError`] if missing-file check unexpectedly succeeds.
#[cfg(windows)]
fn exercise_unix_fs_permission_errors(fs: StdFs, root: &Path) -> OlangResult<()> {
    check(
        fs.write_bytes(&root.join("nested").join(".."), b"1")
            .is_err()
            && fs
                .set_executable(&root.join("missing_nonexistent_pe.exe"))
                .is_err(),
        "Windows parent-dir write and missing executable metadata error",
    )
}

/// Exercises portable timestamp conversion, Windows PE/extension executability, and Defender rename retries.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn portable_timestamps_windows_exec_and_rename_retries_cover_all_branches() -> OlangResult<()> {
    let post = system_time_to_epoch_parts(UNIX_EPOCH + Duration::new(42, 123_400));
    let pre_exact = system_time_to_epoch_parts(UNIX_EPOCH - Duration::from_secs(10));
    let pre_subsec = system_time_to_epoch_parts(UNIX_EPOCH - Duration::new(10, 250_000_000));
    check(
        post == (42, 123_400) && pre_exact == (-10, 0) && pre_subsec == (-11, 750_000_000),
        "system_time_to_epoch_parts post/pre epoch branches",
    )?;

    check(
        is_windows_executable_artifact(Path::new("olang.EXE"), b"")
            && is_windows_executable_artifact(Path::new("run.Cmd"), b"")
            && is_windows_executable_artifact(Path::new("build.BAT"), b"")
            && is_windows_executable_artifact(Path::new("dos.com"), b"")
            && is_windows_executable_artifact(Path::new("no_ext"), b"MZ\x90")
            && !is_windows_executable_artifact(Path::new("readme.txt"), b"hi")
            && !is_windows_executable_artifact(Path::new("no_ext"), b"EL")
            && has_wasm_binary_magic(b"\0asm\x01\0\0\0")
            && !has_wasm_binary_magic(b"\0as")
            && !has_wasm_binary_magic(b"ELF\x7F")
            && current_process_nonce() == std::process::id(),
        "is_windows_executable_artifact, has_wasm_binary_magic, and current_process_nonce",
    )?;

    let def_pol = AtomicRenameRetryPolicy::default();
    let win_pol = AtomicRenameRetryPolicy {
        max_retries: 2,
        initial_backoff_ms: 1,
        permission_denied_policy: PermissionDeniedPolicy::RetryAsTransientLock,
    };
    let posix_pol = AtomicRenameRetryPolicy {
        permission_denied_policy: PermissionDeniedPolicy::FailImmediately,
        ..win_pol
    };
    check(
        def_pol == clone_val(&def_pol)
            && clone_val(&PermissionDeniedPolicy::FailImmediately)
                != PermissionDeniedPolicy::RetryAsTransientLock
            && win_pol != posix_pol
            && !format!("{win_pol:?}{:?}", PermissionDeniedPolicy::FailImmediately).is_empty(),
        "AtomicRenameRetryPolicy and PermissionDeniedPolicy traits",
    )?;

    let err_share = std::io::Error::from_raw_os_error(32);
    let err_perm = std::io::Error::new(std::io::ErrorKind::PermissionDenied, "defender");
    let err_not_found = std::io::Error::new(std::io::ErrorKind::NotFound, "missing");
    check(
        is_transient_rename_lock_error(&err_share, posix_pol)
            && is_transient_rename_lock_error(&err_perm, win_pol)
            && !is_transient_rename_lock_error(&err_perm, posix_pol)
            && !is_transient_rename_lock_error(&err_not_found, win_pol),
        "is_transient_rename_lock_error branches",
    )?;

    let mut tries = 0_u32;
    let mut sleeps = 0_u32;
    rename_with_transient_retry(
        Path::new("a"),
        Path::new("b"),
        win_pol,
        &mut |_, _| {
            tries = tries.saturating_add(1);
            if tries < 3 {
                Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "busy",
                ))
            } else {
                Ok(())
            }
        },
        &mut |_| sleeps = sleeps.saturating_add(1),
    )
    .map_err(|err| OlangError::io("b", err))?;
    check(tries == 3 && sleeps == 2, "transient retry succeeds")?;

    let exhausted = rename_with_transient_retry(
        Path::new("a"),
        Path::new("b"),
        win_pol,
        &mut |_, _| Err(std::io::Error::from_raw_os_error(32)),
        &mut |_| {},
    );
    let non_transient = rename_with_transient_retry(
        Path::new("a"),
        Path::new("b"),
        win_pol,
        &mut |_, _| Err(std::io::Error::new(std::io::ErrorKind::NotFound, "gone")),
        &mut |_| {},
    );
    check(
        exhausted.is_err() && non_transient.is_err(),
        "exhausted and non-transient rename failures",
    )
}

/// Tests `InMemoryFs` across virtual files, directories, file removal, executables, and injected faults.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn in_memory_fs_covers_all_branches_and_faults() -> OlangResult<()> {
    let mem = InMemoryFs::new();
    check(!format!("{mem:?}").is_empty(), "InMemoryFs debug")?;

    mem.create_dir_all(Path::new("/repo/sub"))?;
    let _noop_lock = mem.lock_exclusive(Path::new("/repo/sub/.lock"))?;
    check(mem.exists(Path::new("/repo/sub")), "dir exists")?;
    check(!mem.exists(Path::new("/repo/missing")), "missing false")?;

    mem.write_bytes(Path::new("/repo/sub/a.ml"), b"let x = 1")?;
    mem.set_virtual_mtime("/repo/sub/a.ml", 1_700_000_999, 42);
    let mem_stat = mem.file_stat(Path::new("/repo/sub/a.ml"))?;
    check(
        mem_stat.byte_len == 9
            && mem_stat.mtime_secs == 1_700_000_999
            && mem_stat.mtime_nanos == 42
            && mem.file_stat(Path::new("/missing")).is_err(),
        "InMemoryFs::file_stat and set_virtual_mtime",
    )?;
    mem.write_bytes(Path::new("/other/b.ml"), &[0xFF_u8])?;
    mem.write_bytes(Path::new(""), b"rootless")?;

    check(
        mem.read_to_string(Path::new("/repo/sub/a.ml"))? == "let x = 1"
            && mem.exists(Path::new("/repo/sub/a.ml"))
            && mem.read_to_string(Path::new("/other/b.ml")).is_err()
            && mem.read_to_string(Path::new("/missing")).is_err(),
        "mem read_to_string branches",
    )?;

    check(
        !mem.is_executable(Path::new("/repo/sub/a.ml")),
        "not exec yet",
    )?;
    mem.set_executable(Path::new("/repo/sub/a.ml"))?;
    check(
        mem.is_executable(Path::new("/repo/sub/a.ml"))
            && mem.set_executable(Path::new("/missing")).is_err(),
        "exec set and missing chmod err",
    )?;

    let files = mem.list_files_recursive(Path::new("/repo"))?;
    check(
        files == vec![PathBuf::from("/repo/sub/a.ml")],
        "mem list_files",
    )?;
    mem.remove_file(Path::new("/other/b.ml"))?;
    check(
        !mem.exists(Path::new("/other/b.ml")) && mem.remove_file(Path::new("/other/b.ml")).is_err(),
        "InMemoryFs::remove_file ok and missing err",
    )?;

    mem.remove_dir_all(Path::new("/repo"))?;
    check(!mem.exists(Path::new("/repo/sub/a.ml")), "removed file")?;

    mem.inject_io_failure("/fault");
    check(
        mem.write_bytes(Path::new("/fault"), b"1").is_err()
            && mem.read_bytes(Path::new("/fault")).is_err()
            && mem.remove_file(Path::new("/fault")).is_err()
            && mem.create_dir_all(Path::new("/fault")).is_err()
            && mem.remove_dir_all(Path::new("/fault")).is_err()
            && mem.list_files_recursive(Path::new("/fault")).is_err()
            && mem.set_executable(Path::new("/fault")).is_err()
            && mem.file_stat(Path::new("/fault")).is_err(),
        "InMemoryFs injected fault branches",
    )
}

/// Exercises `BaselineEnvPolicy` and `merge_essential_host_env` including WebAssembly SDK variables.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn baseline_env_and_wasm_vars_cover_all_branches() -> OlangResult<()> {
    let host_sample = vec![
        (String::from("Path"), String::from("C:\\llvm23\\bin")),
        (String::from("SystemRoot"), String::from("C:\\Windows")),
        (String::from("UNRELATED_KEY"), String::from("ignored")),
    ];
    let mut env = BTreeMap::new();
    env.insert(String::from("PATH"), String::from("/custom/bin"));
    apply_baseline_env_policy(&mut env, BaselineEnvPolicy::default(), &host_sample);
    check(
        BaselineEnvPolicy::default() == BaselineEnvPolicy::StrictExactEnv
            && clone_val(&BaselineEnvPolicy::StrictExactEnv)
                != BaselineEnvPolicy::InheritOsEssentialVars
            && !format!("{:?}", BaselineEnvPolicy::InheritOsEssentialVars).is_empty()
            && env.len() == 1,
        "StrictExactEnv leaves map untouched",
    )?;
    apply_baseline_env_policy(
        &mut env,
        BaselineEnvPolicy::InheritOsEssentialVars,
        &host_sample,
    );
    merge_essential_host_env_from(
        &mut env,
        &[
            (String::from("TEMP"), String::from("C:\\Temp")),
            (String::from("WASI_SDK_PATH"), String::from("/opt/wasi-sdk")),
            (
                String::from("WASI_SYSROOT"),
                String::from("/opt/wasi-sdk/share/wasi-sysroot"),
            ),
            (String::from("BINARYEN_ROOT"), String::from("/opt/binaryen")),
            (
                String::from("WASMTIME_HOME"),
                String::from("/home/ci/.wasmtime"),
            ),
            (
                String::from("OLANG_WASM_LD"),
                String::from("/opt/llvm/bin/wasm-ld"),
            ),
        ],
    );
    let mut live_env = BTreeMap::new();
    merge_essential_host_env(&mut live_env);
    check(
        env.get("PATH").map(String::as_str) == Some("/custom/bin")
            && !env.contains_key("Path")
            && env.get("SystemRoot").map(String::as_str) == Some("C:\\Windows")
            && env.get("TEMP").map(String::as_str) == Some("C:\\Temp")
            && env.get("WASI_SDK_PATH").map(String::as_str) == Some("/opt/wasi-sdk")
            && env.get("WASI_SYSROOT").map(String::as_str)
                == Some("/opt/wasi-sdk/share/wasi-sysroot")
            && env.get("BINARYEN_ROOT").map(String::as_str) == Some("/opt/binaryen")
            && env.get("WASMTIME_HOME").map(String::as_str) == Some("/home/ci/.wasmtime")
            && env.get("OLANG_WASM_LD").map(String::as_str) == Some("/opt/llvm/bin/wasm-ld")
            && !env.contains_key("UNRELATED_KEY"),
        "case-insensitive merge_essential_host_env including WASM SDK env vars",
    )
}

/// Tests `ArchiveUrl`, `CurlProcessFetcher`, and `StubArchiveFetcher` across all branches.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn http_archive_fetchers_cover_all_branches() -> OlangResult<()> {
    let url_a = ArchiveUrl::parse(" https://example.org/a.tar.gz ")?;
    let url_b = ArchiveUrl::parse("https://example.org/b.tar.gz")?;
    check(
        url_a.as_str() == "https://example.org/a.tar.gz"
            && url_a == clone_val(&url_a)
            && url_a < url_b
            && !format!("{url_a:?}").is_empty()
            && ArchiveUrl::parse("http://insecure.org/a").is_err()
            && ArchiveUrl::parse("https://").is_err(),
        "ArchiveUrl valid/ord/eq/invalid",
    )?;

    let recorded = RecordedProcessRunner::new();
    recorded.push_response(Ok(CommandOutput {
        exit_code: ProcessExitCode::new(0),
        raw_stdout: b"TAR_BYTES".to_vec(),
        raw_stderr: Vec::new(),
        duration_ms: 3,
    }));
    recorded.push_response(Ok(CommandOutput {
        exit_code: ProcessExitCode::new(22),
        raw_stdout: Vec::new(),
        raw_stderr: b"curl: (22) 404".to_vec(),
        duration_ms: 3,
    }));
    recorded.push_response(Err(OlangError::ProcessTimeout {
        binary: PathBuf::from("curl"),
        elapsed_ms: 100,
        limit_ms: 50,
    }));

    let curl = CurlProcessFetcher::new(&recorded, "curl", TimeoutMillis::new(1000)?);
    check(
        !format!("{curl:?}").is_empty()
            && curl.download_bytes(&url_a)? == b"TAR_BYTES"
            && curl.download_bytes(&url_a).is_err()
            && curl.download_bytes(&url_a).is_err(),
        "CurlProcessFetcher branches",
    )?;

    let stub = StubArchiveFetcher::new();
    stub.register_archive(url_a.clone(), vec![1_u8, 2_u8, 3_u8]);
    check(
        !format!("{stub:?}").is_empty()
            && stub.download_bytes(&url_a)? == vec![1_u8, 2_u8, 3_u8]
            && stub.download_bytes(&url_b).is_err(),
        "StubArchiveFetcher branches",
    )
}

/// Exercises `MmapRegionId`, `MmapAccessMode`, `PosixMmapAdapter`, and `Win32FileMappingAdapter`.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn file_backed_posix_and_win32_mmap_adapters_cover_all_branches() -> OlangResult<()> {
    use olang_ports::mmap::{
        MmapAccessMode, MmapRegionId, PosixMmapAdapter, SharedMmapPort, Win32FileMappingAdapter,
    };
    use std::collections::HashSet;

    let id1 = MmapRegionId::new(1);
    let id2 = MmapRegionId::new(2);
    let mut id_set = HashSet::new();
    let _ = id_set.insert(id1);
    let mut mode_set = HashSet::new();
    let _ = mode_set.insert(MmapAccessMode::ReadOnly);
    check(
        id1.raw() == 1
            && clone_val(&id1) < id2
            && !MmapAccessMode::ReadOnly.allows_write()
            && !MmapAccessMode::ReadOnly.persists_to_backing()
            && MmapAccessMode::ReadWriteShared.allows_write()
            && MmapAccessMode::ReadWriteShared.persists_to_backing()
            && MmapAccessMode::ReadWritePrivate.allows_write()
            && !MmapAccessMode::ReadWritePrivate.persists_to_backing()
            && clone_val(&MmapAccessMode::ReadOnly) != MmapAccessMode::ReadWriteShared,
        "MmapRegionId & MmapAccessMode traits",
    )?;

    let vfs = InMemoryFs::new();
    vfs.write_bytes(Path::new("/empty.events"), b"")?;
    let posix = PosixMmapAdapter::new(&vfs);
    let win32 = Win32FileMappingAdapter::new(&vfs);
    check(
        !format!("{posix:?}{win32:?}").is_empty()
            && posix
                .create_and_map(Path::new("zero.bin"), 0, MmapAccessMode::ReadWriteShared)
                .is_err()
            && posix
                .attach_existing(Path::new("/empty.events"), MmapAccessMode::ReadOnly)
                .is_err()
            && posix
                .attach_existing(Path::new("/missing.events"), MmapAccessMode::ReadOnly)
                .is_err(),
        "zero-len and missing attach errors",
    )?;

    let created = posix.create_and_map(
        Path::new("/rings/1.events"),
        8,
        MmapAccessMode::ReadWriteShared,
    )?;
    let root_created = posix.create_and_map(
        Path::new("flat.events"),
        4,
        MmapAccessMode::ReadWritePrivate,
    )?;
    posix.write_slice(created.region_id, 0, b"OLNG")?;
    posix.write_slice(root_created.region_id, 0, b"PRIV")?;
    posix.resize_mapping(root_created.region_id, 6)?;
    posix.flush_mapping(root_created.region_id)?;

    let attached = win32.attach_existing(Path::new("/rings/1.events"), MmapAccessMode::ReadOnly)?;
    let attached_win = win32.create_and_map(
        Path::new("/rings/w.bin"),
        4,
        MmapAccessMode::ReadWriteShared,
    )?;
    win32.write_slice(attached_win.region_id, 0, b"WIN!")?;
    win32.resize_mapping(attached_win.region_id, 8)?;
    win32.flush_mapping(attached_win.region_id)?;
    check(
        clone_val(&created) != attached
            && !format!("{created:?}").is_empty()
            && win32.read_slice(attached.region_id, 0, 4)? == b"OLNG"
            && win32.read_slice(attached_win.region_id, 0, 4)? == b"WIN!"
            && posix.read_slice(root_created.region_id, 0, 4)? == b"PRIV"
            && win32.write_slice(attached.region_id, 0, b"X").is_err()
            && win32.resize_mapping(attached.region_id, 16).is_err()
            && posix.resize_mapping(created.region_id, 0).is_err()
            && posix.read_slice(created.region_id, 6, 4).is_err()
            && posix.read_slice(created.region_id, usize::MAX, 2).is_err()
            && posix.write_slice(created.region_id, 7, b"XY").is_err()
            && posix
                .write_slice(created.region_id, usize::MAX, b"X")
                .is_err(),
        "cross-adapter shared read/write/resize and bounds errors",
    )?;

    posix.resize_mapping(created.region_id, 16)?;
    posix.flush_mapping(created.region_id)?;
    posix.unmap(created.region_id)?;
    posix.unmap(root_created.region_id)?;
    win32.unmap(attached.region_id)?;
    win32.unmap(attached_win.region_id)?;
    check(
        posix.active_region_count() == 0 && win32.active_region_count() == 0,
        "all file-backed regions unmapped",
    )
}

/// Exercises stale-handle and `OsMmapKernelHooks` failure paths on `PosixMmapAdapter` and `Win32FileMappingAdapter`.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn file_backed_mmap_stale_handles_and_kernel_hooks_cover_all_branches() -> OlangResult<()> {
    use olang_ports::mmap::{
        MmapAccessMode, MmapRegionId, OsMmapKernelHooks, PosixMmapAdapter, SharedMmapPort,
        Win32FileMappingAdapter,
    };

    let vfs = InMemoryFs::new();
    vfs.write_bytes(Path::new("/rings/1.events"), b"DATA")?;
    let posix = PosixMmapAdapter::new(&vfs);
    let stale = MmapRegionId::new(777);
    check(
        posix.unmap(stale).is_err()
            && posix.read_slice(stale, 0, 1).is_err()
            && posix.write_slice(stale, 0, b"a").is_err()
            && posix.resize_mapping(stale, 4).is_err()
            && posix.flush_mapping(stale).is_err(),
        "stale unmapped region rejected",
    )?;

    let fail_hooks = clone_val(&OsMmapKernelHooks {
        on_map: |_, _| false,
        on_flush: |_| false,
        on_unmap: |_| false,
    });
    let fail_posix = PosixMmapAdapter::with_hooks(&vfs, fail_hooks);
    check(
        !format!("{fail_hooks:?}").is_empty()
            && fail_posix
                .create_and_map(
                    Path::new("/rings/f.bin"),
                    4,
                    MmapAccessMode::ReadWriteShared,
                )
                .is_err()
            && fail_posix
                .attach_existing(Path::new("/rings/1.events"), MmapAccessMode::ReadOnly)
                .is_err(),
        "kernel map/attach failure hooks",
    )?;
    let fail_flush_unmap = Win32FileMappingAdapter::with_hooks(
        &vfs,
        OsMmapKernelHooks {
            on_map: |_, _| true,
            on_flush: |_| false,
            on_unmap: |_| false,
        },
    );
    let reg = fail_flush_unmap.create_and_map(
        Path::new("/rings/fu.bin"),
        4,
        MmapAccessMode::ReadWriteShared,
    )?;
    check(
        fail_flush_unmap.flush_mapping(reg.region_id).is_err()
            && fail_flush_unmap.unmap(reg.region_id).is_err(),
        "kernel flush/unmap failure hooks",
    )
}

/// Exercises `PosixMmapAdapter` I/O failure propagation and `InMemorySharedMmapDouble` branches.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn in_memory_shared_mmap_double_and_io_faults_cover_all_branches() -> OlangResult<()> {
    use olang_ports::mmap::{
        InMemorySharedMmapDouble, MmapAccessMode, MmapRegionId, PosixMmapAdapter, SharedMmapPort,
    };

    let fault_fs = InMemoryFs::new();
    fault_fs.inject_io_failure("/bad_dir");
    fault_fs.inject_io_failure("/bad_write.bin");
    let fault_adapter = PosixMmapAdapter::new(&fault_fs);
    check(
        fault_adapter
            .create_and_map(
                Path::new("/bad_dir/x.bin"),
                4,
                MmapAccessMode::ReadWriteShared,
            )
            .is_err()
            && fault_adapter
                .create_and_map(
                    Path::new("/bad_write.bin"),
                    4,
                    MmapAccessMode::ReadWriteShared,
                )
                .is_err(),
        "create_dir_all and write_bytes error propagation",
    )?;
    let live =
        fault_adapter.create_and_map(Path::new("/live.bin"), 4, MmapAccessMode::ReadWriteShared)?;
    fault_fs.inject_io_failure("/live.bin");
    check(
        fault_adapter.read_slice(live.region_id, 0, 2).is_err()
            && fault_adapter.write_slice(live.region_id, 0, b"ab").is_err()
            && fault_adapter.resize_mapping(live.region_id, 8).is_err()
            && fault_adapter.flush_mapping(live.region_id).is_err(),
        "fs I/O failure propagation during read/write/resize/flush",
    )?;

    let dbl = InMemorySharedMmapDouble::new();
    dbl.inject_path_failure("/blocked.events");
    check(
        !format!("{dbl:?}").is_empty()
            && dbl
                .create_and_map(Path::new("/z"), 0, MmapAccessMode::ReadWriteShared)
                .is_err()
            && dbl
                .create_and_map(
                    Path::new("/blocked.events"),
                    8,
                    MmapAccessMode::ReadWriteShared,
                )
                .is_err()
            && dbl
                .attach_existing(Path::new("/blocked.events"), MmapAccessMode::ReadOnly)
                .is_err()
            && dbl
                .attach_existing(Path::new("/nope.events"), MmapAccessMode::ReadOnly)
                .is_err(),
        "InMemorySharedMmapDouble validation & injected path failures",
    )?;

    let prod = dbl.create_and_map(Path::new("/pid.events"), 8, MmapAccessMode::ReadWriteShared)?;
    let cons = dbl.attach_existing(Path::new("/pid.events"), MmapAccessMode::ReadOnly)?;
    let priv_m = dbl.create_and_map(Path::new("/priv.bin"), 4, MmapAccessMode::ReadWritePrivate)?;
    dbl.write_slice(prod.region_id, 0, b"RING")?;
    dbl.write_slice(priv_m.region_id, 0, b"COW!")?;
    dbl.resize_mapping(prod.region_id, 12)?;
    dbl.resize_mapping(priv_m.region_id, 6)?;
    dbl.flush_mapping(prod.region_id)?;
    let bogus = MmapRegionId::new(999);
    check(
        dbl.active_region_count() == 3
            && dbl.read_slice(cons.region_id, 0, 4)? == b"RING"
            && dbl.read_slice(priv_m.region_id, 0, 4)? == b"COW!"
            && dbl.resize_mapping(prod.region_id, 0).is_err()
            && dbl.resize_mapping(cons.region_id, 16).is_err()
            && dbl.resize_mapping(bogus, 8).is_err()
            && dbl.read_slice(bogus, 0, 1).is_err()
            && dbl.write_slice(bogus, 0, b"x").is_err()
            && dbl.write_slice(cons.region_id, 0, b"x").is_err()
            && dbl.flush_mapping(bogus).is_err()
            && dbl.unmap(bogus).is_err(),
        "InMemorySharedMmapDouble shared/private/readonly semantics",
    )?;
    dbl.unmap(prod.region_id)?;
    dbl.unmap(cons.region_id)?;
    dbl.unmap(priv_m.region_id)?;
    check(dbl.active_region_count() == 0, "all regions unmapped")
}
