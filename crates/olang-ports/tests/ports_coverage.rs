// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Integration tests achieving 100% function, line, and branch coverage for `olang-ports`.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, UNIX_EPOCH};

use olang_error::{OlangError, OlangResult};
use olang_ports::{
    fs::{
        AtomicRenameRetryPolicy, FileStatMetadata, FsPort, InMemoryFs, StdFs,
        current_process_nonce, has_wasm_binary_magic, is_pruned_walk_dir,
        is_transient_rename_lock_error, is_windows_executable_artifact,
        rename_with_transient_retry, system_time_to_epoch_parts,
    },
    http::{ArchiveUrl, CurlProcessFetcher, HttpArchivePort, StubArchiveFetcher},
    process::{
        BaselineEnvPolicy, CommandOutput, CommandSpec, JobHandle, JobObjectApi, OSProcessRunner,
        ProcessPort, RecordedProcessRunner, ScopedJobTree, apply_baseline_env_policy,
        merge_essential_host_env, merge_essential_host_env_from,
    },
};
use olang_types::{
    modes::{ProcessExitCode, TimeoutMillis},
    paths::SandboxDirPath,
};

/// Verifies a boolean condition without panicking.
///
/// # Arguments
/// * `cond` - Expected `true` condition.
/// * `msg` - Failure label.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `cond` is `false`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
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
fn clone_val<T: Clone>(val: &T) -> T {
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
        fs.set_executable(&root.join("missing_nonexistent_pe.exe"))
            .is_err(),
        "Windows missing executable metadata error",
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
        treat_permission_denied_as_transient: true,
    };
    let posix_pol = AtomicRenameRetryPolicy {
        treat_permission_denied_as_transient: false,
        ..win_pol
    };
    check(
        def_pol == clone_val(&def_pol)
            && win_pol != posix_pol
            && !format!("{win_pol:?}").is_empty(),
        "AtomicRenameRetryPolicy traits",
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

/// Builds cross-platform echo, short-run, and long-sleep [`CommandSpec`] fixtures for `OSProcessRunner`.
///
/// # Arguments
/// * `sandbox` - Portable temporary sandbox directory.
/// * `env` - Subprocess environment map containing `GREETING=salut`.
///
/// # Returns
/// Tuple `(spec_echo_greeting, spec_short_ok, spec_long_timeout)`.
///
/// # Errors
/// Returns [`OlangError`] if timeout construction fails.
fn build_host_test_commands(
    sandbox: SandboxDirPath,
    env: BTreeMap<String, String>,
) -> OlangResult<(CommandSpec, CommandSpec, CommandSpec)> {
    #[cfg(unix)]
    {
        let spec_ok = CommandSpec {
            binary: PathBuf::from("/bin/sh"),
            args: vec![
                OsString::from("-c"),
                OsString::from(r#"printf '%s' "$GREETING""#),
            ],
            working_dir: Some(sandbox),
            env,
            timeout: TimeoutMillis::new(2000)?,
        };
        let spec_short = CommandSpec {
            binary: PathBuf::from("/bin/sleep"),
            args: vec![OsString::from("0.02")],
            working_dir: None,
            env: BTreeMap::new(),
            timeout: TimeoutMillis::new(2000)?,
        };
        let spec_timeout = CommandSpec {
            binary: PathBuf::from("/bin/sleep"),
            args: vec![OsString::from("5")],
            working_dir: None,
            env: BTreeMap::new(),
            timeout: TimeoutMillis::new(15)?,
        };
        Ok((spec_ok, spec_short, spec_timeout))
    }
    #[cfg(windows)]
    {
        let mut base_env = BTreeMap::new();
        merge_essential_host_env(&mut base_env);
        let mut echo_env = base_env.clone();
        echo_env.extend(env);
        let spec_ok = CommandSpec {
            binary: PathBuf::from("cmd.exe"),
            args: vec![
                OsString::from("/D"),
                OsString::from("/C"),
                OsString::from("echo"),
                OsString::from("%GREETING%"),
            ],
            working_dir: Some(sandbox),
            env: echo_env,
            timeout: TimeoutMillis::new(4000)?,
        };
        let spec_short = CommandSpec {
            binary: PathBuf::from("cmd.exe"),
            args: vec![
                OsString::from("/D"),
                OsString::from("/C"),
                OsString::from("exit"),
                OsString::from("0"),
            ],
            working_dir: None,
            env: base_env.clone(),
            timeout: TimeoutMillis::new(4000)?,
        };
        let spec_timeout = CommandSpec {
            binary: PathBuf::from("ping.exe"),
            args: vec![
                OsString::from("-n"),
                OsString::from("6"),
                OsString::from("127.0.0.1"),
            ],
            working_dir: None,
            env: base_env,
            timeout: TimeoutMillis::new(15)?,
        };
        Ok((spec_ok, spec_short, spec_timeout))
    }
}

/// Tests `OSProcessRunner` and `RecordedProcessRunner` across exit 0, timeout, and spawn error.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn process_runners_cover_all_branches() -> OlangResult<()> {
    let runner = OSProcessRunner;
    check(
        !format!("{:?}", clone_val(&runner)).is_empty(),
        "runner debug",
    )?;

    let mut env = BTreeMap::new();
    env.insert(String::from("GREETING"), String::from("salut"));
    let sandbox = SandboxDirPath::from_temp_dir();
    let (spec_ok, spec_sleep_ok, spec_timeout) = build_host_test_commands(sandbox, env)?;
    check(
        spec_ok == clone_val(&spec_ok)
            && spec_ok != spec_sleep_ok
            && !format!("{spec_ok:?}").is_empty(),
        "CommandSpec eq/clone/debug",
    )?;

    let out_ok = runner.run_command(&spec_ok)?;
    check(
        out_ok.exit_code.is_success()
            && out_ok.stdout_utf8()?.trim() == "salut"
            && out_ok.stderr_utf8()?.is_empty(),
        "OSProcessRunner stdout/env",
    )?;
    check(
        runner.run_command(&spec_sleep_ok)?.exit_code.is_success()
            && runner.run_command(&spec_timeout).is_err(),
        "short command ok and timeout killed",
    )?;

    let spec_missing = CommandSpec {
        binary: PathBuf::from("/nonexistent_olang_binary_xyz"),
        args: Vec::new(),
        working_dir: None,
        env: BTreeMap::new(),
        timeout: TimeoutMillis::new(500)?,
    };
    check(
        runner.run_command(&spec_missing).is_err(),
        "missing binary err",
    )?;

    let bad_out = CommandOutput {
        exit_code: ProcessExitCode::new(1),
        raw_stdout: vec![0xFF_u8],
        raw_stderr: vec![0xFF_u8],
        duration_ms: 1,
    };
    check(
        bad_out == clone_val(&bad_out)
            && bad_out != out_ok
            && bad_out.stdout_utf8().is_err()
            && bad_out.stderr_utf8().is_err()
            && !format!("{bad_out:?}").is_empty(),
        "CommandOutput invalid utf8 & eq",
    )?;

    let recorded = RecordedProcessRunner::new();
    recorded.push_response(Ok(out_ok.clone()));
    let replayed = recorded.run_command(&spec_sleep_ok)?;
    check(
        !format!("{recorded:?}").is_empty()
            && replayed == out_ok
            && recorded.calls().len() == 1
            && recorded.run_command(&spec_sleep_ok).is_err(),
        "RecordedProcessRunner replay and exhausted queue err",
    )
}

/// Counters tracking simulated [`JobObjectApi`] calls in `job_tree_and_baseline_env_cover_all_branches`.
static JOB_TERMINATE_CALLS: AtomicUsize = AtomicUsize::new(0);
/// Counter tracking simulated [`JobObjectApi::close_job`] invocations.
static JOB_CLOSE_CALLS: AtomicUsize = AtomicUsize::new(0);

/// Simulated job creator returning `JobHandle(0)` (unavailable).
///
/// # Returns
/// `JobHandle(0)`.
const fn fake_create_null_job() -> JobHandle {
    JobHandle(0)
}

/// Simulated job creator returning non-zero `JobHandle(77)`.
///
/// # Returns
/// `JobHandle(77)`.
const fn fake_create_ok_job() -> JobHandle {
    JobHandle(77)
}

/// Simulated `configure_job` returning `false`.
///
/// # Arguments
/// * `_job` - Target job handle.
///
/// # Returns
/// `false`.
const fn fake_configure_fail(_job: JobHandle) -> bool {
    false
}

/// Simulated `configure_job` returning `true`.
///
/// # Arguments
/// * `_job` - Target job handle.
///
/// # Returns
/// `true`.
const fn fake_configure_ok(_job: JobHandle) -> bool {
    true
}

/// Simulated `assign_process` returning `false`.
///
/// # Arguments
/// * `_job` - Target job handle.
/// * `_proc_raw` - Target process handle.
///
/// # Returns
/// `false`.
const fn fake_assign_fail(_job: JobHandle, _proc_raw: usize) -> bool {
    false
}

/// Simulated `assign_process` returning `true`.
///
/// # Arguments
/// * `_job` - Target job handle.
/// * `_proc_raw` - Target process handle.
///
/// # Returns
/// `true`.
const fn fake_assign_ok(_job: JobHandle, _proc_raw: usize) -> bool {
    true
}

/// Simulated `terminate_job` incrementing [`JOB_TERMINATE_CALLS`].
///
/// # Arguments
/// * `_job` - Target job handle.
/// * `_code` - Termination code.
fn fake_terminate_job(_job: JobHandle, _code: u32) {
    let _ = JOB_TERMINATE_CALLS.fetch_add(1, Ordering::SeqCst);
}

/// Simulated `close_job` incrementing [`JOB_CLOSE_CALLS`].
///
/// # Arguments
/// * `_job` - Target job handle.
fn fake_close_job(_job: JobHandle) {
    let _ = JOB_CLOSE_CALLS.fetch_add(1, Ordering::SeqCst);
}

/// Exercises `ScopedJobTree` and `JobObjectApi` across attach, failure, terminate, and drop branches.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn job_tree_lifecycle_covers_all_branches() -> OlangResult<()> {
    JOB_TERMINATE_CALLS.store(0, Ordering::SeqCst);
    JOB_CLOSE_CALLS.store(0, Ordering::SeqCst);

    let api_ok = JobObjectApi {
        create_raw_job: fake_create_ok_job,
        configure_job: fake_configure_ok,
        assign_process: fake_assign_ok,
        terminate_job: fake_terminate_job,
        close_job: fake_close_job,
    };
    let api_null = JobObjectApi {
        create_raw_job: fake_create_null_job,
        ..api_ok
    };
    let api_cfg_fail = JobObjectApi {
        configure_job: fake_configure_fail,
        ..api_ok
    };
    let api_assign_fail = JobObjectApi {
        assign_process: fake_assign_fail,
        ..api_ok
    };
    check(
        !format!("{:?}{:?}", clone_val(&api_ok), clone_val(&JobHandle(1))).is_empty()
            && JobHandle(1) != JobHandle(2)
            && ScopedJobTree::attach(api_ok, 0).is_none()
            && ScopedJobTree::attach(api_null, 99).is_none()
            && ScopedJobTree::attach(api_cfg_fail, 99).is_none()
            && ScopedJobTree::attach(api_assign_fail, 99).is_none()
            && JOB_CLOSE_CALLS.load(Ordering::SeqCst) == 2,
        "ScopedJobTree null/fail branches close leaked job",
    )?;

    {
        let Some(tree) = ScopedJobTree::attach(api_ok, 99) else {
            return Err(OlangError::CliUsage {
                tool: "ports_coverage",
                message: String::from("expected Some(ScopedJobTree)"),
            });
        };
        check(
            tree.handle() == JobHandle(77) && !format!("{tree:?}").is_empty(),
            "ScopedJobTree handle and debug",
        )?;
        tree.terminate_tree();
    }
    check(
        JOB_TERMINATE_CALLS.load(Ordering::SeqCst) == 1
            && JOB_CLOSE_CALLS.load(Ordering::SeqCst) == 3,
        "ScopedJobTree terminate and Drop close",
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
