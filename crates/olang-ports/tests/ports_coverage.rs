// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Integration tests achieving 100% function, line, and branch coverage for `olang-ports`.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_ports::{
    fs::{FileStatMetadata, FsPort, InMemoryFs, StdFs},
    http::{ArchiveUrl, CurlProcessFetcher, HttpArchivePort, StubArchiveFetcher},
    process::{CommandOutput, CommandSpec, OSProcessRunner, ProcessPort, RecordedProcessRunner},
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

/// Tests `StdFs` across success, UTF-8 decode failure, permission error, and directory walk paths.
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
        fs.read_to_string(&bin_path).is_err(),
        "invalid utf8 rejected",
    )?;
    check(
        fs.read_bytes(&root.join("nope")).is_err(),
        "read missing err",
    )?;
    check(
        fs.read_to_string(&root.join("nope")).is_err(),
        "read_to_string missing",
    )?;
    check(
        fs.write_bytes(&root.join("no_parent").join("x"), b"1")
            .is_err(),
        "write missing parent err",
    )?;
    check(
        fs.write_bytes(&root.join("nested"), b"1").is_err(),
        "write over existing directory err",
    )?;
    check(
        fs.write_bytes(Path::new("/"), b"1").is_err(),
        "write over root err",
    )?;
    check(
        fs.create_dir_all(&txt_path.join("under_file")).is_err(),
        "create_dir_all under file err",
    )?;

    check(!fs.is_executable(&txt_path), "initially not executable")?;
    check(
        !fs.is_executable(&root.join("nope")),
        "missing not executable",
    )?;
    fs.set_executable(&txt_path)?;
    check(fs.is_executable(&txt_path), "executable after chmod")?;
    check(
        fs.set_executable(&root.join("nope")).is_err(),
        "chmod missing err",
    )?;
    check(
        fs.set_executable(Path::new("/etc/hosts")).is_err(),
        "chmod /etc/hosts permission err",
    )?;

    let listed = fs.list_files_recursive(&root)?;
    check(listed.len() == 2, "recursive file list count")?;
    check(
        fs.list_files_recursive(&root.join("nope")).is_err(),
        "list missing root err",
    )?;

    let locked_dir = root.join("locked");
    fs.create_dir_all(&locked_dir)?;
    std::fs::set_permissions(&locked_dir, std::fs::Permissions::from_mode(0o000))
        .map_err(|err| OlangError::io(&locked_dir, err))?;
    let locked_walk_res = fs.list_files_recursive(&root);
    std::fs::set_permissions(&locked_dir, std::fs::Permissions::from_mode(0o755))
        .map_err(|err| OlangError::io(&locked_dir, err))?;
    check(locked_walk_res.is_err(), "unreadable child dir err")?;

    fs.remove_dir_all(&root)?;
    check(
        fs.remove_dir_all(&root).is_err(),
        "remove already deleted dir err",
    )?;
    Ok(())
}

/// Tests `InMemoryFs` across virtual files, directories, executables, and injected faults.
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
        mem.read_to_string(Path::new("/repo/sub/a.ml"))? == "let x = 1",
        "mem read_to_string",
    )?;
    check(mem.exists(Path::new("/repo/sub/a.ml")), "file exists")?;
    check(
        mem.read_to_string(Path::new("/other/b.ml")).is_err(),
        "mem utf8 err",
    )?;
    check(
        mem.read_to_string(Path::new("/missing")).is_err(),
        "mem missing err",
    )?;

    check(
        !mem.is_executable(Path::new("/repo/sub/a.ml")),
        "not exec yet",
    )?;
    mem.set_executable(Path::new("/repo/sub/a.ml"))?;
    check(mem.is_executable(Path::new("/repo/sub/a.ml")), "exec set")?;
    check(
        mem.set_executable(Path::new("/missing")).is_err(),
        "chmod missing virtual file",
    )?;

    let files = mem.list_files_recursive(Path::new("/repo"))?;
    check(
        files == vec![PathBuf::from("/repo/sub/a.ml")],
        "mem list_files",
    )?;

    mem.remove_dir_all(Path::new("/repo"))?;
    check(!mem.exists(Path::new("/repo/sub/a.ml")), "removed file")?;

    mem.inject_io_failure("/fault");
    check(
        mem.write_bytes(Path::new("/fault"), b"1").is_err(),
        "fault write",
    )?;
    check(mem.read_bytes(Path::new("/fault")).is_err(), "fault read")?;
    check(
        mem.create_dir_all(Path::new("/fault")).is_err(),
        "fault mkdir",
    )?;
    check(
        mem.remove_dir_all(Path::new("/fault")).is_err(),
        "fault rmdir",
    )?;
    check(
        mem.list_files_recursive(Path::new("/fault")).is_err(),
        "fault list",
    )?;
    check(
        mem.set_executable(Path::new("/fault")).is_err()
            && mem.file_stat(Path::new("/fault")).is_err(),
        "fault chmod and file_stat",
    )?;
    Ok(())
}

/// Tests `OSProcessRunner` and `RecordedProcessRunner` across exit 0, non-zero, timeout, and spawn error.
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
    let sandbox = SandboxDirPath::new("/tmp")?;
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
    let spec_other = CommandSpec {
        binary: PathBuf::from("/bin/true"),
        args: Vec::new(),
        working_dir: None,
        env: BTreeMap::new(),
        timeout: TimeoutMillis::new(2000)?,
    };
    check(
        spec_ok == clone_val(&spec_ok)
            && spec_ok != spec_other
            && !format!("{spec_ok:?}").is_empty(),
        "CommandSpec eq/clone/debug",
    )?;

    let out_ok = runner.run_command(&spec_ok)?;
    check(
        out_ok.exit_code.is_success()
            && out_ok.stdout_utf8()? == "salut"
            && out_ok.stderr_utf8()?.is_empty(),
        "OSProcessRunner stdout/env",
    )?;

    let spec_sleep_ok = CommandSpec {
        binary: PathBuf::from("/bin/sleep"),
        args: vec![OsString::from("0.02")],
        working_dir: None,
        env: BTreeMap::new(),
        timeout: TimeoutMillis::new(2000)?,
    };
    check(
        runner.run_command(&spec_sleep_ok)?.exit_code.is_success(),
        "short sleep ok",
    )?;

    let spec_timeout = CommandSpec {
        binary: PathBuf::from("/bin/sleep"),
        args: vec![OsString::from("5")],
        working_dir: None,
        env: BTreeMap::new(),
        timeout: TimeoutMillis::new(15)?,
    };
    check(runner.run_command(&spec_timeout).is_err(), "timeout killed")?;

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
    check(
        !format!("{recorded:?}").is_empty(),
        "RecordedProcessRunner debug",
    )?;
    recorded.push_response(Ok(out_ok.clone()));
    let replayed = recorded.run_command(&spec_other)?;
    check(
        replayed == out_ok && recorded.calls().len() == 1,
        "recorded replay",
    )?;
    check(
        recorded.run_command(&spec_other).is_err(),
        "exhausted queue err",
    )?;
    Ok(())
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
            && !format!("{url_a:?}").is_empty(),
        "ArchiveUrl valid/ord/eq",
    )?;
    check(
        ArchiveUrl::parse("http://insecure.org/a").is_err(),
        "http rejected",
    )?;
    check(
        ArchiveUrl::parse("https://").is_err(),
        "empty host rejected",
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

    let curl = CurlProcessFetcher::new(&recorded, "/usr/bin/curl", TimeoutMillis::new(1000)?);
    check(!format!("{curl:?}").is_empty(), "CurlProcessFetcher debug")?;
    check(curl.download_bytes(&url_a)? == b"TAR_BYTES", "curl 200 ok")?;
    check(
        curl.download_bytes(&url_a).is_err(),
        "curl 404 non-zero exit",
    )?;
    check(
        curl.download_bytes(&url_a).is_err(),
        "curl propagated runner err",
    )?;

    let stub = StubArchiveFetcher::new();
    check(!format!("{stub:?}").is_empty(), "StubArchiveFetcher debug")?;
    stub.register_archive(url_a.clone(), vec![1_u8, 2_u8, 3_u8]);
    check(
        stub.download_bytes(&url_a)? == vec![1_u8, 2_u8, 3_u8],
        "stub hit",
    )?;
    check(stub.download_bytes(&url_b).is_err(), "stub 404 miss")?;
    Ok(())
}
