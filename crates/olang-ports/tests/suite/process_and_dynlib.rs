// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Subprocess runner, job tree, TTY readline, dynamic library, and Unix syscall coverage tests for `olang-ports`.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use olang_error::{OlangError, OlangResult};
#[cfg(windows)]
use olang_ports::process::merge_essential_host_env;
use olang_ports::process::{
    CommandOutput, CommandSpec, JobHandle, JobObjectApi, OSProcessRunner, ProcessPort,
    RecordedProcessRunner, ScopedJobTree,
};
use olang_types::{
    modes::{ProcessExitCode, TimeoutMillis},
    paths::SandboxDirPath,
};

use super::fs_and_http::{check, clone_val};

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

/// Exercises `TtyReadlinePort` blanket `&mut T` implementation polymorphically.
///
/// # Arguments
/// * `port` - Any [`TtyReadlinePort`] implementation (including `&mut ScriptedTtyDouble`).
///
/// # Returns
/// `(history_len, read_phrase)` pair.
///
/// # Errors
/// Returns [`OlangError`] if reading fails.
fn drive_tty_via_generic<P: olang_ports::tty::TtyReadlinePort>(
    mut port: P,
) -> OlangResult<(usize, olang_ports::tty::PhraseReadOutcome)> {
    port.add_history("cmd1");
    let out = port.read_ocaml_phrase("# ", ".. ")?;
    Ok((port.history().len(), out))
}
/// Reader/writer stream test helper failing on demand for `StdioTtyAdapter` error branch tests.
struct FailingStream {
    /// Fail `write` calls when `true`.
    fail_write: bool,
    /// Fail `flush` calls when `true`.
    fail_flush: bool,
}

impl std::io::Read for FailingStream {
    fn read(&mut self, _buf: &mut [u8]) -> std::io::Result<usize> {
        Err(std::io::Error::other("stdin read failed"))
    }
}

impl std::io::Write for FailingStream {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if self.fail_write {
            Err(std::io::Error::other("stdout write failed"))
        } else {
            Ok(buf.len())
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        if self.fail_flush {
            Err(std::io::Error::other("stdout flush failed"))
        } else {
            Ok(())
        }
    }
}

/// Exercises `StdioTtyAdapter`, `ScriptedTtyDouble`, and multi-line `;;` OCaml phrase scanning.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn tty_readline_adapters_and_phrase_accumulator_cover_all_branches() -> OlangResult<()> {
    use olang_ports::tty::{
        PhraseReadOutcome, ReadlineOutcome, ScriptedTtyDouble, StdioTtyAdapter, TtyReadlinePort,
        contains_unquoted_double_semicolon,
    };

    check(
        contains_unquoted_double_semicolon("let x = 1;;")
            && !contains_unquoted_double_semicolon("(1 * 2); (* a * b *)")
            && !contains_unquoted_double_semicolon(r#"let s = "a\"b;;c" (* (* ;; *) ;; *)"#)
            && contains_unquoted_double_semicolon(r#"let s = "a;;b" (* c *) in s;;"#),
        "contains_unquoted_double_semicolon quotes/escapes/nested comments",
    )?;

    let _stdio = StdioTtyAdapter::stdio();
    let cursor = std::io::Cursor::new(&b"let a = 1\r\n  + 2;;\n#quit\n"[..]);
    let mut adapter = StdioTtyAdapter::from_streams(cursor, Vec::<u8>::new());
    adapter.add_history("  ");
    adapter.add_history("let a = 1;;");
    adapter.add_history("let a = 1;;");
    let p1 = adapter.read_ocaml_phrase("# ", "  ")?;
    let p2 = adapter.read_ocaml_phrase("# ", "  ")?;
    let p3 = adapter.read_ocaml_phrase("# ", "  ")?;
    check(
        !format!("{adapter:?}{p1:?}{:?}", ReadlineOutcome::EndOfInput).is_empty()
            && clone_val(&p1) == PhraseReadOutcome::Phrase(String::from("let a = 1\n  + 2;;"))
            && p2 == PhraseReadOutcome::Phrase(String::from("#quit"))
            && p3 == PhraseReadOutcome::EndOfInput
            && clone_val(&ReadlineOutcome::EndOfInput) != ReadlineOutcome::Line(String::new())
            && adapter.history() == [String::from("let a = 1;;")],
        "StdioTtyAdapter multi-line phrase, directive, EOF, and dedup history",
    )?;
    let (_, out_bytes) = adapter.into_streams();
    check(
        out_bytes == b"#   # # ",
        "rendered primary & continuation prompts",
    )?;

    let mut scripted = ScriptedTtyDouble::from_lines(["let partial = 42"]);
    let (hist_len, eof_partial) = drive_tty_via_generic(&mut scripted)?;
    check(
        hist_len == 1 && eof_partial == PhraseReadOutcome::Phrase(String::from("let partial = 42")),
        "unterminated phrase returned before EOF",
    )?;
    scripted.push_line("step");
    scripted.inject_io_error("disconnected");
    check(
        !format!("{:?}", clone_val(&scripted)).is_empty()
            && scripted.read_line("(odb) ")? == ReadlineOutcome::Line(String::from("step"))
            && scripted.read_ocaml_phrase("# ", "  ").is_err()
            && scripted.observed_prompts().len() == 4,
        "ScriptedTtyDouble push_line, injected error, and observed_prompts",
    )?;

    let mut w_fail = StdioTtyAdapter::from_streams(
        std::io::Cursor::new(&b"ok\n"[..]),
        FailingStream {
            fail_write: true,
            fail_flush: false,
        },
    );
    let mut fl_fail = StdioTtyAdapter::from_streams(
        std::io::Cursor::new(&b"ok\n"[..]),
        FailingStream {
            fail_write: false,
            fail_flush: true,
        },
    );
    let mut r_fail = StdioTtyAdapter::from_streams(
        std::io::BufReader::new(FailingStream {
            fail_write: false,
            fail_flush: false,
        }),
        Vec::<u8>::new(),
    );
    check(
        w_fail.read_line("# ").is_err()
            && fl_fail.read_line("# ").is_err()
            && r_fail.read_line("# ").is_err(),
        "StdioTtyAdapter write/flush/read I/O error branches",
    )
}

/// Exercises `HostDynamicLibraryAdapter` and `HostDynlibOps` across all branches.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn host_dynamic_library_adapter_covers_all_branches() -> OlangResult<()> {
    use olang_ports::dynlib::{
        DynamicLibraryPort, DynlibHandle, DynlibSymbolVisibility, HostDynamicLibraryAdapter,
        HostDynlibOps, LoadedSectionRange, PluginLoadedSections,
    };
    use std::collections::HashSet;

    let h1 = DynlibHandle::new(1);
    let h2 = DynlibHandle::new(2);
    let mut h_set = HashSet::new();
    let _ = h_set.insert(h1);
    let mut vis_set = HashSet::new();
    let _ = vis_set.insert(DynlibSymbolVisibility::LocalPrivate);
    check(
        h1.raw() == 1
            && clone_val(&h1) < h2
            && clone_val(&DynlibSymbolVisibility::LocalPrivate)
                != DynlibSymbolVisibility::GlobalPublic,
        "DynlibHandle & DynlibSymbolVisibility traits",
    )?;

    let ops = clone_val(&HostDynlibOps {
        raw_open: |path, _| {
            let s = path.to_string_lossy();
            if s.contains("null") {
                Ok(olang_types::RawDynlibHandle::new(0))
            } else if s.contains("err") {
                Err(OlangError::dynamic_library_op(path, "open", "dlopen err"))
            } else {
                Ok(olang_types::RawDynlibHandle::new(77))
            }
        },
        raw_symbol: |_, sym| match sym {
            "null_sym" => Ok(0),
            "bad_sym" => Err(OlangError::CliUsage {
                tool: "dlsym",
                message: String::from("dlsym err"),
            }),
            _ => Ok(0x1234),
        },
        raw_sections: |raw| {
            (raw.raw() == 77)
                .then_some(PluginLoadedSections {
                    text: LoadedSectionRange {
                        virtual_addr: 0x1000,
                        byte_len: 128,
                    },
                    stackmaps: None,
                    eh_frame: None,
                })
                .ok_or_else(|| OlangError::dynamic_library_op("<handle>", "sections", "err"))
        },
        raw_close: |raw| {
            (raw.raw() == 77)
                .then_some(())
                .ok_or_else(|| OlangError::dynamic_library_op("<handle>", "close", "err"))
        },
    });
    let host = HostDynamicLibraryAdapter::with_ops(ops);
    check(
        !format!("{ops:?}{host:?}").is_empty()
            && host
                .open_library(Path::new("null.cmxs"), DynlibSymbolVisibility::LocalPrivate)
                .is_err()
            && host
                .open_library(Path::new("err.cmxs"), DynlibSymbolVisibility::GlobalPublic)
                .is_err(),
        "HostDynamicLibraryAdapter open errors",
    )?;
    let opened = host.open_library(Path::new("ok.cmxs"), DynlibSymbolVisibility::GlobalPublic)?;
    check(
        host.lookup_symbol(opened, "init")? == 0x1234
            && host.lookup_symbol(opened, "null_sym").is_err()
            && host.lookup_symbol(opened, "bad_sym").is_err()
            && host.loaded_sections(opened)?.text.byte_len == 128,
        "HostDynamicLibraryAdapter symbol and sections",
    )?;
    host.close_library(opened)?;
    check(
        host.lookup_symbol(opened, "init").is_err()
            && host.loaded_sections(opened).is_err()
            && host.close_library(opened).is_err(),
        "closed handle errors",
    )?;
    let fail_close_host = HostDynamicLibraryAdapter::with_ops(HostDynlibOps {
        raw_open: |_, _| Ok(olang_types::RawDynlibHandle::new(88)),
        ..ops
    });
    let h88 =
        fail_close_host.open_library(Path::new("x.cmxs"), DynlibSymbolVisibility::LocalPrivate)?;
    check(
        fail_close_host.loaded_sections(h88).is_err()
            && fail_close_host.close_library(h88).is_err(),
        "raw_sections and raw_close failure branches",
    )
}

/// Exercises `InMemoryDynlinkDouble` and `VirtualDynlibImage` across all branches.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn in_memory_dynlink_double_covers_all_branches() -> OlangResult<()> {
    use olang_ports::dynlib::{
        DynamicLibraryPort, DynlibSymbolVisibility, InMemoryDynlinkDouble, LoadedSectionRange,
        PluginLoadedSections, VirtualDynlibImage,
    };

    let secs = PluginLoadedSections {
        text: LoadedSectionRange {
            virtual_addr: 0x1000,
            byte_len: 512,
        },
        stackmaps: Some(LoadedSectionRange {
            virtual_addr: 0x2000,
            byte_len: 64,
        }),
        eh_frame: None,
    };
    let dbl = InMemoryDynlinkDouble::new();
    let mut syms = BTreeMap::new();
    let _ = syms.insert(String::from("__olang_plugin_descriptor"), 0x4000);
    let img = clone_val(&VirtualDynlibImage {
        symbols: syms,
        sections: secs,
    });
    dbl.register_plugin("p.cmxs", img);
    check(
        clone_val(&secs) == secs
            && !format!("{dbl:?}{secs:?}{:?}", secs.text).is_empty()
            && dbl
                .open_library(
                    Path::new("missing.cmxs"),
                    DynlibSymbolVisibility::LocalPrivate,
                )
                .is_err(),
        "InMemoryDynlinkDouble missing plugin",
    )?;
    let dh = dbl.open_library(Path::new("p.cmxs"), DynlibSymbolVisibility::LocalPrivate)?;
    check(
        dbl.open_count() == 1
            && dbl.visibility_of(dh) == Some(DynlibSymbolVisibility::LocalPrivate)
            && dbl.lookup_symbol(dh, "__olang_plugin_descriptor")? == 0x4000
            && dbl.lookup_symbol(dh, "missing_sym").is_err()
            && dbl.loaded_sections(dh)? == secs,
        "InMemoryDynlinkDouble active queries",
    )?;
    dbl.close_library(dh)?;
    check(
        dbl.open_count() == 0
            && dbl.visibility_of(dh).is_none()
            && dbl.lookup_symbol(dh, "__olang_plugin_descriptor").is_err()
            && dbl.loaded_sections(dh).is_err()
            && dbl.close_library(dh).is_err(),
        "InMemoryDynlinkDouble closed handle checks",
    )
}

/// Exercises `HostUnixSyscallAdapter` and `SimulatedUnixSyscallDouble` across passwd/group DB and termios.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn os_unix_syscall_port_db_and_termios_cover_all_branches() -> OlangResult<()> {
    use olang_ports::unix_sys::{
        GroupRecord, HostUnixSyscallAdapter, OsDescriptor, OsUnixSyscallPort,
        SimulatedUnixSyscallDouble, TerminalCanonicalPolicy, TerminalEchoPolicy,
        TerminalFlowAction, TerminalFlushQueue, TerminalIoAttributes, TerminalWhenAction,
        UserPasswdRecord,
    };
    use std::collections::HashSet;

    let fd0 = OsDescriptor::new(0);
    let fd99 = OsDescriptor::new(99);
    let mut set = HashSet::new();
    let _ = set.insert(fd0);
    check(fd0.raw() == 0 && clone_val(&fd0) < fd99, "OsDescriptor")?;

    let empty_sim = SimulatedUnixSyscallDouble::new();
    check(empty_sim.getlogin().is_err(), "no login user err")?;

    let host_def = HostUnixSyscallAdapter::default();
    let host = HostUnixSyscallAdapter::from_env_vars(None, None, None);
    check(
        olang_ports::unix_sys::first_present_env_var(&["MISSING_A", "FALLBACK_B"], |k| {
            if k == "FALLBACK_B" {
                Some(String::from("win_user"))
            } else {
                None
            }
        })
        .as_deref()
            == Some("win_user")
            && olang_ports::unix_sys::first_present_env_var(&["NONE_1"], |_| None).is_none()
            && !format!("{host_def:?}{host:?}").is_empty()
            && host.getlogin()? == "olang"
            && host.getpwnam("olang")?.uid == 1000
            && host.getpwuid(1000)?.name == "olang"
            && host.getgrnam("staff")?.gid == 1000
            && host.getgrgid(1000)?.name == "staff"
            && host.getgroups()? == vec![1000]
            && host.getpwnam("missing").is_err()
            && host.getpwuid(9999).is_err()
            && host.getgrnam("missing").is_err()
            && host.getgrgid(9999).is_err(),
        "passwd/group DB queries",
    )?;
    let u = UserPasswdRecord {
        name: String::from("alice"),
        uid: 42,
        gid: 42,
        home_dir: PathBuf::from("/home/alice"),
        shell: PathBuf::from("/bin/zsh"),
    };
    let g = GroupRecord {
        name: String::from("wheel"),
        gid: 0,
        members: vec![String::from("alice")],
    };
    check(
        clone_val(&u) == u && clone_val(&g) == g && !format!("{u:?}{g:?}").is_empty(),
        "UserPasswdRecord & GroupRecord traits",
    )?;

    let mut attrs = host.tcgetattr(fd0)?;
    attrs.echo = TerminalEchoPolicy::Disabled;
    attrs.canonical = TerminalCanonicalPolicy::Raw;
    host.tcsetattr(fd0, TerminalWhenAction::TcsaNow, attrs)?;
    host.tc_control(
        fd0,
        Some(TerminalFlushQueue::TcioFlush),
        Some(TerminalFlowAction::TcoOn),
    )?;
    check(
        clone_val(&attrs) == host.tcgetattr(fd0)?
            && clone_val(&TerminalWhenAction::TcsaDrain) != TerminalWhenAction::TcsaFlush
            && clone_val(&TerminalFlushQueue::TciFlush) != TerminalFlushQueue::TcoFlush
            && clone_val(&TerminalFlowAction::TcoOff) != TerminalFlowAction::TciOff
            && TerminalFlowAction::TciOn != TerminalFlowAction::TcoOn
            && host.tcgetattr(fd99).is_err()
            && host
                .tcsetattr(
                    fd99,
                    TerminalWhenAction::TcsaFlush,
                    TerminalIoAttributes::default(),
                )
                .is_err()
            && host.tc_control(fd99, None, None).is_err(),
        "termios branches",
    )
}

/// Exercises `OsUnixSyscallPort` interval timers, pipes, process spawn/wait, and injected faults.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn os_unix_syscall_port_timers_procs_and_faults_cover_all_branches() -> OlangResult<()> {
    use olang_ports::unix_sys::{
        HostUnixSyscallAdapter, IntervalTimerKind, IntervalTimerStatus, OsDescriptor,
        OsUnixSyscallPort, SpawnedProcessId, SyscallFaultMode,
    };

    let fd0 = OsDescriptor::new(0);
    let host = HostUnixSyscallAdapter::from_env_vars(None, None, None);
    let armed = IntervalTimerStatus {
        interval_micros: 100,
        value_micros: 500,
    };
    let prev = host.setitimer(IntervalTimerKind::Real, armed)?;
    let (r_fd, w_fd) = host.open_pipe()?;
    let pid = host.spawn_process(
        Path::new("/bin/echo"),
        &[String::from("hi")],
        r_fd,
        w_fd,
        w_fd,
    )?;
    check(
        prev == IntervalTimerStatus::default()
            && clone_val(&armed) == host.getitimer(IntervalTimerKind::Real)?
            && clone_val(&IntervalTimerKind::Virtual) < IntervalTimerKind::Prof
            && pid.raw() > 1000
            && clone_val(&pid) == SpawnedProcessId::new(pid.raw())
            && host.wait_process(pid)?.is_success()
            && host.wait_process(pid).is_err(),
        "timers, pipe, spawn, and waitpid",
    )?;

    host.state()
        .set_fault_mode(clone_val(&SyscallFaultMode::FailAll));
    check(
        clone_val(&SyscallFaultMode::Normal) != SyscallFaultMode::FailAll
            && host.getgroups().is_err()
            && host.getitimer(IntervalTimerKind::Real).is_err()
            && host.setitimer(IntervalTimerKind::Real, armed).is_err()
            && host.open_pipe().is_err()
            && host
                .spawn_process(Path::new("bad"), &[], fd0, fd0, fd0)
                .is_err(),
        "injected syscall fault branches",
    )
}

/// Exercises `OsUnixSyscallPort` typed socket options (`int`, `optint`, `float`, `error`) and `sigwait`.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn os_unix_syscall_port_sockopts_and_sigwait_cover_all_branches() -> OlangResult<()> {
    use olang_ports::unix_sys::{
        HostUnixSyscallAdapter, OsDescriptor, OsUnixSyscallPort, SocketFloatOption,
        SocketIntOption, SocketOptIntOption,
    };

    let host = HostUnixSyscallAdapter::from_env_vars(
        Some(String::from("bob")),
        Some(String::from("/tmp")),
        Some(String::from("/bin/sh")),
    );
    let sock = OsDescriptor::new(42);
    let bad_sock = OsDescriptor::new(404);
    host.state().register_socket(sock, Some(111));

    for opt in [
        SocketIntOption::ReuseAddr,
        SocketIntOption::KeepAlive,
        SocketIntOption::Broadcast,
        SocketIntOption::TcpNoDelay,
        SocketIntOption::RecvBufBytes,
        SocketIntOption::SendBufBytes,
    ] {
        check(
            host.getsockopt_int(sock, opt)? == 0 && clone_val(&opt) == opt,
            "default sockopt int",
        )?;
        host.setsockopt_int(sock, opt, 1)?;
        check(host.getsockopt_int(sock, opt)? == 1, "updated sockopt int")?;
    }
    check(
        host.getsockopt_optint(sock, SocketOptIntOption::LingerSeconds)?
            .is_none(),
        "default linger None",
    )?;
    host.setsockopt_optint(sock, clone_val(&SocketOptIntOption::LingerSeconds), Some(5))?;
    host.setsockopt_float(sock, SocketFloatOption::RecvTimeoutMicros, 250_000)?;
    check(
        host.getsockopt_optint(sock, SocketOptIntOption::LingerSeconds)? == Some(5)
            && host.getsockopt_float(sock, SocketFloatOption::RecvTimeoutMicros)? == 250_000
            && host.getsockopt_float(sock, clone_val(&SocketFloatOption::SendTimeoutMicros))? == 0
            && host.getsockopt_error(sock)? == Some(111)
            && host.getsockopt_error(sock)?.is_none()
            && host
                .getsockopt_int(bad_sock, SocketIntOption::ReuseAddr)
                .is_err()
            && host
                .setsockopt_int(bad_sock, SocketIntOption::ReuseAddr, 1)
                .is_err()
            && host
                .getsockopt_optint(bad_sock, SocketOptIntOption::LingerSeconds)
                .is_err()
            && host
                .setsockopt_optint(bad_sock, SocketOptIntOption::LingerSeconds, None)
                .is_err()
            && host
                .getsockopt_float(bad_sock, SocketFloatOption::RecvTimeoutMicros)
                .is_err()
            && host
                .setsockopt_float(bad_sock, SocketFloatOption::RecvTimeoutMicros, 1)
                .is_err()
            && host.getsockopt_error(bad_sock).is_err(),
        "typed sockopts and ENOTSOCK errors",
    )?;

    host.state().enqueue_signal(2);
    host.state().enqueue_signal(15);
    check(
        host.sigwait(&[]).is_err()
            && host.sigwait(&[9]).is_err()
            && host.sigwait(&[15])? == 15
            && host.sigwait(&[2, 15])? == 2,
        "sigwait mask matching and errors",
    )
}
