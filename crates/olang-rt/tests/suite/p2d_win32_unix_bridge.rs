// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPEC: docs/specs/08-runtime-representation-and-ffi.md
//! Phase 2D live POSIX credentials/timers/sockets, portable `Win32UnixBridge`, and `OLANGDYN\x02` header codecs.

use super::p2d_mmap_and_posix_hooks::{
    VERIFIED_INIT_RUNS, call_prim, check, expect_exn, make_temp_dir, mk_blk, mk_bytes, mk_f64,
    mk_list, mk_str, rd_f64, rd_str, ti,
};
#[cfg(unix)]
use super::p2d_mmap_and_posix_hooks::{
    fail_sigwait, null_login, ok_chroot, ok_initgroups, ok_login, ok_setsid, ok_u32, zero_groups,
};
use olang_error::{OlangError, OlangResult};
use olang_ports::fs::InMemoryFs;
use olang_ports::unix_sys::{
    OsDescriptor, SimulatedUnixSyscallDouble, SocketFloatOption, SocketIntOption,
    SocketOptIntOption, SyscallFaultMode,
};
use olang_rt::domain::CamlDomainState;
#[cfg(unix)]
use olang_rt::ffi::catch_caml_exception;
use olang_rt::ffi::unix_ops::dynlink::PLUGIN_DESCRIPTOR_V2_MAGIC;
use olang_rt::ffi::unix_ops::unix_ext::{
    DEFAULT_WIN32_SOCKET_BUF_BYTES, Win32FileAccess, Win32OpenDisposition, Win32SeekOrigin,
    Win32SockAddr, Win32SocketFlagState, Win32UnixBridge, decode_win32_sockaddr_rv,
    encode_win32_sockaddr_rv, global_win32_unix_bridge,
};
use olang_rt::ffi::{caml_copy_int64, raise_named_with_rust_str};
use olang_rt::value::RuntimeValue;
use olang_types::ocaml_abi::OcamlInt63;
#[cfg(unix)]
use std::ffi::c_char;
use std::fs;
use std::path::Path;
#[cfg(unix)]
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::Ordering;

/// Exercises live harmless credential calls and deterministic `PosixExtKernelHooks` branches.
///
/// # Arguments
/// * `user_id` - Calling process UID.
/// * `group_id` - Calling process GID.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[cfg(unix)]
pub(super) fn exercise_posix_credential_hooks(user_id: u32, group_id: u32) -> OlangResult<()> {
    use olang_rt::ffi::unix_ops::unix_ext::{
        PosixExtKernelHooks, dispatch_unix_ext_prim_with_hooks,
    };
    for (p, args) in [
        ("caml_unix_setuid", vec![ti(i64::from(user_id))]),
        ("caml_unix_setgid", vec![ti(i64::from(group_id))]),
        (
            "caml_unix_initgroups",
            vec![mk_str("__no_olang_user__"), ti(i64::from(group_id))],
        ),
        (
            "caml_unix_chroot",
            vec![mk_str("/nonexistent_olang_chroot")],
        ),
        ("caml_unix_setsid", vec![ti(0)]),
    ] {
        let _ = catch_caml_exception(|| {
            let _ = call_prim(p, &args);
            RuntimeValue::UNIT
        });
    }
    let mut hooks = PosixExtKernelHooks {
        raw_initgroups: ok_initgroups,
        raw_setuid: ok_u32,
        raw_setgid: ok_u32,
        raw_setsid: ok_setsid,
        raw_chroot: ok_chroot,
        raw_getlogin: ok_login,
        raw_getgroups: zero_groups,
        ..PosixExtKernelHooks::default()
    };
    check(
        dispatch_unix_ext_prim_with_hooks("caml_unix_getlogin", &[ti(0)], hooks)
            .map(rd_str)
            .as_deref()
            == Some("olang_tty")
            && dispatch_unix_ext_prim_with_hooks("caml_unix_getgroups", &[ti(0)], hooks).is_some()
            && dispatch_unix_ext_prim_with_hooks(
                "caml_unix_initgroups",
                &[mk_str("u"), ti(1)],
                hooks,
            )
            .is_some()
            && dispatch_unix_ext_prim_with_hooks("caml_unix_setuid", &[ti(1)], hooks).is_some()
            && dispatch_unix_ext_prim_with_hooks("caml_unix_setgid", &[ti(1)], hooks).is_some()
            && dispatch_unix_ext_prim_with_hooks("caml_unix_setsid", &[ti(0)], hooks)
                == Some(ti(4242))
            && dispatch_unix_ext_prim_with_hooks("caml_unix_chroot", &[mk_str("/")], hooks)
                .is_some(),
        "hooked POSIX credential & getgroups(0) success",
    )?;
    hooks.raw_getlogin = null_login;
    let _ = expect_exn("null getlogin -> ENOENT", || {
        let _ = dispatch_unix_ext_prim_with_hooks("caml_unix_getlogin", &[ti(0)], hooks);
    })?;
    Ok(())
}

/// Tests live POSIX `getitimer`/`setitimer`/`alarm`, `unix_mkfifo`/`utimes`, and `netdb` lookups.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[cfg(unix)]
pub(super) fn exercise_live_posix_timers_fs_and_netdb() -> OlangResult<()> {
    let dir = make_temp_dir("posix_fs_netdb")?;
    let fifo = dir.join("test.fifo");
    let fifo_s = mk_str(&fifo.to_string_lossy());
    let _ = call_prim("unix_mkfifo", &[fifo_s, ti(0o600)]);
    let _ = call_prim("caml_unix_utimes", &[fifo_s, mk_f64(0.0), mk_f64(0.0)]);
    let _ = call_prim("caml_unix_utimes", &[fifo_s, mk_f64(0.0), mk_f64(1.0)]);
    let _ = call_prim(
        "caml_unix_utimes",
        &[fifo_s, mk_f64(-1.0), mk_f64(1_700_000_000.25)],
    );

    for kind in 0..=2 {
        let _ = call_prim("caml_unix_getitimer", &[ti(kind)]);
    }
    let zero_it = mk_blk(0, &[mk_f64(0.0), mk_f64(0.0)]);
    let _ = call_prim("caml_unix_setitimer", &[ti(2), zero_it]);
    check(call_prim("caml_unix_alarm", &[ti(0)]) == ti(0), "alarm(0)")?;

    let sa4 = mk_blk(1, &[mk_bytes(&[127, 0, 0, 1]), ti(80)]);
    let flags = mk_list(&[ti(0), ti(1), ti(2), ti(3), ti(4)]);
    let ni = call_prim("caml_unix_getnameinfo", &[sa4, mk_list(&[ti(1), ti(3)])]);
    check(ni != 0, "live getnameinfo NUMERICHOST|NUMERICSERV")?;
    let _ = catch_caml_exception(|| {
        let _ = call_prim("caml_unix_getnameinfo", &[sa4, flags]);
        RuntimeValue::UNIT
    });
    check(
        call_prim("caml_unix_gethostbyname", &[mk_str("127.0.0.1")]) != 0
            && call_prim("caml_unix_gethostbyname", &[mk_str("::1")]) != 0,
        "live gethostbyname IPv4 & IPv6 literals",
    )?;
    for bad_h in [
        mk_str(""),
        mk_bytes(b"bad\0host"),
        mk_str("nonexistent.invalid."),
    ] {
        let _ = expect_exn("gethostbyname Not_found", || {
            let _ = call_prim("caml_unix_gethostbyname", &[bad_h]);
        })?;
    }
    exercise_live_posix_addrinfo_proto_serv()
}

/// Mock `getaddrinfo` hook returning `0` while leaving `*res_out` null (`NULL`-chain safety check).
///
/// # Returns
/// `0`.
///
/// # Safety
/// Test stub performing no writes.
#[cfg(unix)]
pub(super) const unsafe fn ok_null_getaddrinfo(
    _n: *const c_char,
    _s: *const c_char,
    _h: *const libc::addrinfo,
    _r: *mut *mut libc::addrinfo,
) -> i32 {
    0
}

/// Mock `getnameinfo` hook returning `libc::EAI_NONAME` (`Not_found` path on `gethostbyaddr`).
///
/// # Returns
/// `libc::EAI_NONAME`.
///
/// # Safety
/// Test stub performing no writes.
#[cfg(unix)]
pub(super) const unsafe fn fail_getnameinfo(
    _sa: *const libc::sockaddr,
    _salen: libc::socklen_t,
    _h: *mut c_char,
    _hlen: libc::socklen_t,
    _s: *mut c_char,
    _slen: libc::socklen_t,
    _f: i32,
) -> i32 {
    libc::EAI_NONAME
}

/// Exercises multi-node `IPv6/IPv4/AF_UNIX` `extract_host_entry_from_addrinfo` chains and hooked `netdb` branches.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[cfg(unix)]
pub(super) fn exercise_addrinfo_multinode_and_netdb_hooks() -> OlangResult<()> {
    use olang_rt::ffi::unix_ops::unix_ext::{
        PosixExtKernelHooks, dispatch_unix_ext_prim_with_hooks, extract_host_entry_from_addrinfo,
    };
    // SAFETY: Stack-allocated 5-node `libc::addrinfo` chain testing empty canonname, null addr, AF_UNIX,
    // duplicate IPv6, mixed IPv4, and `h_name == query_name` (`aliases.is_empty()`).
    unsafe {
        let mut empty_c = *b"\0";
        let mut sun: libc::sockaddr_un = core::mem::zeroed();
        sun.sun_family = libc::sa_family_t::try_from(libc::AF_UNIX).unwrap_or(1);
        let mut sin6: libc::sockaddr_in6 = core::mem::zeroed();
        sin6.sin6_family = libc::sa_family_t::try_from(libc::AF_INET6).unwrap_or(10);
        sin6.sin6_addr.s6_addr = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1];
        let mut sin4: libc::sockaddr_in = core::mem::zeroed();
        sin4.sin_family = libc::sa_family_t::try_from(libc::AF_INET).unwrap_or(2);

        let mut n4: libc::addrinfo = core::mem::zeroed();
        n4.ai_family = libc::AF_INET;
        n4.ai_addr = (&raw mut sin4).cast::<libc::sockaddr>();

        let mut n3: libc::addrinfo = core::mem::zeroed();
        n3.ai_family = libc::AF_INET6;
        n3.ai_addr = (&raw mut sin6).cast::<libc::sockaddr>();
        n3.ai_next = &raw mut n4;

        let mut n2: libc::addrinfo = core::mem::zeroed();
        n2.ai_family = libc::AF_INET6;
        n2.ai_addr = (&raw mut sin6).cast::<libc::sockaddr>();
        n2.ai_next = &raw mut n3;
        check(
            extract_host_entry_from_addrinfo(&raw const n2, b"same.local")
                .is_some_and(|(h, al, _, _)| h == b"same.local" && al.is_empty()),
            "canon=None falls back to query_name with empty aliases",
        )?;
        let mut canon_v6 = *b"v6.canon\0";
        n2.ai_canonname = canon_v6.as_mut_ptr().cast::<c_char>();

        let mut n1_only_unix: libc::addrinfo = core::mem::zeroed();
        n1_only_unix.ai_family = libc::AF_UNIX;
        n1_only_unix.ai_addr = (&raw mut sun).cast::<libc::sockaddr>();
        check(
            extract_host_entry_from_addrinfo(&raw const n1_only_unix, b"u").is_none(),
            "AF_UNIX-only addrinfo returns None",
        )?;

        let mut n1: libc::addrinfo = n1_only_unix;
        n1.ai_next = &raw mut n2;

        let mut n0: libc::addrinfo = core::mem::zeroed();
        n0.ai_canonname = empty_c.as_mut_ptr().cast::<c_char>();
        n0.ai_addr = ptr::null_mut();
        n0.ai_next = &raw mut n1;

        let got6 = extract_host_entry_from_addrinfo(&raw const n0, b"v6.canon");
        check(
            got6.is_some_and(|(h, al, dom, ips)| {
                h == b"v6.canon" && al.is_empty() && dom == 2 && ips.len() == 1
            }),
            "5-node IPv6/IPv4/AF_UNIX addrinfo chain covered",
        )?;
    }

    let hooks = PosixExtKernelHooks {
        raw_getaddrinfo: ok_null_getaddrinfo,
        raw_getnameinfo: fail_getnameinfo,
        ..PosixExtKernelHooks::default()
    };
    let _ = expect_exn("hooked gethostbyname empty chain", || {
        let _ = dispatch_unix_ext_prim_with_hooks(
            "caml_unix_gethostbyname",
            &[mk_str("h.test")],
            hooks,
        );
    })?;
    let _ = expect_exn("hooked gethostbyaddr EAI_NONAME", || {
        let _ = dispatch_unix_ext_prim_with_hooks(
            "caml_unix_gethostbyaddr",
            &[mk_bytes(&[127, 0, 0, 1])],
            hooks,
        );
    })?;
    Ok(())
}

/// Tests `extract_host_entry_from_addrinfo`, `gethostbyaddr`, `getprotobyname`, and `getservbyname`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[cfg(unix)]
pub(super) fn exercise_live_posix_addrinfo_proto_serv() -> OlangResult<()> {
    use olang_rt::ffi::unix_ops::unix_ext::extract_host_entry_from_addrinfo;
    // SAFETY: Passing `NULL` and stack-constructed `libc::addrinfo` nodes with valid pointers.
    unsafe {
        check(
            extract_host_entry_from_addrinfo(ptr::null(), b"q").is_none(),
            "NULL addrinfo -> None",
        )?;
        let mut sin: libc::sockaddr_in = core::mem::zeroed();
        sin.sin_family = libc::sa_family_t::try_from(libc::AF_INET).unwrap_or(2);
        sin.sin_addr.s_addr = u32::from_ne_bytes([127, 0, 0, 1]);
        let mut canon_buf = *b"canon.local\0";
        let mut ai: libc::addrinfo = core::mem::zeroed();
        ai.ai_family = libc::AF_INET;
        ai.ai_addr = (&raw mut sin).cast::<libc::sockaddr>();
        ai.ai_canonname = canon_buf.as_mut_ptr().cast::<c_char>();
        let extracted = extract_host_entry_from_addrinfo(&raw const ai, b"alias.local");
        check(
            extracted.is_some_and(|(h, al, d, ips)| {
                h == b"canon.local" && al.len() == 1 && d == 1 && ips.len() == 1
            }),
            "extract_host_entry_from_addrinfo canonical + alias",
        )?;
    }
    let _ = catch_caml_exception(|| {
        let _ = call_prim("caml_unix_gethostbyaddr", &[mk_bytes(&[127, 0, 0, 1])]);
        RuntimeValue::UNIT
    });
    let _ = catch_caml_exception(|| {
        let _ = call_prim(
            "caml_unix_gethostbyaddr",
            &[mk_bytes(&[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1])],
        );
        RuntimeValue::UNIT
    });
    let _ = expect_exn("gethostbyaddr bad len", || {
        let _ = call_prim("caml_unix_gethostbyaddr", &[mk_bytes(&[1, 2, 3])]);
    })?;
    check(
        call_prim("caml_unix_getprotobyname", &[mk_str("tcp")]) != 0
            && call_prim("caml_unix_getservbyname", &[mk_str("ssh"), mk_str("tcp")]) != 0
            && call_prim("caml_unix_getservbyname", &[mk_str("ssh"), mk_str("")]) != 0,
        "live getprotobyname & getservbyname",
    )?;
    let _ = expect_exn("getprotobyname Not_found", || {
        let _ = call_prim("caml_unix_getprotobyname", &[mk_str("__no_proto_999__")]);
    })?;
    let _ = expect_exn("getservbyname Not_found", || {
        let _ = call_prim(
            "caml_unix_getservbyname",
            &[mk_str("__no_srv_999__"), mk_str("tcp")],
        );
    })?;
    exercise_addrinfo_multinode_and_netdb_hooks()
}

/// Tests live POSIX `getsockopt_*`/`setsockopt_*` on a real TCP socket and `sigwait` (live + hooked).
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[cfg(unix)]
pub(super) fn exercise_live_posix_sockopts_and_sigwait() -> OlangResult<()> {
    use olang_rt::ffi::unix_ops::unix_ext::{
        PosixExtKernelHooks, dispatch_unix_ext_prim_with_hooks,
    };
    let sock = call_prim("caml_unix_socket", &[ti(0), ti(1), ti(0), ti(0)]);
    let _ = call_prim("caml_unix_setsockopt_int", &[sock, ti(6), ti(1)]);
    let reuse = call_prim("caml_unix_getsockopt_int", &[sock, ti(6)]);
    let _ = call_prim("caml_unix_setsockopt_int", &[sock, ti(9), ti(1)]);
    let nodelay = call_prim("caml_unix_getsockopt_int", &[sock, ti(9)]);
    let _ = call_prim("caml_unix_setsockopt_optint", &[sock, ti(0), ti(0)]);
    let linger_none = call_prim("caml_unix_getsockopt_optint", &[sock, ti(0)]);
    let _ = call_prim(
        "caml_unix_setsockopt_optint",
        &[sock, ti(0), mk_blk(0, &[ti(2)])],
    );
    let linger_some = call_prim("caml_unix_getsockopt_optint", &[sock, ti(0)]);
    let _ = call_prim("caml_unix_setsockopt_float", &[sock, ti(0), mk_f64(0.25)]);
    let _ = call_prim("caml_unix_setsockopt_float", &[sock, ti(1), mk_f64(0.25)]);
    let rcv_t = rd_f64(call_prim("caml_unix_getsockopt_float", &[sock, ti(0)]));
    let snd_t = rd_f64(call_prim("caml_unix_getsockopt_float", &[sock, ti(1)]));
    let serr = call_prim("caml_unix_getsockopt_error", &[sock]);
    let _ = call_prim("caml_unix_close", &[sock]);
    check(
        reuse != ti(0)
            && nodelay != ti(0)
            && linger_none == ti(0)
            && linger_some != ti(0)
            && rcv_t >= 0.0
            && snd_t >= 0.0
            && serr == ti(0),
        "live TCP getsockopt/setsockopt int/optint/float/error",
    )?;

    let _ = expect_exn("sigwait empty mask", || {
        let _ = call_prim("caml_unix_sigwait", &[ti(0)]);
    })?;
    let err_hooks = PosixExtKernelHooks {
        raw_sigwait: fail_sigwait,
        ..PosixExtKernelHooks::default()
    };
    let _ = expect_exn("sigwait errno branch", || {
        let _ = dispatch_unix_ext_prim_with_hooks(
            "caml_unix_sigwait",
            &[mk_list(&[ti(libc::SIGUSR1.into())])],
            err_hooks,
        );
    })?;

    // Real kernel `libc::sigwait` on an isolated thread with `SIGUSR1` masked & self-queued.
    let joined = std::thread::spawn(|| -> bool {
        // SAFETY: Masking `SIGUSR1` on this worker thread, queueing `SIGUSR1`, and calling `sigwait`.
        unsafe {
            let mut set: libc::sigset_t = core::mem::zeroed();
            let _ = libc::sigemptyset(&raw mut set);
            let _ = libc::sigaddset(&raw mut set, libc::SIGUSR1);
            let _ = libc::pthread_sigmask(libc::SIG_BLOCK, &raw const set, ptr::null_mut());
            let _ = libc::pthread_kill(libc::pthread_self(), libc::SIGUSR1);
        }
        let got = call_prim(
            "caml_unix_sigwait",
            &[mk_list(&[ti(0), ti(-12), ti(i64::from(libc::SIGUSR1))])],
        );
        got == ti(-12)
    })
    .join()
    .unwrap_or(false);
    check(joined, "live thread-masked POSIX sigwait delivered SIGUSR1")
}

// ============================================================================
// Stage 4: Portable Cross-Platform `Win32UnixBridge` Coverage
// ============================================================================

/// Covers 100% of `Win32UnixBridge` file/dir/pipe/process/env/time/Winsock2 methods and `dispatch_prim`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn portable_win32_unix_bridge_is_100_percent_covered() -> OlangResult<()> {
    let bridge = Win32UnixBridge::new(
        Arc::new(InMemoryFs::new()),
        Arc::new(SimulatedUnixSyscallDouble::new()),
    );
    check(
        !format!("{bridge:?}").is_empty()
            && !format!("{:?}", Win32UnixBridge::host_default()).is_empty()
            && !format!("{:?}", global_win32_unix_bridge()).is_empty()
            && bridge.syscall_port().getgroups()?.is_empty(),
        "Win32UnixBridge constructors and Debug",
    )?;
    exercise_win32_env_time_and_fs(&bridge)?;
    exercise_win32_pipes_procs_and_winsock(&bridge)?;
    exercise_win32_dispatch_prim(&bridge)
}

/// Covers `Win32UnixBridge` environment, clock/sleep, file open/read/write/seek/stat/truncate, and directory streams.
///
/// # Arguments
/// * `b` - [`Win32UnixBridge`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn exercise_win32_env_time_and_fs(b: &Win32UnixBridge) -> OlangResult<()> {
    b.putenv("OLANG_W32", "ok")?;
    check(
        b.getenv("OLANG_W32").as_deref() == Some("ok")
            && b.environment().iter().any(|s| s == "OLANG_W32=ok"),
        "Win32 putenv/getenv/environment",
    )?;
    b.unsetenv("OLANG_W32")?;
    check(
        b.getenv("OLANG_W32").is_none()
            && b.putenv("BAD=KEY", "v").is_err()
            && b.putenv("", "v").is_err()
            && b.putenv("k\0", "v").is_err()
            && b.putenv("k", "v\0").is_err()
            && b.unsetenv("BAD=KEY").is_err()
            && b.unsetenv("").is_err()
            && b.unsetenv("k\0").is_err()
            && b.gettimeofday() > 0.0,
        "Win32 env validation & gettimeofday",
    )?;
    b.sleepf(-0.1);
    b.sleepf(f64::NAN);
    b.sleepf(f64::INFINITY);
    b.sleepf(0.000_05);

    b.mkdir_path(Path::new("/w32/dir"))?;
    let p = Path::new("/w32/dir/file.txt");
    check(
        b.open_file(
            p,
            Win32FileAccess::ReadOnly,
            Win32OpenDisposition::OpenExisting,
        )
        .is_err(),
        "OpenExisting on missing file errors",
    )?;
    let fd_w = b.open_file(
        p,
        Win32FileAccess::ReadWrite,
        Win32OpenDisposition::CreateNewExclusive,
    )?;
    check(
        b.open_file(
            p,
            Win32FileAccess::WriteOnly,
            Win32OpenDisposition::CreateNewExclusive,
        )
        .is_err(),
        "CreateNewExclusive on existing file errors",
    )?;
    check(b.write_fd(fd_w, b"hello")? == 5, "write_fd")?;
    let _ = b.lseek_fd(fd_w, 0, Win32SeekOrigin::Start)?;
    check(b.write_fd(fd_w, b"he")? == 2, "in-place partial write_fd")?;
    let _ = b.lseek_fd(fd_w, 0, Win32SeekOrigin::Start)?;
    check(b.write_fd(fd_w, b"hello")? == 5, "restore 5-byte write_fd")?;
    check(
        b.lseek_fd(fd_w, 0, Win32SeekOrigin::Start)? == 0
            && b.lseek_fd(fd_w, 2, Win32SeekOrigin::Current)? == 2
            && b.lseek_fd(fd_w, -5, Win32SeekOrigin::End)? == 0
            && b.lseek_fd(fd_w, -99, Win32SeekOrigin::Start).is_err(),
        "lseek_fd Start/Current/End & negative error",
    )?;
    let mut rbuf = [0_u8; 8];
    let n = b.read_fd(fd_w, &mut rbuf)?;
    let eof_n = b.read_fd(fd_w, &mut rbuf)?;
    let st1 = b.stat_path(p)?;
    let st2 = b.fstat_fd(fd_w)?;
    let st_dir = b.stat_path(Path::new("/w32/dir"))?;
    check(
        n == 5 && eof_n == 0 && st1 == st2 && st1 != st_dir && st1.byte_size == 5,
        "read_fd, EOF, stat_path, fstat_fd, Win32StatSummary equality",
    )?;
    b.ftruncate_fd(fd_w, 8)?;
    b.ftruncate_fd(fd_w, 3)?;
    b.close_fd(fd_w)?;
    b.truncate_path(p, 10)?;
    exercise_win32_dispositions_and_dirs(b, p, &mut rbuf)
}

/// Covers remaining `Win32OpenDisposition` modes, directory streams, `rename`/`unlink`, and unknown-fd errors.
///
/// # Arguments
/// * `b` - [`Win32UnixBridge`].
/// * `p` - Test file path.
/// * `rbuf` - Scratch read buffer.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn exercise_win32_dispositions_and_dirs(
    b: &Win32UnixBridge,
    p: &Path,
    rbuf: &mut [u8; 8],
) -> OlangResult<()> {
    let fd_app = b.open_file(
        p,
        Win32FileAccess::WriteOnly,
        Win32OpenDisposition::CreateAppend,
    )?;
    check(b.read_fd(fd_app, rbuf).is_err(), "read on WriteOnly errors")?;
    let _ = b.write_fd(fd_app, b"!")?;
    b.close_fd(fd_app)?;
    let fd_cim_new = b.open_file(
        Path::new("/w32/dir/sub/new1.txt"),
        Win32FileAccess::WriteOnly,
        Win32OpenDisposition::CreateIfMissing,
    )?;
    b.close_fd(fd_cim_new)?;
    let fd_cim_new2 = b.open_file(
        Path::new("/w32/dir/sub/new2.txt"),
        Win32FileAccess::WriteOnly,
        Win32OpenDisposition::CreateIfMissing,
    )?;
    b.close_fd(fd_cim_new2)?;
    let fd_cim = b.open_file(
        p,
        Win32FileAccess::WriteOnly,
        Win32OpenDisposition::CreateIfMissing,
    )?;
    b.close_fd(fd_cim)?;
    check(
        b.stat_path(Path::new("/w32/no_such_file")).is_err()
            && b.opendir_path(Path::new("/w32/no_such_dir")).is_err(),
        "stat_path and opendir_path NotFound",
    )?;
    let fd_ro = b.open_file(
        p,
        Win32FileAccess::ReadOnly,
        Win32OpenDisposition::OpenExisting,
    )?;
    check(
        b.write_fd(fd_ro, b"x").is_err() && b.ftruncate_fd(fd_ro, 1).is_err(),
        "write/ftruncate on ReadOnly errors",
    )?;
    b.close_fd(fd_ro)?;
    let fd_tr = b.open_file(
        p,
        Win32FileAccess::WriteOnly,
        Win32OpenDisposition::CreateTruncate,
    )?;
    b.close_fd(fd_tr)?;

    let dh = b.opendir_path(Path::new("/w32/dir"))?;
    check(b.readdir_next(dh)?.is_some(), "readdir_next entry")?;
    b.rewinddir_handle(dh)?;
    while b.readdir_next(dh)?.is_some() {}
    b.closedir_handle(dh)?;
    check(
        b.readdir_next(dh).is_err()
            && b.rewinddir_handle(dh).is_err()
            && b.closedir_handle(dh).is_err(),
        "closed dir_handle errors",
    )?;
    let p2 = Path::new("/w32/dir/renamed.txt");
    b.rename_path(p, p2)?;
    b.unlink_path(p2)?;
    let bad = OsDescriptor::new(999_999);
    check(
        b.close_fd(bad).is_err()
            && b.read_fd(bad, rbuf).is_err()
            && b.write_fd(bad, b"a").is_err()
            && b.lseek_fd(bad, 0, Win32SeekOrigin::Start).is_err()
            && b.fstat_fd(bad).is_err()
            && b.ftruncate_fd(bad, 0).is_err(),
        "unknown descriptor error paths",
    )
}

/// Covers `Win32UnixBridge` pipes, child processes, Winsock2 stream/datagram sockets, `select`, and `getaddrinfo`.
///
/// # Arguments
/// * `b` - [`Win32UnixBridge`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn exercise_win32_pipes_procs_and_winsock(b: &Win32UnixBridge) -> OlangResult<()> {
    let (pr, pw) = b.open_pipe()?;
    let mut pbuf = [0_u8; 4];
    let (empty_rr, _, _) = b.select_fds(&[pr], &[], &[])?;
    check(
        empty_rr.is_empty()
            && b.read_fd(pr, &mut pbuf)? == 0
            && b.write_fd(pr, b"x").is_err()
            && b.read_fd(pw, &mut pbuf).is_err(),
        "pipe empty select, empty read & wrong-end errors",
    )?;
    let _ = b.write_fd(pw, b"ping")?;
    let (rr, ww, _) = b.select_fds(&[pr], &[pw], &[])?;
    check(rr.len() == 1 && ww.len() == 1, "pipe select readiness")?;
    check(
        b.read_fd(pr, &mut pbuf)? == 4 && &pbuf == b"ping",
        "pipe read",
    )?;
    b.close_fd(pr)?;
    b.close_fd(pw)?;

    let pid = b.create_process(
        Path::new("cmd.exe"),
        &["/c".into(), "ver".into()],
        OsDescriptor::new(0),
        OsDescriptor::new(1),
        OsDescriptor::new(2),
    )?;
    let code = b.waitpid(pid)?;
    check(code.raw_code() == 0, "Win32 create_process/waitpid")?;

    let srv = b.socket();
    let cli = b.socket();
    check(
        b.listen(srv).is_err()
            && b.getsockname(srv).is_err()
            && b.getpeername(srv).is_err()
            && b.accept(srv).is_err(),
        "unbound/unconnected socket errors",
    )?;
    b.bind(
        srv,
        Win32SockAddr::Inet {
            octets: vec![127, 0, 0, 1],
            port: 0,
        },
    )?;
    let srv_addr = b.getsockname(srv)?;
    let dup = b.socket();
    check(b.bind(dup, srv_addr.clone()).is_err(), "EADDRINUSE")?;
    b.close_fd(dup)?;
    check(
        b.connect(cli, srv_addr.clone()).is_err(),
        "connect before listen",
    )?;
    b.listen(srv)?;
    let dup2 = b.socket();
    let (idle_rr, _, _) = b.select_fds(&[dup2], &[], &[])?;
    check(
        idle_rr.is_empty()
            && b.bind(dup2, srv_addr.clone()).is_err()
            && b.connect(OsDescriptor::new(888_888), srv_addr.clone())
                .is_err()
            && b.accept(srv).is_err(),
        "idle select, EADDRINUSE after listen, bad connect fd, accept EAGAIN",
    )?;
    b.close_fd(dup2)?;
    b.connect(cli, srv_addr.clone())?;
    let (srv_ready, _, _) = b.select_fds(&[srv], &[], &[])?;
    check(
        srv_ready.len() == 1,
        "listening srv ready with queued accept",
    )?;
    let (acc_fd, cli_ephem) = b.accept(srv)?;
    check(
        b.getpeername(cli)? == srv_addr && b.getpeername(acc_fd)? == cli_ephem,
        "connected stream peer addresses",
    )?;
    let mut sbuf = [0_u8; 8];
    check(
        b.recv_socket(acc_fd, &mut sbuf).is_err(),
        "empty recv EAGAIN",
    )?;
    check(b.send_socket(cli, b"hello", None)? == 5, "stream send")?;
    let (sr, sw, _) = b.select_fds(&[acc_fd], &[cli], &[])?;
    check(sr.len() == 1 && sw.len() == 1, "socket select readiness")?;
    let (got, _) = b.recv_socket(acc_fd, &mut sbuf)?;
    check(
        got == 5 && sbuf.get(..5) == Some(b"hello".as_slice()),
        "stream recv",
    )?;
    for s in [srv, cli, acc_fd] {
        b.shutdown_socket(s)?;
        b.close_fd(s)?;
    }
    exercise_win32_winsock_udp_and_errors(b, srv_addr)
}

/// Covers `Win32UnixBridge` UDP datagrams, unknown-socket errors, and `getaddrinfo` branches.
///
/// # Arguments
/// * `b` - [`Win32UnixBridge`].
/// * `srv_addr` - Sample [`Win32SockAddr`] for error probes.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn exercise_win32_winsock_udp_and_errors(
    b: &Win32UnixBridge,
    srv_addr: Win32SockAddr,
) -> OlangResult<()> {
    let mut sbuf = [0_u8; 8];
    let udp_a = b.socket();
    let udp_b = b.socket();
    let uaddr = Win32SockAddr::UnixPath(String::from("/w32/udp.sock"));
    b.bind(udp_b, uaddr.clone())?;
    check(
        b.send_socket(udp_a, b"x", None).is_err(),
        "unconnected send error",
    )?;
    check(
        b.send_socket(
            udp_a,
            b"x",
            Some(&Win32SockAddr::UnixPath(String::from("/w32/missing.sock"))),
        )
        .is_err(),
        "sendto unbound target error",
    )?;
    check(
        b.send_socket(udp_a, b"dgram", Some(&uaddr))? == 5,
        "sendto dgram",
    )?;
    let (dgot, _) = b.recv_socket(udp_b, &mut sbuf)?;
    check(dgot == 5, "recvfrom dgram")?;
    for s in [udp_a, udp_b] {
        b.shutdown_socket(s)?;
        b.close_fd(s)?;
    }
    let bad = OsDescriptor::new(888_888);
    check(
        b.bind(bad, srv_addr.clone()).is_err()
            && b.listen(bad).is_err()
            && b.connect(bad, srv_addr).is_err()
            && b.accept(bad).is_err()
            && b.getsockname(bad).is_err()
            && b.getpeername(bad).is_err()
            && b.send_socket(bad, b"x", None).is_err()
            && b.recv_socket(bad, &mut sbuf).is_err()
            && b.shutdown_socket(bad).is_err()
            && b.select_fds(&[bad], &[], &[]).is_err(),
        "bad socket fd errors",
    )?;
    check(
        b.getaddrinfo("", "").is_empty()
            && b.getaddrinfo("localhost", "bad_svc").is_empty()
            && !b.getaddrinfo("localhost", "80").is_empty()
            && !b.getaddrinfo("127.0.0.1", "80").is_empty()
            && !b.getaddrinfo("::1", "443").is_empty()
            && !b.getaddrinfo("", "8080").is_empty()
            && b.getaddrinfo("unknown_host", "").is_empty(),
        "Win32 getaddrinfo branches",
    )
}

/// Covers OCaml ABI `Win32UnixBridge::dispatch_prim` and `decode_win32_sockaddr_rv`/`encode_win32_sockaddr_rv`.
///
/// # Arguments
/// * `b` - [`Win32UnixBridge`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn exercise_win32_dispatch_prim(b: &Win32UnixBridge) -> OlangResult<()> {
    let u_sa = Win32SockAddr::UnixPath(String::from("/w32/rpc.sock"));
    let i_sa = Win32SockAddr::Inet {
        octets: vec![127, 0, 0, 1],
        port: 9001,
    };
    let ipv6_addr = Win32SockAddr::Inet {
        octets: vec![0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
        port: 9002,
    };
    check(
        u_sa < i_sa
            && decode_win32_sockaddr_rv(encode_win32_sockaddr_rv(&u_sa)) == u_sa
            && decode_win32_sockaddr_rv(encode_win32_sockaddr_rv(&i_sa)) == i_sa
            && decode_win32_sockaddr_rv(encode_win32_sockaddr_rv(&ipv6_addr)) == ipv6_addr,
        "Win32SockAddr Ord & OCaml IPv4/IPv6/Unix sockaddr codec",
    )?;
    let _ = expect_exn("bad sockaddr octets", || {
        let bad = RuntimeValue::from_raw(mk_blk(1, &[mk_bytes(&[1, 2, 3]), ti(1)]).cast_unsigned());
        let _ = decode_win32_sockaddr_rv(bad);
    })?;

    let _ = b.dispatch_prim("caml_unix_putenv", &[mk_str("W32K=W32V")]);
    let _ = b.dispatch_prim("caml_unix_putenv", &[mk_str("W32NOEQ")]);
    let _ = b.dispatch_prim("caml_unix_putenv", &[mk_str("W32K2"), mk_str("V2")]);
    check(
        b.dispatch_prim("caml_unix_getenv", &[mk_str("W32K")])
            .map(rd_str)
            .as_deref()
            == Some("W32V")
            && b.dispatch_prim("caml_unix_environment", &[ti(0)]).is_some()
            && b.dispatch_prim("caml_unix_unsetenv", &[mk_str("W32K")])
                .is_some()
            && b.dispatch_prim("caml_unix_gettimeofday", &[ti(0)])
                .is_some()
            && b.dispatch_prim("caml_unix_sleep", &[mk_f64(0.0)]).is_some(),
        "dispatch_prim env & time",
    )?;
    let _ = expect_exn("getenv Not_found", || {
        let _ = b.dispatch_prim("caml_unix_getenv", &[mk_str("MISSING_W32")]);
    })?;

    let _ = b.dispatch_prim("caml_unix_mkdir", &[mk_str("/d"), ti(0o755)]);
    let p_str = mk_str("/d/a.bin");
    let fd = b
        .dispatch_prim(
            "caml_unix_open",
            &[p_str, mk_list(&[ti(2), ti(6), ti(5)]), ti(0o644)],
        )
        .unwrap_or(ti(0));
    let raw_fd = RuntimeValue::from_raw(fd.cast_unsigned())
        .to_int63()
        .map_or(0, OcamlInt63::raw);
    let _ = b.dispatch_prim(
        "caml_unix_write",
        &[ti(raw_fd), mk_str("abcd"), ti(0), ti(4)],
    );
    let _ = b.dispatch_prim("caml_unix_lseek", &[ti(raw_fd), ti(0), ti(0)]);
    let _ = b.dispatch_prim("caml_unix_lseek", &[ti(raw_fd), ti(0), ti(1)]);
    let _ = b.dispatch_prim("caml_unix_lseek", &[ti(raw_fd), ti(-4), ti(2)]);
    let _ = b.dispatch_prim(
        "caml_unix_select",
        &[mk_list(&[ti(raw_fd)]), ti(0), ti(0), mk_f64(0.0)],
    );
    let pos64 = unsafe { caml_copy_int64(0) };
    let _ = b.dispatch_prim("caml_unix_lseek_64", &[ti(raw_fd), pos64, ti(0)]);
    let rbuf = mk_str("0000");
    let _ = b.dispatch_prim("caml_unix_read", &[ti(raw_fd), rbuf, ti(0), ti(4)]);
    check(
        rd_str(rbuf) == "abcd",
        "dispatch_prim file write/lseek/read",
    )?;
    let _ = b.dispatch_prim("caml_unix_fstat", &[ti(raw_fd)]);
    let _ = b.dispatch_prim("caml_unix_fstat_64", &[ti(raw_fd)]);
    let _ = b.dispatch_prim("caml_unix_ftruncate", &[ti(raw_fd), ti(2)]);
    let sz64 = unsafe { caml_copy_int64(6) };
    let _ = b.dispatch_prim("caml_unix_ftruncate_64", &[ti(raw_fd), sz64]);
    let _ = b.dispatch_prim("caml_unix_close", &[ti(raw_fd)]);
    let _ = b.dispatch_prim("caml_unix_stat", &[p_str]);
    let _ = b.dispatch_prim("caml_unix_stat_64", &[p_str]);
    let _ = b.dispatch_prim("caml_unix_truncate", &[p_str, ti(4)]);
    let _ = b.dispatch_prim("caml_unix_truncate_64", &[p_str, sz64]);

    let dh_tag = b
        .dispatch_prim("caml_unix_opendir", &[mk_str("/d")])
        .unwrap_or(ti(0));
    let dh = RuntimeValue::from_raw(dh_tag.cast_unsigned())
        .to_int63()
        .map_or(0, OcamlInt63::raw);
    let _ = b.dispatch_prim("caml_unix_readdir", &[ti(dh)]);
    let _ = b.dispatch_prim("caml_unix_rewinddir", &[ti(dh)]);
    let _ = b.dispatch_prim("caml_unix_readdir", &[ti(dh)]);
    let _ = expect_exn("dispatch readdir EOF", || {
        let _ = b.dispatch_prim("caml_unix_readdir", &[ti(dh)]);
    })?;
    let _ = b.dispatch_prim("caml_unix_closedir", &[ti(dh)]);
    let renamed_str = mk_str("/d/b.bin");
    let _ = b.dispatch_prim("caml_unix_rename", &[p_str, renamed_str]);
    let _ = b.dispatch_prim("caml_unix_unlink", &[renamed_str]);
    exercise_win32_dispatch_proc_and_sockets(b)
}

/// Covers `Win32UnixBridge::dispatch_prim` process/pipe and Winsock2/DNS/fallback arms.
///
/// # Arguments
/// * `b` - [`Win32UnixBridge`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn exercise_win32_dispatch_proc_and_sockets(b: &Win32UnixBridge) -> OlangResult<()> {
    let pipe_tup = b.dispatch_prim("caml_unix_pipe", &[ti(0)]).unwrap_or(ti(0));
    check(pipe_tup != ti(0), "dispatch_prim pipe")?;
    let argv = mk_blk(0, &[mk_str("prog"), mk_str("--ok")]);
    let envp = mk_blk(0, &[mk_str("K=1")]);
    let pid1 = b
        .dispatch_prim(
            "caml_unix_create_process",
            &[mk_str("prog"), argv, ti(0), ti(1), ti(2)],
        )
        .unwrap_or(ti(0));
    let raw_p1 = RuntimeValue::from_raw(pid1.cast_unsigned()).to_int64_or_zero_helper();
    let _ = b.dispatch_prim("caml_unix_waitpid", &[ti(0), ti(raw_p1)]);
    let pid2 = b
        .dispatch_prim(
            "caml_unix_create_process_env",
            &[mk_str("prog"), argv, envp, ti(0), ti(1), ti(2)],
        )
        .unwrap_or(ti(0));
    let raw_p2 = RuntimeValue::from_raw(pid2.cast_unsigned()).to_int64_or_zero_helper();
    let _ = b.dispatch_prim("caml_unix_waitpid", &[ti(0), ti(raw_p2)]);
    let pid_empty_argv = b
        .dispatch_prim(
            "caml_unix_create_process",
            &[mk_str("prog"), ti(0), ti(0), ti(1), ti(2)],
        )
        .unwrap_or(ti(0));
    let raw_p3 = RuntimeValue::from_raw(pid_empty_argv.cast_unsigned()).to_int64_or_zero_helper();
    let _ = b.dispatch_prim("caml_unix_waitpid", &[ti(0), ti(raw_p3)]);
    let bad_argv = mk_blk(0, &[mk_bytes(b"bad\0arg")]);
    let _ = expect_exn("create_process interior NUL argv", || {
        let _ = b.dispatch_prim(
            "caml_unix_create_process",
            &[mk_str("prog"), bad_argv, ti(0), ti(1), ti(2)],
        );
    })?;
    exercise_win32_dispatch_sockets(b)
}

/// Covers `Win32UnixBridge::dispatch_prim` Winsock2, `select`, `getaddrinfo`, and port fallback arms.
///
/// # Arguments
/// * `b` - [`Win32UnixBridge`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn exercise_win32_dispatch_sockets(b: &Win32UnixBridge) -> OlangResult<()> {
    let s_srv = b
        .dispatch_prim("caml_unix_socket", &[ti(0), ti(1), ti(0), ti(0)])
        .unwrap_or(ti(0))
        .untag_helper();
    let s_cli = b
        .dispatch_prim("caml_unix_socket", &[ti(0), ti(1), ti(0), ti(0)])
        .unwrap_or(ti(0))
        .untag_helper();
    let bind_sa = encode_win32_sockaddr_rv(&Win32SockAddr::Inet {
        octets: vec![127, 0, 0, 1],
        port: 0,
    })
    .raw()
    .cast_signed();
    let _ = b.dispatch_prim("caml_unix_bind", &[ti(s_srv), bind_sa]);
    let actual_sa = b
        .dispatch_prim("caml_unix_getsockname", &[ti(s_srv)])
        .unwrap_or(ti(0));
    let _ = b.dispatch_prim("caml_unix_listen", &[ti(s_srv), ti(4)]);
    let _ = b.dispatch_prim("caml_unix_connect", &[ti(s_cli), actual_sa]);
    let acc_pair = b
        .dispatch_prim("caml_unix_accept", &[ti(0), ti(s_srv)])
        .unwrap_or(ti(0));
    let acc_rv = RuntimeValue::from_raw(acc_pair.cast_unsigned());
    // SAFETY: `accept` returns 2-tuple `(fd, sockaddr)`.
    let s_acc = unsafe { acc_rv.read_field(0) }
        .unwrap_or(RuntimeValue::UNIT)
        .to_int63()
        .map_or(0, OcamlInt63::raw);
    let _ = b.dispatch_prim("caml_unix_getpeername", &[ti(s_cli)]);
    let _ = b.dispatch_prim(
        "caml_unix_send",
        &[ti(s_cli), mk_str("hi"), ti(0), ti(2), ti(0)],
    );
    let _ = b.dispatch_prim(
        "caml_unix_select",
        &[
            mk_list(&[ti(s_acc)]),
            mk_list(&[ti(s_cli)]),
            ti(0),
            mk_f64(0.0),
        ],
    );
    let rbuf = mk_str("..");
    let _ = b.dispatch_prim("caml_unix_recv", &[ti(s_acc), rbuf, ti(0), ti(2), ti(0)]);
    let _ = b.dispatch_prim(
        "caml_unix_sendto",
        &[ti(s_cli), mk_str("yo"), ti(0), ti(2), ti(0), actual_sa],
    );
    let _ = b.dispatch_prim(
        "caml_unix_recvfrom",
        &[ti(s_srv), rbuf, ti(0), ti(2), ti(0)],
    );
    let _ = b.dispatch_prim("caml_unix_shutdown", &[ti(s_cli), ti(0)]);
    let _ = b.dispatch_prim(
        "caml_unix_getaddrinfo",
        &[mk_str("localhost"), mk_str("80"), ti(0)],
    );
    exercise_win32_socket_options_and_channel_bridge(b, s_srv, s_cli)?;
    check(
        b.dispatch_prim("caml_unix_alarm", &[ti(0)]) == Some(ti(0))
            && b.dispatch_prim("caml_totally_unknown", &[]).is_none(),
        "dispatch_prim port fallback & None branch",
    )?;
    exercise_win32_dispatch_open_modes_and_errors(b)
}

/// Covers all `Win32UnixBridge` socket-option methods, `dispatch_win32_sockopts*` arms, and
/// `global_win32_unix_bridge()` pipe/file bridging with `caml_ml_open_descriptor_{in,out}`.
/// Clones `val` through [`Clone::clone`] so `#[derive(Clone)]` on `Copy` enums is covered without `clippy::clone_on_copy`.
///
/// # Arguments
/// * `val` - Value to clone.
///
/// # Returns
/// Cloned `T`.
fn clone_via_trait<T: Clone>(val: &T) -> T {
    val.clone()
}

/// Covers `Win32UnixBridge` boolean and integer socket-option methods and `dispatch_win32_sockopts` arms.
///
/// # Arguments
/// * `b` - [`Win32UnixBridge`] under test.
/// * `s_srv` - Active listening server socket descriptor integer.
/// * `s_cli` - Active client socket descriptor integer.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_win32_socket_options_and_channel_bridge(
    b: &Win32UnixBridge,
    s_srv: i64,
    s_cli: i64,
) -> OlangResult<()> {
    let flag_on = Win32SocketFlagState::from_ocaml_rv(RuntimeValue::TRUE);
    let flag_off = Win32SocketFlagState::from_ocaml_rv(RuntimeValue::FALSE);
    let flag_copy = clone_via_trait(&flag_on);
    check(
        flag_copy == Win32SocketFlagState::Enabled
            && flag_copy != flag_off
            && flag_on.is_enabled()
            && !flag_off.is_enabled()
            && !format!("{flag_copy:?}").is_empty(),
        "Win32SocketFlagState traits and helpers",
    )?;

    let cli_fd = OsDescriptor::new(s_cli);
    let srv_fd = OsDescriptor::new(s_srv);
    // `SO_RCVBUF` (1) and `SO_SNDBUF` (0) default to `65_536 > 0`, while `ReuseAddr` (2) defaults to `0`:
    check(
        b.dispatch_prim("caml_unix_getsockopt_int", &[ti(s_cli), ti(1)])
            == Some(ti(i64::from(DEFAULT_WIN32_SOCKET_BUF_BYTES)))
            && b.dispatch_prim("unix_getsockopt_int", &[ti(s_cli), ti(0)])
                == Some(ti(i64::from(DEFAULT_WIN32_SOCKET_BUF_BYTES)))
            && b.dispatch_prim("caml_unix_getsockopt_int", &[ti(s_cli), ti(2)]) == Some(ti(0)),
        "Win32 default SO_RCVBUF/SO_SNDBUF == 65_536 and ReuseAddr == 0",
    )?;
    let _ = b.dispatch_prim("caml_unix_setsockopt_int", &[ti(s_cli), ti(1), ti(131_072)]);
    let _ = b.dispatch_prim("unix_setsockopt_int", &[ti(s_cli), ti(9), ti(1)]);
    check(
        b.dispatch_prim("caml_unix_getsockopt_int", &[ti(s_cli), ti(1)]) == Some(ti(131_072))
            && b.getsockopt_int(cli_fd, SocketIntOption::TcpNoDelay)? == 1,
        "Win32 setsockopt_int overrides default",
    )?;

    // Boolean options (`SO_REUSEADDR`=2, `SO_ACCEPTCONN`=6 on listening `s_srv` vs non-listening `s_cli`, out-of-range=20):
    check(
        b.dispatch_prim("caml_unix_getsockopt", &[ti(s_srv), ti(6)]) == Some(ti(1))
            && b.dispatch_prim("unix_getsockopt", &[ti(s_cli), ti(6)]) == Some(ti(0))
            && b.dispatch_prim("caml_unix_getsockopt", &[ti(s_cli), ti(20)]) == Some(ti(0)),
        "Win32 SO_ACCEPTCONN reflects listen state and out-of-range bool ordinal returns false",
    )?;
    let _ = b.dispatch_prim("caml_unix_setsockopt", &[ti(s_cli), ti(2), ti(1)]);
    check(
        b.dispatch_prim("caml_unix_getsockopt", &[ti(s_cli), ti(2)]) == Some(ti(1)),
        "Win32 setsockopt true",
    )?;
    let _ = b.dispatch_prim("unix_setsockopt", &[ti(s_cli), ti(2), ti(0)]);
    let _ = b.dispatch_prim("caml_unix_setsockopt", &[ti(s_cli), ti(20), ti(1)]);
    check(
        b.dispatch_prim("caml_unix_getsockopt", &[ti(s_cli), ti(2)]) == Some(ti(0))
            && b.getsockopt_bool(srv_fd, 6)? == Win32SocketFlagState::Enabled,
        "Win32 setsockopt false",
    )?;

    exercise_win32_sockopt_optint_float_and_errors(b, s_cli, cli_fd)?;
    exercise_global_win32_bridge_channel_io()
}

/// Covers `Win32UnixBridge` `SO_LINGER`, `SO_RCVTIMEO`/`SO_SNDTIMEO`, `SO_ERROR`, and invalid-socket error paths.
///
/// # Arguments
/// * `b` - [`Win32UnixBridge`] under test.
/// * `s_cli` - Active client socket descriptor integer.
/// * `cli_fd` - Active client [`OsDescriptor`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_win32_sockopt_optint_float_and_errors(
    b: &Win32UnixBridge,
    s_cli: i64,
    cli_fd: OsDescriptor,
) -> OlangResult<()> {
    let bad_fd = OsDescriptor::new(888_999);
    // `SO_LINGER` (`getsockopt_optint` / `setsockopt_optint`):
    let some_7 = mk_blk(0, &[ti(7)]);
    check(
        b.dispatch_prim("caml_unix_getsockopt_optint", &[ti(s_cli), ti(0)]) == Some(ti(0)),
        "Win32 default SO_LINGER is None",
    )?;
    let _ = b.dispatch_prim("caml_unix_setsockopt_optint", &[ti(s_cli), ti(0), some_7]);
    check(
        b.getsockopt_optint(cli_fd, SocketOptIntOption::LingerSeconds)? == Some(7)
            && b.dispatch_prim("unix_getsockopt_optint", &[ti(s_cli), ti(0)]) != Some(ti(0)),
        "Win32 SO_LINGER Some(7)",
    )?;
    let _ = b.dispatch_prim("unix_setsockopt_optint", &[ti(s_cli), ti(0), ti(0)]);

    // `SO_RCVTIMEO` (0) and `SO_SNDTIMEO` (1) (`getsockopt_float` / `setsockopt_float`):
    let _ = b.dispatch_prim(
        "caml_unix_setsockopt_float",
        &[ti(s_cli), ti(0), mk_f64(0.25)],
    );
    let _ = b.dispatch_prim("unix_setsockopt_float", &[ti(s_cli), ti(1), mk_f64(0.5)]);
    let rcv_sec = rd_f64(
        b.dispatch_prim("caml_unix_getsockopt_float", &[ti(s_cli), ti(0)])
            .unwrap_or(ti(0)),
    );
    let snd_sec = rd_f64(
        b.dispatch_prim("unix_getsockopt_float", &[ti(s_cli), ti(1)])
            .unwrap_or(ti(0)),
    );
    check(
        (rcv_sec - 0.25).abs() < 1.0e-3 && (snd_sec - 0.5).abs() < 1.0e-3,
        "Win32 SO_RCVTIMEO and SO_SNDTIMEO roundtrip",
    )?;

    // `SO_ERROR` (`getsockopt_error` + `set_socket_error` clear-on-read + unknown fd errors):
    b.set_socket_error(cli_fd, Some(61))?;
    let err_some = b
        .dispatch_prim("caml_unix_getsockopt_error", &[ti(s_cli)])
        .unwrap_or(ti(0));
    let err_cleared = b
        .dispatch_prim("unix_getsockopt_error", &[ti(s_cli)])
        .unwrap_or(ti(1));
    check(
        err_some != ti(0)
            && err_cleared == ti(0)
            && b.getsockopt_bool(bad_fd, 0).is_err()
            && b.setsockopt_bool(bad_fd, 0, Win32SocketFlagState::Enabled)
                .is_err()
            && b.getsockopt_int(bad_fd, SocketIntOption::RecvBufBytes)
                .is_err()
            && b.setsockopt_int(bad_fd, SocketIntOption::RecvBufBytes, 4096)
                .is_err()
            && b.getsockopt_optint(bad_fd, SocketOptIntOption::LingerSeconds)
                .is_err()
            && b.setsockopt_optint(bad_fd, SocketOptIntOption::LingerSeconds, None)
                .is_err()
            && b.getsockopt_float(bad_fd, SocketFloatOption::RecvTimeoutMicros)
                .is_err()
            && b.setsockopt_float(bad_fd, SocketFloatOption::SendTimeoutMicros, 10)
                .is_err()
            && b.getsockopt_error(bad_fd).is_err()
            && b.set_socket_error(bad_fd, None).is_err(),
        "Win32 getsockopt_error clear-on-read and invalid-socket error paths",
    )
}

/// Exercises `has_open_io_fd` and `RuntimeChannel` (`caml_ml_open_descriptor_{in,out}`) over
/// `global_win32_unix_bridge()` pipes and files across all platforms.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_global_win32_bridge_channel_io() -> OlangResult<()> {
    let gb = global_win32_unix_bridge();
    let dir = make_temp_dir("w32_chan_bridge")?;
    let fpath = dir.join("io.txt");
    let f_fd = gb.open_file(
        &fpath,
        Win32FileAccess::ReadWrite,
        Win32OpenDisposition::CreateTruncate,
    )?;
    let (p_r, p_w) = gb.open_pipe()?;
    let s_only = gb.socket();
    check(
        gb.has_open_io_fd(f_fd) && gb.has_open_io_fd(p_r) && !gb.has_open_io_fd(s_only),
        "has_open_io_fd distinguishes files and pipes from sockets",
    )?;
    gb.close_fd(f_fd)?;
    gb.close_fd(s_only)?;

    let out_chan = call_prim("caml_ml_open_descriptor_out", &[ti(p_w.raw())]);
    let in_chan = call_prim("caml_ml_open_descriptor_in", &[ti(p_r.raw())]);
    let _ = call_prim(
        "caml_ml_output",
        &[out_chan, mk_str("ab\ncd\n"), ti(0), ti(6)],
    );
    let _ = call_prim("caml_ml_flush", &[out_chan]);
    let two = mk_str("..");
    let n2 = call_prim("caml_ml_input", &[in_chan, two, ti(0), ti(2)]);
    let _ = call_prim("caml_ml_input_scan_line_full", &[in_chan]);
    let second = call_prim("caml_ml_input_scan_line_full", &[in_chan]);
    check(
        n2 == ti(2) && rd_str(two) == "ab" && rd_str(second) == "cd",
        "RuntimeChannel input and scan_line bridge over global_win32_unix_bridge pipe",
    )?;

    // Wrong-direction channels cover `write_fd` flush error (`Sys_error`) and `read_fd` error (`End_of_file`):
    let wrong_out_ch = call_prim("caml_ml_open_descriptor_out", &[ti(p_r.raw())]);
    let _ = call_prim("caml_ml_output", &[wrong_out_ch, mk_str("x"), ti(0), ti(1)]);
    let _ = expect_exn("flush on read-only Win32 pipe end raises Sys_error", || {
        let _ = call_prim("caml_ml_flush", &[wrong_out_ch]);
    })?;
    let wrong_in_ch = call_prim("caml_ml_open_descriptor_in", &[ti(p_w.raw())]);
    let _ = expect_exn(
        "input_char on write-only Win32 pipe end raises End_of_file",
        || {
            let _ = call_prim("caml_ml_input_char", &[wrong_in_ch]);
        },
    )?;

    let _ = call_prim("caml_ml_close_channel", &[out_chan]);
    let _ = call_prim("caml_ml_close_channel", &[in_chan]);
    let _ = call_prim("caml_ml_close_channel", &[wrong_out_ch]);
    let _ = call_prim("caml_ml_close_channel", &[wrong_in_ch]);
    gb.close_fd(p_r)?;
    gb.close_fd(p_w)?;
    Ok(())
}

/// Covers all `caml_unix_open` flag-decoding arms and every error-raising branch in `Win32UnixBridge::dispatch_prim`.
///
/// # Arguments
/// * `b` - [`Win32UnixBridge`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn exercise_win32_dispatch_open_modes_and_errors(
    b: &Win32UnixBridge,
) -> OlangResult<()> {
    let _ = b.dispatch_prim("caml_unix_mkdir", &[mk_str("/modes"), ti(0o755)]);
    for (p, flags) in [
        ("/modes/excl.bin", vec![ti(1), ti(5), ti(7)]),
        ("/modes/app.bin", vec![ti(1), ti(4)]),
        ("/modes/cim.bin", vec![ti(0), ti(5)]),
        ("/modes/cim.bin", vec![ti(0)]),
        ("/modes/excl.bin", vec![ti(0), ti(7)]),
    ] {
        let fd = b
            .dispatch_prim("caml_unix_open", &[mk_str(p), mk_list(&flags), ti(0o644)])
            .unwrap_or(ti(0))
            .untag_helper();
        let _ = b.dispatch_prim("caml_unix_close", &[ti(fd)]);
    }
    exercise_win32_dispatch_fault_matrix()
}

/// Exercises every `raise_port_error_as_unix` failure branch across `Win32UnixBridge::dispatch_prim`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn exercise_win32_dispatch_fault_matrix() -> OlangResult<()> {
    let sim = Arc::new(SimulatedUnixSyscallDouble::new());
    sim.set_fault_mode(SyscallFaultMode::FailAll);
    let fb = Win32UnixBridge::new(Arc::new(InMemoryFs::new()), sim);
    let sa = encode_win32_sockaddr_rv(&Win32SockAddr::UnixPath(String::from("/no.s")))
        .raw()
        .cast_signed();
    let argv = mk_blk(0, &[mk_str("p")]);
    let buf = mk_str("xx");
    let bad = ti(999_999);
    let errs: &[(&str, Vec<i64>)] = &[
        ("caml_unix_putenv", vec![mk_str("")]),
        ("caml_unix_unsetenv", vec![mk_str("BAD=K")]),
        ("caml_unix_open", vec![mk_str("/missing"), ti(0), ti(0o644)]),
        ("caml_unix_close", vec![bad]),
        ("caml_unix_read", vec![bad, buf, ti(0), ti(1)]),
        ("caml_unix_write", vec![bad, buf, ti(0), ti(1)]),
        ("caml_unix_lseek", vec![bad, ti(0), ti(0)]),
        ("caml_unix_stat", vec![mk_str("/missing")]),
        ("caml_unix_fstat", vec![bad]),
        ("caml_unix_truncate", vec![mk_str("/missing"), ti(0)]),
        ("caml_unix_ftruncate", vec![bad, ti(0)]),
        ("caml_unix_opendir", vec![mk_str("/missing_dir")]),
        ("caml_unix_readdir", vec![bad]),
        ("caml_unix_rewinddir", vec![bad]),
        ("caml_unix_closedir", vec![bad]),
        ("caml_unix_rename", vec![mk_str("/no_a"), mk_str("/no_b")]),
        ("caml_unix_unlink", vec![mk_str("/no_a")]),
        ("caml_unix_pipe", vec![ti(0)]),
        (
            "caml_unix_create_process",
            vec![mk_str("p"), argv, ti(0), ti(1), ti(2)],
        ),
        ("caml_unix_waitpid", vec![ti(0), ti(9999)]),
        ("caml_unix_bind", vec![bad, sa]),
        ("caml_unix_listen", vec![bad, ti(1)]),
        ("caml_unix_connect", vec![bad, sa]),
        ("caml_unix_accept", vec![ti(0), bad]),
        ("caml_unix_getsockname", vec![bad]),
        ("caml_unix_getpeername", vec![bad]),
        ("caml_unix_send", vec![bad, buf, ti(0), ti(1), ti(0)]),
        ("caml_unix_recv", vec![bad, buf, ti(0), ti(1), ti(0)]),
        ("caml_unix_shutdown", vec![bad, ti(0)]),
        (
            "caml_unix_select",
            vec![mk_list(&[bad]), ti(0), ti(0), mk_f64(0.0)],
        ),
        ("caml_unix_getsockopt", vec![bad, ti(2)]),
        ("caml_unix_setsockopt", vec![bad, ti(2), ti(1)]),
        ("caml_unix_getsockopt_int", vec![bad, ti(1)]),
        ("caml_unix_setsockopt_int", vec![bad, ti(1), ti(4096)]),
        ("caml_unix_getsockopt_optint", vec![bad, ti(0)]),
        ("caml_unix_setsockopt_optint", vec![bad, ti(0), ti(0)]),
        ("caml_unix_getsockopt_float", vec![bad, ti(0)]),
        ("caml_unix_setsockopt_float", vec![bad, ti(0), mk_f64(0.1)]),
        ("caml_unix_getsockopt_error", vec![bad]),
    ];
    for (p, args) in errs {
        let _ = expect_exn(p, || {
            let _ = fb.dispatch_prim(p, args);
        })?;
    }
    let dir = make_temp_dir("w32_mkdir_fail")?;
    let blocking_file = dir.join("not_a_dir");
    fs::write(&blocking_file, b"x").map_err(|source| OlangError::Io {
        path: blocking_file.clone(),
        source,
    })?;
    let bad_sub = blocking_file.join("child");
    let host_b = Win32UnixBridge::host_default();
    let _ = expect_exn("caml_unix_mkdir under regular file", || {
        let _ = host_b.dispatch_prim(
            "caml_unix_mkdir",
            &[mk_str(&bad_sub.to_string_lossy()), ti(0o755)],
        );
    })?;
    Ok(())
}

/// Convenience extension trait keeping tagged-integer extraction concise in test helpers.
trait TestUntagExt {
    /// Extracts untagged `i64` from a `RuntimeValue` or raw word.
    ///
    /// # Returns
    /// Untagged `i64`.
    fn untag_helper(self) -> i64;
}

impl TestUntagExt for i64 {
    fn untag_helper(self) -> i64 {
        RuntimeValue::from_raw(self.cast_unsigned())
            .to_int63()
            .map_or(0, OcamlInt63::raw)
    }
}

/// Convenience extension on [`RuntimeValue`] for extracting untagged `i64`.
trait RvUntagExt {
    /// Extracts untagged `i64` or `0`.
    ///
    /// # Returns
    /// Untagged `i64`.
    fn to_int64_or_zero_helper(self) -> i64;
}

impl RvUntagExt for RuntimeValue {
    fn to_int64_or_zero_helper(self) -> i64 {
        self.to_int63().map_or(0, OcamlInt63::raw)
    }
}

// ============================================================================
// Stage 5: Typestate-Verified `OLANGDYN\x02` `Dynlink` Coverage
// ============================================================================

/// Synthetic plugin closure entrypoint registered in `@__olang_plugin_descriptor`'s code table.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `arg` - Argument word.
///
/// # Returns
/// `arg` unchanged.
pub(super) const extern "C" fn synthetic_plugin_closure_fn(
    _ds: *mut CamlDomainState,
    arg: i64,
) -> i64 {
    arg
}

/// Synthetic plugin top-level initializer incrementing [`VERIFIED_INIT_RUNS`].
///
/// # Arguments
/// * `_ds` - Active `*mut CamlDomainState`.
pub(super) extern "C" fn synthetic_plugin_init_ok(_ds: *mut CamlDomainState) {
    let _ = VERIFIED_INIT_RUNS.fetch_add(1, Ordering::SeqCst);
}

/// Synthetic plugin top-level initializer raising `Failure("plugin_init_boom")`.
///
/// # Arguments
/// * `_ds` - Active `*mut CamlDomainState`.
pub(super) extern "C" fn synthetic_plugin_init_fail(_ds: *mut CamlDomainState) {
    raise_named_with_rust_str("Failure", "plugin_init_boom");
}

/// Covers `OLANGDYN\x02` binary codecs, all 4 phantom typestates, all 11 `DynlinkErrorKind`s, and FFI dispatch.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn verified_dynlink_typestates_policies_and_codecs_are_100_percent_covered()
-> OlangResult<()> {
    super::p2d_dynlink_v2_and_host_api::exercise_dynlink_descriptor_codec_and_corruptions()?;
    super::p2d_dynlink_v2_and_host_api::exercise_dynlink_typestates_and_all_policy_rejections()?;
    super::p2d_dynlink_v2_and_host_api::exercise_dynlink_ffi_dispatch_and_host_ops()
}

/// Writes `v.len()` as a little-endian `u32` into the `total_byte_len` header slot (`12..16`) of `v`.
///
/// # Arguments
/// * `v` - Mutable `OLANGDYN\x02` descriptor buffer (`>= 16` bytes).
///
/// # Returns
/// `v` with `v[12..16]` matching `v.len()`.
pub(super) fn patch_desc_len(mut v: Vec<u8>) -> Vec<u8> {
    if let Ok(len_u32) = u32::try_from(v.len()) {
        let _ = v.splice(12..16, len_u32.to_le_bytes());
    }
    v
}

/// Builds malformed `OLANGDYN\x02` descriptors with valid `declared_len` exercising every body bound check.
///
/// # Arguments
/// * `enc_full` - Reference valid full descriptor.
///
/// # Returns
/// Vector of malformed `OLANGDYN\x02` byte vectors.
pub(super) fn build_body_bound_corruption_vectors(enc_full: &[u8]) -> Vec<Vec<u8>> {
    let mk_hdr = |flags: u16, body: &[u8]| -> Vec<u8> {
        let mut out = PLUGIN_DESCRIPTOR_V2_MAGIC.to_vec();
        out.push(0);
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&0_u32.to_le_bytes());
        out.extend_from_slice(body);
        patch_desc_len(out)
    };
    let trunc_body = patch_desc_len(enc_full.get(..22).unwrap_or_default().to_vec());
    let empty_str = mk_hdr(0, &[1, 0, 0, 0, 0, 0, 0, 0]);
    let bad_utf8 = mk_hdr(0, &[1, 0, 0, 0, 1, 0, 0, 0, 0xFF]);
    let mut huge_ifaces_b = Vec::new();
    huge_ifaces_b.extend_from_slice(&70_000_u32.to_le_bytes());
    let mut huge_units_b = vec![0, 0, 0, 0];
    huge_units_b.extend_from_slice(&70_000_u32.to_le_bytes());
    let mut huge_fns_b = vec![0_u8; 12 + 16];
    huge_fns_b.extend_from_slice(&2_000_000_u32.to_le_bytes());
    let mut huge_roots_b = vec![0_u8; 12];
    huge_roots_b.extend_from_slice(&2_000_000_u32.to_le_bytes());
    vec![
        trunc_body,
        empty_str,
        bad_utf8,
        mk_hdr(0, &huge_ifaces_b),
        mk_hdr(0, &huge_units_b),
        mk_hdr(0x0008, &huge_fns_b),
        mk_hdr(0, &huge_roots_b),
    ]
}
