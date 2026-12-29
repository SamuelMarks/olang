// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `Unix.error` mapping, process creation (`fork`/`exec*`/`create_process`/`waitpid`), signals, and calendar primitives.

use crate::ffi::{alloc_exn_packet_named, or_raise_invalid_arg, raise_raw_bucket_noreturn};
#[cfg(unix)]
use crate::ffi::{from_c_val, write_block_words_unchecked};
use crate::value::RuntimeValue;
use olang_types::ocaml_abi::OcamlInt63;
use std::ffi::CString;
#[cfg(unix)]
use std::ffi::{c_char, c_void};
#[cfg(unix)]
use std::ptr;
use std::time::Duration;

#[cfg(unix)]
use super::{ToPosixI64, build_ocaml_list, decode_int_list, ui32};
use super::{alloc_str_rv, alloc_tuple_or_adt, tag_int, ubox_f64, ucstr_arg, uf64, ui64, urv};

/// Human-readable error descriptions indexed by `Unix.error` nullary constructor ordinal (`0..=67`).
const UNIX_ERROR_MESSAGES: [&str; 68] = [
    "Argument list too long",
    "Permission denied",
    "Resource temporarily unavailable",
    "Bad file descriptor",
    "Device or resource busy",
    "No child processes",
    "Resource deadlock avoided",
    "Numerical argument out of domain",
    "File exists",
    "Bad address",
    "File too large",
    "Interrupted system call",
    "Invalid argument",
    "Input/output error",
    "Is a directory",
    "Too many open files",
    "Too many links",
    "File name too long",
    "Too many open files in system",
    "No such device",
    "No such file or directory",
    "Exec format error",
    "No locks available",
    "Cannot allocate memory",
    "No space left on device",
    "Function not implemented",
    "Not a directory",
    "Directory not empty",
    "Inappropriate ioctl for device",
    "No such device or address",
    "Operation not permitted",
    "Broken pipe",
    "Numerical result out of range",
    "Read-only file system",
    "Illegal seek",
    "No such process",
    "Invalid cross-device link",
    "Operation would block",
    "Operation now in progress",
    "Operation already in progress",
    "Socket operation on non-socket",
    "Destination address required",
    "Message too long",
    "Protocol wrong type for socket",
    "Protocol not available",
    "Protocol not supported",
    "Socket type not supported",
    "Operation not supported",
    "Protocol family not supported",
    "Address family not supported by protocol",
    "Address already in use",
    "Cannot assign requested address",
    "Network is down",
    "Network is unreachable",
    "Network dropped connection on reset",
    "Software caused connection abort",
    "Connection reset by peer",
    "No buffer space available",
    "Transport endpoint is already connected",
    "Transport endpoint is not connected",
    "Cannot send after transport endpoint shutdown",
    "Too many references: cannot splice",
    "Connection timed out",
    "Connection refused",
    "Host is down",
    "No route to host",
    "Too many levels of symbolic links",
    "Value too large for defined data type",
];

/// Mapping from host POSIX `errno` constants to `Unix.error` nullary constructor ordinals (`0..=67`).
#[cfg(unix)]
const UNIX_ERRNO_TABLE: &[(i32, i64)] = &[
    (libc::E2BIG, 0),
    (libc::EACCES, 1),
    (libc::EAGAIN, 2),
    (libc::EBADF, 3),
    (libc::EBUSY, 4),
    (libc::ECHILD, 5),
    (libc::EDEADLK, 6),
    (libc::EDOM, 7),
    (libc::EEXIST, 8),
    (libc::EFAULT, 9),
    (libc::EFBIG, 10),
    (libc::EINTR, 11),
    (libc::EINVAL, 12),
    (libc::EIO, 13),
    (libc::EISDIR, 14),
    (libc::EMFILE, 15),
    (libc::EMLINK, 16),
    (libc::ENAMETOOLONG, 17),
    (libc::ENFILE, 18),
    (libc::ENODEV, 19),
    (libc::ENOENT, 20),
    (libc::ENOEXEC, 21),
    (libc::ENOLCK, 22),
    (libc::ENOMEM, 23),
    (libc::ENOSPC, 24),
    (libc::ENOSYS, 25),
    (libc::ENOTDIR, 26),
    (libc::ENOTEMPTY, 27),
    (libc::ENOTTY, 28),
    (libc::ENXIO, 29),
    (libc::EPERM, 30),
    (libc::EPIPE, 31),
    (libc::ERANGE, 32),
    (libc::EROFS, 33),
    (libc::ESPIPE, 34),
    (libc::ESRCH, 35),
    (libc::EXDEV, 36),
    (libc::EWOULDBLOCK, 37),
    (libc::EINPROGRESS, 38),
    (libc::EALREADY, 39),
    (libc::ENOTSOCK, 40),
    (libc::EDESTADDRREQ, 41),
    (libc::EMSGSIZE, 42),
    (libc::EPROTOTYPE, 43),
    (libc::ENOPROTOOPT, 44),
    (libc::EPROTONOSUPPORT, 45),
    (libc::ESOCKTNOSUPPORT, 46),
    (libc::EOPNOTSUPP, 47),
    (libc::EPFNOSUPPORT, 48),
    (libc::EAFNOSUPPORT, 49),
    (libc::EADDRINUSE, 50),
    (libc::EADDRNOTAVAIL, 51),
    (libc::ENETDOWN, 52),
    (libc::ENETUNREACH, 53),
    (libc::ENETRESET, 54),
    (libc::ECONNABORTED, 55),
    (libc::ECONNRESET, 56),
    (libc::ENOBUFS, 57),
    (libc::EISCONN, 58),
    (libc::ENOTCONN, 59),
    (libc::ESHUTDOWN, 60),
    (libc::ETOOMANYREFS, 61),
    (libc::ETIMEDOUT, 62),
    (libc::ECONNREFUSED, 63),
    (libc::EHOSTDOWN, 64),
    (libc::EHOSTUNREACH, 65),
    (libc::ELOOP, 66),
    (libc::EOVERFLOW, 67),
];

/// Converts an OS `errno` integer into its OCaml `Unix.error` [`RuntimeValue`]
/// (`Val_int(0..=67)` or 1-field `EUNKNOWNERR(errno)` block with tag `0`).
///
/// # Arguments
/// * `errno` - Raw OS `errno` code.
///
/// # Returns
/// Encoded `Unix.error` [`RuntimeValue`].
#[must_use]
pub fn errno_to_unix_error_rv(errno: i32) -> RuntimeValue {
    #[cfg(unix)]
    if let Some(&(_, ord)) = UNIX_ERRNO_TABLE.iter().find(|&&(code, _)| code == errno) {
        return RuntimeValue::from_i64_wrapping(ord);
    }
    alloc_tuple_or_adt(
        0,
        &[RuntimeValue::from_i64_wrapping(i64::from(errno)).raw()],
    )
}

/// Raises `Unix.Unix_error (err_rv, syscall, arg)` across the active OCaml exception trap.
///
/// # Arguments
/// * `err_rv` - Encoded `Unix.error` [`RuntimeValue`].
/// * `syscall` - Failing system call name.
/// * `arg` - Path or parameter diagnostic string.
fn raise_unix_error_rv(err_rv: RuntimeValue, syscall: &str, arg: &str) -> ! {
    let fn_rv = alloc_str_rv(syscall.as_bytes());
    let arg_rv = alloc_str_rv(arg.as_bytes());
    let pkt = alloc_exn_packet_named("Unix_error", &[err_rv.raw(), fn_rv.raw(), arg_rv.raw()]);
    // SAFETY: Unwinding `Unix_error` across the active `CamlDomainState::exn_handler` trap.
    unsafe { raise_raw_bucket_noreturn(pkt.raw()) }
}

/// Raises `Unix.Unix_error` from a direct `Unix.error` nullary ordinal (`0..=67`).
///
/// # Arguments
/// * `ordinal` - `Unix.error` nullary constructor ordinal (`e.g. 12 = EINVAL`, `25 = ENOSYS`).
/// * `syscall` - Failing system call name.
/// * `arg` - Diagnostic argument string.
pub(super) fn raise_unix_ordinal(ordinal: i64, syscall: &str, arg: &str) -> ! {
    raise_unix_error_rv(RuntimeValue::from_i64_wrapping(ordinal), syscall, arg)
}

/// Raises `Unix.Unix_error` from an explicit OS `errno` code.
///
/// # Arguments
/// * `errno` - Raw OS `errno` value.
/// * `syscall` - Failing system call name.
/// * `arg` - Diagnostic argument string.
pub fn raise_unix_errno(errno: i32, syscall: &str, arg: &str) -> ! {
    raise_unix_error_rv(errno_to_unix_error_rv(errno), syscall, arg)
}

/// Reads `std::io::Error::last_os_error()` and raises the corresponding `Unix.Unix_error`.
///
/// # Arguments
/// * `syscall` - Failing system call name.
/// * `arg` - Diagnostic argument string.
#[cfg(unix)]
pub(super) fn raise_last_os_error(syscall: &str, arg: &str) -> ! {
    let errno = std::io::Error::last_os_error().raw_os_error().unwrap_or(22);
    raise_unix_errno(errno, syscall, arg)
}

/// Checks a POSIX `0`/`-1` return code, raising [`raise_last_os_error`] when `rc < 0`.
///
/// # Arguments
/// * `rc` - C syscall status code.
/// * `syscall` - Syscall name for `Unix_error`.
/// * `arg` - Diagnostic argument string.
#[cfg(unix)]
pub(super) fn require_posix_ok(rc: i32, syscall: &str, arg: &str) {
    if rc < 0 {
        raise_last_os_error(syscall, arg);
    }
}

/// Checks a signed POSIX return value (`fd`, byte count, `pid`, or file offset), raising
/// [`raise_last_os_error`] when `rc < 0`.
///
/// # Arguments
/// * `rc` - Signed C syscall result.
/// * `syscall` - Syscall name for `Unix_error`.
/// * `arg` - Diagnostic argument string.
///
/// # Returns
/// Validated non-negative `i64`.
#[cfg(unix)]
pub(super) fn require_posix_nonneg(rc: i64, syscall: &str, arg: &str) -> i64 {
    if rc < 0 {
        raise_last_os_error(syscall, arg);
    }
    rc
}

/// Checks a nullable C pointer return value, raising [`raise_last_os_error`] when `ptr.is_null()`.
///
/// # Arguments
/// * `ptr` - Type-erased pointer returned by a C library call (`opendir`, `realpath`, `gmtime_r`, etc.).
/// * `syscall` - Syscall name for `Unix_error`.
/// * `arg` - Diagnostic argument string.
#[cfg(unix)]
pub(super) fn require_nonnull_void(ptr: *const c_void, syscall: &str, arg: &str) {
    if ptr.is_null() {
        raise_last_os_error(syscall, arg);
    }
}

/// Formats `Unix.error_message` for both standard `0..=67` ordinals and `EUNKNOWNERR of int`.
///
/// # Arguments
/// * `err_rv` - `Unix.error` [`RuntimeValue`].
///
/// # Returns
/// Allocated `String_tag` word.
fn exec_unix_error_message(err_rv: RuntimeValue) -> i64 {
    if !err_rv.is_block() {
        let idx =
            usize::try_from(err_rv.to_int63().map_or(-1, OcamlInt63::raw)).unwrap_or(usize::MAX);
        let msg = UNIX_ERROR_MESSAGES
            .get(idx)
            .copied()
            .unwrap_or("Unknown error");
        return alloc_str_rv(msg.as_bytes()).raw().cast_signed();
    }
    // SAFETY: `EUNKNOWNERR code` is a 1-field `Structured(0)` block.
    let code = or_raise_invalid_arg(unsafe { err_rv.read_field(0) })
        .to_int63()
        .map_or(0, OcamlInt63::raw);
    let formatted = format!("Unknown error {code}");
    alloc_str_rv(formatted.as_bytes()).raw().cast_signed()
}

/// Dispatches `Unix.error_message` and process environment primitives (`environment`, `putenv`, `unsetenv`).
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
pub(super) fn dispatch_unix_err_and_env(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_unix_error_message" => Some(exec_unix_error_message(urv(params, 0))),
        "caml_unix_environment_unsafe" => {
            let mut words = Vec::new();
            #[cfg(unix)]
            for (k, v) in std::env::vars() {
                let entry = format!("{k}={v}");
                words.push(alloc_str_rv(entry.as_bytes()).raw());
            }
            #[cfg(not(unix))]
            for entry in super::unix_ext::global_win32_unix_bridge().environment() {
                words.push(alloc_str_rv(entry.as_bytes()).raw());
            }
            Some(alloc_tuple_or_adt(0, &words).raw().cast_signed())
        }
        "caml_unix_putenv" => {
            let (c_key, key_s) = ucstr_arg(params, 0, "putenv");
            if key_s.is_empty() || key_s.contains('=') {
                raise_unix_ordinal(12, "putenv", &key_s);
            }
            let (c_val, val_s) = ucstr_arg(params, 1, "putenv");
            #[cfg(unix)]
            {
                let _ = val_s;
                // SAFETY: `c_key` (non-empty, no `'='`) and `c_val` are valid NUL-terminated C strings.
                let rc = unsafe { libc::setenv(c_key.as_ptr(), c_val.as_ptr(), 1) };
                require_posix_ok(rc, "putenv", &key_s);
            }
            #[cfg(not(unix))]
            {
                let _ = (c_key, c_val);
                let _ = super::unix_ext::global_win32_unix_bridge().putenv(&key_s, &val_s);
            }
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_unsetenv" => {
            let (c_key, key_s) = ucstr_arg(params, 0, "unsetenv");
            if key_s.is_empty() || key_s.contains('=') {
                raise_unix_ordinal(12, "unsetenv", &key_s);
            }
            #[cfg(unix)]
            {
                // SAFETY: `c_key` is a valid non-empty NUL-terminated C string without `'='`.
                let rc = unsafe { libc::unsetenv(c_key.as_ptr()) };
                require_posix_ok(rc, "unsetenv", &key_s);
            }
            #[cfg(not(unix))]
            {
                let _ = c_key;
                let _ = super::unix_ext::global_win32_unix_bridge().unsetenv(&key_s);
            }
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        _ => None,
    }
}

// ============================================================================
// File I/O, `stat`, filesystem paths, permissions, `dup`/`fcntl`, `dir`, `pipe`, `lockf`, `mmap`
// ============================================================================

/// Decodes a raw POSIX `waitpid(2)` status word into an OCaml `Unix.process_status` [`RuntimeValue`]
/// (`WEXITED` tag `0`, `WSIGNALED` tag `1`, or `WSTOPPED` tag `2`).
///
/// # Arguments
/// * `status` - Raw `c_int` status populated by `wait`/`waitpid`.
///
/// # Returns
/// Allocated `Unix.process_status` [`RuntimeValue`].
#[cfg(unix)]
#[must_use]
pub fn decode_wait_status_rv(status: i32) -> RuntimeValue {
    if libc::WIFEXITED(status) {
        let code = i64::from(libc::WEXITSTATUS(status));
        alloc_tuple_or_adt(0, &[RuntimeValue::from_i64_wrapping(code).raw()])
    } else if libc::WIFSTOPPED(status) {
        let os_sig = u8::try_from(libc::WSTOPSIG(status)).unwrap_or(1);
        let ocaml_sig = crate::ffi::signals::rev_convert_signal_number(os_sig);
        alloc_tuple_or_adt(2, &[RuntimeValue::from_i64_wrapping(ocaml_sig).raw()])
    } else {
        let os_sig = u8::try_from(libc::WTERMSIG(status)).unwrap_or(9);
        let ocaml_sig = crate::ffi::signals::rev_convert_signal_number(os_sig);
        alloc_tuple_or_adt(1, &[RuntimeValue::from_i64_wrapping(ocaml_sig).raw()])
    }
}

/// Decodes an OCaml `string array` into owned `Vec<CString>` and null-terminated `Vec<*const c_char>`.
///
/// # Arguments
/// * `arr_rv` - OCaml `string array` [`RuntimeValue`].
/// * `syscall` - Syscall name for `Unix_error(EINVAL, ...)` on interior NUL bytes.
///
/// # Returns
/// Vector of validated [`CString`] values.
pub(super) fn decode_cstring_array(arr_rv: RuntimeValue, syscall: &str) -> Vec<CString> {
    if !arr_rv.is_block() {
        return Vec::new();
    }
    // SAFETY: `arr_rv` is a live `Structured(0)` `string array`.
    let hdr = or_raise_invalid_arg(unsafe { arr_rv.read_header() });
    let len = usize::try_from(hdr.wosize_words).unwrap_or(0);
    let mut out = Vec::with_capacity(len);
    for idx in 0..len {
        // SAFETY: `idx < len`.
        let elem = or_raise_invalid_arg(unsafe { arr_rv.read_field(idx) });
        // SAFETY: Each array element is a `String_tag` block.
        let bytes = or_raise_invalid_arg(unsafe { elem.string_bytes() }).to_vec();
        let Ok(cs) = CString::new(bytes) else {
            raise_unix_ordinal(12, syscall, "");
        };
        out.push(cs);
    }
    out
}

/// Collects the current process environment into `Vec<CString>` of `"KEY=VALUE"` entries.
///
/// # Returns
/// Owned `CString` environment vector.
#[cfg(unix)]
fn current_env_cstrings() -> Vec<CString> {
    std::env::vars()
        .filter_map(|(k, v)| CString::new(format!("{k}={v}")).ok())
        .collect()
}

/// Resolves an executable name across `PATH` when `search_path` is enabled and `prog` has no `'/'`.
///
/// # Arguments
/// * `prog` - Program name or path.
/// * `search_path` - Whether to search `PATH` directories (`execvp`/`execvpe`/`create_process`).
///
/// # Returns
/// Resolved filesystem path candidate (`prog` itself if no executable match is found on `PATH`).
#[cfg(unix)]
#[must_use]
fn resolve_prog_in_path(prog: &str, search_path: bool) -> String {
    if !search_path || prog.contains('/') {
        return prog.to_owned();
    }
    let path_var = std::env::var("PATH").unwrap_or_default();
    for dir in path_var.split(':').filter(|d| !d.is_empty()) {
        let candidate = format!("{dir}/{prog}");
        let c_cand = CString::new(candidate.as_bytes()).unwrap_or_default();
        // SAFETY: Checking `X_OK` execute permission on NUL-terminated `c_cand`.
        if unsafe { libc::access(c_cand.as_ptr(), libc::X_OK) } == 0 {
            return candidate;
        }
    }
    prog.to_owned()
}

/// Replaces the current process image via `libc::execve` (`execv`, `execve`, `execvp`, `execvpe`).
///
/// # Arguments
/// * `params` - `[prog, args_arr, optional_env_arr]`.
/// * `has_env` - Whether `params[2]` carries an explicit `string array` environment.
/// * `search_path` - Whether to resolve `prog` across `PATH`.
/// * `syscall` - Syscall name for `Unix_error`.
#[cfg(unix)]
fn exec_replace_process(params: &[i64], has_env: bool, search_path: bool, syscall: &str) -> ! {
    let (_, raw_prog) = ucstr_arg(params, 0, syscall);
    let resolved = resolve_prog_in_path(&raw_prog, search_path);
    let c_prog = CString::new(resolved).unwrap_or_default();
    let arg_cstrs = decode_cstring_array(urv(params, 1), syscall);
    let env_cstrs = if has_env {
        decode_cstring_array(urv(params, 2), syscall)
    } else {
        current_env_cstrings()
    };
    let mut argv_ptrs: Vec<*const c_char> = arg_cstrs.iter().map(|s| s.as_ptr()).collect();
    argv_ptrs.push(ptr::null());
    let mut envp_ptrs: Vec<*const c_char> = env_cstrs.iter().map(|s| s.as_ptr()).collect();
    envp_ptrs.push(ptr::null());
    // SAFETY: `c_prog`, `argv_ptrs`, and `envp_ptrs` are NUL-terminated and live across `execve`.
    let _ = unsafe { libc::execve(c_prog.as_ptr(), argv_ptrs.as_ptr(), envp_ptrs.as_ptr()) };
    raise_last_os_error(syscall, &raw_prog)
}

/// Spawns a child process via `posix_spawnp` wiring `(fd_in, fd_out, fd_err)` onto `(0, 1, 2)`.
///
/// # Arguments
/// * `params` - `[prog, args, (env), fd_in, fd_out, fd_err]`.
/// * `has_env` - `true` for `create_process_env`, `false` for `create_process`.
///
/// # Returns
/// Tagged child PID.
#[cfg(unix)]
fn exec_unix_create_process(params: &[i64], has_env: bool) -> i64 {
    let syscall = if has_env {
        "create_process_env"
    } else {
        "create_process"
    };
    let (_, prog_s) = ucstr_arg(params, 0, syscall);
    let resolved = resolve_prog_in_path(&prog_s, true);
    let c_prog = CString::new(resolved).unwrap_or_default();
    let arg_cstrs = decode_cstring_array(urv(params, 1), syscall);
    let env_cstrs = if has_env {
        decode_cstring_array(urv(params, 2), syscall)
    } else {
        current_env_cstrings()
    };
    let fd_base = if has_env { 3_usize } else { 2_usize };
    let std_fds = [
        ui32(params, fd_base),
        ui32(params, fd_base.saturating_add(1)),
        ui32(params, fd_base.saturating_add(2)),
    ];
    // Duplicate target descriptors above 2 with `FD_CLOEXEC` so cross-wired `(1, 0, 2)` redirections never clobber.
    let mut safe_fds = [0_i32; 3];
    for (slot, &src_fd) in safe_fds.iter_mut().zip(std_fds.iter()) {
        // SAFETY: `fcntl(src_fd, F_DUPFD_CLOEXEC, 3)` allocates a temporary descriptor `>= 3`.
        let duped = unsafe { libc::fcntl(src_fd, libc::F_DUPFD_CLOEXEC, 3) };
        if duped < 0 {
            let errno = std::io::Error::last_os_error().raw_os_error().unwrap_or(9);
            for &opened in &safe_fds {
                if opened >= 3 {
                    // SAFETY: Cleaning up earlier temporary descriptors before raising.
                    let _ = unsafe { libc::close(opened) };
                }
            }
            raise_unix_errno(errno, syscall, &prog_s);
        }
        *slot = duped;
    }
    let mut argv_ptrs: Vec<*mut c_char> = arg_cstrs.iter().map(|s| s.as_ptr().cast_mut()).collect();
    argv_ptrs.push(ptr::null_mut());
    let mut envp_ptrs: Vec<*mut c_char> = env_cstrs.iter().map(|s| s.as_ptr().cast_mut()).collect();
    envp_ptrs.push(ptr::null_mut());

    // SAFETY: Initializing, populating, using, and destroying `posix_spawn_file_actions_t`.
    let (spawn_rc, child_pid) = unsafe {
        let mut actions: libc::posix_spawn_file_actions_t = core::mem::zeroed();
        let _ = libc::posix_spawn_file_actions_init(&raw mut actions);
        let [s0, s1, s2] = safe_fds;
        let _ = libc::posix_spawn_file_actions_adddup2(&raw mut actions, s0, 0);
        let _ = libc::posix_spawn_file_actions_adddup2(&raw mut actions, s1, 1);
        let _ = libc::posix_spawn_file_actions_adddup2(&raw mut actions, s2, 2);
        let mut pid: libc::pid_t = 0;
        let rc = libc::posix_spawn(
            &raw mut pid,
            c_prog.as_ptr(),
            &raw const actions,
            ptr::null(),
            argv_ptrs.as_ptr(),
            envp_ptrs.as_ptr(),
        );
        let _ = libc::posix_spawn_file_actions_destroy(&raw mut actions);
        for tmp_fd in safe_fds {
            let _ = libc::close(tmp_fd);
        }
        (rc, pid)
    };
    if spawn_rc != 0 {
        raise_unix_errno(spawn_rc, syscall, &prog_s);
    }
    tag_int(i64::from(child_pid))
}

/// Converts a `libc::tm` struct into an OCaml 9-field `Unix.tm` record [`RuntimeValue`].
///
/// # Arguments
/// * `tm` - Populated C `tm` calendar breakdown.
///
/// # Returns
/// Allocated `Unix.tm` [`RuntimeValue`].
#[cfg(unix)]
fn build_ocaml_tm_record(tm: &libc::tm) -> RuntimeValue {
    let fields = [
        RuntimeValue::from_i64_wrapping(i64::from(tm.tm_sec)).raw(),
        RuntimeValue::from_i64_wrapping(i64::from(tm.tm_min)).raw(),
        RuntimeValue::from_i64_wrapping(i64::from(tm.tm_hour)).raw(),
        RuntimeValue::from_i64_wrapping(i64::from(tm.tm_mday)).raw(),
        RuntimeValue::from_i64_wrapping(i64::from(tm.tm_mon)).raw(),
        RuntimeValue::from_i64_wrapping(i64::from(tm.tm_year)).raw(),
        RuntimeValue::from_i64_wrapping(i64::from(tm.tm_wday)).raw(),
        RuntimeValue::from_i64_wrapping(i64::from(tm.tm_yday)).raw(),
        RuntimeValue::from_bool(tm.tm_isdst > 0).raw(),
    ];
    alloc_tuple_or_adt(0, &fields)
}

/// Returns the calling OS process identifier (`Unix.getpid`), avoiding `std::process::id()` panics on `WebAssembly`.
///
/// # Returns
/// Host OS process ID.
#[cfg(not(target_family = "wasm"))]
fn current_unix_pid() -> u32 {
    std::process::id()
}

/// Returns a deterministic synthetic process ID (`1`) on single-process `WebAssembly` guests.
///
/// # Returns
/// Synthetic process ID `1`.
#[cfg(target_family = "wasm")]
const fn current_unix_pid() -> u32 {
    1
}

/// Dispatches process, UID/GID, signal, and calendar/CPU time `caml_unix_*` primitives.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
pub(super) fn dispatch_unix_proc_and_time(prim: &str, params: &[i64]) -> Option<i64> {
    if prim == "caml_unix_exit" {
        let code_rv = RuntimeValue::from_i64_wrapping(ui64(params, 0));
        let pkt = alloc_exn_packet_named("__olang_sys_exit", &[code_rv.raw()]);
        // SAFETY: Unwinding `__olang_sys_exit` without running `Stdlib.do_at_exit`.
        unsafe { raise_raw_bucket_noreturn(pkt.raw()) }
    }
    if prim == "caml_unix_sleep" {
        let secs = uf64(params, 0);
        if secs > 0.0 && secs.is_finite() {
            let dur = Duration::from_secs_f64(secs);
            // SAFETY: Releasing runtime system across sleep so GC proceeds unimpeded.
            unsafe { crate::ffi::caml_release_runtime_system() };
            #[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
            std::thread::sleep(dur);
            #[cfg(all(target_family = "wasm", target_os = "unknown"))]
            let _ = dur;
            // SAFETY: Re-acquiring runtime system after sleep.
            unsafe { crate::ffi::caml_acquire_runtime_system() };
        }
        return Some(RuntimeValue::UNIT.raw().cast_signed());
    }
    if prim == "caml_unix_time" {
        return Some(ubox_f64(
            crate::ffi::concurrency_and_gc::query_wall_clock_seconds().floor(),
        ));
    }
    if prim == "caml_unix_getpid" {
        return Some(tag_int(i64::from(current_unix_pid())));
    }
    #[cfg(not(unix))]
    {
        let _ = (prim, params);
        None
    }
    #[cfg(unix)]
    match prim {
        "caml_unix_getppid" => {
            // SAFETY: `getppid` is always safe and infallible.
            Some(tag_int(i64::from(unsafe { libc::getppid() })))
        }
        "caml_unix_getuid" => {
            // SAFETY: `getuid` is always safe and infallible.
            Some(tag_int(i64::from(unsafe { libc::getuid() })))
        }
        "caml_unix_geteuid" => {
            // SAFETY: `geteuid` is always safe and infallible.
            Some(tag_int(i64::from(unsafe { libc::geteuid() })))
        }
        "caml_unix_getgid" => {
            // SAFETY: `getgid` is always safe and infallible.
            Some(tag_int(i64::from(unsafe { libc::getgid() })))
        }
        "caml_unix_getegid" => {
            // SAFETY: `getegid` is always safe and infallible.
            Some(tag_int(i64::from(unsafe { libc::getegid() })))
        }
        "caml_unix_nice" => {
            let inc = ui32(params, 0);
            // SAFETY: Calling POSIX `nice(2)`.
            let res = unsafe { libc::nice(inc) };
            Some(tag_int(i64::from(res)))
        }
        "caml_unix_fork" => {
            // SAFETY: `fork(2)` duplicates the calling single-domain process.
            let pid = require_posix_nonneg(i64::from(unsafe { libc::fork() }), "fork", "");
            Some(tag_int(pid))
        }
        "caml_unix_wait" => Some(exec_unix_waitpid(0, -1, "wait")),
        "caml_unix_waitpid" => {
            let mut flags = 0_i32;
            for ord in decode_int_list(urv(params, 0)) {
                if ord == 0 {
                    flags |= libc::WNOHANG;
                } else if ord == 1 {
                    flags |= libc::WUNTRACED;
                }
            }
            Some(exec_unix_waitpid(flags, ui32(params, 1), "waitpid"))
        }
        "caml_unix_execv" => exec_replace_process(params, false, false, "execv"),
        "caml_unix_execve" => exec_replace_process(params, true, false, "execve"),
        "caml_unix_execvp" => exec_replace_process(params, false, true, "execvp"),
        "caml_unix_execvpe" => exec_replace_process(params, true, true, "execvpe"),
        "caml_unix_create_process" => Some(exec_unix_create_process(params, false)),
        "caml_unix_create_process_bc" | "caml_unix_create_process_native" => {
            Some(exec_unix_create_process(params, true))
        }
        _ => dispatch_unix_signals_and_calendar(prim, params),
    }
}

/// Executes `waitpid(pid, &mut status, flags)` releasing the runtime system while waiting.
///
/// # Arguments
/// * `flags` - Bitwise OR of `WNOHANG` / `WUNTRACED`.
/// * `pid` - Target child PID (`-1` for any child).
/// * `syscall` - `"wait"` or `"waitpid"`.
///
/// # Returns
/// Pair `(pid, process_status)` `RuntimeValue` bits.
#[cfg(unix)]
fn exec_unix_waitpid(flags: i32, pid: i32, syscall: &str) -> i64 {
    let mut status = 0_i32;
    // SAFETY: Releasing runtime lock across blocking `waitpid(2)`.
    unsafe { crate::ffi::caml_release_runtime_system() };
    let got_pid = unsafe { libc::waitpid(pid, &raw mut status, flags) };
    unsafe { crate::ffi::caml_acquire_runtime_system() };
    let valid_pid = require_posix_nonneg(i64::from(got_pid), syscall, "");
    let st_rv = if valid_pid == 0 {
        alloc_tuple_or_adt(0, &[RuntimeValue::from_i64_wrapping(0).raw()])
    } else {
        decode_wait_status_rv(status)
    };
    alloc_tuple_or_adt(
        0,
        &[
            RuntimeValue::from_i64_wrapping(valid_pid).raw(),
            st_rv.raw(),
        ],
    )
    .raw()
    .cast_signed()
}

/// Dispatches POSIX signal control (`kill`, `sigprocmask`, `sigpending`, `pause`) and calendar/CPU time (`gmtime`, `localtime`, `mktime`, `times`).
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
#[cfg(unix)]
fn dispatch_unix_signals_and_calendar(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_unix_kill" => {
            let pid = ui32(params, 0);
            let raw_sig = ui64(params, 1);
            let os_sig = if raw_sig == 0 {
                0_i32
            } else if let Some(s) = crate::ffi::signals::convert_ocaml_signal_number(raw_sig) {
                i32::from(s)
            } else {
                raise_unix_ordinal(12, "kill", "");
            };
            // SAFETY: `libc::kill` is safe for any `(pid, os_sig)`.
            require_posix_ok(unsafe { libc::kill(pid, os_sig) }, "kill", "");
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_sigprocmask" => Some(exec_unix_sigprocmask(params)),
        "caml_unix_sigpending" => Some(exec_unix_sigpending()),
        "caml_unix_pause" => {
            // SAFETY: Releasing runtime system while `pause(2)` awaits signal delivery.
            unsafe { crate::ffi::caml_release_runtime_system() };
            let _ = unsafe { libc::pause() };
            unsafe { crate::ffi::caml_acquire_runtime_system() };
            raise_last_os_error("pause", "")
        }
        "caml_unix_gmtime" | "caml_unix_localtime" => {
            let secs = crate::ffi::numeric_prims::f64_trunc_to_i64(uf64(params, 0));
            let t_val: libc::time_t = secs;
            // SAFETY: `libc::tm` is a plain-old-data C struct safe to zero-initialize.
            let mut tm: libc::tm = unsafe { core::mem::zeroed() };
            let sname = if prim == "caml_unix_gmtime" {
                "gmtime"
            } else {
                "localtime"
            };
            // SAFETY: Thread-safe `gmtime_r`/`localtime_r` writes into stack `tm`.
            let out_ptr = if prim == "caml_unix_gmtime" {
                unsafe { libc::gmtime_r(&raw const t_val, &raw mut tm) }
            } else {
                unsafe { libc::localtime_r(&raw const t_val, &raw mut tm) }
            };
            require_nonnull_void(out_ptr.cast::<c_void>(), sname, "");
            Some(build_ocaml_tm_record(&tm).raw().cast_signed())
        }
        "caml_unix_mktime" => Some(exec_unix_mktime(urv(params, 0))),
        "caml_unix_times" => Some(exec_unix_times()),
        _ => None,
    }
}

/// Updates the calling thread's signal mask (`caml_unix_sigprocmask`) and returns the old blocked signal list.
///
/// # Arguments
/// * `params` - `[sigprocmask_cmd, sig_int_list]`.
///
/// # Returns
/// OCaml `int list` of previously blocked signals.
#[cfg(unix)]
fn exec_unix_sigprocmask(params: &[i64]) -> i64 {
    let how = match ui64(params, 0) {
        0 => libc::SIG_SETMASK,
        1 => libc::SIG_BLOCK,
        _ => libc::SIG_UNBLOCK,
    };
    // SAFETY: Initializing `sigset_t` masks via `sigemptyset`.
    let mut new_set: libc::sigset_t = unsafe { core::mem::zeroed() };
    let mut old_set: libc::sigset_t = unsafe { core::mem::zeroed() };
    unsafe {
        let _ = libc::sigemptyset(&raw mut new_set);
        let _ = libc::sigemptyset(&raw mut old_set);
    }
    for sig_val in decode_int_list(urv(params, 1)) {
        if let Some(os_sig) = crate::ffi::signals::convert_ocaml_signal_number(sig_val) {
            // SAFETY: `os_sig` is in `1..=63`.
            unsafe {
                let _ = libc::sigaddset(&raw mut new_set, i32::from(os_sig));
            }
        }
    }
    // SAFETY: Applying thread signal mask via `pthread_sigmask`.
    let rc = unsafe { libc::pthread_sigmask(how, &raw const new_set, &raw mut old_set) };
    require_posix_ok(0_i32.saturating_sub(rc), "sigprocmask", "");
    sigset_to_ocaml_list(&old_set)
}

/// Queries pending blocked signals (`caml_unix_sigpending`).
///
/// # Returns
/// OCaml `int list` of pending signals.
#[cfg(unix)]
fn exec_unix_sigpending() -> i64 {
    // SAFETY: Zero-initializing `sigset_t` and calling `sigpending`.
    let mut set: libc::sigset_t = unsafe { core::mem::zeroed() };
    unsafe {
        let _ = libc::sigemptyset(&raw mut set);
    }
    require_posix_ok(unsafe { libc::sigpending(&raw mut set) }, "sigpending", "");
    sigset_to_ocaml_list(&set)
}

/// Converts a populated `libc::sigset_t` into an OCaml `int list` of `Sys.sig*` numbers.
///
/// # Arguments
/// * `set` - Borrowed POSIX signal set.
///
/// # Returns
/// Head `RuntimeValue` bits of the signal list.
#[cfg(unix)]
fn sigset_to_ocaml_list(set: &libc::sigset_t) -> i64 {
    let mut items = Vec::new();
    for os_sig in 1_u8..32_u8 {
        // SAFETY: `sigismember` inspects `os_sig` (`1..31`) inside initialized `set`.
        if unsafe { libc::sigismember(ptr::from_ref(set), i32::from(os_sig)) } == 1 {
            let ocaml_sig = crate::ffi::signals::rev_convert_signal_number(os_sig);
            items.push(RuntimeValue::from_i64_wrapping(ocaml_sig).raw());
        }
    }
    build_ocaml_list(&items).raw().cast_signed()
}

/// Normalizes an OCaml `Unix.tm` record via `libc::mktime` (`caml_unix_mktime`).
///
/// # Arguments
/// * `tm_rv` - 9-field OCaml `Unix.tm` record [`RuntimeValue`].
///
/// # Returns
/// Pair `(epoch_float, normalized_tm)` `RuntimeValue` bits.
#[cfg(unix)]
fn exec_unix_mktime(tm_rv: RuntimeValue) -> i64 {
    let read_i32 = |idx: usize| -> i32 {
        // SAFETY: `tm_rv` is a 9-field `Structured(0)` record.
        let rv = or_raise_invalid_arg(unsafe { tm_rv.read_field(idx) });
        i32::try_from(rv.to_int63().map_or(0, OcamlInt63::raw)).unwrap_or(0)
    };
    // SAFETY: `libc::tm` is a plain-old-data C struct safe to zero-initialize.
    let mut tm: libc::tm = unsafe { core::mem::zeroed() };
    tm.tm_sec = read_i32(0);
    tm.tm_min = read_i32(1);
    tm.tm_hour = read_i32(2);
    tm.tm_mday = read_i32(3);
    tm.tm_mon = read_i32(4);
    tm.tm_year = read_i32(5);
    tm.tm_wday = -1;
    tm.tm_yday = read_i32(7);
    // SAFETY: Field 8 holds `tm_isdst : bool`.
    let dst_rv = or_raise_invalid_arg(unsafe { tm_rv.read_field(8) });
    tm.tm_isdst = i32::from(dst_rv != RuntimeValue::FALSE);
    // SAFETY: `mktime` normalizes `tm` (setting `tm_wday` in `0..=6` on success, leaving `-1` on failure).
    let epoch = unsafe { libc::mktime(&raw mut tm) };
    require_posix_ok(tm.tm_wday, "mktime", "");
    let f_bits = ubox_f64(crate::ffi::numeric_prims::i64_to_f64(epoch)).cast_unsigned();
    let norm_tm = build_ocaml_tm_record(&tm);
    alloc_tuple_or_adt(0, &[f_bits, norm_tm.raw()])
        .raw()
        .cast_signed()
}

/// Queries process and child CPU accounting times (`caml_unix_times`) into a flat 4-element `Double_array_tag` record.
///
/// # Returns
/// Allocated `Unix.process_times` `Double_array_tag` (`254`) block bits.
#[cfg(unix)]
fn exec_unix_times() -> i64 {
    // SAFETY: `libc::tms` is a plain-old-data C struct safe to zero-initialize.
    let mut tms: libc::tms = unsafe { core::mem::zeroed() };
    // SAFETY: `libc::times` populates `tms`.
    let _ = unsafe { libc::times(&raw mut tms) };
    // SAFETY: Querying `_SC_CLK_TCK` clock ticks per second (`100` fallback).
    let ticks = unsafe { libc::sysconf(libc::_SC_CLK_TCK) }.max(1);
    let scale = 1.0 / crate::ffi::numeric_prims::i64_to_f64(ticks);
    let vals = [
        crate::ffi::numeric_prims::i64_to_f64(tms.tms_utime.to_posix_i64()) * scale,
        crate::ffi::numeric_prims::i64_to_f64(tms.tms_stime.to_posix_i64()) * scale,
        crate::ffi::numeric_prims::i64_to_f64(tms.tms_cutime.to_posix_i64()) * scale,
        crate::ffi::numeric_prims::i64_to_f64(tms.tms_cstime.to_posix_i64()) * scale,
    ];
    // SAFETY: Allocating 4-element flat `Double_array_tag = 254` record matching `olang-lower-hloml` flat-float layout.
    let blk = from_c_val(unsafe { crate::ffi::caml_alloc_float_array(4) });
    let raw_words = [
        vals[0].to_bits(),
        vals[1].to_bits(),
        vals[2].to_bits(),
        vals[3].to_bits(),
    ];
    // SAFETY: `blk` has 4 `f64` slots.
    unsafe { write_block_words_unchecked(blk, &raw_words) };
    blk.raw().cast_signed()
}

// ============================================================================
// Networking (`inet_addr`, sockets, `select`, `getsockopt`/`setsockopt`, `getaddrinfo`)
// ============================================================================
