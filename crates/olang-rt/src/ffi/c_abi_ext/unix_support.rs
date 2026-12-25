// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `<caml/unixsupport.h>`, `<caml/socketaddr.h>`, `<caml/winsupport.h>`, and `<caml/gc_ctrl.h>` C FFI entrypoints.

#[cfg(not(windows))]
use crate::ffi::caml_stat_strdup;
use crate::ffi::{
    AllocTarget, CamlValue, alloc_block_with_fill_or_raise, alloc_exn_packet_named, c_str_bytes,
    caml_alloc_initialized_string, caml_copy_string, caml_raise_sys_error, caml_stat_alloc,
    from_c_val, memprof, program_entry, raise_named_with_rust_str, raise_raw_bucket_noreturn,
};
#[cfg(unix)]
use crate::ffi::{or_raise_invalid_arg, to_c_val};
use crate::runtime_events::{is_runtime_events_active_fast, monotonic_now_ns};
use crate::value::RuntimeValue;
use std::ffi::{c_char, c_void};
use std::ptr;

use super::{CamlCharOs, CamlSocklenParam};
#[cfg(unix)]
use super::{caml_alloc_1, caml_alloc_2};

/// Enables or disables exception backtrace recording (`<caml/printexc.h>`).
///
/// # Arguments
/// * `flag` - `Val_bool(b)`.
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Safe on an attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_record_backtrace(flag: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_record_backtrace", &[flag])
}

/// Queries whether exception backtrace recording is currently enabled (`<caml/printexc.h>`).
///
/// # Arguments
/// * `unit` - `Val_unit`.
///
/// # Returns
/// `Val_true` or `Val_false`.
///
/// # Safety
/// Safe on an attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_backtrace_status(unit: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_backtrace_status", &[unit])
}

/// Captures the last raised exception's raw PC backtrace (`<caml/printexc.h>`).
///
/// # Arguments
/// * `unit` - `Val_unit`.
///
/// # Returns
/// `Printexc.raw_backtrace` array `value`.
///
/// # Safety
/// Safe on an attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_get_exception_raw_backtrace(unit: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_get_exception_raw_backtrace", &[unit])
}

/// Captures up to `max_frames` native frames of the active callstack (`<caml/printexc.h>`).
///
/// # Arguments
/// * `max_frames` - Tagged `Val_int(n)` maximum depth.
///
/// # Returns
/// `Printexc.raw_backtrace` array `value`.
///
/// # Safety
/// Safe on an attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_get_current_callstack(max_frames: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_get_current_callstack", &[max_frames])
}

/// Triggers a synchronous minor GC collection (`<caml/gc_ctrl.h>`).
///
/// # Arguments
/// * `unit` - `Val_unit`.
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Safe on an attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_gc_minor(unit: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_gc_minor", &[unit])
}

/// Completes a major GC cycle (`<caml/gc_ctrl.h>`).
///
/// # Arguments
/// * `unit` - `Val_unit`.
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Safe on an attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_gc_major(unit: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_gc_major", &[unit])
}

/// Runs a complete synchronous full major GC cycle (`<caml/gc_ctrl.h>`).
///
/// # Arguments
/// * `unit` - `Val_unit`.
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Safe on an attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_gc_full_major(unit: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_gc_full_major", &[unit])
}

/// Runs full major GC plus evacuating `BiBOP` slab compaction (`<caml/gc_ctrl.h>`).
///
/// # Arguments
/// * `unit` - `Val_unit`.
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Safe on an attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_gc_compaction(unit: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_gc_compaction", &[unit])
}

/// Advances the major GC by `work` units (`<caml/gc_ctrl.h>`).
///
/// # Arguments
/// * `work` - Tagged `Val_int(n)` budget.
///
/// # Returns
/// Tagged `Val_int(remaining)` budget.
///
/// # Safety
/// Safe on an attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_gc_major_slice(work: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_gc_major_slice", &[work])
}

/// Returns `(minor_words, promoted_words, major_words)` (`<caml/gc_ctrl.h>`).
///
/// # Arguments
/// * `unit` - `Val_unit`.
///
/// # Returns
/// 3-tuple of boxed `Double_tag` floats.
///
/// # Safety
/// Safe on an attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_gc_counters(unit: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_gc_counters", &[unit])
}

/// Returns an accurate 17-field `Gc.stat` record (`<caml/gc_ctrl.h>`).
///
/// # Arguments
/// * `unit` - `Val_unit`.
///
/// # Returns
/// 17-field `Gc.stat` record `value`.
///
/// # Safety
/// Safe on an attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_gc_stat(unit: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_gc_stat", &[unit])
}

/// Returns a cached 17-field `Gc.stat` snapshot without heap traversal (`<caml/gc_ctrl.h>`).
///
/// # Arguments
/// * `unit` - `Val_unit`.
///
/// # Returns
/// 17-field `Gc.stat` record `value`.
///
/// # Safety
/// Safe on an attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_gc_quick_stat(unit: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_gc_quick_stat", &[unit])
}

/// Returns the active 11-field `Gc.control` configuration record (`<caml/gc_ctrl.h>`).
///
/// # Arguments
/// * `unit` - `Val_unit`.
///
/// # Returns
/// 11-field `Gc.control` record `value`.
///
/// # Safety
/// Safe on an attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_gc_get(unit: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_gc_get", &[unit])
}

/// Applies updated `Gc.control` parameters from `ctrl` (`<caml/gc_ctrl.h>`).
///
/// # Arguments
/// * `ctrl` - 11-field `Gc.control` record `value`.
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Caller must pass a valid 11-field `Gc.control` record `value`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_gc_set(ctrl: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_gc_set", &[ctrl])
}

/// Raises `Sys_error("<arg>: <strerror>")` or `Sys_error("<strerror>")` (`<caml/sys.h>`).
///
/// # Arguments
/// * `arg` - Optional OCaml `String_tag` prefix or `Nothing` (`0`).
///
/// # Safety
/// Must be called inside an active OCaml exception trap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_sys_error(arg: CamlValue) -> ! {
    let os_msg = std::io::Error::last_os_error().to_string();
    let arg_rv = from_c_val(arg);
    // SAFETY: `string_bytes` validates `is_block()` and `BlockTag::String`.
    let full = match unsafe { arg_rv.string_bytes() } {
        Ok(prefix) if !prefix.is_empty() => {
            format!("{}: {os_msg}", String::from_utf8_lossy(prefix))
        }
        _ => os_msg,
    };
    // SAFETY: Allocating diagnostic string and unwinding via `caml_raise_sys_error`.
    unsafe {
        let msg_val = caml_alloc_initialized_string(
            u64::try_from(full.len()).unwrap_or(0),
            full.as_ptr().cast::<c_char>(),
        );
        caml_raise_sys_error(msg_val)
    }
}

/// Raises the runtime `__olang_sys_exit` unwind packet carrying `retcode_v` (`<caml/sys.h>`).
///
/// # Arguments
/// * `retcode_v` - Tagged `Val_int(code)` exit status.
///
/// # Safety
/// Must be called inside an active OCaml exception trap or `@olang_rt_run_main`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_sys_exit(retcode_v: CamlValue) -> ! {
    let pkt = alloc_exn_packet_named("__olang_sys_exit", &[from_c_val(retcode_v).raw()]);
    // SAFETY: Unwinding across active exception trap.
    unsafe { raise_raw_bucket_noreturn(pkt.raw()) }
}

/// Returns `(executable_name, argv_array)` (`<caml/sys.h>`).
///
/// # Arguments
/// * `unit` - `Val_unit`.
///
/// # Returns
/// 2-tuple `(string, string array)` `value`.
///
/// # Safety
/// Safe on an attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_sys_get_argv(unit: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_sys_get_argv", &[unit])
}

/// Looks up environment variable `var_name`, raising `Not_found` when unset (`<caml/sys.h>`).
///
/// # Arguments
/// * `var_name` - OCaml `String_tag` variable name.
///
/// # Returns
/// OCaml `String_tag` environment value.
///
/// # Safety
/// Must be called inside an active OCaml exception trap with valid `var_name`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_sys_getenv(var_name: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_sys_getenv", &[var_name])
}

/// Transcodes NUL-terminated UTF-8 string `s` into a `caml_stat_alloc` NUL-terminated UTF-16 buffer (`<caml/winsupport.h>`).
///
/// # Arguments
/// * `s` - NUL-terminated UTF-8 C string (`NULL` encodes `""`).
///
/// # Returns
/// Newly allocated `*mut u16` UTF-16 buffer freeable via `caml_stat_free`.
///
/// # Safety
/// Caller must pass `NULL` or a valid NUL-terminated C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_stat_strdup_to_utf16(s: *const c_char) -> *mut u16 {
    // SAFETY: `s` is `NULL` or NUL-terminated.
    let utf8 = String::from_utf8_lossy(unsafe { c_str_bytes(s) });
    let mut units: Vec<u16> = utf8.encode_utf16().collect();
    units.push(0);
    let byte_len = u64::try_from(units.len().saturating_mul(2)).unwrap_or(2);
    // SAFETY: Allocating `units.len() * 2` bytes via `caml_stat_alloc`.
    let dst = unsafe { caml_stat_alloc(byte_len) }.cast::<u16>();
    // SAFETY: `dst` has `units.len()` writable `u16` slots.
    unsafe { ptr::copy_nonoverlapping(units.as_ptr(), dst, units.len()) };
    dst
}

/// Transcodes NUL-terminated UTF-16 buffer `ws` into a freshly allocated UTF-8 OCaml `string` (`<caml/winsupport.h>`).
///
/// # Arguments
/// * `ws` - NUL-terminated UTF-16 pointer (`NULL` returns `""`).
///
/// # Returns
/// Newly allocated OCaml `String_tag` `value`.
///
/// # Safety
/// Caller must pass `NULL` or a NUL-terminated UTF-16 `u16` sequence.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_copy_string_of_utf16(ws: *const u16) -> CamlValue {
    if ws.is_null() {
        // SAFETY: Allocating empty OCaml string `""`.
        return unsafe { caml_alloc_initialized_string(0, ptr::null()) };
    }
    let mut len = 0_usize;
    // SAFETY: Caller guarantees `ws` is NUL-terminated.
    while unsafe { ws.add(len).read_unaligned() != 0 } {
        len = len.saturating_add(1);
    }
    let mut units = Vec::with_capacity(len);
    for idx in 0..len {
        // SAFETY: `idx < len` before trailing `0` code unit.
        units.push(unsafe { ws.add(idx).read_unaligned() });
    }
    let decoded = String::from_utf16_lossy(&units);
    // SAFETY: Copying `decoded` UTF-8 bytes into an OCaml `String_tag` block.
    unsafe {
        caml_alloc_initialized_string(
            u64::try_from(decoded.len()).unwrap_or(0),
            decoded.as_ptr().cast::<c_char>(),
        )
    }
}

/// Maps a Win32 `GetLastError()` code `win_err` to a POSIX-compatible `errno` (`<caml/winsupport.h>`).
///
/// # Arguments
/// * `win_err` - Unsigned 32-bit Win32 system error code.
///
/// # Returns
/// Corresponding POSIX `errno` integer (`0` when `win_err == 0`).
#[unsafe(no_mangle)]
pub const extern "C" fn caml_win32_maperr(win_err: u32) -> i32 {
    match win_err {
        0 => 0,
        2 | 3 => 2,      // ERROR_FILE_NOT_FOUND / PATH_NOT_FOUND -> ENOENT
        5 => 13,         // ERROR_ACCESS_DENIED -> EACCES
        6 => 9,          // ERROR_INVALID_HANDLE -> EBADF
        8 | 14 => 12,    // ERROR_NOT_ENOUGH_MEMORY / OUTOFMEMORY -> ENOMEM
        17 => 18,        // ERROR_NOT_SAME_DEVICE -> EXDEV
        32 | 33 => 16,   // ERROR_SHARING_VIOLATION / LOCK_VIOLATION -> EBUSY
        80 | 183 => 17,  // ERROR_FILE_EXISTS / ALREADY_EXISTS -> EEXIST
        109 | 232 => 32, // ERROR_BROKEN_PIPE / NO_DATA -> EPIPE
        145 => 39,       // ERROR_DIR_NOT_EMPTY -> ENOTEMPTY
        10035 => 11,     // WSAEWOULDBLOCK -> EAGAIN
        10048 => 48,     // WSAEADDRINUSE -> EADDRINUSE
        10060 => 60,     // WSAETIMEDOUT -> ETIMEDOUT
        10061 => 61,     // WSAECONNREFUSED -> ECONNREFUSED
        _ => 22,         // fallback -> EINVAL
    }
}

/// Allocates an OCaml `string` from NUL-terminated OS string `s_os` (`<caml/osdeps.h>`).
///
/// # Arguments
/// * `s_os` - NUL-terminated `*const CamlCharOs` (`NULL` returns `""`).
///
/// # Returns
/// Newly allocated OCaml `String_tag` `value`.
///
/// # Safety
/// Caller must pass `NULL` or a valid NUL-terminated OS string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_copy_string_of_os(s_os: *const CamlCharOs) -> CamlValue {
    #[cfg(windows)]
    {
        // SAFETY: `CamlCharOs` is `u16` on Windows.
        unsafe { caml_copy_string_of_utf16(s_os) }
    }
    #[cfg(not(windows))]
    {
        // SAFETY: `CamlCharOs` is `c_char` on POSIX.
        unsafe { caml_copy_string(s_os) }
    }
}

/// Duplicates NUL-terminated OS string `s_os` onto the `caml_stat_*` allocator (`<caml/osdeps.h>`).
///
/// # Arguments
/// * `s_os` - NUL-terminated `*const CamlCharOs` (`NULL` duplicates `""`).
///
/// # Returns
/// Newly allocated `*mut CamlCharOs` buffer freeable via `caml_stat_free`.
///
/// # Safety
/// Caller must pass `NULL` or a valid NUL-terminated OS string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_stat_strdup_os(s_os: *const CamlCharOs) -> *mut CamlCharOs {
    #[cfg(windows)]
    {
        // SAFETY: Round-tripping UTF-16 `s_os` onto a `caml_stat_alloc` UTF-16 buffer.
        let ocaml_s = unsafe { caml_copy_string_of_utf16(s_os) };
        let rv = from_c_val(ocaml_s);
        let bytes = unsafe { rv.string_bytes() }.unwrap_or(b"");
        let mut nul_utf8 = Vec::with_capacity(bytes.len().saturating_add(1));
        nul_utf8.extend_from_slice(bytes);
        nul_utf8.push(0);
        unsafe { caml_stat_strdup_to_utf16(nul_utf8.as_ptr().cast::<c_char>()) }
    }
    #[cfg(not(windows))]
    {
        // SAFETY: `CamlCharOs` is `c_char` on POSIX.
        unsafe { caml_stat_strdup(s_os) }
    }
}

/// Reports whether `Runtime_events` ring emission is currently active (`<caml/runtime_events.h>`).
///
/// # Returns
/// `1` when active and unpaused, `0` otherwise.
#[unsafe(no_mangle)]
pub extern "C" fn caml_runtime_events_are_active() -> i32 {
    i32::from(is_runtime_events_active_fast())
}

/// Reads the runtime's monotonic nanosecond timestamp (`<caml/runtime_events.h>`).
///
/// # Returns
/// Monotonic nanosecond counter (`u64`).
#[unsafe(no_mangle)]
pub extern "C" fn caml_runtime_events_current_timestamp() -> u64 {
    monotonic_now_ns()
}

/// Table mapping POSIX `errno` codes to `stdlib/unix.ml` `Unix.error` constructor ordinals.
#[cfg(unix)]
const POSIX_UNIX_ERROR_ORDINALS: &[(i32, i64)] = &[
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

/// Encodes a POSIX `errcode` into OCaml `Unix.error` (`stdlib/unix.ml` ordinal `0..=67` or `EUNKNOWNERR(errcode)`).
///
/// # Arguments
/// * `errcode` - POSIX `errno` integer.
///
/// # Returns
/// Tagged `Unix.error` [`RuntimeValue`].
#[must_use]
pub fn encode_unix_error_variant(errcode: i32) -> RuntimeValue {
    #[cfg(unix)]
    let ord_opt = POSIX_UNIX_ERROR_ORDINALS
        .iter()
        .find_map(|&(code, ord)| (code == errcode).then_some(ord));
    #[cfg(not(unix))]
    let ord_opt: Option<i64> = (errcode == 2).then_some(20);
    if let Some(ord) = ord_opt {
        return RuntimeValue::from_i64_wrapping(ord);
    }
    let tagged_code = RuntimeValue::from_i64_wrapping(i64::from(errcode));
    alloc_block_with_fill_or_raise(
        1,
        0,
        tagged_code.raw(),
        AllocTarget::MajorOnly,
        memprof::MemprofAllocSource::Normal,
    )
}

/// Raises `Unix.Unix_error(err, cmdname, cmdarg)` with explicit `errcode` (`<caml/unixsupport.h>`).
///
/// # Arguments
/// * `errcode` - POSIX `errno` integer code.
/// * `cmdname` - NUL-terminated system-call name (`NULL` encodes `""`).
/// * `cmdarg` - Optional OCaml `String_tag` argument or `Nothing` (`0`).
///
/// # Safety
/// Must be called inside an active OCaml exception trap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn unix_error(errcode: i32, cmdname: *const c_char, cmdarg: CamlValue) -> ! {
    let err_rv = encode_unix_error_variant(errcode);
    // SAFETY: `cmdname` is `NULL` or NUL-terminated.
    let cmd_c = unsafe { caml_copy_string(cmdname) };
    let arg_rv = from_c_val(cmdarg);
    // SAFETY: Checking whether `cmdarg` is a valid `String_tag` block (`Nothing == 0` falls back to `""`).
    let arg_c = if unsafe { arg_rv.string_bytes() }.is_ok() {
        cmdarg
    } else {
        // SAFETY: Allocating `""`.
        unsafe { caml_alloc_initialized_string(0, ptr::null()) }
    };
    let pkt = alloc_exn_packet_named(
        "Unix.Unix_error",
        &[
            err_rv.raw(),
            from_c_val(cmd_c).raw(),
            from_c_val(arg_c).raw(),
        ],
    );
    // SAFETY: Unwinding across active exception trap.
    unsafe { raise_raw_bucket_noreturn(pkt.raw()) }
}

/// Raises `Unix.Unix_error` using the thread's current OS `errno` (`<caml/unixsupport.h>`).
///
/// # Arguments
/// * `cmdname` - NUL-terminated system-call name.
/// * `cmdarg` - Optional OCaml `String_tag` argument or `Nothing` (`0`).
///
/// # Safety
/// Must be called inside an active OCaml exception trap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn uerror(cmdname: *const c_char, cmdarg: CamlValue) -> ! {
    let code = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
    // SAFETY: Delegating to `unix_error`.
    unsafe { unix_error(code, cmdname, cmdarg) }
}

/// Encodes an `ADDR_INET(inet_addr, port)` block `rv` into IPv4 or IPv6 POSIX `*saddr` and `*slen`.
///
/// # Arguments
/// * `rv` - Live 2-field `ADDR_INET` block [`RuntimeValue`].
/// * `saddr` - Non-null destination `sock_addr_union *` buffer.
/// * `slen` - Non-null output `*mut CamlSocklenParam`.
///
/// # Safety
/// Caller must guarantee `saddr` has `sizeof(sockaddr_storage)` writable bytes and `slen` is writable.
#[cfg(unix)]
unsafe fn write_inet_sockaddr(rv: RuntimeValue, saddr: *mut c_void, slen: *mut CamlSocklenParam) {
    // SAFETY: Reading `inet_addr` string and `port` integer from `ADDR_INET`.
    let ip_rv = or_raise_invalid_arg(unsafe { rv.read_field(0) });
    let port_rv = or_raise_invalid_arg(unsafe { rv.read_field(1) });
    let ip_bytes = or_raise_invalid_arg(unsafe { ip_rv.string_bytes() });
    let raw_port = or_raise_invalid_arg(port_rv.to_int63()).raw();
    let be_port = u16::try_from(raw_port.clamp(0, 65_535))
        .unwrap_or(0)
        .to_be();
    if let Ok(v4) = <[u8; 4]>::try_from(ip_bytes) {
        // SAFETY: Zeroed `sockaddr_in` is valid POD.
        let mut sin: libc::sockaddr_in = unsafe { core::mem::zeroed() };
        sin.sin_family = libc::sa_family_t::try_from(libc::AF_INET).unwrap_or(2);
        sin.sin_port = be_port;
        sin.sin_addr.s_addr = u32::from_ne_bytes(v4);
        // SAFETY: Writing `sockaddr_in` into `saddr` and its size into `slen`.
        unsafe {
            saddr.cast::<libc::sockaddr_in>().write_unaligned(sin);
            slen.write(CamlSocklenParam::try_from(size_of::<libc::sockaddr_in>()).unwrap_or(0));
        }
    } else if let Ok(v6) = <[u8; 16]>::try_from(ip_bytes) {
        // SAFETY: Zeroed `sockaddr_in6` is valid POD.
        let mut sin6: libc::sockaddr_in6 = unsafe { core::mem::zeroed() };
        sin6.sin6_family = libc::sa_family_t::try_from(libc::AF_INET6).unwrap_or(30);
        sin6.sin6_port = be_port;
        sin6.sin6_addr.s6_addr = v6;
        // SAFETY: Writing `sockaddr_in6` into `saddr` and its size into `slen`.
        unsafe {
            saddr.cast::<libc::sockaddr_in6>().write_unaligned(sin6);
            slen.write(CamlSocklenParam::try_from(size_of::<libc::sockaddr_in6>()).unwrap_or(0));
        }
    } else {
        raise_named_with_rust_str(
            "Invalid_argument",
            "caml_unix_get_sockaddr: inet_addr must be 4 or 16 bytes",
        );
    }
}

/// Decodes OCaml `Unix.sockaddr` `vaddr` into OS `*saddr` and `*slen` (`<caml/socketaddr.h>`).
///
/// # Arguments
/// * `vaddr` - OCaml `ADDR_UNIX(path)` (tag `0`) or `ADDR_INET(inet_addr, port)` (tag `1`) `value`.
/// * `saddr` - Non-null destination `*mut c_void` (`union sock_addr_union *`, >= `sizeof(sockaddr_storage)` bytes).
/// * `slen` - Non-null output `*mut CamlSocklenParam`.
///
/// # Safety
/// Caller must pass valid `vaddr`, writable `sock_addr_union` storage at `saddr`, and writable `slen`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_unix_get_sockaddr(
    vaddr: CamlValue,
    saddr: *mut c_void,
    slen: *mut CamlSocklenParam,
) {
    if saddr.is_null() || slen.is_null() {
        raise_named_with_rust_str("Invalid_argument", "caml_unix_get_sockaddr: null output");
    }
    #[cfg(unix)]
    {
        let rv = from_c_val(vaddr);
        // SAFETY: Validating `vaddr` header tag.
        let hdr = or_raise_invalid_arg(unsafe { rv.read_header() });
        // SAFETY: Zeroing destination `sockaddr_storage` before populating family/address fields.
        unsafe { ptr::write_bytes(saddr.cast::<u8>(), 0, size_of::<libc::sockaddr_storage>()) };
        match hdr.tag.to_byte() {
            0 => {
                // SAFETY: Reading `path` string from `ADDR_UNIX`.
                let path_rv = or_raise_invalid_arg(unsafe { rv.read_field(0) });
                let path_bytes = or_raise_invalid_arg(unsafe { path_rv.string_bytes() });
                // SAFETY: Zeroed `sockaddr_un` is valid POD.
                let mut sun: libc::sockaddr_un = unsafe { core::mem::zeroed() };
                if path_bytes.len() >= sun.sun_path.len() {
                    // SAFETY: Raising `ENAMETOOLONG` across active exception trap.
                    unsafe { unix_error(libc::ENAMETOOLONG, c"get_sockaddr".as_ptr(), 0) };
                }
                sun.sun_family = libc::sa_family_t::try_from(libc::AF_UNIX).unwrap_or(1);
                // SAFETY: `path_bytes.len() < sun.sun_path.len()`.
                unsafe {
                    ptr::copy_nonoverlapping(
                        path_bytes.as_ptr(),
                        sun.sun_path.as_mut_ptr().cast::<u8>(),
                        path_bytes.len(),
                    );
                    saddr.cast::<libc::sockaddr_un>().write_unaligned(sun);
                    slen.write(
                        CamlSocklenParam::try_from(size_of::<libc::sockaddr_un>()).unwrap_or(0),
                    );
                }
            }
            // SAFETY: Delegating `ADDR_INET` decoding to `write_inet_sockaddr`.
            1 => unsafe { write_inet_sockaddr(rv, saddr, slen) },
            _ => raise_named_with_rust_str(
                "Invalid_argument",
                "caml_unix_get_sockaddr: invalid sockaddr tag",
            ),
        }
    }
    #[cfg(not(unix))]
    {
        let _ = vaddr;
        unsafe { slen.write(0) };
    }
}

/// Allocates an OCaml `Unix.sockaddr` from OS `*saddr` of `slen` bytes (`<caml/socketaddr.h>`).
///
/// # Arguments
/// * `saddr` - Non-null `*const c_void` (`const union sock_addr_union *`).
/// * `slen` - Byte length of `*saddr`.
/// * `close_on_error` - Optional file descriptor closed before raising on error (`< 0` if none).
///
/// # Returns
/// Newly allocated `ADDR_UNIX(path)` or `ADDR_INET(inet_addr, port)` `value`.
///
/// # Safety
/// Caller must pass at least `slen` readable bytes at `saddr`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_unix_alloc_sockaddr(
    saddr: *const c_void,
    slen: CamlSocklenParam,
    close_on_error: i32,
) -> CamlValue {
    if saddr.is_null() || slen == 0 {
        #[cfg(unix)]
        if close_on_error >= 0 {
            // SAFETY: Closing caller-owned error fd before raising.
            let _ = unsafe { libc::close(close_on_error) };
        }
        #[cfg(not(unix))]
        let _ = close_on_error;
        raise_named_with_rust_str("Invalid_argument", "caml_unix_alloc_sockaddr: empty saddr");
    }
    #[cfg(unix)]
    {
        // SAFETY: Reading `sa_family` from non-null `sockaddr` header.
        let fam = i32::from(unsafe { (*saddr.cast::<libc::sockaddr>()).sa_family });
        if fam == libc::AF_UNIX {
            // SAFETY: `saddr` holds a `sockaddr_un`.
            let sun = unsafe { saddr.cast::<libc::sockaddr_un>().read_unaligned() };
            let raw_path: &[u8] = unsafe {
                core::slice::from_raw_parts(sun.sun_path.as_ptr().cast::<u8>(), sun.sun_path.len())
            };
            let nul_pos = raw_path
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(raw_path.len());
            let path_val = unsafe {
                caml_alloc_initialized_string(
                    u64::try_from(nul_pos).unwrap_or(0),
                    raw_path.as_ptr().cast::<c_char>(),
                )
            };
            return unsafe { caml_alloc_1(0, path_val) };
        }
        if fam == libc::AF_INET {
            // SAFETY: `saddr` holds a `sockaddr_in`.
            let sin = unsafe { saddr.cast::<libc::sockaddr_in>().read_unaligned() };
            let ip_bytes = sin.sin_addr.s_addr.to_ne_bytes();
            let ip_val =
                unsafe { caml_alloc_initialized_string(4, ip_bytes.as_ptr().cast::<c_char>()) };
            let port_val = to_c_val(RuntimeValue::from_i64_wrapping(i64::from(u16::from_be(
                sin.sin_port,
            ))));
            return unsafe { caml_alloc_2(1, ip_val, port_val) };
        }
        if fam == libc::AF_INET6 {
            // SAFETY: `saddr` holds a `sockaddr_in6`.
            let sin6 = unsafe { saddr.cast::<libc::sockaddr_in6>().read_unaligned() };
            let ip_val = unsafe {
                caml_alloc_initialized_string(16, sin6.sin6_addr.s6_addr.as_ptr().cast::<c_char>())
            };
            let port_val = to_c_val(RuntimeValue::from_i64_wrapping(i64::from(u16::from_be(
                sin6.sin6_port,
            ))));
            return unsafe { caml_alloc_2(1, ip_val, port_val) };
        }
        if close_on_error >= 0 {
            let _ = unsafe { libc::close(close_on_error) };
        }
        unsafe { unix_error(libc::EAFNOSUPPORT, c"alloc_sockaddr".as_ptr(), 0) }
    }
    #[cfg(not(unix))]
    {
        raise_named_with_rust_str("Invalid_argument", "caml_unix_alloc_sockaddr: unsupported")
    }
}
