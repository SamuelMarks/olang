// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `PosixExtKernelHooks`, host POSIX `termios` translation, C-string array readers, and credential dispatch.

use crate::ffi::or_raise_invalid_arg;
#[cfg(unix)]
use crate::ffi::unix_ops::{
    alloc_str_rv, raise_unix_errno, raise_unix_ordinal, ucstr_arg, ui32, ui64, urv,
};
use crate::ffi::unix_ops::{alloc_tuple_or_adt, errno_to_unix_error_rv, tag_int};
use crate::value::RuntimeValue;
#[cfg(unix)]
use olang_ports::unix_sys::{TerminalFlowAction, TerminalFlushQueue, TerminalWhenAction};
use olang_types::ocaml_abi::OcamlInt63;
#[cfg(unix)]
use std::ffi::{CStr, c_char, c_int};
#[cfg(unix)]
use std::ptr;
#[cfg(unix)]
use std::sync::{Mutex, OnceLock};

#[cfg(not(unix))]
use super::global_win32_unix_bridge;
#[cfg(unix)]
use super::posix_db_timers_net::{
    dispatch_posix_itimer_and_fs, dispatch_posix_netdb, dispatch_posix_sockopts_and_sigwait,
    exec_posix_getgr, exec_posix_getgroups, exec_posix_getpw,
};
#[cfg(unix)]
use super::{
    OcamlTerminalIoRecord, decode_terminal_flow, decode_terminal_flush, decode_terminal_when,
    raise_not_found,
};

/// Encodes `Option<i32>` into OCaml `int option` (`None` = `Val_int(0)`, `Some n` = `Structured(0)` `[Val_int(n)]`).
///
/// # Arguments
/// * `opt` - Optional 32-bit integer.
///
/// # Returns
/// Raw signed `i64` `RuntimeValue` word.
#[must_use]
pub fn encode_int_option_bits(opt: Option<i32>) -> i64 {
    opt.map_or_else(
        || tag_int(0),
        |n| {
            alloc_tuple_or_adt(0, &[RuntimeValue::from_i64_wrapping(i64::from(n)).raw()])
                .raw()
                .cast_signed()
        },
    )
}

/// Decodes an OCaml `int option` [`RuntimeValue`] into `Option<i32>`.
///
/// # Arguments
/// * `rv` - OCaml `int option` [`RuntimeValue`].
///
/// # Returns
/// `Some(val)` for `Some`, or `None` for `None`.
#[must_use]
pub fn decode_int_option_rv(rv: RuntimeValue) -> Option<i32> {
    if !rv.is_block() {
        return None;
    }
    // SAFETY: `Some n` is a 1-field `Structured(0)` block.
    let inner = or_raise_invalid_arg(unsafe { rv.read_field(0) });
    let raw = inner.to_int63().map_or(0, OcamlInt63::raw);
    Some(i32::try_from(raw).unwrap_or(0))
}

/// Encodes `Option<i32>` OS `errno` into OCaml `Unix.error option` (`None` when `None` or `Some(0)`).
///
/// # Arguments
/// * `err_opt` - Optional raw OS `errno` value.
///
/// # Returns
/// Raw signed `i64` `RuntimeValue` word.
#[must_use]
pub fn encode_unix_error_option_bits(err_opt: Option<i32>) -> i64 {
    match err_opt {
        None | Some(0) => tag_int(0),
        Some(errno) => {
            let err_rv = errno_to_unix_error_rv(errno);
            alloc_tuple_or_adt(0, &[err_rv.raw()]).raw().cast_signed()
        }
    }
}

// ============================================================================
// Live POSIX kernel hooks & syscalls (`#[cfg(unix)]`)
// ============================================================================

/// Injectable low-level POSIX syscall function table keeping privileged and TTY syscalls 100% testable.
#[cfg(unix)]
#[derive(Clone, Copy, Debug)]
pub struct PosixExtKernelHooks {
    /// `tcgetattr(fd, tio_out)` hook returning `0` on success or `-1` on error.
    pub raw_tcgetattr: unsafe fn(c_int, *mut libc::termios) -> c_int,
    /// `tcsetattr(fd, action, tio)` hook returning `0` on success or `-1` on error.
    pub raw_tcsetattr: unsafe fn(c_int, c_int, *const libc::termios) -> c_int,
    /// `tcsendbreak(fd, duration)` hook returning `0` on success or `-1` on error.
    pub raw_tcsendbreak: unsafe fn(c_int, c_int) -> c_int,
    /// `tcdrain(fd)` hook returning `0` on success or `-1` on error.
    pub raw_tcdrain: unsafe fn(c_int) -> c_int,
    /// `tcflush(fd, queue)` hook returning `0` on success or `-1` on error.
    pub raw_tcflush: unsafe fn(c_int, c_int) -> c_int,
    /// `tcflow(fd, action)` hook returning `0` on success or `-1` on error.
    pub raw_tcflow: unsafe fn(c_int, c_int) -> c_int,
    /// `initgroups(user, base_gid)` hook returning `0` on success or `-1` on error.
    pub raw_initgroups: unsafe fn(*const c_char, u32) -> c_int,
    /// `setuid(uid)` hook returning `0` on success or `-1` on error.
    pub raw_setuid: unsafe fn(u32) -> c_int,
    /// `setgid(gid)` hook returning `0` on success or `-1` on error.
    pub raw_setgid: unsafe fn(u32) -> c_int,
    /// `setsid()` hook returning session ID `>= 0` or `-1` on error.
    pub raw_setsid: unsafe fn() -> c_int,
    /// `chroot(path)` hook returning `0` on success or `-1` on error.
    pub raw_chroot: unsafe fn(*const c_char) -> c_int,
    /// `getlogin()` hook returning nullable NUL-terminated login string.
    pub raw_getlogin: unsafe fn() -> *const c_char,
    /// `getgroups(cap, list_out)` hook returning group count `>= 0` or `-1` on error.
    pub raw_getgroups: unsafe fn(c_int, *mut u32) -> c_int,
    /// `sigwait(set, sig_out)` hook returning `0` on success or positive `errno` on error.
    pub raw_sigwait: unsafe fn(*const libc::sigset_t, *mut c_int) -> c_int,
    /// `getaddrinfo(node, service, hints, res_out)` hook returning `0` on success or `EAI_*` on error.
    pub raw_getaddrinfo: unsafe fn(
        *const c_char,
        *const c_char,
        *const libc::addrinfo,
        *mut *mut libc::addrinfo,
    ) -> c_int,
    /// `getnameinfo(sa, salen, host, hostlen, serv, servlen, flags)` hook returning `0` on success.
    pub raw_getnameinfo: unsafe fn(
        *const libc::sockaddr,
        libc::socklen_t,
        *mut c_char,
        libc::socklen_t,
        *mut c_char,
        libc::socklen_t,
        c_int,
    ) -> c_int,
}

/// Calls `libc::tcgetattr` directly without branching.
///
/// # Arguments
/// * `fd` - Open file descriptor.
/// * `tio` - Output `*mut libc::termios`.
///
/// # Returns
/// Raw POSIX status code.
///
/// # Safety
/// `tio` must be a valid writable pointer to `libc::termios`.
#[cfg(unix)]
unsafe fn host_tcgetattr(fd: c_int, tio: *mut libc::termios) -> c_int {
    // SAFETY: Caller passes a valid writable `libc::termios` pointer.
    unsafe { libc::tcgetattr(fd, tio) }
}

/// Calls `libc::tcsetattr` directly without branching.
///
/// # Arguments
/// * `fd` - Open file descriptor.
/// * `act` - `TCSANOW` / `TCSADRAIN` / `TCSAFLUSH`.
/// * `tio` - Input `*const libc::termios`.
///
/// # Returns
/// Raw POSIX status code.
///
/// # Safety
/// `tio` must be a valid readable pointer to `libc::termios`.
#[cfg(unix)]
unsafe fn host_tcsetattr(fd: c_int, act: c_int, tio: *const libc::termios) -> c_int {
    // SAFETY: Caller passes a valid readable `libc::termios` pointer.
    unsafe { libc::tcsetattr(fd, act, tio) }
}

/// Calls `libc::tcsendbreak` directly without branching.
///
/// # Arguments
/// * `fd` - Open file descriptor.
/// * `dur` - Break pulse duration parameter.
///
/// # Returns
/// Raw POSIX status code.
///
/// # Safety
/// Safe for any integer `fd` and `dur`.
#[cfg(unix)]
unsafe fn host_tcsendbreak(fd: c_int, dur: c_int) -> c_int {
    // SAFETY: `libc::tcsendbreak` is safe for any integer descriptor.
    unsafe { libc::tcsendbreak(fd, dur) }
}

/// Calls `libc::tcdrain` directly without branching.
///
/// # Arguments
/// * `fd` - Open file descriptor.
///
/// # Returns
/// Raw POSIX status code.
///
/// # Safety
/// Safe for any integer `fd`.
#[cfg(unix)]
unsafe fn host_tcdrain(fd: c_int) -> c_int {
    // SAFETY: `libc::tcdrain` is safe for any integer descriptor.
    unsafe { libc::tcdrain(fd) }
}

/// Calls `libc::tcflush` directly without branching.
///
/// # Arguments
/// * `fd` - Open file descriptor.
/// * `q` - `TCIFLUSH` / `TCOFLUSH` / `TCIOFLUSH`.
///
/// # Returns
/// Raw POSIX status code.
///
/// # Safety
/// Safe for any integer `fd` and queue selector `q`.
#[cfg(unix)]
unsafe fn host_tcflush(fd: c_int, q: c_int) -> c_int {
    // SAFETY: `libc::tcflush` is safe for any `(fd, q)`.
    unsafe { libc::tcflush(fd, q) }
}

/// Calls `libc::tcflow` directly without branching.
///
/// # Arguments
/// * `fd` - Open file descriptor.
/// * `act` - `TCOOFF` / `TCOON` / `TCIOFF` / `TCION`.
///
/// # Returns
/// Raw POSIX status code.
///
/// # Safety
/// Safe for any integer `fd` and flow action `act`.
#[cfg(unix)]
unsafe fn host_tcflow(fd: c_int, act: c_int) -> c_int {
    // SAFETY: `libc::tcflow` is safe for any `(fd, act)`.
    unsafe { libc::tcflow(fd, act) }
}

/// Calls `libc::initgroups` directly without branching.
///
/// # Arguments
/// * `user` - NUL-terminated C username pointer.
/// * `gid` - Numeric base group ID.
///
/// # Returns
/// Raw POSIX status code.
///
/// # Safety
/// `user` must point to a valid NUL-terminated C string.
#[cfg(unix)]
unsafe fn host_initgroups(user: *const c_char, gid: u32) -> c_int {
    #[cfg(target_vendor = "apple")]
    let raw_gid: c_int = gid.cast_signed();
    #[cfg(not(target_vendor = "apple"))]
    let raw_gid: libc::gid_t = gid;
    // SAFETY: Caller passes a valid NUL-terminated `user`.
    unsafe { libc::initgroups(user, raw_gid) }
}

/// Calls `libc::setuid` directly without branching.
///
/// # Arguments
/// * `uid` - Target numeric user ID.
///
/// # Returns
/// Raw POSIX status code.
///
/// # Safety
/// Safe for any `uid_t` integer.
#[cfg(unix)]
unsafe fn host_setuid(uid: u32) -> c_int {
    // SAFETY: `libc::setuid` validates privileges in the kernel.
    unsafe { libc::setuid(uid) }
}

/// Calls `libc::setgid` directly without branching.
///
/// # Arguments
/// * `gid` - Target numeric group ID.
///
/// # Returns
/// Raw POSIX status code.
///
/// # Safety
/// Safe for any `gid_t` integer.
#[cfg(unix)]
unsafe fn host_setgid(gid: u32) -> c_int {
    // SAFETY: `libc::setgid` validates privileges in the kernel.
    unsafe { libc::setgid(gid) }
}

/// Calls `libc::setsid` directly without branching.
///
/// # Returns
/// New session ID `>= 0` or `-1` on error.
///
/// # Safety
/// Safe to invoke from any POSIX process.
#[cfg(unix)]
unsafe fn host_setsid() -> c_int {
    // SAFETY: `libc::setsid` is a standard POSIX process-group syscall.
    unsafe { libc::setsid() }
}

/// Calls `libc::chroot` directly without branching.
///
/// # Arguments
/// * `path` - NUL-terminated directory path.
///
/// # Returns
/// Raw POSIX status code.
///
/// # Safety
/// `path` must point to a valid NUL-terminated C string.
#[cfg(unix)]
unsafe fn host_chroot(path: *const c_char) -> c_int {
    // SAFETY: Caller passes a valid NUL-terminated `path`.
    unsafe { libc::chroot(path) }
}

/// Calls `libc::getlogin` directly without branching.
///
/// # Returns
/// Pointer to login name string or `NULL`.
///
/// # Safety
/// Caller copies returned string under synchronization.
#[cfg(unix)]
unsafe fn host_getlogin() -> *const c_char {
    // SAFETY: Standard POSIX `getlogin` query.
    unsafe { libc::getlogin().cast_const() }
}

/// Calls `libc::getgroups` directly without branching.
///
/// # Arguments
/// * `cap` - Capacity of `list` (`0` queries total group count).
/// * `list` - Writable `*mut u32` (`gid_t`) array or `NULL`.
///
/// # Returns
/// Count of supplementary groups or `-1` on error.
///
/// # Safety
/// When `cap > 0`, `list` must have room for `cap` `u32` elements.
#[cfg(unix)]
unsafe fn host_getgroups(cap: c_int, list: *mut u32) -> c_int {
    // SAFETY: Caller passes `(0, NULL)` or `(cap, valid_slice_ptr)`.
    unsafe { libc::getgroups(cap, list) }
}

/// Calls `libc::sigwait` directly without branching.
///
/// # Arguments
/// * `set` - Signal mask to wait on.
/// * `sig` - Output signal number pointer.
///
/// # Returns
/// `0` on success or positive POSIX `errno`.
///
/// # Safety
/// `set` and `sig` must point to valid stack-allocated values.
#[cfg(unix)]
unsafe fn host_sigwait(set: *const libc::sigset_t, sig: *mut c_int) -> c_int {
    // SAFETY: Caller passes valid `sigset_t` and `c_int` pointers.
    unsafe { libc::sigwait(set, sig) }
}

/// Calls `libc::getaddrinfo` directly without branching.
///
/// # Arguments
/// * `node` - Hostname C string pointer.
/// * `service` - Nullable service C string pointer.
/// * `hints` - Address resolution hints pointer.
/// * `res` - Output `*mut *mut libc::addrinfo` pointer.
///
/// # Returns
/// `0` on success or `EAI_*` error code.
///
/// # Safety
/// Caller must pass valid `node`, `hints`, and `res` pointers.
#[cfg(unix)]
unsafe fn host_getaddrinfo(
    node: *const c_char,
    service: *const c_char,
    hints: *const libc::addrinfo,
    res: *mut *mut libc::addrinfo,
) -> c_int {
    // SAFETY: Forwarding directly to `libc::getaddrinfo`.
    unsafe { libc::getaddrinfo(node, service, hints, res) }
}

/// Calls `libc::getnameinfo` directly without branching.
///
/// # Arguments
/// * `sa` - Socket address pointer.
/// * `salen` - Socket address byte length.
/// * `host` - Output host buffer pointer.
/// * `hostlen` - Output host buffer capacity.
/// * `serv` - Nullable output service buffer pointer.
/// * `servlen` - Output service buffer capacity.
/// * `flags` - `NI_*` bitmask.
///
/// # Returns
/// `0` on success or `EAI_*` error code.
///
/// # Safety
/// Caller must pass valid `sa` and output buffer pointers matching capacities.
#[cfg(unix)]
unsafe fn host_getnameinfo(
    sa: *const libc::sockaddr,
    salen: libc::socklen_t,
    host: *mut c_char,
    hostlen: libc::socklen_t,
    serv: *mut c_char,
    servlen: libc::socklen_t,
    flags: c_int,
) -> c_int {
    // SAFETY: Forwarding directly to `libc::getnameinfo`.
    unsafe { libc::getnameinfo(sa, salen, host, hostlen, serv, servlen, flags) }
}

#[cfg(unix)]
impl Default for PosixExtKernelHooks {
    fn default() -> Self {
        Self {
            raw_tcgetattr: host_tcgetattr,
            raw_tcsetattr: host_tcsetattr,
            raw_tcsendbreak: host_tcsendbreak,
            raw_tcdrain: host_tcdrain,
            raw_tcflush: host_tcflush,
            raw_tcflow: host_tcflow,
            raw_initgroups: host_initgroups,
            raw_setuid: host_setuid,
            raw_setgid: host_setgid,
            raw_setsid: host_setsid,
            raw_chroot: host_chroot,
            raw_getlogin: host_getlogin,
            raw_getgroups: host_getgroups,
            raw_sigwait: host_sigwait,
            raw_getaddrinfo: host_getaddrinfo,
            raw_getnameinfo: host_getnameinfo,
        }
    }
}

/// Maps POSIX `speed_t` constants to integer baud rates (`0..=115_200`).
#[cfg(unix)]
const POSIX_BAUD_TABLE: &[(libc::speed_t, u32)] = &[
    (libc::B0, 0),
    (libc::B50, 50),
    (libc::B75, 75),
    (libc::B110, 110),
    (libc::B134, 134),
    (libc::B150, 150),
    (libc::B200, 200),
    (libc::B300, 300),
    (libc::B600, 600),
    (libc::B1200, 1200),
    (libc::B1800, 1800),
    (libc::B2400, 2400),
    (libc::B4800, 4800),
    (libc::B9600, 9600),
    (libc::B19200, 19_200),
    (libc::B38400, 38_400),
    (libc::B57600, 57_600),
    (libc::B115200, 115_200),
];

/// Converts a POSIX `libc::speed_t` code into an integer baud rate.
///
/// # Arguments
/// * `speed` - Raw `libc::speed_t` from `cfgetispeed` / `cfgetospeed`.
///
/// # Returns
/// Numeric baud rate (`38_400` fallback on non-standard codes).
#[cfg(unix)]
#[must_use]
pub fn speed_t_to_baud(speed: libc::speed_t) -> u32 {
    POSIX_BAUD_TABLE
        .iter()
        .find_map(|&(code, rate)| (code == speed).then_some(rate))
        .unwrap_or(38_400)
}

/// Converts an integer baud rate into its POSIX `libc::speed_t` code (`Err(EINVAL)` if unsupported).
///
/// # Arguments
/// * `baud` - Requested integer baud rate.
///
/// # Returns
/// Matching `libc::speed_t`, or `None` if `baud` is not a standard POSIX speed.
#[cfg(unix)]
#[must_use]
pub fn baud_to_speed_t(baud: u32) -> Option<libc::speed_t> {
    POSIX_BAUD_TABLE
        .iter()
        .find_map(|&(code, rate)| (rate == baud).then_some(code))
}

/// Extracts a 38-field [`OcamlTerminalIoRecord`] from a populated `libc::termios`.
///
/// # Arguments
/// * `tio` - Borrowed POSIX `libc::termios` structure.
///
/// # Returns
/// Decoded [`OcamlTerminalIoRecord`].
#[cfg(unix)]
#[must_use]
pub fn termios_to_ocaml_record(tio: &libc::termios) -> OcamlTerminalIoRecord {
    let flag_checks: [(libc::tcflag_t, libc::tcflag_t); 24] = [
        (tio.c_iflag, libc::IGNBRK),
        (tio.c_iflag, libc::BRKINT),
        (tio.c_iflag, libc::IGNPAR),
        (tio.c_iflag, libc::PARMRK),
        (tio.c_iflag, libc::INPCK),
        (tio.c_iflag, libc::ISTRIP),
        (tio.c_iflag, libc::INLCR),
        (tio.c_iflag, libc::IGNCR),
        (tio.c_iflag, libc::ICRNL),
        (tio.c_iflag, libc::IXON),
        (tio.c_iflag, libc::IXOFF),
        (tio.c_oflag, libc::OPOST),
        (tio.c_cflag, libc::CREAD),
        (tio.c_cflag, libc::PARENB),
        (tio.c_cflag, libc::PARODD),
        (tio.c_cflag, libc::HUPCL),
        (tio.c_cflag, libc::CLOCAL),
        (tio.c_lflag, libc::ISIG),
        (tio.c_lflag, libc::ICANON),
        (tio.c_lflag, libc::NOFLSH),
        (tio.c_lflag, libc::ECHO),
        (tio.c_lflag, libc::ECHOE),
        (tio.c_lflag, libc::ECHOK),
        (tio.c_lflag, libc::ECHONL),
    ];
    let mut bits = 0_u32;
    for (idx, &(word, mask)) in flag_checks.iter().enumerate() {
        if (word & mask) != 0 {
            let shift = u32::try_from(idx).unwrap_or(0);
            bits |= 1_u32.wrapping_shl(shift);
        }
    }
    let csize = match tio.c_cflag & libc::CSIZE {
        x if x == libc::CS5 => 5,
        x if x == libc::CS6 => 6,
        x if x == libc::CS7 => 7,
        _ => 8,
    };
    let cstopb = if (tio.c_cflag & libc::CSTOPB) != 0 {
        2
    } else {
        1
    };
    // SAFETY: `cfgetospeed` and `cfgetispeed` read speeds from valid `tio`.
    let (ospeed, ispeed) = unsafe {
        (
            libc::cfgetospeed(ptr::from_ref(tio)),
            libc::cfgetispeed(ptr::from_ref(tio)),
        )
    };
    let cc_at = |cc_idx: usize| -> u8 { tio.c_cc.get(cc_idx).copied().unwrap_or(0) };
    OcamlTerminalIoRecord {
        bool_flags: bits,
        c_obaud: speed_t_to_baud(ospeed),
        c_ibaud: speed_t_to_baud(ispeed),
        c_csize: csize,
        c_cstopb: cstopb,
        control_chars: [
            cc_at(libc::VINTR),
            cc_at(libc::VQUIT),
            cc_at(libc::VERASE),
            cc_at(libc::VKILL),
            cc_at(libc::VEOF),
            cc_at(libc::VEOL),
            cc_at(libc::VSTART),
            cc_at(libc::VSTOP),
        ],
        c_vmin: cc_at(libc::VMIN),
        c_vtime: cc_at(libc::VTIME),
    }
}

/// Updates the 24 boolean `c_iflag` / `c_oflag` / `c_cflag` / `c_lflag` bits on `tio` from `bool_flags`.
///
/// # Arguments
/// * `bool_flags` - 24-bit boolean mask from [`OcamlTerminalIoRecord`].
/// * `tio` - Mutable `libc::termios` updated in place.
#[cfg(unix)]
fn apply_termios_bool_flags(bool_flags: u32, tio: &mut libc::termios) {
    let set_bit = |word: &mut libc::tcflag_t, mask: libc::tcflag_t, bit_idx: u32| {
        if (bool_flags & 1_u32.wrapping_shl(bit_idx)) != 0 {
            *word |= mask;
        } else {
            *word &= !mask;
        }
    };
    for (bit, mask) in [
        (0, libc::IGNBRK),
        (1, libc::BRKINT),
        (2, libc::IGNPAR),
        (3, libc::PARMRK),
        (4, libc::INPCK),
        (5, libc::ISTRIP),
        (6, libc::INLCR),
        (7, libc::IGNCR),
        (8, libc::ICRNL),
        (9, libc::IXON),
        (10, libc::IXOFF),
    ] {
        set_bit(&mut tio.c_iflag, mask, bit);
    }
    set_bit(&mut tio.c_oflag, libc::OPOST, 11);
    for (bit, mask) in [
        (12, libc::CREAD),
        (13, libc::PARENB),
        (14, libc::PARODD),
        (15, libc::HUPCL),
        (16, libc::CLOCAL),
    ] {
        set_bit(&mut tio.c_cflag, mask, bit);
    }
    for (bit, mask) in [
        (17, libc::ISIG),
        (18, libc::ICANON),
        (19, libc::NOFLSH),
        (20, libc::ECHO),
        (21, libc::ECHOE),
        (22, libc::ECHOK),
        (23, libc::ECHONL),
    ] {
        set_bit(&mut tio.c_lflag, mask, bit);
    }
}

/// Applies an [`OcamlTerminalIoRecord`] onto an existing `libc::termios` structure.
///
/// # Arguments
/// * `rec` - Desired [`OcamlTerminalIoRecord`] settings.
/// * `tio` - Mutable `libc::termios` updated in place.
///
/// # Returns
/// `true` if `rec.c_obaud` and `rec.c_ibaud` are valid POSIX speeds, or `false` (`EINVAL`).
#[cfg(unix)]
pub fn apply_ocaml_record_to_termios(rec: OcamlTerminalIoRecord, tio: &mut libc::termios) -> bool {
    let (Some(ospd), Some(ispd)) = (baud_to_speed_t(rec.c_obaud), baud_to_speed_t(rec.c_ibaud))
    else {
        return false;
    };
    apply_termios_bool_flags(rec.bool_flags, tio);
    tio.c_cflag = (tio.c_cflag & !libc::CSIZE)
        | match rec.c_csize {
            5 => libc::CS5,
            6 => libc::CS6,
            7 => libc::CS7,
            _ => libc::CS8,
        };
    if rec.c_cstopb >= 2 {
        tio.c_cflag |= libc::CSTOPB;
    } else {
        tio.c_cflag &= !libc::CSTOPB;
    }
    let [c0, c1, c2, c3, c4, c5, c6, c7] = rec.control_chars;
    let cc_pairs: [(usize, u8); 10] = [
        (libc::VINTR, c0),
        (libc::VQUIT, c1),
        (libc::VERASE, c2),
        (libc::VKILL, c3),
        (libc::VEOF, c4),
        (libc::VEOL, c5),
        (libc::VSTART, c6),
        (libc::VSTOP, c7),
        (libc::VMIN, rec.c_vmin),
        (libc::VTIME, rec.c_vtime),
    ];
    for (idx, dst) in tio.c_cc.iter_mut().enumerate() {
        if let Some(&(_, val)) = cc_pairs.iter().find(|&&(slot, _)| slot == idx) {
            *dst = val;
        }
    }
    // SAFETY: `cfsetospeed` and `cfsetispeed` update speed fields on valid `tio`.
    unsafe {
        let _ = libc::cfsetospeed(ptr::from_mut(tio), ospd);
        let _ = libc::cfsetispeed(ptr::from_mut(tio), ispd);
    }
    true
}

/// Synchronizes non-reentrant POSIX `getprotobyname` / `getservbyname` / `getlogin` static buffers across domains.
///
/// # Returns
/// Static mutex guarding legacy C netdb/login buffers.
#[cfg(unix)]
pub(super) fn netdb_static_mutex() -> &'static Mutex<()> {
    static MTX: OnceLock<Mutex<()>> = OnceLock::new();
    MTX.get_or_init(|| Mutex::new(()))
}

/// Reads a `NULL`-terminated `char **` C string array into `Vec<Vec<u8>>`.
///
/// # Arguments
/// * `arr_ptr` - Nullable `*const *mut c_char` array terminated by a `NULL` element.
///
/// # Returns
/// Vector of copied byte slices.
///
/// # Safety
/// When non-null, `arr_ptr` must point to a `NULL`-terminated array of valid NUL-terminated C strings.
#[cfg(unix)]
#[must_use]
pub unsafe fn read_null_terminated_cstr_array(arr_ptr: *const *mut c_char) -> Vec<Vec<u8>> {
    if arr_ptr.is_null() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut cur = arr_ptr;
    loop {
        // SAFETY: Caller guarantees `cur` walks a `NULL`-terminated pointer array; `read_unaligned`
        // handles macOS `libSystem` `getprotobyname`/`getservbyname` 4-byte-aligned alias tables.
        let item = unsafe { cur.read_unaligned() };
        if item.is_null() {
            break;
        }
        // SAFETY: Non-null `item` is a NUL-terminated C string.
        out.push(
            unsafe { CStr::from_ptr(item.cast_const()) }
                .to_bytes()
                .to_vec(),
        );
        // SAFETY: Advancing by one pointer width toward the trailing `NULL` slot.
        cur = unsafe { cur.byte_add(size_of::<*mut c_char>()) };
    }
    out
}

/// Dispatches all `Unix` extension primitives on the running host (`#[cfg(unix)]` live POSIX + `#[cfg(not(unix))]` [`Win32UnixBridge`](super::Win32UnixBridge)).
///
/// # Arguments
/// * `prim` - Runtime primitive symbol (`caml_unix_*` or `unix_*`).
/// * `params` - Raw signed `i64` OCaml argument slice.
///
/// # Returns
/// `Some(result_bits)` when `prim` is handled, or `None`.
#[must_use]
pub fn dispatch_unix_ext_prim(prim: &str, params: &[i64]) -> Option<i64> {
    #[cfg(unix)]
    {
        dispatch_unix_ext_prim_with_hooks(prim, params, PosixExtKernelHooks::default())
    }
    #[cfg(not(unix))]
    {
        global_win32_unix_bridge().dispatch_prim(prim, params)
    }
}

/// Dispatches `Unix` extension primitives on POSIX hosts using explicit [`PosixExtKernelHooks`].
///
/// # Arguments
/// * `prim` - Runtime primitive symbol (`caml_unix_*` or `unix_*`).
/// * `params` - Raw signed `i64` OCaml argument slice.
/// * `hooks` - Injectable [`PosixExtKernelHooks`].
///
/// # Returns
/// `Some(result_bits)` when `prim` is handled, or `None`.
#[cfg(unix)]
#[must_use]
pub fn dispatch_unix_ext_prim_with_hooks(
    prim: &str,
    params: &[i64],
    hooks: PosixExtKernelHooks,
) -> Option<i64> {
    dispatch_posix_termios(prim, params, hooks)
        .or_else(|| dispatch_posix_user_group_cred(prim, params, hooks))
        .or_else(|| dispatch_posix_itimer_and_fs(prim, params))
        .or_else(|| dispatch_posix_netdb(prim, params, hooks))
        .or_else(|| dispatch_posix_sockopts_and_sigwait(prim, params, hooks))
}

/// Executes POSIX `tcsetattr(fd, when, terminal_io_record)`.
///
/// # Arguments
/// * `params` - `[fd, when_ord, terminal_io_rv]`.
/// * `hooks` - [`PosixExtKernelHooks`].
///
/// # Returns
/// `Val_unit` bits.
#[cfg(unix)]
fn exec_posix_tcsetattr(params: &[i64], hooks: PosixExtKernelHooks) -> i64 {
    let fd = ui32(params, 0);
    let action = match decode_terminal_when(ui64(params, 1)) {
        TerminalWhenAction::TcsaNow => libc::TCSANOW,
        TerminalWhenAction::TcsaDrain => libc::TCSADRAIN,
        TerminalWhenAction::TcsaFlush => libc::TCSAFLUSH,
    };
    // SAFETY: `libc::termios` is plain-old-data safe to zero-initialize.
    let mut tio: libc::termios = unsafe { core::mem::zeroed() };
    // SAFETY: Fetching current `termios` before applying updated fields.
    let rc_get = unsafe { (hooks.raw_tcgetattr)(fd, &raw mut tio) };
    crate::ffi::unix_ops::require_posix_ok(rc_get, "tcsetattr", "");
    let rec = OcamlTerminalIoRecord::from_ocaml_rv(urv(params, 2));
    if !apply_ocaml_record_to_termios(rec, &mut tio) {
        raise_unix_ordinal(12, "tcsetattr", "");
    }
    // SAFETY: Applying validated `tio` via `raw_tcsetattr`.
    let rc_set = unsafe { (hooks.raw_tcsetattr)(fd, action, &raw const tio) };
    crate::ffi::unix_ops::require_posix_ok(rc_set, "tcsetattr", "");
    RuntimeValue::UNIT.raw().cast_signed()
}

/// Dispatches POSIX `termios` primitives (`tcgetattr`, `tcsetattr`, `tcsendbreak`, `tcdrain`, `tcflush`, `tcflow`).
///
/// # Arguments
/// * `prim` - Runtime primitive symbol.
/// * `params` - Raw signed `i64` OCaml argument slice.
/// * `hooks` - [`PosixExtKernelHooks`].
///
/// # Returns
/// `Some(result_bits)` when matched, or `None`.
#[cfg(unix)]
fn dispatch_posix_termios(prim: &str, params: &[i64], hooks: PosixExtKernelHooks) -> Option<i64> {
    match prim {
        "caml_unix_tcgetattr" | "unix_tcgetattr" => {
            let fd = ui32(params, 0);
            // SAFETY: `libc::termios` is plain-old-data safe to zero-initialize.
            let mut tio: libc::termios = unsafe { core::mem::zeroed() };
            // SAFETY: Passing stack-allocated `tio` to `raw_tcgetattr`.
            let rc = unsafe { (hooks.raw_tcgetattr)(fd, &raw mut tio) };
            crate::ffi::unix_ops::require_posix_ok(rc, "tcgetattr", "");
            Some(termios_to_ocaml_record(&tio).to_ocaml_bits())
        }
        "caml_unix_tcsetattr" | "unix_tcsetattr" => Some(exec_posix_tcsetattr(params, hooks)),
        "caml_unix_tcsendbreak" | "unix_tcsendbreak" => {
            // SAFETY: Calling `raw_tcsendbreak(fd, duration)`.
            let rc = unsafe { (hooks.raw_tcsendbreak)(ui32(params, 0), ui32(params, 1)) };
            crate::ffi::unix_ops::require_posix_ok(rc, "tcsendbreak", "");
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_tcdrain" | "unix_tcdrain" => {
            let fd = ui32(params, 0);
            // SAFETY: Releasing runtime lock around potentially blocking `tcdrain`.
            unsafe { crate::ffi::caml_release_runtime_system() };
            let rc = unsafe { (hooks.raw_tcdrain)(fd) };
            unsafe { crate::ffi::caml_acquire_runtime_system() };
            crate::ffi::unix_ops::require_posix_ok(rc, "tcdrain", "");
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_tcflush" | "unix_tcflush" => {
            let q = match decode_terminal_flush(ui64(params, 1)) {
                TerminalFlushQueue::TciFlush => libc::TCIFLUSH,
                TerminalFlushQueue::TcoFlush => libc::TCOFLUSH,
                TerminalFlushQueue::TcioFlush => libc::TCIOFLUSH,
            };
            // SAFETY: Calling `raw_tcflush(fd, q)`.
            let rc = unsafe { (hooks.raw_tcflush)(ui32(params, 0), q) };
            crate::ffi::unix_ops::require_posix_ok(rc, "tcflush", "");
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_tcflow" | "unix_tcflow" => {
            let act = match decode_terminal_flow(ui64(params, 1)) {
                TerminalFlowAction::TcoOff => libc::TCOOFF,
                TerminalFlowAction::TcoOn => libc::TCOON,
                TerminalFlowAction::TciOff => libc::TCIOFF,
                TerminalFlowAction::TciOn => libc::TCION,
            };
            // SAFETY: Calling `raw_tcflow(fd, act)`.
            let rc = unsafe { (hooks.raw_tcflow)(ui32(params, 0), act) };
            crate::ffi::unix_ops::require_posix_ok(rc, "tcflow", "");
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        _ => None,
    }
}

/// Dispatches POSIX user/group DB and credential syscalls (`getlogin`, `getpw*`, `getgr*`, `getgroups`, `initgroups`, `setuid`, `setgid`, `setsid`, `chroot`).
///
/// # Arguments
/// * `prim` - Runtime primitive symbol.
/// * `params` - Raw signed `i64` OCaml argument slice.
/// * `hooks` - [`PosixExtKernelHooks`].
///
/// # Returns
/// `Some(result_bits)` when matched, or `None`.
#[cfg(unix)]
fn dispatch_posix_user_group_cred(
    prim: &str,
    params: &[i64],
    hooks: PosixExtKernelHooks,
) -> Option<i64> {
    match prim {
        "caml_unix_getlogin" | "unix_getlogin" => Some(exec_posix_getlogin(hooks)),
        "caml_unix_getpwnam" | "unix_getpwnam" => Some(exec_posix_getpw(params, true)),
        "caml_unix_getpwuid" | "unix_getpwuid" => Some(exec_posix_getpw(params, false)),
        "caml_unix_getgrnam" | "unix_getgrnam" => Some(exec_posix_getgr(params, true)),
        "caml_unix_getgrgid" | "unix_getgrgid" => Some(exec_posix_getgr(params, false)),
        "caml_unix_getgroups" | "unix_getgroups" => Some(exec_posix_getgroups(hooks)),
        "caml_unix_initgroups" | "unix_initgroups" => {
            let (c_user, user_s) = ucstr_arg(params, 0, "initgroups");
            let gid = ui32(params, 1).cast_unsigned();
            // SAFETY: `c_user` is a valid NUL-terminated C string.
            let rc = unsafe { (hooks.raw_initgroups)(c_user.as_ptr(), gid) };
            crate::ffi::unix_ops::require_posix_ok(rc, "initgroups", &user_s);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_setuid" | "unix_setuid" => {
            let uid = ui32(params, 0).cast_unsigned();
            // SAFETY: Invoking `raw_setuid`.
            crate::ffi::unix_ops::require_posix_ok(
                unsafe { (hooks.raw_setuid)(uid) },
                "setuid",
                "",
            );
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_setgid" | "unix_setgid" => {
            let gid = ui32(params, 0).cast_unsigned();
            // SAFETY: Invoking `raw_setgid`.
            crate::ffi::unix_ops::require_posix_ok(
                unsafe { (hooks.raw_setgid)(gid) },
                "setgid",
                "",
            );
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_setsid" | "unix_setsid" => {
            // SAFETY: Invoking `raw_setsid`.
            let sid = crate::ffi::unix_ops::require_posix_nonneg(
                i64::from(unsafe { (hooks.raw_setsid)() }),
                "setsid",
                "",
            );
            Some(tag_int(sid))
        }
        "caml_unix_chroot" | "unix_chroot" => {
            let (c_path, path_s) = ucstr_arg(params, 0, "chroot");
            // SAFETY: `c_path` is a valid NUL-terminated C string.
            crate::ffi::unix_ops::require_posix_ok(
                unsafe { (hooks.raw_chroot)(c_path.as_ptr()) },
                "chroot",
                &path_s,
            );
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        _ => None,
    }
}

/// Executes `getlogin` under [`netdb_static_mutex`], raising `Unix_error(ENOENT, "getlogin", "")` if empty/null.
///
/// # Arguments
/// * `hooks` - [`PosixExtKernelHooks`].
///
/// # Returns
/// Allocated `String_tag` word.
#[cfg(unix)]
fn exec_posix_getlogin(hooks: PosixExtKernelHooks) -> i64 {
    let bytes_opt = {
        let guard = netdb_static_mutex()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // SAFETY: Reading `raw_getlogin()` under `netdb_static_mutex`.
        let ptr = unsafe { (hooks.raw_getlogin)() };
        let res = if ptr.is_null() {
            None
        } else {
            // SAFETY: Non-null `ptr` is NUL-terminated.
            let b = unsafe { CStr::from_ptr(ptr) }.to_bytes().to_vec();
            (!b.is_empty()).then_some(b)
        };
        drop(guard);
        res
    };
    let Some(bytes) = bytes_opt else {
        raise_unix_ordinal(20, "getlogin", "");
    };
    alloc_str_rv(&bytes).raw().cast_signed()
}

/// Validates the `(rc, out_ptr_addr)` status pair from POSIX `getpw*_r` / `getgr*_r`.
///
/// # Arguments
/// * `rc` - Return status (`0` on success, positive `errno` on failure).
/// * `out_ptr_addr` - Exposed address of the output entry pointer (`0` when entry does not exist).
/// * `sname` - Syscall name for `Unix_error`.
#[cfg(unix)]
pub fn check_reentrant_db_status(rc: c_int, out_ptr_addr: usize, sname: &str) {
    if rc != 0 {
        raise_unix_errno(rc, sname, "");
    }
    if out_ptr_addr == 0 {
        raise_not_found();
    }
}
