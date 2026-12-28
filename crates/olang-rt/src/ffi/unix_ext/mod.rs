// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Extended POSIX `Unix` error translators, `OcamlTerminalIoRecord` `termios` codec, and port-backed dispatchers.

use super::super::or_raise_invalid_arg;
use super::{
    alloc_str_rv, alloc_tuple_or_adt, decode_int_list, raise_unix_errno, raise_unix_ordinal,
    tag_int, ubox_f64, ucstr_arg, uf64, ui32, ui64, urv,
};
use crate::value::RuntimeValue;
use olang_error::OlangError;
use olang_ports::unix_sys::{
    GroupRecord, IntervalTimerKind, IntervalTimerStatus, OsDescriptor, OsUnixSyscallPort,
    SocketFloatOption, SocketIntOption, SocketOptIntOption, TerminalCanonicalPolicy,
    TerminalEchoPolicy, TerminalFlowAction, TerminalFlushQueue, TerminalIoAttributes,
    TerminalWhenAction, UserPasswdRecord,
};
use olang_types::ocaml_abi::{BlockTag, OcamlInt63};

/// `PosixExtKernelHooks`, POSIX `termios` speed/flag mapping, C-string array readers, and credential dispatch.
mod posix_hooks;
#[cfg(unix)]
pub use posix_hooks::{
    PosixExtKernelHooks, apply_ocaml_record_to_termios, baud_to_speed_t, check_reentrant_db_status,
    dispatch_unix_ext_prim_with_hooks, read_null_terminated_cstr_array, speed_t_to_baud,
    termios_to_ocaml_record,
};
pub use posix_hooks::{
    decode_int_option_rv, dispatch_unix_ext_prim, encode_int_option_bits,
    encode_unix_error_option_bits,
};
/// POSIX `getpw*`/`getgr*`, `itimerval`, `getaddrinfo`/`getproto*`/`getserv*`, socket options, and `sigwait`.
mod posix_db_timers_net;
#[cfg(unix)]
pub use posix_db_timers_net::{ExtractedHostEntry, extract_host_entry_from_addrinfo};
/// `Win32FileAccess`, `Win32SockAddr`, `Win32StatSummary`, `Win32BridgeState`, and Winsock/handle virtualization.
mod win32_bridge_state;
pub use win32_bridge_state::{
    DEFAULT_WIN32_SOCKET_BUF_BYTES, Win32FileAccess, Win32OpenDisposition, Win32SeekOrigin,
    Win32SockAddr, Win32SocketFlagState, Win32StatSummary, Win32UnixBridge,
    decode_win32_sockaddr_rv, global_win32_unix_bridge,
};
/// Win32/portable `Unix.*` socket accept/I/O, pipe, process, and filesystem primitive implementations.
mod win32_ops;
pub use win32_ops::encode_win32_sockaddr_rv;

/// Raises OCaml `Not_found` across the active domain exception trap.
pub(super) fn raise_not_found() -> ! {
    let pkt = super::super::alloc_exn_packet_named("Not_found", &[]);
    // SAFETY: Unwinding `Not_found` across the active `CamlDomainState::exn_handler` trap.
    unsafe { super::super::raise_raw_bucket_noreturn(pkt.raw()) }
}

/// Raises OCaml `End_of_file` across the active domain exception trap.
pub(super) fn raise_end_of_file() -> ! {
    let pkt = super::super::alloc_exn_packet_named("End_of_file", &[]);
    // SAFETY: Unwinding `End_of_file` across the active `CamlDomainState::exn_handler` trap.
    unsafe { super::super::raise_raw_bucket_noreturn(pkt.raw()) }
}

/// Table mapping portable `std::io::ErrorKind` variants to `stdlib/unix.ml` `Unix.error` ordinals.
const IO_KIND_ORDINALS: &[(std::io::ErrorKind, i64)] = &[
    (std::io::ErrorKind::NotFound, 20),
    (std::io::ErrorKind::PermissionDenied, 1),
    (std::io::ErrorKind::AlreadyExists, 8),
    (std::io::ErrorKind::WouldBlock, 2),
    (std::io::ErrorKind::InvalidInput, 12),
    (std::io::ErrorKind::Unsupported, 25),
    (std::io::ErrorKind::BrokenPipe, 31),
    (std::io::ErrorKind::TimedOut, 62),
    (std::io::ErrorKind::ConnectionRefused, 63),
    (std::io::ErrorKind::ConnectionReset, 56),
    (std::io::ErrorKind::ConnectionAborted, 55),
    (std::io::ErrorKind::NotConnected, 59),
    (std::io::ErrorKind::AddrInUse, 50),
    (std::io::ErrorKind::AddrNotAvailable, 51),
];

/// Raises an OCaml exception corresponding to a hexagonal port [`OlangError`].
///
/// Maps `ErrorKind::NotFound` on DB queries to `Not_found` when `not_found_mode` is
/// [`MissingEntryDisposition::RaiseNotFound`], and maps all other errors to `Unix.Unix_error`.
///
/// # Arguments
/// * `err` - Source [`OlangError`].
/// * `syscall` - Syscall identifier string for `Unix_error`.
/// * `arg` - Diagnostic argument string for `Unix_error`.
/// * `not_found_mode` - Behavior when `std::io::ErrorKind::NotFound` occurs.
pub fn raise_port_error_as_unix(
    err: &OlangError,
    syscall: &str,
    arg: &str,
    not_found_mode: MissingEntryDisposition,
) -> ! {
    if let OlangError::Io { source, .. } = err {
        if not_found_mode == MissingEntryDisposition::RaiseNotFound
            && source.kind() == std::io::ErrorKind::NotFound
        {
            raise_not_found();
        }
        if let Some(os_code) = source.raw_os_error() {
            raise_unix_errno(os_code, syscall, arg);
        }
        let kind = source.kind();
        let ord = IO_KIND_ORDINALS
            .iter()
            .find_map(|&(k, o)| (k == kind).then_some(o))
            .unwrap_or(13);
        raise_unix_ordinal(ord, syscall, arg);
    }
    if matches!(err, OlangError::ProcessSpawn { .. }) {
        raise_unix_ordinal(20, syscall, arg);
    }
    raise_unix_ordinal(12, syscall, arg)
}

/// Disposition for `ErrorKind::NotFound` in [`raise_port_error_as_unix`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MissingEntryDisposition {
    /// Raise OCaml `Unix_error(ENOENT, syscall, arg)`.
    RaiseUnixEnoent,
    /// Raise OCaml `Not_found` (`getpwnam`, `getpwuid`, `getgrnam`, `getgrgid`, `gethostbyname`, etc.).
    RaiseNotFound,
}

/// Allocates an OCaml `string array` (`Structured(0)` or `Atom(0)` when empty) from byte slices.
///
/// # Arguments
/// * `items` - Ordered slice of string byte vectors.
///
/// # Returns
/// Allocated `string array` [`RuntimeValue`].
#[must_use]
pub fn alloc_string_array_rv(items: &[Vec<u8>]) -> RuntimeValue {
    let mut words = Vec::with_capacity(items.len());
    for item in items {
        words.push(alloc_str_rv(item).raw());
    }
    alloc_tuple_or_adt(0, &words)
}

/// Allocates an OCaml `Unix.passwd_entry` 7-tuple `(pw_name, pw_passwd, pw_uid, pw_gid, pw_gecos, pw_dir, pw_shell)`.
///
/// # Arguments
/// * `name` - Login username (`pw_name`).
/// * `passwd` - Password placeholder (`pw_passwd`, typically `"x"` or `"*"`).
/// * `uid` - Numeric user ID (`pw_uid`).
/// * `gid` - Numeric primary group ID (`pw_gid`).
/// * `gecos` - User information/GECOS string (`pw_gecos`).
/// * `dir` - Home directory path (`pw_dir`).
/// * `shell` - Login shell path (`pw_shell`).
///
/// # Returns
/// Raw signed `i64` `RuntimeValue` word of the 7-field `Structured(0)` block.
#[must_use]
pub fn encode_passwd_entry_bits(
    name: &[u8],
    passwd: &[u8],
    uid: u32,
    gid: u32,
    gecos: &[u8],
    dir: &[u8],
    shell: &[u8],
) -> i64 {
    let fields = [
        alloc_str_rv(name).raw(),
        alloc_str_rv(passwd).raw(),
        RuntimeValue::from_i64_wrapping(i64::from(uid)).raw(),
        RuntimeValue::from_i64_wrapping(i64::from(gid)).raw(),
        alloc_str_rv(gecos).raw(),
        alloc_str_rv(dir).raw(),
        alloc_str_rv(shell).raw(),
    ];
    alloc_tuple_or_adt(0, &fields).raw().cast_signed()
}

/// Allocates an OCaml `Unix.group_entry` 4-tuple `(gr_name, gr_passwd, gr_gid, gr_mem_array)`.
///
/// # Arguments
/// * `name` - Group name (`gr_name`).
/// * `passwd` - Group password placeholder (`gr_passwd`).
/// * `gid` - Numeric group ID (`gr_gid`).
/// * `members` - Group member username byte vectors (`gr_mem`).
///
/// # Returns
/// Raw signed `i64` `RuntimeValue` word of the 4-field `Structured(0)` block.
#[must_use]
pub fn encode_group_entry_bits(name: &[u8], passwd: &[u8], gid: u32, members: &[Vec<u8>]) -> i64 {
    let mem_arr = alloc_string_array_rv(members);
    let fields = [
        alloc_str_rv(name).raw(),
        alloc_str_rv(passwd).raw(),
        RuntimeValue::from_i64_wrapping(i64::from(gid)).raw(),
        mem_arr.raw(),
    ];
    alloc_tuple_or_adt(0, &fields).raw().cast_signed()
}

/// Encodes an [`IntervalTimerStatus`] into an OCaml `(it_interval_float, it_value_float)` 2-tuple.
///
/// # Arguments
/// * `status` - Microsecond-precision [`IntervalTimerStatus`].
///
/// # Returns
/// Raw signed `i64` `RuntimeValue` bits of the 2-tuple.
#[must_use]
pub fn encode_itimer_status_bits(status: IntervalTimerStatus) -> i64 {
    let iv_secs = super::super::memprof::u64_to_f64(status.interval_micros) * 1.0e-6;
    let val_secs = super::super::memprof::u64_to_f64(status.value_micros) * 1.0e-6;
    let f0 = ubox_f64(iv_secs).cast_unsigned();
    let f1 = ubox_f64(val_secs).cast_unsigned();
    alloc_tuple_or_adt(0, &[f0, f1]).raw().cast_signed()
}

/// Converts non-negative floating-point `seconds` into whole microseconds (`0` for negative/NaN).
///
/// # Arguments
/// * `seconds` - Duration in seconds.
///
/// # Returns
/// Clamped microsecond count.
#[must_use]
pub fn seconds_f64_to_micros(seconds: f64) -> u64 {
    if !seconds.is_finite() || seconds <= 0.0 {
        return 0;
    }
    let scaled = (seconds * 1.0e6).round();
    let i_val = super::super::numeric_prims::f64_trunc_to_i64(scaled);
    u64::try_from(i_val.max(0)).unwrap_or(0)
}

/// Decodes an OCaml `(it_interval_float, it_value_float)` 2-tuple or flat `Double_array_tag` record
/// into an [`IntervalTimerStatus`].
///
/// # Arguments
/// * `rv` - OCaml interval-timer status [`RuntimeValue`].
///
/// # Returns
/// Decoded [`IntervalTimerStatus`].
#[must_use]
pub fn decode_itimer_status_rv(rv: RuntimeValue) -> IntervalTimerStatus {
    if !rv.is_block() {
        return IntervalTimerStatus {
            interval_micros: 0,
            value_micros: 0,
        };
    }
    // SAFETY: Caller passes a live 2-element `Structured(0)` tuple or `Double_array_tag` record.
    let hdr = or_raise_invalid_arg(unsafe { rv.read_header() });
    let (iv_f, val_f) = if hdr.tag == BlockTag::DoubleArray {
        // SAFETY: `Double_array_tag` stores two unboxed `f64` words.
        let a = or_raise_invalid_arg(unsafe { rv.read_double_field(0) });
        let b = or_raise_invalid_arg(unsafe { rv.read_double_field(1) });
        (a, b)
    } else {
        // SAFETY: `Structured(0)` 2-tuple stores two boxed `Double_tag` pointers.
        let f0 = or_raise_invalid_arg(unsafe { rv.read_field(0) });
        let f1 = or_raise_invalid_arg(unsafe { rv.read_field(1) });
        let a = or_raise_invalid_arg(unsafe { f0.read_double() });
        let b = or_raise_invalid_arg(unsafe { f1.read_double() });
        (a, b)
    };
    IntervalTimerStatus {
        interval_micros: seconds_f64_to_micros(iv_f),
        value_micros: seconds_f64_to_micros(val_f),
    }
}

/// Decodes `Unix.interval_timer` constructor ordinal (`0..=2`) into [`IntervalTimerKind`].
///
/// # Arguments
/// * `ord` - Untagged OCaml variant ordinal (`0`=`ITIMER_REAL`, `1`=`ITIMER_VIRTUAL`, `_`=`ITIMER_PROF`).
///
/// # Returns
/// Corresponding [`IntervalTimerKind`].
#[must_use]
pub const fn decode_itimer_kind(ord: i64) -> IntervalTimerKind {
    match ord {
        0 => IntervalTimerKind::Real,
        1 => IntervalTimerKind::Virtual,
        _ => IntervalTimerKind::Prof,
    }
}

/// Decodes `Unix.setattr_when` constructor ordinal (`0..=2`) into [`TerminalWhenAction`].
///
/// # Arguments
/// * `ord` - Untagged OCaml variant ordinal (`0`=`TCSANOW`, `1`=`TCSADRAIN`, `_`=`TCSAFLUSH`).
///
/// # Returns
/// Corresponding [`TerminalWhenAction`].
#[must_use]
pub const fn decode_terminal_when(ord: i64) -> TerminalWhenAction {
    match ord {
        0 => TerminalWhenAction::TcsaNow,
        1 => TerminalWhenAction::TcsaDrain,
        _ => TerminalWhenAction::TcsaFlush,
    }
}

/// Decodes `Unix.flush_queue` constructor ordinal (`0..=2`) into [`TerminalFlushQueue`].
///
/// # Arguments
/// * `ord` - Untagged OCaml variant ordinal (`0`=`TCIFLUSH`, `1`=`TCOFLUSH`, `_`=`TCIOFLUSH`).
///
/// # Returns
/// Corresponding [`TerminalFlushQueue`].
#[must_use]
pub const fn decode_terminal_flush(ord: i64) -> TerminalFlushQueue {
    match ord {
        0 => TerminalFlushQueue::TciFlush,
        1 => TerminalFlushQueue::TcoFlush,
        _ => TerminalFlushQueue::TcioFlush,
    }
}

/// Decodes `Unix.flow_action` constructor ordinal (`0..=3`) into [`TerminalFlowAction`].
///
/// # Arguments
/// * `ord` - Untagged OCaml variant ordinal (`0`=`TCOOFF`, `1`=`TCOON`, `2`=`TCIOFF`, `_`=`TCION`).
///
/// # Returns
/// Corresponding [`TerminalFlowAction`].
#[must_use]
pub const fn decode_terminal_flow(ord: i64) -> TerminalFlowAction {
    match ord {
        0 => TerminalFlowAction::TcoOff,
        1 => TerminalFlowAction::TcoOn,
        2 => TerminalFlowAction::TciOff,
        _ => TerminalFlowAction::TciOn,
    }
}

/// Decodes `Unix.socket_int_option` ordinal into [`SocketIntOption`].
///
/// # Arguments
/// * `ord` - Untagged OCaml variant ordinal.
///
/// # Returns
/// Corresponding [`SocketIntOption`].
#[must_use]
pub const fn decode_socket_int_opt(ord: i64) -> SocketIntOption {
    match ord {
        0 => SocketIntOption::SendBufBytes,
        1 => SocketIntOption::RecvBufBytes,
        2 | 6 => SocketIntOption::ReuseAddr,
        3 | 7 => SocketIntOption::KeepAlive,
        4 | 8 => SocketIntOption::Broadcast,
        _ => SocketIntOption::TcpNoDelay,
    }
}

/// Decodes `Unix.socket_float_option` ordinal (`0`=`SO_RCVTIMEO`, `_`=`SO_SNDTIMEO`) into [`SocketFloatOption`].
///
/// # Arguments
/// * `ord` - Untagged OCaml variant ordinal.
///
/// # Returns
/// Corresponding [`SocketFloatOption`].
#[must_use]
pub const fn decode_socket_float_opt(ord: i64) -> SocketFloatOption {
    if ord == 0 {
        SocketFloatOption::RecvTimeoutMicros
    } else {
        SocketFloatOption::SendTimeoutMicros
    }
}

/// Full 38-field OCaml 5.5 `Unix.terminal_io` snapshot independent of OS `termios` layout.
#[derive(Clone, Copy, Debug)]
pub struct OcamlTerminalIoRecord {
    /// Packing of the 22 boolean `c_*` flags (`bit i` corresponds to boolean slot `i`).
    pub bool_flags: u32,
    /// Output baud rate (`c_obaud`, field `12`).
    pub c_obaud: u32,
    /// Input baud rate (`c_ibaud`, field `13`).
    pub c_ibaud: u32,
    /// Character bit width (`c_csize`, field `14`, `5..=8`).
    pub c_csize: u8,
    /// Stop bit count (`c_cstopb`, field `15`, `1` or `2`).
    pub c_cstopb: u8,
    /// Control characters `[VINTR, VQUIT, VERASE, VKILL, VEOF, VEOL, VSTART, VSTOP]`.
    pub control_chars: [u8; 8],
    /// Minimum characters for non-canonical read (`c_vmin`, field `34`).
    pub c_vmin: u8,
    /// Timeout in deciseconds for non-canonical read (`c_vtime`, field `35`).
    pub c_vtime: u8,
}

impl OcamlTerminalIoRecord {
    /// Packs all fields of `self` into a canonical 24-byte array for branch-free equality comparison.
    ///
    /// # Returns
    /// Deterministic 24-byte snapshot of `self`.
    #[must_use]
    pub const fn to_wire_bytes(self) -> [u8; 24] {
        let [f0, f1, f2, f3] = self.bool_flags.to_le_bytes();
        let [o0, o1, o2, o3] = self.c_obaud.to_le_bytes();
        let [i0, i1, i2, i3] = self.c_ibaud.to_le_bytes();
        let [c0, c1, c2, c3, c4, c5, c6, c7] = self.control_chars;
        [
            f0,
            f1,
            f2,
            f3,
            o0,
            o1,
            o2,
            o3,
            i0,
            i1,
            i2,
            i3,
            self.c_csize,
            self.c_cstopb,
            self.c_vmin,
            self.c_vtime,
            c0,
            c1,
            c2,
            c3,
            c4,
            c5,
            c6,
            c7,
        ]
    }
}

impl PartialEq for OcamlTerminalIoRecord {
    fn eq(&self, other: &Self) -> bool {
        self.to_wire_bytes() == other.to_wire_bytes()
    }
}

impl Eq for OcamlTerminalIoRecord {}

impl OcamlTerminalIoRecord {
    /// Converts portable [`TerminalIoAttributes`] into a full 38-field [`OcamlTerminalIoRecord`].
    ///
    /// # Arguments
    /// * `attrs` - Portable [`TerminalIoAttributes`].
    ///
    /// # Returns
    /// Populated [`OcamlTerminalIoRecord`].
    #[must_use]
    pub const fn from_portable_attrs(attrs: TerminalIoAttributes) -> Self {
        // Default cooked bits: `c_icrnl` (8), `c_ixon` (9), `c_opost` (11), `c_cread` (12), `c_isig` (17).
        let mut bits: u32 = (1 << 8) | (1 << 9) | (1 << 11) | (1 << 12) | (1 << 17);
        if matches!(attrs.canonical, TerminalCanonicalPolicy::Canonical) {
            bits |= 1 << 18;
        }
        if matches!(attrs.echo, TerminalEchoPolicy::Enabled) {
            bits |= (1 << 20) | (1 << 21);
        }
        Self {
            bool_flags: bits,
            c_obaud: attrs.output_baud,
            c_ibaud: attrs.input_baud,
            c_csize: 8,
            c_cstopb: 1,
            control_chars: [3, 28, 127, 21, 4, 255, 17, 19],
            c_vmin: attrs.vmin,
            c_vtime: attrs.vtime,
        }
    }

    /// Projects `self` down to portable [`TerminalIoAttributes`].
    ///
    /// # Returns
    /// Portable [`TerminalIoAttributes`].
    #[must_use]
    pub const fn to_portable_attrs(self) -> TerminalIoAttributes {
        let canonical = if (self.bool_flags & (1 << 18)) != 0 {
            TerminalCanonicalPolicy::Canonical
        } else {
            TerminalCanonicalPolicy::Raw
        };
        let echo = if (self.bool_flags & (1 << 20)) != 0 {
            TerminalEchoPolicy::Enabled
        } else {
            TerminalEchoPolicy::Disabled
        };
        TerminalIoAttributes {
            input_baud: self.c_ibaud,
            output_baud: self.c_obaud,
            echo,
            canonical,
            vmin: self.c_vmin,
            vtime: self.c_vtime,
        }
    }

    /// Allocates a 38-field OCaml `Unix.terminal_io` `Structured(0)` heap block from `self`.
    ///
    /// # Returns
    /// Raw signed `i64` `RuntimeValue` bits.
    #[must_use]
    pub fn to_ocaml_bits(self) -> i64 {
        let b = |bit: u32| -> u64 {
            RuntimeValue::from_bool((self.bool_flags & 1_u32.wrapping_shl(bit)) != 0).raw()
        };
        let ti = |v: i64| -> u64 { RuntimeValue::from_i64_wrapping(v).raw() };
        let cc = |idx: usize| -> u64 {
            let ch = self.control_chars.get(idx).copied().unwrap_or(0);
            RuntimeValue::from_i64_wrapping(i64::from(ch)).raw()
        };
        let fields: [u64; 38] = [
            b(0),
            b(1),
            b(2),
            b(3),
            b(4),
            b(5),
            b(6),
            b(7),
            b(8),
            b(9),
            b(10),
            b(11),
            ti(i64::from(self.c_obaud)),
            ti(i64::from(self.c_ibaud)),
            ti(i64::from(self.c_csize)),
            ti(i64::from(self.c_cstopb)),
            b(12),
            b(13),
            b(14),
            b(15),
            b(16),
            b(17),
            b(18),
            b(19),
            b(20),
            b(21),
            b(22),
            b(23),
            cc(0),
            cc(1),
            cc(2),
            cc(3),
            cc(4),
            cc(5),
            ti(i64::from(self.c_vmin)),
            ti(i64::from(self.c_vtime)),
            cc(6),
            cc(7),
        ];
        alloc_tuple_or_adt(0, &fields).raw().cast_signed()
    }

    /// Decodes either a 38-field OCaml `Unix.terminal_io` block or a compact 6-field block into [`Self`].
    ///
    /// # Arguments
    /// * `rv` - OCaml `terminal_io` [`RuntimeValue`].
    ///
    /// # Returns
    /// Decoded [`OcamlTerminalIoRecord`].
    #[must_use]
    pub fn from_ocaml_rv(rv: RuntimeValue) -> Self {
        if !rv.is_block() {
            return Self::from_portable_attrs(TerminalIoAttributes::default());
        }
        // SAFETY: `rv` is a heap block (`is_block() == true`).
        let hdr = or_raise_invalid_arg(unsafe { rv.read_header() });
        if hdr.wosize_words < 6 {
            return Self::from_portable_attrs(TerminalIoAttributes::default());
        }
        let rd_i64 = |idx: usize| -> i64 {
            // SAFETY: Field `idx` is within `hdr.wosize_words`.
            or_raise_invalid_arg(unsafe { rv.read_field(idx) })
                .to_int63()
                .map_or(0, OcamlInt63::raw)
        };
        let rd_bool = |idx: usize| -> bool {
            // SAFETY: Field `idx` is within `hdr.wosize_words`.
            or_raise_invalid_arg(unsafe { rv.read_field(idx) }) != RuntimeValue::FALSE
        };
        if hdr.wosize_words < 38 {
            let ibaud = u32::try_from(rd_i64(0).max(0)).unwrap_or(38_400);
            let obaud = u32::try_from(rd_i64(1).max(0)).unwrap_or(38_400);
            let echo = if rd_bool(2) {
                TerminalEchoPolicy::Enabled
            } else {
                TerminalEchoPolicy::Disabled
            };
            let canonical = if rd_bool(3) {
                TerminalCanonicalPolicy::Canonical
            } else {
                TerminalCanonicalPolicy::Raw
            };
            let vmin = u8::try_from(rd_i64(4) & 0xFF).unwrap_or(1);
            let vtime = u8::try_from(rd_i64(5) & 0xFF).unwrap_or(0);
            return Self::from_portable_attrs(TerminalIoAttributes {
                input_baud: ibaud,
                output_baud: obaud,
                echo,
                canonical,
                vmin,
                vtime,
            });
        }
        let bool_indices: [usize; 24] = [
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27,
        ];
        let mut bits = 0_u32;
        for (bit_pos, &f_idx) in bool_indices.iter().enumerate() {
            if rd_bool(f_idx) {
                let shift = u32::try_from(bit_pos).unwrap_or(0);
                bits |= 1_u32.wrapping_shl(shift);
            }
        }
        let cc_indices: [usize; 8] = [28, 29, 30, 31, 32, 33, 36, 37];
        let mut ccs = [0_u8; 8];
        for (dst, &f_idx) in ccs.iter_mut().zip(cc_indices.iter()) {
            *dst = u8::try_from(rd_i64(f_idx) & 0xFF).unwrap_or(0);
        }
        Self {
            bool_flags: bits,
            c_obaud: u32::try_from(rd_i64(12).max(0)).unwrap_or(38_400),
            c_ibaud: u32::try_from(rd_i64(13).max(0)).unwrap_or(38_400),
            c_csize: u8::try_from(rd_i64(14).clamp(5, 8)).unwrap_or(8),
            c_cstopb: u8::try_from(rd_i64(15).clamp(1, 2)).unwrap_or(1),
            control_chars: ccs,
            c_vmin: u8::try_from(rd_i64(34) & 0xFF).unwrap_or(1),
            c_vtime: u8::try_from(rd_i64(35) & 0xFF).unwrap_or(0),
        }
    }
}

// ============================================================================
// Port-injected `Unix` operations (`&dyn OsUnixSyscallPort`)
// ============================================================================

/// Dispatches `Unix` extension primitives through an injected [`OsUnixSyscallPort`].
///
/// Enables deterministic 100% branch verification of all `termios`, passwd/group DB, `itimer`/`alarm`,
/// typed socket option, and `sigwait` OCaml FFI paths on every host OS.
///
/// # Arguments
/// * `prim` - Runtime primitive name (`caml_unix_*` or `unix_*`).
/// * `params` - Raw signed `i64` OCaml argument slice.
/// * `port` - Injected [`OsUnixSyscallPort`].
///
/// # Returns
/// `Some(result_bits)` when `prim` is handled, or `None`.
pub fn dispatch_unix_ext_prim_with_port(
    prim: &str,
    params: &[i64],
    port: &dyn OsUnixSyscallPort,
) -> Option<i64> {
    dispatch_port_termios_and_db(prim, params, port)
        .or_else(|| dispatch_port_timers_sockopts_sigwait(prim, params, port))
}

/// Dispatches `termios` and user/group DB primitives against an injected [`OsUnixSyscallPort`].
///
/// # Arguments
/// * `prim` - Runtime primitive name.
/// * `params` - Raw signed `i64` OCaml argument slice.
/// * `port` - Injected [`OsUnixSyscallPort`].
///
/// # Returns
/// `Some(result_bits)` when `prim` matches, or `None`.
fn dispatch_port_termios_and_db(
    prim: &str,
    params: &[i64],
    port: &dyn OsUnixSyscallPort,
) -> Option<i64> {
    match prim {
        "caml_unix_tcgetattr" | "unix_tcgetattr" => {
            let fd = OsDescriptor::new(ui64(params, 0));
            let attrs = port.tcgetattr(fd).unwrap_or_else(|e| {
                raise_port_error_as_unix(
                    &e,
                    "tcgetattr",
                    "",
                    MissingEntryDisposition::RaiseUnixEnoent,
                )
            });
            Some(OcamlTerminalIoRecord::from_portable_attrs(attrs).to_ocaml_bits())
        }
        "caml_unix_tcsetattr" | "unix_tcsetattr" => {
            let fd = OsDescriptor::new(ui64(params, 0));
            let when = decode_terminal_when(ui64(params, 1));
            let attrs = OcamlTerminalIoRecord::from_ocaml_rv(urv(params, 2)).to_portable_attrs();
            if let Err(e) = port.tcsetattr(fd, when, attrs) {
                raise_port_error_as_unix(
                    &e,
                    "tcsetattr",
                    "",
                    MissingEntryDisposition::RaiseUnixEnoent,
                );
            }
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_tcsendbreak" | "unix_tcsendbreak" | "caml_unix_tcdrain" | "unix_tcdrain" => {
            let fd = OsDescriptor::new(ui64(params, 0));
            let sname = if prim.ends_with("tcdrain") {
                "tcdrain"
            } else {
                "tcsendbreak"
            };
            if let Err(e) = port.tc_control(fd, None, None) {
                raise_port_error_as_unix(&e, sname, "", MissingEntryDisposition::RaiseUnixEnoent);
            }
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_tcflush" | "unix_tcflush" => {
            let fd = OsDescriptor::new(ui64(params, 0));
            let q = decode_terminal_flush(ui64(params, 1));
            if let Err(e) = port.tc_control(fd, Some(q), None) {
                raise_port_error_as_unix(
                    &e,
                    "tcflush",
                    "",
                    MissingEntryDisposition::RaiseUnixEnoent,
                );
            }
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_tcflow" | "unix_tcflow" => {
            let fd = OsDescriptor::new(ui64(params, 0));
            let act = decode_terminal_flow(ui64(params, 1));
            if let Err(e) = port.tc_control(fd, None, Some(act)) {
                raise_port_error_as_unix(
                    &e,
                    "tcflow",
                    "",
                    MissingEntryDisposition::RaiseUnixEnoent,
                );
            }
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        _ => dispatch_port_user_group_db(prim, params, port),
    }
}

/// Dispatches `getlogin`, `getpwnam`, `getpwuid`, `getgrnam`, `getgrgid`, and `getgroups` against `port`.
///
/// # Arguments
/// * `prim` - Runtime primitive name.
/// * `params` - Raw signed `i64` OCaml argument slice.
/// * `port` - Injected [`OsUnixSyscallPort`].
///
/// # Returns
/// `Some(result_bits)` when `prim` matches, or `None`.
fn dispatch_port_user_group_db(
    prim: &str,
    params: &[i64],
    port: &dyn OsUnixSyscallPort,
) -> Option<i64> {
    match prim {
        "caml_unix_getlogin" | "unix_getlogin" => {
            let login = port.getlogin().unwrap_or_else(|e| {
                raise_port_error_as_unix(
                    &e,
                    "getlogin",
                    "",
                    MissingEntryDisposition::RaiseUnixEnoent,
                )
            });
            Some(alloc_str_rv(login.as_bytes()).raw().cast_signed())
        }
        "caml_unix_getpwnam" | "unix_getpwnam" => {
            let (_, name_s) = ucstr_arg(params, 0, "getpwnam");
            let rec = port.getpwnam(&name_s).unwrap_or_else(|e| {
                raise_port_error_as_unix(
                    &e,
                    "getpwnam",
                    &name_s,
                    MissingEntryDisposition::RaiseNotFound,
                )
            });
            Some(encode_user_passwd_record(&rec))
        }
        "caml_unix_getpwuid" | "unix_getpwuid" => {
            let uid = u32::try_from(ui64(params, 0).max(0)).unwrap_or(u32::MAX);
            let rec = port.getpwuid(uid).unwrap_or_else(|e| {
                raise_port_error_as_unix(&e, "getpwuid", "", MissingEntryDisposition::RaiseNotFound)
            });
            Some(encode_user_passwd_record(&rec))
        }
        "caml_unix_getgrnam" | "unix_getgrnam" => {
            let (_, name_s) = ucstr_arg(params, 0, "getgrnam");
            let rec = port.getgrnam(&name_s).unwrap_or_else(|e| {
                raise_port_error_as_unix(
                    &e,
                    "getgrnam",
                    &name_s,
                    MissingEntryDisposition::RaiseNotFound,
                )
            });
            Some(encode_port_group_record(&rec))
        }
        "caml_unix_getgrgid" | "unix_getgrgid" => {
            let gid = u32::try_from(ui64(params, 0).max(0)).unwrap_or(u32::MAX);
            let rec = port.getgrgid(gid).unwrap_or_else(|e| {
                raise_port_error_as_unix(&e, "getgrgid", "", MissingEntryDisposition::RaiseNotFound)
            });
            Some(encode_port_group_record(&rec))
        }
        "caml_unix_getgroups" | "unix_getgroups" => {
            let gids = port.getgroups().unwrap_or_else(|e| {
                raise_port_error_as_unix(
                    &e,
                    "getgroups",
                    "",
                    MissingEntryDisposition::RaiseUnixEnoent,
                )
            });
            let words: Vec<u64> = gids
                .into_iter()
                .map(|g| RuntimeValue::from_i64_wrapping(i64::from(g)).raw())
                .collect();
            Some(alloc_tuple_or_adt(0, &words).raw().cast_signed())
        }
        _ => None,
    }
}

/// Encodes a [`UserPasswdRecord`] into a 7-field OCaml `passwd_entry` block.
///
/// # Arguments
/// * `rec` - Borrowed [`UserPasswdRecord`].
///
/// # Returns
/// Raw signed `i64` `RuntimeValue` word.
fn encode_user_passwd_record(rec: &UserPasswdRecord) -> i64 {
    encode_passwd_entry_bits(
        rec.name.as_bytes(),
        b"x",
        rec.uid,
        rec.gid,
        b"",
        rec.home_dir.to_string_lossy().as_bytes(),
        rec.shell.to_string_lossy().as_bytes(),
    )
}

/// Encodes a [`GroupRecord`] into a 4-field OCaml `group_entry` block.
///
/// # Arguments
/// * `rec` - Borrowed [`GroupRecord`].
///
/// # Returns
/// Raw signed `i64` `RuntimeValue` word.
fn encode_port_group_record(rec: &GroupRecord) -> i64 {
    let members: Vec<Vec<u8>> = rec.members.iter().map(|m| m.as_bytes().to_vec()).collect();
    encode_group_entry_bits(rec.name.as_bytes(), b"x", rec.gid, &members)
}

/// Dispatches interval timers, typed socket options, and `sigwait` against `port`.
///
/// # Arguments
/// * `prim` - Runtime primitive name.
/// * `params` - Raw signed `i64` OCaml argument slice.
/// * `port` - Injected [`OsUnixSyscallPort`].
///
/// # Returns
/// `Some(result_bits)` when `prim` matches, or `None`.
fn dispatch_port_timers_sockopts_sigwait(
    prim: &str,
    params: &[i64],
    port: &dyn OsUnixSyscallPort,
) -> Option<i64> {
    match prim {
        "caml_unix_getitimer" | "unix_getitimer" => {
            let kind = decode_itimer_kind(ui64(params, 0));
            let st = port.getitimer(kind).unwrap_or_else(|e| {
                raise_port_error_as_unix(
                    &e,
                    "getitimer",
                    "",
                    MissingEntryDisposition::RaiseUnixEnoent,
                )
            });
            Some(encode_itimer_status_bits(st))
        }
        "caml_unix_setitimer" | "unix_setitimer" => {
            let kind = decode_itimer_kind(ui64(params, 0));
            let desired = decode_itimer_status_rv(urv(params, 1));
            let prev = port.setitimer(kind, desired).unwrap_or_else(|e| {
                raise_port_error_as_unix(
                    &e,
                    "setitimer",
                    "",
                    MissingEntryDisposition::RaiseUnixEnoent,
                )
            });
            Some(encode_itimer_status_bits(prev))
        }
        "caml_unix_alarm" | "unix_alarm" => {
            let secs = u64::try_from(ui64(params, 0).max(0)).unwrap_or(0);
            let desired = IntervalTimerStatus {
                interval_micros: 0,
                value_micros: secs.saturating_mul(1_000_000),
            };
            let prev = port
                .setitimer(IntervalTimerKind::Real, desired)
                .unwrap_or_else(|e| {
                    raise_port_error_as_unix(
                        &e,
                        "alarm",
                        "",
                        MissingEntryDisposition::RaiseUnixEnoent,
                    )
                });
            let rem_secs = prev.value_micros.div_ceil(1_000_000);
            Some(tag_int(i64::try_from(rem_secs).unwrap_or(0)))
        }
        _ => dispatch_port_sockopts_and_sigwait(prim, params, port),
    }
}

/// Dispatches integer and `int option` socket options against `port`, delegating float/error/`sigwait`.
///
/// # Arguments
/// * `prim` - Runtime primitive name.
/// * `params` - Raw signed `i64` OCaml argument slice.
/// * `port` - Injected [`OsUnixSyscallPort`].
///
/// # Returns
/// `Some(result_bits)` when `prim` matches, or `None`.
fn dispatch_port_sockopts_and_sigwait(
    prim: &str,
    params: &[i64],
    port: &dyn OsUnixSyscallPort,
) -> Option<i64> {
    match prim {
        "caml_unix_getsockopt_int" | "unix_getsockopt_int" => {
            let sock = OsDescriptor::new(ui64(params, 0));
            let opt = decode_socket_int_opt(ui64(params, 1));
            let v = port.getsockopt_int(sock, opt).unwrap_or_else(|e| {
                raise_port_error_as_unix(
                    &e,
                    "getsockopt_int",
                    "",
                    MissingEntryDisposition::RaiseUnixEnoent,
                )
            });
            Some(tag_int(i64::from(v)))
        }
        "caml_unix_setsockopt_int" | "unix_setsockopt_int" => {
            let sock = OsDescriptor::new(ui64(params, 0));
            let opt = decode_socket_int_opt(ui64(params, 1));
            if let Err(e) = port.setsockopt_int(sock, opt, ui32(params, 2)) {
                raise_port_error_as_unix(
                    &e,
                    "setsockopt_int",
                    "",
                    MissingEntryDisposition::RaiseUnixEnoent,
                );
            }
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_getsockopt_optint" | "unix_getsockopt_optint" => {
            let sock = OsDescriptor::new(ui64(params, 0));
            let v = port
                .getsockopt_optint(sock, SocketOptIntOption::LingerSeconds)
                .unwrap_or_else(|e| {
                    raise_port_error_as_unix(
                        &e,
                        "getsockopt_optint",
                        "",
                        MissingEntryDisposition::RaiseUnixEnoent,
                    )
                });
            Some(encode_int_option_bits(v))
        }
        "caml_unix_setsockopt_optint" | "unix_setsockopt_optint" => {
            let sock = OsDescriptor::new(ui64(params, 0));
            let val = decode_int_option_rv(urv(params, 2));
            if let Err(e) = port.setsockopt_optint(sock, SocketOptIntOption::LingerSeconds, val) {
                raise_port_error_as_unix(
                    &e,
                    "setsockopt_optint",
                    "",
                    MissingEntryDisposition::RaiseUnixEnoent,
                );
            }
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        _ => dispatch_port_sockopts_float_err_sigwait(prim, params, port),
    }
}

/// Dispatches float/error socket options and `sigwait` against `port`.
///
/// # Arguments
/// * `prim` - Runtime primitive name.
/// * `params` - Raw signed `i64` OCaml argument slice.
/// * `port` - Injected [`OsUnixSyscallPort`].
///
/// # Returns
/// `Some(result_bits)` when `prim` matches, or `None`.
fn dispatch_port_sockopts_float_err_sigwait(
    prim: &str,
    params: &[i64],
    port: &dyn OsUnixSyscallPort,
) -> Option<i64> {
    match prim {
        "caml_unix_getsockopt_float" | "unix_getsockopt_float" => {
            let sock = OsDescriptor::new(ui64(params, 0));
            let opt = decode_socket_float_opt(ui64(params, 1));
            let micros = port.getsockopt_float(sock, opt).unwrap_or_else(|e| {
                raise_port_error_as_unix(
                    &e,
                    "getsockopt_float",
                    "",
                    MissingEntryDisposition::RaiseUnixEnoent,
                )
            });
            Some(ubox_f64(super::super::memprof::u64_to_f64(micros) * 1.0e-6))
        }
        "caml_unix_setsockopt_float" | "unix_setsockopt_float" => {
            let sock = OsDescriptor::new(ui64(params, 0));
            let opt = decode_socket_float_opt(ui64(params, 1));
            let micros = seconds_f64_to_micros(uf64(params, 2));
            if let Err(e) = port.setsockopt_float(sock, opt, micros) {
                raise_port_error_as_unix(
                    &e,
                    "setsockopt_float",
                    "",
                    MissingEntryDisposition::RaiseUnixEnoent,
                );
            }
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_getsockopt_error" | "unix_getsockopt_error" => {
            let sock = OsDescriptor::new(ui64(params, 0));
            let err_opt = port.getsockopt_error(sock).unwrap_or_else(|e| {
                raise_port_error_as_unix(
                    &e,
                    "getsockopt_error",
                    "",
                    MissingEntryDisposition::RaiseUnixEnoent,
                )
            });
            Some(encode_unix_error_option_bits(err_opt))
        }
        "caml_unix_sigwait" | "unix_sigwait" => {
            let mask: Vec<i32> = decode_int_list(urv(params, 0))
                .into_iter()
                .filter_map(|v| i32::try_from(v).ok())
                .collect();
            // SAFETY: Releasing runtime lock while awaiting signal delivery on `port`.
            unsafe { super::super::caml_release_runtime_system() };
            let res = port.sigwait(&mask);
            unsafe { super::super::caml_acquire_runtime_system() };
            let sig = res.unwrap_or_else(|e| {
                raise_port_error_as_unix(
                    &e,
                    "sigwait",
                    "",
                    MissingEntryDisposition::RaiseUnixEnoent,
                )
            });
            Some(tag_int(i64::from(sig)))
        }
        _ => None,
    }
}
