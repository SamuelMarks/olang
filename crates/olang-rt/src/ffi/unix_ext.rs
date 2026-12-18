// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Complete POSIX `termios`, passwd/group/network DB, interval timers, typed socket options,
//! `sigwait`, and portable `Win32UnixBridge` subsystems for `Unix`.

use std::collections::{BTreeMap, VecDeque};
#[cfg(unix)]
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::net::{IpAddr, Ipv4Addr};
use std::path::{Path, PathBuf};
#[cfg(any(unix, windows))]
use std::ptr;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use olang_error::{OlangError, OlangResult};
use olang_ports::fs::{FsPort, StdFs};
use olang_ports::unix_sys::{
    GroupRecord, HostUnixSyscallAdapter, IntervalTimerKind, IntervalTimerStatus, OsDescriptor,
    OsUnixSyscallPort, SocketFloatOption, SocketIntOption, SocketOptIntOption, SpawnedProcessId,
    TerminalCanonicalPolicy, TerminalEchoPolicy, TerminalFlowAction, TerminalFlushQueue,
    TerminalIoAttributes, TerminalWhenAction, UserPasswdRecord,
};
use olang_types::modes::ProcessExitCode;
use olang_types::ocaml_abi::{BlockTag, OcamlInt63};

use crate::value::RuntimeValue;

#[cfg(unix)]
use super::super::c_str_bytes;
use super::super::{or_raise_invalid_arg, raise_named_with_rust_str};
use super::{
    alloc_str_rv, alloc_tuple_or_adt, build_ocaml_list, decode_int_list, errno_to_unix_error_rv,
    raise_unix_errno, raise_unix_ordinal, tag_int, ubox_f64, ubox_i64, uboxed_i64, ucstr_arg, uf64,
    ui32, ui64, urv, ustr_vec,
};

// ============================================================================
// Shared OCaml ABI encoders & decoders for `Unix` extension records/tuples
// ============================================================================

/// Raises OCaml `Not_found` across the active domain exception trap.
fn raise_not_found() -> ! {
    let pkt = super::super::alloc_exn_packet_named("Not_found", &[]);
    // SAFETY: Unwinding `Not_found` across the active `CamlDomainState::exn_handler` trap.
    unsafe { super::super::raise_raw_bucket_noreturn(pkt.raw()) }
}

/// Raises OCaml `End_of_file` across the active domain exception trap.
fn raise_end_of_file() -> ! {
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
fn netdb_static_mutex() -> &'static Mutex<()> {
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

/// Dispatches all `Unix` extension primitives on the running host (`#[cfg(unix)]` live POSIX + `#[cfg(not(unix))]` [`Win32UnixBridge`]).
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
    super::require_posix_ok(rc_get, "tcsetattr", "");
    let rec = OcamlTerminalIoRecord::from_ocaml_rv(urv(params, 2));
    if !apply_ocaml_record_to_termios(rec, &mut tio) {
        raise_unix_ordinal(12, "tcsetattr", "");
    }
    // SAFETY: Applying validated `tio` via `raw_tcsetattr`.
    let rc_set = unsafe { (hooks.raw_tcsetattr)(fd, action, &raw const tio) };
    super::require_posix_ok(rc_set, "tcsetattr", "");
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
            super::require_posix_ok(rc, "tcgetattr", "");
            Some(termios_to_ocaml_record(&tio).to_ocaml_bits())
        }
        "caml_unix_tcsetattr" | "unix_tcsetattr" => Some(exec_posix_tcsetattr(params, hooks)),
        "caml_unix_tcsendbreak" | "unix_tcsendbreak" => {
            // SAFETY: Calling `raw_tcsendbreak(fd, duration)`.
            let rc = unsafe { (hooks.raw_tcsendbreak)(ui32(params, 0), ui32(params, 1)) };
            super::require_posix_ok(rc, "tcsendbreak", "");
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_tcdrain" | "unix_tcdrain" => {
            let fd = ui32(params, 0);
            // SAFETY: Releasing runtime lock around potentially blocking `tcdrain`.
            unsafe { super::super::caml_release_runtime_system() };
            let rc = unsafe { (hooks.raw_tcdrain)(fd) };
            unsafe { super::super::caml_acquire_runtime_system() };
            super::require_posix_ok(rc, "tcdrain", "");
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
            super::require_posix_ok(rc, "tcflush", "");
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
            super::require_posix_ok(rc, "tcflow", "");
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
            super::require_posix_ok(rc, "initgroups", &user_s);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_setuid" | "unix_setuid" => {
            let uid = ui32(params, 0).cast_unsigned();
            // SAFETY: Invoking `raw_setuid`.
            super::require_posix_ok(unsafe { (hooks.raw_setuid)(uid) }, "setuid", "");
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_setgid" | "unix_setgid" => {
            let gid = ui32(params, 0).cast_unsigned();
            // SAFETY: Invoking `raw_setgid`.
            super::require_posix_ok(unsafe { (hooks.raw_setgid)(gid) }, "setgid", "");
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_setsid" | "unix_setsid" => {
            // SAFETY: Invoking `raw_setsid`.
            let sid = super::require_posix_nonneg(
                i64::from(unsafe { (hooks.raw_setsid)() }),
                "setsid",
                "",
            );
            Some(tag_int(sid))
        }
        "caml_unix_chroot" | "unix_chroot" => {
            let (c_path, path_s) = ucstr_arg(params, 0, "chroot");
            // SAFETY: `c_path` is a valid NUL-terminated C string.
            super::require_posix_ok(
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

/// Executes reentrant `getpwnam_r` (`by_name = true`) or `getpwuid_r` (`by_name = false`).
///
/// # Arguments
/// * `params` - `[name_str]` or `[uid_int]`.
/// * `by_name` - `true` for `getpwnam_r`, `false` for `getpwuid_r`.
///
/// # Returns
/// 7-field `Unix.passwd_entry` block bits.
#[cfg(unix)]
fn exec_posix_getpw(params: &[i64], by_name: bool) -> i64 {
    let sname = if by_name { "getpwnam" } else { "getpwuid" };
    // SAFETY: `libc::passwd` is plain-old-data safe to zero-initialize.
    let mut pwd: libc::passwd = unsafe { core::mem::zeroed() };
    let mut buf = vec![0_u8; 16_384];
    let mut out_ptr: *mut libc::passwd = ptr::null_mut();
    let rc = if by_name {
        let (c_name, _) = ucstr_arg(params, 0, sname);
        // SAFETY: `c_name`, `pwd`, `buf`, and `out_ptr` are valid stack/heap buffers.
        unsafe {
            libc::getpwnam_r(
                c_name.as_ptr(),
                &raw mut pwd,
                buf.as_mut_ptr().cast::<c_char>(),
                buf.len(),
                &raw mut out_ptr,
            )
        }
    } else {
        let uid = ui32(params, 0).cast_unsigned();
        // SAFETY: `pwd`, `buf`, and `out_ptr` are valid stack/heap buffers.
        unsafe {
            libc::getpwuid_r(
                uid,
                &raw mut pwd,
                buf.as_mut_ptr().cast::<c_char>(),
                buf.len(),
                &raw mut out_ptr,
            )
        }
    };
    check_reentrant_db_status(rc, out_ptr.addr(), sname);
    let c_bytes = |p: *mut c_char| -> Vec<u8> {
        // SAFETY: `c_str_bytes` handles `NULL` safely and copies out of `buf` before `buf` drops.
        unsafe { c_str_bytes(p.cast_const()) }.to_vec()
    };
    #[cfg(all(target_os = "android", target_pointer_width = "32"))]
    let gecos = Vec::new();
    #[cfg(not(all(target_os = "android", target_pointer_width = "32")))]
    let gecos = c_bytes(pwd.pw_gecos);
    encode_passwd_entry_bits(
        &c_bytes(pwd.pw_name),
        &c_bytes(pwd.pw_passwd),
        pwd.pw_uid,
        pwd.pw_gid,
        &gecos,
        &c_bytes(pwd.pw_dir),
        &c_bytes(pwd.pw_shell),
    )
}

/// Executes reentrant `getgrnam_r` (`by_name = true`) or `getgrgid_r` (`by_name = false`).
///
/// # Arguments
/// * `params` - `[name_str]` or `[gid_int]`.
/// * `by_name` - `true` for `getgrnam_r`, `false` for `getgrgid_r`.
///
/// # Returns
/// 4-field `Unix.group_entry` block bits.
#[cfg(unix)]
fn exec_posix_getgr(params: &[i64], by_name: bool) -> i64 {
    let sname = if by_name { "getgrnam" } else { "getgrgid" };
    // SAFETY: `libc::group` is plain-old-data safe to zero-initialize.
    let mut grp: libc::group = unsafe { core::mem::zeroed() };
    let mut buf = vec![0_u8; 32_768];
    let mut out_ptr: *mut libc::group = ptr::null_mut();
    let rc = if by_name {
        let (c_name, _) = ucstr_arg(params, 0, sname);
        // SAFETY: `c_name`, `grp`, `buf`, and `out_ptr` are valid stack/heap buffers.
        unsafe {
            libc::getgrnam_r(
                c_name.as_ptr(),
                &raw mut grp,
                buf.as_mut_ptr().cast::<c_char>(),
                buf.len(),
                &raw mut out_ptr,
            )
        }
    } else {
        let gid = ui32(params, 0).cast_unsigned();
        // SAFETY: `grp`, `buf`, and `out_ptr` are valid stack/heap buffers.
        unsafe {
            libc::getgrgid_r(
                gid,
                &raw mut grp,
                buf.as_mut_ptr().cast::<c_char>(),
                buf.len(),
                &raw mut out_ptr,
            )
        }
    };
    check_reentrant_db_status(rc, out_ptr.addr(), sname);
    // SAFETY: `grp` string pointers reference `buf`, copied before `buf` drops.
    let name_b = unsafe { c_str_bytes(grp.gr_name.cast_const()) }.to_vec();
    // SAFETY: `gr_passwd` is `NULL` or a NUL-terminated string inside `buf`.
    let pass_b = unsafe { c_str_bytes(grp.gr_passwd.cast_const()) }.to_vec();
    // SAFETY: `gr_mem` is `NULL` or a `NULL`-terminated `char **` inside `buf`.
    let members = unsafe { read_null_terminated_cstr_array(grp.gr_mem.cast_const()) };
    encode_group_entry_bits(&name_b, &pass_b, grp.gr_gid, &members)
}

/// Queries supplementary group IDs of the calling POSIX process (`getgroups`).
///
/// # Arguments
/// * `hooks` - [`PosixExtKernelHooks`].
///
/// # Returns
/// OCaml `int array` `RuntimeValue` bits.
#[cfg(unix)]
fn exec_posix_getgroups(hooks: PosixExtKernelHooks) -> i64 {
    // SAFETY: `raw_getgroups(0, NULL)` queries the supplementary group count without writing.
    let count_raw = unsafe { (hooks.raw_getgroups)(0, ptr::null_mut()) };
    let count = usize::try_from(super::require_posix_nonneg(
        i64::from(count_raw),
        "getgroups",
        "",
    ))
    .unwrap_or(0);
    if count == 0 {
        return alloc_tuple_or_adt(0, &[]).raw().cast_signed();
    }
    let mut gids = vec![0_u32; count];
    let cap_i32 = c_int::try_from(gids.len()).unwrap_or(0);
    // SAFETY: `gids` has capacity `cap_i32` elements of `gid_t` (`u32`).
    let got_raw = unsafe { (hooks.raw_getgroups)(cap_i32, gids.as_mut_ptr()) };
    let got = usize::try_from(super::require_posix_nonneg(
        i64::from(got_raw),
        "getgroups",
        "",
    ))
    .unwrap_or(0);
    let words: Vec<u64> = gids
        .into_iter()
        .take(got)
        .map(|g| RuntimeValue::from_i64_wrapping(i64::from(g)).raw())
        .collect();
    alloc_tuple_or_adt(0, &words).raw().cast_signed()
}

/// Dispatches `getitimer`, `setitimer`, `alarm`, `mkfifo` (`unix_mkfifo`), and `utimes` on POSIX hosts.
///
/// # Arguments
/// * `prim` - Runtime primitive symbol.
/// * `params` - Raw signed `i64` OCaml argument slice.
///
/// # Returns
/// `Some(result_bits)` when matched, or `None`.
#[cfg(unix)]
fn dispatch_posix_itimer_and_fs(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "unix_mkfifo" => {
            let (c_path, path_s) = ucstr_arg(params, 0, "mkfifo");
            let mode = libc::mode_t::try_from(ui64(params, 1) & 0o7777).unwrap_or(0o666);
            // SAFETY: `c_path` is a valid NUL-terminated path.
            super::require_posix_ok(
                unsafe { libc::mkfifo(c_path.as_ptr(), mode) },
                "mkfifo",
                &path_s,
            );
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_utimes" | "unix_utimes" => {
            let (c_path, path_s) = ucstr_arg(params, 0, "utimes");
            let atime = uf64(params, 1);
            let mtime = uf64(params, 2);
            let rc = if atime == 0.0 && mtime == 0.0 {
                // SAFETY: `utimes(path, NULL)` sets timestamps to current wall time.
                unsafe { libc::utimes(c_path.as_ptr(), ptr::null()) }
            } else {
                let tvs = [seconds_to_timeval(atime), seconds_to_timeval(mtime)];
                // SAFETY: `tvs` is a 2-element `[atime, mtime]` `libc::timeval` array.
                unsafe { libc::utimes(c_path.as_ptr(), tvs.as_ptr()) }
            };
            super::require_posix_ok(rc, "utimes", &path_s);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_getitimer" | "unix_getitimer" => {
            let which = itimer_kind_to_posix(decode_itimer_kind(ui64(params, 0)));
            // SAFETY: `libc::itimerval` is plain-old-data safe to zero-initialize.
            let mut cur: libc::itimerval = unsafe { core::mem::zeroed() };
            // SAFETY: Querying interval timer `which` into `cur`.
            super::require_posix_ok(
                unsafe { libc::getitimer(which, &raw mut cur) },
                "getitimer",
                "",
            );
            Some(encode_itimer_status_bits(itimerval_to_status(&cur)))
        }
        "caml_unix_setitimer" | "unix_setitimer" => {
            let which = itimer_kind_to_posix(decode_itimer_kind(ui64(params, 0)));
            let desired = status_to_itimerval(decode_itimer_status_rv(urv(params, 1)));
            // SAFETY: `libc::itimerval` is plain-old-data safe to zero-initialize.
            let mut old: libc::itimerval = unsafe { core::mem::zeroed() };
            // SAFETY: Updating interval timer `which` and capturing previous timer in `old`.
            let rc = unsafe { libc::setitimer(which, &raw const desired, &raw mut old) };
            super::require_posix_ok(rc, "setitimer", "");
            Some(encode_itimer_status_bits(itimerval_to_status(&old)))
        }
        "caml_unix_alarm" | "unix_alarm" => {
            let secs = libc::c_uint::try_from(ui64(params, 0).max(0)).unwrap_or(0);
            // SAFETY: `libc::alarm` is always safe and returns remaining seconds of prior alarm.
            let prev = unsafe { libc::alarm(secs) };
            Some(tag_int(i64::from(prev)))
        }
        _ => None,
    }
}

/// Converts [`IntervalTimerKind`] to its POSIX `ITIMER_*` selector constant.
///
/// # Arguments
/// * `kind` - [`IntervalTimerKind`].
///
/// # Returns
/// POSIX `c_int` selector (`ITIMER_REAL`, `ITIMER_VIRTUAL`, or `ITIMER_PROF`).
#[cfg(unix)]
const fn itimer_kind_to_posix(kind: IntervalTimerKind) -> c_int {
    match kind {
        IntervalTimerKind::Real => libc::ITIMER_REAL,
        IntervalTimerKind::Virtual => libc::ITIMER_VIRTUAL,
        IntervalTimerKind::Prof => libc::ITIMER_PROF,
    }
}

/// Converts `seconds` (`f64`) into a POSIX `libc::timeval`.
///
/// # Arguments
/// * `seconds` - Floating-point seconds (`>= 0.0`).
///
/// # Returns
/// Populated `libc::timeval`.
#[cfg(unix)]
fn seconds_to_timeval(seconds: f64) -> libc::timeval {
    let micros = seconds_f64_to_micros(seconds);
    micros_to_timeval(micros)
}

/// Converts whole `micros` (`u64`) into a POSIX `libc::timeval`.
///
/// # Arguments
/// * `micros` - Duration in microseconds.
///
/// # Returns
/// Populated `libc::timeval`.
#[cfg(unix)]
fn micros_to_timeval(micros: u64) -> libc::timeval {
    let secs_u64 = micros.checked_div(1_000_000).unwrap_or(0);
    let rem_u64 = micros.checked_rem(1_000_000).unwrap_or(0);
    let sec_part: libc::time_t = i64::try_from(secs_u64).unwrap_or(0);
    let usec_part = rem_u64.try_into().unwrap_or(0);
    libc::timeval {
        tv_sec: sec_part,
        tv_usec: usec_part,
    }
}

/// Converts a POSIX `libc::timeval` into total microseconds (`u64`).
///
/// # Arguments
/// * `tv` - Borrowed `libc::timeval`.
///
/// # Returns
/// Total microseconds.
#[cfg(unix)]
fn timeval_to_micros(tv: &libc::timeval) -> u64 {
    let s = u64::try_from(tv.tv_sec).unwrap_or(0);
    let us_i64: i64 = tv.tv_usec.into();
    let us = u64::try_from(us_i64.max(0)).unwrap_or(0);
    s.saturating_mul(1_000_000).saturating_add(us)
}

/// Converts a POSIX `libc::itimerval` into [`IntervalTimerStatus`].
///
/// # Arguments
/// * `itv` - Borrowed `libc::itimerval`.
///
/// # Returns
/// Equivalent [`IntervalTimerStatus`].
#[cfg(unix)]
fn itimerval_to_status(itv: &libc::itimerval) -> IntervalTimerStatus {
    IntervalTimerStatus {
        interval_micros: timeval_to_micros(&itv.it_interval),
        value_micros: timeval_to_micros(&itv.it_value),
    }
}

/// Converts [`IntervalTimerStatus`] into a POSIX `libc::itimerval`.
///
/// # Arguments
/// * `st` - [`IntervalTimerStatus`].
///
/// # Returns
/// Equivalent `libc::itimerval`.
#[cfg(unix)]
fn status_to_itimerval(st: IntervalTimerStatus) -> libc::itimerval {
    libc::itimerval {
        it_interval: micros_to_timeval(st.interval_micros),
        it_value: micros_to_timeval(st.value_micros),
    }
}

/// Dispatches POSIX Network DB primitives (`getnameinfo`, `gethostbyname`, `gethostbyaddr`, `getprotobyname`, `getservbyname`).
///
/// # Arguments
/// * `prim` - Runtime primitive symbol.
/// * `params` - Raw signed `i64` OCaml argument slice.
/// * `hooks` - [`PosixExtKernelHooks`].
///
/// # Returns
/// `Some(result_bits)` when matched, or `None`.
#[cfg(unix)]
fn dispatch_posix_netdb(prim: &str, params: &[i64], hooks: PosixExtKernelHooks) -> Option<i64> {
    match prim {
        "caml_unix_getnameinfo" | "unix_getnameinfo" => Some(exec_posix_getnameinfo(params, hooks)),
        "caml_unix_gethostbyname" | "unix_gethostbyname" => {
            Some(exec_posix_gethostbyname(params, hooks))
        }
        "caml_unix_gethostbyaddr" | "unix_gethostbyaddr" => {
            Some(exec_posix_gethostbyaddr(params, hooks))
        }
        "caml_unix_getprotobyname" | "unix_getprotobyname" => {
            Some(exec_posix_getprotobyname(params))
        }
        "caml_unix_getprotobynumber" | "unix_getprotobynumber" => {
            Some(exec_posix_getprotobynumber(params))
        }
        "caml_unix_getservbyname" | "unix_getservbyname" => Some(exec_posix_getservbyname(params)),
        "caml_unix_getservbyport" | "unix_getservbyport" => Some(exec_posix_getservbyport(params)),
        _ => None,
    }
}

/// Resolves a socket address into `(ni_hostname, ni_service)` via `hooks.raw_getnameinfo`.
///
/// # Arguments
/// * `params` - `[sockaddr_rv, getnameinfo_option_list]`.
/// * `hooks` - [`PosixExtKernelHooks`].
///
/// # Returns
/// 2-tuple `(ni_hostname, ni_service)` bits (raising `Not_found` on lookup failure).
#[cfg(unix)]
fn exec_posix_getnameinfo(params: &[i64], hooks: PosixExtKernelHooks) -> i64 {
    let (storage, salen) = super::encode_sockaddr_storage(urv(params, 0), "getnameinfo");
    let mut flags: c_int = 0;
    for ord in decode_int_list(urv(params, 1)) {
        match ord {
            0 => flags |= libc::NI_NOFQDN,
            1 => flags |= libc::NI_NUMERICHOST,
            2 => flags |= libc::NI_NAMEREQD,
            3 => flags |= libc::NI_NUMERICSERV,
            _ => flags |= libc::NI_DGRAM,
        }
    }
    let mut host_buf = vec![0_u8; 1025];
    let mut serv_buf = vec![0_u8; 32];
    let hlen = host_buf.len().try_into().unwrap_or(0);
    let serv_cap = serv_buf.len().try_into().unwrap_or(0);
    // SAFETY: Releasing runtime lock around potentially blocking reverse-DNS `getnameinfo`.
    unsafe { super::super::caml_release_runtime_system() };
    let rc = unsafe {
        (hooks.raw_getnameinfo)(
            (&raw const storage).cast::<libc::sockaddr>(),
            salen,
            host_buf.as_mut_ptr().cast::<c_char>(),
            hlen,
            serv_buf.as_mut_ptr().cast::<c_char>(),
            serv_cap,
            flags,
        )
    };
    unsafe { super::super::caml_acquire_runtime_system() };
    if rc != 0 {
        raise_not_found();
    }
    let h_end = host_buf
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(host_buf.len());
    let s_end = serv_buf
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(serv_buf.len());
    let h_rv = alloc_str_rv(host_buf.get(..h_end).unwrap_or_default());
    let s_rv = alloc_str_rv(serv_buf.get(..s_end).unwrap_or_default());
    alloc_tuple_or_adt(0, &[h_rv.raw(), s_rv.raw()])
        .raw()
        .cast_signed()
}

/// Resolves a hostname into a 4-tuple `(h_name, h_aliases_arr, h_addrtype, h_addr_list_arr)` via `hooks.raw_getaddrinfo`.
///
/// # Arguments
/// * `params` - `[hostname_str]`.
/// * `hooks` - [`PosixExtKernelHooks`].
///
/// # Returns
/// 4-field `Unix.host_entry` block bits (raising `Not_found` on failure).
#[cfg(unix)]
fn exec_posix_gethostbyname(params: &[i64], hooks: PosixExtKernelHooks) -> i64 {
    let raw = ustr_vec(params, 0);
    if raw.is_empty() {
        raise_not_found();
    }
    let Ok(c_host) = CString::new(raw.clone()) else {
        raise_not_found();
    };
    // SAFETY: `libc::addrinfo` is plain-old-data safe to zero-initialize.
    let mut hints: libc::addrinfo = unsafe { core::mem::zeroed() };
    hints.ai_flags = libc::AI_CANONNAME;
    hints.ai_family = libc::AF_UNSPEC;
    let mut res_ptr: *mut libc::addrinfo = ptr::null_mut();
    // SAFETY: Releasing runtime lock around DNS `getaddrinfo`.
    unsafe { super::super::caml_release_runtime_system() };
    let rc = unsafe {
        (hooks.raw_getaddrinfo)(
            c_host.as_ptr(),
            ptr::null(),
            &raw const hints,
            &raw mut res_ptr,
        )
    };
    unsafe { super::super::caml_acquire_runtime_system() };
    if rc != 0 {
        raise_not_found();
    }
    // SAFETY: Walking `res_ptr` (`NULL`-safe) and freeing non-null chain via `freeaddrinfo`.
    let parsed = unsafe { extract_host_entry_from_addrinfo(res_ptr.cast_const(), &raw) };
    if !res_ptr.is_null() {
        unsafe { libc::freeaddrinfo(res_ptr) };
    }
    let Some((canon, aliases, dom_ord, addrs)) = parsed else {
        raise_not_found();
    };
    let fields = [
        alloc_str_rv(&canon).raw(),
        alloc_string_array_rv(&aliases).raw(),
        RuntimeValue::from_i64_wrapping(dom_ord).raw(),
        alloc_string_array_rv(&addrs).raw(),
    ];
    alloc_tuple_or_adt(0, &fields).raw().cast_signed()
}

/// Extracts `(h_name, h_aliases, domain_ord, h_addr_list)` from a `libc::addrinfo` chain.
///
/// # Arguments
/// * `cur` - Head of `libc::addrinfo` linked list.
/// * `query_name` - Original queried hostname bytes.
///
/// Canonical `(canon_name, aliases, domain_ord, ip_octets_list)` tuple extracted from `getaddrinfo`.
#[cfg(unix)]
pub type ExtractedHostEntry = (Vec<u8>, Vec<Vec<u8>>, i64, Vec<Vec<u8>>);

/// Extracts `(canon_name, aliases, domain_ord, ip_octets_list)` from a linked `libc::addrinfo` chain.
///
/// # Arguments
/// * `cur` - Head pointer of a `libc::addrinfo` chain (`NULL` returns `None`).
/// * `query_name` - Fallback canonical name when `ai_canonname` is absent.
///
/// # Returns
/// `Some((canon_name, aliases, domain_ord, ip_octets_list))` if at least one IPv4/IPv6 entry exists.
///
/// # Safety
/// `cur` must be `NULL` or a valid `ai_next`-linked chain of `libc::addrinfo` nodes.
#[cfg(unix)]
#[must_use]
pub unsafe fn extract_host_entry_from_addrinfo(
    mut cur: *const libc::addrinfo,
    query_name: &[u8],
) -> Option<ExtractedHostEntry> {
    let mut canon: Option<Vec<u8>> = None;
    let mut target_fam: Option<c_int> = None;
    let mut addrs: Vec<Vec<u8>> = Vec::new();
    while !cur.is_null() {
        // SAFETY: Caller guarantees `cur` points to a readable `libc::addrinfo`.
        let ai = unsafe { &*cur };
        if canon.is_none() && !ai.ai_canonname.is_null() {
            // SAFETY: Non-null `ai_canonname` is a NUL-terminated C string.
            let cb = unsafe { CStr::from_ptr(ai.ai_canonname) }
                .to_bytes()
                .to_vec();
            if !cb.is_empty() {
                canon = Some(cb);
            }
        }
        if !ai.ai_addr.is_null()
            && (ai.ai_family == libc::AF_INET || ai.ai_family == libc::AF_INET6)
        {
            let fam = *target_fam.get_or_insert(ai.ai_family);
            if ai.ai_family == fam {
                let octets = if fam == libc::AF_INET {
                    let sin = ai.ai_addr.cast::<libc::sockaddr_in>();
                    // SAFETY: `ai_family == AF_INET` guarantees `sockaddr_in`.
                    unsafe { (*sin).sin_addr.s_addr }.to_ne_bytes().to_vec()
                } else {
                    let sin6 = ai.ai_addr.cast::<libc::sockaddr_in6>();
                    // SAFETY: `ai_family == AF_INET6` guarantees `sockaddr_in6`.
                    unsafe { (*sin6).sin6_addr.s6_addr }.to_vec()
                };
                if !addrs.contains(&octets) {
                    addrs.push(octets);
                }
            }
        }
        cur = ai.ai_next.cast_const();
    }
    let fam = target_fam?;
    let dom_ord = if fam == libc::AF_INET { 1_i64 } else { 2_i64 };
    let h_name = canon.unwrap_or_else(|| query_name.to_vec());
    let aliases = if h_name == query_name {
        Vec::new()
    } else {
        vec![query_name.to_vec()]
    };
    Some((h_name, aliases, dom_ord, addrs))
}

/// Resolves a 4-byte IPv4 or 16-byte IPv6 `inet_addr` into a 4-field `Unix.host_entry` via `hooks.raw_getnameinfo`.
///
/// # Arguments
/// * `params` - `[inet_addr_str]`.
/// * `hooks` - [`PosixExtKernelHooks`].
///
/// # Returns
/// 4-field `Unix.host_entry` block bits (raising `Not_found` when unresolvable).
#[cfg(unix)]
fn exec_posix_gethostbyaddr(params: &[i64], hooks: PosixExtKernelHooks) -> i64 {
    let ip_raw = ustr_vec(params, 0);
    // SAFETY: `sockaddr_storage` is plain-old-data safe to zero-initialize.
    let mut storage: libc::sockaddr_storage = unsafe { core::mem::zeroed() };
    let (salen, dom_ord) = if let Ok(ip4) = <[u8; 4]>::try_from(ip_raw.as_slice()) {
        let sin = (&raw mut storage).cast::<libc::sockaddr_in>();
        // SAFETY: Populating `sockaddr_in` inside `sockaddr_storage`.
        unsafe {
            (*sin).sin_family = libc::sa_family_t::try_from(libc::AF_INET).unwrap_or(2);
            (*sin).sin_addr.s_addr = u32::from_ne_bytes(ip4);
        }
        (
            libc::socklen_t::try_from(size_of::<libc::sockaddr_in>()).unwrap_or(0),
            1_i64,
        )
    } else if let Ok(ip16) = <[u8; 16]>::try_from(ip_raw.as_slice()) {
        let sin6 = (&raw mut storage).cast::<libc::sockaddr_in6>();
        // SAFETY: Populating `sockaddr_in6` inside `sockaddr_storage`.
        unsafe {
            (*sin6).sin6_family = libc::sa_family_t::try_from(libc::AF_INET6).unwrap_or(10);
            (*sin6).sin6_addr.s6_addr = ip16;
        }
        (
            libc::socklen_t::try_from(size_of::<libc::sockaddr_in6>()).unwrap_or(0),
            2_i64,
        )
    } else {
        raise_unix_ordinal(12, "gethostbyaddr", "");
    };
    let mut host_buf = vec![0_u8; 1025];
    let hlen = host_buf.len().try_into().unwrap_or(0);
    // SAFETY: Releasing runtime lock around `getnameinfo(..., NI_NAMEREQD)`.
    unsafe { super::super::caml_release_runtime_system() };
    let rc = unsafe {
        (hooks.raw_getnameinfo)(
            (&raw const storage).cast::<libc::sockaddr>(),
            salen,
            host_buf.as_mut_ptr().cast::<c_char>(),
            hlen,
            ptr::null_mut(),
            0,
            libc::NI_NAMEREQD,
        )
    };
    unsafe { super::super::caml_acquire_runtime_system() };
    if rc != 0 {
        raise_not_found();
    }
    let h_end = host_buf
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(host_buf.len());
    let h_name = host_buf.get(..h_end).unwrap_or_default();
    let fields = [
        alloc_str_rv(h_name).raw(),
        alloc_string_array_rv(&[]).raw(),
        RuntimeValue::from_i64_wrapping(dom_ord).raw(),
        alloc_string_array_rv(&[ip_raw]).raw(),
    ];
    alloc_tuple_or_adt(0, &fields).raw().cast_signed()
}

/// Copies a `libc::protoent` pointer into an OCaml `Unix.protocol_entry` 3-field block, or raises `Not_found` when null.
///
/// # Arguments
/// * `p` - Raw `*mut libc::protoent` returned under [`netdb_static_mutex`].
/// * `guard` - Active [`netdb_static_mutex`] guard dropped prior to OCaml heap allocation.
///
/// # Returns
/// 3-field `Unix.protocol_entry` block bits.
#[cfg(unix)]
fn encode_protoent_or_raise(p: *mut libc::protoent, guard: std::sync::MutexGuard<'_, ()>) -> i64 {
    let entry_opt = if p.is_null() {
        None
    } else {
        // SAFETY: Non-null `p` points to a valid `libc::protoent` copied before releasing `guard`.
        unsafe {
            let name_b = c_str_bytes((*p).p_name.cast_const()).to_vec();
            let aliases = read_null_terminated_cstr_array((*p).p_aliases.cast_const());
            let proto_num = i64::from((*p).p_proto);
            Some((name_b, aliases, proto_num))
        }
    };
    drop(guard);
    let Some((name_b, aliases, proto_num)) = entry_opt else {
        raise_not_found();
    };
    let fields = [
        alloc_str_rv(&name_b).raw(),
        alloc_string_array_rv(&aliases).raw(),
        RuntimeValue::from_i64_wrapping(proto_num).raw(),
    ];
    alloc_tuple_or_adt(0, &fields).raw().cast_signed()
}

/// Looks up a protocol entry by name (`getprotobyname`), returning `(p_name, p_aliases_arr, p_proto)`.
///
/// # Arguments
/// * `params` - `[proto_name_str]`.
///
/// # Returns
/// 3-field `Unix.protocol_entry` block bits (raising `Not_found` when absent).
#[cfg(unix)]
fn exec_posix_getprotobyname(params: &[i64]) -> i64 {
    let (c_name, _) = ucstr_arg(params, 0, "getprotobyname");
    let guard = netdb_static_mutex()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    // SAFETY: `getprotobyname` is synchronized under `netdb_static_mutex`.
    let p = unsafe { libc::getprotobyname(c_name.as_ptr()) };
    encode_protoent_or_raise(p, guard)
}

/// Looks up a protocol entry by protocol number (`getprotobynumber`), returning `(p_name, p_aliases_arr, p_proto)`.
///
/// # Arguments
/// * `params` - `[proto_number_int]`.
///
/// # Returns
/// 3-field `Unix.protocol_entry` block bits (raising `Not_found` when absent).
#[cfg(unix)]
fn exec_posix_getprotobynumber(params: &[i64]) -> i64 {
    let proto = c_int::try_from(ui64(params, 0)).unwrap_or(-1);
    let guard = netdb_static_mutex()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    // SAFETY: `getprotobynumber` is synchronized under `netdb_static_mutex`.
    let p = unsafe { libc::getprotobynumber(proto) };
    encode_protoent_or_raise(p, guard)
}

/// Copies a `libc::servent` pointer into an OCaml `Unix.service_entry` 4-field block, or raises `Not_found` when null.
///
/// # Arguments
/// * `s` - Raw `*mut libc::servent` returned under [`netdb_static_mutex`].
/// * `guard` - Active [`netdb_static_mutex`] guard dropped prior to OCaml heap allocation.
///
/// # Returns
/// 4-field `Unix.service_entry` block bits.
#[cfg(unix)]
fn encode_servent_or_raise(s: *mut libc::servent, guard: std::sync::MutexGuard<'_, ()>) -> i64 {
    let entry_opt = if s.is_null() {
        None
    } else {
        // SAFETY: Non-null `s` points to a valid `libc::servent` copied before releasing `guard`.
        unsafe {
            let name_b = c_str_bytes((*s).s_name.cast_const()).to_vec();
            let aliases = read_null_terminated_cstr_array((*s).s_aliases.cast_const());
            let raw_port = i64::from((*s).s_port) & 0xFFFF;
            let port_host = i64::from(u16::from_be(u16::try_from(raw_port).unwrap_or(0)));
            let proto_b = c_str_bytes((*s).s_proto.cast_const()).to_vec();
            Some((name_b, aliases, port_host, proto_b))
        }
    };
    drop(guard);
    let Some((name_b, aliases, port_host, proto_b)) = entry_opt else {
        raise_not_found();
    };
    let fields = [
        alloc_str_rv(&name_b).raw(),
        alloc_string_array_rv(&aliases).raw(),
        RuntimeValue::from_i64_wrapping(port_host).raw(),
        alloc_str_rv(&proto_b).raw(),
    ];
    alloc_tuple_or_adt(0, &fields).raw().cast_signed()
}

/// Looks up a service entry (`getservbyname`), returning `(s_name, s_aliases_arr, s_port, s_proto)`.
///
/// # Arguments
/// * `params` - `[service_name_str, proto_name_str]`.
///
/// # Returns
/// 4-field `Unix.service_entry` block bits (raising `Not_found` when absent).
#[cfg(unix)]
fn exec_posix_getservbyname(params: &[i64]) -> i64 {
    let (c_name, _) = ucstr_arg(params, 0, "getservbyname");
    let (c_proto, proto_s) = ucstr_arg(params, 1, "getservbyname");
    let proto_ptr = if proto_s.is_empty() {
        ptr::null()
    } else {
        c_proto.as_ptr()
    };
    let guard = netdb_static_mutex()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    // SAFETY: `getservbyname` is synchronized under `netdb_static_mutex`.
    let s = unsafe { libc::getservbyname(c_name.as_ptr(), proto_ptr) };
    encode_servent_or_raise(s, guard)
}

/// Looks up a service entry by port (`getservbyport`), returning `(s_name, s_aliases_arr, s_port, s_proto)`.
///
/// # Arguments
/// * `params` - `[port_int, proto_name_str]`.
///
/// # Returns
/// 4-field `Unix.service_entry` block bits (raising `Not_found` when absent).
#[cfg(unix)]
fn exec_posix_getservbyport(params: &[i64]) -> i64 {
    let raw_port = ui64(params, 0);
    let (c_proto, proto_s) = ucstr_arg(params, 1, "getservbyport");
    let Ok(port_u16) = u16::try_from(raw_port) else {
        raise_not_found();
    };
    let net_port = c_int::from(port_u16.to_be());
    let proto_ptr = if proto_s.is_empty() {
        ptr::null()
    } else {
        c_proto.as_ptr()
    };
    let guard = netdb_static_mutex()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    // SAFETY: `getservbyport` is synchronized under `netdb_static_mutex`.
    let s = unsafe { libc::getservbyport(net_port, proto_ptr) };
    encode_servent_or_raise(s, guard)
}

/// Table mapping `Unix.socket_int_option` ordinals (`0..=8`, plus `TCP_NODELAY` fallback) to POSIX `(level, optname)`.
#[cfg(unix)]
const SOCKOPT_INT_TABLE: [(c_int, c_int); 9] = [
    (libc::SOL_SOCKET, libc::SO_SNDBUF),
    (libc::SOL_SOCKET, libc::SO_RCVBUF),
    (libc::SOL_SOCKET, libc::SO_ERROR),
    (libc::SOL_SOCKET, libc::SO_TYPE),
    (libc::SOL_SOCKET, libc::SO_RCVLOWAT),
    (libc::SOL_SOCKET, libc::SO_SNDLOWAT),
    (libc::SOL_SOCKET, libc::SO_REUSEADDR),
    (libc::SOL_SOCKET, libc::SO_KEEPALIVE),
    (libc::SOL_SOCKET, libc::SO_BROADCAST),
];

/// Dispatches typed `getsockopt_*`/`setsockopt_*` and `sigwait` on POSIX hosts.
///
/// # Arguments
/// * `prim` - Runtime primitive symbol.
/// * `params` - Raw signed `i64` OCaml argument slice.
/// * `hooks` - [`PosixExtKernelHooks`].
///
/// # Returns
/// `Some(result_bits)` when matched, or `None`.
#[cfg(unix)]
fn dispatch_posix_sockopts_and_sigwait(
    prim: &str,
    params: &[i64],
    hooks: PosixExtKernelHooks,
) -> Option<i64> {
    match prim {
        "caml_unix_getsockopt_int" | "unix_getsockopt_int" => {
            let fd = ui32(params, 0);
            let idx = usize::try_from(ui64(params, 1)).unwrap_or(usize::MAX);
            let (level, optname) = SOCKOPT_INT_TABLE
                .get(idx)
                .copied()
                .unwrap_or((libc::IPPROTO_TCP, libc::TCP_NODELAY));
            let mut val: c_int = 0;
            let mut len = libc::socklen_t::try_from(size_of::<c_int>()).unwrap_or(4);
            // SAFETY: Querying 4-byte integer socket option into `val`.
            let rc = unsafe {
                libc::getsockopt(
                    fd,
                    level,
                    optname,
                    (&raw mut val).cast::<c_void>(),
                    &raw mut len,
                )
            };
            super::require_posix_ok(rc, "getsockopt_int", "");
            Some(tag_int(i64::from(val)))
        }
        "caml_unix_setsockopt_int" | "unix_setsockopt_int" => {
            let fd = ui32(params, 0);
            let idx = usize::try_from(ui64(params, 1)).unwrap_or(usize::MAX);
            let (level, optname) = SOCKOPT_INT_TABLE
                .get(idx)
                .copied()
                .unwrap_or((libc::IPPROTO_TCP, libc::TCP_NODELAY));
            let val: c_int = ui32(params, 2);
            let len = libc::socklen_t::try_from(size_of::<c_int>()).unwrap_or(4);
            // SAFETY: Setting 4-byte integer socket option from `val`.
            let rc = unsafe {
                libc::setsockopt(fd, level, optname, (&raw const val).cast::<c_void>(), len)
            };
            super::require_posix_ok(rc, "setsockopt_int", "");
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        _ => dispatch_posix_sockopt_optint(prim, params)
            .or_else(|| dispatch_posix_sockopt_float_err_sigwait(prim, params, hooks)),
    }
}

/// Dispatches `getsockopt_optint` and `setsockopt_optint` (`SO_LINGER`) on POSIX hosts.
///
/// # Arguments
/// * `prim` - Runtime primitive symbol.
/// * `params` - Raw signed `i64` OCaml argument slice.
///
/// # Returns
/// `Some(result_bits)` when matched, or `None`.
#[cfg(unix)]
fn dispatch_posix_sockopt_optint(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_unix_getsockopt_optint" | "unix_getsockopt_optint" => {
            let fd = ui32(params, 0);
            let mut lg = libc::linger {
                l_onoff: 0,
                l_linger: 0,
            };
            let mut len = libc::socklen_t::try_from(size_of::<libc::linger>()).unwrap_or(8);
            // SAFETY: Querying `SO_LINGER` into `libc::linger`.
            let rc = unsafe {
                libc::getsockopt(
                    fd,
                    libc::SOL_SOCKET,
                    libc::SO_LINGER,
                    (&raw mut lg).cast::<c_void>(),
                    &raw mut len,
                )
            };
            super::require_posix_ok(rc, "getsockopt_optint", "");
            let opt = (lg.l_onoff != 0).then_some(lg.l_linger);
            Some(encode_int_option_bits(opt))
        }
        "caml_unix_setsockopt_optint" | "unix_setsockopt_optint" => {
            let fd = ui32(params, 0);
            let lg = decode_int_option_rv(urv(params, 2)).map_or(
                libc::linger {
                    l_onoff: 0,
                    l_linger: 0,
                },
                |secs| libc::linger {
                    l_onoff: 1,
                    l_linger: secs,
                },
            );
            let len = libc::socklen_t::try_from(size_of::<libc::linger>()).unwrap_or(8);
            // SAFETY: Setting `SO_LINGER` from `libc::linger`.
            let rc = unsafe {
                libc::setsockopt(
                    fd,
                    libc::SOL_SOCKET,
                    libc::SO_LINGER,
                    (&raw const lg).cast::<c_void>(),
                    len,
                )
            };
            super::require_posix_ok(rc, "setsockopt_optint", "");
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        _ => None,
    }
}

/// Dispatches `getsockopt_float`, `setsockopt_float`, `getsockopt_error`, and `sigwait` on POSIX hosts.
///
/// # Arguments
/// * `prim` - Runtime primitive symbol.
/// * `params` - Raw signed `i64` OCaml argument slice.
/// * `hooks` - [`PosixExtKernelHooks`].
///
/// # Returns
/// `Some(result_bits)` when matched, or `None`.
#[cfg(unix)]
fn dispatch_posix_sockopt_float_err_sigwait(
    prim: &str,
    params: &[i64],
    hooks: PosixExtKernelHooks,
) -> Option<i64> {
    match prim {
        "caml_unix_getsockopt_float" | "unix_getsockopt_float" => {
            let fd = ui32(params, 0);
            let optname = if ui64(params, 1) == 0 {
                libc::SO_RCVTIMEO
            } else {
                libc::SO_SNDTIMEO
            };
            // SAFETY: `libc::timeval` is plain-old-data safe to zero-initialize.
            let mut tv: libc::timeval = unsafe { core::mem::zeroed() };
            let mut len = libc::socklen_t::try_from(size_of::<libc::timeval>()).unwrap_or(16);
            // SAFETY: Querying `SO_RCVTIMEO`/`SO_SNDTIMEO` into `tv`.
            let rc = unsafe {
                libc::getsockopt(
                    fd,
                    libc::SOL_SOCKET,
                    optname,
                    (&raw mut tv).cast::<c_void>(),
                    &raw mut len,
                )
            };
            super::require_posix_ok(rc, "getsockopt_float", "");
            let micros = timeval_to_micros(&tv);
            Some(ubox_f64(super::super::memprof::u64_to_f64(micros) * 1.0e-6))
        }
        "caml_unix_setsockopt_float" | "unix_setsockopt_float" => {
            let fd = ui32(params, 0);
            let optname = if ui64(params, 1) == 0 {
                libc::SO_RCVTIMEO
            } else {
                libc::SO_SNDTIMEO
            };
            let tv = seconds_to_timeval(uf64(params, 2));
            let len = libc::socklen_t::try_from(size_of::<libc::timeval>()).unwrap_or(16);
            // SAFETY: Setting `SO_RCVTIMEO`/`SO_SNDTIMEO` from `tv`.
            let rc = unsafe {
                libc::setsockopt(
                    fd,
                    libc::SOL_SOCKET,
                    optname,
                    (&raw const tv).cast::<c_void>(),
                    len,
                )
            };
            super::require_posix_ok(rc, "setsockopt_float", "");
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_getsockopt_error" | "unix_getsockopt_error" => {
            let fd = ui32(params, 0);
            let mut err_val: c_int = 0;
            let mut len = libc::socklen_t::try_from(size_of::<c_int>()).unwrap_or(4);
            // SAFETY: Querying `SO_ERROR` into `err_val`.
            let rc = unsafe {
                libc::getsockopt(
                    fd,
                    libc::SOL_SOCKET,
                    libc::SO_ERROR,
                    (&raw mut err_val).cast::<c_void>(),
                    &raw mut len,
                )
            };
            super::require_posix_ok(rc, "getsockopt_error", "");
            Some(encode_unix_error_option_bits(
                (err_val != 0).then_some(err_val),
            ))
        }
        "caml_unix_sigwait" | "unix_sigwait" => Some(exec_posix_sigwait(params, hooks)),
        _ => None,
    }
}

/// Blocks on `raw_sigwait` while releasing the OCaml runtime lock (`caml_unix_sigwait`).
///
/// # Arguments
/// * `params` - `[sig_int_list]`.
/// * `hooks` - [`PosixExtKernelHooks`].
///
/// # Returns
/// Tagged OCaml virtual signal number (`Sys.sig*`).
#[cfg(unix)]
fn exec_posix_sigwait(params: &[i64], hooks: PosixExtKernelHooks) -> i64 {
    // SAFETY: Zero-initializing `sigset_t` and calling `sigemptyset`.
    let mut set: libc::sigset_t = unsafe { core::mem::zeroed() };
    unsafe {
        let _ = libc::sigemptyset(&raw mut set);
    }
    let mut added = 0_usize;
    for raw_sig in decode_int_list(urv(params, 0)) {
        if let Some(os_sig) = super::super::signals::convert_ocaml_signal_number(raw_sig) {
            // SAFETY: `os_sig` is a valid positive POSIX signal number (`1..128`).
            unsafe {
                let _ = libc::sigaddset(&raw mut set, c_int::from(os_sig));
            }
            added = added.saturating_add(1);
        }
    }
    if added == 0 {
        raise_unix_ordinal(12, "sigwait", "");
    }
    let mut delivered: c_int = 0;
    // SAFETY: Releasing runtime system around blocking `libc::sigwait`.
    unsafe { super::super::caml_release_runtime_system() };
    let rc = unsafe { (hooks.raw_sigwait)(&raw const set, &raw mut delivered) };
    unsafe { super::super::caml_acquire_runtime_system() };
    if rc != 0 {
        raise_unix_errno(rc, "sigwait", "");
    }
    let os_u8 = u8::try_from(delivered).unwrap_or(1);
    tag_int(super::super::signals::rev_convert_signal_number(os_u8))
}

// ============================================================================
// Portable Cross-Platform `Win32UnixBridge` (`#[cfg(windows)]` & all-OS tested)
// ============================================================================

/// File access mode replacing raw booleans in [`Win32UnixBridge::open_file`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Win32FileAccess {
    /// Read-only handle (`O_RDONLY` / `GENERIC_READ`).
    ReadOnly,
    /// Write-only handle (`O_WRONLY` / `GENERIC_WRITE`).
    WriteOnly,
    /// Read-write handle (`O_RDWR` / `GENERIC_READ | GENERIC_WRITE`).
    ReadWrite,
}

/// File creation/truncation disposition in [`Win32UnixBridge::open_file`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Win32OpenDisposition {
    /// Open existing file without truncating.
    OpenExisting,
    /// Create if missing, preserving existing bytes (`O_CREAT`).
    CreateIfMissing,
    /// Create if missing and truncate to `0` bytes (`O_CREAT | O_TRUNC`).
    CreateTruncate,
    /// Fail with `AlreadyExists` if file already exists (`O_CREAT | O_EXCL`).
    CreateNewExclusive,
    /// Append writes to end of file (`O_APPEND` / `O_CREAT | O_APPEND`).
    CreateAppend,
}

/// Seek anchor replacing raw `0`/`1`/`2` integers in [`Win32UnixBridge::lseek_fd`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Win32SeekOrigin {
    /// From start of file (`SEEK_SET`).
    Start,
    /// Relative to current cursor (`SEEK_CUR`).
    Current,
    /// Relative to end of file (`SEEK_END`).
    End,
}

/// Portable endpoint address for [`Win32UnixBridge`] Winsock2 operations.
#[derive(Clone, Debug)]
pub enum Win32SockAddr {
    /// Unix-domain / `AF_UNIX` endpoint path (`Win10+` `AF_UNIX`).
    UnixPath(String),
    /// IPv4 or IPv6 `(ip_octets, port)` endpoint (`AF_INET` / `AF_INET6`).
    Inet {
        /// 4-byte IPv4 or 16-byte IPv6 network-order address bytes.
        octets: Vec<u8>,
        /// Host-order 16-bit TCP/UDP port (`0` selects an ephemeral port on `bind`).
        port: u16,
    },
}

impl Win32SockAddr {
    /// Projects `self` onto a canonical `(tag, bytes, port)` key for ordering and equality.
    ///
    /// # Returns
    /// Canonical comparison tuple.
    #[must_use]
    pub const fn sort_key(&self) -> (u8, &[u8], u16) {
        match self {
            Self::UnixPath(path) => (0, path.as_bytes(), 0),
            Self::Inet { octets, port } => (1, octets.as_slice(), *port),
        }
    }
}

impl PartialEq for Win32SockAddr {
    fn eq(&self, other: &Self) -> bool {
        self.sort_key() == other.sort_key()
    }
}

impl Eq for Win32SockAddr {}

impl PartialOrd for Win32SockAddr {
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Win32SockAddr {
    fn cmp(&self, other: &Self) -> core::cmp::Ordering {
        self.sort_key().cmp(&other.sort_key())
    }
}

/// Portable metadata summary returned by [`Win32UnixBridge::stat_path`] and [`Win32UnixBridge::fstat_fd`].
#[derive(Clone, Copy, Debug)]
pub struct Win32StatSummary {
    /// `Unix.file_kind` ordinal (`0`=`S_REG`, `1`=`S_DIR`).
    pub kind_ordinal: i64,
    /// Octal permission bits (`0o644` for files, `0o755` for directories).
    pub perm: i64,
    /// Logical byte size (`st_size`).
    pub byte_size: u64,
}

impl Win32StatSummary {
    /// Packs `self` into a canonical 24-byte array for branch-free equality comparison.
    ///
    /// # Returns
    /// Canonical 24-byte representation.
    #[must_use]
    pub const fn to_wire_bytes(self) -> [u8; 24] {
        let [k0, k1, k2, k3, k4, k5, k6, k7] = self.kind_ordinal.to_le_bytes();
        let [p0, p1, p2, p3, p4, p5, p6, p7] = self.perm.to_le_bytes();
        let [s0, s1, s2, s3, s4, s5, s6, s7] = self.byte_size.to_le_bytes();
        [
            k0, k1, k2, k3, k4, k5, k6, k7, p0, p1, p2, p3, p4, p5, p6, p7, s0, s1, s2, s3, s4, s5,
            s6, s7,
        ]
    }
}

impl PartialEq for Win32StatSummary {
    fn eq(&self, other: &Self) -> bool {
        self.to_wire_bytes() == other.to_wire_bytes()
    }
}

impl Eq for Win32StatSummary {}

/// Internal open file entry inside [`Win32BridgeState`].
struct Win32FileHandle {
    /// Backing filesystem path.
    path: PathBuf,
    /// Current byte offset cursor.
    cursor: u64,
    /// Access permissions.
    access: Win32FileAccess,
    /// Whether writes always seek to EOF first.
    append_on_write: bool,
}

/// Direction of an open pipe descriptor inside [`Win32BridgeState`].
enum Win32PipeRole {
    /// Readable pipe handle (`CreatePipe` read end).
    ReadEnd(Arc<Mutex<VecDeque<u8>>>),
    /// Writable pipe handle (`CreatePipe` write end).
    WriteEnd(Arc<Mutex<VecDeque<u8>>>),
}

/// Shared queue of inbound Winsock2 `(payload, sender_addr)` datagrams or stream chunks.
type Win32DatagramQueue = Arc<Mutex<VecDeque<(Vec<u8>, Win32SockAddr)>>>;

/// Queued incoming accepted Winsock2 connection `(client_addr, client_to_server_q, server_to_client_q)`.
type Win32AcceptedConn = (Win32SockAddr, Win32DatagramQueue, Win32DatagramQueue);

/// Shared listener backlog queue for a bound Winsock2 server socket.
type Win32AcceptQueue = Arc<Mutex<VecDeque<Win32AcceptedConn>>>;

/// Virtual Winsock2 socket state inside [`Win32BridgeState`].
struct Win32SocketEntry {
    /// Bound local address, if any.
    local_addr: Option<Win32SockAddr>,
    /// Connected remote address, if any.
    peer_addr: Option<Win32SockAddr>,
    /// Whether `listen` has been called on this socket.
    listening: bool,
    /// Queued incoming accepted peer descriptors/addresses.
    accept_queue: Win32AcceptQueue,
    /// Inbound byte/datagram queue `(payload, sender_addr)`.
    inbound: Win32DatagramQueue,
    /// Outbound stream queue connected to peer's `inbound` when stream-connected.
    peer_inbound: Option<Win32DatagramQueue>,
}

/// Synchronized state table backing [`Win32UnixBridge`].
#[derive(Default)]
struct Win32BridgeState {
    /// Monotonic descriptor allocator (`>= 100`).
    next_fd: i64,
    /// Monotonic directory stream handle allocator (`>= 1`).
    next_dir_id: i64,
    /// Next ephemeral loopback port (`>= 49_152`).
    next_ephemeral_port: u16,
    /// Open file handles.
    files: BTreeMap<OsDescriptor, Win32FileHandle>,
    /// Open pipe ends.
    pipes: BTreeMap<OsDescriptor, Win32PipeRole>,
    /// Open directory streams `(entries, cursor)`.
    dirs: BTreeMap<i64, (Vec<String>, usize)>,
    /// Virtual/isolated environment variables (`KEY -> VALUE`).
    env_vars: BTreeMap<String, String>,
    /// Open Winsock2 sockets.
    sockets: BTreeMap<OsDescriptor, Win32SocketEntry>,
    /// Listening socket backlog queues indexed by bound [`Win32SockAddr`].
    listeners: BTreeMap<Win32SockAddr, Win32AcceptQueue>,
}

/// Portable cross-platform Win32 `Unix` implementation backed by [`FsPort`] and [`OsUnixSyscallPort`].
///
/// Unconditionally compiled on all platforms so Windows file I/O, `CreatePipe`, `CreateProcessW`/`waitpid`,
/// environment, `gettimeofday`/`sleepf`, and Winsock2 socket dispatch achieve 100% branch coverage on
/// macOS, Linux, and Windows MSVC alike.
pub struct Win32UnixBridge {
    /// Filesystem port backing Win32 file/directory syscalls.
    fs: Arc<dyn FsPort>,
    /// OS syscall port backing pipes, process spawning, timers, and typed socket options.
    sys: Arc<dyn OsUnixSyscallPort>,
    /// Mutex-protected handle, pipe, directory, environment, and Winsock2 state.
    state: Mutex<Win32BridgeState>,
}

impl std::fmt::Debug for Win32UnixBridge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Win32UnixBridge").finish_non_exhaustive()
    }
}

/// Returns the process-wide default [`Win32UnixBridge`] used by `#[cfg(not(unix))]` `Unix` dispatch.
///
/// # Returns
/// Reference to the global [`Win32UnixBridge`].
#[must_use]
pub fn global_win32_unix_bridge() -> &'static Win32UnixBridge {
    static BRIDGE: OnceLock<Win32UnixBridge> = OnceLock::new();
    BRIDGE.get_or_init(Win32UnixBridge::host_default)
}

impl Win32UnixBridge {
    /// Constructs a [`Win32UnixBridge`] over explicit [`FsPort`] and [`OsUnixSyscallPort`] adapters.
    ///
    /// # Arguments
    /// * `fs` - [`FsPort`] implementation.
    /// * `sys` - [`OsUnixSyscallPort`] implementation.
    ///
    /// # Returns
    /// Configured [`Win32UnixBridge`].
    #[must_use]
    pub fn new(fs: Arc<dyn FsPort>, sys: Arc<dyn OsUnixSyscallPort>) -> Self {
        let mut init = Win32BridgeState {
            next_fd: 100,
            next_dir_id: 1,
            next_ephemeral_port: 49_152,
            ..Win32BridgeState::default()
        };
        for (k, v) in std::env::vars() {
            let _ = init.env_vars.insert(k, v);
        }
        Self {
            fs,
            sys,
            state: Mutex::new(init),
        }
    }

    /// Constructs a [`Win32UnixBridge`] backed by [`StdFs`] and [`HostUnixSyscallAdapter`].
    ///
    /// # Returns
    /// Host-backed [`Win32UnixBridge`].
    #[must_use]
    pub fn host_default() -> Self {
        Self::new(Arc::new(StdFs), Arc::new(HostUnixSyscallAdapter::default()))
    }

    /// Borrows the underlying [`OsUnixSyscallPort`].
    ///
    /// # Returns
    /// Reference to `self.sys`.
    #[must_use]
    pub fn syscall_port(&self) -> &dyn OsUnixSyscallPort {
        &*self.sys
    }

    /// Locks `self.state` without panicking on mutex poison.
    ///
    /// # Returns
    /// Guard over [`Win32BridgeState`].
    fn lock_state(&self) -> std::sync::MutexGuard<'_, Win32BridgeState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Allocates a fresh [`OsDescriptor`] inside `guard`.
    ///
    /// # Arguments
    /// * `guard` - Locked [`Win32BridgeState`].
    ///
    /// # Returns
    /// Fresh [`OsDescriptor`].
    const fn alloc_fd(guard: &mut Win32BridgeState) -> OsDescriptor {
        let fd = OsDescriptor::new(guard.next_fd);
        guard.next_fd = guard.next_fd.saturating_add(1);
        fd
    }

    /// Opens or creates `path` under `(access, disposition)`, returning its Win32 [`OsDescriptor`].
    ///
    /// # Arguments
    /// * `path` - Target file path.
    /// * `access` - [`Win32FileAccess`] mode.
    /// * `disposition` - [`Win32OpenDisposition`] policy.
    ///
    /// # Returns
    /// Newly opened [`OsDescriptor`].
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] on missing file, `CreateNewExclusive` collision, or I/O failure.
    pub fn open_file(
        &self,
        path: &Path,
        access: Win32FileAccess,
        disposition: Win32OpenDisposition,
    ) -> OlangResult<OsDescriptor> {
        let exists = self.fs.exists(path);
        match disposition {
            Win32OpenDisposition::OpenExisting => {
                if !exists {
                    return Err(OlangError::io(
                        path,
                        std::io::Error::from(std::io::ErrorKind::NotFound),
                    ));
                }
            }
            Win32OpenDisposition::CreateNewExclusive => {
                if exists {
                    return Err(OlangError::io(
                        path,
                        std::io::Error::from(std::io::ErrorKind::AlreadyExists),
                    ));
                }
                self.fs.write_bytes(path, &[])?;
            }
            Win32OpenDisposition::CreateTruncate => {
                self.fs.write_bytes(path, &[])?;
            }
            Win32OpenDisposition::CreateIfMissing | Win32OpenDisposition::CreateAppend => {
                if !exists {
                    self.fs.write_bytes(path, &[])?;
                }
            }
        }
        let mut guard = self.lock_state();
        let fd = Self::alloc_fd(&mut guard);
        let _ = guard.files.insert(
            fd,
            Win32FileHandle {
                path: path.to_path_buf(),
                cursor: 0,
                access,
                append_on_write: disposition == Win32OpenDisposition::CreateAppend,
            },
        );
        drop(guard);
        Ok(fd)
    }

    /// Closes an open file, pipe, or socket [`OsDescriptor`].
    ///
    /// # Arguments
    /// * `fd` - Active [`OsDescriptor`].
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] (`EBADF`) if `fd` is not open.
    pub fn close_fd(&self, fd: OsDescriptor) -> OlangResult<()> {
        let mut guard = self.lock_state();
        let removed_file = guard.files.remove(&fd).is_some();
        let removed_pipe = guard.pipes.remove(&fd).is_some();
        let removed_sock = guard.sockets.remove(&fd);
        if let Some(sock_ent) = &removed_sock
            && let Some(addr) = &sock_ent.local_addr
        {
            let _ = guard.listeners.remove(addr);
        }
        drop(guard);
        if removed_file || removed_pipe || removed_sock.is_some() {
            Ok(())
        } else {
            Err(OlangError::io(
                "win32:close",
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "EBADF"),
            ))
        }
    }

    /// Reads up to `dst.len()` bytes from an open file or pipe [`OsDescriptor`].
    ///
    /// # Arguments
    /// * `fd` - Open readable file or pipe [`OsDescriptor`].
    /// * `dst` - Destination byte slice.
    ///
    /// # Returns
    /// Number of bytes read (`0` at EOF).
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] if `fd` is closed, write-only, or backing read fails.
    pub fn read_fd(&self, fd: OsDescriptor, dst: &mut [u8]) -> OlangResult<usize> {
        let pipe_q = {
            let guard = self.lock_state();
            if let Some(role) = guard.pipes.get(&fd) {
                match role {
                    Win32PipeRole::ReadEnd(q) => Some(Arc::clone(q)),
                    Win32PipeRole::WriteEnd(_) => {
                        return Err(OlangError::io(
                            "win32:read",
                            std::io::Error::new(
                                std::io::ErrorKind::PermissionDenied,
                                "pipe end is write-only",
                            ),
                        ));
                    }
                }
            } else {
                None
            }
        };
        if let Some(q) = pipe_q {
            let mut q_guard = q.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut n = 0_usize;
            for slot in dst.iter_mut() {
                let Some(b) = q_guard.pop_front() else {
                    break;
                };
                *slot = b;
                n = n.saturating_add(1);
            }
            drop(q_guard);
            return Ok(n);
        }
        let mut guard = self.lock_state();
        let fh = guard.files.get_mut(&fd).ok_or_else(|| {
            OlangError::io(
                "win32:read",
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "EBADF"),
            )
        })?;
        if fh.access == Win32FileAccess::WriteOnly {
            let err_path = fh.path.clone();
            drop(guard);
            return Err(OlangError::io(
                &err_path,
                std::io::Error::new(std::io::ErrorKind::PermissionDenied, "write-only handle"),
            ));
        }
        let cur = usize::try_from(fh.cursor).unwrap_or(usize::MAX);
        let content = self.fs.read_bytes(&fh.path)?;
        let avail = content.get(cur..).unwrap_or(&[]);
        let count = avail.len().min(dst.len());
        for (slot, &b) in dst.iter_mut().zip(avail.iter()).take(count) {
            *slot = b;
        }
        fh.cursor = fh.cursor.saturating_add(u64::try_from(count).unwrap_or(0));
        drop(guard);
        Ok(count)
    }

    /// Writes `src` into an open file or pipe [`OsDescriptor`].
    ///
    /// # Arguments
    /// * `fd` - Open writable file or pipe [`OsDescriptor`].
    /// * `src` - Payload bytes to write.
    ///
    /// # Returns
    /// Number of bytes written.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] if `fd` is closed, read-only, or backing write fails.
    pub fn write_fd(&self, fd: OsDescriptor, src: &[u8]) -> OlangResult<usize> {
        let pipe_q = {
            let guard = self.lock_state();
            if let Some(role) = guard.pipes.get(&fd) {
                match role {
                    Win32PipeRole::WriteEnd(q) => Some(Arc::clone(q)),
                    Win32PipeRole::ReadEnd(_) => {
                        return Err(OlangError::io(
                            "win32:write",
                            std::io::Error::new(
                                std::io::ErrorKind::PermissionDenied,
                                "pipe end is read-only",
                            ),
                        ));
                    }
                }
            } else {
                None
            }
        };
        if let Some(q) = pipe_q {
            q.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .extend(src.iter().copied());
            return Ok(src.len());
        }
        let mut guard = self.lock_state();
        let fh = guard.files.get_mut(&fd).ok_or_else(|| {
            OlangError::io(
                "win32:write",
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "EBADF"),
            )
        })?;
        if fh.access == Win32FileAccess::ReadOnly {
            let err_path = fh.path.clone();
            drop(guard);
            return Err(OlangError::io(
                &err_path,
                std::io::Error::new(std::io::ErrorKind::PermissionDenied, "read-only handle"),
            ));
        }
        let mut content = self.fs.read_bytes(&fh.path)?;
        let write_pos = if fh.append_on_write {
            content.len()
        } else {
            usize::try_from(fh.cursor).unwrap_or(content.len())
        };
        let end_pos = write_pos.saturating_add(src.len());
        if content.len() < end_pos {
            content.resize(end_pos, 0);
        }
        for (dst, &b) in content.iter_mut().skip(write_pos).zip(src.iter()) {
            *dst = b;
        }
        self.fs.write_bytes(&fh.path, &content)?;
        fh.cursor = u64::try_from(end_pos).unwrap_or(0);
        drop(guard);
        Ok(src.len())
    }

    /// Repositions the byte cursor of an open Win32 file [`OsDescriptor`].
    ///
    /// # Arguments
    /// * `fd` - Open file [`OsDescriptor`].
    /// * `offset` - Signed byte offset.
    /// * `origin` - [`Win32SeekOrigin`] anchor.
    ///
    /// # Returns
    /// Resulting non-negative byte offset.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] if `fd` is invalid or resulting offset is negative.
    pub fn lseek_fd(
        &self,
        fd: OsDescriptor,
        offset: i64,
        origin: Win32SeekOrigin,
    ) -> OlangResult<u64> {
        let mut guard = self.lock_state();
        let fh = guard.files.get_mut(&fd).ok_or_else(|| {
            OlangError::io(
                "win32:lseek",
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "EBADF"),
            )
        })?;
        let base_i64 = match origin {
            Win32SeekOrigin::Start => 0_i64,
            Win32SeekOrigin::Current => i64::try_from(fh.cursor).unwrap_or(i64::MAX),
            Win32SeekOrigin::End => {
                let len = self.fs.read_bytes(&fh.path)?.len();
                i64::try_from(len).unwrap_or(i64::MAX)
            }
        };
        let target_pos = base_i64.saturating_add(offset);
        let Ok(verified_pos) = u64::try_from(target_pos) else {
            let err_path = fh.path.clone();
            drop(guard);
            return Err(OlangError::io(
                &err_path,
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "negative seek offset"),
            ));
        };
        fh.cursor = verified_pos;
        drop(guard);
        Ok(verified_pos)
    }

    /// Queries [`Win32StatSummary`] metadata for `path`.
    ///
    /// # Arguments
    /// * `path` - Target file or directory path.
    ///
    /// # Returns
    /// Populated [`Win32StatSummary`].
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] (`NotFound`) if `path` does not exist.
    pub fn stat_path(&self, path: &Path) -> OlangResult<Win32StatSummary> {
        if let Ok(bytes) = self.fs.read_bytes(path) {
            return Ok(Win32StatSummary {
                kind_ordinal: 0,
                perm: 0o644,
                byte_size: u64::try_from(bytes.len()).unwrap_or(0),
            });
        }
        if self.fs.exists(path) {
            return Ok(Win32StatSummary {
                kind_ordinal: 1,
                perm: 0o755,
                byte_size: 0,
            });
        }
        Err(OlangError::io(
            path,
            std::io::Error::from(std::io::ErrorKind::NotFound),
        ))
    }

    /// Queries [`Win32StatSummary`] metadata for open file handle `fd`.
    ///
    /// # Arguments
    /// * `fd` - Open file [`OsDescriptor`].
    ///
    /// # Returns
    /// Populated [`Win32StatSummary`].
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] if `fd` is unknown.
    pub fn fstat_fd(&self, fd: OsDescriptor) -> OlangResult<Win32StatSummary> {
        let path = self
            .lock_state()
            .files
            .get(&fd)
            .map(|fh| fh.path.clone())
            .ok_or_else(|| {
                OlangError::io(
                    "win32:fstat",
                    std::io::Error::new(std::io::ErrorKind::InvalidInput, "EBADF"),
                )
            })?;
        self.stat_path(&path)
    }

    /// Truncates or zero-extends `path` to `new_len` bytes.
    ///
    /// # Arguments
    /// * `path` - Existing file path.
    /// * `new_len` - Desired byte length.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] if reading or writing `path` fails.
    pub fn truncate_path(&self, path: &Path, new_len: u64) -> OlangResult<()> {
        let mut bytes = self.fs.read_bytes(path)?;
        bytes.resize(usize::try_from(new_len).unwrap_or(0), 0);
        self.fs.write_bytes(path, &bytes)
    }

    /// Truncates or zero-extends open file `fd` to `new_len` bytes.
    ///
    /// # Arguments
    /// * `fd` - Open writable file [`OsDescriptor`].
    /// * `new_len` - Desired byte length.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] if `fd` is invalid or read-only.
    pub fn ftruncate_fd(&self, fd: OsDescriptor, new_len: u64) -> OlangResult<()> {
        let (path, access) = self
            .lock_state()
            .files
            .get(&fd)
            .map(|fh| (fh.path.clone(), fh.access))
            .ok_or_else(|| {
                OlangError::io(
                    "win32:ftruncate",
                    std::io::Error::new(std::io::ErrorKind::InvalidInput, "EBADF"),
                )
            })?;
        if access == Win32FileAccess::ReadOnly {
            return Err(OlangError::io(
                &path,
                std::io::Error::new(std::io::ErrorKind::PermissionDenied, "read-only handle"),
            ));
        }
        self.truncate_path(&path, new_len)
    }

    /// Creates directory `path` via `self.fs`.
    ///
    /// # Arguments
    /// * `path` - Directory path to create.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] on filesystem failure.
    pub fn mkdir_path(&self, path: &Path) -> OlangResult<()> {
        self.fs.create_dir_all(path)
    }

    /// Opens a directory listing stream over `path` and returns its integer handle ID.
    ///
    /// # Arguments
    /// * `path` - Directory path to enumerate.
    ///
    /// # Returns
    /// Positive `i64` directory handle.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] if `path` does not exist.
    pub fn opendir_path(&self, path: &Path) -> OlangResult<i64> {
        if !self.fs.exists(path) {
            return Err(OlangError::io(
                path,
                std::io::Error::from(std::io::ErrorKind::NotFound),
            ));
        }
        let all = self.fs.list_files_recursive(path)?;
        let mut names = Vec::new();
        for entry in all {
            let rel = entry.strip_prefix(path).unwrap_or(&entry);
            let s = rel
                .iter()
                .next()
                .map_or_else(String::new, |c| c.to_string_lossy().into_owned());
            if !names.contains(&s) {
                names.push(s);
            }
        }
        let mut guard = self.lock_state();
        let id = guard.next_dir_id;
        guard.next_dir_id = guard.next_dir_id.saturating_add(1);
        let _ = guard.dirs.insert(id, (names, 0));
        drop(guard);
        Ok(id)
    }

    /// Advances directory handle `dir_id`, returning `Ok(Some(name))` or `Ok(None)` at stream end.
    ///
    /// # Arguments
    /// * `dir_id` - Handle returned by [`Self::opendir_path`].
    ///
    /// # Returns
    /// `Ok(Some(entry_name))` or `Ok(None)` at EOF.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] (`EBADF`) if `dir_id` is invalid or closed.
    pub fn readdir_next(&self, dir_id: i64) -> OlangResult<Option<String>> {
        let mut guard = self.lock_state();
        let (entries, cursor) = guard.dirs.get_mut(&dir_id).ok_or_else(|| {
            OlangError::io(
                "win32:readdir",
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "EBADF"),
            )
        })?;
        let item = entries.get(*cursor).cloned();
        if item.is_some() {
            *cursor = cursor.saturating_add(1);
        }
        drop(guard);
        Ok(item)
    }

    /// Rewinds open directory handle `dir_id` to index `0`.
    ///
    /// # Arguments
    /// * `dir_id` - Handle returned by [`Self::opendir_path`].
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] (`EBADF`) if `dir_id` is invalid or closed.
    pub fn rewinddir_handle(&self, dir_id: i64) -> OlangResult<()> {
        let mut guard = self.lock_state();
        let (_, cursor) = guard.dirs.get_mut(&dir_id).ok_or_else(|| {
            OlangError::io(
                "win32:rewinddir",
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "EBADF"),
            )
        })?;
        *cursor = 0;
        drop(guard);
        Ok(())
    }

    /// Closes open directory handle `dir_id`.
    ///
    /// # Arguments
    /// * `dir_id` - Handle returned by [`Self::opendir_path`].
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] (`EBADF`) if `dir_id` is invalid or already closed.
    pub fn closedir_handle(&self, dir_id: i64) -> OlangResult<()> {
        if self.lock_state().dirs.remove(&dir_id).is_none() {
            return Err(OlangError::io(
                "win32:closedir",
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "EBADF"),
            ));
        }
        Ok(())
    }

    /// Renames `src` to `dst` (`MoveFileExW` semantics over `self.fs`).
    ///
    /// # Arguments
    /// * `src` - Existing source file path.
    /// * `dst` - Destination file path.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] if `src` is missing or write/remove fails.
    pub fn rename_path(&self, src: &Path, dst: &Path) -> OlangResult<()> {
        let data = self.fs.read_bytes(src)?;
        self.fs.write_bytes(dst, &data)?;
        self.fs.remove_file(src)
    }

    /// Deletes file `path` (`DeleteFileW` semantics over `self.fs`).
    ///
    /// # Arguments
    /// * `path` - Target file path.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] if `path` does not exist.
    pub fn unlink_path(&self, path: &Path) -> OlangResult<()> {
        self.fs.remove_file(path)
    }

    /// Creates a connected Win32 anonymous pipe `(read_fd, write_fd)` backed by `self.sys.open_pipe()`.
    ///
    /// # Returns
    /// Pair `(read_fd, write_fd)`.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] if `self.sys.open_pipe()` fails.
    pub fn open_pipe(&self) -> OlangResult<(OsDescriptor, OsDescriptor)> {
        let (r_fd, w_fd) = self.sys.open_pipe()?;
        let shared_q = Arc::new(Mutex::new(VecDeque::new()));
        let mut guard = self.lock_state();
        let _ = guard
            .pipes
            .insert(r_fd, Win32PipeRole::ReadEnd(Arc::clone(&shared_q)));
        let _ = guard.pipes.insert(w_fd, Win32PipeRole::WriteEnd(shared_q));
        drop(guard);
        Ok((r_fd, w_fd))
    }

    /// Spawns a Win32 child process (`CreateProcessW`) via `self.sys.spawn_process`.
    ///
    /// # Arguments
    /// * `program` - Executable path.
    /// * `args` - Command-line argument vector.
    /// * `stdin_fd` - Child standard input [`OsDescriptor`].
    /// * `stdout_fd` - Child standard output [`OsDescriptor`].
    /// * `stderr_fd` - Child standard error [`OsDescriptor`].
    ///
    /// # Returns
    /// [`SpawnedProcessId`] of the created child process.
    ///
    /// # Errors
    /// Returns [`OlangError::ProcessSpawn`] on launch failure.
    pub fn create_process(
        &self,
        program: &Path,
        args: &[String],
        stdin_fd: OsDescriptor,
        stdout_fd: OsDescriptor,
        stderr_fd: OsDescriptor,
    ) -> OlangResult<SpawnedProcessId> {
        self.sys
            .spawn_process(program, args, stdin_fd, stdout_fd, stderr_fd)
    }

    /// Waits for `pid` (`WaitForSingleObject` + `GetExitCodeProcess`) via `self.sys.wait_process`.
    ///
    /// # Arguments
    /// * `pid` - Target [`SpawnedProcessId`].
    ///
    /// # Returns
    /// Child [`ProcessExitCode`].
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] (`ECHILD`) if `pid` is unknown.
    pub fn waitpid(&self, pid: SpawnedProcessId) -> OlangResult<ProcessExitCode> {
        self.sys.wait_process(pid)
    }

    /// Looks up environment variable `key` inside this bridge's environment table.
    ///
    /// # Arguments
    /// * `key` - Environment variable name.
    ///
    /// # Returns
    /// `Some(value)` if present, or `None`.
    #[must_use]
    pub fn getenv(&self, key: &str) -> Option<String> {
        self.lock_state().env_vars.get(key).cloned()
    }

    /// Sets `key=value` in this bridge's environment table (`SetEnvironmentVariableW`).
    ///
    /// # Arguments
    /// * `key` - Non-empty variable name without `'='` or `'\0'`.
    /// * `value` - Variable value without `'\0'`.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] (`EINVAL`) if `key` is empty, contains `'='`, or contains `'\0'`.
    pub fn putenv(&self, key: &str, value: &str) -> OlangResult<()> {
        if key.is_empty() || key.contains('=') || key.contains('\0') || value.contains('\0') {
            return Err(OlangError::io(
                "win32:putenv",
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "invalid env var"),
            ));
        }
        let _ = self
            .lock_state()
            .env_vars
            .insert(key.to_owned(), value.to_owned());
        Ok(())
    }

    /// Removes `key` from this bridge's environment table.
    ///
    /// # Arguments
    /// * `key` - Non-empty variable name without `'='` or `'\0'`.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] (`EINVAL`) if `key` is empty, contains `'='`, or contains `'\0'`.
    pub fn unsetenv(&self, key: &str) -> OlangResult<()> {
        if key.is_empty() || key.contains('=') || key.contains('\0') {
            return Err(OlangError::io(
                "win32:unsetenv",
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "invalid env key"),
            ));
        }
        let _ = self.lock_state().env_vars.remove(key);
        Ok(())
    }

    /// Snapshots all `"KEY=VALUE"` bindings in this bridge's environment table.
    ///
    /// # Returns
    /// Ordered vector of `"KEY=VALUE"` strings.
    #[must_use]
    pub fn environment(&self) -> Vec<String> {
        self.lock_state()
            .env_vars
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect()
    }

    /// Returns wall-clock epoch seconds with sub-millisecond precision (`GetSystemTimePreciseAsFileTime`).
    ///
    /// # Returns
    /// Seconds since `UNIX_EPOCH` as `f64`.
    #[must_use]
    pub fn gettimeofday(&self) -> f64 {
        let _ = self;
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs_f64()
    }

    /// Sleeps for `seconds` (`> 0.0` and finite), releasing the OCaml runtime system if attached.
    ///
    /// # Arguments
    /// * `seconds` - Sleep duration in seconds.
    pub fn sleepf(&self, seconds: f64) {
        let _ = self;
        if seconds > 0.0 && seconds.is_finite() {
            let dur = Duration::from_secs_f64(seconds);
            // SAFETY: Releasing runtime lock across sleep when attached.
            unsafe { super::super::caml_release_runtime_system() };
            std::thread::sleep(dur);
            unsafe { super::super::caml_acquire_runtime_system() };
        }
    }

    /// Allocates a virtual Winsock2 socket [`OsDescriptor`].
    ///
    /// # Returns
    /// Newly opened socket [`OsDescriptor`].
    pub fn socket(&self) -> OsDescriptor {
        let mut guard = self.lock_state();
        let fd = Self::alloc_fd(&mut guard);
        let _ = guard.sockets.insert(
            fd,
            Win32SocketEntry {
                local_addr: None,
                peer_addr: None,
                listening: false,
                accept_queue: Arc::new(Mutex::new(VecDeque::new())),
                inbound: Arc::new(Mutex::new(VecDeque::new())),
                peer_inbound: None,
            },
        );
        drop(guard);
        fd
    }

    /// Binds Winsock2 socket `sock` to `addr` (assigning an ephemeral port when `port == 0`).
    ///
    /// # Arguments
    /// * `sock` - Open socket [`OsDescriptor`].
    /// * `addr` - Requested [`Win32SockAddr`].
    ///
    /// # Returns
    /// Concrete bound [`Win32SockAddr`].
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] (`ENOTSOCK` or `EADDRINUSE`) on invalid socket or address collision.
    pub fn bind(&self, sock: OsDescriptor, addr: Win32SockAddr) -> OlangResult<Win32SockAddr> {
        let mut guard = self.lock_state();
        let resolved = match addr {
            Win32SockAddr::Inet { octets, port: 0 } => {
                let p = guard.next_ephemeral_port;
                guard.next_ephemeral_port = guard.next_ephemeral_port.wrapping_add(1).max(49_152);
                Win32SockAddr::Inet { octets, port: p }
            }
            other @ (Win32SockAddr::UnixPath(_) | Win32SockAddr::Inet { .. }) => other,
        };
        let in_use = guard.listeners.contains_key(&resolved)
            || guard
                .sockets
                .iter()
                .any(|(&fd, s)| fd != sock && s.local_addr.as_ref() == Some(&resolved));
        if in_use {
            return Err(OlangError::io(
                "win32:bind",
                std::io::Error::new(std::io::ErrorKind::AddrInUse, "EADDRINUSE"),
            ));
        }
        let ent = guard.sockets.get_mut(&sock).ok_or_else(|| {
            OlangError::io(
                "win32:bind",
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "ENOTSOCK"),
            )
        })?;
        ent.local_addr = Some(resolved.clone());
        drop(guard);
        Ok(resolved)
    }

    /// Marks bound Winsock2 socket `sock` as listening for incoming connections.
    ///
    /// # Arguments
    /// * `sock` - Bound socket [`OsDescriptor`].
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] if `sock` is invalid or unbound.
    pub fn listen(&self, sock: OsDescriptor) -> OlangResult<()> {
        let mut guard = self.lock_state();
        let (addr, acc_q) = {
            let ent = guard.sockets.get_mut(&sock).ok_or_else(|| {
                OlangError::io(
                    "win32:listen",
                    std::io::Error::new(std::io::ErrorKind::InvalidInput, "ENOTSOCK"),
                )
            })?;
            let a = ent.local_addr.clone().ok_or_else(|| {
                OlangError::io(
                    "win32:listen",
                    std::io::Error::new(std::io::ErrorKind::InvalidInput, "unbound socket"),
                )
            })?;
            ent.listening = true;
            (a, Arc::clone(&ent.accept_queue))
        };
        let _ = guard.listeners.insert(addr, acc_q);
        drop(guard);
        Ok(())
    }

    /// Connects client socket `sock` to a listening `target` address.
    ///
    /// # Arguments
    /// * `sock` - Client socket [`OsDescriptor`].
    /// * `target` - Listening server [`Win32SockAddr`].
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] (`ECONNREFUSED` / `ENOTSOCK`) if `target` has no listener or `sock` is invalid.
    pub fn connect(&self, sock: OsDescriptor, target: Win32SockAddr) -> OlangResult<()> {
        let mut guard = self.lock_state();
        let srv_acc_q = guard.listeners.get(&target).cloned().ok_or_else(|| {
            OlangError::io(
                "win32:connect",
                std::io::Error::new(std::io::ErrorKind::ConnectionRefused, "ECONNREFUSED"),
            )
        })?;
        let eph = guard.next_ephemeral_port;
        guard.next_ephemeral_port = guard.next_ephemeral_port.wrapping_add(1).max(49_152);
        let cli_addr = Win32SockAddr::Inet {
            octets: vec![127, 0, 0, 1],
            port: eph,
        };
        let c2s = Arc::new(Mutex::new(VecDeque::new()));
        let s2c = Arc::new(Mutex::new(VecDeque::new()));
        let cli_ent = guard.sockets.get_mut(&sock).ok_or_else(|| {
            OlangError::io(
                "win32:connect",
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "ENOTSOCK"),
            )
        })?;
        let eff_cli_addr = cli_ent.local_addr.get_or_insert(cli_addr).clone();
        cli_ent.peer_addr = Some(target);
        cli_ent.inbound = Arc::clone(&s2c);
        cli_ent.peer_inbound = Some(Arc::clone(&c2s));
        srv_acc_q
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push_back((eff_cli_addr, c2s, s2c));
        drop(guard);
        Ok(())
    }

    /// Accepts a queued connection on listening socket `srv_sock`.
    ///
    /// # Arguments
    /// * `srv_sock` - Listening socket [`OsDescriptor`].
    ///
    /// # Returns
    /// Pair `(accepted_fd, client_addr)`.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] (`EWOULDBLOCK` / `ENOTSOCK`) if no connection is queued or `srv_sock` is invalid.
    pub fn accept(&self, srv_sock: OsDescriptor) -> OlangResult<(OsDescriptor, Win32SockAddr)> {
        let mut guard = self.lock_state();
        let (srv_local, (cli_addr, c2s, s2c)) = {
            let srv = guard.sockets.get_mut(&srv_sock).ok_or_else(|| {
                OlangError::io(
                    "win32:accept",
                    std::io::Error::new(std::io::ErrorKind::InvalidInput, "ENOTSOCK"),
                )
            })?;
            let item = srv
                .accept_queue
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .pop_front()
                .ok_or_else(|| {
                    OlangError::io(
                        "win32:accept",
                        std::io::Error::new(std::io::ErrorKind::WouldBlock, "EWOULDBLOCK"),
                    )
                })?;
            (srv.local_addr.clone(), item)
        };
        let peer_fd = Self::alloc_fd(&mut guard);
        let _ = guard.sockets.insert(
            peer_fd,
            Win32SocketEntry {
                local_addr: srv_local,
                peer_addr: Some(cli_addr.clone()),
                listening: false,
                accept_queue: Arc::new(Mutex::new(VecDeque::new())),
                inbound: c2s,
                peer_inbound: Some(s2c),
            },
        );
        drop(guard);
        Ok((peer_fd, cli_addr))
    }

    /// Queries the bound local [`Win32SockAddr`] of `sock` (`getsockname`).
    ///
    /// # Arguments
    /// * `sock` - Socket [`OsDescriptor`].
    ///
    /// # Returns
    /// Local [`Win32SockAddr`].
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] if `sock` is invalid or unbound.
    pub fn getsockname(&self, sock: OsDescriptor) -> OlangResult<Win32SockAddr> {
        self.lock_state()
            .sockets
            .get(&sock)
            .and_then(|s| s.local_addr.clone())
            .ok_or_else(|| {
                OlangError::io(
                    "win32:getsockname",
                    std::io::Error::new(std::io::ErrorKind::InvalidInput, "unbound/invalid socket"),
                )
            })
    }

    /// Queries the connected remote [`Win32SockAddr`] of `sock` (`getpeername`).
    ///
    /// # Arguments
    /// * `sock` - Connected socket [`OsDescriptor`].
    ///
    /// # Returns
    /// Peer [`Win32SockAddr`].
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] (`ENOTCONN`) if `sock` is invalid or unconnected.
    pub fn getpeername(&self, sock: OsDescriptor) -> OlangResult<Win32SockAddr> {
        self.lock_state()
            .sockets
            .get(&sock)
            .and_then(|s| s.peer_addr.clone())
            .ok_or_else(|| {
                OlangError::io(
                    "win32:getpeername",
                    std::io::Error::new(std::io::ErrorKind::NotConnected, "ENOTCONN"),
                )
            })
    }

    /// Sends `payload` over connected socket `sock` or datagram `dest`.
    ///
    /// # Arguments
    /// * `sock` - Source socket [`OsDescriptor`].
    /// * `payload` - Bytes to transmit.
    /// * `dest` - Optional explicit destination [`Win32SockAddr`] (`sendto`).
    ///
    /// # Returns
    /// Number of bytes transmitted.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] if `sock` is invalid or unconnected without `dest`.
    pub fn send_socket(
        &self,
        sock: OsDescriptor,
        payload: &[u8],
        dest: Option<&Win32SockAddr>,
    ) -> OlangResult<usize> {
        let (target_q, sender_addr) = {
            let guard = self.lock_state();
            let ent = guard.sockets.get(&sock).ok_or_else(|| {
                OlangError::io(
                    "win32:send",
                    std::io::Error::new(std::io::ErrorKind::InvalidInput, "ENOTSOCK"),
                )
            })?;
            let src = ent
                .local_addr
                .clone()
                .unwrap_or_else(|| Win32SockAddr::Inet {
                    octets: vec![127, 0, 0, 1],
                    port: 0,
                });
            let res = if let Some(d_addr) = dest {
                let dst_q = guard
                    .sockets
                    .values()
                    .find(|s| s.local_addr.as_ref() == Some(d_addr))
                    .map(|s| Arc::clone(&s.inbound))
                    .ok_or_else(|| {
                        OlangError::io(
                            "win32:sendto",
                            std::io::Error::new(
                                std::io::ErrorKind::AddrNotAvailable,
                                "destination unbound",
                            ),
                        )
                    })?;
                (dst_q, src)
            } else {
                let q = ent.peer_inbound.as_ref().map(Arc::clone).ok_or_else(|| {
                    OlangError::io(
                        "win32:send",
                        std::io::Error::new(std::io::ErrorKind::NotConnected, "ENOTCONN"),
                    )
                })?;
                (q, src)
            };
            drop(guard);
            res
        };
        target_q
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push_back((payload.to_vec(), sender_addr));
        Ok(payload.len())
    }

    /// Receives up to `dst.len()` bytes from Winsock2 socket `sock`.
    ///
    /// # Arguments
    /// * `sock` - Socket [`OsDescriptor`].
    /// * `dst` - Destination buffer.
    ///
    /// # Returns
    /// Pair `(bytes_copied, sender_addr)`.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] (`EWOULDBLOCK` / `ENOTSOCK`) if empty or invalid.
    pub fn recv_socket(
        &self,
        sock: OsDescriptor,
        dst: &mut [u8],
    ) -> OlangResult<(usize, Win32SockAddr)> {
        let inbound_q = self
            .lock_state()
            .sockets
            .get(&sock)
            .map(|s| Arc::clone(&s.inbound))
            .ok_or_else(|| {
                OlangError::io(
                    "win32:recv",
                    std::io::Error::new(std::io::ErrorKind::InvalidInput, "ENOTSOCK"),
                )
            })?;
        let (pkt, from) = inbound_q
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pop_front()
            .ok_or_else(|| {
                OlangError::io(
                    "win32:recv",
                    std::io::Error::new(std::io::ErrorKind::WouldBlock, "EWOULDBLOCK"),
                )
            })?;
        let n = pkt.len().min(dst.len());
        for (slot, &b) in dst.iter_mut().zip(pkt.iter()).take(n) {
            *slot = b;
        }
        Ok((n, from))
    }

    /// Shuts down send/receive directions on `sock`.
    ///
    /// # Arguments
    /// * `sock` - Connected socket [`OsDescriptor`].
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] if `sock` is not an active socket.
    pub fn shutdown_socket(&self, sock: OsDescriptor) -> OlangResult<()> {
        let mut guard = self.lock_state();
        let ent = guard.sockets.get_mut(&sock).ok_or_else(|| {
            OlangError::io(
                "win32:shutdown",
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "ENOTSOCK"),
            )
        })?;
        ent.peer_inbound = None;
        drop(guard);
        Ok(())
    }

    /// Polls readiness of `(read_fds, write_fds, except_fds)` on Winsock2 sockets and pipes (`select`).
    ///
    /// # Arguments
    /// * `read_fds` - Candidate readable descriptors.
    /// * `write_fds` - Candidate writable descriptors.
    /// * `except_fds` - Candidate exceptional descriptors.
    ///
    /// # Returns
    /// Triple `(ready_reads, ready_writes, ready_excepts)`.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] (`EBADF`) if any polled descriptor is invalid.
    pub fn select_fds(
        &self,
        read_fds: &[OsDescriptor],
        write_fds: &[OsDescriptor],
        except_fds: &[OsDescriptor],
    ) -> OlangResult<(Vec<OsDescriptor>, Vec<OsDescriptor>, Vec<OsDescriptor>)> {
        let guard = self.lock_state();
        for &fd in read_fds
            .iter()
            .chain(write_fds.iter())
            .chain(except_fds.iter())
        {
            let known = guard.sockets.contains_key(&fd)
                || guard.pipes.contains_key(&fd)
                || guard.files.contains_key(&fd);
            if !known {
                return Err(OlangError::io(
                    "win32:select",
                    std::io::Error::new(std::io::ErrorKind::InvalidInput, "EBADF"),
                ));
            }
        }
        let mut r_ready = Vec::new();
        for &fd in read_fds {
            if Self::is_fd_read_ready(&guard, fd) {
                r_ready.push(fd);
            }
        }
        let w_ready = write_fds.to_vec();
        drop(guard);
        Ok((r_ready, w_ready, Vec::new()))
    }

    /// Checks whether open Win32 descriptor `fd` currently has readable data or pending connections.
    ///
    /// # Arguments
    /// * `state` - Locked [`Win32BridgeState`].
    /// * `fd` - Candidate readable [`OsDescriptor`].
    ///
    /// # Returns
    /// `true` if `fd` is readable without blocking.
    fn is_fd_read_ready(state: &Win32BridgeState, fd: OsDescriptor) -> bool {
        if let Some(s) = state.sockets.get(&fd) {
            let has_acc = !s
                .accept_queue
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .is_empty();
            return has_acc
                || !s
                    .inbound
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .is_empty();
        }
        if let Some(Win32PipeRole::ReadEnd(q)) = state.pipes.get(&fd) {
            return !q
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .is_empty();
        }
        state.files.contains_key(&fd)
    }

    /// Resolves `(host, service)` into portable `(domain_ord, Win32SockAddr)` records (`getaddrinfo`).
    ///
    /// # Arguments
    /// * `host` - Hostname or numeric IP string (`""` / `"localhost"` resolves to `127.0.0.1`).
    /// * `service` - Decimal port string (`""` -> `0`).
    ///
    /// # Returns
    /// Vector of `(socket_domain_ord, Win32SockAddr)` pairs.
    #[must_use]
    pub fn getaddrinfo(&self, host: &str, service: &str) -> Vec<(i64, Win32SockAddr)> {
        let _ = self;
        if host.is_empty() && service.is_empty() {
            return Vec::new();
        }
        let port = if service.is_empty() {
            0_u16
        } else if let Ok(p) = service.parse::<u16>() {
            p
        } else {
            return Vec::new();
        };
        if host.is_empty() || host.eq_ignore_ascii_case("localhost") {
            return vec![(
                1,
                Win32SockAddr::Inet {
                    octets: Ipv4Addr::LOCALHOST.octets().to_vec(),
                    port,
                },
            )];
        }
        match host.parse::<IpAddr>() {
            Ok(IpAddr::V4(v4)) => vec![(
                1,
                Win32SockAddr::Inet {
                    octets: v4.octets().to_vec(),
                    port,
                },
            )],
            Ok(IpAddr::V6(v6)) => vec![(
                2,
                Win32SockAddr::Inet {
                    octets: v6.octets().to_vec(),
                    port,
                },
            )],
            Err(_) => Vec::new(),
        }
    }

    /// Dispatches OCaml `caml_unix_*` / `unix_*` runtime primitives directly against this [`Win32UnixBridge`].
    ///
    /// # Arguments
    /// * `prim` - Runtime primitive symbol.
    /// * `params` - Raw signed `i64` OCaml argument slice.
    ///
    /// # Returns
    /// `Some(result_bits)` when `prim` is handled, or `None`.
    pub fn dispatch_prim(&self, prim: &str, params: &[i64]) -> Option<i64> {
        dispatch_unix_ext_prim_with_port(prim, params, &*self.sys)
            .or_else(|| self.dispatch_win32_env_and_time(prim, params))
            .or_else(|| self.dispatch_win32_fs_and_io(prim, params))
            .or_else(|| self.dispatch_win32_proc_and_pipe(prim, params))
            .or_else(|| self.dispatch_win32_winsock(prim, params))
    }

    /// Dispatches environment and wall-clock/sleep primitives on [`Win32UnixBridge`].
    ///
    /// # Arguments
    /// * `prim` - Runtime primitive symbol.
    /// * `params` - Raw signed `i64` OCaml argument slice.
    ///
    /// # Returns
    /// `Some(result_bits)` when matched, or `None`.
    fn dispatch_win32_env_and_time(&self, prim: &str, params: &[i64]) -> Option<i64> {
        match prim {
            "caml_unix_getenv" | "unix_getenv" => {
                let (_, key) = ucstr_arg(params, 0, "getenv");
                let val = self.getenv(&key).unwrap_or_else(|| raise_not_found());
                Some(alloc_str_rv(val.as_bytes()).raw().cast_signed())
            }
            "caml_unix_putenv" | "unix_putenv" => {
                let (k, v) = if params.len() >= 2 {
                    let (_, key) = ucstr_arg(params, 0, "putenv");
                    let (_, val) = ucstr_arg(params, 1, "putenv");
                    (key, val)
                } else {
                    let (_, kv) = ucstr_arg(params, 0, "putenv");
                    kv.split_once('=').map_or_else(
                        || (kv.clone(), String::new()),
                        |(a, b)| (String::from(a), String::from(b)),
                    )
                };
                if let Err(e) = self.putenv(&k, &v) {
                    raise_port_error_as_unix(
                        &e,
                        "putenv",
                        &k,
                        MissingEntryDisposition::RaiseUnixEnoent,
                    );
                }
                Some(RuntimeValue::UNIT.raw().cast_signed())
            }
            "caml_unix_unsetenv" | "unix_unsetenv" => {
                let (_, k) = ucstr_arg(params, 0, "unsetenv");
                if let Err(e) = self.unsetenv(&k) {
                    raise_port_error_as_unix(
                        &e,
                        "unsetenv",
                        &k,
                        MissingEntryDisposition::RaiseUnixEnoent,
                    );
                }
                Some(RuntimeValue::UNIT.raw().cast_signed())
            }
            "caml_unix_environment" | "caml_unix_environment_unsafe" | "unix_environment" => {
                let entries: Vec<Vec<u8>> = self
                    .environment()
                    .into_iter()
                    .map(String::into_bytes)
                    .collect();
                Some(alloc_string_array_rv(&entries).raw().cast_signed())
            }
            "caml_unix_gettimeofday" | "unix_gettimeofday" => Some(ubox_f64(self.gettimeofday())),
            "caml_unix_sleep" | "unix_sleep" => {
                self.sleepf(uf64(params, 0));
                Some(RuntimeValue::UNIT.raw().cast_signed())
            }
            _ => None,
        }
    }

    /// Dispatches Win32 file/directory I/O primitives on [`Win32UnixBridge`].
    ///
    /// # Arguments
    /// * `prim` - Runtime primitive symbol.
    /// * `params` - Raw signed `i64` OCaml argument slice.
    ///
    /// # Returns
    /// `Some(result_bits)` when matched, or `None`.
    fn dispatch_win32_fs_and_io(&self, prim: &str, params: &[i64]) -> Option<i64> {
        match prim {
            "caml_unix_open" | "unix_open" => {
                let (_, path_s) = ucstr_arg(params, 0, "open");
                let ords = decode_int_list(urv(params, 1));
                let access = if ords.contains(&2) {
                    Win32FileAccess::ReadWrite
                } else if ords.contains(&1) {
                    Win32FileAccess::WriteOnly
                } else {
                    Win32FileAccess::ReadOnly
                };
                let disp = if ords.contains(&5) && ords.contains(&7) {
                    Win32OpenDisposition::CreateNewExclusive
                } else if ords.contains(&6) {
                    Win32OpenDisposition::CreateTruncate
                } else if ords.contains(&4) {
                    Win32OpenDisposition::CreateAppend
                } else if ords.contains(&5) {
                    Win32OpenDisposition::CreateIfMissing
                } else {
                    Win32OpenDisposition::OpenExisting
                };
                let fd = self
                    .open_file(Path::new(&path_s), access, disp)
                    .unwrap_or_else(|e| {
                        raise_port_error_as_unix(
                            &e,
                            "open",
                            &path_s,
                            MissingEntryDisposition::RaiseUnixEnoent,
                        )
                    });
                Some(tag_int(fd.raw()))
            }
            "caml_unix_close" | "unix_close" => {
                if let Err(e) = self.close_fd(OsDescriptor::new(ui64(params, 0))) {
                    raise_port_error_as_unix(
                        &e,
                        "close",
                        "",
                        MissingEntryDisposition::RaiseUnixEnoent,
                    );
                }
                Some(RuntimeValue::UNIT.raw().cast_signed())
            }
            "caml_unix_read" | "unix_read" => Some(self.exec_win32_read(params)),
            "caml_unix_write" | "caml_unix_single_write" | "unix_write" | "unix_single_write" => {
                Some(self.exec_win32_write(params))
            }
            _ => self.dispatch_win32_seek_stat_dir(prim, params),
        }
    }

    /// Executes `caml_unix_read` against [`Self::read_fd`].
    ///
    /// # Arguments
    /// * `params` - `[fd, buf_rv, pos, len]`.
    ///
    /// # Returns
    /// Tagged byte count read.
    fn exec_win32_read(&self, params: &[i64]) -> i64 {
        let fd = OsDescriptor::new(ui64(params, 0));
        let pos = usize::try_from(ui64(params, 2).max(0)).unwrap_or(0);
        let len = usize::try_from(ui64(params, 3).max(0)).unwrap_or(0);
        let mut tmp = vec![0_u8; len];
        let got = self.read_fd(fd, &mut tmp).unwrap_or_else(|e| {
            raise_port_error_as_unix(&e, "read", "", MissingEntryDisposition::RaiseUnixEnoent)
        });
        let buf_rv = urv(params, 1);
        // SAFETY: `buf_rv` is a mutable `String_tag` block.
        let blen = or_raise_invalid_arg(unsafe { buf_rv.string_len() });
        let bptr = or_raise_invalid_arg(buf_rv.as_block_ptr()).cast::<u8>();
        // SAFETY: `bptr` has `blen` writable payload bytes.
        let dst = unsafe { core::slice::from_raw_parts_mut(bptr, blen) };
        for (slot, &b) in dst.iter_mut().skip(pos).zip(tmp.iter().take(got)) {
            *slot = b;
        }
        tag_int(i64::try_from(got).unwrap_or(0))
    }

    /// Executes `caml_unix_write` against [`Self::write_fd`].
    ///
    /// # Arguments
    /// * `params` - `[fd, buf_rv, pos, len]`.
    ///
    /// # Returns
    /// Tagged byte count written.
    fn exec_win32_write(&self, params: &[i64]) -> i64 {
        let fd = OsDescriptor::new(ui64(params, 0));
        let raw = ustr_vec(params, 1);
        let pos = usize::try_from(ui64(params, 2).max(0)).unwrap_or(0);
        let len = usize::try_from(ui64(params, 3).max(0)).unwrap_or(0);
        let slice = raw.get(pos..pos.saturating_add(len)).unwrap_or_default();
        let nw = self.write_fd(fd, slice).unwrap_or_else(|e| {
            raise_port_error_as_unix(&e, "write", "", MissingEntryDisposition::RaiseUnixEnoent)
        });
        tag_int(i64::try_from(nw).unwrap_or(0))
    }

    /// Dispatches `lseek`, `stat`/`fstat`, `truncate`/`ftruncate`, `mkdir`, `opendir`..`closedir`, `rename`, and `unlink`.
    ///
    /// # Arguments
    /// * `prim` - Runtime primitive symbol.
    /// * `params` - Raw signed `i64` OCaml argument slice.
    ///
    /// # Returns
    /// `Some(result_bits)` when matched, or `None`.
    fn dispatch_win32_seek_stat_dir(&self, prim: &str, params: &[i64]) -> Option<i64> {
        match prim {
            "caml_unix_lseek" | "caml_unix_lseek_64" | "unix_lseek" => {
                let fd = OsDescriptor::new(ui64(params, 0));
                let is64 = prim == "caml_unix_lseek_64";
                let ofs = if is64 {
                    uboxed_i64(params, 1)
                } else {
                    ui64(params, 1)
                };
                let org = match ui64(params, 2) {
                    0 => Win32SeekOrigin::Start,
                    1 => Win32SeekOrigin::Current,
                    _ => Win32SeekOrigin::End,
                };
                let pos = self.lseek_fd(fd, ofs, org).unwrap_or_else(|e| {
                    raise_port_error_as_unix(
                        &e,
                        "lseek",
                        "",
                        MissingEntryDisposition::RaiseUnixEnoent,
                    )
                });
                let pos_i64 = i64::try_from(pos).unwrap_or(0);
                Some(if is64 {
                    ubox_i64(pos_i64)
                } else {
                    tag_int(pos_i64)
                })
            }
            "caml_unix_stat" | "caml_unix_stat_64" | "caml_unix_lstat" | "caml_unix_lstat_64" => {
                let (_, p) = ucstr_arg(params, 0, "stat");
                let st = self.stat_path(Path::new(&p)).unwrap_or_else(|e| {
                    raise_port_error_as_unix(
                        &e,
                        "stat",
                        &p,
                        MissingEntryDisposition::RaiseUnixEnoent,
                    )
                });
                Some(encode_win32_stats_bits(st, prim.ends_with("_64")))
            }
            "caml_unix_fstat" | "caml_unix_fstat_64" => {
                let st = self
                    .fstat_fd(OsDescriptor::new(ui64(params, 0)))
                    .unwrap_or_else(|e| {
                        raise_port_error_as_unix(
                            &e,
                            "fstat",
                            "",
                            MissingEntryDisposition::RaiseUnixEnoent,
                        )
                    });
                Some(encode_win32_stats_bits(st, prim.ends_with("_64")))
            }
            "caml_unix_truncate" | "caml_unix_truncate_64" => {
                let (_, p) = ucstr_arg(params, 0, "truncate");
                let len = if prim.ends_with("_64") {
                    uboxed_i64(params, 1)
                } else {
                    ui64(params, 1)
                };
                if let Err(e) =
                    self.truncate_path(Path::new(&p), u64::try_from(len.max(0)).unwrap_or(0))
                {
                    raise_port_error_as_unix(
                        &e,
                        "truncate",
                        &p,
                        MissingEntryDisposition::RaiseUnixEnoent,
                    );
                }
                Some(RuntimeValue::UNIT.raw().cast_signed())
            }
            "caml_unix_ftruncate" | "caml_unix_ftruncate_64" => {
                let fd = OsDescriptor::new(ui64(params, 0));
                let len = if prim.ends_with("_64") {
                    uboxed_i64(params, 1)
                } else {
                    ui64(params, 1)
                };
                if let Err(e) = self.ftruncate_fd(fd, u64::try_from(len.max(0)).unwrap_or(0)) {
                    raise_port_error_as_unix(
                        &e,
                        "ftruncate",
                        "",
                        MissingEntryDisposition::RaiseUnixEnoent,
                    );
                }
                Some(RuntimeValue::UNIT.raw().cast_signed())
            }
            _ => self.dispatch_win32_dir_rename_unlink(prim, params),
        }
    }

    /// Dispatches `mkdir`, `opendir`..`closedir`, `rename`, and `unlink` on [`Win32UnixBridge`].
    ///
    /// # Arguments
    /// * `prim` - Runtime primitive symbol.
    /// * `params` - Raw signed `i64` OCaml argument slice.
    ///
    /// # Returns
    /// `Some(result_bits)` when matched, or `None`.
    fn dispatch_win32_dir_rename_unlink(&self, prim: &str, params: &[i64]) -> Option<i64> {
        match prim {
            "caml_unix_mkdir" | "unix_mkdir" => {
                let (_, p) = ucstr_arg(params, 0, "mkdir");
                if let Err(e) = self.mkdir_path(Path::new(&p)) {
                    raise_port_error_as_unix(
                        &e,
                        "mkdir",
                        &p,
                        MissingEntryDisposition::RaiseUnixEnoent,
                    );
                }
                Some(RuntimeValue::UNIT.raw().cast_signed())
            }
            "caml_unix_opendir" | "unix_opendir" => {
                let (_, p) = ucstr_arg(params, 0, "opendir");
                let hid = self.opendir_path(Path::new(&p)).unwrap_or_else(|e| {
                    raise_port_error_as_unix(
                        &e,
                        "opendir",
                        &p,
                        MissingEntryDisposition::RaiseUnixEnoent,
                    )
                });
                Some(tag_int(hid))
            }
            "caml_unix_readdir" | "unix_readdir" => {
                let next = self.readdir_next(ui64(params, 0)).unwrap_or_else(|e| {
                    raise_port_error_as_unix(
                        &e,
                        "readdir",
                        "",
                        MissingEntryDisposition::RaiseUnixEnoent,
                    )
                });
                let Some(name) = next else {
                    raise_end_of_file();
                };
                Some(alloc_str_rv(name.as_bytes()).raw().cast_signed())
            }
            "caml_unix_rewinddir" | "unix_rewinddir" => {
                if let Err(e) = self.rewinddir_handle(ui64(params, 0)) {
                    raise_port_error_as_unix(
                        &e,
                        "rewinddir",
                        "",
                        MissingEntryDisposition::RaiseUnixEnoent,
                    );
                }
                Some(RuntimeValue::UNIT.raw().cast_signed())
            }
            "caml_unix_closedir" | "unix_closedir" => {
                if let Err(e) = self.closedir_handle(ui64(params, 0)) {
                    raise_port_error_as_unix(
                        &e,
                        "closedir",
                        "",
                        MissingEntryDisposition::RaiseUnixEnoent,
                    );
                }
                Some(RuntimeValue::UNIT.raw().cast_signed())
            }
            "caml_unix_rename" | "unix_rename" => {
                let (_, src) = ucstr_arg(params, 0, "rename");
                let (_, dst) = ucstr_arg(params, 1, "rename");
                if let Err(e) = self.rename_path(Path::new(&src), Path::new(&dst)) {
                    raise_port_error_as_unix(
                        &e,
                        "rename",
                        &src,
                        MissingEntryDisposition::RaiseUnixEnoent,
                    );
                }
                Some(RuntimeValue::UNIT.raw().cast_signed())
            }
            "caml_unix_unlink" | "unix_unlink" => {
                let (_, p) = ucstr_arg(params, 0, "unlink");
                if let Err(e) = self.unlink_path(Path::new(&p)) {
                    raise_port_error_as_unix(
                        &e,
                        "unlink",
                        &p,
                        MissingEntryDisposition::RaiseUnixEnoent,
                    );
                }
                Some(RuntimeValue::UNIT.raw().cast_signed())
            }
            _ => None,
        }
    }

    /// Dispatches `pipe`, `create_process*`, and `waitpid` on [`Win32UnixBridge`].
    ///
    /// # Arguments
    /// * `prim` - Runtime primitive symbol.
    /// * `params` - Raw signed `i64` OCaml argument slice.
    ///
    /// # Returns
    /// `Some(result_bits)` when matched, or `None`.
    fn dispatch_win32_proc_and_pipe(&self, prim: &str, params: &[i64]) -> Option<i64> {
        match prim {
            "caml_unix_pipe" | "unix_pipe" => {
                let (r_fd, w_fd) = self.open_pipe().unwrap_or_else(|e| {
                    raise_port_error_as_unix(
                        &e,
                        "pipe",
                        "",
                        MissingEntryDisposition::RaiseUnixEnoent,
                    )
                });
                let pair = alloc_tuple_or_adt(
                    0,
                    &[
                        RuntimeValue::from_i64_wrapping(r_fd.raw()).raw(),
                        RuntimeValue::from_i64_wrapping(w_fd.raw()).raw(),
                    ],
                );
                Some(pair.raw().cast_signed())
            }
            "caml_unix_create_process"
            | "caml_unix_create_process_env"
            | "caml_unix_create_process_bc"
            | "caml_unix_create_process_native" => {
                let has_env = prim != "caml_unix_create_process";
                let (_, prog) = ucstr_arg(params, 0, "create_process");
                let args: Vec<String> =
                    super::decode_cstring_array(urv(params, 1), "create_process")
                        .into_iter()
                        .map(|c| c.to_string_lossy().into_owned())
                        .collect();
                let base = if has_env { 3_usize } else { 2_usize };
                let f0 = OsDescriptor::new(ui64(params, base));
                let f1 = OsDescriptor::new(ui64(params, base.saturating_add(1)));
                let f2 = OsDescriptor::new(ui64(params, base.saturating_add(2)));
                let pid = self
                    .create_process(Path::new(&prog), &args, f0, f1, f2)
                    .unwrap_or_else(|e| {
                        raise_port_error_as_unix(
                            &e,
                            "create_process",
                            &prog,
                            MissingEntryDisposition::RaiseUnixEnoent,
                        )
                    });
                Some(tag_int(i64::from(pid.raw())))
            }
            "caml_unix_waitpid" | "unix_waitpid" => {
                let raw_pid = u32::try_from(ui64(params, 1).max(0)).unwrap_or(0);
                let code = self
                    .waitpid(SpawnedProcessId::new(raw_pid))
                    .unwrap_or_else(|e| {
                        raise_port_error_as_unix(
                            &e,
                            "waitpid",
                            "",
                            MissingEntryDisposition::RaiseUnixEnoent,
                        )
                    });
                let st_rv = alloc_tuple_or_adt(
                    0,
                    &[RuntimeValue::from_i64_wrapping(i64::from(code.raw_code())).raw()],
                );
                let pair = alloc_tuple_or_adt(
                    0,
                    &[
                        RuntimeValue::from_i64_wrapping(i64::from(raw_pid)).raw(),
                        st_rv.raw(),
                    ],
                );
                Some(pair.raw().cast_signed())
            }
            _ => None,
        }
    }

    /// Dispatches Winsock2 socket lifecycle, I/O, `select`, and `getaddrinfo` primitives on [`Win32UnixBridge`].
    ///
    /// # Arguments
    /// * `prim` - Runtime primitive symbol.
    /// * `params` - Raw signed `i64` OCaml argument slice.
    ///
    /// # Returns
    /// `Some(result_bits)` when matched, or `None`.
    fn dispatch_win32_winsock(&self, prim: &str, params: &[i64]) -> Option<i64> {
        match prim {
            "caml_unix_socket" | "unix_socket" => Some(tag_int(self.socket().raw())),
            "caml_unix_bind" | "unix_bind" => {
                let fd = OsDescriptor::new(ui64(params, 0));
                let sa = decode_win32_sockaddr_rv(urv(params, 1));
                if let Err(e) = self.bind(fd, sa) {
                    raise_port_error_as_unix(
                        &e,
                        "bind",
                        "",
                        MissingEntryDisposition::RaiseUnixEnoent,
                    );
                }
                Some(RuntimeValue::UNIT.raw().cast_signed())
            }
            "caml_unix_listen" | "unix_listen" => {
                if let Err(e) = self.listen(OsDescriptor::new(ui64(params, 0))) {
                    raise_port_error_as_unix(
                        &e,
                        "listen",
                        "",
                        MissingEntryDisposition::RaiseUnixEnoent,
                    );
                }
                Some(RuntimeValue::UNIT.raw().cast_signed())
            }
            "caml_unix_connect" | "unix_connect" => {
                let fd = OsDescriptor::new(ui64(params, 0));
                let sa = decode_win32_sockaddr_rv(urv(params, 1));
                if let Err(e) = self.connect(fd, sa) {
                    raise_port_error_as_unix(
                        &e,
                        "connect",
                        "",
                        MissingEntryDisposition::RaiseUnixEnoent,
                    );
                }
                Some(RuntimeValue::UNIT.raw().cast_signed())
            }
            "caml_unix_accept" | "unix_accept" => {
                let (cfd, addr) = self
                    .accept(OsDescriptor::new(ui64(params, 1)))
                    .unwrap_or_else(|e| {
                        raise_port_error_as_unix(
                            &e,
                            "accept",
                            "",
                            MissingEntryDisposition::RaiseUnixEnoent,
                        )
                    });
                let pair = alloc_tuple_or_adt(
                    0,
                    &[
                        RuntimeValue::from_i64_wrapping(cfd.raw()).raw(),
                        encode_win32_sockaddr_rv(&addr).raw(),
                    ],
                );
                Some(pair.raw().cast_signed())
            }
            "caml_unix_getsockname" | "caml_unix_getpeername" => {
                let fd = OsDescriptor::new(ui64(params, 0));
                let res = if prim == "caml_unix_getsockname" {
                    self.getsockname(fd)
                } else {
                    self.getpeername(fd)
                };
                let sa = res.unwrap_or_else(|e| {
                    raise_port_error_as_unix(&e, prim, "", MissingEntryDisposition::RaiseUnixEnoent)
                });
                Some(encode_win32_sockaddr_rv(&sa).raw().cast_signed())
            }
            _ => self.dispatch_win32_winsock_io_and_dns(prim, params),
        }
    }

    /// Dispatches Winsock2 `send`/`sendto` and `recv`/`recvfrom`, delegating `shutdown`/`select`/`getaddrinfo`.
    ///
    /// # Arguments
    /// * `prim` - Runtime primitive symbol.
    /// * `params` - Raw signed `i64` OCaml argument slice.
    ///
    /// # Returns
    /// `Some(result_bits)` when matched, or `None`.
    fn dispatch_win32_winsock_io_and_dns(&self, prim: &str, params: &[i64]) -> Option<i64> {
        match prim {
            "caml_unix_send" | "caml_unix_sendto" | "caml_unix_sendto_native" => {
                let fd = OsDescriptor::new(ui64(params, 0));
                let raw = ustr_vec(params, 1);
                let pos = usize::try_from(ui64(params, 2).max(0)).unwrap_or(0);
                let len = usize::try_from(ui64(params, 3).max(0)).unwrap_or(0);
                let slice = raw.get(pos..pos.saturating_add(len)).unwrap_or_default();
                let dest =
                    (prim != "caml_unix_send").then(|| decode_win32_sockaddr_rv(urv(params, 5)));
                let sent = self
                    .send_socket(fd, slice, dest.as_ref())
                    .unwrap_or_else(|e| {
                        raise_port_error_as_unix(
                            &e,
                            "send",
                            "",
                            MissingEntryDisposition::RaiseUnixEnoent,
                        )
                    });
                Some(tag_int(i64::try_from(sent).unwrap_or(0)))
            }
            "caml_unix_recv" | "caml_unix_recvfrom" => {
                let fd = OsDescriptor::new(ui64(params, 0));
                let pos = usize::try_from(ui64(params, 2).max(0)).unwrap_or(0);
                let len = usize::try_from(ui64(params, 3).max(0)).unwrap_or(0);
                let mut tmp = vec![0_u8; len];
                let (got, from) = self.recv_socket(fd, &mut tmp).unwrap_or_else(|e| {
                    raise_port_error_as_unix(
                        &e,
                        "recv",
                        "",
                        MissingEntryDisposition::RaiseUnixEnoent,
                    )
                });
                let buf_rv = urv(params, 1);
                // SAFETY: `buf_rv` is a mutable `String_tag` block.
                let blen = or_raise_invalid_arg(unsafe { buf_rv.string_len() });
                let bptr = or_raise_invalid_arg(buf_rv.as_block_ptr()).cast::<u8>();
                // SAFETY: `bptr` has `blen` writable payload bytes.
                let dst = unsafe { core::slice::from_raw_parts_mut(bptr, blen) };
                for (slot, &b) in dst.iter_mut().skip(pos).zip(tmp.iter().take(got)) {
                    *slot = b;
                }
                let got_i64 = i64::try_from(got).unwrap_or(0);
                if prim == "caml_unix_recvfrom" {
                    let pair = alloc_tuple_or_adt(
                        0,
                        &[
                            RuntimeValue::from_i64_wrapping(got_i64).raw(),
                            encode_win32_sockaddr_rv(&from).raw(),
                        ],
                    );
                    Some(pair.raw().cast_signed())
                } else {
                    Some(tag_int(got_i64))
                }
            }
            _ => self.dispatch_win32_shutdown_select_dns(prim, params),
        }
    }

    /// Dispatches Winsock2 `shutdown`, `select`, and `getaddrinfo`.
    ///
    /// # Arguments
    /// * `prim` - Runtime primitive symbol.
    /// * `params` - Raw signed `i64` OCaml argument slice.
    ///
    /// # Returns
    /// `Some(result_bits)` when matched, or `None`.
    fn dispatch_win32_shutdown_select_dns(&self, prim: &str, params: &[i64]) -> Option<i64> {
        match prim {
            "caml_unix_shutdown" | "unix_shutdown" => {
                if let Err(e) = self.shutdown_socket(OsDescriptor::new(ui64(params, 0))) {
                    raise_port_error_as_unix(
                        &e,
                        "shutdown",
                        "",
                        MissingEntryDisposition::RaiseUnixEnoent,
                    );
                }
                Some(RuntimeValue::UNIT.raw().cast_signed())
            }
            "caml_unix_select" | "unix_select" => {
                let to_fds = |idx: usize| -> Vec<OsDescriptor> {
                    decode_int_list(urv(params, idx))
                        .into_iter()
                        .map(OsDescriptor::new)
                        .collect()
                };
                let (r, w, e) = self
                    .select_fds(&to_fds(0), &to_fds(1), &to_fds(2))
                    .unwrap_or_else(|err| {
                        raise_port_error_as_unix(
                            &err,
                            "select",
                            "",
                            MissingEntryDisposition::RaiseUnixEnoent,
                        )
                    });
                let to_list = |fds: &[OsDescriptor]| -> u64 {
                    let words: Vec<u64> = fds
                        .iter()
                        .map(|d| RuntimeValue::from_i64_wrapping(d.raw()).raw())
                        .collect();
                    build_ocaml_list(&words).raw()
                };
                Some(
                    alloc_tuple_or_adt(0, &[to_list(&r), to_list(&w), to_list(&e)])
                        .raw()
                        .cast_signed(),
                )
            }
            "caml_unix_getaddrinfo" | "unix_getaddrinfo" => {
                let h = String::from_utf8_lossy(&ustr_vec(params, 0)).into_owned();
                let s = String::from_utf8_lossy(&ustr_vec(params, 1)).into_owned();
                let items: Vec<u64> = self
                    .getaddrinfo(&h, &s)
                    .into_iter()
                    .map(|(dom, sa)| {
                        let rec = alloc_tuple_or_adt(
                            0,
                            &[
                                RuntimeValue::from_i64_wrapping(dom).raw(),
                                RuntimeValue::from_i64_wrapping(0).raw(),
                                RuntimeValue::from_i64_wrapping(6).raw(),
                                encode_win32_sockaddr_rv(&sa).raw(),
                                alloc_str_rv(h.as_bytes()).raw(),
                            ],
                        );
                        rec.raw()
                    })
                    .collect();
                Some(build_ocaml_list(&items).raw().cast_signed())
            }
            _ => None,
        }
    }
}

/// Encodes a [`Win32StatSummary`] into a 12-field OCaml `Unix.stats` or `Unix.LargeFile.stats` block.
///
/// # Arguments
/// * `st` - [`Win32StatSummary`].
/// * `is_64` - `true` to box `st_size` as `int64`, `false` to tag as 63-bit `int`.
///
/// # Returns
/// Raw signed `i64` `RuntimeValue` word.
fn encode_win32_stats_bits(st: Win32StatSummary, is_64: bool) -> i64 {
    let sz_i64 = i64::try_from(st.byte_size).unwrap_or(0);
    let size_w = if is_64 {
        ubox_i64(sz_i64).cast_unsigned()
    } else {
        RuntimeValue::from_i64_wrapping(sz_i64).raw()
    };
    let ts_w = ubox_f64(0.0).cast_unsigned();
    let z = RuntimeValue::from_i64_wrapping(0).raw();
    let one = RuntimeValue::from_i64_wrapping(1).raw();
    let fields = [
        z,
        z,
        RuntimeValue::from_i64_wrapping(st.kind_ordinal).raw(),
        RuntimeValue::from_i64_wrapping(st.perm).raw(),
        one,
        z,
        z,
        z,
        size_w,
        ts_w,
        ts_w,
        ts_w,
    ];
    alloc_tuple_or_adt(0, &fields).raw().cast_signed()
}

/// Decodes an OCaml `Unix.sockaddr` [`RuntimeValue`] into [`Win32SockAddr`].
///
/// # Arguments
/// * `sa_rv` - OCaml `ADDR_UNIX` (tag `0`) or `ADDR_INET` (tag `1`) block.
///
/// # Returns
/// Decoded [`Win32SockAddr`].
#[must_use]
pub fn decode_win32_sockaddr_rv(sa_rv: RuntimeValue) -> Win32SockAddr {
    // SAFETY: Caller passes a live `Unix.sockaddr` heap block.
    let hdr = or_raise_invalid_arg(unsafe { sa_rv.read_header() });
    if hdr.tag == BlockTag::Structured(0) {
        // SAFETY: `ADDR_UNIX path` has 1 `String_tag` field.
        let p_rv = or_raise_invalid_arg(unsafe { sa_rv.read_field(0) });
        let bytes = or_raise_invalid_arg(unsafe { p_rv.string_bytes() });
        return Win32SockAddr::UnixPath(String::from_utf8_lossy(bytes).into_owned());
    }
    // SAFETY: `ADDR_INET (ip_str, port)` has 2 fields.
    let ip_rv = or_raise_invalid_arg(unsafe { sa_rv.read_field(0) });
    let port_rv = or_raise_invalid_arg(unsafe { sa_rv.read_field(1) });
    let octets = or_raise_invalid_arg(unsafe { ip_rv.string_bytes() }).to_vec();
    if octets.len() != 4 && octets.len() != 16 {
        raise_named_with_rust_str("Invalid_argument", "Unix.sockaddr");
    }
    let port = u16::try_from(port_rv.to_int63().map_or(0, OcamlInt63::raw) & 0xFFFF).unwrap_or(0);
    Win32SockAddr::Inet { octets, port }
}

/// Encodes a [`Win32SockAddr`] into an OCaml `Unix.sockaddr` [`RuntimeValue`].
///
/// # Arguments
/// * `addr` - Borrowed [`Win32SockAddr`].
///
/// # Returns
/// Allocated `Unix.sockaddr` [`RuntimeValue`].
#[must_use]
pub fn encode_win32_sockaddr_rv(addr: &Win32SockAddr) -> RuntimeValue {
    match addr {
        Win32SockAddr::UnixPath(p) => alloc_tuple_or_adt(0, &[alloc_str_rv(p.as_bytes()).raw()]),
        Win32SockAddr::Inet { octets, port } => alloc_tuple_or_adt(
            1,
            &[
                alloc_str_rv(octets).raw(),
                RuntimeValue::from_i64_wrapping(i64::from(*port)).raw(),
            ],
        ),
    }
}
