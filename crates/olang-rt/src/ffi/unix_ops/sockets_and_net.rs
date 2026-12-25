// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! POSIX socket lifecycle, datagram/stream I/O, `Unix.select`, and `getaddrinfo` DNS resolution.

use crate::ffi::raise_named_with_rust_str;
#[cfg(unix)]
use crate::ffi::{c_str_bytes, or_raise_invalid_arg};
#[cfg(unix)]
use crate::value::RuntimeValue;
#[cfg(unix)]
use olang_types::ocaml_abi::{BlockTag, OcamlInt63};
#[cfg(unix)]
use std::collections::BTreeMap;
#[cfg(unix)]
use std::ffi::{CString, c_char, c_void};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
#[cfg(unix)]
use std::ptr;

#[cfg(unix)]
use super::fs_and_fds::set_fd_cloexec;
#[cfg(unix)]
use super::proc_and_time::{raise_unix_ordinal, require_posix_nonneg, require_posix_ok};
use super::{alloc_str_rv, ustr_vec};
#[cfg(unix)]
use super::{
    alloc_tuple_or_adt, build_ocaml_list, decode_bool_option, decode_int_list, tag_int, uf64, ui32,
    ui64, urv,
};

/// Table mapping `Unix.socket_domain` ordinals (`0..=2`) to POSIX `AF_*` families.
#[cfg(unix)]
const SOCK_DOMAIN_TABLE: [i32; 3] = [libc::AF_UNIX, libc::AF_INET, libc::AF_INET6];

/// Table mapping `Unix.socket_type` ordinals (`0..=3`) to POSIX `SOCK_*` types.
#[cfg(unix)]
const SOCK_TYPE_TABLE: [i32; 4] = [
    libc::SOCK_STREAM,
    libc::SOCK_DGRAM,
    libc::SOCK_RAW,
    libc::SOCK_SEQPACKET,
];

/// Table mapping `Unix.shutdown_command` ordinals (`0..=2`) to POSIX `SHUT_*` modes.
#[cfg(unix)]
const SHUTDOWN_CMD_TABLE: [i32; 3] = [libc::SHUT_RD, libc::SHUT_WR, libc::SHUT_RDWR];

/// Table mapping `Unix.msg_flag` ordinals (`0..=2`) to POSIX `MSG_*` flags.
#[cfg(unix)]
const MSG_FLAG_TABLE: [i32; 3] = [libc::MSG_OOB, libc::MSG_DONTROUTE, libc::MSG_PEEK];

/// Table mapping `Unix.socket_bool_option` ordinals (`0..=9`) to `(level, optname)` pairs.
#[cfg(unix)]
const SOCKOPT_BOOL_TABLE: [(i32, i32); 10] = [
    (libc::SOL_SOCKET, libc::SO_DEBUG),
    (libc::SOL_SOCKET, libc::SO_BROADCAST),
    (libc::SOL_SOCKET, libc::SO_REUSEADDR),
    (libc::SOL_SOCKET, libc::SO_KEEPALIVE),
    (libc::SOL_SOCKET, libc::SO_DONTROUTE),
    (libc::SOL_SOCKET, libc::SO_OOBINLINE),
    (libc::SOL_SOCKET, libc::SO_ACCEPTCONN),
    (libc::IPPROTO_TCP, libc::TCP_NODELAY),
    (libc::IPPROTO_IPV6, libc::IPV6_V6ONLY),
    (libc::SOL_SOCKET, libc::SO_REUSEPORT),
];

/// Encodes an OCaml `Unix.sockaddr` into `(libc::sockaddr_storage, libc::socklen_t)`.
///
/// # Arguments
/// * `sa_rv` - OCaml `Unix.sockaddr` [`RuntimeValue`] (`ADDR_UNIX` tag `0` or `ADDR_INET` tag `1`).
/// * `syscall` - Syscall name for `Unix_error(EINVAL, ...)` on malformed addresses.
///
/// # Returns
/// Pair `(storage, addr_len)`.
#[cfg(unix)]
pub(super) fn encode_sockaddr_storage(
    sa_rv: RuntimeValue,
    syscall: &str,
) -> (libc::sockaddr_storage, libc::socklen_t) {
    // SAFETY: `sa_rv` is a heap block (`ADDR_UNIX` tag `0` or `ADDR_INET` tag `1`).
    let hdr = or_raise_invalid_arg(unsafe { sa_rv.read_header() });
    // SAFETY: `sockaddr_storage` is plain-old-data safe to zero-initialize.
    let mut storage: libc::sockaddr_storage = unsafe { core::mem::zeroed() };
    if hdr.tag == BlockTag::Structured(0) {
        // SAFETY: `ADDR_UNIX path` has 1 `String_tag` field.
        let path_rv = or_raise_invalid_arg(unsafe { sa_rv.read_field(0) });
        // SAFETY: Reading `path_rv` bytes.
        let path_bytes = or_raise_invalid_arg(unsafe { path_rv.string_bytes() });
        let sun_ptr = (&raw mut storage).cast::<libc::sockaddr_un>();
        // SAFETY: `sun_path` capacity inside `sockaddr_un`.
        let max_path = size_of_val(unsafe { &(*sun_ptr).sun_path }).saturating_sub(1);
        if path_bytes.len() > max_path || path_bytes.contains(&0) {
            raise_unix_ordinal(17, syscall, "");
        }
        // SAFETY: Writing `AF_UNIX` and `path_bytes` into `sockaddr_un` inside `sockaddr_storage`.
        unsafe {
            (*sun_ptr).sun_family = libc::sa_family_t::try_from(libc::AF_UNIX).unwrap_or(1);
            ptr::copy_nonoverlapping(
                path_bytes.as_ptr(),
                (&raw mut (*sun_ptr).sun_path).cast::<u8>(),
                path_bytes.len(),
            );
        }
        let len = libc::socklen_t::try_from(size_of::<libc::sockaddr_un>()).unwrap_or(0);
        return (storage, len);
    }
    // SAFETY: `ADDR_INET (ip_str, port)` has 2 inline fields `[ip_str, Val_int(port)]`.
    let ip_rv = or_raise_invalid_arg(unsafe { sa_rv.read_field(0) });
    let port_rv = or_raise_invalid_arg(unsafe { sa_rv.read_field(1) });
    // SAFETY: `ip_rv` is a 4-byte or 16-byte `String_tag` block.
    let ip_bytes = or_raise_invalid_arg(unsafe { ip_rv.string_bytes() });
    let port_u16 =
        u16::try_from(port_rv.to_int63().map_or(0, OcamlInt63::raw) & 0xFFFF).unwrap_or(0);
    if let Ok(ip4) = <[u8; 4]>::try_from(ip_bytes) {
        let sin_ptr = (&raw mut storage).cast::<libc::sockaddr_in>();
        // SAFETY: Writing IPv4 `sockaddr_in` inside `sockaddr_storage`.
        unsafe {
            (*sin_ptr).sin_family = libc::sa_family_t::try_from(libc::AF_INET).unwrap_or(2);
            (*sin_ptr).sin_port = port_u16.to_be();
            (*sin_ptr).sin_addr.s_addr = u32::from_ne_bytes(ip4);
        }
        let len = libc::socklen_t::try_from(size_of::<libc::sockaddr_in>()).unwrap_or(0);
        (storage, len)
    } else if let Ok(ip16) = <[u8; 16]>::try_from(ip_bytes) {
        let sin6_ptr = (&raw mut storage).cast::<libc::sockaddr_in6>();
        // SAFETY: Writing IPv6 `sockaddr_in6` inside `sockaddr_storage`.
        unsafe {
            (*sin6_ptr).sin6_family = libc::sa_family_t::try_from(libc::AF_INET6).unwrap_or(10);
            (*sin6_ptr).sin6_port = port_u16.to_be();
            (*sin6_ptr).sin6_addr.s6_addr = ip16;
        }
        let len = libc::socklen_t::try_from(size_of::<libc::sockaddr_in6>()).unwrap_or(0);
        (storage, len)
    } else {
        raise_unix_ordinal(12, syscall, "")
    }
}

/// Decodes a POSIX `(sockaddr_storage, socklen_t)` into an OCaml `Unix.sockaddr` [`RuntimeValue`].
///
/// # Arguments
/// * `storage` - Populated `libc::sockaddr_storage`.
/// * `addr_len` - Populated byte length from the kernel.
///
/// # Returns
/// Allocated `Unix.sockaddr` [`RuntimeValue`].
#[cfg(unix)]
fn decode_sockaddr_storage(
    storage: &libc::sockaddr_storage,
    addr_len: libc::socklen_t,
) -> RuntimeValue {
    let fam = i32::from(storage.ss_family);
    if fam == libc::AF_INET {
        let sin_ptr = ptr::from_ref(storage).cast::<libc::sockaddr_in>();
        // SAFETY: `ss_family == AF_INET` guarantees `sockaddr_in` layout.
        let (ip4, port) = unsafe {
            (
                (*sin_ptr).sin_addr.s_addr.to_ne_bytes(),
                i64::from(u16::from_be((*sin_ptr).sin_port)),
            )
        };
        let ip_rv = alloc_str_rv(&ip4);
        alloc_tuple_or_adt(
            1,
            &[ip_rv.raw(), RuntimeValue::from_i64_wrapping(port).raw()],
        )
    } else if fam == libc::AF_INET6 {
        let sin6_ptr = ptr::from_ref(storage).cast::<libc::sockaddr_in6>();
        // SAFETY: `ss_family == AF_INET6` guarantees `sockaddr_in6` layout.
        let (ip16, port) = unsafe {
            (
                (*sin6_ptr).sin6_addr.s6_addr,
                i64::from(u16::from_be((*sin6_ptr).sin6_port)),
            )
        };
        let ip_rv = alloc_str_rv(&ip16);
        alloc_tuple_or_adt(
            1,
            &[ip_rv.raw(), RuntimeValue::from_i64_wrapping(port).raw()],
        )
    } else {
        let sun_ptr = ptr::from_ref(storage).cast::<libc::sockaddr_un>();
        let path_off = core::mem::offset_of!(libc::sockaddr_un, sun_path);
        let total = usize::try_from(addr_len).unwrap_or(0);
        // SAFETY: `sun_path` slice within `sockaddr_un`.
        let max_len = size_of_val(unsafe { &(*sun_ptr).sun_path });
        let avail = total.saturating_sub(path_off).min(max_len);
        // SAFETY: Reading up to `avail` bytes from `sun_path`.
        let raw_slice = unsafe {
            core::slice::from_raw_parts((&raw const (*sun_ptr).sun_path).cast::<u8>(), avail)
        };
        let nul_pos = raw_slice
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(raw_slice.len());
        let path_rv = alloc_str_rv(raw_slice.get(..nul_pos).unwrap_or_default());
        alloc_tuple_or_adt(0, &[path_rv.raw()])
    }
}

/// Decodes an OCaml `Unix.msg_flag list` into a POSIX `recv`/`send` integer bitmask.
///
/// # Arguments
/// * `list_rv` - OCaml `msg_flag list` [`RuntimeValue`].
///
/// # Returns
/// Combined `MSG_*` flags `i32`.
#[cfg(unix)]
fn decode_msg_flags(list_rv: RuntimeValue) -> i32 {
    let mut flags = 0_i32;
    for ord in decode_int_list(list_rv) {
        if let Some(&bit) = usize::try_from(ord)
            .ok()
            .and_then(|u| MSG_FLAG_TABLE.get(u))
        {
            flags |= bit;
        }
    }
    flags
}

/// Dispatches `inet_addr_of_string`, `string_of_inet_addr`, socket lifecycle, `recv`/`send`,
/// `getsockopt`/`setsockopt`, `select`, `gethostname`, and `getaddrinfo`.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
pub(super) fn dispatch_unix_net(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_unix_inet_addr_of_string" => {
            let raw = ustr_vec(params, 0);
            let text = String::from_utf8_lossy(&raw);
            let Ok(parsed) = text.parse::<IpAddr>() else {
                raise_named_with_rust_str("Failure", "inet_addr_of_string");
            };
            let rv = match parsed {
                IpAddr::V4(v4) => alloc_str_rv(&v4.octets()),
                IpAddr::V6(v6) => alloc_str_rv(&v6.octets()),
            };
            return Some(rv.raw().cast_signed());
        }
        "caml_unix_string_of_inet_addr" => {
            let raw = ustr_vec(params, 0);
            let formatted = match raw.len() {
                4 => {
                    let b4 = <[u8; 4]>::try_from(raw.as_slice()).unwrap_or([0; 4]);
                    Ipv4Addr::from(b4).to_string()
                }
                16 => {
                    let b16 = <[u8; 16]>::try_from(raw.as_slice()).unwrap_or([0; 16]);
                    Ipv6Addr::from(b16).to_string()
                }
                _ => raise_named_with_rust_str("Invalid_argument", "string_of_inet_addr"),
            };
            return Some(alloc_str_rv(formatted.as_bytes()).raw().cast_signed());
        }
        _ => {}
    }
    #[cfg(not(unix))]
    {
        let _ = (prim, params);
        None
    }
    #[cfg(unix)]
    dispatch_unix_net_posix(prim, params)
}

/// Dispatches POSIX socket, datagram, option, `select`, `gethostname`, and `getaddrinfo` primitives.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
#[cfg(unix)]
fn dispatch_unix_net_posix(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_unix_socket" => {
            let cloexec = decode_bool_option(urv(params, 0), true);
            let dom_idx = usize::try_from(ui64(params, 1)).unwrap_or(1);
            let typ_idx = usize::try_from(ui64(params, 2)).unwrap_or(0);
            let dom = SOCK_DOMAIN_TABLE
                .get(dom_idx)
                .copied()
                .unwrap_or(libc::AF_INET);
            let typ = SOCK_TYPE_TABLE
                .get(typ_idx)
                .copied()
                .unwrap_or(libc::SOCK_STREAM);
            let proto = ui32(params, 3);
            // SAFETY: Creating POSIX socket `(dom, typ, proto)`.
            let fd = require_posix_nonneg(
                i64::from(unsafe { libc::socket(dom, typ, proto) }),
                "socket",
                "",
            );
            if cloexec {
                set_fd_cloexec(i32::try_from(fd).unwrap_or(-1), true, "socket");
            }
            Some(tag_int(fd))
        }
        "caml_unix_socketpair" => {
            let cloexec = decode_bool_option(urv(params, 0), true);
            let dom_idx = usize::try_from(ui64(params, 1)).unwrap_or(0);
            let typ_idx = usize::try_from(ui64(params, 2)).unwrap_or(0);
            let dom = SOCK_DOMAIN_TABLE
                .get(dom_idx)
                .copied()
                .unwrap_or(libc::AF_UNIX);
            let typ = SOCK_TYPE_TABLE
                .get(typ_idx)
                .copied()
                .unwrap_or(libc::SOCK_STREAM);
            let proto = ui32(params, 3);
            let mut fds = [0_i32; 2];
            // SAFETY: `fds` is a valid 2-element array for `socketpair`.
            require_posix_ok(
                unsafe { libc::socketpair(dom, typ, proto, fds.as_mut_ptr()) },
                "socketpair",
                "",
            );
            let [s0, s1] = fds;
            if cloexec {
                set_fd_cloexec(s0, true, "socketpair");
                set_fd_cloexec(s1, true, "socketpair");
            }
            let pair = alloc_tuple_or_adt(
                0,
                &[
                    RuntimeValue::from_i64_wrapping(i64::from(s0)).raw(),
                    RuntimeValue::from_i64_wrapping(i64::from(s1)).raw(),
                ],
            );
            Some(pair.raw().cast_signed())
        }
        "caml_unix_bind" => {
            let fd = ui32(params, 0);
            let (storage, len) = encode_sockaddr_storage(urv(params, 1), "bind");
            // SAFETY: `storage` and `len` encode a valid socket address.
            let rc = unsafe { libc::bind(fd, (&raw const storage).cast::<libc::sockaddr>(), len) };
            require_posix_ok(rc, "bind", "");
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_connect" => {
            let fd = ui32(params, 0);
            let (storage, len) = encode_sockaddr_storage(urv(params, 1), "connect");
            // SAFETY: Releasing runtime system around potentially blocking `connect(2)`.
            unsafe { crate::ffi::caml_release_runtime_system() };
            let rc =
                unsafe { libc::connect(fd, (&raw const storage).cast::<libc::sockaddr>(), len) };
            unsafe { crate::ffi::caml_acquire_runtime_system() };
            require_posix_ok(rc, "connect", "");
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_listen" => {
            // SAFETY: `listen(fd, backlog)` is safe for any `(fd, backlog)`.
            require_posix_ok(
                unsafe { libc::listen(ui32(params, 0), ui32(params, 1)) },
                "listen",
                "",
            );
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        _ => dispatch_unix_accept_and_sockname(prim, params)
            .or_else(|| dispatch_unix_net_io_opts_dns(prim, params)),
    }
}

/// Dispatches `accept`, `shutdown`, `getsockname`, and `getpeername` socket primitives.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
#[cfg(unix)]
fn dispatch_unix_accept_and_sockname(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_unix_accept" => {
            let cloexec = decode_bool_option(urv(params, 0), true);
            let fd = ui32(params, 1);
            // SAFETY: `sockaddr_storage` is plain-old-data safe to zero-initialize.
            let mut storage: libc::sockaddr_storage = unsafe { core::mem::zeroed() };
            let mut len =
                libc::socklen_t::try_from(size_of::<libc::sockaddr_storage>()).unwrap_or(0);
            // SAFETY: Releasing runtime system around blocking `accept(2)`.
            unsafe { crate::ffi::caml_release_runtime_system() };
            let client = unsafe {
                libc::accept(
                    fd,
                    (&raw mut storage).cast::<libc::sockaddr>(),
                    &raw mut len,
                )
            };
            unsafe { crate::ffi::caml_acquire_runtime_system() };
            let cfd = require_posix_nonneg(i64::from(client), "accept", "");
            if cloexec {
                set_fd_cloexec(client, true, "accept");
            }
            let addr_rv = decode_sockaddr_storage(&storage, len);
            Some(
                alloc_tuple_or_adt(
                    0,
                    &[RuntimeValue::from_i64_wrapping(cfd).raw(), addr_rv.raw()],
                )
                .raw()
                .cast_signed(),
            )
        }
        "caml_unix_shutdown" => {
            let cmd_idx = usize::try_from(ui64(params, 1)).unwrap_or(2);
            let how = SHUTDOWN_CMD_TABLE
                .get(cmd_idx)
                .copied()
                .unwrap_or(libc::SHUT_RDWR);
            // SAFETY: `shutdown(fd, how)` is safe for any `(fd, how)`.
            require_posix_ok(
                unsafe { libc::shutdown(ui32(params, 0), how) },
                "shutdown",
                "",
            );
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_getsockname" | "caml_unix_getpeername" => {
            let fd = ui32(params, 0);
            // SAFETY: `sockaddr_storage` is plain-old-data safe to zero-initialize.
            let mut storage: libc::sockaddr_storage = unsafe { core::mem::zeroed() };
            let mut len =
                libc::socklen_t::try_from(size_of::<libc::sockaddr_storage>()).unwrap_or(0);
            // SAFETY: Populating `storage` via `getsockname` or `getpeername`.
            let (rc, sname) = if prim == "caml_unix_getsockname" {
                (
                    unsafe {
                        libc::getsockname(
                            fd,
                            (&raw mut storage).cast::<libc::sockaddr>(),
                            &raw mut len,
                        )
                    },
                    "getsockname",
                )
            } else {
                (
                    unsafe {
                        libc::getpeername(
                            fd,
                            (&raw mut storage).cast::<libc::sockaddr>(),
                            &raw mut len,
                        )
                    },
                    "getpeername",
                )
            };
            require_posix_ok(rc, sname, "");
            Some(decode_sockaddr_storage(&storage, len).raw().cast_signed())
        }
        _ => None,
    }
}

/// Dispatches socket `recv`/`send`, `getsockopt`/`setsockopt`, `select`, `gethostname`, and `getaddrinfo`.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
#[cfg(unix)]
fn dispatch_unix_net_io_opts_dns(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_unix_recv" | "caml_unix_recvfrom" => {
            Some(exec_unix_recv(params, prim == "caml_unix_recvfrom"))
        }
        "caml_unix_send" => Some(exec_unix_send(params, false)),
        "caml_unix_sendto" | "caml_unix_sendto_native" => Some(exec_unix_send(params, true)),
        "caml_unix_getsockopt" => {
            let fd = ui32(params, 0);
            let opt_idx = usize::try_from(ui64(params, 1)).unwrap_or(0);
            let (level, optname) = SOCKOPT_BOOL_TABLE
                .get(opt_idx)
                .copied()
                .unwrap_or((libc::SOL_SOCKET, libc::SO_REUSEADDR));
            let mut val = 0_i32;
            let mut len = libc::socklen_t::try_from(size_of::<i32>()).unwrap_or(4);
            // SAFETY: Querying 4-byte `c_int` boolean socket option into `val`.
            let rc = unsafe {
                libc::getsockopt(
                    fd,
                    level,
                    optname,
                    (&raw mut val).cast::<c_void>(),
                    &raw mut len,
                )
            };
            require_posix_ok(rc, "getsockopt", "");
            Some(RuntimeValue::from_bool(val != 0).raw().cast_signed())
        }
        "caml_unix_setsockopt" => {
            let fd = ui32(params, 0);
            let opt_idx = usize::try_from(ui64(params, 1)).unwrap_or(0);
            let (level, optname) = SOCKOPT_BOOL_TABLE
                .get(opt_idx)
                .copied()
                .unwrap_or((libc::SOL_SOCKET, libc::SO_REUSEADDR));
            let val = i32::from(urv(params, 2) != RuntimeValue::FALSE);
            let len = libc::socklen_t::try_from(size_of::<i32>()).unwrap_or(4);
            // SAFETY: Setting 4-byte `c_int` boolean socket option from `val`.
            let rc = unsafe {
                libc::setsockopt(fd, level, optname, (&raw const val).cast::<c_void>(), len)
            };
            require_posix_ok(rc, "setsockopt", "");
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_select" => Some(exec_unix_select(params)),
        "caml_unix_gethostname" => {
            let mut buf = vec![0_u8; 256];
            // SAFETY: `buf` provides `256` writable bytes to `gethostname`.
            require_posix_ok(
                unsafe { libc::gethostname(buf.as_mut_ptr().cast::<c_char>(), buf.len()) },
                "gethostname",
                "",
            );
            let nul = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
            Some(
                alloc_str_rv(buf.get(..nul).unwrap_or_default())
                    .raw()
                    .cast_signed(),
            )
        }
        "caml_unix_getaddrinfo" => Some(exec_unix_getaddrinfo(params)),
        _ => None,
    }
}

/// Executes `caml_unix_recv` (`with_from = false`) or `caml_unix_recvfrom` (`with_from = true`).
///
/// # Arguments
/// * `params` - `[fd, buf, pos, len, msg_flags]`.
/// * `with_from` - `true` to return `(count, sender_sockaddr)`.
///
/// # Returns
/// Tagged byte count or `(count, sockaddr)` tuple bits.
#[cfg(unix)]
fn exec_unix_recv(params: &[i64], with_from: bool) -> i64 {
    let fd = ui32(params, 0);
    let pos = usize::try_from(ui64(params, 2).max(0)).unwrap_or(0);
    let len = usize::try_from(ui64(params, 3).max(0)).unwrap_or(0);
    let flags = decode_msg_flags(urv(params, 4));
    let mut tmp = vec![0_u8; len];
    // SAFETY: `sockaddr_storage` is plain-old-data safe to zero-initialize.
    let mut storage: libc::sockaddr_storage = unsafe { core::mem::zeroed() };
    let mut alen = libc::socklen_t::try_from(size_of::<libc::sockaddr_storage>()).unwrap_or(0);
    // SAFETY: Releasing runtime lock around blocking `recv` / `recvfrom` into `tmp`.
    unsafe { crate::ffi::caml_release_runtime_system() };
    let n = if with_from {
        unsafe {
            libc::recvfrom(
                fd,
                tmp.as_mut_ptr().cast::<c_void>(),
                tmp.len(),
                flags,
                (&raw mut storage).cast::<libc::sockaddr>(),
                &raw mut alen,
            )
        }
    } else {
        unsafe { libc::recv(fd, tmp.as_mut_ptr().cast::<c_void>(), tmp.len(), flags) }
    };
    unsafe { crate::ffi::caml_acquire_runtime_system() };
    let sname = if with_from { "recvfrom" } else { "recv" };
    let got_i64 = require_posix_nonneg(i64::try_from(n).unwrap_or(-1), sname, "");
    let got = usize::try_from(got_i64).unwrap_or(0);
    let buf_rv = urv(params, 1);
    // SAFETY: `buf_rv` is a mutable `String_tag` block re-read after re-acquiring the runtime lock.
    let blen = or_raise_invalid_arg(unsafe { buf_rv.string_len() });
    let bptr = or_raise_invalid_arg(buf_rv.as_block_ptr()).cast::<u8>();
    // SAFETY: `bptr` has `blen` writable payload bytes.
    let dst = unsafe { core::slice::from_raw_parts_mut(bptr, blen) };
    for (slot, &byte) in dst.iter_mut().skip(pos).zip(tmp.iter().take(got)) {
        *slot = byte;
    }
    if with_from {
        let sa = decode_sockaddr_storage(&storage, alen);
        alloc_tuple_or_adt(
            0,
            &[RuntimeValue::from_i64_wrapping(got_i64).raw(), sa.raw()],
        )
        .raw()
        .cast_signed()
    } else {
        tag_int(got_i64)
    }
}

/// Executes `caml_unix_send` (`with_dest = false`) or `caml_unix_sendto` (`with_dest = true`).
///
/// # Arguments
/// * `params` - `[fd, buf, pos, len, msg_flags, (dest_sockaddr)]`.
/// * `with_dest` - `true` to send to `params[5]` via `sendto`.
///
/// # Returns
/// Tagged byte count sent.
#[cfg(unix)]
fn exec_unix_send(params: &[i64], with_dest: bool) -> i64 {
    let fd = ui32(params, 0);
    let pos = usize::try_from(ui64(params, 2).max(0)).unwrap_or(0);
    let len = usize::try_from(ui64(params, 3).max(0)).unwrap_or(0);
    let flags = decode_msg_flags(urv(params, 4));
    let raw = ustr_vec(params, 1);
    let slice = raw.get(pos..pos.saturating_add(len)).unwrap_or_default();
    let sname = if with_dest { "sendto" } else { "send" };
    let dest_opt = with_dest.then(|| encode_sockaddr_storage(urv(params, 5), sname));
    // SAFETY: Releasing runtime lock around potentially blocking `send` / `sendto`.
    unsafe { crate::ffi::caml_release_runtime_system() };
    let n = if let Some((ref storage, alen)) = dest_opt {
        unsafe {
            libc::sendto(
                fd,
                slice.as_ptr().cast::<c_void>(),
                slice.len(),
                flags,
                ptr::from_ref(storage).cast::<libc::sockaddr>(),
                alen,
            )
        }
    } else {
        unsafe { libc::send(fd, slice.as_ptr().cast::<c_void>(), slice.len(), flags) }
    };
    unsafe { crate::ffi::caml_acquire_runtime_system() };
    tag_int(require_posix_nonneg(
        i64::try_from(n).unwrap_or(-1),
        sname,
        "",
    ))
}

/// Executes `caml_unix_select` over `(read_fds, write_fds, except_fds, timeout_sec)` via `libc::poll`
/// (eliminating `FD_SETSIZE = 1024` descriptor limits).
///
/// # Arguments
/// * `params` - `[read_list, write_list, except_list, timeout_float]`.
///
/// # Returns
/// 3-tuple `(ready_reads, ready_writes, ready_excepts)` bits.
#[cfg(unix)]
fn exec_unix_select(params: &[i64]) -> i64 {
    let r_fds = decode_int_list(urv(params, 0));
    let w_fds = decode_int_list(urv(params, 1));
    let e_fds = decode_int_list(urv(params, 2));
    let timeout_sec = uf64(params, 3);
    let timeout_ms = if timeout_sec < 0.0 {
        -1_i32
    } else {
        let ms_i64 = crate::ffi::numeric_prims::f64_trunc_to_i64((timeout_sec * 1000.0).ceil());
        i32::try_from(ms_i64.clamp(0, i64::from(i32::MAX))).unwrap_or(i32::MAX)
    };
    let mut mask_by_fd: BTreeMap<i32, i16> = BTreeMap::new();
    for &fd in &r_fds {
        *mask_by_fd
            .entry(i32::try_from(fd).unwrap_or(-1))
            .or_insert(0) |= libc::POLLIN;
    }
    for &fd in &w_fds {
        *mask_by_fd
            .entry(i32::try_from(fd).unwrap_or(-1))
            .or_insert(0) |= libc::POLLOUT;
    }
    for &fd in &e_fds {
        *mask_by_fd
            .entry(i32::try_from(fd).unwrap_or(-1))
            .or_insert(0) |= libc::POLLPRI;
    }
    let mut poll_vec: Vec<libc::pollfd> = mask_by_fd
        .iter()
        .map(|(&fd, &events)| libc::pollfd {
            fd,
            events,
            revents: 0,
        })
        .collect();
    let nfds = libc::nfds_t::try_from(poll_vec.len()).unwrap_or(0);
    // SAFETY: Releasing runtime system around `poll(2)` over owned `poll_vec`.
    unsafe { crate::ffi::caml_release_runtime_system() };
    let rc = unsafe { libc::poll(poll_vec.as_mut_ptr(), nfds, timeout_ms) };
    unsafe { crate::ffi::caml_acquire_runtime_system() };
    require_posix_ok(rc, "select", "");
    if poll_vec.iter().any(|p| (p.revents & libc::POLLNVAL) != 0) {
        raise_unix_ordinal(3, "select", "");
    }
    let revents_map: BTreeMap<i32, i16> = poll_vec.into_iter().map(|p| (p.fd, p.revents)).collect();
    let filter_ready = |orig: &[i64], mask: i16| -> RuntimeValue {
        let ready: Vec<u64> = orig
            .iter()
            .copied()
            .filter(|&fd| {
                let rev = i32::try_from(fd)
                    .ok()
                    .and_then(|k| revents_map.get(&k).copied())
                    .unwrap_or(0);
                (rev & mask) != 0
            })
            .map(|fd| RuntimeValue::from_i64_wrapping(fd).raw())
            .collect();
        build_ocaml_list(&ready)
    };
    let r_out = filter_ready(&r_fds, libc::POLLIN | libc::POLLHUP | libc::POLLERR);
    let w_out = filter_ready(&w_fds, libc::POLLOUT | libc::POLLERR);
    let e_out = filter_ready(&e_fds, libc::POLLPRI);
    alloc_tuple_or_adt(0, &[r_out.raw(), w_out.raw(), e_out.raw()])
        .raw()
        .cast_signed()
}

/// Resolves host and service names into an OCaml `Unix.addr_info list` (`caml_unix_getaddrinfo`).
///
/// # Arguments
/// * `params` - `[host_str, service_str, getaddrinfo_option_list]`.
///
/// # Returns
/// Head `RuntimeValue` bits of the resolved `addr_info list` (`[]` on resolution failure).
#[cfg(unix)]
fn exec_unix_getaddrinfo(params: &[i64]) -> i64 {
    let host_raw = ustr_vec(params, 0);
    let serv_raw = ustr_vec(params, 1);
    let Ok(c_host) = CString::new(host_raw.clone()) else {
        return tag_int(0);
    };
    let Ok(c_serv) = CString::new(serv_raw.clone()) else {
        return tag_int(0);
    };
    // SAFETY: `libc::addrinfo` is plain-old-data safe to zero-initialize.
    let mut hints: libc::addrinfo = unsafe { core::mem::zeroed() };
    let mut opts = urv(params, 2);
    while opts.is_block() {
        // SAFETY: Cons cell `[opt_hd, opt_tl]`.
        let hd = or_raise_invalid_arg(unsafe { opts.read_field(0) });
        opts = or_raise_invalid_arg(unsafe { opts.read_field(1) });
        if hd.is_block() {
            // SAFETY: Payload constructor (`AI_FAMILY` tag 0, `AI_SOCKTYPE` tag 1, `AI_PROTOCOL` tag 2).
            let ohdr = or_raise_invalid_arg(unsafe { hd.read_header() });
            let arg0 = or_raise_invalid_arg(unsafe { hd.read_field(0) })
                .to_int63()
                .map_or(0, OcamlInt63::raw);
            let u0 = usize::try_from(arg0).unwrap_or(0);
            match ohdr.tag.to_byte() {
                0 => {
                    hints.ai_family = SOCK_DOMAIN_TABLE
                        .get(u0)
                        .copied()
                        .unwrap_or(libc::AF_UNSPEC);
                }
                1 => hints.ai_socktype = SOCK_TYPE_TABLE.get(u0).copied().unwrap_or(0),
                _ => hints.ai_protocol = i32::try_from(arg0).unwrap_or(0),
            }
        } else {
            match hd.to_int63().map_or(-1, OcamlInt63::raw) {
                0 => hints.ai_flags |= libc::AI_NUMERICHOST,
                1 => hints.ai_flags |= libc::AI_CANONNAME,
                _ => hints.ai_flags |= libc::AI_PASSIVE,
            }
        }
    }
    let node_ptr = if host_raw.is_empty() {
        ptr::null()
    } else {
        c_host.as_ptr()
    };
    let serv_ptr = if serv_raw.is_empty() {
        ptr::null()
    } else {
        c_serv.as_ptr()
    };
    let mut res_ptr: *mut libc::addrinfo = ptr::null_mut();
    // SAFETY: Releasing runtime system around DNS/NSS `getaddrinfo` lookup.
    unsafe { crate::ffi::caml_release_runtime_system() };
    let rc = unsafe { libc::getaddrinfo(node_ptr, serv_ptr, &raw const hints, &raw mut res_ptr) };
    unsafe { crate::ffi::caml_acquire_runtime_system() };
    if rc != 0 {
        return tag_int(0);
    }
    // SAFETY: `res_ptr` is a valid linked list returned by `libc::getaddrinfo` (or `NULL`).
    let list_rv = unsafe { collect_addrinfo_list_rv(res_ptr.cast_const()) };
    // SAFETY: Freeing `res_ptr` linked list allocated by `libc::getaddrinfo`.
    unsafe { libc::freeaddrinfo(res_ptr) };
    list_rv.raw().cast_signed()
}

/// Walks a `libc::addrinfo` linked list and builds the corresponding OCaml `Unix.addr_info list`.
///
/// # Arguments
/// * `cur` - Head pointer of a C `addrinfo` linked list (`NULL` produces `[]`).
///
/// # Returns
/// Head [`RuntimeValue`] of the converted OCaml list.
///
/// # Safety
/// Caller must ensure `cur` is `NULL` or a valid `ai_next`-linked chain of `libc::addrinfo` nodes.
#[cfg(unix)]
#[must_use]
pub unsafe fn collect_addrinfo_list_rv(mut cur: *const libc::addrinfo) -> RuntimeValue {
    let mut records = Vec::new();
    while !cur.is_null() {
        // SAFETY: Caller guarantees `cur` points to a readable `libc::addrinfo`.
        let ai = unsafe { &*cur };
        if let Some(rec_rv) = convert_addrinfo_node(ai) {
            records.push(rec_rv.raw());
        }
        cur = ai.ai_next.cast_const();
    }
    build_ocaml_list(&records)
}

/// Converts one `libc::addrinfo` node into an OCaml `Unix.addr_info` record when its family/socktype are supported.
///
/// # Arguments
/// * `ai` - Borrowed `libc::addrinfo` entry.
///
/// # Returns
/// `Some(addr_info_rv)` for `AF_UNIX`/`AF_INET`/`AF_INET6` with non-null `ai_addr`, else `None`.
#[cfg(unix)]
#[must_use]
pub fn convert_addrinfo_node(ai: &libc::addrinfo) -> Option<RuntimeValue> {
    if ai.ai_addr.is_null() {
        return None;
    }
    let fam_pos = SOCK_DOMAIN_TABLE.iter().position(|&f| f == ai.ai_family)?;
    let fam_ord = i64::try_from(fam_pos).unwrap_or(1);
    let st_ord = SOCK_TYPE_TABLE
        .iter()
        .position(|&t| t == ai.ai_socktype)
        .and_then(|u| i64::try_from(u).ok())
        .unwrap_or(0);
    // SAFETY: `sockaddr_storage` is plain-old-data safe to zero-initialize.
    let mut storage: libc::sockaddr_storage = unsafe { core::mem::zeroed() };
    let copy_len = usize::try_from(ai.ai_addrlen)
        .unwrap_or(0)
        .min(size_of::<libc::sockaddr_storage>());
    // SAFETY: Copying `copy_len` bytes from non-null `ai.ai_addr` into aligned `storage`.
    unsafe {
        ptr::copy_nonoverlapping(
            ai.ai_addr.cast::<u8>(),
            (&raw mut storage).cast::<u8>(),
            copy_len,
        );
    }
    let sa_rv = decode_sockaddr_storage(&storage, ai.ai_addrlen);
    // SAFETY: `c_str_bytes` returns `b""` when `ai.ai_canonname` is `NULL`.
    let canon_bytes = unsafe { c_str_bytes(ai.ai_canonname) }.to_vec();
    let canon_rv = alloc_str_rv(&canon_bytes);
    Some(alloc_tuple_or_adt(
        0,
        &[
            RuntimeValue::from_i64_wrapping(fam_ord).raw(),
            RuntimeValue::from_i64_wrapping(st_ord).raw(),
            RuntimeValue::from_i64_wrapping(i64::from(ai.ai_protocol)).raw(),
            sa_rv.raw(),
            canon_rv.raw(),
        ],
    ))
}
