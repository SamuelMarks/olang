// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! POSIX user/group DB (`getpw*`/`getgr*`), `itimerval`, network DB (`getproto*`/`getserv*`), sockopts, and `sigwait`.

#[cfg(unix)]
use crate::ffi::c_str_bytes;
#[cfg(unix)]
use crate::ffi::unix_ops::{
    alloc_str_rv, alloc_tuple_or_adt, decode_int_list, raise_unix_errno, raise_unix_ordinal,
    tag_int, ubox_f64, ucstr_arg, uf64, ui32, ui64, urv, ustr_vec,
};
#[cfg(unix)]
use crate::value::RuntimeValue;
#[cfg(unix)]
use olang_ports::unix_sys::{IntervalTimerKind, IntervalTimerStatus};
#[cfg(unix)]
use std::ffi::{CStr, CString, c_char, c_int, c_void};
#[cfg(unix)]
use std::ptr;

#[cfg(unix)]
use super::posix_hooks::netdb_static_mutex;
#[cfg(unix)]
use super::{
    PosixExtKernelHooks, alloc_string_array_rv, check_reentrant_db_status, decode_int_option_rv,
    decode_itimer_kind, decode_itimer_status_rv, encode_group_entry_bits, encode_int_option_bits,
    encode_itimer_status_bits, encode_passwd_entry_bits, encode_unix_error_option_bits,
    raise_not_found, read_null_terminated_cstr_array, seconds_f64_to_micros,
};

/// Executes reentrant `getpwnam_r` (`by_name = true`) or `getpwuid_r` (`by_name = false`).
///
/// # Arguments
/// * `params` - `[name_str]` or `[uid_int]`.
/// * `by_name` - `true` for `getpwnam_r`, `false` for `getpwuid_r`.
///
/// # Returns
/// 7-field `Unix.passwd_entry` block bits.
#[cfg(unix)]
pub(super) fn exec_posix_getpw(params: &[i64], by_name: bool) -> i64 {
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
pub(super) fn exec_posix_getgr(params: &[i64], by_name: bool) -> i64 {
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
pub(super) fn exec_posix_getgroups(hooks: PosixExtKernelHooks) -> i64 {
    // SAFETY: `raw_getgroups(0, NULL)` queries the supplementary group count without writing.
    let count_raw = unsafe { (hooks.raw_getgroups)(0, ptr::null_mut()) };
    let count = usize::try_from(crate::ffi::unix_ops::require_posix_nonneg(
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
    let got = usize::try_from(crate::ffi::unix_ops::require_posix_nonneg(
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
pub(super) fn dispatch_posix_itimer_and_fs(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "unix_mkfifo" => {
            let (c_path, path_s) = ucstr_arg(params, 0, "mkfifo");
            let mode = libc::mode_t::try_from(ui64(params, 1) & 0o7777).unwrap_or(0o666);
            // SAFETY: `c_path` is a valid NUL-terminated path.
            crate::ffi::unix_ops::require_posix_ok(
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
            crate::ffi::unix_ops::require_posix_ok(rc, "utimes", &path_s);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_getitimer" | "unix_getitimer" => {
            let which = itimer_kind_to_posix(decode_itimer_kind(ui64(params, 0)));
            // SAFETY: `libc::itimerval` is plain-old-data safe to zero-initialize.
            let mut cur: libc::itimerval = unsafe { core::mem::zeroed() };
            // SAFETY: Querying interval timer `which` into `cur`.
            crate::ffi::unix_ops::require_posix_ok(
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
            crate::ffi::unix_ops::require_posix_ok(rc, "setitimer", "");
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
    let us = u64::try_from(tv.tv_usec).unwrap_or(0);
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
pub(super) fn dispatch_posix_netdb(
    prim: &str,
    params: &[i64],
    hooks: PosixExtKernelHooks,
) -> Option<i64> {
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
    let (storage, salen) =
        crate::ffi::unix_ops::encode_sockaddr_storage(urv(params, 0), "getnameinfo");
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
    unsafe { crate::ffi::caml_release_runtime_system() };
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
    unsafe { crate::ffi::caml_acquire_runtime_system() };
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
    unsafe { crate::ffi::caml_release_runtime_system() };
    let rc = unsafe {
        (hooks.raw_getaddrinfo)(
            c_host.as_ptr(),
            ptr::null(),
            &raw const hints,
            &raw mut res_ptr,
        )
    };
    unsafe { crate::ffi::caml_acquire_runtime_system() };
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
    unsafe { crate::ffi::caml_release_runtime_system() };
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
    unsafe { crate::ffi::caml_acquire_runtime_system() };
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
pub(super) fn dispatch_posix_sockopts_and_sigwait(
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
            crate::ffi::unix_ops::require_posix_ok(rc, "getsockopt_int", "");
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
            crate::ffi::unix_ops::require_posix_ok(rc, "setsockopt_int", "");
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
            crate::ffi::unix_ops::require_posix_ok(rc, "getsockopt_optint", "");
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
            crate::ffi::unix_ops::require_posix_ok(rc, "setsockopt_optint", "");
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
            crate::ffi::unix_ops::require_posix_ok(rc, "getsockopt_float", "");
            let micros = timeval_to_micros(&tv);
            Some(ubox_f64(crate::ffi::memprof::u64_to_f64(micros) * 1.0e-6))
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
            crate::ffi::unix_ops::require_posix_ok(rc, "setsockopt_float", "");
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
            crate::ffi::unix_ops::require_posix_ok(rc, "getsockopt_error", "");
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
        if let Some(os_sig) = crate::ffi::signals::convert_ocaml_signal_number(raw_sig) {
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
    unsafe { crate::ffi::caml_release_runtime_system() };
    let rc = unsafe { (hooks.raw_sigwait)(&raw const set, &raw mut delivered) };
    unsafe { crate::ffi::caml_acquire_runtime_system() };
    if rc != 0 {
        raise_unix_errno(rc, "sigwait", "");
    }
    let os_u8 = u8::try_from(delivered).unwrap_or(1);
    tag_int(crate::ffi::signals::rev_convert_signal_number(os_u8))
}

// ============================================================================
// Portable Cross-Platform `Win32UnixBridge` (`#[cfg(windows)]` & all-OS tested)
// ============================================================================
