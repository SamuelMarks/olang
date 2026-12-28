// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Win32/portable implementations of `Unix.*` socket, pipe, process, and filesystem primitives on `Win32UnixBridge`.

use crate::ffi::or_raise_invalid_arg;
use crate::ffi::unix_ops::{
    alloc_str_rv, alloc_tuple_or_adt, build_ocaml_list, decode_int_list, tag_int, ubox_f64,
    ubox_i64, uboxed_i64, ucstr_arg, uf64, ui32, ui64, urv, ustr_vec,
};
use crate::value::RuntimeValue;
use olang_error::{OlangError, OlangResult};
use olang_ports::unix_sys::{OsDescriptor, SocketOptIntOption, SpawnedProcessId};
use std::net::{IpAddr, Ipv4Addr};
use std::path::Path;
use std::sync::Arc;

use super::win32_bridge_state::{Win32BridgeState, Win32PipeRole, Win32SocketEntry};
use super::{
    MissingEntryDisposition, Win32FileAccess, Win32OpenDisposition, Win32SeekOrigin, Win32SockAddr,
    Win32SocketFlagState, Win32StatSummary, Win32UnixBridge, alloc_string_array_rv,
    decode_int_option_rv, decode_socket_float_opt, decode_socket_int_opt, decode_win32_sockaddr_rv,
    dispatch_unix_ext_prim_with_port, encode_int_option_bits, encode_unix_error_option_bits,
    raise_end_of_file, raise_not_found, raise_port_error_as_unix, seconds_f64_to_micros,
};

impl Win32UnixBridge {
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
            Win32SocketEntry::new_accepted(srv_local, cli_addr.clone(), c2s, s2c),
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
        self.dispatch_win32_env_and_time(prim, params)
            .or_else(|| self.dispatch_win32_fs_and_io(prim, params))
            .or_else(|| self.dispatch_win32_proc_and_pipe(prim, params))
            .or_else(|| self.dispatch_win32_winsock(prim, params))
            .or_else(|| dispatch_unix_ext_prim_with_port(prim, params, &*self.sys))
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
                    crate::ffi::unix_ops::decode_cstring_array(urv(params, 1), "create_process")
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
            _ => self.dispatch_win32_sockopts(prim, params),
        }
    }

    /// Dispatches boolean, integer, `int option`, `float`, and `SO_ERROR` socket options on [`Win32UnixBridge`].
    ///
    /// # Arguments
    /// * `prim` - Runtime primitive symbol.
    /// * `params` - Raw signed `i64` OCaml argument slice.
    ///
    /// # Returns
    /// `Some(result_bits)` when matched, or `None`.
    fn dispatch_win32_sockopts(&self, prim: &str, params: &[i64]) -> Option<i64> {
        match prim {
            "caml_unix_getsockopt" | "unix_getsockopt" => {
                let sock = OsDescriptor::new(ui64(params, 0));
                let ord = u8::try_from(ui64(params, 1).max(0)).unwrap_or(u8::MAX);
                let st = self.getsockopt_bool(sock, ord).unwrap_or_else(|e| {
                    raise_port_error_as_unix(
                        &e,
                        "getsockopt",
                        "",
                        MissingEntryDisposition::RaiseUnixEnoent,
                    )
                });
                Some(RuntimeValue::from_bool(st.is_enabled()).raw().cast_signed())
            }
            "caml_unix_setsockopt" | "unix_setsockopt" => {
                let sock = OsDescriptor::new(ui64(params, 0));
                let ord = u8::try_from(ui64(params, 1).max(0)).unwrap_or(u8::MAX);
                let st = Win32SocketFlagState::from_ocaml_rv(urv(params, 2));
                if let Err(e) = self.setsockopt_bool(sock, ord, st) {
                    raise_port_error_as_unix(
                        &e,
                        "setsockopt",
                        "",
                        MissingEntryDisposition::RaiseUnixEnoent,
                    );
                }
                Some(RuntimeValue::UNIT.raw().cast_signed())
            }
            "caml_unix_getsockopt_int" | "unix_getsockopt_int" => {
                let sock = OsDescriptor::new(ui64(params, 0));
                let opt = decode_socket_int_opt(ui64(params, 1));
                let v = self.getsockopt_int(sock, opt).unwrap_or_else(|e| {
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
                if let Err(e) = self.setsockopt_int(sock, opt, ui32(params, 2)) {
                    raise_port_error_as_unix(
                        &e,
                        "setsockopt_int",
                        "",
                        MissingEntryDisposition::RaiseUnixEnoent,
                    );
                }
                Some(RuntimeValue::UNIT.raw().cast_signed())
            }
            _ => self.dispatch_win32_sockopts_optint_float_err(prim, params),
        }
    }

    /// Dispatches `getsockopt_optint`/`setsockopt_optint`, `getsockopt_float`/`setsockopt_float`, and `getsockopt_error`.
    ///
    /// # Arguments
    /// * `prim` - Runtime primitive symbol.
    /// * `params` - Raw signed `i64` OCaml argument slice.
    ///
    /// # Returns
    /// `Some(result_bits)` when matched, or `None`.
    fn dispatch_win32_sockopts_optint_float_err(&self, prim: &str, params: &[i64]) -> Option<i64> {
        match prim {
            "caml_unix_getsockopt_optint" | "unix_getsockopt_optint" => {
                let sock = OsDescriptor::new(ui64(params, 0));
                let v = self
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
                if let Err(e) = self.setsockopt_optint(sock, SocketOptIntOption::LingerSeconds, val)
                {
                    raise_port_error_as_unix(
                        &e,
                        "setsockopt_optint",
                        "",
                        MissingEntryDisposition::RaiseUnixEnoent,
                    );
                }
                Some(RuntimeValue::UNIT.raw().cast_signed())
            }
            "caml_unix_getsockopt_float" | "unix_getsockopt_float" => {
                let sock = OsDescriptor::new(ui64(params, 0));
                let opt = decode_socket_float_opt(ui64(params, 1));
                let micros = self.getsockopt_float(sock, opt).unwrap_or_else(|e| {
                    raise_port_error_as_unix(
                        &e,
                        "getsockopt_float",
                        "",
                        MissingEntryDisposition::RaiseUnixEnoent,
                    )
                });
                Some(ubox_f64(crate::ffi::memprof::u64_to_f64(micros) * 1.0e-6))
            }
            "caml_unix_setsockopt_float" | "unix_setsockopt_float" => {
                let sock = OsDescriptor::new(ui64(params, 0));
                let opt = decode_socket_float_opt(ui64(params, 1));
                let micros = seconds_f64_to_micros(uf64(params, 2));
                if let Err(e) = self.setsockopt_float(sock, opt, micros) {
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
                let err_opt = self.getsockopt_error(sock).unwrap_or_else(|e| {
                    raise_port_error_as_unix(
                        &e,
                        "getsockopt_error",
                        "",
                        MissingEntryDisposition::RaiseUnixEnoent,
                    )
                });
                Some(encode_unix_error_option_bits(err_opt))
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
