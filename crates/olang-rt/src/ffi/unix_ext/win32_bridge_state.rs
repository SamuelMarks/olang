// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Portable Win32 `Unix` bridge state (`Win32FileAccess`, `Win32SockAddr`, `Win32StatSummary`, `Win32UnixBridge`).

use crate::ffi::{or_raise_invalid_arg, raise_named_with_rust_str};
use crate::value::RuntimeValue;
use olang_error::{OlangError, OlangResult};
use olang_ports::fs::{FsPort, StdFs};
use olang_ports::unix_sys::{
    HostUnixSyscallAdapter, OsDescriptor, OsUnixSyscallPort, SocketFloatOption, SocketIntOption,
    SocketOptIntOption, SpawnedProcessId,
};
use olang_types::modes::ProcessExitCode;
use olang_types::ocaml_abi::{BlockTag, OcamlInt63};
use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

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
pub(super) struct Win32FileHandle {
    /// Backing filesystem path.
    pub(super) path: PathBuf,
    /// Current byte offset cursor.
    pub(super) cursor: u64,
    /// Access permissions.
    pub(super) access: Win32FileAccess,
    /// Whether writes always seek to EOF first.
    pub(super) append_on_write: bool,
}

/// Direction of an open pipe descriptor inside [`Win32BridgeState`].
pub(super) enum Win32PipeRole {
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

/// Default Winsock2 `SO_SNDBUF` and `SO_RCVBUF` buffer capacity in bytes (`64 KiB`).
pub const DEFAULT_WIN32_SOCKET_BUF_BYTES: i32 = 65_536;

/// Strongly typed boolean state for Winsock2 `Unix.getsockopt` / `Unix.setsockopt` options.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Win32SocketFlagState {
    /// Boolean socket option is disabled (`false`).
    Disabled,
    /// Boolean socket option is enabled (`true`).
    Enabled,
}

impl Win32SocketFlagState {
    /// Reports whether `self` represents [`Self::Enabled`].
    ///
    /// # Returns
    /// `true` when `self` is [`Self::Enabled`], `false` when [`Self::Disabled`].
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        match self {
            Self::Disabled => false,
            Self::Enabled => true,
        }
    }

    /// Decodes an OCaml boolean [`RuntimeValue`] (`Val_false` vs `Val_true`) into [`Self`].
    ///
    /// # Arguments
    /// * `rv` - OCaml `bool` [`RuntimeValue`].
    ///
    /// # Returns
    /// [`Self::Disabled`] when `rv` equals [`RuntimeValue::FALSE`], otherwise [`Self::Enabled`].
    #[must_use]
    pub const fn from_ocaml_rv(rv: RuntimeValue) -> Self {
        if rv.raw() == RuntimeValue::FALSE.raw() {
            Self::Disabled
        } else {
            Self::Enabled
        }
    }
}

/// Returns the default Winsock2 value for `opt` prior to any `setsockopt_int` override.
///
/// # Arguments
/// * `opt` - Queried [`SocketIntOption`].
///
/// # Returns
/// [`DEFAULT_WIN32_SOCKET_BUF_BYTES`] (`65,536`) for `SO_SNDBUF`/`SO_RCVBUF`, or `0` otherwise.
#[must_use]
const fn default_win32_socket_int_opt(opt: SocketIntOption) -> i32 {
    match opt {
        SocketIntOption::SendBufBytes | SocketIntOption::RecvBufBytes => {
            DEFAULT_WIN32_SOCKET_BUF_BYTES
        }
        SocketIntOption::ReuseAddr
        | SocketIntOption::KeepAlive
        | SocketIntOption::Broadcast
        | SocketIntOption::TcpNoDelay => 0,
    }
}

/// Virtual Winsock2 socket state inside [`Win32BridgeState`].
pub(super) struct Win32SocketEntry {
    /// Bound local address, if any.
    pub(super) local_addr: Option<Win32SockAddr>,
    /// Connected remote address, if any.
    pub(super) peer_addr: Option<Win32SockAddr>,
    /// Whether `listen` has been called on this socket.
    pub(super) listening: bool,
    /// Bitmask of enabled `Unix.socket_bool_option` ordinals (`0..=15`).
    pub(super) bool_opts: u16,
    /// Explicit overrides for `Unix.socket_int_option` ([`SocketIntOption`]).
    pub(super) int_opts: BTreeMap<SocketIntOption, i32>,
    /// Optional `SO_LINGER` timeout in seconds (`Unix.socket_optint_option`).
    pub(super) linger_secs: Option<i32>,
    /// Receive timeout (`SO_RCVTIMEO`) in microseconds.
    pub(super) recv_timeout_micros: u64,
    /// Send timeout (`SO_SNDTIMEO`) in microseconds.
    pub(super) send_timeout_micros: u64,
    /// Optional pending asynchronous `SO_ERROR` `errno` cleared upon `getsockopt_error`.
    pub(super) pending_error: Option<i32>,
    /// Queued incoming accepted peer descriptors/addresses.
    pub(super) accept_queue: Win32AcceptQueue,
    /// Inbound byte/datagram queue `(payload, sender_addr)`.
    pub(super) inbound: Win32DatagramQueue,
    /// Outbound stream queue connected to peer's `inbound` when stream-connected.
    pub(super) peer_inbound: Option<Win32DatagramQueue>,
}

impl Win32SocketEntry {
    /// Creates a freshly opened, unbound [`Win32SocketEntry`] with default Winsock2 options.
    ///
    /// # Returns
    /// Initialized [`Win32SocketEntry`].
    pub(super) fn new_open() -> Self {
        Self {
            local_addr: None,
            peer_addr: None,
            listening: false,
            bool_opts: 0,
            int_opts: BTreeMap::new(),
            linger_secs: None,
            recv_timeout_micros: 0,
            send_timeout_micros: 0,
            pending_error: None,
            accept_queue: Arc::new(Mutex::new(VecDeque::new())),
            inbound: Arc::new(Mutex::new(VecDeque::new())),
            peer_inbound: None,
        }
    }

    /// Creates an accepted connected stream [`Win32SocketEntry`] inheriting default Winsock2 options.
    ///
    /// # Arguments
    /// * `local_addr` - Bound listener address.
    /// * `peer_addr` - Connected remote client address.
    /// * `inbound` - Client-to-server byte queue.
    /// * `peer_inbound` - Server-to-client byte queue.
    ///
    /// # Returns
    /// Connected [`Win32SocketEntry`].
    pub(super) fn new_accepted(
        local_addr: Option<Win32SockAddr>,
        peer_addr: Win32SockAddr,
        inbound: Win32DatagramQueue,
        peer_inbound: Win32DatagramQueue,
    ) -> Self {
        Self {
            local_addr,
            peer_addr: Some(peer_addr),
            peer_inbound: Some(peer_inbound),
            inbound,
            ..Self::new_open()
        }
    }
}

/// Synchronized state table backing [`Win32UnixBridge`].
#[derive(Default)]
pub(super) struct Win32BridgeState {
    /// Monotonic descriptor allocator (`>= 100`).
    pub(super) next_fd: i64,
    /// Monotonic directory stream handle allocator (`>= 1`).
    pub(super) next_dir_id: i64,
    /// Next ephemeral loopback port (`>= 49_152`).
    pub(super) next_ephemeral_port: u16,
    /// Open file handles.
    pub(super) files: BTreeMap<OsDescriptor, Win32FileHandle>,
    /// Open pipe ends.
    pub(super) pipes: BTreeMap<OsDescriptor, Win32PipeRole>,
    /// Open directory streams `(entries, cursor)`.
    pub(super) dirs: BTreeMap<i64, (Vec<String>, usize)>,
    /// Virtual/isolated environment variables (`KEY -> VALUE`).
    pub(super) env_vars: BTreeMap<String, String>,
    /// Open Winsock2 sockets.
    pub(super) sockets: BTreeMap<OsDescriptor, Win32SocketEntry>,
    /// Listening socket backlog queues indexed by bound [`Win32SockAddr`].
    pub(super) listeners: BTreeMap<Win32SockAddr, Win32AcceptQueue>,
}

/// Portable cross-platform Win32 `Unix` implementation backed by [`FsPort`] and [`OsUnixSyscallPort`].
///
/// Unconditionally compiled on all platforms so Windows file I/O, `CreatePipe`, `CreateProcessW`/`waitpid`,
/// environment, `gettimeofday`/`sleepf`, and Winsock2 socket dispatch achieve 100% branch coverage on
/// macOS, Linux, and Windows MSVC alike.
pub struct Win32UnixBridge {
    /// Filesystem port backing Win32 file/directory syscalls.
    pub(super) fs: Arc<dyn FsPort>,
    /// OS syscall port backing pipes, process spawning, timers, and typed socket options.
    pub(super) sys: Arc<dyn OsUnixSyscallPort>,
    /// Mutex-protected handle, pipe, directory, environment, and Winsock2 state.
    pub(super) state: Mutex<Win32BridgeState>,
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

/// Snapshots initial host environment variables when supported by the target OS.
///
/// # Returns
/// Map of initial `"KEY" -> "VALUE"` bindings.
#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
fn seed_host_bridge_env_vars() -> BTreeMap<String, String> {
    std::env::vars().collect()
}

/// Returns an empty initial environment map on freestanding `wasm32-unknown-unknown` guests.
///
/// # Returns
/// Empty [`BTreeMap`].
#[cfg(all(target_family = "wasm", target_os = "unknown"))]
const fn seed_host_bridge_env_vars() -> BTreeMap<String, String> {
    BTreeMap::new()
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
        let init = Win32BridgeState {
            next_fd: 5_000,
            next_dir_id: 1,
            next_ephemeral_port: 49_152,
            env_vars: seed_host_bridge_env_vars(),
            ..Win32BridgeState::default()
        };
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
    pub(super) fn lock_state(&self) -> std::sync::MutexGuard<'_, Win32BridgeState> {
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
    pub(super) const fn alloc_fd(guard: &mut Win32BridgeState) -> OsDescriptor {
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

    /// Reports whether `fd` names an active file or pipe descriptor in this [`Win32UnixBridge`].
    ///
    /// # Arguments
    /// * `fd` - Candidate [`OsDescriptor`].
    ///
    /// # Returns
    /// `true` when `fd` is currently open in `files` or `pipes`.
    #[must_use]
    pub fn has_open_io_fd(&self, fd: OsDescriptor) -> bool {
        let guard = self.lock_state();
        guard.files.contains_key(&fd) || guard.pipes.contains_key(&fd)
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
        let _ = self.sys.open_pipe()?;
        let shared_q = Arc::new(Mutex::new(VecDeque::new()));
        let mut guard = self.lock_state();
        let r_fd = Self::alloc_fd(&mut guard);
        let w_fd = Self::alloc_fd(&mut guard);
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
        crate::ffi::concurrency_and_gc::query_wall_clock_seconds()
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
            unsafe { crate::ffi::caml_release_runtime_system() };
            #[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
            std::thread::sleep(dur);
            #[cfg(all(target_family = "wasm", target_os = "unknown"))]
            let _ = dur;
            // SAFETY: Re-acquiring runtime lock after sleep when attached.
            unsafe { crate::ffi::caml_acquire_runtime_system() };
        }
    }

    /// Allocates a virtual Winsock2 socket [`OsDescriptor`].
    ///
    /// # Returns
    /// Newly opened socket [`OsDescriptor`].
    pub fn socket(&self) -> OsDescriptor {
        let mut guard = self.lock_state();
        let fd = Self::alloc_fd(&mut guard);
        let _ = guard.sockets.insert(fd, Win32SocketEntry::new_open());
        drop(guard);
        fd
    }

    /// Queries boolean socket option `opt_ordinal` on Winsock2 socket `sock` (`Unix.getsockopt`).
    ///
    /// # Arguments
    /// * `sock` - Open socket [`OsDescriptor`].
    /// * `opt_ordinal` - `Unix.socket_bool_option` constructor ordinal (`0..=9`).
    ///
    /// # Returns
    /// Observed [`Win32SocketFlagState`].
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] (`ENOTSOCK`) if `sock` is not an active socket.
    pub fn getsockopt_bool(
        &self,
        sock: OsDescriptor,
        opt_ordinal: u8,
    ) -> OlangResult<Win32SocketFlagState> {
        let guard = self.lock_state();
        let ent = guard.sockets.get(&sock).ok_or_else(|| {
            OlangError::io(
                "win32:getsockopt",
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "ENOTSOCK"),
            )
        })?;
        let bit = 1_u16.checked_shl(u32::from(opt_ordinal)).unwrap_or(0);
        let enabled = (opt_ordinal == 6 && ent.listening) || (ent.bool_opts & bit) != 0;
        drop(guard);
        Ok(if enabled {
            Win32SocketFlagState::Enabled
        } else {
            Win32SocketFlagState::Disabled
        })
    }

    /// Updates boolean socket option `opt_ordinal` on Winsock2 socket `sock` (`Unix.setsockopt`).
    ///
    /// # Arguments
    /// * `sock` - Open socket [`OsDescriptor`].
    /// * `opt_ordinal` - `Unix.socket_bool_option` constructor ordinal (`0..=9`).
    /// * `state` - Desired [`Win32SocketFlagState`].
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] (`ENOTSOCK`) if `sock` is not an active socket.
    pub fn setsockopt_bool(
        &self,
        sock: OsDescriptor,
        opt_ordinal: u8,
        state: Win32SocketFlagState,
    ) -> OlangResult<()> {
        let mut guard = self.lock_state();
        let ent = guard.sockets.get_mut(&sock).ok_or_else(|| {
            OlangError::io(
                "win32:setsockopt",
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "ENOTSOCK"),
            )
        })?;
        let bit = 1_u16.checked_shl(u32::from(opt_ordinal)).unwrap_or(0);
        match state {
            Win32SocketFlagState::Enabled => ent.bool_opts |= bit,
            Win32SocketFlagState::Disabled => ent.bool_opts &= !bit,
        }
        drop(guard);
        Ok(())
    }

    /// Queries integer socket option `opt` on Winsock2 socket `sock` (`Unix.getsockopt_int`).
    ///
    /// # Arguments
    /// * `sock` - Open socket [`OsDescriptor`].
    /// * `opt` - [`SocketIntOption`] (`SO_SNDBUF`, `SO_RCVBUF`, etc.).
    ///
    /// # Returns
    /// Configured integer option value (defaulting to [`DEFAULT_WIN32_SOCKET_BUF_BYTES`] for buffer sizes).
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] (`ENOTSOCK`) if `sock` is not an active socket.
    pub fn getsockopt_int(&self, sock: OsDescriptor, opt: SocketIntOption) -> OlangResult<i32> {
        let guard = self.lock_state();
        let ent = guard.sockets.get(&sock).ok_or_else(|| {
            OlangError::io(
                "win32:getsockopt_int",
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "ENOTSOCK"),
            )
        })?;
        let val = ent
            .int_opts
            .get(&opt)
            .copied()
            .unwrap_or_else(|| default_win32_socket_int_opt(opt));
        drop(guard);
        Ok(val)
    }

    /// Updates integer socket option `opt` on Winsock2 socket `sock` (`Unix.setsockopt_int`).
    ///
    /// # Arguments
    /// * `sock` - Open socket [`OsDescriptor`].
    /// * `opt` - [`SocketIntOption`].
    /// * `value` - Desired integer option value.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] (`ENOTSOCK`) if `sock` is not an active socket.
    pub fn setsockopt_int(
        &self,
        sock: OsDescriptor,
        opt: SocketIntOption,
        value: i32,
    ) -> OlangResult<()> {
        let mut guard = self.lock_state();
        let ent = guard.sockets.get_mut(&sock).ok_or_else(|| {
            OlangError::io(
                "win32:setsockopt_int",
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "ENOTSOCK"),
            )
        })?;
        let _ = ent.int_opts.insert(opt, value);
        drop(guard);
        Ok(())
    }

    /// Queries optional-integer socket option `opt` (`SO_LINGER`) on Winsock2 socket `sock`.
    ///
    /// # Arguments
    /// * `sock` - Open socket [`OsDescriptor`].
    /// * `_opt` - [`SocketOptIntOption`].
    ///
    /// # Returns
    /// `Some(linger_seconds)` when armed, or `None` when disabled.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] (`ENOTSOCK`) if `sock` is not an active socket.
    pub fn getsockopt_optint(
        &self,
        sock: OsDescriptor,
        _opt: SocketOptIntOption,
    ) -> OlangResult<Option<i32>> {
        let guard = self.lock_state();
        let ent = guard.sockets.get(&sock).ok_or_else(|| {
            OlangError::io(
                "win32:getsockopt_optint",
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "ENOTSOCK"),
            )
        })?;
        let val = ent.linger_secs;
        drop(guard);
        Ok(val)
    }

    /// Updates optional-integer socket option `opt` (`SO_LINGER`) on Winsock2 socket `sock`.
    ///
    /// # Arguments
    /// * `sock` - Open socket [`OsDescriptor`].
    /// * `_opt` - [`SocketOptIntOption`].
    /// * `value` - `Some(seconds)` to arm linger or `None` to disable.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] (`ENOTSOCK`) if `sock` is not an active socket.
    pub fn setsockopt_optint(
        &self,
        sock: OsDescriptor,
        _opt: SocketOptIntOption,
        value: Option<i32>,
    ) -> OlangResult<()> {
        let mut guard = self.lock_state();
        let ent = guard.sockets.get_mut(&sock).ok_or_else(|| {
            OlangError::io(
                "win32:setsockopt_optint",
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "ENOTSOCK"),
            )
        })?;
        ent.linger_secs = value;
        drop(guard);
        Ok(())
    }

    /// Queries microsecond-encoded timeout socket option `opt` on Winsock2 socket `sock`.
    ///
    /// # Arguments
    /// * `sock` - Open socket [`OsDescriptor`].
    /// * `opt` - [`SocketFloatOption`] (`SO_RCVTIMEO` or `SO_SNDTIMEO`).
    ///
    /// # Returns
    /// Configured timeout in microseconds (`0` when disabled).
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] (`ENOTSOCK`) if `sock` is not an active socket.
    pub fn getsockopt_float(&self, sock: OsDescriptor, opt: SocketFloatOption) -> OlangResult<u64> {
        let guard = self.lock_state();
        let ent = guard.sockets.get(&sock).ok_or_else(|| {
            OlangError::io(
                "win32:getsockopt_float",
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "ENOTSOCK"),
            )
        })?;
        let micros = match opt {
            SocketFloatOption::RecvTimeoutMicros => ent.recv_timeout_micros,
            SocketFloatOption::SendTimeoutMicros => ent.send_timeout_micros,
        };
        drop(guard);
        Ok(micros)
    }

    /// Updates microsecond-encoded timeout socket option `opt` on Winsock2 socket `sock`.
    ///
    /// # Arguments
    /// * `sock` - Open socket [`OsDescriptor`].
    /// * `opt` - [`SocketFloatOption`] (`SO_RCVTIMEO` or `SO_SNDTIMEO`).
    /// * `micros` - Timeout duration in microseconds.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] (`ENOTSOCK`) if `sock` is not an active socket.
    pub fn setsockopt_float(
        &self,
        sock: OsDescriptor,
        opt: SocketFloatOption,
        micros: u64,
    ) -> OlangResult<()> {
        let mut guard = self.lock_state();
        let ent = guard.sockets.get_mut(&sock).ok_or_else(|| {
            OlangError::io(
                "win32:setsockopt_float",
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "ENOTSOCK"),
            )
        })?;
        match opt {
            SocketFloatOption::RecvTimeoutMicros => ent.recv_timeout_micros = micros,
            SocketFloatOption::SendTimeoutMicros => ent.send_timeout_micros = micros,
        }
        drop(guard);
        Ok(())
    }

    /// Reads and clears any pending asynchronous `SO_ERROR` on Winsock2 socket `sock`.
    ///
    /// # Arguments
    /// * `sock` - Open socket [`OsDescriptor`].
    ///
    /// # Returns
    /// `Some(errno)` if an asynchronous socket error was pending, or `None` when healthy.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] (`ENOTSOCK`) if `sock` is not an active socket.
    pub fn getsockopt_error(&self, sock: OsDescriptor) -> OlangResult<Option<i32>> {
        let mut guard = self.lock_state();
        let ent = guard.sockets.get_mut(&sock).ok_or_else(|| {
            OlangError::io(
                "win32:getsockopt_error",
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "ENOTSOCK"),
            )
        })?;
        let pending = ent.pending_error.take();
        drop(guard);
        Ok(pending)
    }

    /// Records or clears a pending asynchronous `SO_ERROR` `err_code` on Winsock2 socket `sock`.
    ///
    /// # Arguments
    /// * `sock` - Open socket [`OsDescriptor`].
    /// * `err_code` - Optional `errno` to stage for the next [`Self::getsockopt_error`] call.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] (`ENOTSOCK`) if `sock` is not an active socket.
    pub fn set_socket_error(&self, sock: OsDescriptor, err_code: Option<i32>) -> OlangResult<()> {
        let mut guard = self.lock_state();
        let ent = guard.sockets.get_mut(&sock).ok_or_else(|| {
            OlangError::io(
                "win32:set_socket_error",
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "ENOTSOCK"),
            )
        })?;
        ent.pending_error = err_code;
        drop(guard);
        Ok(())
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
