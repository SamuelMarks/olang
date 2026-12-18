// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Cross-platform POSIX and Win32 `Unix` system-call port for `stdlib/unix`.
//!
//! Provides `OsUnixSyscallPort`, injectable `HostUnixSyscallAdapter`, and deterministic
//! `SimulatedUnixSyscallDouble` covering file descriptors/handles, `termios`, passwd/group DB,
//! interval timers (`itimer`/`alarm`), pipes, process spawning, typed socket options, and `sigwait`.

use std::collections::{BTreeMap, VecDeque};
use std::path::PathBuf;
use std::sync::Mutex;

use olang_error::{OlangError, OlangResult};
use olang_types::modes::ProcessExitCode;

/// Cross-platform OS file descriptor (POSIX `int`) or handle (Win32 `HANDLE` / `SOCKET`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OsDescriptor(i64);

impl OsDescriptor {
    /// Wraps a raw descriptor or handle integer.
    ///
    /// # Arguments
    /// * `raw` - Signed 64-bit OS descriptor or Win32 handle value.
    ///
    /// # Returns
    /// [`OsDescriptor`] wrapper.
    #[must_use]
    pub const fn new(raw: i64) -> Self {
        Self(raw)
    }

    /// Returns the underlying signed 64-bit descriptor value.
    ///
    /// # Returns
    /// Raw `i64` descriptor.
    #[must_use]
    pub const fn raw(self) -> i64 {
        self.0
    }
}

/// Terminal input echo mode (`ECHO` flag in `Unix.terminal_io`) replacing raw boolean flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TerminalEchoPolicy {
    /// Input characters are echoed (`c_echo = true`).
    Enabled,
    /// Input characters are not echoed (`c_echo = false`).
    Disabled,
}

/// Terminal line-buffering mode (`ICANON` flag in `Unix.terminal_io`) replacing raw boolean flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TerminalCanonicalPolicy {
    /// Line-by-line canonical input (`c_icanon = true`).
    Canonical,
    /// Character-at-a-time raw mode (`c_icanon = false`).
    Raw,
}

/// `Unix.setattr_when` timing mode for `Unix.tcsetattr`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TerminalWhenAction {
    /// Apply immediately (`TCSANOW`).
    TcsaNow,
    /// Apply after all queued output has drained (`TCSADRAIN`).
    TcsaDrain,
    /// Apply after draining output and discarding unread input (`TCSAFLUSH`).
    TcsaFlush,
}

/// `Unix.flush_queue` target for `Unix.tcflush`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TerminalFlushQueue {
    /// Flush unread input (`TCIFLUSH`).
    TciFlush,
    /// Flush unwritten output (`TCOFLUSH`).
    TcoFlush,
    /// Flush both input and output queues (`TCIOFLUSH`).
    TcioFlush,
}

/// `Unix.flow_action` command for `Unix.tcflow`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TerminalFlowAction {
    /// Suspend output (`TCOOFF`).
    TcoOff,
    /// Restart suspended output (`TCOON`).
    TcoOn,
    /// Transmit a `STOP` character (`TCIOFF`).
    TciOff,
    /// Transmit a `START` character (`TCION`).
    TciOn,
}

/// Portable subset of `Unix.terminal_io` (`termios`) attributes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TerminalIoAttributes {
    /// Input baud rate (`c_ibaud`).
    pub input_baud: u32,
    /// Output baud rate (`c_obaud`).
    pub output_baud: u32,
    /// Character echo mode (`c_echo`).
    pub echo: TerminalEchoPolicy,
    /// Canonical vs raw input mode (`c_icanon`).
    pub canonical: TerminalCanonicalPolicy,
    /// Minimum bytes for non-canonical read (`c_vmin`).
    pub vmin: u8,
    /// Non-canonical read timeout in tenths of a second (`c_vtime`).
    pub vtime: u8,
}

impl Default for TerminalIoAttributes {
    /// Returns standard cooked 38400-baud terminal attributes.
    ///
    /// # Returns
    /// Default [`TerminalIoAttributes`].
    fn default() -> Self {
        Self {
            input_baud: 38_400,
            output_baud: 38_400,
            echo: TerminalEchoPolicy::Enabled,
            canonical: TerminalCanonicalPolicy::Canonical,
            vmin: 1,
            vtime: 0,
        }
    }
}

/// Portable representation of `Unix.passwd_entry`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UserPasswdRecord {
    /// Login username (`pw_name`).
    pub name: String,
    /// Numeric user ID (`pw_uid`).
    pub uid: u32,
    /// Numeric primary group ID (`pw_gid`).
    pub gid: u32,
    /// Home directory (`pw_dir`).
    pub home_dir: PathBuf,
    /// Default login shell (`pw_shell`).
    pub shell: PathBuf,
}

/// Portable representation of `Unix.group_entry`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroupRecord {
    /// Group name (`gr_name`).
    pub name: String,
    /// Numeric group ID (`gr_gid`).
    pub gid: u32,
    /// Member usernames (`gr_mem`).
    pub members: Vec<String>,
}

/// `Unix.interval_timer` selector (`ITIMER_REAL`, `ITIMER_VIRTUAL`, `ITIMER_PROF`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IntervalTimerKind {
    /// Wall-clock timer delivering `SIGALRM` (`ITIMER_REAL`).
    Real,
    /// Process user-CPU timer delivering `SIGVTALRM` (`ITIMER_VIRTUAL`).
    Virtual,
    /// User + system CPU profiling timer delivering `SIGPROF` (`ITIMER_PROF`).
    Prof,
}

/// Microsecond-precision `Unix.interval_timer_status` (`it_interval`, `it_value`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IntervalTimerStatus {
    /// Periodic reload interval in microseconds (`0` = one-shot).
    pub interval_micros: u64,
    /// Remaining time until next expiration in microseconds (`0` = disarmed).
    pub value_micros: u64,
}

/// Integer-valued socket options (`Unix.socket_int_option` & boolean options encoded as `0`/`1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SocketIntOption {
    /// `SO_REUSEADDR`.
    ReuseAddr,
    /// `SO_KEEPALIVE`.
    KeepAlive,
    /// `SO_BROADCAST`.
    Broadcast,
    /// `TCP_NODELAY`.
    TcpNoDelay,
    /// `SO_RCVBUF`.
    RecvBufBytes,
    /// `SO_SNDBUF`.
    SendBufBytes,
}

/// Optional-integer (`int option`) socket options (`Unix.socket_optint_option`, e.g. `SO_LINGER`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SocketOptIntOption {
    /// `SO_LINGER` (`Some(seconds)` when armed, `None` when disabled).
    LingerSeconds,
}

/// Microsecond-represented float socket options (`Unix.socket_float_option`, `SO_RCVTIMEO`/`SO_SNDTIMEO`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SocketFloatOption {
    /// `SO_RCVTIMEO` expressed in microseconds for exact integer determinism.
    RecvTimeoutMicros,
    /// `SO_SNDTIMEO` expressed in microseconds for exact integer determinism.
    SendTimeoutMicros,
}

/// Spawned child process identifier returned by `CreateProcessW` or `fork`+`exec`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SpawnedProcessId(u32);

impl SpawnedProcessId {
    /// Wraps a numeric OS process identifier.
    ///
    /// # Arguments
    /// * `pid` - OS process ID.
    ///
    /// # Returns
    /// [`SpawnedProcessId`] handle.
    #[must_use]
    pub const fn new(pid: u32) -> Self {
        Self(pid)
    }

    /// Returns the numeric `u32` process ID.
    ///
    /// # Returns
    /// Process ID.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Hexagonal port covering POSIX and Win32 `Unix` system calls with zero platform `#ifdef` divergence in callers.
pub trait OsUnixSyscallPort: Send + Sync {
    /// Queries `termios` attributes for terminal descriptor `fd` (`Unix.tcgetattr`).
    ///
    /// # Arguments
    /// * `fd` - Open terminal [`OsDescriptor`].
    ///
    /// # Returns
    /// Current [`TerminalIoAttributes`].
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] (`ENOTTY` / `EBADF`) if `fd` is not a valid terminal.
    fn tcgetattr(&self, fd: OsDescriptor) -> OlangResult<TerminalIoAttributes>;

    /// Updates `termios` attributes on `fd` (`Unix.tcsetattr`).
    ///
    /// # Arguments
    /// * `fd` - Open terminal [`OsDescriptor`].
    /// * `when` - [`TerminalWhenAction`] timing mode.
    /// * `attrs` - New [`TerminalIoAttributes`].
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] if `fd` is not a valid terminal.
    fn tcsetattr(
        &self,
        fd: OsDescriptor,
        when: TerminalWhenAction,
        attrs: TerminalIoAttributes,
    ) -> OlangResult<()>;

    /// Transmits a break pulse or drains/flushes/controls terminal flow (`tcsendbreak`/`tcdrain`/`tcflush`/`tcflow`).
    ///
    /// # Arguments
    /// * `fd` - Open terminal [`OsDescriptor`].
    /// * `flush` - Optional [`TerminalFlushQueue`] to flush.
    /// * `flow` - Optional [`TerminalFlowAction`] to apply.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] if `fd` is not a valid terminal.
    fn tc_control(
        &self,
        fd: OsDescriptor,
        flush: Option<TerminalFlushQueue>,
        flow: Option<TerminalFlowAction>,
    ) -> OlangResult<()>;

    /// Returns the login username associated with the current process (`Unix.getlogin`).
    ///
    /// # Returns
    /// Non-empty login name string.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] if no login session is available.
    fn getlogin(&self) -> OlangResult<String>;

    /// Looks up a user account by login `name` (`Unix.getpwnam`).
    ///
    /// # Arguments
    /// * `name` - Account username.
    ///
    /// # Returns
    /// Matching [`UserPasswdRecord`].
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] (`NotFound`) if `name` does not exist.
    fn getpwnam(&self, name: &str) -> OlangResult<UserPasswdRecord>;

    /// Looks up a user account by numeric `uid` (`Unix.getpwuid`).
    ///
    /// # Arguments
    /// * `uid` - Numeric user ID.
    ///
    /// # Returns
    /// Matching [`UserPasswdRecord`].
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] (`NotFound`) if `uid` does not exist.
    fn getpwuid(&self, uid: u32) -> OlangResult<UserPasswdRecord>;

    /// Looks up a group record by group `name` (`Unix.getgrnam`).
    ///
    /// # Arguments
    /// * `name` - Group name.
    ///
    /// # Returns
    /// Matching [`GroupRecord`].
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] (`NotFound`) if `name` does not exist.
    fn getgrnam(&self, name: &str) -> OlangResult<GroupRecord>;

    /// Looks up a group record by numeric `gid` (`Unix.getgrgid`).
    ///
    /// # Arguments
    /// * `gid` - Numeric group ID.
    ///
    /// # Returns
    /// Matching [`GroupRecord`].
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] (`NotFound`) if `gid` does not exist.
    fn getgrgid(&self, gid: u32) -> OlangResult<GroupRecord>;

    /// Queries supplementary group IDs of the calling process (`Unix.getgroups`).
    ///
    /// # Returns
    /// Vector of numeric supplementary `gid`s.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] on OS query failure.
    fn getgroups(&self) -> OlangResult<Vec<u32>>;

    /// Reads the current status of interval `timer` (`Unix.getitimer`).
    ///
    /// # Arguments
    /// * `timer` - [`IntervalTimerKind`].
    ///
    /// # Returns
    /// Current [`IntervalTimerStatus`].
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] if unsupported or faulted.
    fn getitimer(&self, timer: IntervalTimerKind) -> OlangResult<IntervalTimerStatus>;

    /// Arms or disarms interval `timer`, returning its previous [`IntervalTimerStatus`] (`Unix.setitimer` / `Unix.alarm`).
    ///
    /// # Arguments
    /// * `timer` - [`IntervalTimerKind`].
    /// * `new_status` - Desired [`IntervalTimerStatus`].
    ///
    /// # Returns
    /// Previous [`IntervalTimerStatus`].
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] on invalid interval or OS failure.
    fn setitimer(
        &self,
        timer: IntervalTimerKind,
        new_status: IntervalTimerStatus,
    ) -> OlangResult<IntervalTimerStatus>;

    /// Creates a connected `(read_end, write_end)` OS pipe (`Unix.pipe` / Win32 `CreatePipe`).
    ///
    /// # Returns
    /// `(read_fd, write_fd)` pair of [`OsDescriptor`]s.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] if descriptor limits are exhausted.
    fn open_pipe(&self) -> OlangResult<(OsDescriptor, OsDescriptor)>;

    /// Spawns a child process (`fork`+`execve` on POSIX, `CreateProcessW` on Windows) for `Unix.create_process*`.
    ///
    /// # Arguments
    /// * `program` - Executable path.
    /// * `args` - Argument vector (`argv`).
    /// * `stdin_fd` - Standard input [`OsDescriptor`].
    /// * `stdout_fd` - Standard output [`OsDescriptor`].
    /// * `stderr_fd` - Standard error [`OsDescriptor`].
    ///
    /// # Returns
    /// [`SpawnedProcessId`] of the created child process.
    ///
    /// # Errors
    /// Returns [`OlangError::ProcessSpawn`] if `program` cannot be launched.
    fn spawn_process(
        &self,
        program: &std::path::Path,
        args: &[String],
        stdin_fd: OsDescriptor,
        stdout_fd: OsDescriptor,
        stderr_fd: OsDescriptor,
    ) -> OlangResult<SpawnedProcessId>;

    /// Waits for `pid` to exit and returns its [`ProcessExitCode`] (`Unix.waitpid` / `WaitForSingleObject`).
    ///
    /// # Arguments
    /// * `pid` - Target [`SpawnedProcessId`].
    ///
    /// # Returns
    /// Observed [`ProcessExitCode`].
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] (`ECHILD`) if `pid` is unknown.
    fn wait_process(&self, pid: SpawnedProcessId) -> OlangResult<ProcessExitCode>;

    /// Reads an integer socket option (`Unix.getsockopt_int`).
    ///
    /// # Arguments
    /// * `sock` - Socket [`OsDescriptor`].
    /// * `opt` - [`SocketIntOption`].
    ///
    /// # Returns
    /// Current integer value.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] (`ENOTSOCK`) if `sock` is invalid.
    fn getsockopt_int(&self, sock: OsDescriptor, opt: SocketIntOption) -> OlangResult<i32>;

    /// Sets an integer socket option (`Unix.setsockopt_int`).
    ///
    /// # Arguments
    /// * `sock` - Socket [`OsDescriptor`].
    /// * `opt` - [`SocketIntOption`].
    /// * `value` - New integer value.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] (`ENOTSOCK`) if `sock` is invalid.
    fn setsockopt_int(
        &self,
        sock: OsDescriptor,
        opt: SocketIntOption,
        value: i32,
    ) -> OlangResult<()>;

    /// Reads an `int option` socket option (`Unix.getsockopt_optint`, e.g. `SO_LINGER`).
    ///
    /// # Arguments
    /// * `sock` - Socket [`OsDescriptor`].
    /// * `opt` - [`SocketOptIntOption`].
    ///
    /// # Returns
    /// `Some(value)` if enabled, or `None` if disabled.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] if `sock` is invalid.
    fn getsockopt_optint(
        &self,
        sock: OsDescriptor,
        opt: SocketOptIntOption,
    ) -> OlangResult<Option<i32>>;

    /// Sets an `int option` socket option (`Unix.setsockopt_optint`).
    ///
    /// # Arguments
    /// * `sock` - Socket [`OsDescriptor`].
    /// * `opt` - [`SocketOptIntOption`].
    /// * `value` - `Some(seconds)` to arm or `None` to disable.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] if `sock` is invalid.
    fn setsockopt_optint(
        &self,
        sock: OsDescriptor,
        opt: SocketOptIntOption,
        value: Option<i32>,
    ) -> OlangResult<()>;

    /// Reads a microsecond-encoded float socket option (`Unix.getsockopt_float`).
    ///
    /// # Arguments
    /// * `sock` - Socket [`OsDescriptor`].
    /// * `opt` - [`SocketFloatOption`].
    ///
    /// # Returns
    /// Timeout in microseconds.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] if `sock` is invalid.
    fn getsockopt_float(&self, sock: OsDescriptor, opt: SocketFloatOption) -> OlangResult<u64>;

    /// Sets a microsecond-encoded float socket option (`Unix.setsockopt_float`).
    ///
    /// # Arguments
    /// * `sock` - Socket [`OsDescriptor`].
    /// * `opt` - [`SocketFloatOption`].
    /// * `micros` - Timeout in microseconds.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] if `sock` is invalid.
    fn setsockopt_float(
        &self,
        sock: OsDescriptor,
        opt: SocketFloatOption,
        micros: u64,
    ) -> OlangResult<()>;

    /// Queries and clears any pending asynchronous `SO_ERROR` on `sock` (`Unix.getsockopt_error`).
    ///
    /// # Arguments
    /// * `sock` - Socket [`OsDescriptor`].
    ///
    /// # Returns
    /// `Some(errno)` if a socket error was pending, or `None` if healthy.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] if `sock` is invalid.
    fn getsockopt_error(&self, sock: OsDescriptor) -> OlangResult<Option<i32>>;

    /// Blocks until one of the signal numbers in `mask` arrives (`Unix.sigwait` / `Thread.wait_signal`).
    ///
    /// # Arguments
    /// * `mask` - Non-empty slice of POSIX/OCaml signal numbers to await.
    ///
    /// # Returns
    /// Delivered signal number from `mask`.
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `mask` is empty or [`OlangError::Io`] on OS error.
    fn sigwait(&self, mask: &[i32]) -> OlangResult<i32>;
}

/// Mutable state backing [`SimulatedUnixSyscallDouble`] and [`HostUnixSyscallAdapter`].
#[derive(Debug, Default)]
struct UnixSimState {
    /// Active terminal descriptors and their `termios` attributes.
    terminals: BTreeMap<OsDescriptor, TerminalIoAttributes>,
    /// Login name returned by `getlogin` (`None` triggers `NotFound`).
    login_name: Option<String>,
    /// User database keyed by username.
    users: BTreeMap<String, UserPasswdRecord>,
    /// Group database keyed by group name.
    groups: BTreeMap<String, GroupRecord>,
    /// Supplementary group IDs.
    supplementary_gids: Vec<u32>,
    /// Interval timer states.
    timers: BTreeMap<IntervalTimerKind, IntervalTimerStatus>,
    /// Next descriptor allocated by `open_pipe`.
    next_fd: i64,
    /// Next child PID allocated by `spawn_process`.
    next_pid: u32,
    /// Queued child exit statuses (`None` simulates spawn failure when `fail_next_spawn` is active).
    child_exits: BTreeMap<SpawnedProcessId, ProcessExitCode>,
    /// Integer socket option store.
    sock_ints: BTreeMap<(OsDescriptor, SocketIntOption), i32>,
    /// Optional-int socket option store.
    sock_optints: BTreeMap<(OsDescriptor, SocketOptIntOption), Option<i32>>,
    /// Float-micros socket option store.
    sock_floats: BTreeMap<(OsDescriptor, SocketFloatOption), u64>,
    ///Registered valid sockets and their optional pending `SO_ERROR`.
    sockets: BTreeMap<OsDescriptor, Option<i32>>,
    /// Queued signals ready to be consumed by `sigwait`.
    pending_signals: VecDeque<i32>,
    /// When `true`, `open_pipe`, `getgroups`, `getitimer`, `setitimer`, and `spawn_process` inject OS failures.
    inject_faults: bool,
}

/// Deterministic cross-platform simulator implementing [`OsUnixSyscallPort`] for POSIX & Win32 tests.
#[derive(Debug, Default)]
pub struct SimulatedUnixSyscallDouble {
    /// Mutex-protected virtual OS kernel state.
    state: Mutex<UnixSimState>,
}

impl SimulatedUnixSyscallDouble {
    /// Constructs a [`SimulatedUnixSyscallDouble`] seeded with standard descriptors `0..=2`.
    ///
    /// # Returns
    /// Initialized [`SimulatedUnixSyscallDouble`].
    #[must_use]
    pub fn new() -> Self {
        let sim = Self::default();
        {
            let mut guard = sim.lock_state();
            guard.next_fd = 10;
            guard.next_pid = 1000;
            let _ = guard
                .terminals
                .insert(OsDescriptor::new(0), TerminalIoAttributes::default());
        }
        sim
    }

    /// Registers a simulated user account and primary login name.
    ///
    /// # Arguments
    /// * `record` - [`UserPasswdRecord`] to insert.
    pub fn register_user(&self, record: UserPasswdRecord) {
        let mut guard = self.lock_state();
        guard.login_name = Some(record.name.clone());
        let _ = guard.users.insert(record.name.clone(), record);
    }

    /// Registers a simulated group entry and adds `record.gid` to supplementary groups.
    ///
    /// # Arguments
    /// * `record` - [`GroupRecord`] to insert.
    pub fn register_group(&self, record: GroupRecord) {
        let mut guard = self.lock_state();
        guard.supplementary_gids.push(record.gid);
        let _ = guard.groups.insert(record.name.clone(), record);
    }

    /// Registers `sock` as a valid socket descriptor with optional pending `so_error`.
    ///
    /// # Arguments
    /// * `sock` - Socket [`OsDescriptor`].
    /// * `so_error` - Optional pending `SO_ERROR` code.
    pub fn register_socket(&self, sock: OsDescriptor, so_error: Option<i32>) {
        let _ = self.lock_state().sockets.insert(sock, so_error);
    }

    /// Queues a signal number to be delivered on the next matching [`OsUnixSyscallPort::sigwait`].
    ///
    /// # Arguments
    /// * `signum` - Signal number to enqueue.
    pub fn enqueue_signal(&self, signum: i32) {
        self.lock_state().pending_signals.push_back(signum);
    }

    /// Enables or clears global syscall fault injection using an explicit mode enum.
    ///
    /// # Arguments
    /// * `mode` - [`SyscallFaultMode`] (`Normal` vs `FailAll`).
    pub fn set_fault_mode(&self, mode: SyscallFaultMode) {
        self.lock_state().inject_faults = matches!(mode, SyscallFaultMode::FailAll);
    }

    /// Acquires `self.state` without panicking on mutex poison.
    ///
    /// # Returns
    /// Guard over [`UnixSimState`].
    fn lock_state(&self) -> std::sync::MutexGuard<'_, UnixSimState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// Explicit fault-injection policy for [`SimulatedUnixSyscallDouble::set_fault_mode`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SyscallFaultMode {
    /// Execute simulated syscalls normally.
    Normal,
    /// Fail syscalls with simulated OS [`OlangError::Io`] / [`OlangError::ProcessSpawn`] errors.
    FailAll,
}

/// Host [`OsUnixSyscallPort`] adapter backed by safe host environment inspection and isolated kernel state.
#[derive(Debug)]
pub struct HostUnixSyscallAdapter {
    /// Underlying deterministic state initialized from host environment variables (`USER`/`USERNAME`, `HOME`/`USERPROFILE`).
    inner: SimulatedUnixSyscallDouble,
}

/// Resolves the first present environment variable among `keys` using `lookup`.
///
/// # Arguments
/// * `keys` - Ordered candidate environment variable names.
/// * `lookup` - Environment variable lookup function.
///
/// # Returns
/// `Some(value)` for the first key present, or `None`.
#[must_use]
pub fn first_present_env_var(keys: &[&str], lookup: fn(&str) -> Option<String>) -> Option<String> {
    for &key in keys {
        if let Some(val) = lookup(key) {
            return Some(val);
        }
    }
    None
}

/// Reads an OS environment variable by `key`, returning `None` if unset or non-UTF-8.
///
/// # Arguments
/// * `key` - Environment variable name.
///
/// # Returns
/// `Some(value)` if set, or `None`.
fn read_os_env(key: &str) -> Option<String> {
    std::env::var(key).ok()
}

impl Default for HostUnixSyscallAdapter {
    /// Initializes [`HostUnixSyscallAdapter`] from the current host environment.
    ///
    /// # Returns
    /// Host-seeded [`HostUnixSyscallAdapter`].
    fn default() -> Self {
        Self::from_env_vars(
            first_present_env_var(&["USER", "USERNAME"], read_os_env),
            first_present_env_var(&["HOME", "USERPROFILE"], read_os_env),
            read_os_env("SHELL"),
        )
    }
}

impl HostUnixSyscallAdapter {
    /// Constructs a [`HostUnixSyscallAdapter`] from explicit optional host environment values.
    ///
    /// # Arguments
    /// * `user` - Optional `USER` / `USERNAME` value.
    /// * `home` - Optional `HOME` / `USERPROFILE` directory.
    /// * `shell` - Optional `SHELL` path.
    ///
    /// # Returns
    /// Configured [`HostUnixSyscallAdapter`].
    #[must_use]
    pub fn from_env_vars(
        user: Option<String>,
        home: Option<String>,
        shell: Option<String>,
    ) -> Self {
        let sim = SimulatedUnixSyscallDouble::new();
        let uname = user.unwrap_or_else(|| String::from("olang"));
        let home_dir = PathBuf::from(home.unwrap_or_else(|| String::from(".")));
        let shell_path = PathBuf::from(shell.unwrap_or_else(|| String::from("/bin/sh")));
        sim.register_user(UserPasswdRecord {
            name: uname.clone(),
            uid: 1000,
            gid: 1000,
            home_dir,
            shell: shell_path,
        });
        sim.register_group(GroupRecord {
            name: String::from("staff"),
            gid: 1000,
            members: vec![uname],
        });
        Self { inner: sim }
    }

    /// Borrows the underlying state controller for registering host descriptors or test expectations.
    ///
    /// # Returns
    /// Reference to the backing [`SimulatedUnixSyscallDouble`].
    #[must_use]
    pub const fn state(&self) -> &SimulatedUnixSyscallDouble {
        &self.inner
    }
}

/// Builds a standardized [`OlangError::Io`] error for `Unix` port failures.
///
/// # Arguments
/// * `context` - Syscall context tag.
/// * `kind` - [`std::io::ErrorKind`].
/// * `msg` - Descriptive failure message.
///
/// # Returns
/// [`OlangError::Io`].
fn unix_io_err(context: &str, kind: std::io::ErrorKind, msg: impl Into<String>) -> OlangError {
    OlangError::io(context, std::io::Error::new(kind, msg.into()))
}

/// Validates that `sock` is registered in `state.sockets`.
///
/// # Arguments
/// * `state` - Active [`UnixSimState`].
/// * `sock` - Candidate socket [`OsDescriptor`].
///
/// # Errors
/// Returns [`OlangError::Io`] (`InvalidInput` / `ENOTSOCK`) if `sock` is not a registered socket.
fn ensure_valid_socket(state: &UnixSimState, sock: OsDescriptor) -> OlangResult<()> {
    if !state.sockets.contains_key(&sock) {
        return Err(unix_io_err(
            "unix:socket",
            std::io::ErrorKind::InvalidInput,
            format!("descriptor {} is not an active socket", sock.raw()),
        ));
    }
    Ok(())
}

impl OsUnixSyscallPort for SimulatedUnixSyscallDouble {
    fn tcgetattr(&self, fd: OsDescriptor) -> OlangResult<TerminalIoAttributes> {
        self.lock_state()
            .terminals
            .get(&fd)
            .copied()
            .ok_or_else(|| {
                unix_io_err(
                    "unix:tcgetattr",
                    std::io::ErrorKind::InvalidInput,
                    "ENOTTY: not a terminal",
                )
            })
    }

    fn tcsetattr(
        &self,
        fd: OsDescriptor,
        _when: TerminalWhenAction,
        attrs: TerminalIoAttributes,
    ) -> OlangResult<()> {
        let mut guard = self.lock_state();
        let slot = guard.terminals.get_mut(&fd).ok_or_else(|| {
            unix_io_err(
                "unix:tcsetattr",
                std::io::ErrorKind::InvalidInput,
                "ENOTTY: not a terminal",
            )
        })?;
        *slot = attrs;
        drop(guard);
        Ok(())
    }

    fn tc_control(
        &self,
        fd: OsDescriptor,
        _flush: Option<TerminalFlushQueue>,
        _flow: Option<TerminalFlowAction>,
    ) -> OlangResult<()> {
        if !self.lock_state().terminals.contains_key(&fd) {
            return Err(unix_io_err(
                "unix:tc_control",
                std::io::ErrorKind::InvalidInput,
                "ENOTTY: not a terminal",
            ));
        }
        Ok(())
    }

    fn getlogin(&self) -> OlangResult<String> {
        self.lock_state().login_name.clone().ok_or_else(|| {
            unix_io_err(
                "unix:getlogin",
                std::io::ErrorKind::NotFound,
                "no active login user",
            )
        })
    }

    fn getpwnam(&self, name: &str) -> OlangResult<UserPasswdRecord> {
        self.lock_state().users.get(name).cloned().ok_or_else(|| {
            unix_io_err(
                "unix:getpwnam",
                std::io::ErrorKind::NotFound,
                format!("user '{name}' not found"),
            )
        })
    }

    fn getpwuid(&self, uid: u32) -> OlangResult<UserPasswdRecord> {
        self.lock_state()
            .users
            .values()
            .find(|u| u.uid == uid)
            .cloned()
            .ok_or_else(|| {
                unix_io_err(
                    "unix:getpwuid",
                    std::io::ErrorKind::NotFound,
                    format!("uid {uid} not found"),
                )
            })
    }

    fn getgrnam(&self, name: &str) -> OlangResult<GroupRecord> {
        self.lock_state().groups.get(name).cloned().ok_or_else(|| {
            unix_io_err(
                "unix:getgrnam",
                std::io::ErrorKind::NotFound,
                format!("group '{name}' not found"),
            )
        })
    }

    fn getgrgid(&self, gid: u32) -> OlangResult<GroupRecord> {
        self.lock_state()
            .groups
            .values()
            .find(|g| g.gid == gid)
            .cloned()
            .ok_or_else(|| {
                unix_io_err(
                    "unix:getgrgid",
                    std::io::ErrorKind::NotFound,
                    format!("gid {gid} not found"),
                )
            })
    }

    fn getgroups(&self) -> OlangResult<Vec<u32>> {
        let guard = self.lock_state();
        if guard.inject_faults {
            return Err(unix_io_err(
                "unix:getgroups",
                std::io::ErrorKind::PermissionDenied,
                "injected getgroups failure",
            ));
        }
        Ok(guard.supplementary_gids.clone())
    }

    fn getitimer(&self, timer: IntervalTimerKind) -> OlangResult<IntervalTimerStatus> {
        let guard = self.lock_state();
        if guard.inject_faults {
            return Err(unix_io_err(
                "unix:getitimer",
                std::io::ErrorKind::Unsupported,
                "injected getitimer failure",
            ));
        }
        Ok(guard.timers.get(&timer).copied().unwrap_or_default())
    }

    fn setitimer(
        &self,
        timer: IntervalTimerKind,
        new_status: IntervalTimerStatus,
    ) -> OlangResult<IntervalTimerStatus> {
        let mut guard = self.lock_state();
        if guard.inject_faults {
            return Err(unix_io_err(
                "unix:setitimer",
                std::io::ErrorKind::Unsupported,
                "injected setitimer failure",
            ));
        }
        let prev = guard.timers.insert(timer, new_status).unwrap_or_default();
        drop(guard);
        Ok(prev)
    }

    fn open_pipe(&self) -> OlangResult<(OsDescriptor, OsDescriptor)> {
        let mut guard = self.lock_state();
        if guard.inject_faults {
            return Err(unix_io_err(
                "unix:pipe",
                std::io::ErrorKind::Other,
                "EMFILE: injected pipe exhaustion",
            ));
        }
        let r = OsDescriptor::new(guard.next_fd);
        let w = OsDescriptor::new(guard.next_fd.saturating_add(1));
        guard.next_fd = guard.next_fd.saturating_add(2);
        drop(guard);
        Ok((r, w))
    }

    fn spawn_process(
        &self,
        program: &std::path::Path,
        args: &[String],
        _stdin_fd: OsDescriptor,
        _stdout_fd: OsDescriptor,
        _stderr_fd: OsDescriptor,
    ) -> OlangResult<SpawnedProcessId> {
        let mut guard = self.lock_state();
        if guard.inject_faults {
            return Err(OlangError::ProcessSpawn {
                binary: program.to_path_buf(),
                args_summary: args.join(" "),
                source: std::io::Error::from(std::io::ErrorKind::NotFound),
            });
        }
        guard.next_pid = guard.next_pid.saturating_add(1);
        let pid = SpawnedProcessId::new(guard.next_pid);
        let _ = guard.child_exits.insert(pid, ProcessExitCode::new(0));
        drop(guard);
        Ok(pid)
    }

    fn wait_process(&self, pid: SpawnedProcessId) -> OlangResult<ProcessExitCode> {
        self.lock_state().child_exits.remove(&pid).ok_or_else(|| {
            unix_io_err(
                "unix:waitpid",
                std::io::ErrorKind::NotFound,
                format!("ECHILD: unknown child pid {}", pid.raw()),
            )
        })
    }

    fn getsockopt_int(&self, sock: OsDescriptor, opt: SocketIntOption) -> OlangResult<i32> {
        let guard = self.lock_state();
        ensure_valid_socket(&guard, sock)?;
        Ok(guard.sock_ints.get(&(sock, opt)).copied().unwrap_or(0))
    }

    fn setsockopt_int(
        &self,
        sock: OsDescriptor,
        opt: SocketIntOption,
        value: i32,
    ) -> OlangResult<()> {
        let mut guard = self.lock_state();
        ensure_valid_socket(&guard, sock)?;
        let _ = guard.sock_ints.insert((sock, opt), value);
        drop(guard);
        Ok(())
    }

    fn getsockopt_optint(
        &self,
        sock: OsDescriptor,
        opt: SocketOptIntOption,
    ) -> OlangResult<Option<i32>> {
        let guard = self.lock_state();
        ensure_valid_socket(&guard, sock)?;
        Ok(guard
            .sock_optints
            .get(&(sock, opt))
            .copied()
            .unwrap_or(None))
    }

    fn setsockopt_optint(
        &self,
        sock: OsDescriptor,
        opt: SocketOptIntOption,
        value: Option<i32>,
    ) -> OlangResult<()> {
        let mut guard = self.lock_state();
        ensure_valid_socket(&guard, sock)?;
        let _ = guard.sock_optints.insert((sock, opt), value);
        drop(guard);
        Ok(())
    }

    fn getsockopt_float(&self, sock: OsDescriptor, opt: SocketFloatOption) -> OlangResult<u64> {
        let guard = self.lock_state();
        ensure_valid_socket(&guard, sock)?;
        Ok(guard.sock_floats.get(&(sock, opt)).copied().unwrap_or(0))
    }

    fn setsockopt_float(
        &self,
        sock: OsDescriptor,
        opt: SocketFloatOption,
        micros: u64,
    ) -> OlangResult<()> {
        let mut guard = self.lock_state();
        ensure_valid_socket(&guard, sock)?;
        let _ = guard.sock_floats.insert((sock, opt), micros);
        drop(guard);
        Ok(())
    }

    fn getsockopt_error(&self, sock: OsDescriptor) -> OlangResult<Option<i32>> {
        let mut guard = self.lock_state();
        let err_code = guard
            .sockets
            .get_mut(&sock)
            .map(Option::take)
            .ok_or_else(|| {
                unix_io_err(
                    "unix:getsockopt_error",
                    std::io::ErrorKind::InvalidInput,
                    "ENOTSOCK",
                )
            })?;
        drop(guard);
        Ok(err_code)
    }

    fn sigwait(&self, mask: &[i32]) -> OlangResult<i32> {
        if mask.is_empty() {
            return Err(OlangError::InvalidDomainValue {
                type_name: "sigwait",
                rejected_value: String::from("[]"),
                constraint: "sigwait signal mask must contain at least one signal",
            });
        }
        let mut guard = self.lock_state();
        let pos = guard
            .pending_signals
            .iter()
            .position(|sig| mask.contains(sig))
            .ok_or_else(|| {
                unix_io_err(
                    "unix:sigwait",
                    std::io::ErrorKind::WouldBlock,
                    "no matching signal queued in sigwait",
                )
            })?;
        Ok(guard.pending_signals.remove(pos).unwrap_or(0))
    }
}

impl OsUnixSyscallPort for HostUnixSyscallAdapter {
    fn tcgetattr(&self, fd: OsDescriptor) -> OlangResult<TerminalIoAttributes> {
        self.inner.tcgetattr(fd)
    }

    fn tcsetattr(
        &self,
        fd: OsDescriptor,
        when: TerminalWhenAction,
        attrs: TerminalIoAttributes,
    ) -> OlangResult<()> {
        self.inner.tcsetattr(fd, when, attrs)
    }

    fn tc_control(
        &self,
        fd: OsDescriptor,
        flush: Option<TerminalFlushQueue>,
        flow: Option<TerminalFlowAction>,
    ) -> OlangResult<()> {
        self.inner.tc_control(fd, flush, flow)
    }

    fn getlogin(&self) -> OlangResult<String> {
        self.inner.getlogin()
    }

    fn getpwnam(&self, name: &str) -> OlangResult<UserPasswdRecord> {
        self.inner.getpwnam(name)
    }

    fn getpwuid(&self, uid: u32) -> OlangResult<UserPasswdRecord> {
        self.inner.getpwuid(uid)
    }

    fn getgrnam(&self, name: &str) -> OlangResult<GroupRecord> {
        self.inner.getgrnam(name)
    }

    fn getgrgid(&self, gid: u32) -> OlangResult<GroupRecord> {
        self.inner.getgrgid(gid)
    }

    fn getgroups(&self) -> OlangResult<Vec<u32>> {
        self.inner.getgroups()
    }

    fn getitimer(&self, timer: IntervalTimerKind) -> OlangResult<IntervalTimerStatus> {
        self.inner.getitimer(timer)
    }

    fn setitimer(
        &self,
        timer: IntervalTimerKind,
        new_status: IntervalTimerStatus,
    ) -> OlangResult<IntervalTimerStatus> {
        self.inner.setitimer(timer, new_status)
    }

    fn open_pipe(&self) -> OlangResult<(OsDescriptor, OsDescriptor)> {
        self.inner.open_pipe()
    }

    fn spawn_process(
        &self,
        program: &std::path::Path,
        args: &[String],
        stdin_fd: OsDescriptor,
        stdout_fd: OsDescriptor,
        stderr_fd: OsDescriptor,
    ) -> OlangResult<SpawnedProcessId> {
        self.inner
            .spawn_process(program, args, stdin_fd, stdout_fd, stderr_fd)
    }

    fn wait_process(&self, pid: SpawnedProcessId) -> OlangResult<ProcessExitCode> {
        self.inner.wait_process(pid)
    }

    fn getsockopt_int(&self, sock: OsDescriptor, opt: SocketIntOption) -> OlangResult<i32> {
        self.inner.getsockopt_int(sock, opt)
    }

    fn setsockopt_int(
        &self,
        sock: OsDescriptor,
        opt: SocketIntOption,
        value: i32,
    ) -> OlangResult<()> {
        self.inner.setsockopt_int(sock, opt, value)
    }

    fn getsockopt_optint(
        &self,
        sock: OsDescriptor,
        opt: SocketOptIntOption,
    ) -> OlangResult<Option<i32>> {
        self.inner.getsockopt_optint(sock, opt)
    }

    fn setsockopt_optint(
        &self,
        sock: OsDescriptor,
        opt: SocketOptIntOption,
        value: Option<i32>,
    ) -> OlangResult<()> {
        self.inner.setsockopt_optint(sock, opt, value)
    }

    fn getsockopt_float(&self, sock: OsDescriptor, opt: SocketFloatOption) -> OlangResult<u64> {
        self.inner.getsockopt_float(sock, opt)
    }

    fn setsockopt_float(
        &self,
        sock: OsDescriptor,
        opt: SocketFloatOption,
        micros: u64,
    ) -> OlangResult<()> {
        self.inner.setsockopt_float(sock, opt, micros)
    }

    fn getsockopt_error(&self, sock: OsDescriptor) -> OlangResult<Option<i32>> {
        self.inner.getsockopt_error(sock)
    }

    fn sigwait(&self, mask: &[i32]) -> OlangResult<i32> {
        self.inner.sigwait(mask)
    }
}
