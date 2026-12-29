// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Subprocess execution port, timeout-enforcing `OSProcessRunner`, and `RecordedProcessRunner`.

use std::collections::{BTreeMap, VecDeque};
use std::ffi::OsString;
use std::io::Read;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use olang_error::{OlangError, OlangResult};
use olang_types::{
    modes::{ProcessExitCode, TimeoutMillis},
    paths::SandboxDirPath,
};

/// Essential OS and toolchain environment variable names required for Windows DLL loading, temp I/O, WASM SDKs, and relocated switches.
pub const ESSENTIAL_HOST_ENV_KEYS: [&str; 16] = [
    "PATH",
    "SystemRoot",
    "WINDIR",
    "SystemDrive",
    "COMSPEC",
    "PATHEXT",
    "TEMP",
    "TMP",
    "OCAMLLIB",
    "CAML_LD_LIBRARY_PATH",
    "MLIR_SYS_230_PREFIX",
    "WASI_SDK_PATH",
    "WASI_SYSROOT",
    "BINARYEN_ROOT",
    "WASMTIME_HOME",
    "OLANG_WASM_LD",
];

/// Subprocess baseline environment inheritance policy when `env_clear()` is active.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BaselineEnvPolicy {
    /// Apply only the explicit entries present in [`CommandSpec::env`].
    #[default]
    StrictExactEnv,
    /// Backfill missing [`ESSENTIAL_HOST_ENV_KEYS`] from the host environment so Windows
    /// executables resolve `SystemRoot` and DLL search paths without `STATUS_DLL_NOT_FOUND`.
    InheritOsEssentialVars,
}

/// Merges missing [`ESSENTIAL_HOST_ENV_KEYS`] from `host_vars` into `target` case-insensitively.
///
/// # Arguments
/// * `target` - Subprocess environment map being prepared.
/// * `host_vars` - Iterator of `(key, value)` environment pairs to backfill from.
pub fn merge_essential_host_env_from(
    target: &mut BTreeMap<String, String>,
    host_vars: &[(String, String)],
) {
    for (key, val) in host_vars {
        let is_essential = ESSENTIAL_HOST_ENV_KEYS
            .iter()
            .any(|cand| cand.eq_ignore_ascii_case(key));
        let already_present = target
            .keys()
            .any(|existing| existing.eq_ignore_ascii_case(key));
        if is_essential && !already_present {
            target.insert(key.clone(), val.clone());
        }
    }
}

/// Backfills missing [`ESSENTIAL_HOST_ENV_KEYS`] from [`std::env::vars`] into `target`.
///
/// # Arguments
/// * `target` - Subprocess environment map being prepared.
pub fn merge_essential_host_env(target: &mut BTreeMap<String, String>) {
    #[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
    {
        let pairs: Vec<(String, String)> = std::env::vars().collect();
        merge_essential_host_env_from(target, &pairs);
    }
    #[cfg(all(target_family = "wasm", target_os = "unknown"))]
    {
        merge_essential_host_env_from(target, &[]);
    }
}

/// Applies `policy` to a cloned or mutable environment map using `host_vars`.
///
/// # Arguments
/// * `target` - Subprocess environment map to populate.
/// * `policy` - [`BaselineEnvPolicy`] governing host environment inheritance.
/// * `host_vars` - Slice of `(key, value)` pairs representing the host environment.
pub fn apply_baseline_env_policy(
    target: &mut BTreeMap<String, String>,
    policy: BaselineEnvPolicy,
    host_vars: &[(String, String)],
) {
    match policy {
        BaselineEnvPolicy::StrictExactEnv => {}
        BaselineEnvPolicy::InheritOsEssentialVars => {
            merge_essential_host_env_from(target, host_vars);
        }
    }
}

/// Opaque OS job-object handle (`0` denotes inactive / unavailable).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JobHandle(pub usize);

/// Injectable OS job-object function table for deterministic process-tree testing across all hosts.
#[derive(Clone, Copy, Debug)]
pub struct JobObjectApi {
    /// Creates an unconfigured OS job object (`JobHandle(0)` on failure or non-Windows).
    pub create_raw_job: fn() -> JobHandle,
    /// Configures kill-on-close extended limits on `job`, returning `true` on success.
    pub configure_job: fn(job: JobHandle) -> bool,
    /// Assigns raw child process handle `process_raw` to `job`, returning `true` on success.
    pub assign_process: fn(job: JobHandle, process_raw: usize) -> bool,
    /// Terminates every process in `job` with `exit_code`.
    pub terminate_job: fn(job: JobHandle, exit_code: u32),
    /// Closes `job`.
    pub close_job: fn(job: JobHandle),
}

/// RAII guard closing an attached OS job object (and terminating leaked grandchildren if configured).
#[derive(Debug)]
pub struct ScopedJobTree {
    /// Function table managing `job`.
    api: JobObjectApi,
    /// Active non-zero job handle.
    job: JobHandle,
}

impl ScopedJobTree {
    /// Creates a job via `api` and attaches `process_raw`, closing the job immediately if attachment fails.
    ///
    /// # Arguments
    /// * `api` - [`JobObjectApi`] dispatch table.
    /// * `process_raw` - Raw OS process handle (`0` skips job creation).
    ///
    /// # Returns
    /// `Some(ScopedJobTree)` when a job was created and `process_raw` was attached, or `None` otherwise.
    #[must_use]
    pub fn attach(api: JobObjectApi, process_raw: usize) -> Option<Self> {
        if process_raw == 0 {
            return None;
        }
        let job = (api.create_raw_job)();
        if job.0 == 0 {
            return None;
        }
        if !(api.configure_job)(job) || !(api.assign_process)(job, process_raw) {
            (api.close_job)(job);
            return None;
        }
        Some(Self { api, job })
    }

    /// Returns the underlying active [`JobHandle`].
    ///
    /// # Returns
    /// Active [`JobHandle`].
    #[must_use]
    pub const fn handle(&self) -> JobHandle {
        self.job
    }

    /// Terminates every process in the attached job tree with exit code `1`.
    pub fn terminate_tree(&self) {
        (self.api.terminate_job)(self.job, 1);
    }
}

impl Drop for ScopedJobTree {
    fn drop(&mut self) {
        (self.api.close_job)(self.job);
    }
}

/// Configures OS-specific process-group isolation flags on `cmd` prior to spawning.
///
/// # Arguments
/// * `cmd` - [`Command`] builder to isolate.
#[cfg(unix)]
fn configure_command_isolation(cmd: &mut Command) {
    use std::os::unix::process::CommandExt as _;
    cmd.process_group(0);
}

/// Configures Windows `CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW` process isolation flags on `cmd`.
///
/// # Arguments
/// * `cmd` - [`Command`] builder to isolate.
#[cfg(windows)]
fn configure_command_isolation(cmd: &mut Command) {
    use std::os::windows::process::CommandExt as _;
    const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    cmd.creation_flags(CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW);
}

/// No-op process-group isolation hook on non-Unix, non-Windows targets (e.g. WASI/Wasm).
///
/// # Arguments
/// * `_cmd` - [`Command`] builder.
#[cfg(not(any(unix, windows)))]
const fn configure_command_isolation(_cmd: &mut Command) {}

/// Attaches a spawned [`Child`] to a host OS job tree when supported (no-op on Unix).
///
/// # Arguments
/// * `_child` - Newly spawned child process.
///
/// # Returns
/// Optional [`ScopedJobTree`] bound to `_child`.
#[cfg(unix)]
const fn attach_host_job_tree(_child: &Child) -> Option<ScopedJobTree> {
    None
}

/// Win32 `kernel32.dll` job-object bindings for deterministic process-tree cleanup on Windows MSVC.
#[cfg(windows)]
mod win32_job {
    use std::os::windows::io::AsRawHandle as _;
    use std::process::Child;

    use super::{JobHandle, JobObjectApi, ScopedJobTree};

    /// Win32 `JobObjectExtendedLimitInformation` class code (`9`).
    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION: i32 = 9;
    /// Win32 `JOB_OBJECT_LIMIT_BREAKAWAY_OK` flag (`0x0000_0800`).
    const JOB_OBJECT_LIMIT_BREAKAWAY_OK: u32 = 0x0000_0800;
    /// Win32 `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` flag (`0x0000_2000`).
    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;

    /// ABI-compatible Win32 `JOBOBJECT_BASIC_LIMIT_INFORMATION`.
    #[repr(C)]
    #[derive(Default)]
    struct JobObjectBasicLimitInformation {
        /// Per-process user time limit.
        per_process_user_time_limit: i64,
        /// Per-job user time limit.
        per_job_user_time_limit: i64,
        /// Limit flags bitmask.
        limit_flags: u32,
        /// Minimum working set size.
        minimum_working_set_size: usize,
        /// Maximum working set size.
        maximum_working_set_size: usize,
        /// Active process limit.
        active_process_limit: u32,
        /// Processor affinity mask.
        affinity: usize,
        /// Priority class.
        priority_class: u32,
        /// Scheduling class.
        scheduling_class: u32,
    }

    /// ABI-compatible Win32 `IO_COUNTERS`.
    #[repr(C)]
    #[derive(Default)]
    struct IoCounters {
        /// Read operations performed.
        read_ops: u64,
        /// Write operations performed.
        write_ops: u64,
        /// Non-read/write I/O operations performed.
        other_ops: u64,
        /// Bytes read.
        read_bytes: u64,
        /// Bytes written.
        write_bytes: u64,
        /// Non-read/write bytes transferred.
        other_bytes: u64,
    }

    /// ABI-compatible Win32 `JOBOBJECT_EXTENDED_LIMIT_INFORMATION`.
    #[repr(C)]
    #[derive(Default)]
    struct JobObjectExtendedLimitInformation {
        /// Embedded basic limit fields.
        basic_limit_information: JobObjectBasicLimitInformation,
        /// Cumulative I/O counters.
        io_info: IoCounters,
        /// Per-process memory limit.
        process_memory_limit: usize,
        /// Job memory limit.
        job_memory_limit: usize,
        /// Peak process memory used.
        peak_process_memory_used: usize,
        /// Peak job memory used.
        peak_job_memory_used: usize,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateJobObjectW(
            security_attrs: *mut core::ffi::c_void,
            name: *const u16,
        ) -> *mut core::ffi::c_void;
        fn SetInformationJobObject(
            job: *mut core::ffi::c_void,
            info_class: i32,
            info: *const core::ffi::c_void,
            info_len: u32,
        ) -> i32;
        fn AssignProcessToJobObject(
            job: *mut core::ffi::c_void,
            process: *mut core::ffi::c_void,
        ) -> i32;
        fn TerminateJobObject(job: *mut core::ffi::c_void, exit_code: u32) -> i32;
        fn CloseHandle(handle: *mut core::ffi::c_void) -> i32;
    }

    /// Creates an anonymous Win32 job object handle.
    ///
    /// # Returns
    /// Non-zero [`JobHandle`] on success, or `JobHandle(0)` on failure.
    fn win32_create_raw_job() -> JobHandle {
        // SAFETY: Passing null security attributes and null name creates an anonymous Win32 Job Object.
        let handle = unsafe { CreateJobObjectW(core::ptr::null_mut(), core::ptr::null()) };
        JobHandle(handle.expose_provenance())
    }

    /// Configures `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_BREAKAWAY_OK` on `job`.
    ///
    /// # Arguments
    /// * `job` - Non-zero Win32 [`JobHandle`] returned by [`win32_create_raw_job`].
    ///
    /// # Returns
    /// `true` if `SetInformationJobObject` succeeded.
    fn win32_configure_job(job: JobHandle) -> bool {
        let handle = core::ptr::with_exposed_provenance_mut::<core::ffi::c_void>(job.0);
        let mut info = JobObjectExtendedLimitInformation::default();
        info.basic_limit_information.limit_flags =
            JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_BREAKAWAY_OK;
        let len = u32::try_from(size_of::<JobObjectExtendedLimitInformation>()).unwrap_or(0);
        // SAFETY: `handle` is a valid Job Object and `info` points to an initialized `JobObjectExtendedLimitInformation`.
        unsafe {
            SetInformationJobObject(
                handle,
                JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                core::ptr::from_ref(&info).cast::<core::ffi::c_void>(),
                len,
            ) != 0
        }
    }

    /// Assigns `process_raw` to `job`.
    ///
    /// # Arguments
    /// * `job` - Active Win32 [`JobHandle`].
    /// * `process_raw` - Raw Win32 process `HANDLE` integer.
    ///
    /// # Returns
    /// `true` if `AssignProcessToJobObject` succeeded.
    fn win32_assign_process(job: JobHandle, process_raw: usize) -> bool {
        let job_ptr = core::ptr::with_exposed_provenance_mut::<core::ffi::c_void>(job.0);
        let proc_ptr = core::ptr::with_exposed_provenance_mut::<core::ffi::c_void>(process_raw);
        // SAFETY: `job_ptr` and `proc_ptr` are live Win32 kernel handles for the duration of `attach`.
        unsafe { AssignProcessToJobObject(job_ptr, proc_ptr) != 0 }
    }

    /// Terminates all processes in `job` with `exit_code`.
    ///
    /// # Arguments
    /// * `job` - Active Win32 [`JobHandle`].
    /// * `exit_code` - Process exit status code.
    fn win32_terminate_job(job: JobHandle, exit_code: u32) {
        let job_ptr = core::ptr::with_exposed_provenance_mut::<core::ffi::c_void>(job.0);
        // SAFETY: `job_ptr` is an active Win32 Job Object owned by `ScopedJobTree`.
        let _ = unsafe { TerminateJobObject(job_ptr, exit_code) };
    }

    /// Closes Win32 `job` handle.
    ///
    /// # Arguments
    /// * `job` - Active Win32 [`JobHandle`].
    fn win32_close_job(job: JobHandle) {
        let job_ptr = core::ptr::with_exposed_provenance_mut::<core::ffi::c_void>(job.0);
        // SAFETY: `job_ptr` is owned exclusively by `ScopedJobTree` and closed at most once.
        let _ = unsafe { CloseHandle(job_ptr) };
    }

    /// Attaches `child` to a new Win32 Job Object so timeouts kill the entire process tree.
    ///
    /// # Arguments
    /// * `child` - Newly spawned Windows [`Child`].
    ///
    /// # Returns
    /// Optional [`ScopedJobTree`] owning the Win32 Job Object.
    pub(super) fn attach_win32_job_tree(child: &Child) -> Option<ScopedJobTree> {
        let api = JobObjectApi {
            create_raw_job: win32_create_raw_job,
            configure_job: win32_configure_job,
            assign_process: win32_assign_process,
            terminate_job: win32_terminate_job,
            close_job: win32_close_job,
        };
        let raw = child.as_raw_handle().expose_provenance();
        ScopedJobTree::attach(api, raw)
    }
}

/// Attaches a spawned [`Child`] to a Win32 Job Object on Windows.
///
/// # Arguments
/// * `child` - Newly spawned child process.
///
/// # Returns
/// Optional [`ScopedJobTree`] bound to `child`.
#[cfg(windows)]
fn attach_host_job_tree(child: &Child) -> Option<ScopedJobTree> {
    win32_job::attach_win32_job_tree(child)
}

/// Attaches a spawned [`Child`] to a host OS job tree when supported (no-op on non-Unix, non-Windows targets).
///
/// # Arguments
/// * `_child` - Newly spawned child process.
///
/// # Returns
/// Always `None`.
#[cfg(not(any(unix, windows)))]
const fn attach_host_job_tree(_child: &Child) -> Option<ScopedJobTree> {
    None
}

/// Strongly typed subprocess invocation specification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CommandSpec {
    /// Path or program name of the executable to invoke.
    pub binary: PathBuf,
    /// Ordered command-line arguments.
    pub args: Vec<OsString>,
    /// Optional isolated working directory.
    pub working_dir: Option<SandboxDirPath>,
    /// Sanitized environment variable map (`env_clear` is enforced before applying this map).
    pub env: BTreeMap<String, String>,
    /// Maximum wall-clock execution time in milliseconds before process termination.
    pub timeout: TimeoutMillis,
}

/// Captured stdout, stderr, exit status, and duration of a completed subprocess.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CommandOutput {
    /// Process exit status code (`0` indicates success).
    pub exit_code: ProcessExitCode,
    /// Raw standard output bytes.
    pub raw_stdout: Vec<u8>,
    /// Raw standard error bytes.
    pub raw_stderr: Vec<u8>,
    /// Elapsed wall-clock execution time in milliseconds.
    pub duration_ms: u64,
}

impl CommandOutput {
    /// Decodes `raw_stdout` as UTF-8 text.
    ///
    /// # Returns
    /// UTF-8 string view of captured stdout.
    ///
    /// # Errors
    /// Returns [`OlangError::Utf8`] if `raw_stdout` contains invalid UTF-8 bytes.
    pub fn stdout_utf8(&self) -> OlangResult<String> {
        String::from_utf8(self.raw_stdout.clone())
            .map_err(|err| OlangError::utf8_owned("process stdout", err))
    }

    /// Decodes `raw_stderr` as UTF-8 text.
    ///
    /// # Returns
    /// UTF-8 string view of captured stderr.
    ///
    /// # Errors
    /// Returns [`OlangError::Utf8`] if `raw_stderr` contains invalid UTF-8 bytes.
    pub fn stderr_utf8(&self) -> OlangResult<String> {
        String::from_utf8(self.raw_stderr.clone())
            .map_err(|err| OlangError::utf8_owned("process stderr", err))
    }
}

/// Abstract subprocess runner enabling deterministic oracle/CLI unit tests.
pub trait ProcessPort: std::fmt::Debug + Send + Sync {
    /// Executes `spec` and captures its exit code, stdout, and stderr.
    ///
    /// # Arguments
    /// * `spec` - Strongly typed [`CommandSpec`] describing the subprocess.
    ///
    /// # Returns
    /// Completed [`CommandOutput`].
    ///
    /// # Errors
    /// Returns [`OlangError::ProcessSpawn`] if spawning fails or [`OlangError::ProcessTimeout`] on timeout.
    fn run_command(&self, spec: &CommandSpec) -> OlangResult<CommandOutput>;
}

/// Production [`ProcessPort`] spawning isolated OS process groups / Win32 Job Objects with timeout enforcement.
#[derive(Clone, Copy, Debug, Default)]
pub struct OSProcessRunner;

/// Reads an optional pipe stream to completion on a background thread.
///
/// # Arguments
/// * `pipe` - Optional piped `ChildStdout` or `ChildStderr` stream.
///
/// # Returns
/// Join handle yielding the collected byte vector.
fn spawn_pipe_reader<R: Read + Send + 'static>(
    pipe: Option<R>,
) -> std::thread::JoinHandle<Vec<u8>> {
    std::thread::spawn(move || {
        pipe.map_or_else(Vec::new, |mut reader| {
            let mut buf = Vec::new();
            let _ = reader.read_to_end(&mut buf);
            buf
        })
    })
}

impl ProcessPort for OSProcessRunner {
    fn run_command(&self, spec: &CommandSpec) -> OlangResult<CommandOutput> {
        let mut cmd = Command::new(&spec.binary);
        cmd.args(&spec.args)
            .env_clear()
            .envs(&spec.env)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        configure_command_isolation(&mut cmd);

        if let Some(dir) = &spec.working_dir {
            cmd.current_dir(dir.as_path());
        }

        let mut child = cmd.spawn().map_err(|err| OlangError::ProcessSpawn {
            binary: spec.binary.clone(),
            args_summary: format!("{:?}", spec.args),
            source: err,
        })?;
        let start = Instant::now();
        let job_guard = attach_host_job_tree(&child);

        let stdout_handle = spawn_pipe_reader(child.stdout.take());
        let stderr_handle = spawn_pipe_reader(child.stderr.take());
        let limit = Duration::from_millis(spec.timeout.millis());

        let status = loop {
            if let Some(exit_status) = child.try_wait().ok().flatten() {
                break exit_status;
            }
            let elapsed = start.elapsed();
            if elapsed >= limit {
                let _ = job_guard.as_ref().map(ScopedJobTree::terminate_tree);
                let _ = child.kill();
                let _ = child.wait();
                let _ = stdout_handle.join();
                let _ = stderr_handle.join();
                let elapsed_ms = u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX);
                return Err(OlangError::ProcessTimeout {
                    binary: spec.binary.clone(),
                    elapsed_ms,
                    limit_ms: spec.timeout.millis(),
                });
            }
            std::thread::sleep(Duration::from_millis(5));
        };

        let raw_stdout = stdout_handle.join().unwrap_or_default();
        let raw_stderr = stderr_handle.join().unwrap_or_default();
        let duration_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
        let code = status.code().unwrap_or(128);

        Ok(CommandOutput {
            exit_code: ProcessExitCode::new(code),
            raw_stdout,
            raw_stderr,
            duration_ms,
        })
    }
}

/// Deterministic queue-based [`ProcessPort`] fake recording every [`CommandSpec`] invocation.
#[derive(Debug, Default)]
pub struct RecordedProcessRunner {
    /// Queued responses returned in FIFO order.
    responses: Mutex<VecDeque<OlangResult<CommandOutput>>>,
    /// Recorded command specifications in call order.
    recorded_calls: Mutex<Vec<CommandSpec>>,
}

impl RecordedProcessRunner {
    /// Creates an empty [`RecordedProcessRunner`].
    ///
    /// # Returns
    /// Empty fake runner.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Enqueues a canned [`OlangResult<CommandOutput>`] for the next [`ProcessPort::run_command`] call.
    ///
    /// # Arguments
    /// * `response` - Simulated subprocess result or error.
    pub fn push_response(&self, response: OlangResult<CommandOutput>) {
        self.responses
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push_back(response);
    }

    /// Returns a snapshot of all [`CommandSpec`] invocations observed so far.
    ///
    /// # Returns
    /// Cloned vector of recorded [`CommandSpec`] values.
    #[must_use]
    pub fn calls(&self) -> Vec<CommandSpec> {
        self.recorded_calls
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

impl ProcessPort for RecordedProcessRunner {
    fn run_command(&self, spec: &CommandSpec) -> OlangResult<CommandOutput> {
        self.recorded_calls
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(spec.clone());

        let popped = self
            .responses
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pop_front();
        popped.unwrap_or_else(|| {
            Err(OlangError::ProcessSpawn {
                binary: spec.binary.clone(),
                args_summary: String::from("<exhausted RecordedProcessRunner queue>"),
                source: std::io::Error::other("no queued response"),
            })
        })
    }
}
