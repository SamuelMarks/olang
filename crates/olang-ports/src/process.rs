// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Subprocess execution port, timeout-enforcing `OSProcessRunner`, and `RecordedProcessRunner`.

use std::collections::{BTreeMap, VecDeque};
use std::ffi::OsString;
use std::io::Read;
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use olang_error::{OlangError, OlangResult};
use olang_types::{
    modes::{ProcessExitCode, TimeoutMillis},
    paths::SandboxDirPath,
};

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

/// Production [`ProcessPort`] spawning isolated OS process groups with timeout enforcement.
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
            .stderr(Stdio::piped())
            .process_group(0);

        if let Some(dir) = &spec.working_dir {
            cmd.current_dir(dir.as_path());
        }

        let start = Instant::now();
        let mut child = cmd.spawn().map_err(|err| OlangError::ProcessSpawn {
            binary: spec.binary.clone(),
            args_summary: format!("{:?}", spec.args),
            source: err,
        })?;

        let stdout_handle = spawn_pipe_reader(child.stdout.take());
        let stderr_handle = spawn_pipe_reader(child.stderr.take());
        let limit = Duration::from_millis(spec.timeout.millis());

        let status = loop {
            if let Some(exit_status) = child.try_wait().ok().flatten() {
                break exit_status;
            }
            let elapsed = start.elapsed();
            if elapsed >= limit {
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
