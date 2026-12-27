// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Filesystem port trait, cross-platform `std::fs` implementation, and fault-injecting `InMemoryFs` fake.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use olang_error::{OlangError, OlangResult};

/// Lightweight filesystem `stat` fingerprint `(byte_len, mtime_secs, mtime_nanos)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FileStatMetadata {
    /// File size in bytes.
    pub byte_len: u64,
    /// Last-modification timestamp seconds relative to `UNIX_EPOCH`.
    pub mtime_secs: i64,
    /// Last-modification subsecond nanoseconds (`0..1_000_000_000`).
    pub mtime_nanos: u32,
}

/// Policy governing whether `PermissionDenied` (`ERROR_ACCESS_DENIED`) is retried as a transient Windows scan lock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PermissionDeniedPolicy {
    /// Fail immediately on `PermissionDenied` (POSIX semantics).
    FailImmediately,
    /// Retry `PermissionDenied` with bounded exponential backoff (Windows Defender / AV scan lock semantics).
    RetryAsTransientLock,
}

/// Selects the host-default [`PermissionDeniedPolicy`] (`RetryAsTransientLock` on Windows).
///
/// # Returns
/// [`PermissionDeniedPolicy::RetryAsTransientLock`] on Windows hosts.
#[cfg(windows)]
const fn host_default_permission_denied_policy() -> PermissionDeniedPolicy {
    PermissionDeniedPolicy::RetryAsTransientLock
}

/// Selects the host-default [`PermissionDeniedPolicy`] (`FailImmediately` on non-Windows).
///
/// # Returns
/// [`PermissionDeniedPolicy::FailImmediately`] on non-Windows hosts.
#[cfg(not(windows))]
const fn host_default_permission_denied_policy() -> PermissionDeniedPolicy {
    PermissionDeniedPolicy::FailImmediately
}

/// Bounded exponential-backoff retry configuration for atomic temp-file `rename` operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AtomicRenameRetryPolicy {
    /// Maximum number of retry attempts after an initial transient lock failure (`5` by default).
    pub max_retries: u32,
    /// Initial retry delay in milliseconds (`2` ms by default, doubling per retry).
    pub initial_backoff_ms: u64,
    /// Policy governing whether `PermissionDenied` (`ERROR_ACCESS_DENIED`) is treated as a transient lock.
    pub permission_denied_policy: PermissionDeniedPolicy,
}

impl Default for AtomicRenameRetryPolicy {
    fn default() -> Self {
        Self {
            max_retries: 5,
            initial_backoff_ms: 2,
            permission_denied_policy: host_default_permission_denied_policy(),
        }
    }
}

/// Checks whether `err` represents a transient Windows file-sharing or antivirus scan lock.
///
/// # Arguments
/// * `err` - I/O error returned by `rename`.
/// * `policy` - Active [`AtomicRenameRetryPolicy`].
///
/// # Returns
/// `true` when `err` is `ERROR_SHARING_VIOLATION` (`32`) or `PermissionDenied` under `RetryAsTransientLock`.
#[must_use]
pub fn is_transient_rename_lock_error(
    err: &std::io::Error,
    policy: AtomicRenameRetryPolicy,
) -> bool {
    const WIN32_ERROR_SHARING_VIOLATION: i32 = 32;
    if err.raw_os_error() == Some(WIN32_ERROR_SHARING_VIOLATION) {
        return true;
    }
    policy.permission_denied_policy == PermissionDeniedPolicy::RetryAsTransientLock
        && err.kind() == std::io::ErrorKind::PermissionDenied
}

/// Executes `rename_fn(from, to)` with bounded exponential backoff under `policy`.
///
/// # Arguments
/// * `from` - Temporary source path.
/// * `to` - Final destination path.
/// * `policy` - [`AtomicRenameRetryPolicy`] controlling retry count and backoff.
/// * `rename_fn` - Underlying rename operation (e.g. `std::fs::rename`).
/// * `sleep_fn` - Backoff sleep callback (e.g. `std::thread::sleep`).
///
/// # Returns
/// `Ok(())` once `rename_fn` succeeds within the configured retry budget.
///
/// # Errors
/// Returns the last [`std::io::Error`] if `rename_fn` fails with a non-transient error or exhausts retries.
pub fn rename_with_transient_retry(
    from: &Path,
    to: &Path,
    policy: AtomicRenameRetryPolicy,
    rename_fn: &mut dyn FnMut(&Path, &Path) -> std::io::Result<()>,
    sleep_fn: &mut dyn FnMut(Duration),
) -> std::io::Result<()> {
    let mut attempt: u32 = 0;
    let mut delay_ms = policy.initial_backoff_ms.max(1);
    loop {
        match rename_fn(from, to) {
            Ok(()) => return Ok(()),
            Err(err) => {
                if attempt >= policy.max_retries || !is_transient_rename_lock_error(&err, policy) {
                    return Err(err);
                }
                sleep_fn(Duration::from_millis(delay_ms));
                attempt = attempt.saturating_add(1);
                delay_ms = delay_ms.saturating_mul(2);
            }
        }
    }
}

/// Converts a [`SystemTime`] into signed seconds and subsecond nanoseconds relative to [`UNIX_EPOCH`].
///
/// # Arguments
/// * `modified` - File modification timestamp reported by `std::fs::Metadata::modified`.
///
/// # Returns
/// `(mtime_secs, mtime_nanos)` pair handling both post-1970 and pre-1970 timestamps without casts.
#[must_use]
pub fn system_time_to_epoch_parts(modified: SystemTime) -> (i64, u32) {
    match modified.duration_since(UNIX_EPOCH) {
        Ok(dur) => (
            i64::try_from(dur.as_secs()).unwrap_or(i64::MAX),
            dur.subsec_nanos(),
        ),
        Err(pre_epoch) => {
            let dur = pre_epoch.duration();
            let secs = i64::try_from(dur.as_secs()).unwrap_or(i64::MAX);
            if dur.subsec_nanos() == 0 {
                (secs.saturating_neg(), 0)
            } else {
                (
                    secs.saturating_neg().saturating_sub(1),
                    1_000_000_000_u32.saturating_sub(dur.subsec_nanos()),
                )
            }
        }
    }
}

/// Checks whether a Windows file qualifies as executable by suffix or PE `MZ` header.
///
/// # Arguments
/// * `path` - File path whose extension is inspected case-insensitively.
/// * `header_prefix` - Leading bytes of the file (`0..=2` bytes sufficient).
///
/// # Returns
/// `true` if `path` carries a Windows executable suffix or `header_prefix` begins with `b"MZ"`.
#[must_use]
pub fn is_windows_executable_artifact(path: &Path, header_prefix: &[u8]) -> bool {
    if matches!(header_prefix, [0x4D, 0x5A, ..]) {
        return true;
    }
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| {
            ext.eq_ignore_ascii_case("exe")
                || ext.eq_ignore_ascii_case("cmd")
                || ext.eq_ignore_ascii_case("bat")
                || ext.eq_ignore_ascii_case("com")
        })
}

/// Checks whether `bytes` begins with the 4-byte WebAssembly binary magic header `\0asm` (`[0x00, 0x61, 0x73, 0x6D]`).
///
/// # Arguments
/// * `bytes` - Leading bytes of a candidate `.wasm` binary.
///
/// # Returns
/// `true` if `bytes` has length `>= 4` and starts with `\0asm`.
#[must_use]
pub const fn has_wasm_binary_magic(bytes: &[u8]) -> bool {
    matches!(bytes, [0x00, 0x61, 0x73, 0x6D, ..])
}

/// Returns a non-panicking process identifier nonce for temporary file naming on `WebAssembly`.
///
/// Avoids `std::process::id()`, which panics unconditionally in Rust `std` on `WebAssembly`
/// (`wasm32-wasip1`, `wasm32-wasip2`, `wasm32-unknown-unknown`, and `wasm64-unknown-unknown`).
///
/// # Returns
/// Constant `0` on `WebAssembly`.
#[cfg(target_family = "wasm")]
#[must_use]
pub const fn current_process_nonce() -> u32 {
    0
}

/// Returns the host OS process identifier nonce for temporary file naming.
///
/// # Returns
/// Host OS process ID.
#[cfg(not(target_family = "wasm"))]
#[must_use]
pub fn current_process_nonce() -> u32 {
    std::process::id()
}

/// Marks `path` executable (`0o755`) on Unix hosts.
///
/// # Arguments
/// * `path` - Target file path.
///
/// # Errors
/// Returns [`OlangError::Io`] if metadata lookup or `chmod` fails.
#[cfg(unix)]
fn host_set_executable(path: &Path) -> OlangResult<()> {
    use std::os::unix::fs::PermissionsExt as _;
    let mut perms = std::fs::metadata(path)
        .map_err(|err| OlangError::io(path, err))?
        .permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(path, perms).map_err(|err| OlangError::io(path, err))
}

/// Verifies `path` exists as a regular PE executable artifact on Windows hosts.
///
/// # Arguments
/// * `path` - Target file path.
///
/// # Errors
/// Returns [`OlangError::Io`] if metadata lookup fails.
#[cfg(windows)]
fn host_set_executable(path: &Path) -> OlangResult<()> {
    let _ = std::fs::metadata(path).map_err(|err| OlangError::io(path, err))?;
    Ok(())
}

/// Verifies `path` exists as a regular artifact on non-Unix, non-Windows (e.g. WASI) hosts.
///
/// # Arguments
/// * `path` - Target file path.
///
/// # Errors
/// Returns [`OlangError::Io`] if metadata lookup fails.
#[cfg(not(any(unix, windows)))]
fn host_set_executable(path: &Path) -> OlangResult<()> {
    let _ = std::fs::metadata(path).map_err(|err| OlangError::io(path, err))?;
    Ok(())
}

/// Checks Unix executable permission bits (`0o111`) on `path`.
///
/// # Arguments
/// * `path` - Candidate file path.
///
/// # Returns
/// `true` if `path` exists and has at least one execute bit set.
#[cfg(unix)]
fn host_is_executable(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt as _;
    std::fs::metadata(path)
        .is_ok_and(|meta| meta.is_file() && (meta.permissions().mode() & 0o111) != 0)
}

/// Checks Windows executability via regular-file metadata plus extension or `MZ` PE header magic.
///
/// # Arguments
/// * `path` - Candidate file path.
///
/// # Returns
/// `true` if `path` is an existing regular file with a Windows executable extension or `MZ` header.
#[cfg(windows)]
fn host_is_executable(path: &Path) -> bool {
    use std::io::Read as _;
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    let mut magic = [0_u8; 2];
    let n = std::fs::File::open(path)
        .and_then(|f| f.take(2).read(&mut magic))
        .unwrap_or(0);
    let prefix = magic.get(..n).unwrap_or(&[]);
    is_windows_executable_artifact(path, prefix)
}

/// Checks WebAssembly executability on non-Unix, non-Windows (e.g. WASI) hosts via `\0asm` binary magic.
///
/// # Arguments
/// * `path` - Candidate file path.
///
/// # Returns
/// `true` if `path` is an existing regular file starting with `\0asm`.
#[cfg(not(any(unix, windows)))]
fn host_is_executable(path: &Path) -> bool {
    use std::io::Read as _;
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    let mut magic = [0_u8; 4];
    let n = std::fs::File::open(path)
        .and_then(|f| f.take(4).read(&mut magic))
        .unwrap_or(0);
    let prefix = magic.get(..n).unwrap_or(&[]);
    has_wasm_binary_magic(prefix)
}

/// RAII guard holding an exclusive OS advisory file lock (or a virtual no-op lock on in-memory doubles).
pub struct FsExclusiveLockGuard {
    /// Locked OS file handle whose advisory lock is released automatically when closed on drop.
    _file: Option<std::fs::File>,
}

impl FsExclusiveLockGuard {
    /// Returns a no-op lock guard for virtual in-memory [`FsPort`] implementations.
    ///
    /// # Returns
    /// Virtual no-op [`FsExclusiveLockGuard`].
    #[must_use]
    pub const fn noop() -> Self {
        Self { _file: None }
    }
}

/// Abstract filesystem interface enabling deterministic I/O fault injection in tests.
pub trait FsPort: std::fmt::Debug + Send + Sync {
    /// Reads an entire UTF-8 text file into memory.
    ///
    /// # Arguments
    /// * `path` - Target file path to read.
    ///
    /// # Returns
    /// Decoded UTF-8 file contents.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] or [`OlangError::Utf8`] if reading or UTF-8 decoding fails.
    fn read_to_string(&self, path: &Path) -> OlangResult<String>;

    /// Reads raw bytes from `path`.
    ///
    /// # Arguments
    /// * `path` - Target file path to read.
    ///
    /// # Returns
    /// Owned byte vector.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] if the file cannot be read.
    fn read_bytes(&self, path: &Path) -> OlangResult<Vec<u8>>;

    /// Writes `bytes` atomically/truncating to `path`.
    ///
    /// # Arguments
    /// * `path` - Destination file path.
    /// * `bytes` - Raw byte slice to write.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] if writing fails.
    fn write_bytes(&self, path: &Path, bytes: &[u8]) -> OlangResult<()>;

    /// Removes a single regular file at `path`.
    ///
    /// # Arguments
    /// * `path` - File path to remove.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] if `path` does not exist or cannot be removed.
    fn remove_file(&self, path: &Path) -> OlangResult<()>;

    /// Recursively creates `dir` and all missing parent directories.
    ///
    /// # Arguments
    /// * `dir` - Directory path to create.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] if directory creation fails.
    fn create_dir_all(&self, dir: &Path) -> OlangResult<()>;

    /// Recursively removes `dir` and all of its contents.
    ///
    /// # Arguments
    /// * `dir` - Directory path to delete.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] if removal fails.
    fn remove_dir_all(&self, dir: &Path) -> OlangResult<()>;

    /// Recursively lists all regular file paths beneath `root` in lexicographic order.
    ///
    /// # Arguments
    /// * `root` - Root directory to traverse.
    ///
    /// # Returns
    /// Sorted list of discovered file paths.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] if `root` or any subdirectory cannot be read.
    fn list_files_recursive(&self, root: &Path) -> OlangResult<Vec<PathBuf>>;

    /// Checks whether `path` exists as a file or directory.
    ///
    /// # Arguments
    /// * `path` - Candidate filesystem path.
    ///
    /// # Returns
    /// `true` if `path` exists.
    fn exists(&self, path: &Path) -> bool;

    /// Marks `path` executable (`0o755` on Unix; verified writable file on Windows).
    ///
    /// # Arguments
    /// * `path` - File path to make executable.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] if metadata lookup or permission update fails.
    fn set_executable(&self, path: &Path) -> OlangResult<()>;

    /// Checks whether `path` is executable (`0o111` on Unix; `.exe`/`.cmd`/`.bat`/`.com` or `MZ` PE on Windows).
    ///
    /// # Arguments
    /// * `path` - File path to inspect.
    ///
    /// # Returns
    /// `true` if `path` exists and is executable on the host platform.
    fn is_executable(&self, path: &Path) -> bool;

    /// Queries `(byte_len, mtime_secs, mtime_nanos)` metadata for `path` without reading file contents.
    ///
    /// # Arguments
    /// * `path` - Regular file path to `stat`.
    ///
    /// # Returns
    /// [`FileStatMetadata`] snapshot.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] if `path` does not exist or `stat` fails.
    fn file_stat(&self, path: &Path) -> OlangResult<FileStatMetadata>;

    /// Acquires an exclusive advisory lock on `lock_path` until the returned guard is dropped.
    ///
    /// Coordinates concurrent `olang` processes sharing a cold `stdlib` cache directory (`flock` on
    /// Unix, `LockFileEx` on Windows). Virtual in-memory filesystems return [`FsExclusiveLockGuard::noop`] by default.
    ///
    /// # Arguments
    /// * `lock_path` - Path of the lock file to create/open and lock exclusively.
    ///
    /// # Returns
    /// Strongly typed [`FsExclusiveLockGuard`] releasing the OS lock on drop.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] if `lock_path` cannot be opened or created.
    fn lock_exclusive(&self, lock_path: &Path) -> OlangResult<FsExclusiveLockGuard> {
        let _ = lock_path;
        Ok(FsExclusiveLockGuard::noop())
    }
}

/// Reports whether a child directory should be pruned during [`StdFs::list_files_recursive`] walks.
///
/// Skips VCS metadata (`.git`), Cargo build trees (`target`, `llvm-cov-target`), local opam switches
/// (`_opam`), and Python tool caches (`.ruff_cache`, `__pycache__`, `.pytest_cache`, `.mypy_cache`).
///
/// # Arguments
/// * `dir` - Candidate child directory path.
///
/// # Returns
/// `true` if `dir`'s final path component matches a pruned ephemeral directory name.
#[must_use]
pub fn is_pruned_walk_dir(dir: &Path) -> bool {
    let Some(os_name) = dir.file_name() else {
        return false;
    };
    matches!(
        os_name.to_string_lossy().as_ref(),
        ".git"
            | "_opam"
            | "target"
            | "llvm-cov-target"
            | ".ruff_cache"
            | "__pycache__"
            | ".pytest_cache"
            | ".mypy_cache"
    )
}

/// Production [`FsPort`] backed by `std::fs`.
#[derive(Clone, Copy, Debug, Default)]
pub struct StdFs;

impl FsPort for StdFs {
    fn read_to_string(&self, path: &Path) -> OlangResult<String> {
        let raw = self.read_bytes(path)?;
        String::from_utf8(raw)
            .map_err(|err| OlangError::utf8_owned(path.display().to_string(), err))
    }

    fn read_bytes(&self, path: &Path) -> OlangResult<Vec<u8>> {
        std::fs::read(path).map_err(|err| OlangError::io(path, err))
    }

    fn write_bytes(&self, path: &Path, bytes: &[u8]) -> OlangResult<()> {
        static NEXT_TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let seq = NEXT_TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let fname = path.file_name().and_then(|n| n.to_str()).unwrap_or("out");
        let tmp_path =
            path.with_file_name(format!(".{fname}.tmp.{}.{seq}", current_process_nonce()));
        std::fs::write(&tmp_path, bytes).map_err(|err| OlangError::io(path, err))?;
        let rename_res = rename_with_transient_retry(
            &tmp_path,
            path,
            AtomicRenameRetryPolicy::default(),
            &mut |src, dst| std::fs::rename(src, dst),
            &mut std::thread::sleep,
        );
        if let Err(err) = rename_res {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(OlangError::io(path, err));
        }
        Ok(())
    }

    fn remove_file(&self, path: &Path) -> OlangResult<()> {
        std::fs::remove_file(path).map_err(|err| OlangError::io(path, err))
    }

    fn create_dir_all(&self, dir: &Path) -> OlangResult<()> {
        std::fs::create_dir_all(dir).map_err(|err| OlangError::io(dir, err))
    }

    fn remove_dir_all(&self, dir: &Path) -> OlangResult<()> {
        std::fs::remove_dir_all(dir).map_err(|err| OlangError::io(dir, err))
    }

    fn list_files_recursive(&self, root: &Path) -> OlangResult<Vec<PathBuf>> {
        let mut pending_dirs = vec![root.to_path_buf()];
        let mut files = Vec::new();
        while let Some(dir) = pending_dirs.pop() {
            let entries: Vec<PathBuf> = std::fs::read_dir(&dir)
                .and_then(|rd| rd.map(|res| res.map(|entry| entry.path())).collect())
                .map_err(|err| OlangError::io(&dir, err))?;
            for entry in entries {
                if entry.is_dir() {
                    if !is_pruned_walk_dir(&entry) {
                        pending_dirs.push(entry);
                    }
                } else {
                    files.push(entry);
                }
            }
        }
        files.sort();
        Ok(files)
    }

    fn exists(&self, path: &Path) -> bool {
        path.exists()
    }

    fn set_executable(&self, path: &Path) -> OlangResult<()> {
        host_set_executable(path)
    }

    fn is_executable(&self, path: &Path) -> bool {
        host_is_executable(path)
    }

    fn file_stat(&self, path: &Path) -> OlangResult<FileStatMetadata> {
        let meta = std::fs::metadata(path).map_err(|err| OlangError::io(path, err))?;
        let modified = meta.modified().unwrap_or(UNIX_EPOCH);
        let (mtime_secs, mtime_nanos) = system_time_to_epoch_parts(modified);
        Ok(FileStatMetadata {
            byte_len: meta.len(),
            mtime_secs,
            mtime_nanos,
        })
    }

    fn lock_exclusive(&self, lock_path: &Path) -> OlangResult<FsExclusiveLockGuard> {
        let file = std::fs::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(lock_path)
            .map_err(|err| OlangError::io(lock_path, err))?;
        let _ = file.lock();
        Ok(FsExclusiveLockGuard { _file: Some(file) })
    }
}

/// Mutable internal state for [`InMemoryFs`].
#[derive(Debug, Default)]
struct InMemoryFsState {
    /// Stored file byte contents keyed by path.
    files: BTreeMap<PathBuf, Vec<u8>>,
    /// Virtual `(mtime_secs, mtime_nanos)` timestamps keyed by path.
    mtimes: BTreeMap<PathBuf, (i64, u32)>,
    /// Monotonic virtual timestamp counter incremented on each [`InMemoryFs::write_bytes`].
    next_mtime_tick: i64,
    /// Created directory paths.
    dirs: BTreeSet<PathBuf>,
    /// Paths marked executable.
    executables: BTreeSet<PathBuf>,
    /// Paths configured to fail all I/O operations with a simulated OS error.
    failing_paths: BTreeSet<PathBuf>,
}

/// Deterministic in-memory [`FsPort`] fake supporting path-specific I/O fault injection.
#[derive(Debug, Default)]
pub struct InMemoryFs {
    /// Interior-mutable virtual filesystem state.
    state: Mutex<InMemoryFsState>,
}

impl InMemoryFs {
    /// Creates an empty [`InMemoryFs`].
    ///
    /// # Returns
    /// Empty virtual filesystem instance.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Configures `path` to fail any subsequent [`FsPort`] read/write/dir/chmod call.
    ///
    /// # Arguments
    /// * `path` - Virtual path that should trigger [`OlangError::Io`].
    pub fn inject_io_failure(&self, path: impl Into<PathBuf>) {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .failing_paths
            .insert(path.into());
    }

    /// Overrides the virtual `(mtime_secs, mtime_nanos)` timestamp for `path` in deterministic cache tests.
    ///
    /// # Arguments
    /// * `path` - Target virtual file path.
    /// * `mtime_secs` - Simulated modification seconds.
    /// * `mtime_nanos` - Simulated modification subsecond nanoseconds.
    pub fn set_virtual_mtime(&self, path: impl Into<PathBuf>, mtime_secs: i64, mtime_nanos: u32) {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .mtimes
            .insert(path.into(), (mtime_secs, mtime_nanos));
    }

    /// Acquires the mutex guard and checks whether `path` has an injected I/O fault.
    ///
    /// # Arguments
    /// * `path` - Target path being accessed.
    ///
    /// # Returns
    /// Mutex guard over [`InMemoryFsState`].
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] if `path` was registered via [`Self::inject_io_failure`].
    fn lock_checked(&self, path: &Path) -> OlangResult<std::sync::MutexGuard<'_, InMemoryFsState>> {
        let guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.failing_paths.contains(path) {
            return Err(OlangError::io(
                path,
                std::io::Error::other("injected InMemoryFs fault"),
            ));
        }
        Ok(guard)
    }
}

impl FsPort for InMemoryFs {
    fn read_to_string(&self, path: &Path) -> OlangResult<String> {
        let raw = self.read_bytes(path)?;
        String::from_utf8(raw)
            .map_err(|err| OlangError::utf8_owned(path.display().to_string(), err))
    }

    fn read_bytes(&self, path: &Path) -> OlangResult<Vec<u8>> {
        let found = self.lock_checked(path)?.files.get(path).cloned();
        found.ok_or_else(|| {
            OlangError::io(
                path,
                std::io::Error::new(std::io::ErrorKind::NotFound, "virtual file not found"),
            )
        })
    }

    fn write_bytes(&self, path: &Path, bytes: &[u8]) -> OlangResult<()> {
        let mut guard = self.lock_checked(path)?;
        if let Some(parent) = path.parent() {
            guard.dirs.insert(parent.to_path_buf());
        }
        guard.next_mtime_tick = guard.next_mtime_tick.saturating_add(1);
        let tick = guard.next_mtime_tick;
        guard.files.insert(path.to_path_buf(), bytes.to_vec());
        guard.mtimes.insert(
            path.to_path_buf(),
            (1_700_000_000_i64.saturating_add(tick), 0),
        );
        drop(guard);
        Ok(())
    }

    fn remove_file(&self, path: &Path) -> OlangResult<()> {
        let mut guard = self.lock_checked(path)?;
        if guard.files.remove(path).is_none() {
            return Err(OlangError::io(
                path,
                std::io::Error::new(std::io::ErrorKind::NotFound, "cannot remove missing file"),
            ));
        }
        let _ = guard.mtimes.remove(path);
        let _ = guard.executables.remove(path);
        drop(guard);
        Ok(())
    }

    fn create_dir_all(&self, dir: &Path) -> OlangResult<()> {
        self.lock_checked(dir)?.dirs.insert(dir.to_path_buf());
        Ok(())
    }

    fn remove_dir_all(&self, dir: &Path) -> OlangResult<()> {
        let mut guard = self.lock_checked(dir)?;
        guard.dirs.retain(|d| !d.starts_with(dir));
        guard.files.retain(|f, _| !f.starts_with(dir));
        guard.mtimes.retain(|f, _| !f.starts_with(dir));
        guard.executables.retain(|e| !e.starts_with(dir));
        drop(guard);
        Ok(())
    }

    fn list_files_recursive(&self, root: &Path) -> OlangResult<Vec<PathBuf>> {
        let matching: Vec<PathBuf> = self
            .lock_checked(root)?
            .files
            .keys()
            .filter(|path| path.starts_with(root))
            .cloned()
            .collect();
        Ok(matching)
    }

    fn exists(&self, path: &Path) -> bool {
        let guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.files.contains_key(path) || guard.dirs.contains(path)
    }

    fn set_executable(&self, path: &Path) -> OlangResult<()> {
        let mut guard = self.lock_checked(path)?;
        if !guard.files.contains_key(path) {
            return Err(OlangError::io(
                path,
                std::io::Error::new(std::io::ErrorKind::NotFound, "cannot chmod missing file"),
            ));
        }
        guard.executables.insert(path.to_path_buf());
        drop(guard);
        Ok(())
    }

    fn is_executable(&self, path: &Path) -> bool {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .executables
            .contains(path)
    }

    fn file_stat(&self, path: &Path) -> OlangResult<FileStatMetadata> {
        let guard = self.lock_checked(path)?;
        let Some(bytes) = guard.files.get(path) else {
            return Err(OlangError::io(
                path,
                std::io::Error::new(std::io::ErrorKind::NotFound, "cannot stat missing file"),
            ));
        };
        let byte_len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
        let (mtime_secs, mtime_nanos) = guard.mtimes.get(path).copied().unwrap_or((0, 0));
        drop(guard);
        Ok(FileStatMetadata {
            byte_len,
            mtime_secs,
            mtime_nanos,
        })
    }
}
