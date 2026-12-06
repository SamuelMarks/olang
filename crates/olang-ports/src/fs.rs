// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Filesystem port trait, OS `std::fs` implementation, and fault-injecting `InMemoryFs` fake.

use std::collections::{BTreeMap, BTreeSet};
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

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

    /// Marks `path` as owner/group/world executable (`0o755`) and verifies executable permission.
    ///
    /// # Arguments
    /// * `path` - File path to make executable.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] if metadata lookup or permission update fails.
    fn set_executable(&self, path: &Path) -> OlangResult<()>;

    /// Checks whether `path` currently has at least one executable permission bit (`0o111`) set.
    ///
    /// # Arguments
    /// * `path` - File path to inspect.
    ///
    /// # Returns
    /// `true` if `path` exists and has an executable bit set.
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
        let tmp_path = path.with_file_name(format!(".{fname}.tmp.{}.{seq}", std::process::id()));
        std::fs::write(&tmp_path, bytes).map_err(|err| OlangError::io(path, err))?;
        if let Err(err) = std::fs::rename(&tmp_path, path) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(OlangError::io(path, err));
        }
        Ok(())
    }

    fn create_dir_all(&self, dir: &Path) -> OlangResult<()> {
        std::fs::create_dir_all(dir).map_err(|err| OlangError::io(dir, err))
    }

    fn remove_dir_all(&self, dir: &Path) -> OlangResult<()> {
        std::fs::remove_dir_all(dir).map_err(|err| OlangError::io(dir, err))
    }

    fn list_files_recursive(&self, root: &Path) -> OlangResult<Vec<PathBuf>> {
        let mut entries: Vec<PathBuf> = std::fs::read_dir(root)
            .and_then(|rd| rd.map(|res| res.map(|entry| entry.path())).collect())
            .map_err(|err| OlangError::io(root, err))?;
        entries.sort();
        let mut files = Vec::new();
        for entry in entries {
            if entry.is_dir() {
                files.extend(self.list_files_recursive(&entry)?);
            } else {
                files.push(entry);
            }
        }
        Ok(files)
    }

    fn exists(&self, path: &Path) -> bool {
        path.exists()
    }

    fn set_executable(&self, path: &Path) -> OlangResult<()> {
        let mut perms = std::fs::metadata(path)
            .map_err(|err| OlangError::io(path, err))?
            .permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(path, perms).map_err(|err| OlangError::io(path, err))
    }

    fn is_executable(&self, path: &Path) -> bool {
        std::fs::metadata(path).is_ok_and(|meta| (meta.permissions().mode() & 0o111) != 0)
    }

    fn file_stat(&self, path: &Path) -> OlangResult<FileStatMetadata> {
        let meta = std::fs::metadata(path).map_err(|err| OlangError::io(path, err))?;
        Ok(FileStatMetadata {
            byte_len: meta.len(),
            mtime_secs: meta.mtime(),
            mtime_nanos: u32::try_from(meta.mtime_nsec()).unwrap_or(0),
        })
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
