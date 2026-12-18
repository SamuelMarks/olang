// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Shared-memory `mmap` port for `<pid>.events` ring buffers and `Unix.map_file` regions.
//!
//! Provides `SharedMmapPort`, file-synchronized `PosixMmapAdapter` and
//! `Win32FileMappingAdapter` host adapters with injectable kernel hook tables, and
//! `InMemorySharedMmapDouble` for deterministic leak-free `unmap` verification.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use olang_error::{OlangError, OlangResult};

use crate::fs::FsPort;

/// Unique handle identifying an active shared-memory mapping managed by a [`SharedMmapPort`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MmapRegionId(u64);

impl MmapRegionId {
    /// Wraps a non-zero numeric mapping identifier.
    ///
    /// # Arguments
    /// * `id` - 64-bit mapping identifier.
    ///
    /// # Returns
    /// [`MmapRegionId`] handle.
    #[must_use]
    pub const fn new(id: u64) -> Self {
        Self(id)
    }

    /// Returns the underlying 64-bit mapping identifier.
    ///
    /// # Returns
    /// Numeric `u64` region ID.
    #[must_use]
    pub const fn raw(self) -> u64 {
        self.0
    }
}

/// Memory-mapping protection and sharing policy replacing raw boolean `shared` / `writable` flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MmapAccessMode {
    /// Read-only shared mapping (`PROT_READ` / `FILE_MAP_READ`), used by `olly` ring consumers.
    ReadOnly,
    /// Read-write shared mapping (`MAP_SHARED` / `FILE_MAP_ALL_ACCESS`), used by `<pid>.events` producers and `Unix.map_file ~shared:true`.
    ReadWriteShared,
    /// Read-write copy-on-write private mapping (`MAP_PRIVATE` / `FILE_MAP_COPY`), used by `Unix.map_file ~shared:false`.
    ReadWritePrivate,
}

impl MmapAccessMode {
    /// Reports whether writes through this mapping are permitted.
    ///
    /// # Returns
    /// `true` for [`Self::ReadWriteShared`] and [`Self::ReadWritePrivate`], or `false` for [`Self::ReadOnly`].
    #[must_use]
    pub const fn allows_write(self) -> bool {
        match self {
            Self::ReadOnly => false,
            Self::ReadWriteShared | Self::ReadWritePrivate => true,
        }
    }

    /// Reports whether mutations flush back to the underlying shared file or shared buffer.
    ///
    /// # Returns
    /// `true` iff `self` is [`Self::ReadWriteShared`].
    #[must_use]
    pub const fn persists_to_backing(self) -> bool {
        match self {
            Self::ReadWriteShared => true,
            Self::ReadOnly | Self::ReadWritePrivate => false,
        }
    }
}

/// Metadata describing an attached or newly created shared-memory mapping.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SharedMmapInfo {
    /// Assigned region handle.
    pub region_id: MmapRegionId,
    /// Backing filesystem or virtual path.
    pub path: PathBuf,
    /// Mapped length in bytes (`>= 1`).
    pub byte_len: usize,
    /// Active protection and sharing mode.
    pub access: MmapAccessMode,
}

/// Hexagonal port abstracting OS shared-memory file mappings (`mmap`/`munmap` and Win32 file mappings).
pub trait SharedMmapPort: Send + Sync {
    /// Creates (or truncates/extends) `path` to `byte_len` bytes and maps it into memory.
    ///
    /// # Arguments
    /// * `path` - Target backing file path (e.g. `<dir>/<pid>.events`).
    /// * `byte_len` - Positive mapping size in bytes (`>= 1`).
    /// * `access` - [`MmapAccessMode`] protection and sharing policy.
    ///
    /// # Returns
    /// [`SharedMmapInfo`] describing the newly mapped region.
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `byte_len == 0` or [`OlangError::Io`] on OS failure.
    fn create_and_map(
        &self,
        path: &Path,
        byte_len: usize,
        access: MmapAccessMode,
    ) -> OlangResult<SharedMmapInfo>;

    /// Attaches to an existing shared-memory file at `path` (e.g. cross-process `Runtime_events.create_cursor`).
    ///
    /// # Arguments
    /// * `path` - Existing backing file path.
    /// * `access` - [`MmapAccessMode`] protection and sharing policy.
    ///
    /// # Returns
    /// [`SharedMmapInfo`] describing the attached region.
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if the file is empty or [`OlangError::Io`] if missing.
    fn attach_existing(&self, path: &Path, access: MmapAccessMode) -> OlangResult<SharedMmapInfo>;

    /// Resizes an active mapping and its backing store to `new_byte_len` bytes (`>= 1`).
    ///
    /// # Arguments
    /// * `region` - Active [`MmapRegionId`].
    /// * `new_byte_len` - New positive mapping length in bytes.
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] on `0` length / read-only mapping or [`OlangError::RuntimeFault`] if `region` is unmapped.
    fn resize_mapping(&self, region: MmapRegionId, new_byte_len: usize) -> OlangResult<()>;

    /// Reads `len` bytes starting at `offset` from `region`.
    ///
    /// # Arguments
    /// * `region` - Active [`MmapRegionId`].
    /// * `offset` - Zero-based byte offset inside the mapped region.
    /// * `len` - Number of bytes to copy out.
    ///
    /// # Returns
    /// Owned `Vec<u8>` slice of length `len`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `region` is unmapped or `offset + len` exceeds bounds.
    fn read_slice(&self, region: MmapRegionId, offset: usize, len: usize) -> OlangResult<Vec<u8>>;

    /// Writes `data` at `offset` inside `region`, persisting to shared backing when [`MmapAccessMode::ReadWriteShared`].
    ///
    /// # Arguments
    /// * `region` - Active [`MmapRegionId`].
    /// * `offset` - Zero-based destination byte offset.
    /// * `data` - Byte payload to write.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `region` is unmapped, read-only, or out of bounds.
    fn write_slice(&self, region: MmapRegionId, offset: usize, data: &[u8]) -> OlangResult<()>;

    /// Flushes dirty shared pages back to the backing file (`msync` / `FlushViewOfFile`).
    ///
    /// # Arguments
    /// * `region` - Active [`MmapRegionId`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `region` is unknown or [`OlangError::Io`] on flush failure.
    fn flush_mapping(&self, region: MmapRegionId) -> OlangResult<()>;

    /// Unmaps `region` (`munmap` / `UnmapViewOfFile`), reclaiming its virtual address space immediately.
    ///
    /// # Arguments
    /// * `region` - Active [`MmapRegionId`] to release.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `region` was never mapped or was already unmapped.
    fn unmap(&self, region: MmapRegionId) -> OlangResult<()>;

    /// Returns the count of currently active (not yet unmapped) regions for leak auditing.
    ///
    /// # Returns
    /// Number of active mapped regions.
    fn active_region_count(&self) -> usize;
}

/// Injectable low-level OS mapping lifecycle hooks keeping [`PosixMmapAdapter`] and [`Win32FileMappingAdapter`] 100% testable on every host.
#[derive(Clone, Copy, Debug)]
pub struct OsMmapKernelHooks {
    /// Invoked on map/attach `(byte_len, access)`, returning `true` if the kernel mapping succeeded.
    pub on_map: fn(byte_len: usize, access: MmapAccessMode) -> bool,
    /// Invoked on `msync` / `FlushViewOfFile`, returning `true` on success.
    pub on_flush: fn(byte_len: usize) -> bool,
    /// Invoked on `munmap` / `UnmapViewOfFile`, returning `true` on success.
    pub on_unmap: fn(byte_len: usize) -> bool,
}

impl Default for OsMmapKernelHooks {
    /// Returns succeeding default kernel lifecycle hooks.
    ///
    /// # Returns
    /// Default [`OsMmapKernelHooks`].
    fn default() -> Self {
        Self {
            on_map: |len, _access| len > 0,
            on_flush: |_len| true,
            on_unmap: |_len| true,
        }
    }
}

/// Internal per-region state shared by file-backed adapters and the in-memory double.
#[derive(Clone, Debug)]
struct RegionEntry {
    /// Backing path of the mapping.
    path: PathBuf,
    /// Access policy.
    access: MmapAccessMode,
    /// Private or cached byte view of the mapped pages.
    buffer: Vec<u8>,
}

/// Internal state table tracking active regions and monotonic IDs.
#[derive(Debug, Default)]
struct RegionTable {
    /// Next non-zero region identifier counter.
    next_id: u64,
    /// Active mapped regions keyed by [`MmapRegionId`].
    regions: BTreeMap<MmapRegionId, RegionEntry>,
    /// Shared backing files for [`InMemorySharedMmapDouble`] keyed by normalized path.
    shared_files: BTreeMap<PathBuf, Vec<u8>>,
    /// Paths configured to fail with simulated I/O errors in [`InMemorySharedMmapDouble`].
    injected_io_failures: Vec<PathBuf>,
}

impl RegionTable {
    /// Allocates a fresh non-zero [`MmapRegionId`].
    ///
    /// # Returns
    /// Monotonically increasing [`MmapRegionId`].
    const fn alloc_id(&mut self) -> MmapRegionId {
        self.next_id = self.next_id.saturating_add(1);
        MmapRegionId::new(self.next_id)
    }
}

/// Validates that `byte_len >= 1`, returning [`OlangError::InvalidDomainValue`] if `0`.
///
/// # Arguments
/// * `byte_len` - Candidate mapping size in bytes.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] when `byte_len == 0`.
fn validate_non_zero_map_len(byte_len: usize) -> OlangResult<()> {
    if byte_len == 0 {
        return Err(OlangError::InvalidDomainValue {
            type_name: "SharedMmapInfo",
            rejected_value: String::from("0"),
            constraint: "memory-mapped region byte_len must be >= 1",
        });
    }
    Ok(())
}

/// Copies `[offset..offset+len]` out of `buf`, returning [`OlangError::RuntimeFault`] if out of bounds.
///
/// # Arguments
/// * `buf` - Source mapped buffer.
/// * `offset` - Starting byte offset.
/// * `len` - Requested slice byte length.
///
/// # Returns
/// Copied `Vec<u8>` slice.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on arithmetic overflow or out-of-bounds range.
fn checked_read_window(buf: &[u8], offset: usize, len: usize) -> OlangResult<Vec<u8>> {
    let end = offset
        .checked_add(len)
        .ok_or_else(|| OlangError::RuntimeFault {
            subsystem: "mmap",
            reason: format!("mmap read overflow at offset {offset} + len {len}"),
        })?;
    let slice = buf
        .get(offset..end)
        .ok_or_else(|| OlangError::RuntimeFault {
            subsystem: "mmap",
            reason: format!(
                "mmap read {offset}..{end} exceeds mapped length {}",
                buf.len()
            ),
        })?;
    Ok(slice.to_vec())
}

/// Copies `data` into `buf[offset..offset+data.len()]`, checking write permission and bounds.
///
/// # Arguments
/// * `buf` - Mutable mapped buffer.
/// * `access` - Active [`MmapAccessMode`].
/// * `offset` - Destination byte offset.
/// * `data` - Bytes to store.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `!access.allows_write()` or `offset + data.len() > buf.len()`.
fn checked_write_window(
    buf: &mut [u8],
    access: MmapAccessMode,
    offset: usize,
    data: &[u8],
) -> OlangResult<()> {
    if !access.allows_write() {
        return Err(OlangError::RuntimeFault {
            subsystem: "mmap",
            reason: String::from("cannot write to ReadOnly memory mapping"),
        });
    }
    let end = offset
        .checked_add(data.len())
        .ok_or_else(|| OlangError::RuntimeFault {
            subsystem: "mmap",
            reason: format!("mmap write overflow at offset {offset}"),
        })?;
    let total_len = buf.len();
    let dst = buf
        .get_mut(offset..end)
        .ok_or_else(|| OlangError::RuntimeFault {
            subsystem: "mmap",
            reason: format!("mmap write {offset}..{end} exceeds mapped length {total_len}"),
        })?;
    dst.copy_from_slice(data);
    Ok(())
}

/// File-backed POSIX `mmap` / `msync` / `munmap` adapter synchronizing shared mappings via [`FsPort`].
pub struct PosixMmapAdapter<'a> {
    /// Underlying filesystem port used to persist and reload shared ring files across cursors.
    fs: &'a dyn FsPort,
    /// Injectable kernel mapping hooks (`mmap`, `msync`, `munmap`).
    hooks: OsMmapKernelHooks,
    /// Mutex-protected active region registry.
    state: Mutex<RegionTable>,
}

impl std::fmt::Debug for PosixMmapAdapter<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PosixMmapAdapter")
            .field("hooks", &self.hooks)
            .finish_non_exhaustive()
    }
}

impl<'a> PosixMmapAdapter<'a> {
    /// Constructs a [`PosixMmapAdapter`] backed by `fs` with default kernel hooks.
    ///
    /// # Arguments
    /// * `fs` - [`FsPort`] implementation backing shared files.
    ///
    /// # Returns
    /// Configured [`PosixMmapAdapter`].
    #[must_use]
    pub fn new(fs: &'a dyn FsPort) -> Self {
        Self::with_hooks(fs, OsMmapKernelHooks::default())
    }

    /// Constructs a [`PosixMmapAdapter`] with explicit [`OsMmapKernelHooks`] for kernel-error testing.
    ///
    /// # Arguments
    /// * `fs` - [`FsPort`] implementation backing shared files.
    /// * `hooks` - Injectable [`OsMmapKernelHooks`].
    ///
    /// # Returns
    /// Configured [`PosixMmapAdapter`].
    #[must_use]
    pub fn with_hooks(fs: &'a dyn FsPort, hooks: OsMmapKernelHooks) -> Self {
        Self {
            fs,
            hooks,
            state: Mutex::new(RegionTable::default()),
        }
    }
}

impl SharedMmapPort for PosixMmapAdapter<'_> {
    fn create_and_map(
        &self,
        path: &Path,
        byte_len: usize,
        access: MmapAccessMode,
    ) -> OlangResult<SharedMmapInfo> {
        fs_backed_create_and_map(self.fs, self.hooks, &self.state, path, byte_len, access)
    }

    fn attach_existing(&self, path: &Path, access: MmapAccessMode) -> OlangResult<SharedMmapInfo> {
        fs_backed_attach(self.fs, self.hooks, &self.state, path, access)
    }

    fn resize_mapping(&self, region: MmapRegionId, new_byte_len: usize) -> OlangResult<()> {
        fs_backed_resize(self.fs, &self.state, region, new_byte_len)
    }

    fn read_slice(&self, region: MmapRegionId, offset: usize, len: usize) -> OlangResult<Vec<u8>> {
        fs_backed_read(self.fs, &self.state, region, offset, len)
    }

    fn write_slice(&self, region: MmapRegionId, offset: usize, data: &[u8]) -> OlangResult<()> {
        fs_backed_write(self.fs, &self.state, region, offset, data)
    }

    fn flush_mapping(&self, region: MmapRegionId) -> OlangResult<()> {
        fs_backed_flush(self.fs, self.hooks, &self.state, region)
    }

    fn unmap(&self, region: MmapRegionId) -> OlangResult<()> {
        fs_backed_unmap(self.hooks, &self.state, region)
    }

    fn active_region_count(&self) -> usize {
        lock_regions(&self.state).regions.len()
    }
}

/// File-backed Win32 `CreateFileMappingW` / `MapViewOfFile` / `UnmapViewOfFile` adapter.
///
/// Unconditionally compiled on all host platforms behind [`FsPort`] + [`OsMmapKernelHooks`] so
/// Windows shared-memory mapping semantics achieve 100% branch coverage on macOS, Linux, and Windows.
pub struct Win32FileMappingAdapter<'a> {
    /// Underlying filesystem port used to persist and synchronize mapped file views.
    fs: &'a dyn FsPort,
    /// Injectable Win32 section-mapping hooks (`MapViewOfFile`, `FlushViewOfFile`, `UnmapViewOfFile`).
    hooks: OsMmapKernelHooks,
    /// Mutex-protected active view registry.
    state: Mutex<RegionTable>,
}

impl std::fmt::Debug for Win32FileMappingAdapter<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Win32FileMappingAdapter")
            .field("hooks", &self.hooks)
            .finish_non_exhaustive()
    }
}

impl<'a> Win32FileMappingAdapter<'a> {
    /// Constructs a [`Win32FileMappingAdapter`] backed by `fs` with default Win32 hooks.
    ///
    /// # Arguments
    /// * `fs` - [`FsPort`] implementation backing mapped files.
    ///
    /// # Returns
    /// Configured [`Win32FileMappingAdapter`].
    #[must_use]
    pub fn new(fs: &'a dyn FsPort) -> Self {
        Self::with_hooks(fs, OsMmapKernelHooks::default())
    }

    /// Constructs a [`Win32FileMappingAdapter`] with explicit [`OsMmapKernelHooks`].
    ///
    /// # Arguments
    /// * `fs` - [`FsPort`] implementation backing mapped files.
    /// * `hooks` - Injectable [`OsMmapKernelHooks`].
    ///
    /// # Returns
    /// Configured [`Win32FileMappingAdapter`].
    #[must_use]
    pub fn with_hooks(fs: &'a dyn FsPort, hooks: OsMmapKernelHooks) -> Self {
        Self {
            fs,
            hooks,
            state: Mutex::new(RegionTable::default()),
        }
    }
}

impl SharedMmapPort for Win32FileMappingAdapter<'_> {
    fn create_and_map(
        &self,
        path: &Path,
        byte_len: usize,
        access: MmapAccessMode,
    ) -> OlangResult<SharedMmapInfo> {
        fs_backed_create_and_map(self.fs, self.hooks, &self.state, path, byte_len, access)
    }

    fn attach_existing(&self, path: &Path, access: MmapAccessMode) -> OlangResult<SharedMmapInfo> {
        fs_backed_attach(self.fs, self.hooks, &self.state, path, access)
    }

    fn resize_mapping(&self, region: MmapRegionId, new_byte_len: usize) -> OlangResult<()> {
        fs_backed_resize(self.fs, &self.state, region, new_byte_len)
    }

    fn read_slice(&self, region: MmapRegionId, offset: usize, len: usize) -> OlangResult<Vec<u8>> {
        fs_backed_read(self.fs, &self.state, region, offset, len)
    }

    fn write_slice(&self, region: MmapRegionId, offset: usize, data: &[u8]) -> OlangResult<()> {
        fs_backed_write(self.fs, &self.state, region, offset, data)
    }

    fn flush_mapping(&self, region: MmapRegionId) -> OlangResult<()> {
        fs_backed_flush(self.fs, self.hooks, &self.state, region)
    }

    fn unmap(&self, region: MmapRegionId) -> OlangResult<()> {
        fs_backed_unmap(self.hooks, &self.state, region)
    }

    fn active_region_count(&self) -> usize {
        lock_regions(&self.state).regions.len()
    }
}

/// Acquires `state` without panicking on mutex poison.
///
/// # Arguments
/// * `state` - [`Mutex<RegionTable>`] to lock.
///
/// # Returns
/// Mutex guard recovering inner state even if a prior thread panicked.
fn lock_regions(state: &Mutex<RegionTable>) -> std::sync::MutexGuard<'_, RegionTable> {
    state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Shared file-backed implementation of [`SharedMmapPort::create_and_map`].
///
/// # Arguments
/// * `fs` - Backing [`FsPort`].
/// * `hooks` - Kernel mapping lifecycle hooks.
/// * `state` - Active region table.
/// * `path` - File path to initialize and map.
/// * `byte_len` - Positive mapping size in bytes.
/// * `access` - [`MmapAccessMode`].
///
/// # Returns
/// [`SharedMmapInfo`] for the newly registered mapping.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] if `byte_len == 0` or [`OlangError::Io`] on file/kernel failure.
fn fs_backed_create_and_map(
    fs: &dyn FsPort,
    hooks: OsMmapKernelHooks,
    state: &Mutex<RegionTable>,
    path: &Path,
    byte_len: usize,
    access: MmapAccessMode,
) -> OlangResult<SharedMmapInfo> {
    validate_non_zero_map_len(byte_len)?;
    let empty_path = Path::new("");
    let parent = path.parent().unwrap_or(empty_path);
    if !parent.as_os_str().is_empty() {
        fs.create_dir_all(parent)?;
    }
    let zeroed = vec![0_u8; byte_len];
    fs.write_bytes(path, &zeroed)?;
    if !(hooks.on_map)(byte_len, access) {
        return Err(OlangError::io(
            path,
            std::io::Error::other("kernel rejected memory mapping"),
        ));
    }
    let region_id = {
        let mut guard = lock_regions(state);
        let id = guard.alloc_id();
        let _ = guard.regions.insert(
            id,
            RegionEntry {
                path: path.to_path_buf(),
                access,
                buffer: zeroed,
            },
        );
        id
    };
    Ok(SharedMmapInfo {
        region_id,
        path: path.to_path_buf(),
        byte_len,
        access,
    })
}

/// Shared file-backed implementation of [`SharedMmapPort::attach_existing`].
///
/// # Arguments
/// * `fs` - Backing [`FsPort`].
/// * `hooks` - Kernel mapping lifecycle hooks.
/// * `state` - Active region table.
/// * `path` - Existing file path to attach.
/// * `access` - [`MmapAccessMode`].
///
/// # Returns
/// [`SharedMmapInfo`] for the attached mapping.
///
/// # Errors
/// Returns [`OlangError::Io`] if reading fails or kernel rejects mapping, or [`OlangError::InvalidDomainValue`] if empty.
fn fs_backed_attach(
    fs: &dyn FsPort,
    hooks: OsMmapKernelHooks,
    state: &Mutex<RegionTable>,
    path: &Path,
    access: MmapAccessMode,
) -> OlangResult<SharedMmapInfo> {
    let existing = fs.read_bytes(path)?;
    let byte_len = existing.len();
    validate_non_zero_map_len(byte_len)?;
    if !(hooks.on_map)(byte_len, access) {
        return Err(OlangError::io(
            path,
            std::io::Error::other("kernel rejected attach mapping"),
        ));
    }
    let region_id = {
        let mut guard = lock_regions(state);
        let id = guard.alloc_id();
        let _ = guard.regions.insert(
            id,
            RegionEntry {
                path: path.to_path_buf(),
                access,
                buffer: existing,
            },
        );
        id
    };
    Ok(SharedMmapInfo {
        region_id,
        path: path.to_path_buf(),
        byte_len,
        access,
    })
}

/// Shared file-backed implementation of [`SharedMmapPort::resize_mapping`].
///
/// # Arguments
/// * `fs` - Backing [`FsPort`].
/// * `state` - Active region table.
/// * `region` - Target [`MmapRegionId`].
/// * `new_byte_len` - Positive new length in bytes.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`], [`OlangError::RuntimeFault`], or [`OlangError::Io`].
fn fs_backed_resize(
    fs: &dyn FsPort,
    state: &Mutex<RegionTable>,
    region: MmapRegionId,
    new_byte_len: usize,
) -> OlangResult<()> {
    validate_non_zero_map_len(new_byte_len)?;
    let mut guard = lock_regions(state);
    let persist = {
        let entry = guard
            .regions
            .get_mut(&region)
            .ok_or_else(|| unknown_region_fault(region))?;
        if !entry.access.allows_write() {
            return Err(OlangError::RuntimeFault {
                subsystem: "mmap",
                reason: String::from("cannot resize ReadOnly memory mapping"),
            });
        }
        entry.buffer.resize(new_byte_len, 0);
        if entry.access.persists_to_backing() {
            Some((entry.path.clone(), entry.buffer.clone()))
        } else {
            None
        }
    };
    drop(guard);
    if let Some((path, bytes)) = persist {
        fs.write_bytes(&path, &bytes)?;
    }
    Ok(())
}

/// Shared file-backed implementation of [`SharedMmapPort::read_slice`].
///
/// Reloads shared mappings from `fs` so cross-cursor `<pid>.events` readers observe live writes.
///
/// # Arguments
/// * `fs` - Backing [`FsPort`].
/// * `state` - Active region table.
/// * `region` - Target [`MmapRegionId`].
/// * `offset` - Starting byte offset.
/// * `len` - Slice length in bytes.
///
/// # Returns
/// Copied `Vec<u8>` slice.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] or [`OlangError::Io`].
fn fs_backed_read(
    fs: &dyn FsPort,
    state: &Mutex<RegionTable>,
    region: MmapRegionId,
    offset: usize,
    len: usize,
) -> OlangResult<Vec<u8>> {
    let mut guard = lock_regions(state);
    let entry = guard
        .regions
        .get_mut(&region)
        .ok_or_else(|| unknown_region_fault(region))?;
    if !matches!(entry.access, MmapAccessMode::ReadWritePrivate) {
        entry.buffer = fs.read_bytes(&entry.path)?;
    }
    let res = checked_read_window(&entry.buffer, offset, len);
    drop(guard);
    res
}

/// Shared file-backed implementation of [`SharedMmapPort::write_slice`].
///
/// # Arguments
/// * `fs` - Backing [`FsPort`].
/// * `state` - Active region table.
/// * `region` - Target [`MmapRegionId`].
/// * `offset` - Destination byte offset.
/// * `data` - Bytes to write.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] or [`OlangError::Io`].
fn fs_backed_write(
    fs: &dyn FsPort,
    state: &Mutex<RegionTable>,
    region: MmapRegionId,
    offset: usize,
    data: &[u8],
) -> OlangResult<()> {
    let mut guard = lock_regions(state);
    let persist = {
        let entry = guard
            .regions
            .get_mut(&region)
            .ok_or_else(|| unknown_region_fault(region))?;
        checked_write_window(&mut entry.buffer, entry.access, offset, data)?;
        if entry.access.persists_to_backing() {
            Some((entry.path.clone(), entry.buffer.clone()))
        } else {
            None
        }
    };
    drop(guard);
    if let Some((path, bytes)) = persist {
        fs.write_bytes(&path, &bytes)?;
    }
    Ok(())
}

/// Shared file-backed implementation of [`SharedMmapPort::flush_mapping`].
///
/// # Arguments
/// * `fs` - Backing [`FsPort`].
/// * `hooks` - Kernel lifecycle hooks.
/// * `state` - Active region table.
/// * `region` - Target [`MmapRegionId`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] or [`OlangError::Io`].
fn fs_backed_flush(
    fs: &dyn FsPort,
    hooks: OsMmapKernelHooks,
    state: &Mutex<RegionTable>,
    region: MmapRegionId,
) -> OlangResult<()> {
    let guard = lock_regions(state);
    let (path, access, snapshot) = guard
        .regions
        .get(&region)
        .map(|entry| (entry.path.clone(), entry.access, entry.buffer.clone()))
        .ok_or_else(|| unknown_region_fault(region))?;
    drop(guard);
    if !(hooks.on_flush)(snapshot.len()) {
        return Err(OlangError::io(
            &path,
            std::io::Error::other("kernel flush mapping failed"),
        ));
    }
    if access.persists_to_backing() {
        fs.write_bytes(&path, &snapshot)?;
    }
    Ok(())
}

/// Shared file-backed implementation of [`SharedMmapPort::unmap`].
///
/// # Arguments
/// * `hooks` - Kernel lifecycle hooks.
/// * `state` - Active region table.
/// * `region` - Target [`MmapRegionId`] to remove.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `region` is not mapped or [`OlangError::Io`] if kernel unmap fails.
fn fs_backed_unmap(
    hooks: OsMmapKernelHooks,
    state: &Mutex<RegionTable>,
    region: MmapRegionId,
) -> OlangResult<()> {
    let entry = lock_regions(state)
        .regions
        .remove(&region)
        .ok_or_else(|| unknown_region_fault(region))?;
    if !(hooks.on_unmap)(entry.buffer.len()) {
        return Err(OlangError::io(
            &entry.path,
            std::io::Error::other("kernel unmap failed"),
        ));
    }
    Ok(())
}

/// Constructs a standardized [`OlangError::RuntimeFault`] for an unknown or already-unmapped region.
///
/// # Arguments
/// * `region` - Invalid or stale [`MmapRegionId`].
///
/// # Returns
/// [`OlangError::RuntimeFault`].
fn unknown_region_fault(region: MmapRegionId) -> OlangError {
    OlangError::RuntimeFault {
        subsystem: "mmap",
        reason: format!("unmapped or unknown MmapRegionId({})", region.raw()),
    }
}

/// Deterministic in-memory [`SharedMmapPort`] test double supporting multi-cursor shared rings and fault injection.
#[derive(Debug, Default)]
pub struct InMemorySharedMmapDouble {
    /// Mutex-protected virtual shared files, active mappings, and injected faults.
    state: Mutex<RegionTable>,
}

impl InMemorySharedMmapDouble {
    /// Constructs an empty [`InMemorySharedMmapDouble`].
    ///
    /// # Returns
    /// Fresh [`InMemorySharedMmapDouble`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers `path` to fail on `create_and_map` or `attach_existing` with [`OlangError::Io`].
    ///
    /// # Arguments
    /// * `path` - Virtual path that should fail mapping operations.
    pub fn inject_path_failure(&self, path: impl Into<PathBuf>) {
        let mut guard = lock_regions(&self.state);
        guard.injected_io_failures.push(path.into());
    }
}

impl SharedMmapPort for InMemorySharedMmapDouble {
    fn create_and_map(
        &self,
        path: &Path,
        byte_len: usize,
        access: MmapAccessMode,
    ) -> OlangResult<SharedMmapInfo> {
        validate_non_zero_map_len(byte_len)?;
        let mut guard = lock_regions(&self.state);
        if guard.injected_io_failures.iter().any(|p| p == path) {
            return Err(OlangError::io(
                path,
                std::io::Error::other("injected in-memory mmap failure"),
            ));
        }
        let zeroed = vec![0_u8; byte_len];
        let _ = guard
            .shared_files
            .insert(path.to_path_buf(), zeroed.clone());
        let region_id = guard.alloc_id();
        let _ = guard.regions.insert(
            region_id,
            RegionEntry {
                path: path.to_path_buf(),
                access,
                buffer: zeroed,
            },
        );
        drop(guard);
        Ok(SharedMmapInfo {
            region_id,
            path: path.to_path_buf(),
            byte_len,
            access,
        })
    }

    fn attach_existing(&self, path: &Path, access: MmapAccessMode) -> OlangResult<SharedMmapInfo> {
        let mut guard = lock_regions(&self.state);
        if guard.injected_io_failures.iter().any(|p| p == path) {
            return Err(OlangError::io(
                path,
                std::io::Error::other("injected in-memory attach failure"),
            ));
        }
        let backing = guard.shared_files.get(path).cloned().ok_or_else(|| {
            OlangError::io(path, std::io::Error::from(std::io::ErrorKind::NotFound))
        })?;
        let byte_len = backing.len();
        let region_id = guard.alloc_id();
        let _ = guard.regions.insert(
            region_id,
            RegionEntry {
                path: path.to_path_buf(),
                access,
                buffer: backing,
            },
        );
        drop(guard);
        Ok(SharedMmapInfo {
            region_id,
            path: path.to_path_buf(),
            byte_len,
            access,
        })
    }

    fn resize_mapping(&self, region: MmapRegionId, new_byte_len: usize) -> OlangResult<()> {
        validate_non_zero_map_len(new_byte_len)?;
        let mut guard = lock_regions(&self.state);
        let (path, persists, updated) = {
            let entry = guard
                .regions
                .get_mut(&region)
                .ok_or_else(|| unknown_region_fault(region))?;
            if !entry.access.allows_write() {
                return Err(OlangError::RuntimeFault {
                    subsystem: "mmap",
                    reason: String::from("cannot resize ReadOnly memory mapping"),
                });
            }
            entry.buffer.resize(new_byte_len, 0);
            (
                entry.path.clone(),
                entry.access.persists_to_backing(),
                entry.buffer.clone(),
            )
        };
        if persists {
            let _ = guard.shared_files.insert(path, updated);
        }
        drop(guard);
        Ok(())
    }

    fn read_slice(&self, region: MmapRegionId, offset: usize, len: usize) -> OlangResult<Vec<u8>> {
        let mut guard = lock_regions(&self.state);
        let shared_copy = guard.regions.get(&region).and_then(|e| {
            if matches!(e.access, MmapAccessMode::ReadWritePrivate) {
                None
            } else {
                guard.shared_files.get(&e.path).cloned()
            }
        });
        let entry = guard
            .regions
            .get_mut(&region)
            .ok_or_else(|| unknown_region_fault(region))?;
        if let Some(latest) = shared_copy {
            entry.buffer = latest;
        }
        let res = checked_read_window(&entry.buffer, offset, len);
        drop(guard);
        res
    }

    fn write_slice(&self, region: MmapRegionId, offset: usize, data: &[u8]) -> OlangResult<()> {
        let mut guard = lock_regions(&self.state);
        let (path, persists, snapshot) = {
            let entry = guard
                .regions
                .get_mut(&region)
                .ok_or_else(|| unknown_region_fault(region))?;
            checked_write_window(&mut entry.buffer, entry.access, offset, data)?;
            (
                entry.path.clone(),
                entry.access.persists_to_backing(),
                entry.buffer.clone(),
            )
        };
        if persists {
            let _ = guard.shared_files.insert(path, snapshot);
        }
        drop(guard);
        Ok(())
    }

    fn flush_mapping(&self, region: MmapRegionId) -> OlangResult<()> {
        let present = lock_regions(&self.state).regions.contains_key(&region);
        if !present {
            return Err(unknown_region_fault(region));
        }
        Ok(())
    }

    fn unmap(&self, region: MmapRegionId) -> OlangResult<()> {
        let removed = lock_regions(&self.state).regions.remove(&region);
        let _ = removed.ok_or_else(|| unknown_region_fault(region))?;
        Ok(())
    }

    fn active_region_count(&self) -> usize {
        lock_regions(&self.state).regions.len()
    }
}
