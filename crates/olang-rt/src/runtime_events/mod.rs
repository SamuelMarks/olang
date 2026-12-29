// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Clean-room `Runtime_events` shared-memory `<dir>/<pid>.events` ring buffer and cursor reader.
//!
//! Provides per-domain power-of-two ring buffers backed by [`olang_ports::mmap::SharedMmapPort`],
//! environment-variable startup (`OCAML_RUNTIME_EVENTS_START`, `OCAML_RUNTIME_EVENTS_DIR`,
//! `OCAML_RUNTIME_EVENTS_PRESERVE`), `OSEC-2026-25` / `OSEC-2026-26` bounds validation,
//! cross-process `(dir, pid)` cursor attachment, and live GC/domain telemetry emitters.

use olang_error::{OlangError, OlangResult};
use olang_ports::fs::{FsPort, StdFs};
#[cfg(not(windows))]
use olang_ports::mmap::PosixMmapAdapter;
#[cfg(windows)]
use olang_ports::mmap::Win32FileMappingAdapter;
use olang_ports::mmap::{
    InMemorySharedMmapDouble, MmapAccessMode, MmapRegionId, SharedMmapInfo, SharedMmapPort,
};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
use std::time::Instant;

/// `OSEC-2026-25` / `OSEC-2026-26` ring view validation, frame decoding, and multi-domain cursor hub.
mod cursor_reader;
pub use cursor_reader::{
    BorrowedRingView, CursorId, RingViewSnapshot, RuntimeEventsHub, decode_mmap_events_views,
    poll_borrowed_ring_slice, poll_ring_slice, validate_borrowed_ring_view, validate_ring_view,
};

/// Static host filesystem adapter backing the default OS [`EventsMmapBackend`].
static STATIC_STD_FS: StdFs = StdFs;

/// Fast process-wide relaxed indicator set `true` while the global `Runtime_events` ring is [`RingStatus::Active`].
static RUNTIME_EVENTS_ACTIVE: AtomicBool = AtomicBool::new(false);

/// Queries whether global `Runtime_events` telemetry emission is currently active (fast relaxed load).
///
/// # Returns
/// `true` iff global `Runtime_events` is in [`RingStatus::Active`].
#[inline]
#[must_use]
pub fn is_runtime_events_active_fast() -> bool {
    RUNTIME_EVENTS_ACTIVE.load(Ordering::Relaxed)
}

/// Updates the global fast-path `RUNTIME_EVENTS_ACTIVE` flag from `status`.
///
/// # Arguments
/// * `status` - Current [`RingStatus`] of the process [`RuntimeEventsHub`].
pub fn set_global_runtime_events_status_flag(status: RingStatus) {
    RUNTIME_EVENTS_ACTIVE.store(status == RingStatus::Active, Ordering::Release);
}

/// Returns a monotonically non-decreasing nanosecond timestamp relative to the process `Runtime_events` epoch (`>= 1`).
///
/// # Returns
/// Monotonic elapsed nanoseconds since first `Runtime_events` clock query (`>= 1`).
#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
#[must_use]
pub fn monotonic_now_ns() -> u64 {
    static PROCESS_EPOCH: OnceLock<Instant> = OnceLock::new();
    let elapsed = PROCESS_EPOCH.get_or_init(Instant::now).elapsed().as_nanos();
    u64::try_from(elapsed).unwrap_or(u64::MAX).max(1)
}

/// Returns a monotonically non-decreasing nanosecond timestamp via the freestanding Wasm host I/O port (`>= 1`).
///
/// # Returns
/// Host-reported monotonic nanoseconds (`>= 1`).
#[cfg(all(target_family = "wasm", target_os = "unknown"))]
#[must_use]
pub fn monotonic_now_ns() -> u64 {
    crate::ports::active_wasm_host_io_port().map_or(1, |io| io.clock_nanos().max(1))
}

/// 64-bit little-endian file magic identifying an OCaml 5 / `olang` `<pid>.events` ring-directory image (`"OLANGEV5"`).
pub const EVENTS_MMAP_FILE_MAGIC: u64 = 0x4F4C_414E_4745_5635;

/// Fixed byte size of the `<pid>.events` top-level file header (`64` bytes = `8 * u64`).
pub const EVENTS_MMAP_HEADER_BYTES: usize = 64;

/// Fixed byte size of each per-domain ring-directory entry (`48` bytes = `6 * u64`).
pub const EVENTS_RING_DIR_ENTRY_BYTES: usize = 48;

/// Initial number of per-domain ring-directory slots reserved in `<pid>.events` (`8` domains, resized on demand).
const INITIAL_MMAP_DIR_SLOTS: usize = 8;

/// Minimum valid ring-buffer capacity in 64-bit words (`8` words = `64` bytes).
pub const MIN_RING_WORDS: usize = 8;

/// Maximum valid ring-buffer capacity in 64-bit words (`1 << 20` words = `8 MiB`).
pub const MAX_RING_WORDS: usize = 1 << 20;

/// Maximum user-event payload size in bytes (`1024` bytes, matching `Runtime_events.User`).
pub const MAX_USER_PAYLOAD_BYTES: usize = 1024;

/// Maximum valid `runtime_phase` ordinal (`0..=46`).
pub const MAX_PHASE_ORDINAL: u32 = 46;

/// Maximum valid `runtime_counter` ordinal (`0..=16`).
pub const MAX_COUNTER_ORDINAL: u32 = 16;

/// Wire `kind` nibble for lifecycle events (`0`).
pub const EVENT_KIND_LIFECYCLE: u8 = 0;
/// Wire `kind` nibble for runtime phase `Begin` events (`1`).
pub const EVENT_KIND_BEGIN: u8 = 1;
/// Wire `kind` nibble for runtime phase `End` events (`2`).
pub const EVENT_KIND_END: u8 = 2;
/// Wire `kind` nibble for runtime counter events (`3`).
pub const EVENT_KIND_COUNTER: u8 = 3;
/// Wire `kind` nibble for minor-allocation size-bucket events (`4`).
pub const EVENT_KIND_ALLOC: u8 = 4;
/// Wire `kind` nibble for custom `Runtime_events.User` events (`5`).
pub const EVENT_KIND_USER: u8 = 5;
/// Wire `kind` nibble for end-of-ring wrap padding frames (`15`).
pub const EVENT_KIND_WRAP: u8 = 15;

/// Built-in GC and runtime phase identifiers matching `stdlib/runtime_events.ml` (`runtime_phase`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuntimePhase {
    /// `EV_MAJOR` (`6`).
    Major,
    /// `EV_MAJOR_SWEEP` (`7`).
    MajorSweep,
    /// `EV_MAJOR_MARK_ROOTS` (`8`).
    MajorMarkRoots,
    /// `EV_MAJOR_MARK` (`9`).
    MajorMark,
    /// `EV_MINOR` (`10`).
    Minor,
    /// `EV_MAJOR_FINISH_MARKING` (`19`).
    MajorFinishMarking,
    /// `EV_MAJOR_MARK_OPPORTUNISTIC` (`23`).
    MajorMarkOpportunistic,
    /// `EV_MAJOR_SLICE` (`24`).
    MajorSlice,
    /// `EV_COMPACT` (`40`).
    Compact,
}

impl RuntimePhase {
    /// Converts this [`RuntimePhase`] to its 20-bit wire phase ordinal matching `stdlib/runtime_events.ml`.
    ///
    /// # Returns
    /// Wire phase ordinal (`0..=46`).
    #[must_use]
    pub const fn to_ordinal(self) -> u32 {
        match self {
            Self::Major => 6,
            Self::MajorSweep => 7,
            Self::MajorMarkRoots => 8,
            Self::MajorMark => 9,
            Self::Minor => 10,
            Self::MajorFinishMarking => 19,
            Self::MajorMarkOpportunistic => 23,
            Self::MajorSlice => 24,
            Self::Compact => 40,
        }
    }
}

/// Built-in GC word and block counter identifiers matching `stdlib/runtime_events.ml` (`runtime_counter`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuntimeCounter {
    /// `EV_C_MINOR_PROMOTED` (`4`).
    MinorPromotedWords,
    /// `EV_C_MINOR_ALLOCATED` (`5`).
    MinorAllocatedWords,
    /// `EV_C_REQUEST_MAJOR_ALLOC_SHR` (`6`).
    RequestMajorAllocShrWords,
    /// `EV_C_MAJOR_HEAP_POOL_WORDS` (`11`).
    MajorHeapPoolWords,
    /// `EV_C_MAJOR_HEAP_POOL_LIVE_WORDS` (`12`).
    MajorHeapPoolLiveWords,
    /// `EV_C_MAJOR_HEAP_LARGE_WORDS` (`13`).
    MajorHeapLargeWords,
}

impl RuntimeCounter {
    /// Converts this [`RuntimeCounter`] to its 20-bit wire counter ordinal matching `stdlib/runtime_events.ml`.
    ///
    /// # Returns
    /// Wire counter ordinal (`0..=16`).
    #[must_use]
    pub const fn to_ordinal(self) -> u32 {
        match self {
            Self::MinorPromotedWords => 4,
            Self::MinorAllocatedWords => 5,
            Self::RequestMajorAllocShrWords => 6,
            Self::MajorHeapPoolWords => 11,
            Self::MajorHeapPoolLiveWords => 12,
            Self::MajorHeapLargeWords => 13,
        }
    }
}

/// Startup policy parsed from `OCAML_RUNTIME_EVENTS_START`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EventsStartupPolicy {
    /// Leave rings stopped until `Runtime_events.start ()` is called explicitly.
    ManualStart,
    /// Start ring recording automatically during runtime initialization (`OCAML_RUNTIME_EVENTS_START=1`).
    AutoStartOnInit,
}

/// File teardown policy parsed from `OCAML_RUNTIME_EVENTS_PRESERVE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EventsTeardownPolicy {
    /// Unlink `<dir>/<pid>.events` upon clean `stop_and_cleanup` teardown.
    RemoveOnCleanExit,
    /// Preserve `<dir>/<pid>.events` on disk after teardown for post-mortem `olly` inspection (`OCAML_RUNTIME_EVENTS_PRESERVE=1`).
    PreserveFileForPostMortem,
}

/// Validated `OCAML_RUNTIME_EVENTS_*` environment configuration governing `<dir>/<pid>.events` mapping.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuntimeEventsEnvConfig {
    /// Automatic vs manual startup policy (`OCAML_RUNTIME_EVENTS_START`).
    pub startup: EventsStartupPolicy,
    /// Directory where `<pid>.events` is mapped (`OCAML_RUNTIME_EVENTS_DIR`).
    pub directory: PathBuf,
    /// Post-teardown file retention policy (`OCAML_RUNTIME_EVENTS_PRESERVE`).
    pub preserve: EventsTeardownPolicy,
    /// Producer OS process identifier (`<pid>.events`).
    pub pid: u32,
}

/// Parses an `OCAML_RUNTIME_EVENTS_{START,PRESERVE}` boolean string (`true` when non-empty and not `"0"` / `"false"`).
///
/// # Arguments
/// * `val_opt` - Optional raw environment variable value.
///
/// # Returns
/// `true` when enabled, `false` otherwise.
fn parse_env_flag_enabled(val_opt: Option<&str>) -> bool {
    val_opt.is_some_and(|raw| {
        let trimmed = raw.trim();
        !trimmed.is_empty() && trimmed != "0" && !trimmed.eq_ignore_ascii_case("false")
    })
}

impl RuntimeEventsEnvConfig {
    /// Builds [`RuntimeEventsEnvConfig`] from already-queried `(start, dir, preserve)` environment values.
    ///
    /// # Arguments
    /// * `pid` - Process identifier naming `<pid>.events`.
    /// * `default_dir` - Fallback directory used when `dir_val` is `None` or whitespace-only.
    /// * `start_val` - Optional `OCAML_RUNTIME_EVENTS_START` string.
    /// * `dir_val` - Optional `OCAML_RUNTIME_EVENTS_DIR` string.
    /// * `preserve_val` - Optional `OCAML_RUNTIME_EVENTS_PRESERVE` string.
    ///
    /// # Returns
    /// Parsed [`RuntimeEventsEnvConfig`].
    #[must_use]
    fn from_resolved_values(
        pid: u32,
        default_dir: &Path,
        start_val: Option<&str>,
        dir_val: Option<String>,
        preserve_val: Option<&str>,
    ) -> Self {
        let startup = if parse_env_flag_enabled(start_val) {
            EventsStartupPolicy::AutoStartOnInit
        } else {
            EventsStartupPolicy::ManualStart
        };
        let directory = dir_val
            .filter(|s| !s.trim().is_empty())
            .map_or_else(|| default_dir.to_path_buf(), PathBuf::from);
        let preserve = if parse_env_flag_enabled(preserve_val) {
            EventsTeardownPolicy::PreserveFileForPostMortem
        } else {
            EventsTeardownPolicy::RemoveOnCleanExit
        };
        Self {
            startup,
            directory,
            preserve,
            pid,
        }
    }

    /// Parses `OCAML_RUNTIME_EVENTS_{START,DIR,PRESERVE}` using an injectable lookup closure and fallback directory.
    ///
    /// # Arguments
    /// * `pid` - Process identifier naming `<pid>.events`.
    /// * `default_dir` - Fallback directory used when `OCAML_RUNTIME_EVENTS_DIR` is unset or empty.
    /// * `get_var` - Environment variable lookup function.
    ///
    /// # Returns
    /// Parsed [`RuntimeEventsEnvConfig`].
    #[must_use]
    pub fn from_lookup_with_default_dir<F: Fn(&str) -> Option<String>>(
        pid: u32,
        default_dir: &Path,
        get_var: F,
    ) -> Self {
        Self::from_resolved_values(
            pid,
            default_dir,
            get_var("OCAML_RUNTIME_EVENTS_START").as_deref(),
            get_var("OCAML_RUNTIME_EVENTS_DIR"),
            get_var("OCAML_RUNTIME_EVENTS_PRESERVE").as_deref(),
        )
    }

    /// Parses `OCAML_RUNTIME_EVENTS_{START,DIR,PRESERVE}` from `std::env::var` and `std::process::id()`.
    ///
    /// # Returns
    /// Host [`RuntimeEventsEnvConfig`] defaulting `directory` to `std::env::temp_dir()` when unset.
    #[must_use]
    pub fn from_process_env() -> Self {
        #[cfg(not(target_family = "wasm"))]
        let (pid, default_dir) = (std::process::id(), std::env::temp_dir());
        #[cfg(target_family = "wasm")]
        let (pid, default_dir) = (0_u32, PathBuf::from("/tmp"));
        Self::from_lookup_with_default_dir(pid, &default_dir, |k| std::env::var(k).ok())
    }

    /// Returns the canonical `<dir>/<pid>.events` file path for this configuration.
    ///
    /// # Returns
    /// Resolved `<dir>/<pid>.events` [`PathBuf`].
    #[must_use]
    pub fn events_file_path(&self) -> PathBuf {
        events_path_for_dir_and_pid(&self.directory, self.pid)
    }
}

/// Formats `<dir>/<pid>.events` matching OCaml 5 and `olly` ring discovery conventions.
///
/// # Arguments
/// * `dir` - Directory containing the events ring file.
/// * `pid` - Target OS process ID.
///
/// # Returns
/// `<dir>/<pid>.events` [`PathBuf`].
#[must_use]
pub fn events_path_for_dir_and_pid(dir: &Path, pid: u32) -> PathBuf {
    dir.join(format!("{pid}.events"))
}

/// Closed non-`dyn` [`SharedMmapPort`] backend enum backing `<dir>/<pid>.events` producer and consumer views.
#[derive(Debug)]
pub enum EventsMmapBackend {
    /// Host POSIX file-backed `mmap` adapter (`unix` / `wasm`).
    #[cfg(not(windows))]
    Posix(PosixMmapAdapter<'static>),
    /// Host Win32 section-mapping adapter (`windows`).
    #[cfg(windows)]
    Win32(Win32FileMappingAdapter<'static>),
    /// Deterministic in-memory shared-mmap test double supporting I/O fault injection and leak checks.
    InMemory(InMemorySharedMmapDouble),
}

impl EventsMmapBackend {
    /// Constructs the default host OS [`EventsMmapBackend`] backed by [`StdFs`].
    ///
    /// # Returns
    /// Platform [`EventsMmapBackend`].
    #[must_use]
    pub fn host_default() -> Self {
        #[cfg(not(windows))]
        {
            Self::Posix(PosixMmapAdapter::new(&STATIC_STD_FS))
        }
        #[cfg(windows)]
        {
            Self::Win32(Win32FileMappingAdapter::new(&STATIC_STD_FS))
        }
    }

    /// Wraps an [`InMemorySharedMmapDouble`] for deterministic shared-memory tests.
    ///
    /// # Arguments
    /// * `double` - Configured [`InMemorySharedMmapDouble`].
    ///
    /// # Returns
    /// [`EventsMmapBackend::InMemory`].
    #[must_use]
    pub const fn in_memory(double: InMemorySharedMmapDouble) -> Self {
        Self::InMemory(double)
    }

    /// Returns the number of currently active (not yet unmapped) regions in this backend.
    ///
    /// # Returns
    /// Active mapped region count.
    #[must_use]
    pub fn active_region_count(&self) -> usize {
        match self {
            #[cfg(not(windows))]
            Self::Posix(p) => p.active_region_count(),
            #[cfg(windows)]
            Self::Win32(w) => w.active_region_count(),
            Self::InMemory(m) => m.active_region_count(),
        }
    }

    /// Creates and maps `path` with `byte_len` and `access`.
    ///
    /// # Arguments
    /// * `path` - Target `<dir>/<pid>.events` path.
    /// * `byte_len` - Initial mapped byte length.
    /// * `access` - [`MmapAccessMode`] (`ReadWriteShared` or `ReadOnly`).
    ///
    /// # Returns
    /// Allocated [`SharedMmapInfo`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on backing file creation or mapping failure.
    fn create_and_map(
        &self,
        path: &Path,
        byte_len: usize,
        access: MmapAccessMode,
    ) -> OlangResult<SharedMmapInfo> {
        match self {
            #[cfg(not(windows))]
            Self::Posix(p) => p.create_and_map(path, byte_len, access),
            #[cfg(windows)]
            Self::Win32(w) => w.create_and_map(path, byte_len, access),
            Self::InMemory(m) => m.create_and_map(path, byte_len, access),
        }
    }

    /// Attaches an existing `<dir>/<pid>.events` file at `path`.
    ///
    /// # Arguments
    /// * `path` - Existing `<dir>/<pid>.events` path.
    /// * `access` - [`MmapAccessMode`] (`ReadOnly` for external cursors).
    ///
    /// # Returns
    /// Attached [`SharedMmapInfo`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if `path` does not exist or fails to map.
    fn attach_existing(&self, path: &Path, access: MmapAccessMode) -> OlangResult<SharedMmapInfo> {
        match self {
            #[cfg(not(windows))]
            Self::Posix(p) => p.attach_existing(path, access),
            #[cfg(windows)]
            Self::Win32(w) => w.attach_existing(path, access),
            Self::InMemory(m) => m.attach_existing(path, access),
        }
    }

    /// Resizes `region` to `new_byte_len`.
    ///
    /// # Arguments
    /// * `region` - Active [`MmapRegionId`].
    /// * `new_byte_len` - Target mapped byte length.
    ///
    /// # Errors
    /// Returns [`OlangError`] on truncation or remapping failure.
    fn resize_mapping(&self, region: MmapRegionId, new_byte_len: usize) -> OlangResult<()> {
        match self {
            #[cfg(not(windows))]
            Self::Posix(p) => p.resize_mapping(region, new_byte_len),
            #[cfg(windows)]
            Self::Win32(w) => w.resize_mapping(region, new_byte_len),
            Self::InMemory(m) => m.resize_mapping(region, new_byte_len),
        }
    }

    /// Reads `len` bytes at `offset` from `region`.
    ///
    /// # Arguments
    /// * `region` - Active [`MmapRegionId`].
    /// * `offset` - Byte offset inside `region`.
    /// * `len` - Number of bytes to copy.
    ///
    /// # Returns
    /// Copied byte vector.
    ///
    /// # Errors
    /// Returns [`OlangError`] if `offset + len` exceeds the mapped length.
    fn read_slice(&self, region: MmapRegionId, offset: usize, len: usize) -> OlangResult<Vec<u8>> {
        match self {
            #[cfg(not(windows))]
            Self::Posix(p) => p.read_slice(region, offset, len),
            #[cfg(windows)]
            Self::Win32(w) => w.read_slice(region, offset, len),
            Self::InMemory(m) => m.read_slice(region, offset, len),
        }
    }

    /// Writes `data` at `offset` inside `region`.
    ///
    /// # Arguments
    /// * `region` - Active writable [`MmapRegionId`].
    /// * `offset` - Byte offset inside `region`.
    /// * `data` - Source bytes to write.
    ///
    /// # Errors
    /// Returns [`OlangError`] if `region` is read-only or `offset + data.len()` is out of bounds.
    fn write_slice(&self, region: MmapRegionId, offset: usize, data: &[u8]) -> OlangResult<()> {
        match self {
            #[cfg(not(windows))]
            Self::Posix(p) => p.write_slice(region, offset, data),
            #[cfg(windows)]
            Self::Win32(w) => w.write_slice(region, offset, data),
            Self::InMemory(m) => m.write_slice(region, offset, data),
        }
    }

    /// Flushes `region` to its backing store.
    ///
    /// # Arguments
    /// * `region` - Active [`MmapRegionId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if flushing fails.
    fn flush_mapping(&self, region: MmapRegionId) -> OlangResult<()> {
        match self {
            #[cfg(not(windows))]
            Self::Posix(p) => p.flush_mapping(region),
            #[cfg(windows)]
            Self::Win32(w) => w.flush_mapping(region),
            Self::InMemory(m) => m.flush_mapping(region),
        }
    }

    /// Unmaps `region`.
    ///
    /// # Arguments
    /// * `region` - Active [`MmapRegionId`] to release.
    ///
    /// # Errors
    /// Returns [`OlangError`] if `region` is unknown or unmapping fails.
    fn unmap(&self, region: MmapRegionId) -> OlangResult<()> {
        match self {
            #[cfg(not(windows))]
            Self::Posix(p) => p.unmap(region),
            #[cfg(windows)]
            Self::Win32(w) => w.unmap(region),
            Self::InMemory(m) => m.unmap(region),
        }
    }

    /// Removes `path` on clean exit when backed by the host filesystem.
    ///
    /// # Arguments
    /// * `path` - `<dir>/<pid>.events` path to unlink.
    fn remove_backing_file_if_host(&self, path: &Path) {
        match self {
            #[cfg(not(windows))]
            Self::Posix(_) => {
                let _ = STATIC_STD_FS.remove_file(path);
            }
            #[cfg(windows)]
            Self::Win32(_) => {
                let _ = STATIC_STD_FS.remove_file(path);
            }
            Self::InMemory(_) => {}
        }
    }
}

/// Lifecycle event kind matching `Runtime_events.lifecycle`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LifecycleKind {
    /// `EV_RING_START` (`0`).
    RingStart,
    /// `EV_RING_STOP` (`1`).
    RingStop,
    /// `EV_RING_PAUSE` (`2`).
    RingPause,
    /// `EV_RING_RESUME` (`3`).
    RingResume,
    /// `EV_FORK_PARENT` (`4`).
    ForkParent,
    /// `EV_FORK_CHILD` (`5`).
    ForkChild,
    /// `EV_DOMAIN_SPAWN` (`6`).
    DomainSpawn,
    /// `EV_DOMAIN_TERMINATE` (`7`).
    DomainTerminate,
}

impl LifecycleKind {
    /// Converts a [`LifecycleKind`] to its 20-bit wire `sub_id` (`0..=7`).
    ///
    /// # Returns
    /// Wire `sub_id`.
    #[must_use]
    pub const fn to_sub_id(self) -> u32 {
        match self {
            Self::RingStart => 0,
            Self::RingStop => 1,
            Self::RingPause => 2,
            Self::RingResume => 3,
            Self::ForkParent => 4,
            Self::ForkChild => 5,
            Self::DomainSpawn => 6,
            Self::DomainTerminate => 7,
        }
    }

    /// Decodes a wire `sub_id` into a [`LifecycleKind`].
    ///
    /// # Arguments
    /// * `sub_id` - Wire sub-identifier.
    ///
    /// # Returns
    /// `Some(kind)` for `0..=7`, or `None` otherwise.
    #[must_use]
    pub const fn from_sub_id(sub_id: u32) -> Option<Self> {
        match sub_id {
            0 => Some(Self::RingStart),
            1 => Some(Self::RingStop),
            2 => Some(Self::RingPause),
            3 => Some(Self::RingResume),
            4 => Some(Self::ForkParent),
            5 => Some(Self::ForkChild),
            6 => Some(Self::DomainSpawn),
            7 => Some(Self::DomainTerminate),
            _ => None,
        }
    }
}

/// Decoded event delivered by [`poll_ring_slice`] / [`RuntimeEventsHub::read_poll`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecodedRuntimeEvent {
    /// Ring/domain/fork lifecycle transition with optional integer argument (e.g. child PID/domain).
    Lifecycle {
        /// Emitting domain identifier.
        domain_id: usize,
        /// Monotonic nanosecond timestamp.
        timestamp_ns: u64,
        /// Lifecycle transition kind.
        kind: LifecycleKind,
        /// Optional positive integer argument (`None` when `low_arg == 0`).
        argument: Option<u32>,
    },
    /// Runtime phase `Begin` transition.
    PhaseBegin {
        /// Emitting domain identifier.
        domain_id: usize,
        /// Monotonic nanosecond timestamp.
        timestamp_ns: u64,
        /// Validated phase ordinal (`0..=46`).
        phase_ordinal: u32,
    },
    /// Runtime phase `End` transition.
    PhaseEnd {
        /// Emitting domain identifier.
        domain_id: usize,
        /// Monotonic nanosecond timestamp.
        timestamp_ns: u64,
        /// Validated phase ordinal (`0..=46`).
        phase_ordinal: u32,
    },
    /// Runtime counter sample.
    Counter {
        /// Emitting domain identifier.
        domain_id: usize,
        /// Monotonic nanosecond timestamp.
        timestamp_ns: u64,
        /// Validated counter ordinal (`0..=16`).
        counter_ordinal: u32,
        /// Sampled counter value.
        value: u64,
    },
    /// Minor-heap allocation size-bucket counts (`1..=20` buckets).
    Alloc {
        /// Emitting domain identifier.
        domain_id: usize,
        /// Monotonic nanosecond timestamp.
        timestamp_ns: u64,
        /// Sampled bucket counts.
        buckets: Vec<u64>,
    },
    /// Custom `Runtime_events.User` event with raw encoded bytes.
    User {
        /// Emitting domain identifier.
        domain_id: usize,
        /// Monotonic nanosecond timestamp.
        timestamp_ns: u64,
        /// Registered 20-bit user event identifier.
        event_id: u32,
        /// Validated payload byte vector (`len <= 1024`).
        payload: Vec<u8>,
    },
    /// Overwritten-event notification emitted when `tail_word` has advanced past the consumer cursor.
    LostEvents {
        /// Emitting domain identifier.
        domain_id: usize,
        /// Number of overwritten words skipped to resynchronize with `tail_word`.
        lost_words: u64,
    },
}

/// Encodes a 64-bit `Runtime_events` frame header word matching `stdlib/runtime_events.ml`.
///
/// Layout: `[ev_words : 10b (54..63) | kind : 4b (50..53) | sub_id : 20b (30..49) | low_arg : 30b (0..29)]`.
///
/// # Arguments
/// * `ev_words` - Total 64-bit words in the frame (`2..=1023`).
/// * `kind` - 4-bit event kind (`0..=15`).
/// * `sub_id` - 20-bit sub-identifier.
/// * `low_arg` - 30-bit immediate argument or byte length.
///
/// # Returns
/// Packed 64-bit header word.
#[must_use]
pub fn pack_event_header(ev_words: u16, kind: u8, sub_id: u32, low_arg: u32) -> u64 {
    let w = u64::from(ev_words & 0x03FF) << 54;
    let k = u64::from(kind & 0x0F) << 50;
    let s = u64::from(sub_id & 0x000F_FFFF) << 30;
    let a = u64::from(low_arg & 0x3FFF_FFFF);
    w | k | s | a
}

/// Recording state of a [`DomainEventRing`] or [`RuntimeEventsHub`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RingStatus {
    /// Ring is actively recording events.
    Active,
    /// Ring is paused (`Runtime_events.pause`); new writes are dropped cleanly.
    Paused,
    /// Ring is stopped.
    Stopped,
}

/// Per-domain power-of-two ring buffer maintaining frame-aligned `tail_word` and `head_word` cursors.
#[derive(Clone, Debug)]
pub struct DomainEventRing {
    /// Owning domain identifier.
    domain_id: usize,
    /// Power-of-two ring capacity in 64-bit words.
    cap_words: usize,
    /// Oldest unread monotonic word offset pointing to a valid frame header.
    tail_word: u64,
    /// Next write monotonic word offset.
    head_word: u64,
    /// Recording state.
    status: RingStatus,
    /// Backing little-endian byte buffer of length `cap_words * 8`.
    bytes: Vec<u8>,
}

impl DomainEventRing {
    /// Allocates a power-of-two [`DomainEventRing`] of `cap_words` 64-bit words.
    ///
    /// # Arguments
    /// * `domain_id` - Owning domain identifier.
    /// * `cap_words` - Power-of-two capacity in `[MIN_RING_WORDS, MAX_RING_WORDS]`.
    ///
    /// # Returns
    /// Active [`DomainEventRing`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `cap_words` is not a power of two or out of range (`OSEC-2026-25`).
    pub fn new(domain_id: usize, cap_words: usize) -> OlangResult<Self> {
        if !(MIN_RING_WORDS..=MAX_RING_WORDS).contains(&cap_words) || !cap_words.is_power_of_two() {
            return Err(OlangError::RuntimeFault {
                subsystem: "runtime-events",
                reason: format!(
                    "ring capacity {cap_words} words must be a power of two in [{MIN_RING_WORDS}, {MAX_RING_WORDS}] (OSEC-2026-25)"
                ),
            });
        }
        Ok(Self {
            domain_id,
            cap_words,
            tail_word: 0,
            head_word: 0,
            status: RingStatus::Active,
            bytes: vec![0_u8; cap_words.saturating_mul(8)],
        })
    }

    /// Returns the current [`RingStatus`].
    ///
    /// # Returns
    /// Current [`RingStatus`].
    #[must_use]
    pub const fn status(&self) -> RingStatus {
        self.status
    }

    /// Transitions the ring to [`RingStatus::Paused`] or [`RingStatus::Active`].
    ///
    /// # Arguments
    /// * `status` - New [`RingStatus`].
    pub const fn set_status(&mut self, status: RingStatus) {
        self.status = status;
    }

    /// Borrows this ring's backing buffer as a zero-copy [`BorrowedRingView`].
    ///
    /// # Returns
    /// Zero-allocation [`BorrowedRingView`].
    #[must_use]
    pub fn borrowed_view(&self) -> BorrowedRingView<'_> {
        BorrowedRingView {
            domain_id: self.domain_id,
            cap_words: self.cap_words,
            tail_word: self.tail_word,
            head_word: self.head_word,
            payload: &self.bytes,
        }
    }

    /// Produces an immutable [`RingViewSnapshot`] for FFI `ring_view` array marshaling.
    ///
    /// # Returns
    /// Cloned [`RingViewSnapshot`].
    #[must_use]
    pub fn snapshot(&self) -> RingViewSnapshot {
        RingViewSnapshot {
            domain_id: self.domain_id,
            cap_words: self.cap_words,
            tail_word: self.tail_word,
            head_word: self.head_word,
            payload: self.bytes.clone(),
        }
    }

    /// Reads the 64-bit little-endian word at physical `slot_idx`.
    ///
    /// # Arguments
    /// * `slot_idx` - Physical word slot index (`0..self.cap_words`).
    ///
    /// # Returns
    /// Decoded 64-bit little-endian word (`0` if out of bounds).
    fn read_slot_word(&self, slot_idx: usize) -> u64 {
        let byte_ofs = slot_idx.saturating_mul(8);
        self.bytes
            .get(byte_ofs..)
            .and_then(<[u8]>::first_chunk::<8>)
            .copied()
            .map_or(0, u64::from_le_bytes)
    }

    /// Writes `word` in little-endian order at physical `slot_idx`.
    ///
    /// # Arguments
    /// * `slot_idx` - Physical word slot index (`0..self.cap_words`).
    /// * `word` - 64-bit word to write.
    fn write_slot_word(&mut self, slot_idx: usize, word: u64) {
        let byte_ofs = slot_idx.saturating_mul(8);
        for (dst, src) in self.bytes.iter_mut().skip(byte_ofs).zip(word.to_le_bytes()) {
            *dst = src;
        }
    }

    /// Advances `tail_word` by whole live frames until at least `needed_words` of free capacity exist.
    ///
    /// # Arguments
    /// * `needed_words` - Number of contiguous words required before writing the next frame.
    fn reclaim_until_space(&mut self, needed_words: usize) {
        let cap_u64 = u64::try_from(self.cap_words).unwrap_or(0);
        let needed_u64 = u64::try_from(needed_words).unwrap_or(0);
        let mask = self.cap_words.saturating_sub(1);
        while self
            .head_word
            .saturating_add(needed_u64)
            .saturating_sub(self.tail_word)
            > cap_u64
        {
            let mask_u64 = u64::try_from(mask).unwrap_or(0);
            let slot = usize::try_from(self.tail_word & mask_u64).unwrap_or(0);
            let hdr = self.read_slot_word(slot);
            let frame_words = (hdr >> 54).max(2);
            self.tail_word = self
                .tail_word
                .saturating_add(frame_words)
                .min(self.head_word);
        }
    }

    /// Reserves a contiguous non-wrapping span of `ev_words` words (emitting a `KIND_WRAP` frame if needed).
    ///
    /// # Arguments
    /// * `ev_words` - Frame size in 64-bit words (`2..=self.cap_words / 2`).
    /// * `timestamp_ns` - Timestamp written into any `KIND_WRAP` padding frame.
    ///
    /// # Returns
    /// Starting physical word slot index of the reserved frame.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `ev_words > self.cap_words / 2`.
    fn reserve_contiguous_slots(
        &mut self,
        ev_words: usize,
        timestamp_ns: u64,
    ) -> OlangResult<usize> {
        if ev_words > self.cap_words / 2 {
            return Err(OlangError::RuntimeFault {
                subsystem: "runtime-events",
                reason: format!(
                    "event frame of {ev_words} words invalid for ring cap {} (OSEC-2026-25)",
                    self.cap_words
                ),
            });
        }
        let mask_u64 = u64::try_from(self.cap_words.saturating_sub(1)).unwrap_or(0);
        let cur_slot = usize::try_from(self.head_word & mask_u64).unwrap_or(0);
        let rem_to_end = self.cap_words.saturating_sub(cur_slot);
        if rem_to_end < ev_words || rem_to_end == ev_words.saturating_add(1) {
            self.reclaim_until_space(rem_to_end);
            let wrap_hdr = emit_header_checked(rem_to_end, EVENT_KIND_WRAP, 0, 0);
            self.write_slot_word(cur_slot, wrap_hdr);
            self.write_slot_word(cur_slot.saturating_add(1), timestamp_ns);
            self.head_word = self
                .head_word
                .saturating_add(u64::try_from(rem_to_end).unwrap_or(0));
        }
        let target_slot = usize::try_from(self.head_word & mask_u64).unwrap_or(0);
        self.reclaim_until_space(ev_words);
        self.head_word = self
            .head_word
            .saturating_add(u64::try_from(ev_words).unwrap_or(0));
        Ok(target_slot)
    }

    /// Emits a [`LifecycleKind`] event into the ring when [`RingStatus::Active`].
    ///
    /// # Arguments
    /// * `timestamp_ns` - Monotonic timestamp.
    /// * `kind` - [`LifecycleKind`].
    /// * `argument` - Optional positive integer argument (`0` reserved for `None` on wire).
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if ring reservation fails.
    pub fn emit_lifecycle(
        &mut self,
        timestamp_ns: u64,
        kind: LifecycleKind,
        argument: Option<u32>,
    ) -> OlangResult<()> {
        if self.status != RingStatus::Active {
            return Ok(());
        }
        let slot = self.reserve_contiguous_slots(2, timestamp_ns)?;
        let low = argument.unwrap_or(0) & 0x3FFF_FFFF;
        self.write_slot_word(
            slot,
            emit_header_checked(2, EVENT_KIND_LIFECYCLE, kind.to_sub_id(), low),
        );
        self.write_slot_word(slot.saturating_add(1), timestamp_ns);
        Ok(())
    }

    /// Emits a runtime phase `Begin` or `End` event into the ring.
    ///
    /// # Arguments
    /// * `timestamp_ns` - Monotonic timestamp.
    /// * `edge` - [`PhaseEdge::Begin`] or [`PhaseEdge::End`].
    /// * `phase_ordinal` - Phase ordinal in `0..=MAX_PHASE_ORDINAL`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `phase_ordinal > MAX_PHASE_ORDINAL`.
    pub fn emit_phase(
        &mut self,
        timestamp_ns: u64,
        edge: PhaseEdge,
        phase_ordinal: u32,
    ) -> OlangResult<()> {
        if phase_ordinal > MAX_PHASE_ORDINAL {
            return Err(OlangError::RuntimeFault {
                subsystem: "runtime-events",
                reason: format!("phase ordinal {phase_ordinal} exceeds {MAX_PHASE_ORDINAL}"),
            });
        }
        if self.status != RingStatus::Active {
            return Ok(());
        }
        let slot = self.reserve_contiguous_slots(2, timestamp_ns)?;
        let kind = match edge {
            PhaseEdge::Begin => EVENT_KIND_BEGIN,
            PhaseEdge::End => EVENT_KIND_END,
        };
        self.write_slot_word(slot, emit_header_checked(2, kind, phase_ordinal, 0));
        self.write_slot_word(slot.saturating_add(1), timestamp_ns);
        Ok(())
    }

    /// Emits a 3-word runtime counter event into the ring.
    ///
    /// # Arguments
    /// * `timestamp_ns` - Monotonic timestamp.
    /// * `counter_ordinal` - Counter ordinal in `0..=MAX_COUNTER_ORDINAL`.
    /// * `value` - Sampled 64-bit counter value.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `counter_ordinal > MAX_COUNTER_ORDINAL`.
    pub fn emit_counter(
        &mut self,
        timestamp_ns: u64,
        counter_ordinal: u32,
        value: u64,
    ) -> OlangResult<()> {
        if counter_ordinal > MAX_COUNTER_ORDINAL {
            return Err(OlangError::RuntimeFault {
                subsystem: "runtime-events",
                reason: format!("counter ordinal {counter_ordinal} exceeds {MAX_COUNTER_ORDINAL}"),
            });
        }
        if self.status != RingStatus::Active {
            return Ok(());
        }
        let slot = self.reserve_contiguous_slots(3, timestamp_ns)?;
        self.write_slot_word(
            slot,
            emit_header_checked(3, EVENT_KIND_COUNTER, counter_ordinal, 0),
        );
        self.write_slot_word(slot.saturating_add(1), timestamp_ns);
        self.write_slot_word(slot.saturating_add(2), value);
        Ok(())
    }

    /// Emits a minor-allocation bucket array event (`2 + buckets.len()` words).
    ///
    /// # Arguments
    /// * `timestamp_ns` - Monotonic timestamp.
    /// * `buckets` - Non-empty slice of bucket counts (`1..=20`).
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `buckets` is empty or exceeds ring frame limits.
    pub fn emit_alloc(&mut self, timestamp_ns: u64, buckets: &[u64]) -> OlangResult<()> {
        if buckets.is_empty() || buckets.len() > 20 {
            return Err(OlangError::RuntimeFault {
                subsystem: "runtime-events",
                reason: format!("alloc bucket count {} must be in 1..=20", buckets.len()),
            });
        }
        if self.status != RingStatus::Active {
            return Ok(());
        }
        let ev_words = buckets.len().saturating_add(2);
        let slot = self.reserve_contiguous_slots(ev_words, timestamp_ns)?;
        self.write_slot_word(slot, emit_header_checked(ev_words, EVENT_KIND_ALLOC, 0, 0));
        self.write_slot_word(slot.saturating_add(1), timestamp_ns);
        for (idx, &val) in buckets.iter().enumerate() {
            self.write_slot_word(slot.saturating_add(2).saturating_add(idx), val);
        }
        Ok(())
    }

    /// Emits a custom `Runtime_events.User` event (`OSEC-2026-25` bounded payload `<= 1024` bytes).
    ///
    /// # Arguments
    /// * `timestamp_ns` - Monotonic timestamp.
    /// * `event_id` - Registered 20-bit user event identifier.
    /// * `payload` - Encoded user payload bytes (`len <= MAX_USER_PAYLOAD_BYTES`).
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `payload.len() > MAX_USER_PAYLOAD_BYTES` or exceeds ring capacity.
    pub fn emit_user(
        &mut self,
        timestamp_ns: u64,
        event_id: u32,
        payload: &[u8],
    ) -> OlangResult<()> {
        if payload.len() > MAX_USER_PAYLOAD_BYTES {
            return Err(OlangError::RuntimeFault {
                subsystem: "runtime-events",
                reason: format!(
                    "user payload {} exceeds MAX_USER_PAYLOAD_BYTES={MAX_USER_PAYLOAD_BYTES} (OSEC-2026-25)",
                    payload.len()
                ),
            });
        }
        if self.status != RingStatus::Active {
            return Ok(());
        }
        let payload_words = payload.len().div_ceil(8);
        let ev_words = payload_words.saturating_add(2);
        let slot = self.reserve_contiguous_slots(ev_words, timestamp_ns)?;
        let len_u32 = u32::try_from(payload.len()).unwrap_or(0);
        self.write_slot_word(
            slot,
            emit_header_checked(ev_words, EVENT_KIND_USER, event_id, len_u32),
        );
        self.write_slot_word(slot.saturating_add(1), timestamp_ns);
        for w in 0..payload_words {
            self.write_slot_word(slot.saturating_add(2).saturating_add(w), 0);
        }
        let byte_start = slot.saturating_add(2).saturating_mul(8);
        for (dst, &src) in self.bytes.iter_mut().skip(byte_start).zip(payload.iter()) {
            *dst = src;
        }
        Ok(())
    }
}

/// Phase boundary direction (`Begin` vs `End`) for [`DomainEventRing::emit_phase`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhaseEdge {
    /// Entering a runtime phase (`EVENT_KIND_BEGIN`).
    Begin,
    /// Exiting a runtime phase (`EVENT_KIND_END`).
    End,
}

/// Packs a 64-bit event header word without `as` casts.
///
/// # Arguments
/// * `ev_words` - Total words in the frame (`2..=1023`).
/// * `kind` - 4-bit event kind (`0..=15`).
/// * `sub_id` - 20-bit sub-identifier.
/// * `low_arg` - 30-bit immediate/length argument.
///
/// # Returns
/// Packed 64-bit header word.
#[must_use]
pub fn emit_header_checked(ev_words: usize, kind: u8, sub_id: u32, low_arg: u32) -> u64 {
    let w = u64::try_from(ev_words & 0x3FF).unwrap_or(0) << 54;
    let k = u64::from(kind & 0x0F) << 50;
    let s = u64::from(sub_id & 0x000F_FFFF) << 30;
    let a = u64::from(low_arg & 0x3FFF_FFFF);
    w | k | s | a
}

/// Writes `word` in little-endian byte order at `buf[byte_ofs .. byte_ofs + 8]`.
///
/// # Arguments
/// * `buf` - Destination byte slice.
/// * `byte_ofs` - Starting byte offset.
/// * `word` - 64-bit word to write.
fn write_le_u64_inbounds(buf: &mut [u8], byte_ofs: usize, word: u64) {
    for (dst, src) in buf.iter_mut().skip(byte_ofs).zip(word.to_le_bytes()) {
        *dst = src;
    }
}

/// Serializes `rings` and `cfg` into an OCaml 5-style `<dir>/<pid>.events` shared-memory ring-directory byte image.
///
/// # Arguments
/// * `rings` - Per-domain [`DomainEventRing`] map.
/// * `default_cap_words` - Default ring capacity in 64-bit words.
/// * `dir_slots` - Number of directory entries reserved (`>= rings.len()`).
/// * `cfg` - Active [`RuntimeEventsEnvConfig`].
///
/// # Returns
/// Little-endian `<pid>.events` shared-memory image ready for [`SharedMmapPort::write_slice`].
#[must_use]
pub fn encode_mmap_events_image(
    rings: &BTreeMap<usize, DomainEventRing>,
    default_cap_words: usize,
    dir_slots: usize,
    cfg: &RuntimeEventsEnvConfig,
) -> Vec<u8> {
    let slots = dir_slots.max(rings.len()).max(1);
    let data_section_ofs =
        EVENTS_MMAP_HEADER_BYTES.saturating_add(slots.saturating_mul(EVENTS_RING_DIR_ENTRY_BYTES));
    let total_ring_bytes: usize = rings.values().map(|r| r.cap_words.saturating_mul(8)).sum();
    let total_len = data_section_ofs.saturating_add(total_ring_bytes);
    let mut image = vec![0_u8; total_len];

    let preserve_u64 = u64::from(cfg.preserve == EventsTeardownPolicy::PreserveFileForPostMortem);
    write_le_u64_inbounds(&mut image, 0, EVENTS_MMAP_FILE_MAGIC);
    write_le_u64_inbounds(&mut image, 8, u64::try_from(slots).unwrap_or(0));
    write_le_u64_inbounds(
        &mut image,
        16,
        u64::try_from(EVENTS_MMAP_HEADER_BYTES).unwrap_or(64),
    );
    write_le_u64_inbounds(
        &mut image,
        24,
        u64::try_from(default_cap_words).unwrap_or(0),
    );
    write_le_u64_inbounds(&mut image, 32, u64::from(cfg.pid));
    write_le_u64_inbounds(&mut image, 40, preserve_u64);
    write_le_u64_inbounds(&mut image, 48, u64::try_from(rings.len()).unwrap_or(0));
    write_le_u64_inbounds(&mut image, 56, u64::try_from(data_section_ofs).unwrap_or(0));

    let mut cur_data_ofs = data_section_ofs;
    for (slot_idx, (&dom_id, ring)) in rings.iter().enumerate() {
        let dir_ofs = EVENTS_MMAP_HEADER_BYTES
            .saturating_add(slot_idx.saturating_mul(EVENTS_RING_DIR_ENTRY_BYTES));
        write_le_u64_inbounds(&mut image, dir_ofs, 1);
        write_le_u64_inbounds(
            &mut image,
            dir_ofs.saturating_add(8),
            u64::try_from(dom_id).unwrap_or(0),
        );
        write_le_u64_inbounds(
            &mut image,
            dir_ofs.saturating_add(16),
            u64::try_from(ring.cap_words).unwrap_or(0),
        );
        write_le_u64_inbounds(&mut image, dir_ofs.saturating_add(24), ring.tail_word);
        write_le_u64_inbounds(&mut image, dir_ofs.saturating_add(32), ring.head_word);
        write_le_u64_inbounds(
            &mut image,
            dir_ofs.saturating_add(40),
            u64::try_from(cur_data_ofs).unwrap_or(0),
        );
        for (dst, &src) in image.iter_mut().skip(cur_data_ofs).zip(ring.bytes.iter()) {
            *dst = src;
        }
        cur_data_ofs = cur_data_ofs.saturating_add(ring.bytes.len());
    }
    image
}
