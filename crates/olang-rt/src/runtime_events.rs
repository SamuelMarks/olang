// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Clean-room `Runtime_events` shared-memory `<dir>/<pid>.events` ring buffer and cursor reader.
//!
//! Provides per-domain power-of-two ring buffers backed by [`olang_ports::mmap::SharedMmapPort`],
//! environment-variable startup (`OCAML_RUNTIME_EVENTS_START`, `OCAML_RUNTIME_EVENTS_DIR`,
//! `OCAML_RUNTIME_EVENTS_PRESERVE`), `OSEC-2026-25` / `OSEC-2026-26` bounds validation,
//! cross-process `(dir, pid)` cursor attachment, and live GC/domain telemetry emitters.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use olang_error::{OlangError, OlangResult};
use olang_ports::fs::{FsPort, StdFs};
#[cfg(not(windows))]
use olang_ports::mmap::PosixMmapAdapter;
#[cfg(windows)]
use olang_ports::mmap::Win32FileMappingAdapter;
use olang_ports::mmap::{
    InMemorySharedMmapDouble, MmapAccessMode, MmapRegionId, SharedMmapInfo, SharedMmapPort,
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
#[must_use]
pub fn monotonic_now_ns() -> u64 {
    static PROCESS_EPOCH: OnceLock<Instant> = OnceLock::new();
    let elapsed = PROCESS_EPOCH.get_or_init(Instant::now).elapsed().as_nanos();
    u64::try_from(elapsed).unwrap_or(u64::MAX).max(1)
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

/// Zero-copy borrowed view of one domain's ring buffer avoiding `8 MiB` `Vec<u8>` clones during `read_poll`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BorrowedRingView<'a> {
    /// Domain identifier (`>= 0`).
    pub domain_id: usize,
    /// Power-of-two capacity in 64-bit words (`>= 8`).
    pub cap_words: usize,
    /// Oldest retained monotonic word offset (`tail_word <= head_word`).
    pub tail_word: u64,
    /// Next write monotonic word offset (`head_word - tail_word <= cap_words`).
    pub head_word: u64,
    /// Borrowed little-endian ring byte slice (`len >= cap_words * 8`).
    pub payload: &'a [u8],
}

/// Immutable owned snapshot of one domain's ring buffer matching `Runtime_events.ring_view`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RingViewSnapshot {
    /// Domain identifier (`>= 0`).
    pub domain_id: usize,
    /// Power-of-two capacity in 64-bit words (`>= 8`).
    pub cap_words: usize,
    /// Oldest retained monotonic word offset (`tail_word <= head_word`).
    pub tail_word: u64,
    /// Next write monotonic word offset (`head_word - tail_word <= cap_words`).
    pub head_word: u64,
    /// Raw little-endian ring byte buffer (`len == cap_words * 8`).
    pub payload: Vec<u8>,
}

impl RingViewSnapshot {
    /// Borrows this owned snapshot as a zero-copy [`BorrowedRingView`].
    ///
    /// # Returns
    /// Borrowed view over `self.payload`.
    #[must_use]
    pub fn as_borrowed(&self) -> BorrowedRingView<'_> {
        BorrowedRingView {
            domain_id: self.domain_id,
            cap_words: self.cap_words,
            tail_word: self.tail_word,
            head_word: self.head_word,
            payload: &self.payload,
        }
    }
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

/// Validates a [`BorrowedRingView`] against **OCaml 5.5.2 `OSEC-2026-25`** geometry and cursor bounds.
///
/// # Arguments
/// * `view` - Candidate [`BorrowedRingView`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `cap_words` is not a valid power of two, `payload` is undersized,
/// `tail_word > head_word`, or `head_word - tail_word > cap_words`.
pub fn validate_borrowed_ring_view(view: &BorrowedRingView<'_>) -> OlangResult<()> {
    if !(MIN_RING_WORDS..=MAX_RING_WORDS).contains(&view.cap_words)
        || !view.cap_words.is_power_of_two()
    {
        return Err(OlangError::RuntimeFault {
            subsystem: "runtime-events",
            reason: format!("invalid ring cap_words={} (OSEC-2026-25)", view.cap_words),
        });
    }
    let req_bytes = view.cap_words.saturating_mul(8);
    if view.payload.len() < req_bytes {
        return Err(OlangError::RuntimeFault {
            subsystem: "runtime-events",
            reason: format!(
                "undersized ring payload {} < {req_bytes} (OSEC-2026-25)",
                view.payload.len()
            ),
        });
    }
    let cap_u64 = u64::try_from(view.cap_words).unwrap_or(0);
    if view.tail_word > view.head_word || view.head_word.saturating_sub(view.tail_word) > cap_u64 {
        return Err(OlangError::RuntimeFault {
            subsystem: "runtime-events",
            reason: format!(
                "corrupted ring cursors tail={} head={} cap={} (OSEC-2026-25)",
                view.tail_word, view.head_word, view.cap_words
            ),
        });
    }
    Ok(())
}

/// Validates a [`RingViewSnapshot`] against **OCaml 5.5.2 `OSEC-2026-25`** geometry and cursor bounds.
///
/// # Arguments
/// * `view` - Candidate [`RingViewSnapshot`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on invalid ring geometry or cursors.
pub fn validate_ring_view(view: &RingViewSnapshot) -> OlangResult<()> {
    validate_borrowed_ring_view(&view.as_borrowed())
}

/// Reads a little-endian `u64` from `buf[byte_ofs .. byte_ofs + 8]`.
///
/// # Arguments
/// * `buf` - Source byte slice.
/// * `byte_ofs` - Starting byte offset.
///
/// # Returns
/// Decoded 64-bit little-endian integer (`0` if out of bounds).
fn read_le_u64_inbounds(buf: &[u8], byte_ofs: usize) -> u64 {
    buf.get(byte_ofs..)
        .and_then(<[u8]>::first_chunk::<8>)
        .copied()
        .map_or(0, u64::from_le_bytes)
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

/// Decodes one validated non-wrap event frame from `frame_slice`.
///
/// # Arguments
/// * `domain_id` - Owning domain identifier.
/// * `frame_slice` - Contiguous frame byte slice (`len == ev_words * 8`).
/// * `hdr` - Packed 64-bit header word.
/// * `timestamp_ns` - Monotonic nanosecond timestamp from word `1`.
///
/// # Returns
/// `Ok(Some(event))` for recognized frames, `Ok(None)` for unknown/reserved ordinals.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if a `User` payload exceeds `frame_slice` (`OSEC-2026-25`).
fn decode_ring_frame(
    domain_id: usize,
    frame_slice: &[u8],
    hdr: u64,
    timestamp_ns: u64,
) -> OlangResult<Option<DecodedRuntimeEvent>> {
    let ev_words = usize::try_from(hdr >> 54).unwrap_or(0);
    let ev_kind = u8::try_from((hdr >> 50) & 0x0F).unwrap_or(0);
    let sub_id = u32::try_from((hdr >> 30) & 0x000F_FFFF).unwrap_or(0);
    let low_arg = u32::try_from(hdr & 0x3FFF_FFFF).unwrap_or(0);

    match ev_kind {
        EVENT_KIND_LIFECYCLE => {
            Ok(
                LifecycleKind::from_sub_id(sub_id).map(|kind| DecodedRuntimeEvent::Lifecycle {
                    domain_id,
                    timestamp_ns,
                    kind,
                    argument: (low_arg != 0).then_some(low_arg),
                }),
            )
        }
        EVENT_KIND_BEGIN => Ok((sub_id <= MAX_PHASE_ORDINAL).then_some(
            DecodedRuntimeEvent::PhaseBegin {
                domain_id,
                timestamp_ns,
                phase_ordinal: sub_id,
            },
        )),
        EVENT_KIND_END => Ok((sub_id <= MAX_PHASE_ORDINAL).then_some(
            DecodedRuntimeEvent::PhaseEnd {
                domain_id,
                timestamp_ns,
                phase_ordinal: sub_id,
            },
        )),
        EVENT_KIND_COUNTER => {
            if sub_id > MAX_COUNTER_ORDINAL {
                return Ok(None);
            }
            let value = if ev_words >= 3 {
                read_le_u64_inbounds(frame_slice, 16)
            } else {
                u64::from(low_arg)
            };
            Ok(Some(DecodedRuntimeEvent::Counter {
                domain_id,
                timestamp_ns,
                counter_ordinal: sub_id,
                value,
            }))
        }
        EVENT_KIND_ALLOC => {
            let count = ev_words.saturating_sub(2);
            let mut buckets = Vec::with_capacity(count);
            for k in 0..count {
                buckets.push(read_le_u64_inbounds(
                    frame_slice,
                    16usize.saturating_add(k.saturating_mul(8)),
                ));
            }
            Ok(Some(DecodedRuntimeEvent::Alloc {
                domain_id,
                timestamp_ns,
                buckets,
            }))
        }
        EVENT_KIND_USER => {
            let payload_len = usize::try_from(low_arg).unwrap_or(0);
            let end = 16usize.saturating_add(payload_len);
            let Some(slice) = frame_slice
                .get(16..end)
                .filter(|s| s.len() <= MAX_USER_PAYLOAD_BYTES)
            else {
                return Err(OlangError::RuntimeFault {
                    subsystem: "runtime-events",
                    reason: format!(
                        "user payload length {payload_len} exceeds frame_bytes {} (OSEC-2026-25)",
                        frame_slice.len()
                    ),
                });
            };
            Ok(Some(DecodedRuntimeEvent::User {
                domain_id,
                timestamp_ns,
                event_id: sub_id,
                payload: slice.to_vec(),
            }))
        }
        _ => Ok(None),
    }
}

/// Polls up to `max_events` from a zero-copy [`BorrowedRingView`] starting at `*cursor_word`,
/// enforcing **OCaml 5.5.2 `OSEC-2026-25` & `OSEC-2026-26`** bounds and monotonic cursor advance.
///
/// # Arguments
/// * `view` - Borrowed ring slice to consume without cloning `Vec<u8>`.
/// * `cursor_word` - Mutable consumer word cursor for `view.domain_id`.
/// * `max_events` - Optional event budget (`None` uses `view.cap_words`).
/// * `out_events` - Destination vector receiving decoded events.
///
/// # Returns
/// Number of non-padding events consumed.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on malformed geometry, cursor inversion, or truncated frames.
pub fn poll_borrowed_ring_slice(
    view: &BorrowedRingView<'_>,
    cursor_word: &mut u64,
    max_events: Option<usize>,
    out_events: &mut Vec<DecodedRuntimeEvent>,
) -> OlangResult<usize> {
    validate_borrowed_ring_view(view)?;
    let budget = max_events.unwrap_or(view.cap_words).min(view.cap_words);
    if budget == 0 {
        return Ok(0);
    }
    if *cursor_word > view.head_word {
        return Err(OlangError::RuntimeFault {
            subsystem: "runtime-events",
            reason: format!(
                "consumer cursor {} ahead of producer head {} (OSEC-2026-26)",
                *cursor_word, view.head_word
            ),
        });
    }
    if *cursor_word < view.tail_word {
        let lost_words = view.tail_word.saturating_sub(*cursor_word);
        out_events.push(DecodedRuntimeEvent::LostEvents {
            domain_id: view.domain_id,
            lost_words,
        });
        *cursor_word = view.tail_word;
    }

    let mask_u64 = u64::try_from(view.cap_words.saturating_sub(1)).unwrap_or(0);
    let ring_bytes = view.cap_words.saturating_mul(8);
    let ring_slice = view.payload.get(..ring_bytes).unwrap_or(view.payload);
    let mut consumed = 0_usize;

    while consumed < budget && *cursor_word < view.head_word {
        let rem_words = view.head_word.saturating_sub(*cursor_word);
        if rem_words < 2 {
            return Err(OlangError::RuntimeFault {
                subsystem: "runtime-events",
                reason: String::from("truncated trailing 1-word fragment in ring (OSEC-2026-26)"),
            });
        }
        let slot_idx = usize::try_from(*cursor_word & mask_u64).unwrap_or(0);
        let byte_ofs = slot_idx.saturating_mul(8);
        let Some(hdr_slice) = ring_slice.get(byte_ofs..byte_ofs.saturating_add(16)) else {
            return Err(OlangError::RuntimeFault {
                subsystem: "runtime-events",
                reason: String::from("event header crosses physical ring end (OSEC-2026-25)"),
            });
        };
        let hdr = read_le_u64_inbounds(hdr_slice, 0);
        let ts = read_le_u64_inbounds(hdr_slice, 8);
        let ev_words = usize::try_from(hdr >> 54).unwrap_or(0);
        let ev_words_u64 = u64::try_from(ev_words).unwrap_or(0);
        let ev_kind = u8::try_from((hdr >> 50) & 0x0F).unwrap_or(0);

        if ev_words < 2 || ev_words_u64 > rem_words {
            return Err(OlangError::RuntimeFault {
                subsystem: "runtime-events",
                reason: format!(
                    "invalid or non-advancing event ev_words={ev_words} rem={rem_words} (OSEC-2026-26)"
                ),
            });
        }
        let frame_bytes = ev_words.saturating_mul(8);
        let Some(frame_slice) = ring_slice.get(byte_ofs..byte_ofs.saturating_add(frame_bytes))
        else {
            return Err(OlangError::RuntimeFault {
                subsystem: "runtime-events",
                reason: String::from("event frame straddles physical ring boundary (OSEC-2026-25)"),
            });
        };

        if ev_kind != EVENT_KIND_WRAP
            && let Some(ev) = decode_ring_frame(view.domain_id, frame_slice, hdr, ts)?
        {
            out_events.push(ev);
            consumed = consumed.saturating_add(1);
        }
        *cursor_word = cursor_word.saturating_add(ev_words_u64);
    }
    Ok(consumed)
}

/// Polls up to `max_events` from `view` starting at `*cursor_word`.
///
/// # Arguments
/// * `view` - Ring snapshot to consume.
/// * `cursor_word` - Mutable consumer word cursor for `view.domain_id`.
/// * `max_events` - Maximum non-padding events to decode (`None` uses `view.cap_words`).
/// * `out_events` - Output vector receiving decoded events.
///
/// # Returns
/// Count of decoded events appended (excluding `LostEvents` and `KIND_WRAP` padding records).
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on malformed ring geometry or frames (`OSEC-2026-25`, `OSEC-2026-26`).
pub fn poll_ring_slice(
    view: &RingViewSnapshot,
    cursor_word: &mut u64,
    max_events: Option<usize>,
    out_events: &mut Vec<DecodedRuntimeEvent>,
) -> OlangResult<usize> {
    poll_borrowed_ring_slice(&view.as_borrowed(), cursor_word, max_events, out_events)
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

/// Decodes and validates zero-copy [`BorrowedRingView`] slices from a `<dir>/<pid>.events` shared-memory image.
///
/// # Arguments
/// * `image` - Raw `<pid>.events` mapped file bytes.
///
/// # Returns
/// Vector of validated [`BorrowedRingView`] entries ordered by ring-directory slot.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if magic, directory bounds, or ring payload offsets are malformed (`OSEC-2026-25`).
pub fn decode_mmap_events_views(image: &[u8]) -> OlangResult<Vec<BorrowedRingView<'_>>> {
    if image.len() < EVENTS_MMAP_HEADER_BYTES {
        return Err(OlangError::RuntimeFault {
            subsystem: "runtime-events",
            reason: format!(
                "truncated <pid>.events header {} < {EVENTS_MMAP_HEADER_BYTES} (OSEC-2026-25)",
                image.len()
            ),
        });
    }
    let magic = read_le_u64_inbounds(image, 0);
    if magic != EVENTS_MMAP_FILE_MAGIC {
        return Err(OlangError::RuntimeFault {
            subsystem: "runtime-events",
            reason: format!("invalid <pid>.events magic {magic:#x} (OSEC-2026-25)"),
        });
    }
    let dir_slots = usize::try_from(read_le_u64_inbounds(image, 8)).unwrap_or(0);
    let dir_base = usize::try_from(read_le_u64_inbounds(image, 16)).unwrap_or(0);
    let dir_end = dir_slots
        .checked_mul(EVENTS_RING_DIR_ENTRY_BYTES)
        .and_then(|n| dir_base.checked_add(n))
        .ok_or_else(|| OlangError::RuntimeFault {
            subsystem: "runtime-events",
            reason: String::from("<pid>.events directory size overflow (OSEC-2026-25)"),
        })?;
    if dir_base < EVENTS_MMAP_HEADER_BYTES || dir_end > image.len() {
        return Err(OlangError::RuntimeFault {
            subsystem: "runtime-events",
            reason: format!(
                "<pid>.events directory {dir_base}..{dir_end} out of bounds {} (OSEC-2026-25)",
                image.len()
            ),
        });
    }
    let mut views = Vec::new();
    for slot_idx in 0..dir_slots {
        let entry_ofs =
            dir_base.saturating_add(slot_idx.saturating_mul(EVENTS_RING_DIR_ENTRY_BYTES));
        let occupied = read_le_u64_inbounds(image, entry_ofs);
        if occupied == 0 {
            continue;
        }
        let dom_id =
            usize::try_from(read_le_u64_inbounds(image, entry_ofs.saturating_add(8))).unwrap_or(0);
        let cap_words =
            usize::try_from(read_le_u64_inbounds(image, entry_ofs.saturating_add(16))).unwrap_or(0);
        let tail_word = read_le_u64_inbounds(image, entry_ofs.saturating_add(24));
        let head_word = read_le_u64_inbounds(image, entry_ofs.saturating_add(32));
        let data_ofs =
            usize::try_from(read_le_u64_inbounds(image, entry_ofs.saturating_add(40))).unwrap_or(0);
        let data_bytes = cap_words.saturating_mul(8);
        let Some(end_ofs) = data_ofs.checked_add(data_bytes) else {
            return Err(OlangError::RuntimeFault {
                subsystem: "runtime-events",
                reason: String::from("<pid>.events ring data offset overflow (OSEC-2026-25)"),
            });
        };
        let Some(payload) = image.get(data_ofs..end_ofs) else {
            return Err(OlangError::RuntimeFault {
                subsystem: "runtime-events",
                reason: format!(
                    "<pid>.events ring data {data_ofs}..{end_ofs} exceeds file len {} (OSEC-2026-25)",
                    image.len()
                ),
            });
        };
        let view = BorrowedRingView {
            domain_id: dom_id,
            cap_words,
            tail_word,
            head_word,
            payload,
        };
        validate_borrowed_ring_view(&view)?;
        views.push(view);
    }
    Ok(views)
}

/// Active producer `<dir>/<pid>.events` shared-memory mapping state owned by [`RuntimeEventsHub`].
#[derive(Debug)]
struct ProducerMmapState {
    /// Active environment/path/preserve configuration.
    config: RuntimeEventsEnvConfig,
    /// Reserved directory slot count in the mapped `<pid>.events` file.
    dir_slots: usize,
    /// Currently mapped region handle (`None` before `start`).
    region: Option<(MmapRegionId, usize, PathBuf)>,
    /// Set `true` when in-memory ring writes have not yet been flushed to `region`.
    dirty: bool,
}

/// Read-only external `<dir>/<pid>.events` attachment owned by an external [`CursorId`].
#[derive(Clone, Debug)]
struct ExternalCursorAttachment {
    /// Attached read-only [`MmapRegionId`].
    region_id: MmapRegionId,
    /// Mapped byte length at attach time.
    byte_len: usize,
    /// Resolved `<dir>/<pid>.events` path.
    path: PathBuf,
}

/// Opaque cursor handle ID managed by [`RuntimeEventsHub`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CursorId(pub u64);

/// Multi-domain `Runtime_events` coordinator managing per-domain rings, `<pid>.events` mmap backing, and cursors.
#[derive(Debug)]
pub struct RuntimeEventsHub {
    /// Default ring capacity in words for newly spawned domains.
    default_cap_words: usize,
    /// Global recording state.
    status: RingStatus,
    /// Per-domain event rings keyed by `domain_id`.
    rings: BTreeMap<usize, DomainEventRing>,
    /// Live consumer cursors mapping `CursorId -> (domain_id -> next_word)`.
    cursors: BTreeMap<CursorId, BTreeMap<usize, u64>>,
    /// External `<dir>/<pid>.events` read-only cursor attachments.
    external_cursors: BTreeMap<CursorId, ExternalCursorAttachment>,
    /// Optional shared-memory `<pid>.events` backend (`Posix` / `Win32` / `InMemory`).
    mmap_backend: Option<EventsMmapBackend>,
    /// Optional producer `<dir>/<pid>.events` mapping configuration and region state.
    producer_mmap: Option<ProducerMmapState>,
    /// Monotonic allocator for [`CursorId`].
    next_cursor_id: u64,
}

impl RuntimeEventsHub {
    /// Constructs a stopped [`RuntimeEventsHub`] with a 1024-word default ring capacity.
    ///
    /// # Returns
    /// Stopped [`RuntimeEventsHub`].
    #[must_use]
    pub const fn with_default_capacity() -> Self {
        Self {
            default_cap_words: 1024,
            status: RingStatus::Stopped,
            rings: BTreeMap::new(),
            cursors: BTreeMap::new(),
            external_cursors: BTreeMap::new(),
            mmap_backend: None,
            producer_mmap: None,
            next_cursor_id: 1,
        }
    }

    /// Creates an initially stopped [`RuntimeEventsHub`] with validated `default_cap_words`.
    ///
    /// # Arguments
    /// * `default_cap_words` - Power-of-two capacity in `[MIN_RING_WORDS, MAX_RING_WORDS]`.
    ///
    /// # Returns
    /// Stopped [`RuntimeEventsHub`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `default_cap_words` is invalid (`OSEC-2026-25`).
    pub fn new(default_cap_words: usize) -> OlangResult<Self> {
        let _ = DomainEventRing::new(0, default_cap_words)?;
        Ok(Self {
            default_cap_words,
            status: RingStatus::Stopped,
            rings: BTreeMap::new(),
            cursors: BTreeMap::new(),
            external_cursors: BTreeMap::new(),
            mmap_backend: None,
            producer_mmap: None,
            next_cursor_id: 1,
        })
    }

    /// Returns the current hub [`RingStatus`].
    ///
    /// # Returns
    /// Current [`RingStatus`].
    #[must_use]
    pub const fn status(&self) -> RingStatus {
        self.status
    }

    /// Configures the [`EventsMmapBackend`] and [`RuntimeEventsEnvConfig`] backing `<dir>/<pid>.events`,
    /// auto-starting immediately if `config.startup == EventsStartupPolicy::AutoStartOnInit`.
    ///
    /// # Arguments
    /// * `backend` - [`EventsMmapBackend`] (`Posix`, `Win32`, or `InMemory`).
    /// * `config` - [`RuntimeEventsEnvConfig`] specifying `<dir>/<pid>.events` and preserve policy.
    /// * `timestamp_ns` - Timestamp used if `AutoStartOnInit` starts recording immediately.
    ///
    /// # Errors
    /// Returns [`OlangError`] if `AutoStartOnInit` fails to create and map `<dir>/<pid>.events`.
    pub fn configure_mmap(
        &mut self,
        backend: EventsMmapBackend,
        config: RuntimeEventsEnvConfig,
        timestamp_ns: u64,
    ) -> OlangResult<()> {
        let auto_start = config.startup == EventsStartupPolicy::AutoStartOnInit;
        self.mmap_backend = Some(backend);
        self.producer_mmap = Some(ProducerMmapState {
            config,
            dir_slots: INITIAL_MMAP_DIR_SLOTS,
            region: None,
            dirty: false,
        });
        if auto_start {
            self.start(timestamp_ns)?;
        }
        Ok(())
    }

    /// Ensures a default host OS [`EventsMmapBackend`] and [`RuntimeEventsEnvConfig::from_process_env`]
    /// are installed prior to `Runtime_events.start`.
    pub fn ensure_host_mmap_configured(&mut self) {
        if self.mmap_backend.is_none() {
            self.mmap_backend = Some(EventsMmapBackend::host_default());
        }
        if self.producer_mmap.is_none() {
            self.producer_mmap = Some(ProducerMmapState {
                config: RuntimeEventsEnvConfig::from_process_env(),
                dir_slots: INITIAL_MMAP_DIR_SLOTS,
                region: None,
                dirty: false,
            });
        }
    }

    /// Returns the active `<dir>/<pid>.events` path when the producer shared-memory ring is mapped.
    ///
    /// # Returns
    /// `Some(&Path)` when mapped, or `None` when stopped/unmapped.
    #[must_use]
    pub fn active_mmap_path(&self) -> Option<&Path> {
        self.producer_mmap
            .as_ref()
            .and_then(|st| st.region.as_ref().map(|(_, _, p)| p.as_path()))
    }

    /// Borrows the configured [`EventsMmapBackend`], if present.
    ///
    /// # Returns
    /// `Option<&EventsMmapBackend>`.
    #[must_use]
    pub const fn mmap_backend(&self) -> Option<&EventsMmapBackend> {
        self.mmap_backend.as_ref()
    }

    /// Flushes the current ring directory and domain ring buffers into the mapped `<dir>/<pid>.events` region.
    ///
    /// Creates the mapping on first call after `start`, or resizes it via [`SharedMmapPort::resize_mapping`]
    /// when new domain rings grow the image.
    ///
    /// # Errors
    /// Returns [`OlangError`] on `SharedMmapPort` map, resize, write, or flush failure.
    pub fn sync_mmap(&mut self) -> OlangResult<()> {
        let (Some(backend), Some(st)) = (&self.mmap_backend, &mut self.producer_mmap) else {
            return Ok(());
        };
        if self.rings.len() > st.dir_slots {
            st.dir_slots = self.rings.len().next_power_of_two();
        }
        let image = encode_mmap_events_image(
            &self.rings,
            self.default_cap_words,
            st.dir_slots,
            &st.config,
        );
        let region_id = if let Some((rid, cur_len, _)) = &mut st.region {
            if image.len() != *cur_len {
                backend.resize_mapping(*rid, image.len())?;
                *cur_len = image.len();
            }
            *rid
        } else {
            let path = st.config.events_file_path();
            let info =
                backend.create_and_map(&path, image.len(), MmapAccessMode::ReadWriteShared)?;
            st.region = Some((info.region_id, info.byte_len, info.path));
            info.region_id
        };
        backend.write_slice(region_id, 0, &image)?;
        backend.flush_mapping(region_id)?;
        st.dirty = false;
        Ok(())
    }

    /// Flushes dirty ring mutations to `<dir>/<pid>.events` if `dirty` is set.
    ///
    /// # Errors
    /// Returns [`OlangError`] if [`Self::sync_mmap`] fails.
    pub fn sync_mmap_if_dirty(&mut self) -> OlangResult<()> {
        let is_dirty = self.producer_mmap.as_ref().is_some_and(|st| st.dirty);
        if is_dirty {
            self.sync_mmap()?;
        }
        Ok(())
    }

    /// Marks the producer `<dir>/<pid>.events` mapping dirty after an in-memory event emission.
    const fn mark_mmap_dirty(&mut self) {
        if let Some(st) = &mut self.producer_mmap {
            st.dirty = true;
        }
    }

    /// Unmaps the active producer `<dir>/<pid>.events` region and unlinks it when `RemoveOnCleanExit` is set.
    fn release_producer_mmap_region(&mut self) {
        let maybe_release = self
            .mmap_backend
            .as_ref()
            .zip(self.producer_mmap.as_mut())
            .and_then(|(backend, st)| {
                st.dirty = false;
                st.region
                    .take()
                    .map(|(rid, _, path)| (backend, rid, path, st.config.preserve))
            });
        if let Some((backend, rid, path, preserve)) = maybe_release {
            let _ = backend.unmap(rid);
            if preserve == EventsTeardownPolicy::RemoveOnCleanExit {
                backend.remove_backing_file_if_host(&path);
            }
        }
    }

    /// Starts ring recording (`Runtime_events.start`), creating domain `0`'s ring and syncing `<dir>/<pid>.events`.
    ///
    /// # Arguments
    /// * `timestamp_ns` - Startup timestamp.
    ///
    /// # Errors
    /// Returns [`OlangError`] on ring or `<pid>.events` mmap initialization failure.
    pub fn start(&mut self, timestamp_ns: u64) -> OlangResult<()> {
        self.status = RingStatus::Active;
        if !self.rings.contains_key(&0) {
            self.rings
                .insert(0, DomainEventRing::new(0, self.default_cap_words)?);
        }
        for ring in self.rings.values_mut() {
            ring.set_status(RingStatus::Active);
            ring.emit_lifecycle(timestamp_ns, LifecycleKind::RingStart, None)?;
        }
        self.sync_mmap()
    }

    /// Pauses all domain rings (`Runtime_events.pause`) and flushes `<dir>/<pid>.events`.
    ///
    /// # Arguments
    /// * `timestamp_ns` - Pause timestamp.
    ///
    /// # Errors
    /// Returns [`OlangError`] if lifecycle emission or mmap sync fails.
    pub fn pause(&mut self, timestamp_ns: u64) -> OlangResult<()> {
        if self.status == RingStatus::Active {
            for ring in self.rings.values_mut() {
                ring.emit_lifecycle(timestamp_ns, LifecycleKind::RingPause, None)?;
                ring.set_status(RingStatus::Paused);
            }
            self.status = RingStatus::Paused;
            self.sync_mmap()?;
        }
        Ok(())
    }

    /// Resumes paused domain rings (`Runtime_events.resume`) and flushes `<dir>/<pid>.events`.
    ///
    /// # Arguments
    /// * `timestamp_ns` - Resume timestamp.
    ///
    /// # Errors
    /// Returns [`OlangError`] if lifecycle emission or mmap sync fails.
    pub fn resume(&mut self, timestamp_ns: u64) -> OlangResult<()> {
        if self.status == RingStatus::Paused {
            self.status = RingStatus::Active;
            for ring in self.rings.values_mut() {
                ring.set_status(RingStatus::Active);
                ring.emit_lifecycle(timestamp_ns, LifecycleKind::RingResume, None)?;
            }
            self.sync_mmap()?;
        }
        Ok(())
    }

    /// Stops ring recording, emits `EV_RING_STOP`, unmaps `<dir>/<pid>.events`, and honors `OCAML_RUNTIME_EVENTS_PRESERVE`.
    ///
    /// # Arguments
    /// * `timestamp_ns` - Shutdown timestamp.
    ///
    /// # Errors
    /// Returns [`OlangError`] if flushing a preserved `<pid>.events` mapping fails.
    pub fn stop_and_cleanup(&mut self, timestamp_ns: u64) -> OlangResult<()> {
        if self.status != RingStatus::Stopped {
            for ring in self.rings.values_mut() {
                ring.set_status(RingStatus::Active);
                ring.emit_lifecycle(timestamp_ns, LifecycleKind::RingStop, None)?;
                ring.set_status(RingStatus::Stopped);
            }
            self.status = RingStatus::Stopped;
            self.mark_mmap_dirty();
        }
        let preserve = self
            .producer_mmap
            .as_ref()
            .map_or(EventsTeardownPolicy::RemoveOnCleanExit, |st| {
                st.config.preserve
            });
        if preserve == EventsTeardownPolicy::PreserveFileForPostMortem {
            self.sync_mmap_if_dirty()?;
        }
        self.release_producer_mmap_region();
        Ok(())
    }

    /// Returns a mutable reference to `domain_id`'s ring, lazily creating it when active/paused.
    ///
    /// # Arguments
    /// * `domain_id` - Domain identifier.
    ///
    /// # Returns
    /// Mutable reference to [`DomainEventRing`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if the hub has not been started yet.
    pub fn domain_ring_mut(&mut self, domain_id: usize) -> OlangResult<&mut DomainEventRing> {
        if self.status == RingStatus::Stopped {
            return Err(OlangError::RuntimeFault {
                subsystem: "runtime-events",
                reason: String::from("Runtime_events has not been started"),
            });
        }
        self.mark_mmap_dirty();
        let cur_status = self.status;
        let cap = self.default_cap_words;
        match self.rings.entry(domain_id) {
            std::collections::btree_map::Entry::Occupied(occ) => Ok(occ.into_mut()),
            std::collections::btree_map::Entry::Vacant(vac) => {
                let mut ring = DomainEventRing::new(domain_id, cap)?;
                ring.set_status(cur_status);
                Ok(vac.insert(ring))
            }
        }
    }

    /// Emits a typed [`RuntimePhase`] `Begin` or `End` event on `domain_id` when active.
    ///
    /// # Arguments
    /// * `domain_id` - Emitting domain identifier.
    /// * `timestamp_ns` - Monotonic timestamp.
    /// * `edge` - [`PhaseEdge::Begin`] or [`PhaseEdge::End`].
    /// * `phase` - [`RuntimePhase`] variant.
    ///
    /// # Errors
    /// Returns [`OlangError`] if the hub is stopped or reservation fails.
    pub fn record_runtime_phase(
        &mut self,
        domain_id: usize,
        timestamp_ns: u64,
        edge: PhaseEdge,
        phase: RuntimePhase,
    ) -> OlangResult<()> {
        self.domain_ring_mut(domain_id)?
            .emit_phase(timestamp_ns, edge, phase.to_ordinal())
    }

    /// Emits a typed [`RuntimeCounter`] sample on `domain_id` when active.
    ///
    /// # Arguments
    /// * `domain_id` - Emitting domain identifier.
    /// * `timestamp_ns` - Monotonic timestamp.
    /// * `counter` - [`RuntimeCounter`] variant.
    /// * `value` - Sampled 64-bit counter value.
    ///
    /// # Errors
    /// Returns [`OlangError`] if the hub is stopped or reservation fails.
    pub fn record_runtime_counter(
        &mut self,
        domain_id: usize,
        timestamp_ns: u64,
        counter: RuntimeCounter,
        value: u64,
    ) -> OlangResult<()> {
        self.domain_ring_mut(domain_id)?
            .emit_counter(timestamp_ns, counter.to_ordinal(), value)
    }

    /// Emits a [`LifecycleKind`] transition (such as `DomainSpawn` or `DomainTerminate`) on `domain_id`.
    ///
    /// # Arguments
    /// * `domain_id` - Emitting domain identifier.
    /// * `timestamp_ns` - Monotonic timestamp.
    /// * `kind` - [`LifecycleKind`].
    /// * `argument` - Optional positive integer payload.
    ///
    /// # Errors
    /// Returns [`OlangError`] if the hub is stopped or reservation fails.
    pub fn record_domain_lifecycle(
        &mut self,
        domain_id: usize,
        timestamp_ns: u64,
        kind: LifecycleKind,
        argument: Option<u32>,
    ) -> OlangResult<()> {
        self.domain_ring_mut(domain_id)?
            .emit_lifecycle(timestamp_ns, kind, argument)
    }

    /// Allocates an in-process consumer [`CursorId`] (`Runtime_events.create_cursor None`).
    ///
    /// # Returns
    /// Fresh [`CursorId`].
    pub fn create_cursor(&mut self) -> CursorId {
        let id = CursorId(self.next_cursor_id);
        self.next_cursor_id = self.next_cursor_id.saturating_add(1);
        let mut init_positions = BTreeMap::new();
        for (&dom_id, ring) in &self.rings {
            init_positions.insert(dom_id, ring.tail_word);
        }
        self.cursors.insert(id, init_positions);
        id
    }

    /// Attaches a cross-process / external read-only consumer cursor to `<dir>/<pid>.events`
    /// (`Runtime_events.create_cursor (Some (dir, pid))`).
    ///
    /// # Arguments
    /// * `dir` - Directory containing `<pid>.events`.
    /// * `pid` - Target process identifier.
    ///
    /// # Returns
    /// Fresh [`CursorId`] backed by a read-only [`SharedMmapPort`] region.
    ///
    /// # Errors
    /// Returns [`OlangError`] if `<dir>/<pid>.events` does not exist, fails to map, or has an invalid header.
    pub fn create_external_cursor(&mut self, dir: &Path, pid: u32) -> OlangResult<CursorId> {
        self.ensure_host_mmap_configured();
        self.sync_mmap_if_dirty()?;
        let path = events_path_for_dir_and_pid(dir, pid);
        let backend = self
            .mmap_backend
            .get_or_insert_with(EventsMmapBackend::host_default);
        let info = backend.attach_existing(&path, MmapAccessMode::ReadOnly)?;
        let raw_bytes = backend.read_slice(info.region_id, 0, info.byte_len)?;
        let views = match decode_mmap_events_views(&raw_bytes) {
            Ok(v) => v,
            Err(err) => {
                let _ = backend.unmap(info.region_id);
                return Err(err);
            }
        };
        let mut init_positions = BTreeMap::new();
        for v in &views {
            init_positions.insert(v.domain_id, v.tail_word);
        }
        let id = CursorId(self.next_cursor_id);
        self.next_cursor_id = self.next_cursor_id.saturating_add(1);
        self.cursors.insert(id, init_positions);
        self.external_cursors.insert(
            id,
            ExternalCursorAttachment {
                region_id: info.region_id,
                byte_len: info.byte_len,
                path: info.path,
            },
        );
        Ok(id)
    }

    /// Frees a consumer [`CursorId`] (`Runtime_events.free_cursor`), unmapping any external `<pid>.events` view.
    ///
    /// # Arguments
    /// * `cursor` - [`CursorId`] to release.
    pub fn free_cursor(&mut self, cursor: CursorId) {
        self.cursors.remove(&cursor);
        let backend = &self.mmap_backend;
        let _ = self
            .external_cursors
            .remove(&cursor)
            .zip(backend.as_ref())
            .map(|(ext, b)| b.unmap(ext.region_id));
    }

    /// Reads the raw mapped `<pid>.events` bytes for an external cursor, re-attaching if the producer grew the file.
    ///
    /// # Arguments
    /// * `cursor` - Attached external [`CursorId`].
    ///
    /// # Returns
    /// `Ok(Some(image_bytes))` when `cursor` is an external cursor, or `Ok(None)` for in-process cursors.
    ///
    /// # Errors
    /// Returns [`OlangError`] if remapping or reading `<pid>.events` fails.
    fn read_external_cursor_image(&mut self, cursor: CursorId) -> OlangResult<Option<Vec<u8>>> {
        if self.external_cursors.contains_key(&cursor) {
            self.sync_mmap_if_dirty()?;
        }
        let Some(ext) = self.external_cursors.get_mut(&cursor) else {
            return Ok(None);
        };
        let backend = self
            .mmap_backend
            .get_or_insert_with(EventsMmapBackend::host_default);
        let fresh = backend.attach_existing(&ext.path, MmapAccessMode::ReadOnly)?;
        let _ = backend.unmap(ext.region_id);
        ext.region_id = fresh.region_id;
        ext.byte_len = fresh.byte_len;
        backend.read_slice(ext.region_id, 0, ext.byte_len).map(Some)
    }

    /// Snapshots all domain rings visible to `cursor` along with `cursor`'s read position per domain.
    ///
    /// # Arguments
    /// * `cursor` - Live [`CursorId`] (in-process or external `(dir, pid)`).
    ///
    /// # Returns
    /// Vector of `(cursor_word, RingViewSnapshot)` pairs ordered by `domain_id`.
    ///
    /// # Errors
    /// Returns [`OlangError`] if `cursor` is closed or an external `<pid>.events` image is invalid.
    pub fn snapshot_for_cursor(
        &mut self,
        cursor: CursorId,
    ) -> OlangResult<Vec<(u64, RingViewSnapshot)>> {
        if !self.cursors.contains_key(&cursor) {
            return Err(OlangError::RuntimeFault {
                subsystem: "runtime-events",
                reason: format!("Runtime_events cursor {} is closed or invalid", cursor.0),
            });
        }
        if let Some(image) = self.read_external_cursor_image(cursor)? {
            let views = decode_mmap_events_views(&image)?;
            let pos_map = self.cursors.get(&cursor);
            let mut out = Vec::with_capacity(views.len());
            for v in views {
                let cur_pos = pos_map
                    .and_then(|m| m.get(&v.domain_id).copied())
                    .unwrap_or(v.tail_word);
                out.push((
                    cur_pos,
                    RingViewSnapshot {
                        domain_id: v.domain_id,
                        cap_words: v.cap_words,
                        tail_word: v.tail_word,
                        head_word: v.head_word,
                        payload: v.payload.to_vec(),
                    },
                ));
            }
            return Ok(out);
        }
        let pos_map = self.cursors.get(&cursor);
        let mut out = Vec::with_capacity(self.rings.len());
        for (&dom_id, ring) in &self.rings {
            let snap = ring.snapshot();
            let cur_pos = pos_map
                .and_then(|m| m.get(&dom_id).copied())
                .unwrap_or(snap.tail_word);
            out.push((cur_pos, snap));
        }
        Ok(out)
    }

    /// Advances `cursor`'s saved position for `domain_id` monotonically to `new_word`.
    ///
    /// # Arguments
    /// * `cursor` - Live [`CursorId`].
    /// * `domain_id` - Domain identifier.
    /// * `new_word` - Updated monotonic word cursor.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `cursor` is closed or `new_word` regresses (`OSEC-2026-26`).
    pub fn advance_cursor(
        &mut self,
        cursor: CursorId,
        domain_id: usize,
        new_word: u64,
    ) -> OlangResult<()> {
        let Some(pos_map) = self.cursors.get_mut(&cursor) else {
            return Err(OlangError::RuntimeFault {
                subsystem: "runtime-events",
                reason: format!("Runtime_events cursor {} is closed or invalid", cursor.0),
            });
        };
        let prev = pos_map.get(&domain_id).copied().unwrap_or(0);
        if new_word < prev {
            return Err(OlangError::RuntimeFault {
                subsystem: "runtime-events",
                reason: format!(
                    "non-monotonic cursor regression {new_word} < {prev} (OSEC-2026-26)"
                ),
            });
        }
        pos_map.insert(domain_id, new_word);
        Ok(())
    }

    /// Polls all domain rings through `cursor` up to `max_events` per domain (`Runtime_events.read_poll`),
    /// borrowing in-process `&[u8]` ring slices directly without cloning `8 MiB` `Vec<u8>` snapshots!
    ///
    /// # Arguments
    /// * `cursor` - Live [`CursorId`] (in-process or external `(dir, pid)`).
    /// * `max_events` - Optional per-domain event budget.
    /// * `out_events` - Output vector receiving decoded events.
    ///
    /// # Returns
    /// Total count of non-padding events consumed across all domains.
    ///
    /// # Errors
    /// Returns [`OlangError`] if `cursor` is closed or any ring fails `OSEC-2026-25`/`26`.
    pub fn read_poll(
        &mut self,
        cursor: CursorId,
        max_events: Option<usize>,
        out_events: &mut Vec<DecodedRuntimeEvent>,
    ) -> OlangResult<usize> {
        if let Some(image) = self.read_external_cursor_image(cursor)? {
            let views = decode_mmap_events_views(&image)?;
            let mut total = 0_usize;
            for view in views {
                let mut cur_word = self
                    .cursors
                    .get(&cursor)
                    .and_then(|m| m.get(&view.domain_id).copied())
                    .unwrap_or(view.tail_word);
                let n = poll_borrowed_ring_slice(&view, &mut cur_word, max_events, out_events)?;
                self.advance_cursor(cursor, view.domain_id, cur_word)?;
                total = total.saturating_add(n);
            }
            return Ok(total);
        }

        let Some(pos_map) = self.cursors.get_mut(&cursor) else {
            return Err(OlangError::RuntimeFault {
                subsystem: "runtime-events",
                reason: format!("Runtime_events cursor {} is closed or invalid", cursor.0),
            });
        };
        let mut total = 0_usize;
        for (&dom_id, ring) in &self.rings {
            let view = ring.borrowed_view();
            let mut cur_word = pos_map.get(&dom_id).copied().unwrap_or(view.tail_word);
            let n = poll_borrowed_ring_slice(&view, &mut cur_word, max_events, out_events)?;
            pos_map.insert(dom_id, cur_word);
            total = total.saturating_add(n);
        }
        Ok(total)
    }
}

impl Drop for RuntimeEventsHub {
    fn drop(&mut self) {
        if let Some(backend) = &self.mmap_backend {
            for (_, ext) in core::mem::take(&mut self.external_cursors) {
                let _ = backend.unmap(ext.region_id);
            }
        }
        self.release_producer_mmap_region();
    }
}
