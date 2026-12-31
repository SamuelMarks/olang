// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Dense domain bitmask, `RetiredMinorArenaPool`, `ThreadDomainContext`, `TlsDomainExitGuard`, and POSIX/Win32 TLS lifecycle.

use crate::config::{BacktraceRecordingMode, OcamlRunparamConfig};
use crate::domain::{AbiPtr64, CamlDomainState, DomainId};
use crate::gc_major::{DomainMarkStack, DomainSweepCursor};
use crate::gc_minor::{DomainRefTable, MinorGcStats, RememberedSet, is_young_block};
use crate::ports::{ArenaRegion, HostMemoryPort, OsMemoryPort};
use crate::runtime_events::{LifecycleKind, is_runtime_events_active_fast, monotonic_now_ns};
use crate::value::RuntimeValue;
use olang_error::OlangResult;
use olang_types::ocaml_abi::BlockTag;
use std::cell::Cell;
use std::collections::BTreeMap;
#[cfg(any(unix, windows))]
use std::ffi::c_void;
use std::ptr;
#[cfg(any(unix, windows))]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use super::{
    ActiveExnTrap, PooledExnTrap, emit_live_domain_lifecycle_if_active, fiber_engine,
    global_runtime, memprof, query_os_thread_stack_geometry, signals, systhreads,
    with_global_inner_no_poll,
};

/// Monotonic domain ID counter for attached OS / C and `Domain.spawn` threads.
static NEXT_THREAD_DOMAIN_ID: AtomicUsize = AtomicUsize::new(0);

/// Lock-free count of currently attached OS thread domains.
static ACTIVE_THREAD_DOMAIN_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Claims the lowest free dense domain slot index (`0..127`) from a 128-bit occupancy mask.
///
/// # Arguments
/// * `mask` - Mutable 128-bit active domain-index bitmap (`1` = occupied).
///
/// # Returns
/// Claimed dense domain index in `0..=127` (`127` fallback if all `128` slots are occupied).
pub fn alloc_dense_domain_index_from_mask(mask: &mut u128) -> u64 {
    let idx = (!*mask).trailing_zeros();
    if idx < 128 {
        *mask |= 1_u128 << idx;
        u64::from(idx)
    } else {
        127
    }
}

/// Releases dense domain slot `idx` (`0..127`) back into a 128-bit occupancy mask.
///
/// # Arguments
/// * `mask` - Mutable 128-bit active domain-index bitmap.
/// * `idx` - Dense domain index previously returned by [`alloc_dense_domain_index_from_mask`].
pub fn free_dense_domain_index_in_mask(mask: &mut u128, idx: u64) {
    if let Ok(bit) = u32::try_from(idx)
        && bit < 128
    {
        *mask &= !(1_u128 << bit);
    }
}

/// Returns the process-wide 128-bit reusable dense domain-index occupancy bitmap.
///
/// # Returns
/// Static mutex-guarded `u128` slot mask.
fn dense_domain_index_bitmap() -> &'static Mutex<u128> {
    static MASK: OnceLock<Mutex<u128>> = OnceLock::new();
    MASK.get_or_init(|| Mutex::new(0))
}

/// Allocates a dense reusable domain slot index in `0..Max_domains` (`0..128`).
///
/// # Returns
/// Dense domain index in `0..=127`.
fn alloc_dense_domain_index() -> u64 {
    let mut guard = dense_domain_index_bitmap()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    alloc_dense_domain_index_from_mask(&mut guard)
}

/// Releases a dense domain slot index back to the reusable `0..Max_domains` pool on domain exit.
///
/// # Arguments
/// * `idx` - Dense domain index to release.
fn free_dense_domain_index(idx: u64) {
    let mut guard = dense_domain_index_bitmap()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    free_dense_domain_index_in_mask(&mut guard, idx);
}

/// Lock-free lower bounding address across all active domain minor nurseries (`usize::MAX` when none).
static GLOBAL_YOUNG_MIN_ADDR: AtomicUsize = AtomicUsize::new(usize::MAX);

/// Lock-free upper bounding address across all active domain minor nurseries (`0` when none).
static GLOBAL_YOUNG_MAX_ADDR: AtomicUsize = AtomicUsize::new(0);

/// Reader-writer map of active domain nursery `[young_start, young_end)` spans (mutated only on spawn/exit).
///
/// # Returns
/// Static `RwLock`-guarded map from `domain_id` to `(young_start, young_end)`.
pub(super) fn active_nursery_spans() -> &'static RwLock<BTreeMap<usize, (usize, usize)>> {
    static SPANS: OnceLock<RwLock<BTreeMap<usize, (usize, usize)>>> = OnceLock::new();
    SPANS.get_or_init(|| RwLock::new(BTreeMap::new()))
}

/// Registers `[young_start, young_end)` for `dom_id` in [`active_nursery_spans`] and widens the atomic envelope.
///
/// # Arguments
/// * `dom_id` - Attaching domain ID.
/// * `start` - Nursery `young_start` byte address.
/// * `end` - Nursery `young_end` byte address.
fn register_domain_nursery_span(dom_id: usize, start: usize, end: usize) {
    let mut guard = active_nursery_spans()
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.insert(dom_id, (start, end));
    let min_a = guard.values().map(|&(s, _)| s).min().unwrap_or(usize::MAX);
    let max_a = guard.values().map(|&(_, e)| e).max().unwrap_or(0);
    drop(guard);
    GLOBAL_YOUNG_MIN_ADDR.store(min_a, Ordering::Release);
    GLOBAL_YOUNG_MAX_ADDR.store(max_a, Ordering::Release);
}

/// Unregisters `dom_id` from [`active_nursery_spans`] and refreshes the atomic nursery envelope.
///
/// # Arguments
/// * `dom_id` - Exiting domain ID.
fn unregister_domain_nursery_span(dom_id: usize) {
    let mut guard = active_nursery_spans()
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.remove(&dom_id);
    let min_a = guard.values().map(|&(s, _)| s).min().unwrap_or(usize::MAX);
    let max_a = guard.values().map(|&(_, e)| e).max().unwrap_or(0);
    drop(guard);
    GLOBAL_YOUNG_MIN_ADDR.store(min_a, Ordering::Release);
    GLOBAL_YOUNG_MAX_ADDR.store(max_a, Ordering::Release);
}

/// Tests whether `val` points into `local_state`'s nursery or any active peer domain's nursery in $O(1)$ fast path.
///
/// # Arguments
/// * `local_state` - Calling domain's [`CamlDomainState`].
/// * `val` - Candidate [`RuntimeValue`].
///
/// # Returns
/// `true` if `val` is a block inside any active domain's minor nursery.
#[must_use]
#[inline]
pub(super) fn is_any_domain_young_block(local_state: &CamlDomainState, val: RuntimeValue) -> bool {
    if !val.is_block() {
        return false;
    }
    if is_young_block(local_state, val) {
        return true;
    }
    if active_thread_domain_count() <= 1 {
        return false;
    }
    let addr = usize::try_from(val.raw()).unwrap_or(0);
    let min_a = GLOBAL_YOUNG_MIN_ADDR.load(Ordering::Acquire);
    let max_a = GLOBAL_YOUNG_MAX_ADDR.load(Ordering::Acquire);
    if !(min_a..max_a).contains(&addr) {
        return false;
    }
    let guard = active_nursery_spans()
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard
        .values()
        .any(|&(start, end)| (start..end).contains(&addr))
}

/// Atomically reserves a fresh monotonically increasing runtime domain identifier.
///
/// # Returns
/// Newly reserved zero-based domain identifier (`0` for the initial domain, `>= 1` for child/C threads).
#[must_use]
pub(super) fn allocate_fresh_domain_id() -> usize {
    NEXT_THREAD_DOMAIN_ID.fetch_add(1, Ordering::SeqCst)
}

/// Strongly typed maximum number of warm minor-nursery arenas retained by [`RetiredMinorArenaPool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ArenaPoolCapacity(usize);

impl ArenaPoolCapacity {
    /// Default maximum number of pooled minor-nursery arenas (`8` arenas).
    pub const DEFAULT: Self = Self(8);

    /// Constructs an [`ArenaPoolCapacity`] capping retention at `max_arenas` warm arenas.
    ///
    /// # Arguments
    /// * `max_arenas` - Maximum number of retired [`ArenaRegion`]s retained before unmapping.
    ///
    /// # Returns
    /// Strongly typed [`ArenaPoolCapacity`].
    #[must_use]
    pub const fn new(max_arenas: usize) -> Self {
        Self(max_arenas)
    }

    /// Returns the numeric maximum arena count.
    ///
    /// # Returns
    /// Maximum number of retained [`ArenaRegion`]s.
    #[must_use]
    pub const fn max_arenas(self) -> usize {
        self.0
    }
}

impl Default for ArenaPoolCapacity {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Byte-size threshold (`1 MiB`) at or above which recycled minor arenas discard physical pages.
const ARENA_PAGE_RESET_THRESHOLD_BYTES: usize = 1024 * 1024;

/// Contention-isolated pool of retired minor-nursery [`ArenaRegion`]s recycled across `Domain.spawn` / `Domain.join`.
#[derive(Debug)]
pub struct RetiredMinorArenaPool {
    /// Upper bound on retained arenas before eviction via [`OsMemoryPort::release_arena`].
    pub(super) capacity: ArenaPoolCapacity,
    /// Dedicated lightweight mutex guarding pooled [`ArenaRegion`] descriptors (independent of `GlobalFfiInner`).
    pub(super) arenas: Mutex<Vec<ArenaRegion>>,
}

impl RetiredMinorArenaPool {
    /// Creates an empty [`RetiredMinorArenaPool`] bounded by `capacity`.
    ///
    /// # Arguments
    /// * `capacity` - Maximum number of retired arenas retained in memory.
    ///
    /// # Returns
    /// Fresh [`RetiredMinorArenaPool`].
    #[must_use]
    pub fn new(capacity: ArenaPoolCapacity) -> Self {
        Self {
            capacity,
            arenas: Mutex::new(Vec::with_capacity(capacity.max_arenas())),
        }
    }

    /// Returns the configured [`ArenaPoolCapacity`] of this pool.
    ///
    /// # Returns
    /// Pool capacity cap.
    #[must_use]
    pub const fn capacity(&self) -> ArenaPoolCapacity {
        self.capacity
    }

    /// Returns the number of warm [`ArenaRegion`]s currently retained in the pool.
    ///
    /// # Returns
    /// Current pooled arena count.
    #[must_use]
    pub fn cached_count(&self) -> usize {
        self.arenas
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Acquires a warm retired [`ArenaRegion`] matching `(byte_len, align)` in $O(N)$ over the small cap.
    ///
    /// # Arguments
    /// * `byte_len` - Required usable byte length.
    /// * `align` - Required power-of-two byte alignment.
    ///
    /// # Returns
    /// `Some(ArenaRegion)` on exact `(byte_len, align)` hit, or `None` on miss/empty pool.
    #[must_use]
    pub fn acquire_matching(&self, byte_len: usize, align: usize) -> Option<ArenaRegion> {
        let mut guard = self
            .arenas
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let idx = guard
            .iter()
            .position(|r| r.byte_len() == byte_len && r.align() == align)?;
        Some(guard.swap_remove(idx))
    }

    /// Recycles `region` into the pool when below [`Self::capacity`], or releases it via `mem` when full.
    ///
    /// # Arguments
    /// * `region` - Retired minor-nursery [`ArenaRegion`] whose live objects have been evacuated.
    /// * `mem` - Backing [`OsMemoryPort`] used to unmap `region` if the pool is at capacity.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::RuntimeFault`] if the pool is full and `mem.release_arena(region)` fails.
    ///
    /// # Safety
    /// Caller must ensure `region` was allocated by `mem`, has not already been released, and has no
    /// remaining mutator pointers dereferenced after retirement.
    pub unsafe fn recycle_or_release(
        &self,
        region: ArenaRegion,
        mem: &dyn OsMemoryPort,
    ) -> OlangResult<()> {
        let mut guard = self
            .arenas
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.len() < self.capacity.max_arenas() {
            if region.byte_len() >= ARENA_PAGE_RESET_THRESHOLD_BYTES {
                // SAFETY: Caller guarantees `region` has no remaining live mutator references.
                let _ = unsafe { mem.reset_arena_pages(region) };
            }
            guard.push(region);
            return Ok(());
        }
        drop(guard);
        // SAFETY: Pool is full; caller upholds `OsMemoryPort::release_arena` contract for `region`.
        unsafe { mem.release_arena(region) }
    }
}

impl Default for RetiredMinorArenaPool {
    fn default() -> Self {
        Self::new(ArenaPoolCapacity::DEFAULT)
    }
}

/// Per-thread `CamlDomainState` + minor bump arena + remembered set owned in TLS.
pub(super) struct ThreadDomainContext {
    /// Stable heap-allocated `CamlDomainState` exposed to C via `caml_domain_state_ptr`.
    pub(super) state: Box<CamlDomainState>,
    /// Underlying demand-paged `mmap` minor arena region.
    pub(super) minor_arena: ArenaRegion,
    /// Domain-local flat preallocated reference table of major->young / atomic->young field slots.
    pub(super) remembered: Box<DomainRefTable>,
    /// Per-domain gray mark stack and Yuasa SATB deletion buffer supporting peer work stealing.
    pub(super) mark_stack: Arc<DomainMarkStack>,
    /// Per-domain `BiBOP` slab bitmap sweep cursor.
    pub(super) sweep_cursor: DomainSweepCursor,
    /// Per-domain statistical `Gc.Memprof` geometric `young_limit` trigger state.
    pub(super) memprof_trigger: memprof::DomainMemprofTrigger,
    /// Cumulative minor GC statistics for this domain.
    pub(super) minor_stats: MinorGcStats,
    /// Hardware-coroutine fiber engine for native `Effect` / `5.3` effect handlers.
    pub(super) hw_fibers: fiber_engine::DomainFiberEngine,
    /// Cached OS thread stack guard-zone interval `[guard_low, guard_high)` for lock-free `SIGSEGV`/`SIGBUS` checks.
    pub(super) os_stack_guard_range: (usize, usize),
    /// Per-OS-thread `MINSIGSTKSZ + 64 KiB` alternate signal stack (`sigaltstack`) on Unix targets.
    #[cfg(unix)]
    pub(super) alt_signal_stack: Option<signals::PosixAltSignalStack>,
    /// Per-domain DLS `Obj.t array` slot (`caml_domain_dls_get` / `caml_domain_dls_set`), GC-rooted.
    pub(super) dls_state: Box<u64>,
    /// Per-domain GC-rooted caught exception packet slot read by `@olang_rt_take_caught_exn`.
    pub(super) caught_exn_slot: Box<u64>,
    /// Reusable pre-allocated free-list of 16-byte-aligned [`PooledExnTrap`] frames (`0` per-`try` heap allocations).
    pub(super) trap_pool: Vec<PooledExnTrap>,
    /// Heap-allocated trap frames pushed by `olang_rt_push_exn_trap`.
    pub(super) dynamic_traps: BTreeMap<i64, Box<ActiveExnTrap>>,
    /// Monotonic token generator for `olang_rt_push_exn_trap`.
    pub(super) next_trap_tok: i64,
    /// Parsed `OCAMLRUNPARAM` / `CAMLRUNPARAM` sizing and pacing settings for this domain.
    pub(super) runparam: OcamlRunparamConfig,
    /// Most recent safepoint / blocking-section native stack pointer observed on this domain.
    pub(super) last_safepoint_sp: AtomicUsize,
    /// Paused [`crate::arch::MachineContext`] stack key recorded across `caml_release_runtime_system` (`0` when none).
    pub(super) blocking_paused_sp: AtomicUsize,
    /// Whether automatic backtrace capture on `raise` (`Printexc.record_backtrace`) is active on this domain.
    pub(super) backtrace_enabled: bool,
    /// Most recently captured raw return-PC backtrace on this domain.
    pub(super) last_raw_backtrace: Vec<u64>,
    /// Optional multiplexed `Thread` (`systhreads`) coordinator sharing this domain's nursery and `Domain.DLS`.
    pub(super) systhread_coord: Option<Arc<systhreads::DomainSysthreadCoord>>,
}

// SAFETY: Each `ThreadDomainContext` is accessed exclusively by its owning OS thread (or under `thread_domain_table` lock).

unsafe impl Send for ThreadDomainContext {}

/// Monotonic `1`-based thread-exit teardown token (`0` when unattached, `domain_id + 1` when attached).
///
/// Keying OS thread-exit teardown ([`TlsDomainExitGuard`] and Win32 `FlsAlloc`) by a monotonic
/// [`DomainId`]-derived token instead of a recyclable `*mut ThreadDomainContext` heap address prevents
/// ABA double-detach collisions when Win32 `ntdll!RtlProcessFlsData` frees a dying thread's context
/// before `.CRT$XL*` runs `thread_local!` destructors.
pub(super) struct DomainExitToken(
    /// Encoded `0` (unattached) or `domain_id + 1` (attached) token word.
    usize,
);

impl DomainExitToken {
    /// Sentinel token representing an unattached or already-detached OS thread.
    pub(super) const UNATTACHED: Self = Self(0);

    /// Encodes a unique non-zero [`DomainExitToken`] for `domain_id`.
    ///
    /// # Arguments
    /// * `domain_id` - Monotonic [`DomainId`] assigned to the attached [`ThreadDomainContext`].
    ///
    /// # Returns
    /// Armed [`DomainExitToken`] (`domain_id + 1`).
    const fn for_domain(domain_id: DomainId) -> Self {
        Self(domain_id.0.saturating_add(1))
    }

    /// Decodes this token back into its `0`-based [`DomainId`], or `None` when [`Self::UNATTACHED`].
    ///
    /// # Returns
    /// `Some(DomainId)` when armed, or `None` when [`Self::UNATTACHED`].
    fn into_domain_id(self) -> Option<DomainId> {
        self.0.checked_sub(1).map(DomainId)
    }

    /// Encodes this token as an opaque pointer-sized payload for Win32 `FlsSetValue` (`NULL` when unattached).
    ///
    /// # Returns
    /// Provenance-free `*mut c_void` carrying the raw token bits.
    #[cfg(windows)]
    const fn to_fls_payload(&self) -> *mut c_void {
        ptr::without_provenance_mut(self.0)
    }

    /// Reconstructs a [`DomainExitToken`] from a Win32 `FlsAlloc` callback payload.
    ///
    /// # Arguments
    /// * `lp_fls_data` - Opaque pointer-sized payload delivered by `ntdll!RtlProcessFlsData`.
    ///
    /// # Returns
    /// Decoded [`DomainExitToken`].
    #[cfg(windows)]
    fn from_fls_payload(lp_fls_data: *mut c_void) -> Self {
        Self(lp_fls_data.addr())
    }
}

/// RAII thread-local teardown guard detaching any still-attached [`ThreadDomainContext`] when an OS thread terminates.
#[cfg(any(not(target_family = "wasm"), olang_wasm_threads))]
struct TlsDomainExitGuard(
    /// Armed monotonic [`DomainExitToken`] cleared to [`DomainExitToken::UNATTACHED`] on explicit detach.
    Cell<DomainExitToken>,
);

#[cfg(any(not(target_family = "wasm"), olang_wasm_threads))]
impl Drop for TlsDomainExitGuard {
    fn drop(&mut self) {
        let _ = detach_domain_by_token(self.0.replace(DomainExitToken::UNATTACHED));
    }
}

thread_local! {
    /// Wasm fallback per-thread `*mut ThreadDomainContext` slot (`unix`/`windows` use direct OS TLS keys).
    #[cfg(not(any(unix, windows)))]
    static TLS_DOMAIN_CTX: Cell<*mut ThreadDomainContext> = const { Cell::new(ptr::null_mut()) };

    /// RAII thread-exit guard ensuring foreign C threads attached via `caml_c_thread_register` detach on thread exit.
    #[cfg(any(not(target_family = "wasm"), olang_wasm_threads))]
    static TLS_DOMAIN_EXIT_GUARD: TlsDomainExitGuard =
        const { TlsDomainExitGuard(Cell::new(DomainExitToken::UNATTACHED)) };

    /// Single-threaded Wasm domain token slot without `Drop` (avoiding single-threaded `wasi-libc` dummy `pthread_key_create`).
    #[cfg(all(target_family = "wasm", not(olang_wasm_threads)))]
    static TLS_DOMAIN_EXIT_TOKEN: Cell<DomainExitToken> =
        const { Cell::new(DomainExitToken::UNATTACHED) };
}

/// Lock-free flag indicating whether [`UNIX_TLS_PTHREAD_KEY`] has been allocated via `pthread_key_create`.
#[cfg(unix)]
static UNIX_TLS_KEY_READY: AtomicBool = AtomicBool::new(false);

/// Process-wide POSIX `pthread_key_t` storing `*mut ThreadDomainContext` for async-signal-safe `< 32`B lookups.
#[cfg(unix)]
static UNIX_TLS_PTHREAD_KEY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Initializes and returns the process-wide POSIX `pthread_key_t` for `*mut ThreadDomainContext`.
///
/// # Returns
/// Allocated `libc::pthread_key_t`.
#[cfg(unix)]
fn ensure_unix_tls_pthread_key() -> libc::pthread_key_t {
    static INIT: OnceLock<libc::pthread_key_t> = OnceLock::new();
    *INIT.get_or_init(|| {
        let mut key: libc::pthread_key_t = 0;
        // SAFETY: Allocates one process-wide `pthread_key_t` without destructor (`TLS_DOMAIN_EXIT_GUARD` owns exit).
        let _ = unsafe { libc::pthread_key_create(&raw mut key, None) };
        #[cfg(all(target_os = "macos", target_pointer_width = "64"))]
        let key_u64: u64 = key;
        #[cfg(any(target_os = "linux", target_os = "android"))]
        let key_u64 = u64::from(key);
        #[cfg(not(any(
            all(target_os = "macos", target_pointer_width = "64"),
            target_os = "linux",
            target_os = "android",
        )))]
        let key_u64 = u64::try_from(key).unwrap_or(0);
        UNIX_TLS_PTHREAD_KEY.store(key_u64, Ordering::Release);
        UNIX_TLS_KEY_READY.store(true, Ordering::Release);
        key
    })
}

#[cfg(windows)]
unsafe extern "system" {
    /// Allocates a Win32 Fiber-Local Storage (`FLS`) slot with an automatic thread-termination callback.
    fn FlsAlloc(lp_callback: Option<unsafe extern "system" fn(*mut c_void)>) -> u32;
    /// Stores `lp_fls_data` in the calling Win32 thread's `FLS` slot for `dw_fls_index`.
    fn FlsSetValue(dw_fls_index: u32, lp_fls_data: *mut c_void) -> i32;
    /// Allocates a Win32 Thread-Local Storage (`TLS`) index for lock-free VEH/fiber lookups.
    fn TlsAlloc() -> u32;
    /// Reads the calling Win32 thread's `TLS` slot for `dw_tls_index`.
    fn TlsGetValue(dw_tls_index: u32) -> *mut c_void;
    /// Writes `lp_tls_value` to the calling Win32 thread's `TLS` slot for `dw_tls_index`.
    fn TlsSetValue(dw_tls_index: u32, lp_tls_value: *mut c_void) -> i32;
}

/// Lock-free flag indicating whether [`WIN32_TLS_CTX_INDEX`] has been allocated via `TlsAlloc`.
#[cfg(windows)]
static WIN32_TLS_KEY_READY: AtomicBool = AtomicBool::new(false);

/// Process-wide Win32 `TlsAlloc` index storing `*mut ThreadDomainContext`.
#[cfg(windows)]
static WIN32_TLS_CTX_INDEX: AtomicUsize = AtomicUsize::new(0);

/// Initializes and returns the process-wide Win32 `TlsAlloc` index for `*mut ThreadDomainContext`.
///
/// # Returns
/// Allocated Win32 `TLS` index.
#[cfg(windows)]
fn ensure_win32_tls_ctx_index() -> u32 {
    static INIT: OnceLock<u32> = OnceLock::new();
    *INIT.get_or_init(|| {
        // SAFETY: `TlsAlloc` is thread-safe with no preconditions.
        let idx = unsafe { TlsAlloc() };
        WIN32_TLS_CTX_INDEX.store(usize::try_from(idx).unwrap_or(0), Ordering::Release);
        WIN32_TLS_KEY_READY.store(true, Ordering::Release);
        idx
    })
}

/// Win32 `FlsAlloc` thread-exit callback detaching foreign C threads even when statically linked without `DllMain`.
///
/// # Arguments
/// * `lp_fls_data` - Opaque [`DomainExitToken`] payload stored in the terminating thread's `FLS` slot.
///
/// # Safety
/// Invoked by Windows `ntdll` during Win32 thread exit when the thread's `FLS` value is non-null.
#[cfg(windows)]
unsafe extern "system" fn on_win32_fls_thread_exit(lp_fls_data: *mut c_void) {
    let _ = detach_domain_by_token(DomainExitToken::from_fls_payload(lp_fls_data));
}

/// Returns the process-wide Win32 `FlsAlloc` cleanup slot index.
///
/// # Returns
/// Allocated Win32 `FLS` index (`u32::MAX` if `FLS_OUT_OF_INDEXES`).
#[cfg(windows)]
fn win32_fls_cleanup_index() -> u32 {
    static FLS_KEY: OnceLock<u32> = OnceLock::new();
    *FLS_KEY.get_or_init(|| {
        // SAFETY: `FlsAlloc` is thread-safe and registers `on_win32_fls_thread_exit` with no preconditions.
        unsafe { FlsAlloc(Some(on_win32_fls_thread_exit)) }
    })
}

/// Reads the calling OS thread's cached `*mut ThreadDomainContext` from lock-free, async-signal-safe
/// OS TLS (`< 32`B stack footprint on `2 KiB` fibers and inside `SIGSEGV`/`SIGBUS`/VEH handlers).
///
/// # Returns
/// Cached `*mut ThreadDomainContext`, or `NULL` if this thread has not yet attached.
#[inline(never)]
pub(super) fn tls_get_domain_ctx() -> *mut ThreadDomainContext {
    #[cfg(unix)]
    {
        let ready: u32;
        let raw_key: u64;
        #[cfg(target_arch = "aarch64")]
        // SAFETY: `AtomicBool` (`u8`) and `AtomicU64` (`u64`) have guaranteed layout parity with their
        // primitive types; `&raw const` avoids `Atomic*::as_ptr` debug frames on `2 KiB` fibers!
        unsafe {
            core::arch::asm!(
                "ldarb {r:w}, [{rp}]",
                "ldar  {k}, [{kp}]",
                rp = in(reg) (&raw const UNIX_TLS_KEY_READY).cast::<u8>(),
                kp = in(reg) (&raw const UNIX_TLS_PTHREAD_KEY).cast::<u64>(),
                r = out(reg) ready,
                k = out(reg) raw_key,
                options(nostack, readonly, preserves_flags),
            );
        }
        #[cfg(target_arch = "x86_64")]
        // SAFETY: x86_64 TSO aligned byte/qword loads have hardware `Acquire` semantics with `0` stack frames.
        unsafe {
            core::arch::asm!(
                "movzx {r:e}, byte ptr [{rp}]",
                "mov   {k}, qword ptr [{kp}]",
                rp = in(reg) (&raw const UNIX_TLS_KEY_READY).cast::<u8>(),
                kp = in(reg) (&raw const UNIX_TLS_PTHREAD_KEY).cast::<u64>(),
                r = out(reg) ready,
                k = out(reg) raw_key,
                options(nostack, readonly, preserves_flags),
            );
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            ready = u32::from(UNIX_TLS_KEY_READY.load(Ordering::Acquire));
            raw_key = UNIX_TLS_PTHREAD_KEY.load(Ordering::Acquire);
        }
        if ready == 0 {
            return ptr::null_mut();
        }
        #[cfg(target_os = "macos")]
        let key: libc::pthread_key_t = raw_key;
        #[cfg(not(target_os = "macos"))]
        let key: libc::pthread_key_t = libc::pthread_key_t::try_from(raw_key).unwrap_or(0);
        // SAFETY: `key` was allocated by `pthread_key_create` before `UNIX_TLS_KEY_READY` became `true`.
        unsafe { libc::pthread_getspecific(key) }.cast::<ThreadDomainContext>()
    }
    #[cfg(windows)]
    {
        if !WIN32_TLS_KEY_READY.load(Ordering::Acquire) {
            return ptr::null_mut();
        }
        let idx = u32::try_from(WIN32_TLS_CTX_INDEX.load(Ordering::Acquire)).unwrap_or(u32::MAX);
        // SAFETY: `idx` was allocated by `TlsAlloc` before `WIN32_TLS_KEY_READY` became `true`.
        unsafe { TlsGetValue(idx) }.cast::<ThreadDomainContext>()
    }
    #[cfg(not(any(unix, windows)))]
    {
        TLS_DOMAIN_CTX.get()
    }
}

/// Updates the calling OS thread's cached `*mut ThreadDomainContext` and thread-exit teardown hooks.
///
/// # Arguments
/// * `ptr` - Heap-pinned `*mut ThreadDomainContext` for the newly attached domain.
/// * `exit_token` - Monotonic [`DomainExitToken`] identifying the attached domain on thread exit.
#[inline]
pub(super) fn tls_set_domain_ctx(ptr: *mut ThreadDomainContext, exit_token: DomainExitToken) {
    #[cfg(unix)]
    {
        let key = ensure_unix_tls_pthread_key();
        // SAFETY: `key` is a valid `pthread_key_t` and `ptr` is a heap-pinned `*mut ThreadDomainContext`.
        let _ = unsafe { libc::pthread_setspecific(key, ptr.cast::<c_void>()) };
    }
    #[cfg(windows)]
    {
        let tls_idx = ensure_win32_tls_ctx_index();
        // SAFETY: `tls_idx` was allocated by `TlsAlloc`.
        let _ = unsafe { TlsSetValue(tls_idx, ptr.cast::<c_void>()) };
        let idx = win32_fls_cleanup_index();
        let payload = exit_token.to_fls_payload();
        // SAFETY: `idx` was allocated by `FlsAlloc` (or rejected cleanly by `FlsSetValue` if `FLS_OUT_OF_INDEXES`)
        // and `payload` encodes the monotonic `DomainExitToken` without pointer dereferencing.
        let _ = unsafe { FlsSetValue(idx, payload) };
    }
    #[cfg(not(any(unix, windows)))]
    {
        TLS_DOMAIN_CTX.set(ptr);
    }
    #[cfg(any(not(target_family = "wasm"), olang_wasm_threads))]
    TLS_DOMAIN_EXIT_GUARD.with(|guard| guard.0.set(exit_token));
    #[cfg(all(target_family = "wasm", not(olang_wasm_threads)))]
    TLS_DOMAIN_EXIT_TOKEN.with(|slot| slot.set(exit_token));
}

/// Clears the calling OS thread's cached `*mut ThreadDomainContext` and thread-exit teardown hooks,
/// returning the previously armed [`DomainExitToken`].
///
/// # Returns
/// Previously armed [`DomainExitToken`] ([`DomainExitToken::UNATTACHED`] if none was attached).
#[inline]
pub(super) fn tls_clear_domain_ctx() -> DomainExitToken {
    #[cfg(unix)]
    {
        let key = ensure_unix_tls_pthread_key();
        // SAFETY: Clearing the calling thread's `pthread_key_t` slot to `NULL`.
        let _ = unsafe { libc::pthread_setspecific(key, ptr::null()) };
    }
    #[cfg(windows)]
    {
        let tls_idx = ensure_win32_tls_ctx_index();
        // SAFETY: Clearing the calling Win32 thread's `TLS` slot to `NULL`.
        let _ = unsafe { TlsSetValue(tls_idx, ptr::null_mut()) };
        let idx = win32_fls_cleanup_index();
        // SAFETY: Resetting the calling Win32 thread's `FLS` slot to `NULL` disarms `on_win32_fls_thread_exit`.
        let _ = unsafe { FlsSetValue(idx, DomainExitToken::UNATTACHED.to_fls_payload()) };
    }
    #[cfg(not(any(unix, windows)))]
    {
        TLS_DOMAIN_CTX.set(ptr::null_mut());
    }
    #[cfg(any(not(target_family = "wasm"), olang_wasm_threads))]
    {
        TLS_DOMAIN_EXIT_GUARD.with(|guard| guard.0.replace(DomainExitToken::UNATTACHED))
    }
    #[cfg(all(target_family = "wasm", not(olang_wasm_threads)))]
    {
        TLS_DOMAIN_EXIT_TOKEN.with(|slot| slot.replace(DomainExitToken::UNATTACHED))
    }
}

impl AsRef<Self> for ThreadDomainContext {
    fn as_ref(&self) -> &Self {
        self
    }
}

#[cfg(target_family = "wasm")]
impl AsMut<Self> for ThreadDomainContext {
    fn as_mut(&mut self) -> &mut Self {
        self
    }
}

impl Drop for ThreadDomainContext {
    fn drop(&mut self) {
        let dom = self.state.domain_id_typed();
        memprof::detach_memprof_for_exiting_domain(dom.0);
        unregister_domain_nursery_span(dom.0);
        memprof::record_retired_domain_minor_stats(
            self.minor_stats.effective_minor_words(&self.state),
            self.minor_stats.promoted_words,
            self.minor_stats.minor_collections,
        );
        let _ = ACTIVE_THREAD_DOMAIN_COUNT.fetch_sub(1, Ordering::SeqCst);
        free_dense_domain_index(self.state.domain_index);
        let rt = global_runtime();
        let _ = rt.stw.unregister_domain(dom);
        // SAFETY: `self.minor_arena` was reserved from `HostMemoryPort`, evacuated before detach,
        // and is uniquely owned by this dying `ThreadDomainContext`.
        let _ = unsafe {
            rt.minor_arena_pool
                .recycle_or_release(self.minor_arena, &HostMemoryPort)
        };
    }
}

/// Linear `Box<ThreadDomainContext>` domain registry avoiding CSPRNG hashing.
type ThreadDomainList = Vec<Box<ThreadDomainContext>>;

/// Returns the process-wide `Box<ThreadDomainContext>` registry without CSPRNG hashing.
///
/// # Returns
/// Static mutex-guarded domain context list.
pub(super) fn thread_domain_table() -> &'static Mutex<ThreadDomainList> {
    static TABLE: OnceLock<Mutex<ThreadDomainList>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(Vec::new()))
}

/// Removes and returns the [`ThreadDomainContext`] matching monotonic `domain_id`, if present.
///
/// # Arguments
/// * `domain_id` - Unique [`DomainId`] assigned when the thread attached.
///
/// # Returns
/// Detached [`ThreadDomainContext`] box when found.
fn remove_thread_domain_by_id(domain_id: DomainId) -> Option<Box<ThreadDomainContext>> {
    let mut guard = thread_domain_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard
        .iter()
        .position(|boxed| boxed.state.domain_id_typed() == domain_id)
        .map(|idx| guard.swap_remove(idx))
}

/// Detaches the domain identified by `token` from `thread_domain_table()`, releasing claimed major
/// slabs and recycling its minor arena without ABA heap-pointer ambiguity.
///
/// # Arguments
/// * `token` - Armed [`DomainExitToken`] (or [`DomainExitToken::UNATTACHED`]).
///
/// # Returns
/// `true` if `token` matched a registered domain and detached it, or `false` otherwise.
pub(super) fn detach_domain_by_token(token: DomainExitToken) -> bool {
    let Some(dom_id) = token.into_domain_id() else {
        return false;
    };
    // Mark `dom_id` as `Terminated` in `StwCoordinator` (`rank 0`) BEFORE locking `thread_domain_table()` (`rank 1`)
    // so an active STW leader holding or awaiting `thread_domain_table()` never blocks waiting on this exiting thread.
    let _ = global_runtime().stw.unregister_domain(dom_id);
    remove_thread_domain_by_id(dom_id)
        .map(|mut ctx| {
            crate::arch::remove_paused_context_for_sp(
                ctx.blocking_paused_sp.swap(0, Ordering::AcqRel),
            );
            with_global_inner_no_poll(|inner| {
                if inner.major_heap.phase() == crate::gc_major::MajorGcPhase::Marking {
                    for satb_val in ctx.mark_stack.drain_all() {
                        // SAFETY: `satb_val` is a valid queued `Gray` or SATB-captured block from the exiting domain.
                        let _ = unsafe { inner.major_heap.reenqueue_domain_mark_entry(satb_val) };
                    }
                }
                if !ctx.sweep_cursor.is_finished() {
                    // SAFETY: Completing the exiting domain's reserved (`claimed_flag == 1`) sweep slabs so no
                    // `Black` mark bits or `claimed_flag` reservations outlive the detached domain.
                    let _ = unsafe {
                        inner
                            .major_heap
                            .advance_sweep_cursor(&mut ctx.sweep_cursor, usize::MAX)
                    };
                }
                inner
                    .major_heap
                    .release_domain_slabs(&mut ctx.state.major_slab_cache);
                if is_runtime_events_active_fast() {
                    let arg = u32::try_from(dom_id.0).ok().filter(|&v| v > 0);
                    let _ = inner.events.record_domain_lifecycle(
                        dom_id.0,
                        monotonic_now_ns(),
                        LifecycleKind::DomainTerminate,
                        arg,
                    );
                }
            });
        })
        .is_some()
}

/// Initializes a fresh [`ThreadDomainContext`] for `dom_id`, reusing a pooled minor arena when available.
///
/// # Arguments
/// * `dom_id` - Pre-allocated unique [`DomainId`] for the attaching OS thread.
///
/// # Returns
/// Initialized [`ThreadDomainContext`] sized according to `OCAMLRUNPARAM`.
fn init_thread_domain_context_with_id(dom_id: DomainId) -> Box<ThreadDomainContext> {
    let stack_anchor: u64 = 0;
    let init_sp = (&raw const stack_anchor).addr();
    let (stack_top, os_guard) = query_os_thread_stack_geometry(init_sp);
    let runparam = OcamlRunparamConfig::from_process_env();
    let minor_bytes = runparam.minor_heap.byte_len();
    let empty_arena = ArenaRegion::from_parts(ptr::null_mut(), 0, 8, ptr::null_mut(), 0, 0);
    let rt = global_runtime();
    let arena = rt
        .minor_arena_pool
        .acquire_matching(minor_bytes, 4096)
        .unwrap_or_else(|| {
            HostMemoryPort
                .reserve_arena(minor_bytes, 4096)
                .unwrap_or(empty_arena)
        });
    let mut remembered = Box::new(RememberedSet::new());
    let mut state = Box::new(CamlDomainState::from_minor_arena(dom_id, arena));
    state.domain_index = alloc_dense_domain_index();
    state.remembered_set = AbiPtr64::from_mut_ptr((&raw mut *remembered).cast::<u8>());
    register_domain_nursery_span(dom_id.0, state.young_start.addr(), state.young_end.addr());
    let _ = ACTIVE_THREAD_DOMAIN_COUNT.fetch_add(1, Ordering::SeqCst);
    let empty_arr = RuntimeValue::atom(BlockTag::Structured(0)).raw();
    let bt_on = runparam.backtrace == BacktraceRecordingMode::Enabled;
    let memprof_trigger = memprof::DomainMemprofTrigger::new(dom_id.0);
    Box::new(ThreadDomainContext {
        state,
        minor_arena: arena,
        remembered,
        mark_stack: Arc::new(DomainMarkStack::new()),
        sweep_cursor: DomainSweepCursor::new(),
        memprof_trigger,
        minor_stats: MinorGcStats::default(),
        hw_fibers: fiber_engine::DomainFiberEngine::new(stack_top),
        os_stack_guard_range: os_guard,
        #[cfg(unix)]
        alt_signal_stack: signals::PosixAltSignalStack::install_for_current_thread(),
        dls_state: Box::new(empty_arr),
        caught_exn_slot: Box::new(RuntimeValue::UNIT.raw()),
        trap_pool: vec![
            PooledExnTrap(ActiveExnTrap::zeroed_boxed()),
            PooledExnTrap(ActiveExnTrap::zeroed_boxed()),
        ],
        dynamic_traps: BTreeMap::new(),
        next_trap_tok: 1,
        runparam,
        last_safepoint_sp: AtomicUsize::new(init_sp),
        blocking_paused_sp: AtomicUsize::new(0),
        backtrace_enabled: bt_on,
        last_raw_backtrace: Vec::new(),
        systhread_coord: None,
    })
}

/// Returns the number of currently attached OS thread domains without acquiring any mutex.
///
/// # Returns
/// Count of currently attached OS thread domains.
#[must_use]
pub(super) fn active_thread_domain_count() -> usize {
    ACTIVE_THREAD_DOMAIN_COUNT.load(Ordering::SeqCst)
}

/// Detaches a spawned OS thread domain upon exit, releasing claimed major slabs and recycling its minor arena via [`Drop`].
#[cfg(any(not(target_family = "wasm"), olang_wasm_threads))]
pub(super) fn detach_current_thread_domain() {
    let token = tls_clear_domain_ctx();
    let _ = detach_domain_by_token(token);
}

/// Cold-path OS thread domain attachment implementation supporting an optional pre-assigned domain ID.
///
/// # Arguments
/// * `preassigned_id` - `Some(id)` reserved by `Domain.spawn` on the parent thread, or `None` for fresh allocation.
///
/// # Returns
/// Non-null `*mut ThreadDomainContext` stored in both `thread_domain_table()` and OS TLS.
#[cold]
pub(super) fn attach_current_thread_domain_inner(
    preassigned_id: Option<usize>,
) -> *mut ThreadDomainContext {
    let dom_id = DomainId(preassigned_id.unwrap_or_else(allocate_fresh_domain_id));
    let mut boxed = init_thread_domain_context_with_id(dom_id);
    let state_ptr: *const CamlDomainState = &raw const *boxed.state;
    let ptr = &raw mut *boxed;
    // SAFETY: `state_ptr` points to the heap-pinned `Box<CamlDomainState>` owned by `boxed`.
    // Registering with `StwCoordinator` (`rank 0`) BEFORE inserting `boxed` into
    // `thread_domain_table()` (`rank 1`) guarantees any active STW cycle completes before `boxed`
    // becomes visible to `with_all_thread_domains`, while preserving `rank 0 -> rank 1` ordering.
    global_runtime()
        .stw
        .register_domain(dom_id, unsafe { &*state_ptr });
    let mut guard = thread_domain_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.push(boxed);
    drop(guard);
    tls_set_domain_ctx(ptr, DomainExitToken::for_domain(dom_id));
    signals::ensure_hardware_stack_overflow_handler_installed();
    emit_live_domain_lifecycle_if_active(dom_id.0, LifecycleKind::DomainSpawn);
    ptr
}
