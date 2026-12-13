// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Clean-room `<caml/*.h>` and `@olang_rt_*` C FFI ABI surface for `olang-rt`.
//!
//! Exports every `CAMLextern` entrypoint declared across `<caml/domain_state.h>`,
//! `<caml/mlvalues.h>`, `<caml/memory.h>`, `<caml/alloc.h>`, `<caml/fail.h>`,
//! `<caml/callback.h>`, `<caml/custom.h>`, `<caml/threads.h>`, and `<caml/bigarray.h>`.

/// Native frame-pointer callstack walker, raw backtrace storage, and `Printexc` slot resolution.
pub mod backtrace;
/// `<caml/bigarray.h>` descriptors, `OSEC-2026-22` checked byte sizing, and `caml_ba_*` exports.
pub mod bigarray;
/// Multicore `Domain`/`DLS`/`Mutex`/`Condition`, `Lazy`/`Weak`/`Ephemeron`/`Gc`, and native stack root scanning.
mod concurrency_and_gc;
/// Native hardware-coroutine fiber engine and reusable [`fiber_engine::FiberStackPool`] for `Effect` handlers.
pub mod fiber_engine;
/// Statistical memory profiler (`Gc.Memprof`), `Gc.control` state, and retired domain counters.
pub mod memprof;
/// IEEE-754 `Float` (`erf`, `erfc`, `frexp`, `nextafter`, `f16`/`f32`) and boxed `Int*` primitives.
pub mod numeric_prims;
/// Program entry (`@olang_rt_run_main`), `Sys.argv`, frametables, uncaught exceptions, and `Stdlib` primitives.
pub mod program_entry;
/// Compiler-lowered `@olang_rt_*` entrypoints and `Compare`/`Marshal`/`Runtime_events` C primitives.
pub mod runtime_ops;
/// Asynchronous POSIX signals (`caml_install_signal_handler`), pending bitmask, and safepoint delivery.
pub mod signals;
/// POSIX/cross-platform `Unix` syscalls, `CamlinternalOO`, `CamlinternalMod`, and `Dynlink` primitives.
pub mod unix_ops;

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{CStr, c_char, c_void};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, RwLock};

use olang_error::{OlangError, OlangResult};
use olang_types::ocaml_abi::{BlockTag, OcamlInt63, Wosize};

use crate::arch::{ArchCatchOutcome, MachineContext, arch_restore_context, arch_try_call};
use crate::compare::CustomOperations;
use crate::config::{BacktraceRecordingMode, OcamlRunparamConfig};
use crate::domain::{
    AbiPtr64, CamlDomainState, CamlRootsBlock, DomainExecMode, DomainId, StwCoordinator,
};
use crate::gc_major::{MajorHeap, MajorSliceMode};
use crate::gc_minor::{
    FrametableRegistry, GlobalRootSet, MAX_YOUNG_WOSIZE, MinorGcStats, RememberedSet,
    is_young_block, try_alloc_young,
};
use crate::marshal::{
    INT32_CUSTOM_OPS, INT64_CUSTOM_OPS, NATIVEINT_CUSTOM_OPS, alloc_boxed_int32, alloc_boxed_int64,
    alloc_boxed_nativeint,
};
use crate::ports::{ArenaRegion, HostMemoryPort, OsMemoryPort};
use crate::runtime_events::RuntimeEventsHub;
use crate::value::{EXN_PACKET_TAG_BYTE, RuntimeValue};

/// Uniform 64-bit signed OCaml `value` / `intnat` ABI word across native 64-bit and WebAssembly targets.
pub type CamlValue = i64;

/// Uniform 64-bit unsigned OCaml `mlsize_t` / `uintnat` ABI word across native 64-bit and WebAssembly targets.
pub type CamlSize = u64;

/// Exception result tag bit (`0b10`) matching `<caml/callback.h>` `Make_exception_result`.
pub const EXCEPTION_RESULT_TAG: CamlValue = 2;

/// Monotonic domain ID counter for attached OS / C and `Domain.spawn` threads.
static NEXT_THREAD_DOMAIN_ID: AtomicUsize = AtomicUsize::new(0);

/// Lock-free count of currently attached OS thread domains.
static ACTIVE_THREAD_DOMAIN_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Atomically reserves a fresh monotonically increasing runtime domain identifier.
///
/// # Returns
/// Newly reserved zero-based domain identifier (`0` for the initial domain, `>= 1` for child/C threads).
#[must_use]
pub(crate) fn allocate_fresh_domain_id() -> usize {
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
    capacity: ArenaPoolCapacity,
    /// Dedicated lightweight mutex guarding pooled [`ArenaRegion`] descriptors (independent of `GlobalFfiInner`).
    arenas: Mutex<Vec<ArenaRegion>>,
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
    /// Returns [`OlangError::RuntimeFault`] if the pool is full and `mem.release_arena(region)` fails.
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

/// Stack-first buffer storing up to `N` `Copy` elements inline on the stack with zero heap
/// allocation and spilling into a `Vec<T>` only when capacity exceeds `N`.
#[derive(Debug)]
pub struct StackFirstBuf<T: Copy, const N: usize> {
    /// Inline stack storage used while `spill.is_empty()`.
    inline: [T; N],
    /// Number of valid elements in `inline` when `spill.is_empty()`.
    inline_len: usize,
    /// Heap overflow storage (`capacity == 0` while `<= N` elements have been pushed).
    spill: Vec<T>,
}

impl<T: Copy, const N: usize> StackFirstBuf<T, N> {
    /// Creates an empty [`StackFirstBuf`] seeded with `init` for unused inline slots (`0` heap allocations).
    ///
    /// # Arguments
    /// * `init` - Placeholder value filling uninitialized inline stack slots.
    ///
    /// # Returns
    /// Empty [`StackFirstBuf`].
    #[must_use]
    pub const fn new(init: T) -> Self {
        Self {
            inline: [init; N],
            inline_len: 0,
            spill: Vec::new(),
        }
    }

    /// Appends `value` inline when below `N` or spills onto the heap when capacity `N` is exceeded.
    ///
    /// # Arguments
    /// * `value` - Element to append.
    pub fn push(&mut self, value: T) {
        if !self.spill.is_empty() {
            self.spill.push(value);
            return;
        }
        if let Some(slot) = self.inline.get_mut(self.inline_len) {
            *slot = value;
            self.inline_len = self.inline_len.saturating_add(1);
            return;
        }
        self.spill.reserve(N.saturating_add(4));
        self.spill.extend_from_slice(&self.inline);
        self.spill.push(value);
    }

    /// Appends all elements from `values`.
    ///
    /// # Arguments
    /// * `values` - Slice of elements to append in order.
    pub fn extend_slice(&mut self, values: &[T]) {
        for &v in values {
            self.push(v);
        }
    }

    /// Returns `true` if elements have spilled from the inline stack array onto `Vec<T>`.
    ///
    /// # Returns
    /// `true` when heap-spilled.
    #[must_use]
    pub const fn is_spilled(&self) -> bool {
        !self.spill.is_empty()
    }

    /// Returns the number of stored elements.
    ///
    /// # Returns
    /// Element count.
    #[must_use]
    pub const fn len(&self) -> usize {
        if self.spill.is_empty() {
            self.inline_len
        } else {
            self.spill.len()
        }
    }

    /// Returns `true` when zero elements are stored.
    ///
    /// # Returns
    /// `true` when `len() == 0`.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Borrows all stored elements as a contiguous immutable slice.
    ///
    /// # Returns
    /// Immutable slice `&[T]`.
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        if self.spill.is_empty() {
            self.inline.get(..self.inline_len).unwrap_or(&[])
        } else {
            &self.spill
        }
    }

    /// Borrows all stored elements as a contiguous mutable slice.
    ///
    /// # Returns
    /// Mutable slice `&mut [T]`.
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.spill.is_empty() {
            let len = self.inline_len;
            self.inline.get_mut(..len).unwrap_or(&mut [])
        } else {
            &mut self.spill
        }
    }
}

/// Generation target for [`alloc_block_internal`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AllocTarget {
    /// Allocate small blocks (`<= MAX_YOUNG_WOSIZE`) in the young bump arena when possible.
    YoungPreferred,
    /// Allocate directly in the shared non-moving major heap.
    MajorOnly,
}

/// Stack-allocated exception trap record linked through `CamlDomainState::exn_handler`.
#[repr(C)]
pub(crate) struct ActiveExnTrap {
    /// Saved machine context (`field 0`, passed directly to `arch_try_call` / `arch_restore_context`).
    pub(crate) ctx: MachineContext,
    /// Previous `CamlDomainState::exn_handler` pointer.
    pub(crate) prev_exn_handler: AbiPtr64<u8>,
    /// Saved `CamlDomainState::local_roots` head restored on unwind.
    pub(crate) saved_local_roots: AbiPtr64<CamlRootsBlock>,
}

// SAFETY: `ActiveExnTrap` pointers belong exclusively to the owning thread's `ThreadDomainContext`.
unsafe impl Send for ActiveExnTrap {}

/// Per-thread `CamlDomainState` + minor bump arena + remembered set owned in TLS.
pub(crate) struct ThreadDomainContext {
    /// Stable heap-allocated `CamlDomainState` exposed to C via `caml_domain_state_ptr`.
    pub(crate) state: Box<CamlDomainState>,
    /// Underlying demand-paged `mmap` minor arena region.
    pub(crate) minor_arena: ArenaRegion,
    /// Domain-local remembered set of major->young field slots.
    pub(crate) remembered: Box<RememberedSet>,
    /// Cumulative minor GC statistics for this domain.
    pub(crate) minor_stats: MinorGcStats,
    /// Hardware-coroutine fiber engine for native `Effect` / `5.3` effect handlers.
    hw_fibers: fiber_engine::DomainFiberEngine,
    /// Per-domain DLS `Obj.t array` slot (`caml_domain_dls_get` / `caml_domain_dls_set`), GC-rooted.
    pub(crate) dls_state: Box<u64>,
    /// Heap-allocated trap frames pushed by `olang_rt_push_exn_trap`.
    pub(crate) dynamic_traps: BTreeMap<i64, Box<ActiveExnTrap>>,
    /// Monotonic token generator for `olang_rt_push_exn_trap`.
    pub(crate) next_trap_tok: i64,
    /// Parsed `OCAMLRUNPARAM` / `CAMLRUNPARAM` sizing and pacing settings for this domain.
    pub(crate) runparam: OcamlRunparamConfig,
    /// Most recent safepoint / blocking-section native stack pointer observed on this domain.
    pub(crate) last_safepoint_sp: AtomicUsize,
    /// Whether automatic backtrace capture on `raise` (`Printexc.record_backtrace`) is active on this domain.
    pub(crate) backtrace_enabled: bool,
    /// Most recently captured raw return-PC backtrace on this domain.
    pub(crate) last_raw_backtrace: Vec<u64>,
}

// SAFETY: Each `ThreadDomainContext` is accessed exclusively by its owning OS thread (or under `thread_domain_table` lock).
unsafe impl Send for ThreadDomainContext {}

/// Monotonic `1`-based thread-exit teardown token (`0` when unattached, `domain_id + 1` when attached).
///
/// Keying OS thread-exit teardown ([`TlsDomainExitGuard`] and Win32 `FlsAlloc`) by a monotonic
/// [`DomainId`]-derived token instead of a recyclable `*mut ThreadDomainContext` heap address prevents
/// ABA double-detach collisions when Win32 `ntdll!RtlProcessFlsData` frees a dying thread's context
/// before `.CRT$XL*` runs `thread_local!` destructors.
struct DomainExitToken(
    /// Encoded `0` (unattached) or `domain_id + 1` (attached) token word.
    usize,
);

impl DomainExitToken {
    /// Sentinel token representing an unattached or already-detached OS thread.
    const UNATTACHED: Self = Self(0);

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
    const fn to_fls_payload(&self) -> *mut core::ffi::c_void {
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
    fn from_fls_payload(lp_fls_data: *mut core::ffi::c_void) -> Self {
        Self(lp_fls_data.addr())
    }
}

/// RAII thread-local teardown guard detaching any still-attached [`ThreadDomainContext`] when an OS thread terminates.
struct TlsDomainExitGuard(
    /// Armed monotonic [`DomainExitToken`] cleared to [`DomainExitToken::UNATTACHED`] on explicit detach.
    Cell<DomainExitToken>,
);

impl Drop for TlsDomainExitGuard {
    fn drop(&mut self) {
        let _ = detach_domain_by_token(self.0.replace(DomainExitToken::UNATTACHED));
    }
}

thread_local! {
    /// Fast-path per-thread `*mut ThreadDomainContext` slot (`1`-instruction static `.tls` access on MSVC/ELF/Mach-O).
    static TLS_DOMAIN_CTX: Cell<*mut ThreadDomainContext> = const { Cell::new(ptr::null_mut()) };

    /// RAII thread-exit guard ensuring foreign C threads attached via `caml_c_thread_register` detach on thread exit.
    static TLS_DOMAIN_EXIT_GUARD: TlsDomainExitGuard =
        const { TlsDomainExitGuard(Cell::new(DomainExitToken::UNATTACHED)) };
}

#[cfg(windows)]
unsafe extern "system" {
    /// Allocates a Win32 Fiber-Local Storage (`FLS`) slot with an automatic thread-termination callback.
    fn FlsAlloc(lp_callback: Option<unsafe extern "system" fn(*mut core::ffi::c_void)>) -> u32;
    /// Stores `lp_fls_data` in the calling Win32 thread's `FLS` slot for `dw_fls_index`.
    fn FlsSetValue(dw_fls_index: u32, lp_fls_data: *mut core::ffi::c_void) -> i32;
}

/// Win32 `FlsAlloc` thread-exit callback detaching foreign C threads even when statically linked without `DllMain`.
///
/// # Arguments
/// * `lp_fls_data` - Opaque [`DomainExitToken`] payload stored in the terminating thread's `FLS` slot.
///
/// # Safety
/// Invoked by Windows `ntdll` during Win32 thread exit when the thread's `FLS` value is non-null.
#[cfg(windows)]
unsafe extern "system" fn on_win32_fls_thread_exit(lp_fls_data: *mut core::ffi::c_void) {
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

/// Reads the calling OS thread's cached `*mut ThreadDomainContext` from zero-lock static TLS.
///
/// # Returns
/// Cached `*mut ThreadDomainContext`, or `NULL` if this thread has not yet attached.
#[inline]
fn tls_get_domain_ctx() -> *mut ThreadDomainContext {
    TLS_DOMAIN_CTX.get()
}

/// Updates the calling OS thread's cached `*mut ThreadDomainContext` and thread-exit teardown hooks.
///
/// # Arguments
/// * `ptr` - Heap-pinned `*mut ThreadDomainContext` for the newly attached domain.
/// * `exit_token` - Monotonic [`DomainExitToken`] identifying the attached domain on thread exit.
#[inline]
fn tls_set_domain_ctx(ptr: *mut ThreadDomainContext, exit_token: DomainExitToken) {
    #[cfg(windows)]
    {
        let idx = win32_fls_cleanup_index();
        let payload = exit_token.to_fls_payload();
        // SAFETY: `idx` was allocated by `FlsAlloc` (or rejected cleanly by `FlsSetValue` if `FLS_OUT_OF_INDEXES`)
        // and `payload` encodes the monotonic `DomainExitToken` without pointer dereferencing.
        let _ = unsafe { FlsSetValue(idx, payload) };
    }
    TLS_DOMAIN_CTX.set(ptr);
    TLS_DOMAIN_EXIT_GUARD.with(|guard| guard.0.set(exit_token));
}

/// Clears the calling OS thread's cached `*mut ThreadDomainContext` and thread-exit teardown hooks,
/// returning the previously armed [`DomainExitToken`].
///
/// # Returns
/// Previously armed [`DomainExitToken`] ([`DomainExitToken::UNATTACHED`] if none was attached).
#[inline]
fn tls_clear_domain_ctx() -> DomainExitToken {
    TLS_DOMAIN_CTX.set(ptr::null_mut());
    let prev = TLS_DOMAIN_EXIT_GUARD.with(|guard| guard.0.replace(DomainExitToken::UNATTACHED));
    #[cfg(windows)]
    {
        let idx = win32_fls_cleanup_index();
        // SAFETY: Resetting the calling Win32 thread's `FLS` slot to `NULL` disarms `on_win32_fls_thread_exit`.
        let _ = unsafe { FlsSetValue(idx, DomainExitToken::UNATTACHED.to_fls_payload()) };
    }
    prev
}

impl Drop for ThreadDomainContext {
    fn drop(&mut self) {
        memprof::record_retired_domain_minor_stats(
            self.minor_stats.effective_minor_words(&self.state),
            self.minor_stats.promoted_words,
            self.minor_stats.minor_collections,
        );
        let _ = ACTIVE_THREAD_DOMAIN_COUNT.fetch_sub(1, Ordering::SeqCst);
        let rt = global_runtime();
        let dom = self.state.domain_id_typed();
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
fn thread_domain_table() -> &'static Mutex<ThreadDomainList> {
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
fn detach_domain_by_token(token: DomainExitToken) -> bool {
    token
        .into_domain_id()
        .and_then(remove_thread_domain_by_id)
        .map(|mut ctx| {
            with_global_inner_no_poll(|inner| {
                inner
                    .major_heap
                    .release_domain_slabs(&mut ctx.state.major_slab_cache);
            });
        })
        .is_some()
}

/// Shared Channel table alias mapping descriptor IDs to independently locked [`program_entry::RuntimeChannel`]s.
pub(crate) type ChannelTable = BTreeMap<i64, Arc<Mutex<program_entry::RuntimeChannel>>>;

/// Process-wide GC, custom-ops, and `Runtime_events` state shared across C FFI calls.
pub(crate) struct GlobalFfiInner {
    /// Shared non-moving major heap.
    pub(crate) major_heap: MajorHeap<HostMemoryPort>,
    /// Registered `custom_operations` vtable addresses keyed by C identifier bytes.
    pub(crate) custom_ops: BTreeMap<Vec<u8>, usize>,
    /// Multi-domain `Runtime_events` coordinator.
    pub(crate) events: RuntimeEventsHub,
    /// Inline method-dispatch cache `((cache_slot, tag_hash) -> (vtable_raw, closure_raw))`.
    pub(crate) method_cache: BTreeMap<(i64, i64), (u64, i64)>,
    /// Registered module-private 2-word `{ last_vtable, cached_closure }` slot addresses cleared on GC.
    pub(crate) inline_method_cache_slots: BTreeSet<usize>,
    /// Command-line `Sys.argv` strings initialized by `olang_rt_init_argv`.
    pub(crate) argv_strings: Vec<String>,
    /// Optional `Stdlib` `Domain` hooks `[spawn, join, dls_get, dls_set]` pinned in `global_roots`.
    pub(crate) domain_hooks: Option<[u64; 4]>,
    /// Optional user-configured `Gc.control` settings applied via `caml_gc_set`.
    pub(crate) gc_control: Option<memprof::GcControlParams>,
    /// Managed GC-rooted `Box<u64>` slots for active `Gc.finalise` / `Gc.finalise_last` closures.
    pub(crate) finaliser_roots: BTreeMap<u64, Box<u64>>,
}

impl GlobalFfiInner {
    /// Clears both the fallback `method_cache` map and all registered 2-word module-private
    /// `{ last_vtable, cached_closure }` inline method cache slots across GC relocation or sweep.
    pub(crate) fn invalidate_inline_method_caches(&mut self) {
        self.method_cache.clear();
        for &addr in &self.inline_method_cache_slots {
            let ptr = ptr::with_exposed_provenance_mut::<[u64; 2]>(addr);
            // SAFETY: `addr` was registered by `olang_rt_note_inline_method_cache` for a static 2-word global.
            unsafe { ptr.write([0_u64, 0_u64]) };
        }
    }
}

/// Process-wide FFI coordinator pairing `StwCoordinator` with contention-isolated subsystems.
///
/// Lock-rank ordering (outer -> inner): `named_values` or `channels` (rank 1) -> `global_roots`
/// (rank 2) -> `frametables` (rank 3) -> `inner` (`GlobalFfiInner`, rank 4). Code holding a
/// higher-numbered lock never acquires a lower-numbered lock.
pub(crate) struct GlobalFfiRuntime {
    /// Lock-free / condvar STW safepoint coordinator.
    pub(crate) stw: StwCoordinator,
    /// Contention-isolated pool of warm retired minor-nursery [`ArenaRegion`]s.
    pub(crate) minor_arena_pool: RetiredMinorArenaPool,
    /// Lock-free indicator set `Release` when [`MajorHeap::alloc_shr`] records a scannable block.
    pub(crate) has_dirty_direct_shr: AtomicBool,
    /// Lock-free indicator set `Release` when OO inline method caches are active.
    pub(crate) has_inline_method_caches: AtomicBool,
    /// Reader-writer table of `Callback.register` and built-in exception slots.
    pub(crate) named_values: RwLock<BTreeMap<String, Box<CamlValue>>>,
    /// Reader-writer table of per-channel mutexes isolating I/O from GC and other channels.
    pub(crate) channels: RwLock<ChannelTable>,
    /// Reader-writer C global and generational root registry isolated from `major_heap` allocation.
    pub(crate) global_roots: RwLock<GlobalRootSet>,
    /// Reader-writer `.llvm_stackmaps` / `@olang_frametable_*` PC registry shared lock-free across domains.
    pub(crate) frametables: RwLock<FrametableRegistry>,
    /// Shared major heap, custom ops, and events state.
    pub(crate) inner: Mutex<GlobalFfiInner>,
}

/// Built-in standard OCaml exception names pre-registered in `named_values`.
const BUILTIN_EXN_NAMES: [&str; 12] = [
    "Out_of_memory",
    "Sys_error",
    "Failure",
    "Invalid_argument",
    "End_of_file",
    "Division_by_zero",
    "Not_found",
    "Match_failure",
    "Assert_failure",
    "Stack_overflow",
    "Effect.Unhandled",
    "Effect.Continuation_already_resumed",
];

/// Returns the singleton [`GlobalFfiRuntime`] without eagerly allocating `MajorHeap` slabs.
///
/// # Returns
/// Static reference to [`GlobalFfiRuntime`].
pub(crate) fn global_runtime() -> &'static GlobalFfiRuntime {
    static INSTANCE: OnceLock<GlobalFfiRuntime> = OnceLock::new();
    INSTANCE.get_or_init(|| {
        let major_heap = MajorHeap::new(HostMemoryPort);
        let global_roots = GlobalRootSet::new();
        let named_values: BTreeMap<String, Box<CamlValue>> = BTreeMap::new();
        let mut custom_ops = BTreeMap::new();
        custom_ops.insert(b"_i".to_vec(), (&raw const INT32_CUSTOM_OPS).addr());
        custom_ops.insert(b"_j".to_vec(), (&raw const INT64_CUSTOM_OPS).addr());
        custom_ops.insert(b"_n".to_vec(), (&raw const NATIVEINT_CUSTOM_OPS).addr());
        custom_ops.insert(
            b"_bigarray".to_vec(),
            (&raw const bigarray::BIGARRAY_CUSTOM_OPS).addr(),
        );
        GlobalFfiRuntime {
            stw: StwCoordinator::new(),
            minor_arena_pool: RetiredMinorArenaPool::default(),
            has_dirty_direct_shr: AtomicBool::new(false),
            has_inline_method_caches: AtomicBool::new(false),
            named_values: RwLock::new(named_values),
            channels: RwLock::new(BTreeMap::new()),
            global_roots: RwLock::new(global_roots),
            frametables: RwLock::new(FrametableRegistry::new()),
            inner: Mutex::new(GlobalFfiInner {
                major_heap,
                custom_ops,
                events: RuntimeEventsHub::with_default_capacity(),
                method_cache: BTreeMap::new(),
                inline_method_cache_slots: BTreeSet::new(),
                argv_strings: vec![String::from("olang")],
                domain_hooks: None,
                gc_control: None,
                finaliser_roots: BTreeMap::new(),
            }),
        }
    })
}

/// Lazily populates [`BUILTIN_EXN_NAMES`] into [`GlobalFfiRuntime::named_values`] on first lookup.
fn ensure_builtin_exns_registered() {
    static REGISTERED: OnceLock<()> = OnceLock::new();
    let () = *REGISTERED.get_or_init(|| {
        let mut allocated: Vec<(&'static str, CamlValue)> =
            Vec::with_capacity(BUILTIN_EXN_NAMES.len());
        with_global_inner(|inner| {
            let mut next_oid = 1_i64;
            for name in BUILTIN_EXN_NAMES {
                let tag_blk = alloc_exn_constructor(&mut inner.major_heap, name, next_oid);
                next_oid = next_oid.saturating_add(1);
                allocated.push((name, to_c_val(tag_blk)));
            }
            let _ = inner.major_heap.take_dirty_direct_shr_blocks();
        });
        let rt = global_runtime();
        let mut nv_guard = rt
            .named_values
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (name, raw_val) in allocated {
            nv_guard.entry(String::from(name)).or_insert_with(|| {
                let mut slot = Box::new(raw_val);
                let slot_u64 = (&raw mut *slot).cast::<u64>();
                with_global_roots_write(|roots| {
                    let _ = roots.register_global(slot_u64);
                });
                slot
            });
        }
    });
}

/// Writes `words` sequentially into the payload words of a freshly allocated `blk`.
///
/// # Arguments
/// * `blk` - Freshly allocated heap block [`RuntimeValue`].
/// * `words` - Payload words (`len <= wosize`).
///
/// # Safety
/// Caller must ensure `blk` is a valid writable heap block with at least `words.len()` payload words.
pub unsafe fn write_block_words_unchecked(blk: RuntimeValue, words: &[u64]) {
    let ptr = ptr::with_exposed_provenance_mut::<u64>(usize::try_from(blk.raw()).unwrap_or(0));
    for (idx, &w) in words.iter().enumerate() {
        // SAFETY: Caller guarantees `idx < wosize` on `blk`.
        unsafe { ptr.add(idx).write(w) };
    }
}

/// Allocates an `Object_tag` (`248`) 2-word extensible exception constructor `[name_str, oid]`.
///
/// # Arguments
/// * `heap` - Target [`MajorHeap`].
/// * `name` - Exception constructor name.
/// * `oid` - Unique generative object ID.
///
/// # Returns
/// Allocated exception constructor [`RuntimeValue`].
fn alloc_exn_constructor(
    heap: &mut MajorHeap<HostMemoryPort>,
    name: &str,
    oid: i64,
) -> RuntimeValue {
    let name_val = heap
        .alloc_string(name.as_bytes())
        .unwrap_or(RuntimeValue::UNIT);
    let blk = Wosize::new(2)
        .and_then(|two| heap.alloc_shr(two, BlockTag::Object, RuntimeValue::UNIT.raw(), None))
        .unwrap_or(RuntimeValue::UNIT);
    let oid_val = RuntimeValue::from_i64_wrapping(oid);
    // SAFETY: `blk` is a freshly allocated 2-word `Object_tag` block.
    unsafe { write_block_words_unchecked(blk, &[name_val.raw(), oid_val.raw()]) };
    blk
}

/// Converts a [`RuntimeValue`] to a 64-bit C `value` ([`CamlValue`]).
///
/// # Arguments
/// * `v` - Source [`RuntimeValue`].
///
/// # Returns
/// Equivalent 64-bit C `value` ([`CamlValue`]).
#[must_use]
pub const fn to_c_val(v: RuntimeValue) -> CamlValue {
    v.raw().cast_signed()
}

/// Converts a 64-bit C `value` ([`CamlValue`]) to a [`RuntimeValue`].
///
/// # Arguments
/// * `v` - Raw 64-bit C `value` ([`CamlValue`]).
///
/// # Returns
/// Equivalent [`RuntimeValue`].
#[must_use]
pub const fn from_c_val(v: CamlValue) -> RuntimeValue {
    RuntimeValue::from_raw(v.cast_unsigned())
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
    state.remembered_set = AbiPtr64::from_mut_ptr((&raw mut *remembered).cast::<u8>());
    let _ = ACTIVE_THREAD_DOMAIN_COUNT.fetch_add(1, Ordering::SeqCst);
    rt.stw.register_domain(dom_id, &state);
    let empty_arr = RuntimeValue::atom(BlockTag::Structured(0)).raw();
    let bt_on = runparam.backtrace == BacktraceRecordingMode::Enabled;
    Box::new(ThreadDomainContext {
        state,
        minor_arena: arena,
        remembered,
        minor_stats: MinorGcStats::default(),
        hw_fibers: fiber_engine::DomainFiberEngine::new(init_sp),
        dls_state: Box::new(empty_arr),
        dynamic_traps: BTreeMap::new(),
        next_trap_tok: 1,
        runparam,
        last_safepoint_sp: AtomicUsize::new(init_sp),
        backtrace_enabled: bt_on,
        last_raw_backtrace: Vec::new(),
    })
}

/// Returns the number of currently attached OS thread domains without acquiring any mutex.
///
/// # Returns
/// Count of currently attached OS thread domains.
#[must_use]
pub(crate) fn active_thread_domain_count() -> usize {
    ACTIVE_THREAD_DOMAIN_COUNT.load(Ordering::SeqCst)
}

/// Detaches a spawned OS thread domain upon exit, releasing claimed major slabs and recycling its minor arena via [`Drop`].
pub(crate) fn detach_current_thread_domain() {
    let token = tls_clear_domain_ctx();
    let _ = detach_domain_by_token(token);
}

/// Inserts or updates `(name, raw_val)` in `GlobalFfiRuntime::named_values` and roots new slots in `global_roots`.
///
/// # Arguments
/// * `name` - Registered C callback / exception lookup key.
/// * `raw_val` - 64-bit C `value` ([`CamlValue`]) to store.
fn upsert_named_value_slot(name: &str, raw_val: CamlValue) {
    let mut guard = global_runtime()
        .named_values
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(existing) = guard.get_mut(name) {
        **existing = raw_val;
    } else {
        let mut slot = Box::new(raw_val);
        let slot_u64 = (&raw mut *slot).cast::<u64>();
        with_global_roots_write(|roots| {
            let _ = roots.register_global(slot_u64);
        });
        guard.insert(name.to_owned(), slot);
    }
}

/// Registers or updates a named OCaml value in `GlobalFfiRuntime::named_values` (`Callback.register`).
///
/// # Arguments
/// * `name` - Registered C callback lookup key.
/// * `val` - OCaml [`RuntimeValue`] to root and associate with `name`.
pub(crate) fn register_named_value_rust(name: &str, val: RuntimeValue) {
    upsert_named_value_slot(name, to_c_val(val));
}

/// Cold-path OS thread domain attachment implementation supporting an optional pre-assigned domain ID.
///
/// # Arguments
/// * `preassigned_id` - `Some(id)` reserved by `Domain.spawn` on the parent thread, or `None` for fresh allocation.
///
/// # Returns
/// Non-null `*mut ThreadDomainContext` stored in both `thread_domain_table()` and OS TLS.
#[cold]
fn attach_current_thread_domain_inner(preassigned_id: Option<usize>) -> *mut ThreadDomainContext {
    let dom_id = DomainId(preassigned_id.unwrap_or_else(allocate_fresh_domain_id));
    let mut boxed = init_thread_domain_context_with_id(dom_id);
    let ptr = &raw mut *boxed;
    let mut guard = thread_domain_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.push(boxed);
    drop(guard);
    tls_set_domain_ctx(ptr, DomainExitToken::for_domain(dom_id));
    ptr
}

/// Runs `f` with exclusive access to all currently attached [`ThreadDomainContext`] boxes (`rank 1`).
///
/// # Arguments
/// * `f` - Closure inspecting or mutating `&mut [Box<ThreadDomainContext>]`.
///
/// # Returns
/// Result of `f`.
pub(crate) fn with_all_thread_domains<R, F: FnOnce(&mut [Box<ThreadDomainContext>]) -> R>(
    f: F,
) -> R {
    let mut guard = thread_domain_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    f(&mut guard)
}

/// Sets the safepoint interrupt limit on every attached domain so asynchronous POSIX signals
/// are delivered promptly at the next allocation or safepoint.
pub(crate) fn interrupt_all_active_domains_for_signal() {
    let guard = thread_domain_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for dom in guard.iter() {
        dom.state.signal_interrupt();
    }
}

/// Restores `normal_young_limit()` on every attached domain once queued asynchronous POSIX signals
/// have been drained so fast-path minor bump allocation resumes immediately.
pub(crate) fn clear_all_domains_signal_interrupt() {
    let guard = thread_domain_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for dom in guard.iter() {
        dom.state.clear_interrupt();
    }
}

/// RAII guard temporarily transitioning a `BlockingSection` thread (e.g., registered via
/// `caml_c_thread_register` without an explicit `caml_acquire_runtime_system`) into `Mutator` mode
/// for the duration of a runtime primitive, restoring `BlockingSection` on drop.
pub(crate) struct ScopedMutatorEntry {
    /// `Some(dom)` when this guard transitioned `dom` from `BlockingSection` to `Mutator`.
    reenter_blocking: Option<DomainId>,
}

impl ScopedMutatorEntry {
    /// Enters `Mutator` mode if the calling attached thread is currently in `BlockingSection`.
    ///
    /// # Arguments
    /// * `caller_sp` - Approximate caller stack pointer recorded on `last_safepoint_sp`.
    ///
    /// # Returns
    /// Armed [`ScopedMutatorEntry`] guard.
    #[must_use]
    pub(crate) fn enter(caller_sp: usize) -> Self {
        let ctx_ptr = ensure_thread_domain_ctx_ptr();
        // SAFETY: `ctx_ptr` belongs to the calling OS thread.
        let dom = unsafe {
            (*ctx_ptr)
                .last_safepoint_sp
                .store(caller_sp, Ordering::Release);
            (*ctx_ptr).state.domain_id_typed()
        };
        let stw = &global_runtime().stw;
        if stw.domain_mode(dom).ok() == Some(DomainExecMode::BlockingSection) {
            let _ = stw.leave_blocking_section(dom);
            return Self {
                reenter_blocking: Some(dom),
            };
        }
        Self {
            reenter_blocking: None,
        }
    }
}

impl Drop for ScopedMutatorEntry {
    fn drop(&mut self) {
        if let Some(dom) = self.reenter_blocking {
            let _ = global_runtime().stw.enter_blocking_section(dom);
        }
    }
}

/// Attaches a newly spawned child domain thread using `preassigned_id` reserved prior to `std::thread::spawn`.
///
/// # Arguments
/// * `preassigned_id` - Domain identifier reserved on the spawning parent thread via [`allocate_fresh_domain_id`].
pub(crate) fn attach_thread_domain_with_id(preassigned_id: usize) {
    let _ = attach_current_thread_domain_inner(Some(preassigned_id));
}

/// Returns the non-null `*mut ThreadDomainContext` for the calling OS thread via zero-cost TLS lookup.
///
/// # Returns
/// Non-null `*mut ThreadDomainContext`.
#[inline]
fn ensure_thread_domain_ctx_ptr() -> *mut ThreadDomainContext {
    let cached = tls_get_domain_ctx();
    if !cached.is_null() {
        return cached;
    }
    attach_current_thread_domain_inner(None)
}

/// Runs `f` with mutable access to a single open channel `ch_id` without locking `GlobalFfiInner` or other channels.
///
/// # Arguments
/// * `ch_id` - Channel descriptor handle.
/// * `f` - Closure operating on `&mut program_entry::RuntimeChannel`.
///
/// # Returns
/// `Some(result)` if `ch_id` exists in `GlobalFfiRuntime::channels`, or `None`.
pub(crate) fn with_channel_mut<R, F: FnOnce(&mut program_entry::RuntimeChannel) -> R>(
    ch_id: i64,
    f: F,
) -> Option<R> {
    let ch_arc = {
        let map_guard = global_runtime()
            .channels
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        map_guard.get(&ch_id).cloned()
    }?;
    let mut ch_guard = ch_arc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    Some(f(&mut ch_guard))
}

/// Runs `f` under shared read access to the global [`ChannelTable`].
///
/// # Arguments
/// * `f` - Closure inspecting `&ChannelTable`.
///
/// # Returns
/// Result of `f`.
pub(crate) fn with_channels_read<R, F: FnOnce(&ChannelTable) -> R>(f: F) -> R {
    let guard = global_runtime()
        .channels
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    f(&guard)
}

/// Runs `f` under exclusive write access to the global [`ChannelTable`].
///
/// # Arguments
/// * `f` - Closure mutating `&mut ChannelTable`.
///
/// # Returns
/// Result of `f`.
pub(crate) fn with_channels_write<R, F: FnOnce(&mut ChannelTable) -> R>(f: F) -> R {
    let mut guard = global_runtime()
        .channels
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    f(&mut guard)
}

/// Runs `f` with mutable access to the current thread's [`ThreadDomainContext`].
///
/// # Arguments
/// * `f` - Closure operating on `&mut ThreadDomainContext`.
///
/// # Returns
/// Result of `f`.
pub(crate) fn with_thread_domain<R, F: FnOnce(&mut ThreadDomainContext) -> R>(f: F) -> R {
    let ctx_ptr = ensure_thread_domain_ctx_ptr();
    // SAFETY: `ctx_ptr` points to a heap-pinned `Box<ThreadDomainContext>` owned exclusively by this thread.
    unsafe { f(&mut *ctx_ptr) }
}

/// Ensures the calling thread has an attached [`ThreadDomainContext`], returning its `*mut CamlDomainState`.
///
/// # Returns
/// Non-null `*mut CamlDomainState`.
pub(crate) fn ensure_thread_domain_ptr() -> *mut CamlDomainState {
    with_thread_domain(|ctx| &raw mut *ctx.state)
}

/// Executes `f` under exclusive write access to [`GlobalFfiRuntime::global_roots`] without locking `major_heap`.
///
/// # Arguments
/// * `f` - Closure mutating `&mut GlobalRootSet`.
///
/// # Returns
/// Result of `f`.
pub(crate) fn with_global_roots_write<R, F: FnOnce(&mut GlobalRootSet) -> R>(f: F) -> R {
    let mut guard = global_runtime()
        .global_roots
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    f(&mut guard)
}

/// Executes `f` under exclusive write access to [`GlobalFfiRuntime::frametables`].
///
/// # Arguments
/// * `f` - Closure mutating `&mut FrametableRegistry`.
///
/// # Returns
/// Result of `f`.
pub(crate) fn with_frametables_write<R, F: FnOnce(&mut FrametableRegistry) -> R>(f: F) -> R {
    let mut guard = global_runtime()
        .frametables
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    f(&mut guard)
}

/// Executes `f` holding shared read guards on `global_roots` (rank 2) and `frametables` (rank 3)
/// **without** locking [`GlobalFfiInner`] (enabling concurrent lock-free multi-domain minor GC!).
///
/// # Arguments
/// * `f` - Closure operating on `(&GlobalRootSet, &FrametableRegistry)`.
///
/// # Returns
/// Result of `f`.
pub(crate) fn with_gc_roots_and_frametables<
    R,
    F: FnOnce(&GlobalRootSet, &FrametableRegistry) -> R,
>(
    f: F,
) -> R {
    program_entry::ensure_linked_executable_stackmaps_registered();
    let roots_guard = global_runtime()
        .global_roots
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let ft_guard = global_runtime()
        .frametables
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    f(&roots_guard, &ft_guard)
}

/// Synchronizes [`GlobalFfiRuntime::has_dirty_direct_shr`] and [`GlobalFfiRuntime::has_inline_method_caches`]
/// while `inner` is still locked so lock-free `Acquire` loads in minor GC observe exact committed state.
///
/// # Arguments
/// * `rt` - Singleton [`GlobalFfiRuntime`].
/// * `inner` - Locked [`GlobalFfiInner`].
fn sync_global_inner_atomic_flags(rt: &GlobalFfiRuntime, inner: &GlobalFfiInner) {
    rt.has_dirty_direct_shr.store(
        inner.major_heap.has_dirty_direct_shr_blocks(),
        Ordering::Release,
    );
    rt.has_inline_method_caches.store(
        !inner.inline_method_cache_slots.is_empty() || !inner.method_cache.is_empty(),
        Ordering::Release,
    );
}

/// Returns the current `Acquire` state of the lock-free `has_dirty_direct_shr` indicator.
///
/// # Returns
/// `true` if un-drained scannable direct `alloc_shr` blocks exist.
#[must_use]
pub fn has_dirty_direct_shr_flag() -> bool {
    global_runtime()
        .has_dirty_direct_shr
        .load(Ordering::Acquire)
}

/// Returns the current `Acquire` state of the lock-free `has_inline_method_caches` indicator.
///
/// # Returns
/// `true` if OO inline method caches are active.
#[must_use]
pub fn has_inline_method_caches_flag() -> bool {
    global_runtime()
        .has_inline_method_caches
        .load(Ordering::Acquire)
}

/// Polls any pending STW barrier on the calling mutator thread before acquiring ranked locks.
pub(crate) fn poll_current_domain_stw_if_attached() {
    let sp_anchor: u64 = 0;
    let dom = with_thread_domain(|tctx| {
        tctx.last_safepoint_sp
            .store((&raw const sp_anchor).addr(), Ordering::Release);
        tctx.state.domain_id_typed()
    });
    let _ = global_runtime().stw.poll_safepoint(dom);
}

/// Acquires `GlobalFfiRuntime::inner` while cooperating with active STW handshakes on contention.
///
/// # Arguments
/// * `rt` - Singleton [`GlobalFfiRuntime`].
///
/// # Returns
/// Locked [`MutexGuard`] over [`GlobalFfiInner`].
fn lock_inner_stw_aware(rt: &'static GlobalFfiRuntime) -> MutexGuard<'static, GlobalFfiInner> {
    if let Ok(fast_guard) = rt.inner.try_lock() {
        return fast_guard;
    }
    let sp_anchor: u64 = 0;
    let raw = tls_get_domain_ctx();
    let dom_opt = (!raw.is_null()).then(|| {
        // SAFETY: `raw` is the calling thread's live `ThreadDomainContext`.
        unsafe {
            (*raw)
                .last_safepoint_sp
                .store((&raw const sp_anchor).addr(), Ordering::Release);
            (*raw).state.domain_id_typed()
        }
    });
    loop {
        let _ = dom_opt.map(|dom| rt.stw.poll_safepoint(dom));
        if let Ok(guard) = rt.inner.try_lock() {
            return guard;
        }
        std::thread::yield_now();
    }
}

/// Executes `f` holding shared read guards on `global_roots` (rank 2) and `frametables` (rank 3)
/// followed by `inner` (rank 4).
///
/// # Arguments
/// * `f` - Closure operating on `(&GlobalRootSet, &FrametableRegistry, &mut GlobalFfiInner)`.
///
/// # Returns
/// Result of `f`.
pub(crate) fn with_gc_roots_frametables_and_inner<
    R,
    F: FnOnce(&GlobalRootSet, &FrametableRegistry, &mut GlobalFfiInner) -> R,
>(
    f: F,
) -> R {
    program_entry::ensure_linked_executable_stackmaps_registered();
    poll_current_domain_stw_if_attached();
    with_gc_roots_frametables_and_inner_no_poll(f)
}

/// Acquires `global_roots` (rank 2), `frametables` (rank 3), and `inner` (rank 4) without polling
/// STW (`rank 0`), safe to invoke while already inside an STW callback holding `thread_domain_table()` (`rank 1`).
///
/// # Arguments
/// * `f` - Closure operating on `(&GlobalRootSet, &FrametableRegistry, &mut GlobalFfiInner)`.
///
/// # Returns
/// Result of `f`.
pub(crate) fn with_gc_roots_frametables_and_inner_no_poll<
    R,
    F: FnOnce(&GlobalRootSet, &FrametableRegistry, &mut GlobalFfiInner) -> R,
>(
    f: F,
) -> R {
    let rt = global_runtime();
    let roots_guard = rt
        .global_roots
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let ft_guard = rt
        .frametables
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut inner_guard = rt
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let out = f(&roots_guard, &ft_guard, &mut inner_guard);
    sync_global_inner_atomic_flags(rt, &inner_guard);
    drop(inner_guard);
    drop(ft_guard);
    drop(roots_guard);
    out
}

/// Executes `f` under the process-wide [`GlobalFfiInner`] mutex (`rank 4`) without polling STW (`rank 0`),
/// for callers already holding outer `global_roots`/`frametables` guards or detaching a domain context.
///
/// # Arguments
/// * `f` - Closure operating on `&mut GlobalFfiInner`.
///
/// # Returns
/// Result of `f`.
pub(crate) fn with_global_inner_no_poll<R, F: FnOnce(&mut GlobalFfiInner) -> R>(f: F) -> R {
    let rt = global_runtime();
    let mut guard = rt
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let out = f(&mut guard);
    sync_global_inner_atomic_flags(rt, &guard);
    drop(guard);
    out
}

/// Executes `f` under the process-wide [`GlobalFfiInner`] mutex, dropping the lock immediately on return.
///
/// # Arguments
/// * `f` - Closure operating on `&mut GlobalFfiInner`.
///
/// # Returns
/// Result of `f`.
pub(crate) fn with_global_inner<R, F: FnOnce(&mut GlobalFfiInner) -> R>(f: F) -> R {
    let rt = global_runtime();
    let mut guard = lock_inner_stw_aware(rt);
    let out = f(&mut guard);
    sync_global_inner_atomic_flags(rt, &guard);
    drop(guard);
    out
}

/// Promotes all live young blocks on the current thread into the major heap and resets `young_ptr`.
///
/// Scans `.llvm_stackmaps` / `%gc_frame` slots, `local_roots`, globals, and remembered sets, using
/// lock-free thread-local `BiBOP` slabs whenever `MajorHeap` is idle.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if a `CAMLparam` root frame is corrupted.
pub fn promote_current_domain_minor() -> OlangResult<()> {
    let sp_anchor: u64 = 0;
    let caller_sp = (&raw const sp_anchor).addr();
    let _mutator = ScopedMutatorEntry::enter(caller_sp);
    with_thread_domain(|tctx| concurrency_and_gc::promote_domain_minor_auto(tctx, caller_sp))
}

/// Runs an automatic major GC cycle after `@olang_rt_call_gc` across single- or multi-domain
/// workloads when live words exceed the configured `OCAMLRUNPARAM` `o=<space_overhead>` threshold.
///
/// # Arguments
/// * `caller_sp` - Native stack pointer anchored at or below `@olang_rt_call_gc`.
pub(crate) fn maybe_trigger_auto_major_at_safepoint(caller_sp: usize) {
    let space_ovh = with_thread_domain(|tctx| {
        usize::try_from(tctx.runparam.space_overhead.percent()).unwrap_or(120)
    });
    let should_run = with_thread_domain(|tctx| {
        with_global_inner(|inner| {
            inner
                .major_heap
                .flush_domain_cache_stats(&mut tctx.state.major_slab_cache);
            inner.major_heap.should_trigger_auto_major(space_ovh)
        })
    });
    if should_run {
        concurrency_and_gc::run_full_major_gc_cycle(caller_sp);
    }
}

/// Unwraps `res` or raises OCaml `Invalid_argument(err.to_string())` across the active exception trap.
///
/// # Arguments
/// * `res` - Fallible runtime result.
///
/// # Returns
/// Unwrapped `T` when `Ok`.
pub(crate) fn or_raise_invalid_arg<T>(res: OlangResult<T>) -> T {
    match res {
        Ok(val) => val,
        #[cfg(target_family = "wasm")]
        Err(err) => {
            if let OlangError::RuntimeFault { reason, .. } = &err {
                raise_named_with_rust_str("Invalid_argument", reason);
            }
            if let OlangError::InvalidDomainValue { constraint, .. } = &err {
                raise_named_with_rust_str("Invalid_argument", constraint);
            }
            if let OlangError::IntegerOutOfRange { bounds, .. } = &err {
                raise_named_with_rust_str("Invalid_argument", bounds);
            }
            raise_named_with_rust_str("Invalid_argument", "olang_rt fault");
        }
        #[cfg(not(target_family = "wasm"))]
        Err(err) => raise_named_with_rust_str("Invalid_argument", &err.to_string()),
    }
}

/// Looks up a built-in or user-registered named value in `GlobalFfiRuntime::named_values`.
///
/// # Arguments
/// * `name` - Registered slot key.
///
/// # Returns
/// `Some(val)` if registered, or `None`.
pub(crate) fn lookup_named_slot_val(name: &str) -> Option<RuntimeValue> {
    ensure_builtin_exns_registered();
    let guard = global_runtime()
        .named_values
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.get(name).map(|b| from_c_val(**b))
}

/// Allocates a unified `EXN_PACKET_TAG_BYTE` (`244`) exception packet `[payload..., tagged_hash, name_str]`.
///
/// # Arguments
/// * `exn_name` - Exception constructor name.
/// * `payload` - Ordered payload `RuntimeValue` words.
///
/// # Returns
/// Allocated exception packet [`RuntimeValue`].
pub(crate) fn alloc_exn_packet_named(exn_name: &str, payload: &[u64]) -> RuntimeValue {
    let mut acc: u32 = 0;
    for &byte in exn_name.as_bytes() {
        acc = acc.wrapping_mul(223).wrapping_add(u32::from(byte));
    }
    let hash_i64 = i64::from(acc & 0x7FFF_FFFF);
    let tagged_hash = RuntimeValue::from_i64_wrapping(hash_i64).raw();
    with_global_inner(|inner| {
        let name_val = inner
            .major_heap
            .alloc_string(exn_name.as_bytes())
            .unwrap_or(RuntimeValue::UNIT);
        let mut words = Vec::with_capacity(payload.len().saturating_add(2));
        words.extend_from_slice(payload);
        words.push(tagged_hash);
        words.push(name_val.raw());
        let wo = u64::try_from(words.len()).unwrap_or(2);
        let b = Wosize::new(wo)
            .and_then(|w| {
                inner.major_heap.alloc_shr(
                    w,
                    BlockTag::Structured(EXN_PACKET_TAG_BYTE),
                    RuntimeValue::UNIT.raw(),
                    None,
                )
            })
            .unwrap_or(RuntimeValue::UNIT);
        // SAFETY: `b` is freshly allocated with `words.len()` payload slots.
        unsafe { write_block_words_unchecked(b, &words) };
        b
    })
}

/// Extracts the constructor name from an `Object_tag` exception tag `value` (`"Exn"` fallback).
///
/// # Arguments
/// * `tag_rv` - Registered exception constructor [`RuntimeValue`].
///
/// # Returns
/// Constructor name string.
fn extract_exn_ctor_name(tag_rv: RuntimeValue) -> String {
    // SAFETY: `read_field(0)` checks `tag_rv` is a block with `wosize >= 1`; `string_bytes` checks `String_tag`.
    unsafe { tag_rv.read_field(0) }
        .ok()
        .and_then(|name_rv| unsafe { name_rv.string_bytes().ok() })
        .map_or_else(
            || String::from("Exn"),
            |bytes| String::from_utf8_lossy(bytes).into_owned(),
        )
}

/// Allocates a unary `[msg, tagged_hash, name_str]` exception packet and raises it non-locally.
///
/// # Arguments
/// * `exn_name` - Registered exception constructor name.
/// * `msg` - Diagnostic message string.
pub(crate) fn raise_named_with_rust_str(exn_name: &str, msg: &str) -> ! {
    let msg_val = with_global_inner(|inner| {
        inner
            .major_heap
            .alloc_string(msg.as_bytes())
            .unwrap_or(RuntimeValue::UNIT)
    });
    let bucket = alloc_exn_packet_named(exn_name, &[msg_val.raw()]);
    // SAFETY: Jumping to active `CamlDomainState::exn_handler` with zero live MutexGuards.
    unsafe { raise_raw_bucket_noreturn(bucket.raw()) }
}

/// Restores `local_roots` and `exn_handler` from `CamlDomainState::exn_handler` and unwinds via
/// [`arch_restore_context`].
///
/// # Arguments
/// * `bucket_bits` - Raw 64-bit OCaml exception packet word.
///
/// # Safety
/// Caller must ensure an active [`ActiveExnTrap`] frame is installed on the current domain's
/// `exn_handler` (via [`catch_caml_exception`] or [`caml_callback_exn`]) and no Rust `Drop` guards
/// are live between this call and the trap frame.
/// Unwinds across `CamlDomainState::exn_handler` without overwriting `last_raw_backtrace`.
///
/// # Arguments
/// * `bucket_bits` - Raw 64-bit OCaml exception packet word.
///
/// # Safety
/// Caller must ensure an active [`ActiveExnTrap`] frame is installed on the current domain.
unsafe fn raise_raw_bucket_without_backtrace(bucket_bits: u64) -> ! {
    let ds = ensure_thread_domain_ptr();
    // SAFETY: `ds` is valid for the current thread; `exn_handler` was set from a 16B-aligned `ActiveExnTrap`.
    let trap_addr = unsafe { (*ds).exn_handler }.addr();
    let trap_ptr = ptr::with_exposed_provenance::<ActiveExnTrap>(trap_addr);
    // SAFETY: `trap_ptr` points to the live `ActiveExnTrap` on an ancestor stack frame.
    unsafe {
        (*ds).exn_handler = (*trap_ptr).prev_exn_handler;
        (*ds).local_roots = (*trap_ptr).saved_local_roots;
        arch_restore_context(&raw const (*trap_ptr).ctx, bucket_bits)
    }
}

/// Restores `local_roots` and `exn_handler` from `CamlDomainState::exn_handler` and unwinds via
/// [`arch_restore_context`], recording a raw PC backtrace when `backtrace_enabled` is active.
///
/// # Arguments
/// * `bucket_bits` - Raw 64-bit OCaml exception packet word.
///
/// # Safety
/// Caller must ensure an active [`ActiveExnTrap`] frame is installed on the current domain's
/// `exn_handler` (via [`catch_caml_exception`] or [`caml_callback_exn`]) and no Rust `Drop` guards
/// are live between this call and the trap frame.
pub(crate) unsafe fn raise_raw_bucket_noreturn(bucket_bits: u64) -> ! {
    backtrace::maybe_record_backtrace_on_raise();
    // SAFETY: Caller upholds `raise_raw_bucket_without_backtrace` trap contract.
    unsafe { raise_raw_bucket_without_backtrace(bucket_bits) }
}

/// Raises an OCaml exception [`RuntimeValue`] while recording a fresh callstack backtrace.
///
/// # Arguments
/// * `exn_rv` - Exception packet [`RuntimeValue`].
pub(crate) fn raise_caml_value(exn_rv: RuntimeValue) -> ! {
    // SAFETY: Invoked inside an active OCaml exception trap context.
    unsafe { raise_raw_bucket_noreturn(exn_rv.raw()) }
}

/// Raises an OCaml exception [`RuntimeValue`] while preserving `last_raw_backtrace` (`%raise_with_backtrace`).
///
/// # Arguments
/// * `exn_rv` - Exception packet [`RuntimeValue`].
pub(crate) fn raise_caml_value_preserving_backtrace(exn_rv: RuntimeValue) -> ! {
    // SAFETY: Invoked inside an active OCaml exception trap context.
    unsafe { raise_raw_bucket_without_backtrace(exn_rv.raw()) }
}

/// Body trampoline invoked by [`arch_try_call`] inside [`catch_caml_exception`].
///
/// # Arguments
/// * `closure_ptr_addr` - Exposed provenance address of stack-pinned `&mut dyn FnMut() -> RuntimeValue`.
///
/// # Returns
/// Raw 64-bit `RuntimeValue` bits.
extern "C" fn catch_trampoline_entry(closure_ptr_addr: usize) -> u64 {
    let fn_ptr =
        ptr::with_exposed_provenance_mut::<&mut dyn FnMut() -> RuntimeValue>(closure_ptr_addr);
    // SAFETY: `fn_ptr` points to the stack-pinned `dyn FnMut` in `catch_caml_exception`.
    let f = unsafe { &mut *fn_ptr };
    f().raw()
}

/// Executes `body` inside an installed hardware `ActiveExnTrap` frame, catching any `caml_raise*`
/// or `olang_rt_raise` unwind cleanly as `ArchCatchOutcome::Raised(bucket_bits)`.
///
/// # Arguments
/// * `body` - Closure returning a [`RuntimeValue`] when no OCaml exception is raised.
///
/// # Returns
/// [`ArchCatchOutcome::Returned`] or [`ArchCatchOutcome::Raised`].
pub fn catch_caml_exception<F: FnMut() -> RuntimeValue>(mut body: F) -> ArchCatchOutcome {
    let ds = ensure_thread_domain_ptr();
    // SAFETY: `ds` is the current thread's `CamlDomainState`.
    let prev_exn = unsafe { (*ds).exn_handler };
    // SAFETY: `ds` is the current thread's `CamlDomainState`.
    let saved_roots = unsafe { (*ds).local_roots };
    let mut trap = ActiveExnTrap {
        ctx: MachineContext::zeroed(),
        prev_exn_handler: prev_exn,
        saved_local_roots: saved_roots,
    };
    let trap_abi = AbiPtr64::from_mut_ptr((&raw mut trap).cast::<u8>());
    // SAFETY: `trap` is 16B-aligned on the stack for the duration of `arch_try_call`.
    unsafe { (*ds).exn_handler = trap_abi };

    let mut dyn_ref: &mut dyn FnMut() -> RuntimeValue = &mut body;
    let dyn_addr = (&raw mut dyn_ref).expose_provenance();
    // SAFETY: `&raw mut trap.ctx` is field 0 of `trap` and outlives `catch_trampoline_entry`.
    let outcome = unsafe { arch_try_call(&raw mut trap.ctx, catch_trampoline_entry, dyn_addr) };
    if let ArchCatchOutcome::Returned(_) = outcome {
        // SAFETY: Normal return path restores `prev_exn`.
        unsafe { (*ds).exn_handler = prev_exn };
    }
    outcome
}

/// Allocates a `Custom_tag` (`255`) block with `payload_bytes` inline payload bytes.
///
/// # Arguments
/// * `ops` - Non-null `*const CustomOperations`.
/// * `payload_bytes` - Inline payload byte size.
/// * `dependent_bytes` - Dependent off-heap memory bytes for GC pacing.
///
/// # Returns
/// Allocated `Custom_tag` [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `ops` is null or allocation fails.
pub(crate) fn alloc_custom_internal(
    ops: *const CustomOperations,
    payload_bytes: usize,
    dependent_bytes: usize,
) -> OlangResult<RuntimeValue> {
    if ops.is_null() {
        return Err(OlangError::RuntimeFault {
            subsystem: "custom",
            reason: String::from("caml_alloc_custom: null custom_operations pointer"),
        });
    }
    let payload_words = payload_bytes.div_ceil(8);
    let total_words = payload_words.saturating_add(1);
    let wosize = Wosize::new(u64::try_from(total_words).unwrap_or(0))?;
    let ops_word = u64::try_from(ops.addr()).unwrap_or(0);
    // SAFETY: `ops` was checked non-null.
    let fin_hook = unsafe { (*ops).finalize };
    let _ = ensure_thread_domain_ctx_ptr();
    let blk_res = with_global_inner(|guard| -> OlangResult<RuntimeValue> {
        let blk = guard
            .major_heap
            .alloc_shr(wosize, BlockTag::Custom, 0, fin_hook)?;
        let ptr = blk.as_block_ptr()?;
        // SAFETY: Word 0 of `Custom_tag` block stores `ops`.
        unsafe { ptr.write(ops_word) };
        if dependent_bytes >= 65_536 {
            let mut blk_root = blk.raw();
            let root_slots: [*mut u64; 1] = [&raw mut blk_root];
            // SAFETY: `blk_root` is a valid root slot during opportunistic idle pacing slice.
            let _ = unsafe {
                guard
                    .major_heap
                    .major_slice(MajorSliceMode::Idle { work_budget: 32 }, &root_slots)
            };
        }
        Ok(blk)
    });
    let blk = blk_res?;
    memprof::maybe_sample_allocation(
        blk,
        wosize.words(),
        false,
        memprof::MemprofAllocSource::Custom,
    );
    Ok(blk)
}

/// Reads a NUL-terminated C string (`NULL` treated as `""`).
///
/// # Arguments
/// * `ptr` - Nullable C string pointer.
///
/// # Returns
/// Borrowed byte slice excluding trailing NUL.
///
/// # Safety
/// Caller must pass `NULL` or a valid NUL-terminated C string.
const unsafe fn c_str_bytes<'a>(ptr: *const c_char) -> &'a [u8] {
    if ptr.is_null() {
        b""
    } else {
        // SAFETY: Caller guarantees `ptr` is a NUL-terminated C string.
        unsafe { CStr::from_ptr(ptr).to_bytes() }
    }
}

/// Returns the calling thread's `struct caml_domain_state *` (`<caml/domain_state.h>`).
///
/// # Returns
/// Non-null `*mut CamlDomainState` for the executing thread.
///
/// # Safety
/// Safe to invoke from any OCaml mutator or C FFI thread; returned pointer remains valid
/// until thread exit.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_domain_state_ptr() -> *mut CamlDomainState {
    ensure_thread_domain_ptr()
}

/// Returns `&Caml_state->local_roots` (`<caml/memory.h>` `CAMLparam*` / `CAMLlocal*`).
///
/// # Returns
/// Non-null `*mut AbiPtr64<CamlRootsBlock>`.
///
/// # Safety
/// Returned pointer addresses the calling thread's TLS `CamlDomainState::local_roots` field.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_local_roots_ptr() -> *mut AbiPtr64<CamlRootsBlock> {
    let ds = ensure_thread_domain_ptr();
    // SAFETY: `ds` is non-null and valid on the current thread.
    unsafe { &raw mut (*ds).local_roots }
}

/// Computes the exact byte length of `String_tag` block `s` (`<caml/mlvalues.h>`).
///
/// # Arguments
/// * `s` - OCaml `String_tag` `value`.
///
/// # Returns
/// Byte length excluding padding and trailing NUL byte.
///
/// # Safety
/// Caller must pass a live `String_tag` heap block `s`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_string_length(s: CamlValue) -> CamlSize {
    let v = from_c_val(s);
    // SAFETY: Caller guarantees `s` is a live `String_tag` block.
    u64::try_from(or_raise_invalid_arg(unsafe { v.string_len() })).unwrap_or(0)
}

/// Generational GC write barrier storing `val` into `*fp` (`<caml/memory.h>` `Store_field`).
///
/// # Arguments
/// * `fp` - Destination field pointer `&Field(block, offset)`.
/// * `val` - Uniform OCaml `value` to write.
///
/// # Safety
/// Caller must ensure `fp` points to a valid mutable heap-block field word.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_modify(fp: *mut CamlValue, val: CamlValue) {
    if fp.is_null() {
        return;
    }
    let sp_anchor: u64 = 0;
    let caller_sp = (&raw const sp_anchor).addr();
    let field_u64 = fp.cast::<u64>();
    let mut new_rv = from_c_val(val);
    if active_thread_domain_count() > 1 {
        let should_promote = with_thread_domain(|tctx| {
            let ystart = tctx.state.young_start.addr();
            let yend = tctx.state.young_end.addr();
            is_young_block(&tctx.state, new_rv) && !(ystart..yend).contains(&fp.addr())
        });
        if should_promote {
            let [promoted] = concurrency_and_gc::ensure_promoted_to_major([new_rv], caller_sp);
            new_rv = promoted;
        }
    }
    with_thread_domain(|tctx| {
        // SAFETY: Caller guarantees `field_u64` is a writable 8-byte-aligned heap field slot.
        unsafe { field_u64.write(new_rv.raw()) };
        let start = tctx.state.young_start.addr();
        let end = tctx.state.young_end.addr();
        if !(start..end).contains(&field_u64.addr()) && is_young_block(&tctx.state, new_rv) {
            tctx.remembered.insert(field_u64);
        }
    });
}

/// Initializing store into an uninitialized heap block slot (`<caml/memory.h>`).
///
/// # Arguments
/// * `fp` - Destination slot `&Field(block, offset)`.
/// * `val` - Initial OCaml `value`.
///
/// # Safety
/// Caller must ensure `fp` is a valid writable slot inside a freshly allocated block.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_initialize(fp: *mut CamlValue, val: CamlValue) {
    // SAFETY: Delegating to `caml_modify` preserves major->young remembered-set invariants safely.
    unsafe { caml_modify(fp, val) };
}

/// Registers a C global `value` root (`<caml/memory.h>`).
///
/// # Arguments
/// * `root_addr` - Address of static/global `value` variable.
///
/// # Safety
/// Caller must keep `root_addr` valid and word-aligned until `caml_remove_global_root`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_register_global_root(root_addr: *mut CamlValue) {
    with_global_roots_write(|roots| {
        let _ = roots.register_global(root_addr.cast::<u64>());
    });
}

/// Unregisters a C global `value` root (`<caml/memory.h>`).
///
/// # Arguments
/// * `root_addr` - Previously registered `value *` address.
///
/// # Safety
/// Safe for any pointer previously passed to `caml_register_global_root`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_remove_global_root(root_addr: *mut CamlValue) {
    with_global_roots_write(|roots| {
        roots.remove_global(root_addr.cast::<u64>());
    });
}

/// Registers a generational C global `value` root (`<caml/memory.h>`).
///
/// # Arguments
/// * `root_addr` - Address of generational global `value` variable.
///
/// # Safety
/// Caller must keep `root_addr` valid until `caml_remove_generational_global_root`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_register_generational_global_root(root_addr: *mut CamlValue) {
    with_global_roots_write(|roots| {
        let _ = roots.register_generational(root_addr.cast::<u64>());
    });
}

/// Unregisters a generational C global `value` root (`<caml/memory.h>`).
///
/// # Arguments
/// * `root_addr` - Previously registered generational `value *` address.
///
/// # Safety
/// Safe for any pointer previously passed to `caml_register_generational_global_root`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_remove_generational_global_root(root_addr: *mut CamlValue) {
    with_global_roots_write(|roots| {
        roots.remove_generational(root_addr.cast::<u64>());
    });
}

/// Updates a generational global root slot to `newval` (`<caml/memory.h>`).
///
/// # Arguments
/// * `root_addr` - Registered generational global root slot.
/// * `newval` - Replacement OCaml `value`.
///
/// # Safety
/// Caller must pass a valid writable `value *` slot.
#[unsafe(no_mangle)]
pub const unsafe extern "C" fn caml_modify_generational_global_root(
    root_addr: *mut CamlValue,
    newval: CamlValue,
) {
    if !root_addr.is_null() {
        // SAFETY: `root_addr` was checked non-null; generational roots are scanned by minor/major GC.
        unsafe { root_addr.write(newval) };
    }
}

/// Internal heap allocation helper routing `<= MAX_YOUNG_WOSIZE` to the young bump arena
/// (triggering minor promotion on overflow) and larger blocks directly to `MajorHeap`.
///
/// # Arguments
/// * `wosize` - Payload word count (`0` returns canonical atom).
/// * `tag_byte` - Raw header tag byte.
/// * `target` - [`AllocTarget::YoungPreferred`] or [`AllocTarget::MajorOnly`].
///
/// # Returns
/// Allocated [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on invalid `wosize` or allocation failure.
pub(crate) fn alloc_block_internal(
    wosize: usize,
    tag_byte: u8,
    target: AllocTarget,
) -> OlangResult<RuntimeValue> {
    let tag = BlockTag::from_byte(tag_byte);
    if wosize == 0 {
        return Ok(RuntimeValue::atom(tag));
    }
    let wo = Wosize::new(u64::try_from(wosize).unwrap_or(u64::MAX))?;
    if target == AllocTarget::YoungPreferred && wo.words() <= MAX_YOUNG_WOSIZE {
        let first_try_res = with_thread_domain(|tctx| {
            // SAFETY: `tctx.state` owns the thread's valid minor bump arena.
            unsafe {
                try_alloc_young(
                    &mut tctx.state,
                    wo,
                    tag,
                    RuntimeValue::UNIT.raw(),
                    &mut tctx.minor_stats,
                )
            }
        });
        if let Some(young_blk) = first_try_res? {
            memprof::maybe_sample_allocation(
                young_blk,
                wo.words(),
                true,
                memprof::MemprofAllocSource::Normal,
            );
            return Ok(young_blk);
        }
        poll_current_domain_stw_if_attached();
        signals::poll_and_deliver_pending_signals();
        promote_current_domain_minor()?;
        let second_try_res = with_thread_domain(|tctx| {
            // SAFETY: Minor arena was just reset by `promote_current_domain_minor`.
            unsafe {
                try_alloc_young(
                    &mut tctx.state,
                    wo,
                    tag,
                    RuntimeValue::UNIT.raw(),
                    &mut tctx.minor_stats,
                )
            }
        });
        if let Some(young_blk) = second_try_res? {
            memprof::maybe_sample_allocation(
                young_blk,
                wo.words(),
                true,
                memprof::MemprofAllocSource::Normal,
            );
            return Ok(young_blk);
        }
    }
    let _ = ensure_thread_domain_ctx_ptr();
    let unit_raw = RuntimeValue::UNIT.raw();
    let maj_blk = with_global_inner(|g| g.major_heap.alloc_shr(wo, tag, unit_raw, None))?;
    memprof::maybe_sample_allocation(
        maj_blk,
        wo.words(),
        false,
        memprof::MemprofAllocSource::Normal,
    );
    Ok(maj_blk)
}

/// Allocates a block of `wosize` words with `tag` (`<caml/alloc.h>`).
///
/// # Arguments
/// * `wosize` - Payload word count (`0` returns canonical atom).
/// * `tag` - Block tag byte.
///
/// # Returns
/// Newly allocated `value`.
///
/// # Safety
/// Caller must ensure live `value` locals are rooted via `CAMLparam*` / `CAMLlocal*`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_alloc(wosize: CamlSize, tag: u8) -> CamlValue {
    let wo_usize = usize::try_from(wosize).unwrap_or(usize::MAX);
    to_c_val(or_raise_invalid_arg(alloc_block_internal(
        wo_usize,
        tag,
        AllocTarget::YoungPreferred,
    )))
}

/// Allocates a small young block (`1 <= wosize <= Max_young_wosize`, `<caml/alloc.h>`).
///
/// # Arguments
/// * `wosize` - Payload word count (`1..=256`).
/// * `tag` - Block tag byte.
///
/// # Returns
/// Newly allocated young `value`.
///
/// # Safety
/// Caller must initialize all `wosize` fields before the next GC safepoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_alloc_small(wosize: CamlSize, tag: u8) -> CamlValue {
    let res = if wosize == 0 || wosize > MAX_YOUNG_WOSIZE {
        Err(OlangError::RuntimeFault {
            subsystem: "alloc",
            reason: format!("caml_alloc_small: wosize {wosize} outside 1..={MAX_YOUNG_WOSIZE}"),
        })
    } else {
        let wo_usize = usize::try_from(wosize).unwrap_or(usize::MAX);
        alloc_block_internal(wo_usize, tag, AllocTarget::YoungPreferred)
    };
    to_c_val(or_raise_invalid_arg(res))
}

/// Allocates a block directly in the shared non-moving major heap (`<caml/alloc.h>`).
///
/// # Arguments
/// * `wosize` - Payload word count.
/// * `tag` - Block tag byte.
///
/// # Returns
/// Newly allocated major-heap `value`.
///
/// # Safety
/// Safe when called from an attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_alloc_shr(wosize: CamlSize, tag: u8) -> CamlValue {
    let wo_usize = usize::try_from(wosize).unwrap_or(usize::MAX);
    to_c_val(or_raise_invalid_arg(alloc_block_internal(
        wo_usize,
        tag,
        AllocTarget::MajorOnly,
    )))
}

/// Allocates a `tag = 0` tuple of `wosize` words (`<caml/alloc.h>`).
///
/// # Arguments
/// * `wosize` - Tuple arity.
///
/// # Returns
/// Newly allocated tuple `value`.
///
/// # Safety
/// Caller must root live locals across potential GC.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_alloc_tuple(wosize: CamlSize) -> CamlValue {
    // SAFETY: Same invariants as `caml_alloc(wosize, 0)`.
    unsafe { caml_alloc(wosize, 0) }
}

/// Allocates an uninitialized/zero-padded `String_tag` block of `len_bytes` (`<caml/alloc.h>`).
///
/// # Arguments
/// * `len_bytes` - String byte length.
///
/// # Returns
/// Newly allocated `String_tag` `value`.
///
/// # Safety
/// Caller must root live locals across potential GC.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_alloc_string(len_bytes: CamlSize) -> CamlValue {
    let len_usize = usize::try_from(len_bytes).unwrap_or(usize::MAX);
    let _ = ensure_thread_domain_ctx_ptr();
    let res = {
        let mut guard = global_runtime()
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.major_heap.alloc_string(&vec![0_u8; len_usize])
    };
    to_c_val(or_raise_invalid_arg(res))
}

/// Allocates an OCaml `string` initialized from `bytes[0..len_bytes]` (`<caml/alloc.h>`).
///
/// # Arguments
/// * `len_bytes` - Number of bytes to copy.
/// * `bytes` - Source byte pointer (may be `NULL` when `len_bytes == 0`).
///
/// # Returns
/// Newly allocated `String_tag` `value`.
///
/// # Safety
/// Caller must ensure `bytes` points to at least `len_bytes` readable bytes when `len_bytes > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_alloc_initialized_string(
    len_bytes: CamlSize,
    bytes: *const c_char,
) -> CamlValue {
    let len_usize = usize::try_from(len_bytes).unwrap_or(usize::MAX);
    let res = if len_usize > 0 && bytes.is_null() {
        Err(OlangError::RuntimeFault {
            subsystem: "alloc",
            reason: String::from("caml_alloc_initialized_string: null source with len_bytes > 0"),
        })
    } else {
        let slice = if len_usize == 0 {
            &[][..]
        } else {
            // SAFETY: `bytes` was checked non-null and `len_usize > 0`.
            unsafe { core::slice::from_raw_parts(bytes.cast::<u8>(), len_usize) }
        };
        let _ = ensure_thread_domain_ctx_ptr();
        let mut guard = global_runtime()
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.major_heap.alloc_string(slice)
    };
    to_c_val(or_raise_invalid_arg(res))
}

/// Allocates an OCaml `string` copied from NUL-terminated `c_str` (`<caml/alloc.h>`).
///
/// # Arguments
/// * `c_str` - NUL-terminated C string (`NULL` produces `""`).
///
/// # Returns
/// Newly allocated `String_tag` `value`.
///
/// # Safety
/// Caller must pass `NULL` or a valid NUL-terminated C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_copy_string(c_str: *const c_char) -> CamlValue {
    // SAFETY: `c_str` is `NULL` or NUL-terminated per contract.
    let bytes = unsafe { c_str_bytes(c_str) };
    let len_u64 = u64::try_from(bytes.len()).unwrap_or(0);
    // SAFETY: `bytes` is a valid slice.
    unsafe { caml_alloc_initialized_string(len_u64, bytes.as_ptr().cast::<c_char>()) }
}

/// Boxes an IEEE-754 `double` into a `Double_tag` (`253`) block (`<caml/alloc.h>`).
///
/// # Arguments
/// * `d` - Unboxed `f64`.
///
/// # Returns
/// Boxed `Double_tag` `value`.
///
/// # Safety
/// Safe on any attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_copy_double(d: f64) -> CamlValue {
    let _ = ensure_thread_domain_ctx_ptr();
    let res = {
        let mut guard = global_runtime()
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.major_heap.alloc_double(d)
    };
    to_c_val(or_raise_invalid_arg(res))
}

/// Boxes a signed `int32_t` into a `Custom_tag` (`"_i"`) block (`<caml/alloc.h>`).
///
/// # Arguments
/// * `i` - Signed 32-bit integer.
///
/// # Returns
/// Boxed `int32` `value`.
///
/// # Safety
/// Safe on any attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_copy_int32(i: i32) -> CamlValue {
    let _ = ensure_thread_domain_ctx_ptr();
    let res = {
        let mut guard = global_runtime()
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        alloc_boxed_int32(&mut guard.major_heap, i)
    };
    to_c_val(or_raise_invalid_arg(res))
}

/// Boxes a signed `int64_t` into a `Custom_tag` (`"_j"`) block (`<caml/alloc.h>`).
///
/// # Arguments
/// * `i` - Signed 64-bit integer.
///
/// # Returns
/// Boxed `int64` `value`.
///
/// # Safety
/// Safe on any attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_copy_int64(i: i64) -> CamlValue {
    let _ = ensure_thread_domain_ctx_ptr();
    let res = {
        let mut guard = global_runtime()
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        alloc_boxed_int64(&mut guard.major_heap, i)
    };
    to_c_val(or_raise_invalid_arg(res))
}

/// Boxes a signed `intnat` into a `Custom_tag` (`"_n"`) block (`<caml/alloc.h>`).
///
/// # Arguments
/// * `i` - Signed 64-bit native word integer.
///
/// # Returns
/// Boxed `nativeint` `value`.
///
/// # Safety
/// Safe on any attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_copy_nativeint(i: CamlValue) -> CamlValue {
    let _ = ensure_thread_domain_ctx_ptr();
    let res = {
        let mut guard = global_runtime()
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        alloc_boxed_nativeint(&mut guard.major_heap, i)
    };
    to_c_val(or_raise_invalid_arg(res))
}

/// Allocates a flat `Double_array_tag` (`254`) float array of `len` elements (`<caml/alloc.h>`).
///
/// # Arguments
/// * `len` - Number of `double` elements (`0` returns `Atom(0)`).
///
/// # Returns
/// Allocated float array `value`.
///
/// # Safety
/// Safe on any attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_alloc_float_array(len: CamlSize) -> CamlValue {
    if len == 0 {
        return to_c_val(RuntimeValue::atom(BlockTag::Structured(0)));
    }
    let res = Wosize::new(len).and_then(|wo| {
        let _ = ensure_thread_domain_ctx_ptr();
        let mut guard = global_runtime()
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .major_heap
            .alloc_shr(wo, BlockTag::DoubleArray, 0, None)
    });
    to_c_val(or_raise_invalid_arg(res))
}

/// Wraps `v` in `Some v` (1-word tag-0 block, `<caml/alloc.h>`).
///
/// # Arguments
/// * `v` - Inner `value`.
///
/// # Returns
/// Newly allocated `Some v` block.
///
/// # Safety
/// Caller must ensure `v` is a valid OCaml `value`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_alloc_some(v: CamlValue) -> CamlValue {
    let blk = or_raise_invalid_arg(alloc_block_internal(1, 0, AllocTarget::YoungPreferred));
    // SAFETY: `blk` is a freshly allocated 1-word block.
    unsafe { write_block_words_unchecked(blk, &[from_c_val(v).raw()]) };
    to_c_val(blk)
}

/// Raises pre-built exception packet `bucket` (`<caml/fail.h>`).
///
/// # Arguments
/// * `bucket` - Allocated OCaml exception packet `value`.
///
/// # Safety
/// Must be called inside an active OCaml exception trap (`catch_caml_exception` / `caml_callback_exn`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_raise(bucket: CamlValue) -> ! {
    // SAFETY: Caller guarantees an active `exn_handler` trap frame.
    unsafe { raise_raw_bucket_noreturn(from_c_val(bucket).raw()) }
}

/// Raises a nullary exception constructor `tag` (`<caml/fail.h>`).
///
/// # Arguments
/// * `tag` - Registered exception constructor `value`.
///
/// # Safety
/// Must be called inside an active OCaml exception trap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_raise_constant(tag: CamlValue) -> ! {
    let name = extract_exn_ctor_name(from_c_val(tag));
    let bucket = alloc_exn_packet_named(&name, &[]);
    // SAFETY: Unwinding to active exception trap.
    unsafe { raise_raw_bucket_noreturn(bucket.raw()) }
}

/// Raises unary exception constructor `(tag, arg)` (`<caml/fail.h>`).
///
/// # Arguments
/// * `tag` - Registered exception constructor `value`.
/// * `arg` - Exception payload `value`.
///
/// # Safety
/// Must be called inside an active OCaml exception trap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_raise_with_arg(tag: CamlValue, arg: CamlValue) -> ! {
    let name = extract_exn_ctor_name(from_c_val(tag));
    let bucket = alloc_exn_packet_named(&name, &[from_c_val(arg).raw()]);
    // SAFETY: Unwinding to active exception trap.
    unsafe { raise_raw_bucket_noreturn(bucket.raw()) }
}

/// Raises `(tag, caml_copy_string(msg))` (`<caml/fail.h>`).
///
/// # Arguments
/// * `tag` - Registered exception constructor `value`.
/// * `msg` - NUL-terminated C message string.
///
/// # Safety
/// Must be called inside an active OCaml exception trap with valid `msg`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_raise_with_string(tag: CamlValue, msg: *const c_char) -> ! {
    // SAFETY: `msg` is `NULL` or a NUL-terminated C string.
    let s = unsafe { caml_copy_string(msg) };
    // SAFETY: Unwinding to active exception trap.
    unsafe { caml_raise_with_arg(tag, s) }
}

/// Raises `Failure(msg)` (`<caml/fail.h>`).
///
/// # Arguments
/// * `msg` - NUL-terminated C failure string.
///
/// # Safety
/// Must be called inside an active OCaml exception trap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_failwith(msg: *const c_char) -> ! {
    // SAFETY: `msg` is `NULL` or NUL-terminated.
    let text = String::from_utf8_lossy(unsafe { c_str_bytes(msg) }).into_owned();
    raise_named_with_rust_str("Failure", &text)
}

/// Raises `Invalid_argument(msg)` (`<caml/fail.h>`).
///
/// # Arguments
/// * `msg` - NUL-terminated C message string.
///
/// # Safety
/// Must be called inside an active OCaml exception trap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_invalid_argument(msg: *const c_char) -> ! {
    // SAFETY: `msg` is `NULL` or NUL-terminated.
    let text = String::from_utf8_lossy(unsafe { c_str_bytes(msg) }).into_owned();
    raise_named_with_rust_str("Invalid_argument", &text)
}

/// Raises constant `Out_of_memory` (`<caml/fail.h>`).
///
/// # Safety
/// Must be called inside an active OCaml exception trap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_raise_out_of_memory() -> ! {
    let tag = lookup_named_slot_val("Out_of_memory").unwrap_or(RuntimeValue::UNIT);
    // SAFETY: Unwinding to active exception trap.
    unsafe { caml_raise_constant(to_c_val(tag)) }
}

/// Raises constant `Stack_overflow` (`<caml/fail.h>`).
///
/// # Safety
/// Must be called inside an active OCaml exception trap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_raise_stack_overflow() -> ! {
    let tag = lookup_named_slot_val("Stack_overflow").unwrap_or(RuntimeValue::UNIT);
    // SAFETY: Unwinding to active exception trap.
    unsafe { caml_raise_constant(to_c_val(tag)) }
}

/// Raises `Sys_error(msg)` (`<caml/fail.h>`).
///
/// # Arguments
/// * `msg` - OCaml `string` `value`.
///
/// # Safety
/// Must be called inside an active OCaml exception trap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_raise_sys_error(msg: CamlValue) -> ! {
    let tag = lookup_named_slot_val("Sys_error").unwrap_or(RuntimeValue::UNIT);
    // SAFETY: Unwinding to active exception trap.
    unsafe { caml_raise_with_arg(to_c_val(tag), msg) }
}

/// Raises constant `End_of_file` (`<caml/fail.h>`).
///
/// # Safety
/// Must be called inside an active OCaml exception trap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_raise_end_of_file() -> ! {
    let tag = lookup_named_slot_val("End_of_file").unwrap_or(RuntimeValue::UNIT);
    // SAFETY: Unwinding to active exception trap.
    unsafe { caml_raise_constant(to_c_val(tag)) }
}

/// Raises constant `Division_by_zero` (`<caml/fail.h>`).
///
/// # Safety
/// Must be called inside an active OCaml exception trap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_raise_zero_divide() -> ! {
    let tag = lookup_named_slot_val("Division_by_zero").unwrap_or(RuntimeValue::UNIT);
    // SAFETY: Unwinding to active exception trap.
    unsafe { caml_raise_constant(to_c_val(tag)) }
}

/// Raises constant `Not_found` (`<caml/fail.h>`).
///
/// # Safety
/// Must be called inside an active OCaml exception trap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_raise_not_found() -> ! {
    let tag = lookup_named_slot_val("Not_found").unwrap_or(RuntimeValue::UNIT);
    // SAFETY: Unwinding to active exception trap.
    unsafe { caml_raise_constant(to_c_val(tag)) }
}

/// Raises `Invalid_argument "index out of bounds"` (`<caml/fail.h>`).
///
/// # Safety
/// Must be called inside an active OCaml exception trap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_array_bound_error() -> ! {
    raise_named_with_rust_str("Invalid_argument", "index out of bounds")
}

/// Applies `closure` to `arg` (`<caml/callback.h>`).
///
/// # Arguments
/// * `closure` - OCaml `Closure_tag` `value`.
/// * `arg` - Argument `value`.
///
/// # Returns
/// Closure return `value`.
///
/// # Safety
/// Caller must pass a valid live closure `value`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_callback(closure: CamlValue, arg: CamlValue) -> CamlValue {
    let ds = ensure_thread_domain_ptr();
    // SAFETY: Delegating to `olang_rt_apply1`.
    unsafe { runtime_ops::olang_rt_apply1(ds, closure, arg) }
}

/// Applies `closure` to `arg1`, `arg2` (`<caml/callback.h>`).
///
/// # Arguments
/// * `closure` - OCaml `Closure_tag` `value`.
/// * `arg1` - First argument.
/// * `arg2` - Second argument.
///
/// # Returns
/// Closure return `value`.
///
/// # Safety
/// Caller must pass a valid live closure `value`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_callback2(
    closure: CamlValue,
    arg1: CamlValue,
    arg2: CamlValue,
) -> CamlValue {
    let mut pair = [arg1, arg2];
    // SAFETY: `pair` has 2 elements.
    unsafe { caml_callbackN(closure, 2, pair.as_mut_ptr()) }
}

/// Applies `closure` to `arg1`, `arg2`, `arg3` (`<caml/callback.h>`).
///
/// # Arguments
/// * `closure` - OCaml `Closure_tag` `value`.
/// * `arg1` - First argument.
/// * `arg2` - Second argument.
/// * `arg3` - Third argument.
///
/// # Returns
/// Closure return `value`.
///
/// # Safety
/// Caller must pass a valid live closure `value`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_callback3(
    closure: CamlValue,
    arg1: CamlValue,
    arg2: CamlValue,
    arg3: CamlValue,
) -> CamlValue {
    let mut triple = [arg1, arg2, arg3];
    // SAFETY: `triple` has 3 elements.
    unsafe { caml_callbackN(closure, 3, triple.as_mut_ptr()) }
}

/// Applies `closure` to `narg` arguments in `args` (`<caml/callback.h>`).
///
/// # Arguments
/// * `closure` - OCaml `Closure_tag` `value`.
/// * `narg` - Argument count (`>= 1`).
/// * `args` - Pointer to `narg` `value`s.
///
/// # Returns
/// Closure return `value`.
///
/// # Safety
/// Caller must ensure `args` points to `narg` valid `value`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_callbackN(
    closure: CamlValue,
    narg: i32,
    args: *mut CamlValue,
) -> CamlValue {
    let ds = ensure_thread_domain_ptr();
    // SAFETY: Delegating to `olang_rt_apply_n`.
    unsafe { runtime_ops::olang_rt_apply_n(ds, closure, i64::from(narg), args.cast_const()) }
}

/// Encodes an [`ArchCatchOutcome`] into `<caml/callback.h>` `caml_callback*_exn` return format.
///
/// # Arguments
/// * `outcome` - [`ArchCatchOutcome`].
///
/// # Returns
/// Normal 64-bit `value` or `(bucket | 2)`.
const fn encode_exn_outcome(outcome: ArchCatchOutcome) -> CamlValue {
    match outcome {
        ArchCatchOutcome::Returned(bits) => bits.cast_signed(),
        ArchCatchOutcome::Raised(bucket_bits) => bucket_bits.cast_signed() | EXCEPTION_RESULT_TAG,
    }
}

/// Applies `closure` to `arg`, catching uncaught OCaml exceptions as `Is_exception_result` (`<caml/callback.h>`).
///
/// # Arguments
/// * `closure` - OCaml `Closure_tag` `value`.
/// * `arg` - Argument `value`.
///
/// # Returns
/// Normal return `value` or `(bucket | 2)` (`Is_exception_result`).
///
/// # Safety
/// Caller must pass a valid live closure `value`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_callback_exn(closure: CamlValue, arg: CamlValue) -> CamlValue {
    encode_exn_outcome(catch_caml_exception(|| {
        // SAFETY: Inside `catch_caml_exception` trap.
        from_c_val(unsafe { caml_callback(closure, arg) })
    }))
}

/// Applies `closure` to 2 arguments, catching uncaught exceptions (`<caml/callback.h>`).
///
/// # Arguments
/// * `closure` - Closure `value`.
/// * `arg1` - First argument.
/// * `arg2` - Second argument.
///
/// # Returns
/// Normal return `value` or `Make_exception_result(bucket)`.
///
/// # Safety
/// Caller must pass a valid live closure `value`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_callback2_exn(
    closure: CamlValue,
    arg1: CamlValue,
    arg2: CamlValue,
) -> CamlValue {
    encode_exn_outcome(catch_caml_exception(|| {
        // SAFETY: Inside `catch_caml_exception` trap.
        from_c_val(unsafe { caml_callback2(closure, arg1, arg2) })
    }))
}

/// Applies `closure` to 3 arguments, catching uncaught exceptions (`<caml/callback.h>`).
///
/// # Arguments
/// * `closure` - Closure `value`.
/// * `arg1` - First argument.
/// * `arg2` - Second argument.
/// * `arg3` - Third argument.
///
/// # Returns
/// Normal return `value` or `Make_exception_result(bucket)`.
///
/// # Safety
/// Caller must pass a valid live closure `value`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_callback3_exn(
    closure: CamlValue,
    arg1: CamlValue,
    arg2: CamlValue,
    arg3: CamlValue,
) -> CamlValue {
    encode_exn_outcome(catch_caml_exception(|| {
        // SAFETY: Inside `catch_caml_exception` trap.
        from_c_val(unsafe { caml_callback3(closure, arg1, arg2, arg3) })
    }))
}

/// Applies `closure` to `narg` arguments, catching uncaught exceptions (`<caml/callback.h>`).
///
/// # Arguments
/// * `closure` - Closure `value`.
/// * `narg` - Argument count.
/// * `args` - Argument array pointer.
///
/// # Returns
/// Normal return `value` or `Make_exception_result(bucket)`.
///
/// # Safety
/// Caller must pass `narg` readable `value`s at `args`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_callbackN_exn(
    closure: CamlValue,
    narg: i32,
    args: *mut CamlValue,
) -> CamlValue {
    encode_exn_outcome(catch_caml_exception(|| {
        // SAFETY: Inside `catch_caml_exception` trap.
        from_c_val(unsafe { caml_callbackN(closure, narg, args) })
    }))
}

/// Looks up a GC-rooted named `value` slot registered via `Callback.register` (`<caml/callback.h>`).
///
/// # Arguments
/// * `name` - NUL-terminated registration key.
///
/// # Returns
/// Stable `*const CamlValue` slot pointer, or `NULL` if unregistered.
///
/// # Safety
/// Caller must pass `NULL` or a valid NUL-terminated C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_named_value(name: *const c_char) -> *const CamlValue {
    if name.is_null() {
        return ptr::null();
    }
    // SAFETY: `name` was checked non-null.
    let key = String::from_utf8_lossy(unsafe { c_str_bytes(name) });
    if BUILTIN_EXN_NAMES.contains(&key.as_ref()) {
        ensure_builtin_exns_registered();
    }
    let guard = global_runtime()
        .named_values
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard
        .get(key.as_ref())
        .map_or(ptr::null(), |boxed_slot| &raw const **boxed_slot)
}

/// Registers `(name_val, val)` in the global GC-rooted `Callback.register` table (`stdlib/callback.ml`).
///
/// # Arguments
/// * `name_val` - OCaml `String_tag` key `value`.
/// * `val` - OCaml `value` or exception constructor to bind.
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Caller must pass a live `String_tag` `name_val` and valid `val`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_register_named_value(
    name_val: CamlValue,
    val: CamlValue,
) -> CamlValue {
    let key_rv = from_c_val(name_val);
    // SAFETY: Caller guarantees `name_val` is a `String_tag` block.
    let bytes = or_raise_invalid_arg(unsafe { key_rv.string_bytes() }).to_vec();
    let key = String::from_utf8_lossy(&bytes);
    upsert_named_value_slot(&key, val);
    to_c_val(RuntimeValue::UNIT)
}

/// Initializes the `olang-rt` domain state for the calling C `main` thread (`<caml/callback.h>`).
///
/// # Arguments
/// * `argv` - Optional C argument vector (unused when embedded as a library).
///
/// # Safety
/// Safe to invoke once or idempotently on the host process main thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_startup(argv: *mut *mut c_char) {
    let _ = argv;
    let _ = ensure_thread_domain_ptr();
}

/// Legacy alias for [`caml_startup`] (`<caml/callback.h>`).
///
/// # Arguments
/// * `argv` - Optional C argument vector.
///
/// # Safety
/// Same contract as [`caml_startup`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_main(argv: *mut *mut c_char) {
    // SAFETY: Direct alias for `caml_startup`.
    unsafe { caml_startup(argv) };
}

/// Allocates a `Custom_tag` block with `size` payload bytes and GC pacing `mem`/`max` (`<caml/custom.h>`).
///
/// # Arguments
/// * `ops` - Non-null `*const CustomOperations`.
/// * `size` - Inline payload byte size.
/// * `mem` - Dependent off-heap memory bytes.
/// * `max` - Off-heap threshold (unused beyond proportional pacing).
///
/// # Returns
/// Newly allocated `Custom_tag` `value`.
///
/// # Safety
/// Caller must pass a valid static/long-lived `*const CustomOperations`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_alloc_custom(
    ops: *const CustomOperations,
    size: CamlSize,
    mem: CamlSize,
    max: CamlSize,
) -> CamlValue {
    let _ = max;
    let sz_usize = usize::try_from(size).unwrap_or(usize::MAX);
    let mem_usize = usize::try_from(mem).unwrap_or(usize::MAX);
    to_c_val(or_raise_invalid_arg(alloc_custom_internal(
        ops, sz_usize, mem_usize,
    )))
}

/// Allocates a `Custom_tag` block tracking `mem` off-heap bytes (`<caml/custom.h>`).
///
/// # Arguments
/// * `ops` - Non-null `*const CustomOperations`.
/// * `size` - Inline payload byte size.
/// * `mem` - Dependent off-heap memory bytes.
///
/// # Returns
/// Newly allocated `Custom_tag` `value`.
///
/// # Safety
/// Caller must pass a valid static/long-lived `*const CustomOperations`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_alloc_custom_mem(
    ops: *const CustomOperations,
    size: CamlSize,
    mem: CamlSize,
) -> CamlValue {
    let sz_usize = usize::try_from(size).unwrap_or(usize::MAX);
    let mem_usize = usize::try_from(mem).unwrap_or(usize::MAX);
    to_c_val(or_raise_invalid_arg(alloc_custom_internal(
        ops, sz_usize, mem_usize,
    )))
}

/// Registers a `custom_operations` table for `Marshal` lookup by `ops->identifier` (`<caml/custom.h>`).
///
/// # Arguments
/// * `ops` - Custom operations descriptor with non-null `identifier`.
///
/// # Safety
/// Caller must pass `NULL` or a static `*const CustomOperations` with valid NUL-terminated `identifier`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_register_custom_operations(ops: *const CustomOperations) {
    if ops.is_null() {
        return;
    }
    // SAFETY: `ops` was checked non-null.
    let id_ptr = unsafe { (*ops).identifier };
    if id_ptr.is_null() {
        return;
    }
    // SAFETY: `ops` is a valid static `CustomOperations` table with NUL-terminated `identifier`.
    unsafe { crate::marshal::register_custom_operations_table(ops) };
    // SAFETY: `id_ptr` is a valid NUL-terminated C string.
    let id = unsafe { c_str_bytes(id_ptr) }.to_vec();
    let mut guard = global_runtime()
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.custom_ops.insert(id, ops.addr());
}

/// Releases the current domain's mutator participation for blocking C calls (`<caml/threads.h>`).
///
/// # Safety
/// Caller must not dereference or allocate OCaml heap blocks until `caml_acquire_runtime_system`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_release_runtime_system() {
    let sp_anchor: u64 = 0;
    let sp = (&raw const sp_anchor).addr();
    let dom = with_thread_domain(|tctx| {
        tctx.last_safepoint_sp.store(sp, Ordering::Release);
        tctx.state.domain_id_typed()
    });
    let _ = global_runtime().stw.enter_blocking_section(dom);
}

/// Re-acquires the current domain's mutator participation after a blocking C call (`<caml/threads.h>`).
///
/// # Safety
/// Must pair with a prior `caml_release_runtime_system` / `caml_enter_blocking_section` on this thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_acquire_runtime_system() {
    let ds = ensure_thread_domain_ptr();
    // SAFETY: `ds` is valid on the calling thread.
    let dom = unsafe { (*ds).domain_id_typed() };
    let _ = global_runtime().stw.leave_blocking_section(dom);
    signals::poll_and_deliver_pending_signals();
}

/// Legacy alias for [`caml_release_runtime_system`] (`<caml/threads.h>`).
///
/// # Safety
/// Same contract as [`caml_release_runtime_system`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_enter_blocking_section() {
    // SAFETY: Direct alias.
    unsafe { caml_release_runtime_system() };
}

/// Legacy alias for [`caml_acquire_runtime_system`] (`<caml/threads.h>`).
///
/// # Safety
/// Same contract as [`caml_acquire_runtime_system`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_leave_blocking_section() {
    // SAFETY: Direct alias.
    unsafe { caml_acquire_runtime_system() };
}

/// Attaches a foreign C thread to an OCaml domain slot (`<caml/threads.h>`).
///
/// Newly registered foreign C threads begin in `BlockingSection` mode (matching OCaml 5
/// `<caml/threads.h>`) so foreign C threads do not block Major GC until `caml_acquire_runtime_system`.
///
/// # Returns
/// `1` on success, `0` on allocation failure.
///
/// # Safety
/// Safe to invoke from any foreign POSIX thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_c_thread_register() -> i32 {
    let was_unattached = tls_get_domain_ctx().is_null();
    let _ = ensure_thread_domain_ptr();
    if was_unattached {
        let sp_anchor: u64 = 0;
        let dom = with_thread_domain(|tctx| {
            tctx.last_safepoint_sp
                .store((&raw const sp_anchor).addr(), Ordering::Release);
            tctx.state.domain_id_typed()
        });
        let _ = global_runtime().stw.enter_blocking_section(dom);
    }
    1
}

/// Detaches a foreign C thread previously registered via [`caml_c_thread_register`] (`<caml/threads.h>`).
///
/// # Returns
/// `1` if a domain context was detached, `0` if none was attached.
///
/// # Safety
/// Caller must hold no unrooted OCaml pointers into the thread's minor arena.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_c_thread_unregister() -> i32 {
    let raw = tls_get_domain_ctx();
    if raw.is_null() {
        return 0;
    }
    // SAFETY: `raw` is the calling thread's live `ThreadDomainContext`.
    let dom = unsafe { (*raw).state.domain_id_typed() };
    let stw = &global_runtime().stw;
    if stw.domain_mode(dom).ok() == Some(DomainExecMode::BlockingSection) {
        let _ = stw.leave_blocking_section(dom);
    }
    let _ = promote_current_domain_minor();
    let token = tls_clear_domain_ctx();
    i32::from(detach_domain_by_token(token))
}

/// Callback action signature invoked by [`caml_scan_roots_hook`] (`<caml/roots.h>` `scanning_action`).
pub type CamlScanningAction =
    unsafe extern "C" fn(opq: *mut c_void, val: CamlValue, slot_ptr: *mut CamlValue);

/// Function pointer type of [`caml_scan_roots_hook`] (`<caml/roots.h>` `scan_roots_hook`).
pub type CamlScanRootsHookFn = unsafe extern "C" fn(
    action: CamlScanningAction,
    fflags: i32,
    fdata: *mut c_void,
    dom_st: *mut CamlDomainState,
);

/// `<caml/roots.h>` flag indicating only young nursery values need scanning during Minor GC (`1`).
pub const CAML_SCANNING_ONLY_YOUNG_VALUES: i32 = 1;

/// C-ABI-transparent atomic function-pointer cell backing [`caml_scan_roots_hook`] (`<caml/roots.h>`).
#[repr(transparent)]
pub struct ScanRootsHookCell(
    /// Raw function address (`0` when `NULL`).
    AtomicUsize,
);

impl ScanRootsHookCell {
    /// Creates a `NULL`-initialized [`ScanRootsHookCell`].
    ///
    /// # Returns
    /// Zeroed hook cell.
    #[must_use]
    pub const fn new() -> Self {
        Self(AtomicUsize::new(0))
    }

    /// Atomically installs `hook` (`None` clears to `NULL`) and returns the previous hook address.
    ///
    /// # Arguments
    /// * `hook` - Optional [`CamlScanRootsHookFn`] callback.
    ///
    /// # Returns
    /// Previous raw hook address (`0` if previously `NULL`).
    pub fn store_hook(&self, hook: Option<CamlScanRootsHookFn>) -> usize {
        let addr = hook.map_or(0_usize, |f| {
            const { assert!(size_of::<CamlScanRootsHookFn>() == size_of::<usize>()) };
            // SAFETY: Thin `extern "C" fn` pointer has `usize` representation.
            unsafe { ptr::from_ref(&f).cast::<usize>().read() }
        });
        self.0.swap(addr, Ordering::AcqRel)
    }

    /// Loads the currently installed hook function address (`0` if `NULL`).
    ///
    /// # Returns
    /// Raw hook function address.
    #[must_use]
    pub fn load_addr(&self) -> usize {
        self.0.load(Ordering::Acquire)
    }
}

impl Default for ScanRootsHookCell {
    fn default() -> Self {
        Self::new()
    }
}

/// Global custom root-scanning hook chain exported for `<caml/roots.h>` C extensions.
#[unsafe(no_mangle)]
pub static caml_scan_roots_hook: ScanRootsHookCell = ScanRootsHookCell::new();

/// Trampoline `scanning_action` appending C-reported `value *` root slots into a `Vec<*mut u64>`.
///
/// # Arguments
/// * `opq` - Non-null `*mut Vec<*mut u64>` accumulator passed as `fdata`.
/// * `_val` - Current `value` stored at `*slot_ptr`.
/// * `slot_ptr` - Non-null writable `value *` root slot.
///
/// # Safety
/// `opq` must point to a valid `Vec<*mut u64>` for the duration of [`collect_scan_roots_hook_slots`].
unsafe extern "C" fn push_scanned_root_slot(
    opq: *mut c_void,
    _val: CamlValue,
    slot_ptr: *mut CamlValue,
) {
    if !opq.is_null() && !slot_ptr.is_null() {
        let vec_ptr = opq.cast::<Vec<*mut u64>>();
        // SAFETY: `opq` was created from `&raw mut *out` inside `collect_scan_roots_hook_slots`.
        unsafe { (*vec_ptr).push(slot_ptr.cast::<u64>()) };
    }
}

/// Invokes [`caml_scan_roots_hook`] (when non-null) for `dom_st`, appending reported `*mut u64` slots to `out`.
///
/// # Arguments
/// * `fflags` - `CAML_SCANNING_ONLY_YOUNG_VALUES` (`1`) for minor GC or `0` for major GC.
/// * `dom_st` - Domain state pointer passed to the C hook.
/// * `out` - Destination root-slot buffer.
pub(crate) fn collect_scan_roots_hook_slots(
    fflags: i32,
    dom_st: *mut CamlDomainState,
    out: &mut Vec<*mut u64>,
) {
    let addr = caml_scan_roots_hook.load_addr();
    if addr == 0 {
        return;
    }
    const { assert!(size_of::<CamlScanRootsHookFn>() == size_of::<usize>()) };
    // SAFETY: Non-zero `addr` was written by C or `ScanRootsHookCell::store_hook` as a `CamlScanRootsHookFn`.
    let hook_fn: CamlScanRootsHookFn =
        unsafe { ptr::from_ref(&addr).cast::<CamlScanRootsHookFn>().read() };
    let opq = ptr::from_mut::<Vec<*mut u64>>(out).cast::<c_void>();
    // SAFETY: Invoking installed `<caml/roots.h>` hook with valid accumulator `opq` and `dom_st`.
    unsafe { hook_fn(push_scanned_root_slot, fflags, opq, dom_st) };
}

/// Allocates `sz` off-heap C heap bytes without raising (`<caml/memory.h>` `caml_stat_alloc_noexc`).
///
/// # Arguments
/// * `sz` - Requested byte size (`0` allocates a minimal 1-byte block matching `malloc(1)`).
///
/// # Returns
/// Non-null `*mut c_void` on success, or `NULL` on OOM.
///
/// # Safety
/// Returned pointer must be released via [`caml_stat_free`] or resized via [`caml_stat_resize_noexc`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_stat_alloc_noexc(sz: CamlSize) -> *mut c_void {
    let Ok(signed_len) = isize::try_from(sz) else {
        return ptr::null_mut();
    };
    let bytes = signed_len.cast_unsigned();
    #[cfg(unix)]
    {
        // SAFETY: `libc::malloc` is thread-safe for any positive allocation size.
        unsafe { libc::malloc(bytes.max(1)) }
    }
    #[cfg(not(unix))]
    {
        let _ = bytes;
        ptr::null_mut()
    }
}

/// Allocates `sz` off-heap bytes or raises OCaml `Out_of_memory` on failure (`<caml/memory.h>`).
///
/// # Arguments
/// * `sz` - Requested byte count.
///
/// # Returns
/// Non-null `*mut c_void`.
///
/// # Safety
/// Must be called on an attached domain inside an active exception trap if OOM can occur.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_stat_alloc(sz: CamlSize) -> *mut c_void {
    // SAFETY: Delegating to `caml_stat_alloc_noexc`.
    let p = unsafe { caml_stat_alloc_noexc(sz) };
    if p.is_null() {
        // SAFETY: Raising `Out_of_memory` across active trap.
        unsafe { caml_raise_out_of_memory() };
    }
    p
}

/// Releases an off-heap block previously allocated by `caml_stat_alloc*` (`<caml/memory.h>`).
///
/// # Arguments
/// * `block` - Pointer returned by `caml_stat_alloc*` / `caml_stat_resize*` (or `NULL`).
///
/// # Safety
/// Caller must guarantee `block` is `NULL` or an unfreed `caml_stat_*` allocation.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_stat_free(block: *mut c_void) {
    if !block.is_null() {
        #[cfg(unix)]
        // SAFETY: Caller guarantees `block` came from `caml_stat_alloc*` (`libc::malloc`/`realloc`).
        unsafe {
            libc::free(block);
        }
    }
}

/// Resizes an off-heap `caml_stat_alloc*` block without raising (`<caml/memory.h>`).
///
/// # Arguments
/// * `block` - Existing `caml_stat_*` pointer (or `NULL`).
/// * `sz` - New byte size.
///
/// # Returns
/// Resized `*mut c_void`, or `NULL` on OOM (leaving `block` intact).
///
/// # Safety
/// Caller must pass `NULL` or a live `caml_stat_*` pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_stat_resize_noexc(block: *mut c_void, sz: CamlSize) -> *mut c_void {
    let Ok(signed_len) = isize::try_from(sz) else {
        return ptr::null_mut();
    };
    let bytes = signed_len.cast_unsigned();
    #[cfg(unix)]
    {
        // SAFETY: `block` is `NULL` or a live `libc::malloc` pointer.
        unsafe { libc::realloc(block, bytes.max(1)) }
    }
    #[cfg(not(unix))]
    {
        let _ = (block, bytes);
        ptr::null_mut()
    }
}

/// Resizes an off-heap `caml_stat_alloc*` block or raises `Out_of_memory` (`<caml/memory.h>`).
///
/// # Arguments
/// * `block` - Existing `caml_stat_*` pointer (or `NULL`).
/// * `sz` - New byte size.
///
/// # Returns
/// Non-null resized `*mut c_void`.
///
/// # Safety
/// Caller must pass `NULL` or a live `caml_stat_*` pointer inside an active exception trap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_stat_resize(block: *mut c_void, sz: CamlSize) -> *mut c_void {
    // SAFETY: Delegating to `caml_stat_resize_noexc`.
    let p = unsafe { caml_stat_resize_noexc(block, sz) };
    if p.is_null() {
        // SAFETY: Raising `Out_of_memory` across active trap.
        unsafe { caml_raise_out_of_memory() };
    }
    p
}

/// Duplicates NUL-terminated C string `s` into a `caml_stat_alloc` buffer (`<caml/memory.h>`).
///
/// # Arguments
/// * `s` - NUL-terminated C string (`NULL` duplicates `""`).
///
/// # Returns
/// Newly allocated NUL-terminated `*mut c_char` (freeable with [`caml_stat_free`]).
///
/// # Safety
/// Caller must pass `NULL` or a valid NUL-terminated C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_stat_strdup(s: *const c_char) -> *mut c_char {
    // SAFETY: `s` is `NULL` or NUL-terminated per contract.
    let bytes = unsafe { c_str_bytes(s) };
    let total = u64::try_from(bytes.len().saturating_add(1)).unwrap_or(1);
    // SAFETY: Allocating `bytes.len() + 1` bytes via `caml_stat_alloc`.
    let dst = unsafe { caml_stat_alloc(total) }.cast::<u8>();
    // SAFETY: `dst` has `bytes.len() + 1` writable bytes.
    unsafe {
        if !bytes.is_empty() {
            ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
        }
        dst.add(bytes.len()).write(0);
    }
    dst.cast::<c_char>()
}

/// Extracts an `OcamlInt63` raw `i64` from C `value` `v` (raising `Invalid_argument` if `v` is a block).
///
/// # Arguments
/// * `v` - 64-bit C `value` ([`CamlValue`]).
///
/// # Returns
/// Untagged signed 63-bit integer.
pub(crate) fn untag_c_int(v: CamlValue) -> i64 {
    or_raise_invalid_arg(from_c_val(v).to_int63().map(OcamlInt63::raw))
}
