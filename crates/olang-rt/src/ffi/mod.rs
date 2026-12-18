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
/// Extended `<caml/*.h>` C FFI ABI symbols (`caml_alloc_1..9`, `boxroot` domain hooks, `caml_callback*_res`, `uerror`, etc.).
pub mod c_abi_ext;
pub use c_abi_ext::*;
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
/// OCaml 5 domain-multiplexed system threads (`Thread` / `systhreads`).
pub mod systhreads;
/// POSIX/cross-platform `Unix` syscalls, `CamlinternalOO`, `CamlinternalMod`, and `Dynlink` primitives.
pub mod unix_ops;

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{CStr, c_char, c_uint, c_void};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, RwLock};

use olang_error::{OlangError, OlangResult};
use olang_types::CAbiBlockTag;
use olang_types::ocaml_abi::{BlockTag, OcamlInt63, PolyVariantTagHash, Wosize};
use olang_types::paths::NonEmptyText;

use crate::arch::{ArchCatchOutcome, MachineContext, arch_restore_context, arch_try_call};
use crate::compare::CustomOperations;
use crate::config::{BacktraceRecordingMode, OcamlRunparamConfig};
use crate::domain::{
    AbiPtr64, CamlDomainState, CamlRootsBlock, DomainExecMode, DomainId, StwCoordinator,
};
use crate::gc_major::{
    DomainMarkStack, DomainSweepCursor, MajorHeap, MajorSliceMode, SatbBarrierMode,
};
use crate::gc_minor::{
    DomainRefTable, FrametableRegistry, GlobalRootSet, MAX_YOUNG_WOSIZE, MinorGcStats,
    RememberedSet, is_young_block, try_alloc_young,
};
use crate::marshal::{INT32_CUSTOM_OPS, INT64_CUSTOM_OPS, NATIVEINT_CUSTOM_OPS};
use crate::ports::{ArenaRegion, HostMemoryPort, OsMemoryPort};
use crate::runtime_events::{
    EventsMmapBackend, LifecycleKind, PhaseEdge, RuntimeCounter, RuntimeEventsEnvConfig,
    RuntimeEventsHub, RuntimePhase, is_runtime_events_active_fast, monotonic_now_ns,
    set_global_runtime_events_status_flag,
};
use crate::value::{RuntimeValue, compute_string_layout};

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
fn active_nursery_spans() -> &'static RwLock<BTreeMap<usize, (usize, usize)>> {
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
pub(crate) fn is_any_domain_young_block(local_state: &CamlDomainState, val: RuntimeValue) -> bool {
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

/// Stack- or heap-pinned exception trap record linked through `CamlDomainState::exn_handler`.
#[repr(C)]
pub(crate) struct ActiveExnTrap {
    /// Saved machine context (`field 0`, passed directly to `arch_try_call` / `olang_rt_arch_setjmp` / `arch_restore_context`).
    pub(crate) ctx: MachineContext,
    /// Previous `CamlDomainState::exn_handler` pointer.
    pub(crate) prev_exn_handler: AbiPtr64<u8>,
    /// Saved `CamlDomainState::local_roots` head restored on unwind.
    pub(crate) saved_local_roots: AbiPtr64<CamlRootsBlock>,
    /// Optional domain-rooted `*mut u64` slot receiving `bucket_bits` before `olang_rt_arch_setjmp` unwinds.
    pub(crate) caught_exn_out: *mut u64,
    /// Non-zero (`1`) iff `raise_raw_bucket_without_backtrace` must recycle this trap box into `trap_pool`.
    pub(crate) recycle_on_raise: u8,
}

/// Individually heap-pinned [`ActiveExnTrap`] node cached in [`ThreadDomainContext::trap_pool`].
///
/// Each node owns its own 16-byte-aligned allocation so popped trap frames retain stable addresses
/// while installed on `ds->exn_handler` across nested `try ... with` pushes and pops.
pub(crate) struct PooledExnTrap(pub(crate) Box<ActiveExnTrap>);

impl ActiveExnTrap {
    /// Returns a zero-initialized [`ActiveExnTrap`] ready for stack or heap pinning.
    ///
    /// # Returns
    /// Zeroed [`ActiveExnTrap`].
    #[must_use]
    pub(crate) const fn zeroed() -> Self {
        Self {
            ctx: MachineContext::zeroed(),
            prev_exn_handler: AbiPtr64::null(),
            saved_local_roots: AbiPtr64::null(),
            caught_exn_out: ptr::null_mut(),
            recycle_on_raise: 0,
        }
    }

    /// Allocates a 16-byte-aligned heap-pinned [`ActiveExnTrap`] so `2 KiB` effect fiber frames
    /// avoid placing `304` bytes of trap storage on the coroutine stack.
    ///
    /// # Returns
    /// Heap-pinned `Box<ActiveExnTrap>`.
    #[must_use]
    pub(crate) fn zeroed_boxed() -> Box<Self> {
        Box::new(Self::zeroed())
    }
}

// SAFETY: `ActiveExnTrap` pointers belong exclusively to the owning thread's `ThreadDomainContext`.
unsafe impl Send for ActiveExnTrap {}

/// Per-thread `CamlDomainState` + minor bump arena + remembered set owned in TLS.
pub(crate) struct ThreadDomainContext {
    /// Stable heap-allocated `CamlDomainState` exposed to C via `caml_domain_state_ptr`.
    pub(crate) state: Box<CamlDomainState>,
    /// Underlying demand-paged `mmap` minor arena region.
    pub(crate) minor_arena: ArenaRegion,
    /// Domain-local flat preallocated reference table of major->young / atomic->young field slots.
    pub(crate) remembered: Box<DomainRefTable>,
    /// Per-domain gray mark stack and Yuasa SATB deletion buffer supporting peer work stealing.
    pub(crate) mark_stack: Arc<DomainMarkStack>,
    /// Per-domain `BiBOP` slab bitmap sweep cursor.
    pub(crate) sweep_cursor: DomainSweepCursor,
    /// Per-domain statistical `Gc.Memprof` geometric `young_limit` trigger state.
    pub(crate) memprof_trigger: memprof::DomainMemprofTrigger,
    /// Cumulative minor GC statistics for this domain.
    pub(crate) minor_stats: MinorGcStats,
    /// Hardware-coroutine fiber engine for native `Effect` / `5.3` effect handlers.
    pub(crate) hw_fibers: fiber_engine::DomainFiberEngine,
    /// Cached OS thread stack guard-zone interval `[guard_low, guard_high)` for lock-free `SIGSEGV`/`SIGBUS` checks.
    pub(crate) os_stack_guard_range: (usize, usize),
    /// Per-OS-thread `MINSIGSTKSZ + 64 KiB` alternate signal stack (`sigaltstack`) on Unix targets.
    #[cfg(unix)]
    pub(crate) alt_signal_stack: Option<signals::PosixAltSignalStack>,
    /// Per-domain DLS `Obj.t array` slot (`caml_domain_dls_get` / `caml_domain_dls_set`), GC-rooted.
    pub(crate) dls_state: Box<u64>,
    /// Per-domain GC-rooted caught exception packet slot read by `@olang_rt_take_caught_exn`.
    pub(crate) caught_exn_slot: Box<u64>,
    /// Reusable pre-allocated free-list of 16-byte-aligned [`PooledExnTrap`] frames (`0` per-`try` heap allocations).
    pub(crate) trap_pool: Vec<PooledExnTrap>,
    /// Heap-allocated trap frames pushed by `olang_rt_push_exn_trap`.
    pub(crate) dynamic_traps: BTreeMap<i64, Box<ActiveExnTrap>>,
    /// Monotonic token generator for `olang_rt_push_exn_trap`.
    pub(crate) next_trap_tok: i64,
    /// Parsed `OCAMLRUNPARAM` / `CAMLRUNPARAM` sizing and pacing settings for this domain.
    pub(crate) runparam: OcamlRunparamConfig,
    /// Most recent safepoint / blocking-section native stack pointer observed on this domain.
    pub(crate) last_safepoint_sp: AtomicUsize,
    /// Paused [`crate::arch::MachineContext`] stack key recorded across `caml_release_runtime_system` (`0` when none).
    pub(crate) blocking_paused_sp: AtomicUsize,
    /// Whether automatic backtrace capture on `raise` (`Printexc.record_backtrace`) is active on this domain.
    pub(crate) backtrace_enabled: bool,
    /// Most recently captured raw return-PC backtrace on this domain.
    pub(crate) last_raw_backtrace: Vec<u64>,
    /// Optional multiplexed `Thread` (`systhreads`) coordinator sharing this domain's nursery and `Domain.DLS`.
    pub(crate) systhread_coord: Option<Arc<systhreads::DomainSysthreadCoord>>,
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
        #[cfg(not(all(target_os = "macos", target_pointer_width = "64")))]
        let key_u64 = u64::try_from(key).unwrap_or(0);
        UNIX_TLS_PTHREAD_KEY.store(key_u64, Ordering::Release);
        UNIX_TLS_KEY_READY.store(true, Ordering::Release);
        key
    })
}

#[cfg(windows)]
unsafe extern "system" {
    /// Allocates a Win32 Fiber-Local Storage (`FLS`) slot with an automatic thread-termination callback.
    fn FlsAlloc(lp_callback: Option<unsafe extern "system" fn(*mut core::ffi::c_void)>) -> u32;
    /// Stores `lp_fls_data` in the calling Win32 thread's `FLS` slot for `dw_fls_index`.
    fn FlsSetValue(dw_fls_index: u32, lp_fls_data: *mut core::ffi::c_void) -> i32;
    /// Allocates a Win32 Thread-Local Storage (`TLS`) index for lock-free VEH/fiber lookups.
    fn TlsAlloc() -> u32;
    /// Reads the calling Win32 thread's `TLS` slot for `dw_tls_index`.
    fn TlsGetValue(dw_tls_index: u32) -> *mut core::ffi::c_void;
    /// Writes `lp_tls_value` to the calling Win32 thread's `TLS` slot for `dw_tls_index`.
    fn TlsSetValue(dw_tls_index: u32, lp_tls_value: *mut core::ffi::c_void) -> i32;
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

/// Reads the calling OS thread's cached `*mut ThreadDomainContext` from lock-free, async-signal-safe
/// OS TLS (`< 32`B stack footprint on `2 KiB` fibers and inside `SIGSEGV`/`SIGBUS`/VEH handlers).
///
/// # Returns
/// Cached `*mut ThreadDomainContext`, or `NULL` if this thread has not yet attached.
#[inline(never)]
pub(crate) fn tls_get_domain_ctx() -> *mut ThreadDomainContext {
    #[cfg(unix)]
    {
        let ready: u8;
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
            ready = u8::from(UNIX_TLS_KEY_READY.load(Ordering::Acquire));
            raw_key = UNIX_TLS_PTHREAD_KEY.load(Ordering::Acquire);
        }
        if ready == 0 {
            return ptr::null_mut();
        }
        #[cfg(target_os = "macos")]
        let key: libc::pthread_key_t = raw_key;
        #[cfg(not(target_os = "macos"))]
        let Ok(key) = libc::pthread_key_t::try_from(raw_key) else {
            return ptr::null_mut();
        };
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
fn tls_set_domain_ctx(ptr: *mut ThreadDomainContext, exit_token: DomainExitToken) {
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
        let _ = unsafe { TlsSetValue(tls_idx, ptr.cast::<core::ffi::c_void>()) };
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
fn tls_clear_domain_ctx() -> DomainExitToken {
    #[cfg(unix)]
    {
        let key = ensure_unix_tls_pthread_key();
        // SAFETY: Clearing the calling thread's `pthread_key_t` slot to `NULL`.
        let _ = unsafe { libc::pthread_setspecific(key, ptr::null()) };
    }
    #[cfg(windows)]
    {
        if WIN32_TLS_KEY_READY.load(Ordering::Acquire) {
            let tls_idx =
                u32::try_from(WIN32_TLS_CTX_INDEX.load(Ordering::Acquire)).unwrap_or(u32::MAX);
            // SAFETY: Clearing the calling Win32 thread's `TLS` slot to `NULL`.
            let _ = unsafe { TlsSetValue(tls_idx, ptr::null_mut()) };
        }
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
    /// Lock-free indicator set `Release` while concurrent major marking (`SatbBarrierMode::ActiveSnapshotAtTheBeginning`) is active.
    pub(crate) satb_marking_active: AtomicBool,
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

/// Maximum number of pre-runtime global roots buffered before `GlobalFfiRuntime` initializes.
const BOOTSTRAP_GLOBAL_ROOT_CAP: usize = 1024;

/// Lock-free bootstrap array capturing `@caml_register_global_root` calls prior to `global_runtime()`.
static BOOTSTRAP_GLOBAL_ROOTS: [AtomicUsize; BOOTSTRAP_GLOBAL_ROOT_CAP] =
    [const { AtomicUsize::new(0) }; BOOTSTRAP_GLOBAL_ROOT_CAP];

/// Monotonic count of entries written into [`BOOTSTRAP_GLOBAL_ROOTS`].
static BOOTSTRAP_GLOBAL_ROOT_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Function-pointer signature installed in [`HOOK_REGISTER_GLOBAL_ROOT`].
type RegisterGlobalRootHookFn = fn(*mut u64);

/// Lock-free registration hook switched on once [`global_runtime`] initializes.
static HOOK_REGISTER_GLOBAL_ROOT: std::sync::atomic::AtomicPtr<()> =
    std::sync::atomic::AtomicPtr::new(ptr::null_mut());

/// One-time latch installing post-bootstrap runtime hooks after [`global_runtime`] initializes.
static BOOTSTRAP_HOOKS_INSTALLED: AtomicBool = AtomicBool::new(false);

/// Registers `ptr_u64` directly in the active [`GlobalFfiRuntime::global_roots`] table.
///
/// # Arguments
/// * `ptr_u64` - Static/global `u64` word pointer.
fn register_global_root_into_runtime(ptr_u64: *mut u64) {
    with_global_roots_write(|roots| {
        let _ = roots.register_global(ptr_u64);
    });
}

/// Drains any non-zero addresses in [`BOOTSTRAP_GLOBAL_ROOTS`] up to `limit` into `roots`.
///
/// # Arguments
/// * `roots` - Mutable [`GlobalRootSet`] receiving drained bootstrap addresses.
/// * `limit` - Upper slot count to inspect.
fn drain_bootstrap_global_roots_into(roots: &mut GlobalRootSet, limit: usize) {
    let capped = limit.min(BOOTSTRAP_GLOBAL_ROOT_CAP);
    for slot in BOOTSTRAP_GLOBAL_ROOTS.iter().take(capped) {
        let addr = slot.swap(0, Ordering::AcqRel);
        if addr != 0 {
            let _ = roots.register_global(ptr::with_exposed_provenance_mut(addr));
        }
    }
}

/// Lazily registers `_bigarray` custom operations in `GlobalFfiRuntime` on first `Bigarray` use.
pub(crate) fn ensure_bigarray_custom_ops_registered() {
    static REGISTERED: OnceLock<()> = OnceLock::new();
    let () = *REGISTERED.get_or_init(|| {
        with_global_inner(|inner| {
            inner.custom_ops.insert(
                b"_bigarray".to_vec(),
                (&raw const bigarray::BIGARRAY_CUSTOM_OPS).addr(),
            );
        });
    });
}

/// Lazily configures the host [`EventsMmapBackend`] from `OCAML_RUNTIME_EVENTS_*` when `Runtime_events` is enabled.
pub(crate) fn ensure_runtime_events_mmap_configured() {
    static CONFIGURED: OnceLock<()> = OnceLock::new();
    let () = *CONFIGURED.get_or_init(|| {
        with_global_inner(|inner| {
            let ev_cfg = RuntimeEventsEnvConfig::from_process_env();
            let _ = inner.events.configure_mmap(
                EventsMmapBackend::host_default(),
                ev_cfg,
                monotonic_now_ns(),
            );
            set_global_runtime_events_status_flag(inner.events.status());
        });
    });
}

/// Returns the singleton [`GlobalFfiRuntime`] without eagerly allocating `MajorHeap` slabs.
///
/// # Returns
/// Static reference to [`GlobalFfiRuntime`].
pub(crate) fn global_runtime() -> &'static GlobalFfiRuntime {
    static INSTANCE: OnceLock<GlobalFfiRuntime> = OnceLock::new();
    let rt = INSTANCE.get_or_init(|| {
        let major_heap = MajorHeap::new(HostMemoryPort);
        let mut global_roots = GlobalRootSet::new();
        drain_bootstrap_global_roots_into(
            &mut global_roots,
            BOOTSTRAP_GLOBAL_ROOT_COUNT.load(Ordering::Acquire),
        );
        let named_values: BTreeMap<String, Box<CamlValue>> = BTreeMap::new();
        let mut custom_ops = BTreeMap::new();
        custom_ops.insert(b"_i".to_vec(), (&raw const INT32_CUSTOM_OPS).addr());
        custom_ops.insert(b"_j".to_vec(), (&raw const INT64_CUSTOM_OPS).addr());
        custom_ops.insert(b"_n".to_vec(), (&raw const NATIVEINT_CUSTOM_OPS).addr());
        let events = RuntimeEventsHub::with_default_capacity();
        set_global_runtime_events_status_flag(events.status());
        let argv_strings = program_entry::read_bootstrap_argv_strings();
        GlobalFfiRuntime {
            stw: StwCoordinator::new(),
            minor_arena_pool: RetiredMinorArenaPool::default(),
            has_dirty_direct_shr: AtomicBool::new(false),
            has_inline_method_caches: AtomicBool::new(false),
            satb_marking_active: AtomicBool::new(false),
            named_values: RwLock::new(named_values),
            channels: RwLock::new(BTreeMap::new()),
            global_roots: RwLock::new(global_roots),
            frametables: RwLock::new(FrametableRegistry::new()),
            inner: Mutex::new(GlobalFfiInner {
                major_heap,
                custom_ops,
                events,
                method_cache: BTreeMap::new(),
                inline_method_cache_slots: BTreeSet::new(),
                argv_strings,
                domain_hooks: None,
                gc_control: None,
                finaliser_roots: BTreeMap::new(),
            }),
        }
    });
    if !BOOTSTRAP_HOOKS_INSTALLED.swap(true, Ordering::AcqRel) {
        let hook_fn: RegisterGlobalRootHookFn = register_global_root_into_runtime;
        // SAFETY: `RegisterGlobalRootHookFn` and `*mut ()` share identical pointer width and alignment.
        let hook_ptr: *mut () = unsafe { ptr::from_ref(&hook_fn).cast::<*mut ()>().read() };
        HOOK_REGISTER_GLOBAL_ROOT.store(hook_ptr, Ordering::Release);
        let tail_cnt = BOOTSTRAP_GLOBAL_ROOT_COUNT.load(Ordering::Acquire);
        if tail_cnt > 0 {
            let mut guard = rt
                .global_roots
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            drain_bootstrap_global_roots_into(&mut guard, tail_cnt);
        }
        program_entry::install_argv_sync_hook();
        backtrace::install_backtrace_sites_hook();
    }
    rt
}

/// Computes the 31-bit OCaml constructor stamp hash for an exception name (stripping any module prefix).
///
/// # Arguments
/// * `name` - Exception identifier (e.g., `"Not_found"` or `"Unix.Unix_error"`).
///
/// # Returns
/// 31-bit hash widened to `i64`.
fn compute_exn_tag_hash_i64(name: &str) -> i64 {
    let unqualified = name.rsplit('.').next().unwrap_or(name);
    NonEmptyText::new(unqualified).map_or(0, |ne| {
        i64::from(PolyVariantTagHash::from_tag_name(&ne).raw_u31())
    })
}

/// Lazily populates [`BUILTIN_EXN_NAMES`] into [`GlobalFfiRuntime::named_values`] on first lookup.
fn ensure_builtin_exns_registered() {
    static REGISTERED: OnceLock<()> = OnceLock::new();
    let () = *REGISTERED.get_or_init(|| {
        let mut allocated: Vec<(&'static str, CamlValue)> =
            Vec::with_capacity(BUILTIN_EXN_NAMES.len());
        with_global_inner(|inner| {
            for name in BUILTIN_EXN_NAMES {
                let oid = compute_exn_tag_hash_i64(name);
                let tag_blk = alloc_exn_constructor(&mut inner.major_heap, name, oid);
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

/// Queries the calling OS thread's `(stack_top, (guard_low, guard_high))` geometry once on domain attach
/// so conservative GC scanning covers caller frames and `SIGSEGV`/`SIGBUS` handlers classify stack overflows lock-free.
///
/// # Arguments
/// * `fallback_sp` - Observed stack pointer inside runtime attachment.
///
/// # Returns
/// Pair `(stack_top, (guard_low, guard_high))`.
pub(crate) fn query_os_thread_stack_geometry(fallback_sp: usize) -> (usize, (usize, usize)) {
    #[cfg(target_vendor = "apple")]
    {
        // SAFETY: `pthread_self`, `pthread_get_stackaddr_np`, and `pthread_get_stacksize_np` are thread-safe Darwin queries.
        let (top, sz) = unsafe {
            let thr = libc::pthread_self();
            (
                libc::pthread_get_stackaddr_np(thr).addr(),
                libc::pthread_get_stacksize_np(thr),
            )
        };
        let low = top.saturating_sub(sz);
        (top.max(fallback_sp), (low.saturating_sub(65_536), low))
    }
    #[cfg(all(target_os = "linux", not(target_env = "musl")))]
    {
        // SAFETY: `pthread_attr_t` is zero-initialized and destroyed after `pthread_getattr_np`.
        unsafe {
            let mut attr: libc::pthread_attr_t = core::mem::zeroed();
            if libc::pthread_getattr_np(libc::pthread_self(), &raw mut attr) == 0 {
                let mut base: *mut core::ffi::c_void = ptr::null_mut();
                let mut sz: usize = 0;
                let mut gsz: usize = 0;
                let ok = libc::pthread_attr_getstack(&raw const attr, &raw mut base, &raw mut sz);
                let _ = libc::pthread_attr_getguardsize(&raw const attr, &raw mut gsz);
                let _ = libc::pthread_attr_destroy(&raw mut attr);
                if ok == 0 && !base.is_null() {
                    let low = base.addr();
                    let guard = gsz.max(65_536);
                    return (
                        low.saturating_add(sz).max(fallback_sp),
                        (low.saturating_sub(guard), low),
                    );
                }
            }
        }
        (fallback_sp, (0, 0))
    }
    #[cfg(any(target_os = "freebsd", target_os = "netbsd", target_os = "openbsd"))]
    {
        // SAFETY: `pthread_attr_init` / `pthread_attr_get_np` / `pthread_attr_destroy` query the calling BSD thread.
        unsafe {
            let mut attr: libc::pthread_attr_t = core::mem::zeroed();
            if libc::pthread_attr_init(&raw mut attr) == 0 {
                let got = libc::pthread_attr_get_np(libc::pthread_self(), &raw mut attr);
                let mut base: *mut core::ffi::c_void = ptr::null_mut();
                let mut sz: usize = 0;
                let mut gsz: usize = 0;
                let ok = if got == 0 {
                    let _ = libc::pthread_attr_getguardsize(&raw const attr, &raw mut gsz);
                    libc::pthread_attr_getstack(&raw const attr, &raw mut base, &raw mut sz)
                } else {
                    -1
                };
                let _ = libc::pthread_attr_destroy(&raw mut attr);
                if ok == 0 && !base.is_null() {
                    let low = base.addr();
                    let guard = gsz.max(65_536);
                    return (
                        low.saturating_add(sz).max(fallback_sp),
                        (low.saturating_sub(guard), low),
                    );
                }
            }
        }
        (fallback_sp, (0, 0))
    }
    #[cfg(not(any(
        target_vendor = "apple",
        all(target_os = "linux", not(target_env = "musl")),
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "openbsd",
    )))]
    {
        core::sync::atomic::compiler_fence(Ordering::SeqCst);
        (fallback_sp, (0, 0))
    }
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
pub(crate) fn active_thread_domain_count() -> usize {
    ACTIVE_THREAD_DOMAIN_COUNT.load(Ordering::SeqCst)
}

/// Detaches a spawned OS thread domain upon exit, releasing claimed major slabs and recycling its minor arena via [`Drop`].
#[cfg(any(not(target_family = "wasm"), olang_wasm_threads))]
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
    if name == "__olang_do_at_exit" {
        program_entry::register_at_exit_apply_hook();
    }
    fiber_engine::run_on_domain_c_stack(|| {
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
    });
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

/// Emits a live [`RuntimePhase`] `Begin`/`End` event when `Runtime_events` is active (`1` relaxed load when idle).
///
/// # Arguments
/// * `dom_id` - Emitting domain identifier.
/// * `edge` - [`PhaseEdge::Begin`] or [`PhaseEdge::End`].
/// * `phase` - [`RuntimePhase`] variant.
pub(crate) fn emit_live_runtime_phase_if_active(
    dom_id: usize,
    edge: PhaseEdge,
    phase: RuntimePhase,
) {
    if !is_runtime_events_active_fast() {
        return;
    }
    let ts = monotonic_now_ns();
    with_global_inner_no_poll(|inner| {
        let _ = inner.events.record_runtime_phase(dom_id, ts, edge, phase);
    });
}

/// Emits a live [`RuntimeCounter`] sample when `Runtime_events` is active (`1` relaxed load when idle).
///
/// # Arguments
/// * `dom_id` - Emitting domain identifier.
/// * `counter` - [`RuntimeCounter`] variant.
/// * `value` - Sampled 64-bit counter value.
pub(crate) fn emit_live_runtime_counter_if_active(
    dom_id: usize,
    counter: RuntimeCounter,
    value: u64,
) {
    if !is_runtime_events_active_fast() {
        return;
    }
    let ts = monotonic_now_ns();
    with_global_inner_no_poll(|inner| {
        let _ = inner
            .events
            .record_runtime_counter(dom_id, ts, counter, value);
    });
}

/// Emits live `MajorHeap` pool, live, and large word counters on `dom_id` when `Runtime_events` is active.
///
/// # Arguments
/// * `dom_id` - Emitting domain identifier.
pub(crate) fn emit_live_major_heap_counters_if_active(dom_id: usize) {
    if !is_runtime_events_active_fast() {
        return;
    }
    let ts = monotonic_now_ns();
    with_global_inner_no_poll(|inner| {
        let snap = inner.major_heap.compute_heap_stat_snapshot();
        let pool_w = u64::try_from(inner.major_heap.slab_count().saturating_mul(4096)).unwrap_or(0);
        let live_w = u64::try_from(snap.live_words).unwrap_or(0);
        let total_w = u64::try_from(snap.heap_words).unwrap_or(0);
        let large_w = total_w.saturating_sub(pool_w);
        let _ = inner.events.record_runtime_counter(
            dom_id,
            ts,
            RuntimeCounter::MajorHeapPoolWords,
            pool_w,
        );
        let _ = inner.events.record_runtime_counter(
            dom_id,
            ts,
            RuntimeCounter::MajorHeapPoolLiveWords,
            live_w,
        );
        let _ = inner.events.record_runtime_counter(
            dom_id,
            ts,
            RuntimeCounter::MajorHeapLargeWords,
            large_w,
        );
    });
}

/// Emits a live [`LifecycleKind`] (`DomainSpawn` / `DomainTerminate`) event when `Runtime_events` is active.
///
/// # Arguments
/// * `dom_id` - Emitting domain identifier.
/// * `kind` - [`LifecycleKind`].
pub(crate) fn emit_live_domain_lifecycle_if_active(dom_id: usize, kind: LifecycleKind) {
    if !is_runtime_events_active_fast() {
        return;
    }
    let ts = monotonic_now_ns();
    let arg = u32::try_from(dom_id).ok().filter(|&v| v > 0);
    with_global_inner_no_poll(|inner| {
        let _ = inner.events.record_domain_lifecycle(dom_id, ts, kind, arg);
    });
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

/// Routes a signal safepoint interrupt to a **single** eligible domain (preferring the calling
/// domain when attached in `Mutator` mode, else the first `Mutator` domain, else the first attached
/// domain) so asynchronous signals do not stall all peer domains.
pub(crate) fn interrupt_single_eligible_domain_for_signal() {
    let raw = tls_get_domain_ctx();
    let stw = &global_runtime().stw;
    if !raw.is_null() {
        // SAFETY: `raw` is the calling OS thread's live `ThreadDomainContext`.
        let cur_dom = unsafe { (*raw).state.domain_id_typed() };
        if stw.domain_mode(cur_dom).ok() == Some(DomainExecMode::Mutator) {
            // SAFETY: Interrupting the calling mutator domain's `young_limit` lock-free.
            unsafe { (*raw).state.signal_interrupt() };
            return;
        }
    }
    let guard = thread_domain_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut signalled = false;
    for dom in guard.iter() {
        if stw.domain_mode(dom.state.domain_id_typed()).ok() == Some(DomainExecMode::Mutator) {
            dom.state.signal_interrupt();
            signalled = true;
            break;
        }
    }
    if !signalled {
        for dom in guard.iter().take(1) {
            dom.state.signal_interrupt();
        }
    }
}

/// Restores `normal_young_limit()` on attached domains once queued asynchronous signals have been drained.
pub(crate) fn clear_all_domains_signal_interrupt() {
    let guard = thread_domain_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for dom in guard.iter() {
        dom.state.clear_interrupt();
    }
}

/// Lock-free async-signal-safe helper popping the innermost [`ActiveExnTrap`] from `raw_tctx`
/// and returning its [`MachineContext`] landing pad pointer (`None` when `raw_tctx` or `exn_handler` is null).
///
/// # Arguments
/// * `raw_tctx` - Calling thread's `*mut ThreadDomainContext` from [`tls_get_domain_ctx`].
///
/// # Returns
/// `Some(*const MachineContext)` when an active OCaml exception trap was popped, else `None`.
///
/// # Safety
/// Must only be invoked on the OS thread owning `raw_tctx` inside a fault handler or unwind path.
#[cfg(not(target_family = "wasm"))]
pub(crate) unsafe fn try_pop_active_exn_trap_for_fault(
    raw_tctx: *mut ThreadDomainContext,
) -> Option<*const MachineContext> {
    if raw_tctx.is_null() {
        return None;
    }
    // SAFETY: `raw_tctx` belongs exclusively to the faulting OS thread.
    unsafe {
        let ds = &raw mut *(*raw_tctx).state;
        let trap_raw = (*ds).exn_handler.raw();
        if trap_raw == 0 {
            return None;
        }
        let trap_addr = usize::try_from(trap_raw).unwrap_or(0);
        let trap_ptr = ptr::with_exposed_provenance::<ActiveExnTrap>(trap_addr);
        (*ds).exn_handler = (*trap_ptr).prev_exn_handler;
        (*ds).local_roots = (*trap_ptr).saved_local_roots;
        Some(&raw const (*trap_ptr).ctx)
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
#[cfg(any(not(target_family = "wasm"), olang_wasm_threads))]
pub(crate) fn attach_thread_domain_with_id(preassigned_id: usize) {
    let _ = attach_current_thread_domain_inner(Some(preassigned_id));
}

/// Returns the non-null `*mut ThreadDomainContext` for the calling OS thread via zero-cost TLS lookup.
///
/// # Returns
/// Non-null `*mut ThreadDomainContext`.
#[inline(never)]
pub(crate) fn ensure_thread_domain_ctx_ptr() -> *mut ThreadDomainContext {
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
#[inline(never)]
pub(crate) fn ensure_thread_domain_ptr() -> *mut CamlDomainState {
    let ctx_ptr = ensure_thread_domain_ctx_ptr();
    // SAFETY: `ctx_ptr` points to a heap-pinned `Box<ThreadDomainContext>` owned exclusively by this thread.
    unsafe { &raw mut *(*ctx_ptr).state }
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
    rt.satb_marking_active.store(
        inner.major_heap.satb_barrier_mode() == SatbBarrierMode::ActiveSnapshotAtTheBeginning,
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
#[cfg(not(target_family = "wasm"))]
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
    concurrency_and_gc::run_minor_gc_coordinated(caller_sp)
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
/// Diverging error handler raising `Invalid_argument` from an [`OlangError`].
///
/// # Arguments
/// * `err` - Runtime failure converted into OCaml `Invalid_argument`.
pub(crate) fn raise_invalid_arg_err(err: &OlangError) -> ! {
    #[cfg(target_family = "wasm")]
    {
        if let OlangError::RuntimeFault { reason, .. } = err {
            raise_named_with_rust_str("Invalid_argument", reason);
        }
        if let OlangError::InvalidDomainValue { constraint, .. } = err {
            raise_named_with_rust_str("Invalid_argument", constraint);
        }
        if let OlangError::IntegerOutOfRange { bounds, .. } = err {
            raise_named_with_rust_str("Invalid_argument", bounds);
        }
        raise_named_with_rust_str("Invalid_argument", "olang_rt fault")
    }
    #[cfg(not(target_family = "wasm"))]
    {
        raise_named_with_rust_str("Invalid_argument", &err.to_string())
    }
}

/// Unwraps `res` or raises OCaml `Invalid_argument` across the active exception trap.
///
/// # Arguments
/// * `res` - Fallible runtime result.
///
/// # Returns
/// Unwrapped `T` when `Ok`.
pub(crate) fn or_raise_invalid_arg<T>(res: OlangResult<T>) -> T {
    match res {
        Ok(val) => val,
        Err(err) => raise_invalid_arg_err(&err),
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

/// Looks up or lazily creates and registers the GC-rooted `Object_tag` (`248`) `[name_str, oid]`
/// exception constructor slot for `exn_name` in [`GlobalFfiRuntime::named_values`].
///
/// # Arguments
/// * `exn_name` - Exception constructor identifier (e.g., `"Failure"` or `"Unix.Unix_error"`).
///
/// # Returns
/// 2-word `Object_tag` (`248`) exception constructor [`RuntimeValue`] matching `*caml_named_value(exn_name)`.
pub(crate) fn lookup_or_create_named_exn_slot(exn_name: &str) -> RuntimeValue {
    fiber_engine::run_on_domain_c_stack(|| {
        if let Some(existing) = lookup_named_slot_val(exn_name)
            && unsafe { existing.read_header() }.map(|h| h.tag).ok() == Some(BlockTag::Object)
        {
            return existing;
        }
        let oid = compute_exn_tag_hash_i64(exn_name);
        let slot =
            with_global_inner(|inner| alloc_exn_constructor(&mut inner.major_heap, exn_name, oid));
        upsert_named_value_slot(exn_name, to_c_val(slot));
        slot
    })
}

/// Preserves `tag_rv` verbatim when it is an `Object_tag` (`248`) exception constructor slot, or
/// falls back to the canonical `"Exn"` `Object_tag` constructor slot.
///
/// # Arguments
/// * `tag_rv` - Candidate exception constructor [`RuntimeValue`].
///
/// # Returns
/// Valid `Object_tag` (`248`) exception constructor [`RuntimeValue`].
pub(crate) fn normalize_exn_slot(tag_rv: RuntimeValue) -> RuntimeValue {
    if unsafe { tag_rv.read_header() }.map(|h| h.tag).ok() == Some(BlockTag::Object) {
        tag_rv
    } else {
        lookup_or_create_named_exn_slot("Exn")
    }
}

/// Allocates a standard upstream OCaml exception value from `slot_rv` and `payload`.
///
/// - When `payload` is empty, returns `slot_rv` directly (`Object_tag = 248`, `[name_str, oo_id]`).
/// - When `payload` is non-empty, allocates a `(1 + payload.len())`-word tag-`0` block
///   `[slot_rv, arg_1, ..., arg_k]`.
///
/// # Arguments
/// * `slot_rv` - `Object_tag` (`248`) exception extension constructor [`RuntimeValue`].
/// * `payload` - Ordered payload `RuntimeValue` words.
///
/// # Returns
/// Standard OCaml exception packet [`RuntimeValue`].
pub(crate) fn alloc_exn_packet_with_slot(slot_rv: RuntimeValue, payload: &[u64]) -> RuntimeValue {
    if payload.is_empty() {
        return slot_rv;
    }
    fiber_engine::run_on_domain_c_stack(|| {
        with_global_inner(|inner| {
            let mut words = Vec::with_capacity(payload.len().saturating_add(1));
            words.push(slot_rv.raw());
            words.extend_from_slice(payload);
            let wo = u64::try_from(words.len()).unwrap_or(2);
            let b = Wosize::new(wo)
                .and_then(|w| {
                    inner.major_heap.alloc_shr(
                        w,
                        BlockTag::Structured(0),
                        RuntimeValue::UNIT.raw(),
                        None,
                    )
                })
                .unwrap_or(RuntimeValue::UNIT);
            // SAFETY: `b` is freshly allocated with `words.len()` payload slots.
            unsafe { write_block_words_unchecked(b, &words) };
            b
        })
    })
}

/// Allocates a standard upstream OCaml exception packet for `exn_name`.
///
/// Produces nullary `Object_tag` (`248`) `[name_str, oo_id]` when `payload` is empty, or tag-`0`
/// `[exn_slot, arg_1, ..., arg_k]` when `payload` is non-empty.
///
/// # Arguments
/// * `exn_name` - Exception constructor name.
/// * `payload` - Ordered payload `RuntimeValue` words.
///
/// # Returns
/// Allocated exception packet [`RuntimeValue`].
#[must_use]
pub fn alloc_exn_packet_named(exn_name: &str, payload: &[u64]) -> RuntimeValue {
    let slot = lookup_or_create_named_exn_slot(exn_name);
    alloc_exn_packet_with_slot(slot, payload)
}

/// Allocates a unary `[msg, tagged_hash, name_str]` exception packet and raises it non-locally.
///
/// # Arguments
/// * `exn_name` - Registered exception constructor name.
/// * `msg` - Diagnostic message string.
pub fn raise_named_with_rust_str(exn_name: &str, msg: &str) -> ! {
    let bucket = fiber_engine::run_on_domain_c_stack(|| {
        let msg_val = with_global_inner(|inner| {
            inner
                .major_heap
                .alloc_string(msg.as_bytes())
                .unwrap_or(RuntimeValue::UNIT)
        });
        alloc_exn_packet_named(exn_name, &[msg_val.raw()])
    });
    // SAFETY: Jumping to active `CamlDomainState::exn_handler` with zero live MutexGuards.
    unsafe { raise_raw_bucket_noreturn(bucket.raw()) }
}

/// Restores `local_roots` and `exn_handler` from `CamlDomainState::exn_handler` and unwinds via
/// [`arch_restore_context`].
///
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
    unsafe {
        let trap_raw = (*ds).exn_handler.raw();
        #[cfg(target_pointer_width = "64")]
        let trap_addr = usize::from_ne_bytes(trap_raw.to_ne_bytes());
        #[cfg(target_pointer_width = "32")]
        let trap_addr = usize::try_from(trap_raw).unwrap_or(0);
        let trap_ptr = ptr::with_exposed_provenance_mut::<ActiveExnTrap>(trap_addr);
        (*ds).exn_handler = (*trap_ptr).prev_exn_handler;
        (*ds).local_roots = (*trap_ptr).saved_local_roots;
        let out_slot = (*trap_ptr).caught_exn_out;
        if !out_slot.is_null() {
            out_slot.write(bucket_bits);
        }
        if (*trap_ptr).recycle_on_raise != 0 {
            let mc_copy = (*trap_ptr).ctx;
            (*trap_ptr).caught_exn_out = ptr::null_mut();
            (*trap_ptr).recycle_on_raise = 0;
            recycle_pooled_exn_trap_raw(trap_ptr);
            arch_restore_context(&raw const mc_copy, bucket_bits)
        }
        arch_restore_context(trap_ptr.cast::<MachineContext>(), bucket_bits)
    }
}

/// Pops a reusable [`ActiveExnTrap`] from the calling domain's `trap_pool` (allocating only on pool miss).
///
/// # Returns
/// Raw `*mut ActiveExnTrap` exclusively owned by the caller.
pub(crate) fn acquire_pooled_exn_trap_raw() -> *mut ActiveExnTrap {
    let mut boxed = with_thread_domain(|tctx| {
        tctx.trap_pool
            .pop()
            .map_or_else(ActiveExnTrap::zeroed_boxed, |p| p.0)
    });
    boxed.caught_exn_out = ptr::null_mut();
    boxed.recycle_on_raise = 0;
    Box::into_raw(boxed)
}

/// Returns a raw `*mut ActiveExnTrap` back to the calling domain's `trap_pool` (up to `32` cached traps).
///
/// # Arguments
/// * `trap_ptr` - Raw pointer previously obtained from [`acquire_pooled_exn_trap_raw`].
///
/// # Safety
/// Caller must surrender exclusive ownership of `trap_ptr` (`Box::from_raw` sound).
pub(crate) unsafe fn recycle_pooled_exn_trap_raw(trap_ptr: *mut ActiveExnTrap) {
    // SAFETY: Caller surrenders exclusive ownership of `trap_ptr`.
    let mut boxed = unsafe { Box::from_raw(trap_ptr) };
    boxed.caught_exn_out = ptr::null_mut();
    boxed.recycle_on_raise = 0;
    with_thread_domain(|tctx| {
        if tctx.trap_pool.len() < 32 {
            tctx.trap_pool.push(PooledExnTrap(boxed));
        }
    });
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

/// Generic `extern "C"` trampoline invoked by [`arch_try_call`] without `dyn` trait objects.
///
/// # Arguments
/// * `closure_ptr_addr` - Exposed provenance address of caller-pinned `*mut F`.
///
/// # Returns
/// Raw 64-bit [`RuntimeValue`] bits.
extern "C" fn catch_generic_trampoline<F: FnMut() -> RuntimeValue>(closure_ptr_addr: usize) -> u64 {
    let fn_ptr = ptr::with_exposed_provenance_mut::<F>(closure_ptr_addr);
    // SAFETY: `fn_ptr` points to the live `F` local in `catch_caml_exception_in_trap`.
    unsafe { (*fn_ptr)() }.raw()
}

/// Installs `trap_ptr` on the calling domain's `CamlDomainState::exn_handler` in an isolated leaf frame
/// so its locals pop before [`arch_try_call`] enters `2 KiB` (`Dynamic2KiB`) fiber user code.
///
/// # Arguments
/// * `trap_ptr` - Non-null 16-byte-aligned `*mut ActiveExnTrap`.
///
/// # Returns
/// Previous `exn_handler` [`AbiPtr64`].
///
/// # Safety
/// Caller must ensure `trap_ptr` points to exclusively owned writable [`ActiveExnTrap`] storage.
#[inline(never)]
unsafe fn install_exn_trap_leaf(trap_ptr: *mut ActiveExnTrap) -> AbiPtr64<u8> {
    let ds = ensure_thread_domain_ptr();
    // SAFETY: `ds` is the current thread's `CamlDomainState`, and `trap_ptr` is exclusively owned.
    unsafe {
        let pe = (*ds).exn_handler;
        let sr = (*ds).local_roots;
        (*trap_ptr).prev_exn_handler = pe;
        (*trap_ptr).saved_local_roots = sr;
        (*ds).exn_handler = AbiPtr64::from_mut_ptr(trap_ptr.cast::<u8>());
        pe
    }
}

/// Restores `prev_exn` on the currently executing domain's `CamlDomainState::exn_handler` in an isolated leaf frame.
///
/// # Arguments
/// * `prev_exn` - Previous `exn_handler` [`AbiPtr64`] returned by [`install_exn_trap_leaf`].
///
/// # Safety
/// Must be called on an attached domain thread upon normal return from [`arch_try_call`].
#[inline(never)]
unsafe fn restore_exn_trap_leaf(prev_exn: AbiPtr64<u8>) {
    let exit_ds = ensure_thread_domain_ptr();
    // SAFETY: Reloading `exit_ds` ensures cross-domain migrated fibers restore `prev_exn` on the active domain.
    unsafe { (*exit_ds).exn_handler = prev_exn };
}

/// Monomorphic implementation of [`catch_caml_exception_in_trap`] keeping its live stack frame `< 48` bytes
/// across [`arch_try_call`] and reloading TLS `*mut CamlDomainState` on normal exit across cross-domain migration.
///
/// # Arguments
/// * `trap_ptr` - Non-null 16-byte-aligned `*mut ActiveExnTrap` valid until `entry_fn` returns or unwinds.
/// * `entry_fn` - `extern "C"` trampoline entry point.
/// * `closure_addr` - Opaque closure pointer address forwarded to `entry_fn`.
///
/// # Returns
/// [`ArchCatchOutcome::Returned`] or [`ArchCatchOutcome::Raised`].
///
/// # Safety
/// Caller must ensure `trap_ptr` points to exclusively owned writable [`ActiveExnTrap`] storage
/// outliving this call and `entry_fn(closure_addr)` is sound.
pub(crate) unsafe fn catch_caml_exception_raw(
    trap_ptr: *mut ActiveExnTrap,
    entry_fn: extern "C" fn(usize) -> u64,
    closure_addr: usize,
) -> ArchCatchOutcome {
    // SAFETY: `trap_ptr` is exclusively owned for the duration of `catch_caml_exception_raw`.
    let prev_exn = unsafe { install_exn_trap_leaf(trap_ptr) };
    // SAFETY: `&raw mut (*trap_ptr).ctx` is field 0 of `*trap_ptr` and outlives `entry_fn`.
    let outcome = unsafe { arch_try_call(&raw mut (*trap_ptr).ctx, entry_fn, closure_addr) };
    if let ArchCatchOutcome::Returned(_) = outcome {
        // SAFETY: Restoring `prev_exn` on the active domain upon normal return.
        unsafe { restore_exn_trap_leaf(prev_exn) };
    }
    #[cfg(windows)]
    signals::maybe_reset_win32_stack_overflow_after_unwind();
    outcome
}

/// Executes `body` using a caller-provided pinned `*mut ActiveExnTrap` (avoiding a `304`-byte stack
/// allocation on `2 KiB` effect fiber frames) and reloads TLS `*mut CamlDomainState` on exit so
/// cross-domain continuation migration restores `exn_handler` on the resuming domain.
///
/// # Arguments
/// * `trap_ptr` - Non-null 16-byte-aligned `*mut ActiveExnTrap` valid until `body` returns or unwinds.
/// * `body` - Closure returning a [`RuntimeValue`] when no OCaml exception is raised.
///
/// # Returns
/// [`ArchCatchOutcome::Returned`] or [`ArchCatchOutcome::Raised`].
///
/// # Safety
/// Caller must ensure `trap_ptr` points to exclusively owned writable [`ActiveExnTrap`] storage
/// outliving this call.
pub(crate) unsafe fn catch_caml_exception_in_trap<F: FnMut() -> RuntimeValue>(
    trap_ptr: *mut ActiveExnTrap,
    mut body: F,
) -> ArchCatchOutcome {
    let closure_addr = (&raw mut body).expose_provenance();
    // SAFETY: `trap_ptr` and `body` remain valid across `catch_caml_exception_raw`.
    unsafe { catch_caml_exception_raw(trap_ptr, catch_generic_trampoline::<F>, closure_addr) }
}

/// Heap-allocates and installs an [`ActiveExnTrap`] in an isolated leaf frame (`0` `Box` locals on `2 KiB` fibers).
///
/// # Arguments
/// * `out_prev` - Output slot receiving the previous `CamlDomainState::exn_handler`.
///
/// # Returns
/// Raw heap pointer `*mut ActiveExnTrap` whose `.ctx` field is ready for [`arch_try_call`].
///
/// # Safety
/// Caller must pass a valid writable `out_prev` and pair with [`free_and_restore_exn_trap_leaf`].
#[inline(never)]
unsafe fn alloc_and_install_exn_trap_leaf(out_prev: *mut AbiPtr64<u8>) -> *mut ActiveExnTrap {
    let trap_ptr = acquire_pooled_exn_trap_raw();
    // SAFETY: `trap_ptr` is uniquely owned and `out_prev` is writable.
    unsafe {
        let prev = install_exn_trap_leaf(trap_ptr);
        out_prev.write(prev);
    }
    trap_ptr
}

/// Restores `prev_exn` on normal return and frees a heap-allocated `*mut ActiveExnTrap` in an isolated leaf frame.
///
/// # Arguments
/// * `trap_ptr` - Heap pointer returned by [`alloc_and_install_exn_trap_leaf`].
/// * `prev_exn` - Saved `exn_handler` value.
/// * `outcome` - Captured [`ArchCatchOutcome`].
///
/// # Safety
/// Caller must pass `trap_ptr` from [`alloc_and_install_exn_trap_leaf`] exactly once.
#[inline(never)]
unsafe fn free_and_restore_exn_trap_leaf(
    trap_ptr: *mut ActiveExnTrap,
    prev_exn: AbiPtr64<u8>,
    outcome: ArchCatchOutcome,
) {
    if let ArchCatchOutcome::Returned(_) = outcome {
        // SAFETY: Restoring `prev_exn` on the active domain upon normal return.
        unsafe { restore_exn_trap_leaf(prev_exn) };
    }
    #[cfg(windows)]
    signals::maybe_reset_win32_stack_overflow_after_unwind();
    // SAFETY: Returning `trap_ptr` to the calling domain's `trap_pool`.
    unsafe { recycle_pooled_exn_trap_raw(trap_ptr) };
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
    let mut prev_exn = AbiPtr64::null();
    let closure_addr = (&raw mut body).expose_provenance();
    // SAFETY: Heap-allocating and installing `trap_ptr` directly without intermediate wrapper frames.
    unsafe {
        let trap_ptr = alloc_and_install_exn_trap_leaf(&raw mut prev_exn);
        let outcome = arch_try_call(
            trap_ptr.cast::<MachineContext>(),
            catch_generic_trampoline::<F>,
            closure_addr,
        );
        free_and_restore_exn_trap_leaf(trap_ptr, prev_exn, outcome);
        outcome
    }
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
    fiber_engine::run_on_domain_c_stack(|| {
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
            memprof::MemprofAllocGeneration::SharedMajor,
            memprof::MemprofAllocSource::Custom,
        );
        Ok(blk)
    })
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

/// Returns the calling thread's `struct caml_domain_state *`, or `NULL` on unattached foreign C
/// threads without lazily attaching a domain (`<caml/domain_state.h>` `Caml_state_opt`).
///
/// # Returns
/// Attached `*mut CamlDomainState`, or `NULL` if the calling OS thread is not attached.
///
/// # Safety
/// Safe to invoke from any attached or unattached OS thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_domain_state_opt_ptr() -> *mut CamlDomainState {
    let raw = tls_get_domain_ctx();
    if raw.is_null() {
        ptr::null_mut()
    } else {
        // SAFETY: `raw` points to the calling thread's live `ThreadDomainContext`.
        unsafe { &raw mut *(*raw).state }
    }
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

/// Shades `old_rv` onto the calling domain's [`DomainMarkStack`] when a concurrent major marking
/// cycle (`SatbBarrierMode::ActiveSnapshotAtTheBeginning`) is active (Yuasa deletion write barrier).
///
/// # Arguments
/// * `old_rv` - Overwritten [`RuntimeValue`] read from a major-heap or global slot prior to mutation.
#[inline]
pub fn shade_old_value_if_marking(old_rv: RuntimeValue) {
    if !old_rv.is_block() || !global_runtime().satb_marking_active.load(Ordering::Acquire) {
        return;
    }
    let should_flush = with_thread_domain(|tctx| {
        if is_any_domain_young_block(&tctx.state, old_rv) {
            false
        } else {
            tctx.mark_stack.push_local(old_rv);
            tctx.mark_stack.len() >= memprof::tweak_satb_flush_threshold()
        }
    });
    if should_flush {
        let stack = with_thread_domain(|tctx| Arc::clone(&tctx.mark_stack));
        with_global_inner(|inner| {
            for item in stack.drain_all() {
                // SAFETY: `item` was captured on `stack` while `Marking` is active (STW termination drains `stack`).
                let _ = unsafe { inner.major_heap.reenqueue_domain_mark_entry(item) };
            }
        });
    }
}

/// Compiler-emitted C-ABI Yuasa SATB deletion write-barrier entrypoint (`@olang_rt_shade_old_if_marking`)
/// invoked when overwriting a major-heap field with a provable immediate (`None` / `0` / `[]`).
///
/// # Arguments
/// * `old_val` - Previous OCaml `value` read from `*fp` before storing the replacement immediate.
///
/// # Safety
/// Caller must pass a valid live OCaml `value` read from an initialized heap slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_shade_old_if_marking(old_val: CamlValue) {
    shade_old_value_if_marking(from_c_val(old_val));
}

/// Generational + Yuasa SATB GC write barrier storing `val` into `*fp` (`<caml/memory.h>` `Store_field`).
///
/// Executes in $O(1)$ time across both single-domain and multi-domain workloads without ever
/// triggering synchronous minor GC:
/// 1. Shades the overwritten `*fp` value if concurrent major marking is active (Yuasa deletion barrier).
/// 2. Publishes `val` into `*fp` via `Release` atomic store.
/// 3. Appends `fp` to the calling domain's flat [`DomainRefTable`] if `fp` lies outside the domain's
///    minor nursery and `val` points into any active domain's minor nursery.
///
/// # Arguments
/// * `fp` - Destination field pointer `&Field(block, offset)`.
/// * `val` - Uniform OCaml `value` to write.
///
/// # Safety
/// Caller must ensure `fp` points to a valid mutable 8-byte-aligned heap-block field word.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_modify(fp: *mut CamlValue, val: CamlValue) {
    if fp.is_null() {
        return;
    }
    let field_u64 = fp.cast::<u64>();
    let new_rv = from_c_val(val);
    let marking = global_runtime().satb_marking_active.load(Ordering::Acquire);
    let mut flush_satb = false;
    with_thread_domain(|tctx| {
        let start = tctx.state.young_start.addr();
        let end = tctx.state.young_end.addr();
        let dst_in_young = (start..end).contains(&field_u64.addr());
        if !dst_in_young && marking {
            // SAFETY: Caller guarantees `field_u64` is a readable 8-byte-aligned initialized heap field.
            let old_raw = unsafe {
                std::sync::atomic::AtomicU64::from_ptr(field_u64).load(Ordering::Acquire)
            };
            let old_rv = RuntimeValue::from_raw(old_raw);
            if old_rv.is_block() && !is_any_domain_young_block(&tctx.state, old_rv) {
                tctx.mark_stack.push_local(old_rv);
                flush_satb = tctx.mark_stack.len() >= memprof::tweak_satb_flush_threshold();
            }
        }
        // SAFETY: Caller guarantees `field_u64` is a writable 8-byte-aligned heap field slot.
        unsafe {
            std::sync::atomic::AtomicU64::from_ptr(field_u64)
                .store(new_rv.raw(), Ordering::Release);
        }
        if !dst_in_young && is_any_domain_young_block(&tctx.state, new_rv) {
            tctx.remembered.insert(field_u64);
        }
    });
    if flush_satb {
        shade_old_value_if_marking(RuntimeValue::UNIT);
    }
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
    // SAFETY: Delegating to `caml_modify` preserves major->young `DomainRefTable` and SATB invariants safely.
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
    let hook_ptr = core::hint::black_box(&HOOK_REGISTER_GLOBAL_ROOT).load(Ordering::Acquire);
    if !hook_ptr.is_null() {
        // SAFETY: Non-null `hook_ptr` was stored exclusively from `register_global_root_into_runtime`.
        let hook: RegisterGlobalRootHookFn = unsafe {
            ptr::from_ref(&hook_ptr)
                .cast::<RegisterGlobalRootHookFn>()
                .read()
        };
        hook(root_addr.cast::<u64>());
        return;
    }
    let addr = root_addr.addr();
    if addr != 0 {
        let idx = BOOTSTRAP_GLOBAL_ROOT_COUNT.fetch_add(1, Ordering::AcqRel);
        if let Some(slot) = BOOTSTRAP_GLOBAL_ROOTS.get(idx) {
            slot.store(addr, Ordering::Release);
        }
    }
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

/// Registers a generational C global `value` root (`<caml/memory.h>`), marking it dirty for minor GC
/// **only** if its initial contents currently point into a minor nursery.
///
/// # Arguments
/// * `root_addr` - Address of generational global `value` variable.
///
/// # Safety
/// Caller must keep `root_addr` valid and initialized until `caml_remove_generational_global_root`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_register_generational_global_root(root_addr: *mut CamlValue) {
    let ptr_u64 = root_addr.cast::<u64>();
    let addr = ptr_u64.addr();
    let initially_young = if addr != 0 && addr.trailing_zeros() >= 3 {
        // SAFETY: Caller guarantees `root_addr` is an initialized 8-byte-aligned `value` slot.
        let init_rv = from_c_val(unsafe { root_addr.read() });
        with_thread_domain(|tctx| is_any_domain_young_block(&tctx.state, init_rv))
    } else {
        false
    };
    with_global_roots_write(|roots| {
        if roots.register_generational_clean(ptr_u64).is_ok() && initially_young {
            roots.mark_generational_dirty(ptr_u64);
        }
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

/// Updates a generational global root slot to `newval` (`<caml/memory.h>`), shading the overwritten
/// value under Yuasa SATB and dirtying `root_addr` for minor GC **only** when `newval` is young.
///
/// # Arguments
/// * `root_addr` - Registered generational global root slot.
/// * `newval` - Replacement OCaml `value`.
///
/// # Safety
/// Caller must pass a valid writable 8-byte-aligned `value *` slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_modify_generational_global_root(
    root_addr: *mut CamlValue,
    newval: CamlValue,
) {
    if root_addr.is_null() {
        return;
    }
    // SAFETY: `root_addr` was checked non-null and holds the previous OCaml `value`.
    let old_rv = from_c_val(unsafe { root_addr.read() });
    shade_old_value_if_marking(old_rv);
    // SAFETY: Writing replacement `newval` into `root_addr`.
    unsafe { root_addr.write(newval) };
    let new_rv = from_c_val(newval);
    let is_young = with_thread_domain(|tctx| is_any_domain_young_block(&tctx.state, new_rv));
    if is_young {
        let roots_guard = global_runtime()
            .global_roots
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        roots_guard.mark_generational_dirty(root_addr.cast::<u64>());
    }
}

/// Internal heap allocation helper routing `<= MAX_YOUNG_WOSIZE` to the lock-free minor bump arena.
///
/// Advances `memprof_young_trigger` or runs coordinated STW minor GC on overflow, and routes larger
/// blocks directly to `MajorHeap` via `with_global_inner` (`lock_inner_stw_aware`).
///
/// # Arguments
/// * `wosize` - Payload word count (`0` returns canonical atom).
/// * `tag_byte` - Raw header tag byte.
/// * `fill_word` - Initial 64-bit word written to payload slots.
/// * `target` - [`AllocTarget::YoungPreferred`] or [`AllocTarget::MajorOnly`].
/// * `source` - [`memprof::MemprofAllocSource`] origin classification.
///
/// # Returns
/// Allocated [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on invalid `wosize` or allocation failure.
pub(crate) fn alloc_block_with_fill(
    wosize: usize,
    tag_byte: u8,
    fill_word: u64,
    target: AllocTarget,
    source: memprof::MemprofAllocSource,
) -> OlangResult<RuntimeValue> {
    let tag = BlockTag::from_byte(tag_byte);
    if wosize == 0 {
        return Ok(RuntimeValue::atom(tag));
    }
    let wo = Wosize::new(u64::try_from(wosize).unwrap_or(u64::MAX))?;
    if target == AllocTarget::YoungPreferred
        && wo.words() <= MAX_YOUNG_WOSIZE
        && !tls_get_domain_ctx().is_null()
    {
        let young_res = with_thread_domain(|tctx| unsafe {
            // SAFETY: `tctx.state` owns the calling thread's valid minor bump arena.
            try_alloc_young(&mut tctx.state, wo, tag, fill_word, &mut tctx.minor_stats)
        });
        if let Some(young_blk) = young_res? {
            memprof::maybe_sample_allocation(
                young_blk,
                wo.words(),
                memprof::MemprofAllocGeneration::MinorNursery,
                source,
            );
            return Ok(young_blk);
        }
    }
    fiber_engine::run_on_domain_c_stack(|| {
        alloc_block_with_fill_slow(wo, tag, fill_word, target, source)
    })
}

/// Slow-path minor GC / `Memprof` rearm / `MajorHeap` allocation executed on `CamlDomainState::c_stack`
/// when invoked from a `2 KiB` effect fiber.
///
/// # Arguments
/// * `wo` - Non-zero payload [`Wosize`].
/// * `tag` - Decoded [`BlockTag`].
/// * `fill_word` - Initial 64-bit word written to payload slots.
/// * `target` - [`AllocTarget::YoungPreferred`] or [`AllocTarget::MajorOnly`].
/// * `source` - [`memprof::MemprofAllocSource`] origin classification.
///
/// # Returns
/// Allocated [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError`] on minor promotion or major allocation failure.
fn alloc_block_with_fill_slow(
    wo: Wosize,
    tag: BlockTag,
    fill_word: u64,
    target: AllocTarget,
    source: memprof::MemprofAllocSource,
) -> OlangResult<RuntimeValue> {
    if target == AllocTarget::YoungPreferred && wo.words() <= MAX_YOUNG_WOSIZE {
        for _ in 0..8 {
            let try_res = with_thread_domain(|tctx| -> OlangResult<(Option<RuntimeValue>, bool)> {
                // SAFETY: `tctx.state` owns the thread's valid minor bump arena.
                if let Some(blk) = unsafe {
                    try_alloc_young(&mut tctx.state, wo, tag, fill_word, &mut tctx.minor_stats)?
                } {
                    return Ok((Some(blk), false));
                }
                let lim = tctx.state.young_limit.load(Ordering::Acquire);
                if lim == crate::domain::STW_INTERRUPT_LIMIT {
                    return Ok((None, true));
                }
                if tctx.memprof_trigger.young_trigger_addr != 0 {
                    let req_bytes = wo.words().saturating_add(1).saturating_mul(8);
                    tctx.memprof_trigger
                        .rearm_past_allocation(&tctx.state, req_bytes);
                    // SAFETY: Retrying bump allocation against updated `young_limit`.
                    let retry = unsafe {
                        try_alloc_young(&mut tctx.state, wo, tag, fill_word, &mut tctx.minor_stats)?
                    };
                    if retry.is_some() {
                        return Ok((retry, false));
                    }
                }
                Ok((None, false))
            });
            let (opt_blk, was_stw_interrupt) = try_res?;
            if let Some(young_blk) = opt_blk {
                memprof::maybe_sample_allocation(
                    young_blk,
                    wo.words(),
                    memprof::MemprofAllocGeneration::MinorNursery,
                    source,
                );
                return Ok(young_blk);
            }
            poll_current_domain_stw_if_attached();
            signals::poll_and_deliver_pending_signals();
            if !was_stw_interrupt {
                promote_current_domain_minor()?;
                with_thread_domain(|tctx| {
                    tctx.memprof_trigger.rearm_for_domain_state(&tctx.state);
                });
            }
        }
    }
    let dom_id = with_thread_domain(|tctx| tctx.state.domain_id_typed().0);
    let maj_blk = with_global_inner(|g| g.major_heap.alloc_shr(wo, tag, fill_word, None))?;
    emit_live_runtime_counter_if_active(
        dom_id,
        RuntimeCounter::RequestMajorAllocShrWords,
        wo.words(),
    );
    memprof::maybe_sample_allocation(
        maj_blk,
        wo.words(),
        memprof::MemprofAllocGeneration::SharedMajor,
        source,
    );
    Ok(maj_blk)
}

/// Internal heap allocation helper initializing scannable payload slots to `Val_unit`.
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
    alloc_block_with_fill(
        wosize,
        tag_byte,
        RuntimeValue::UNIT.raw(),
        target,
        memprof::MemprofAllocSource::Normal,
    )
}

/// Converts `usize` to `u64` without `as` casts or `Result`/`Option` debug stack temporaries.
///
/// # Arguments
/// * `v` - Input `usize`.
///
/// # Returns
/// Widened `u64`.
#[inline]
const fn usize_to_u64_fast(v: usize) -> u64 {
    #[cfg(target_pointer_width = "64")]
    {
        u64::from_ne_bytes(v.to_ne_bytes())
    }
    #[cfg(target_pointer_width = "32")]
    {
        let [b0, b1, b2, b3] = v.to_le_bytes();
        u64::from_le_bytes([b0, b1, b2, b3, 0, 0, 0, 0])
    }
}

/// Lock-free minor nursery bump leaf returning `0` on slow-path miss and raw payload bits on hit
/// (`< 64`-byte debug frame with zero `usize`/`Option`/`Result` temporaries on `2 KiB` fibers).
///
/// # Arguments
/// * `wosize` - Payload word count (`1..=256`).
/// * `tag_byte` - Raw header tag byte.
/// * `fill_word` - Initial 64-bit word written to payload slots.
///
/// # Returns
/// Non-zero raw block [`RuntimeValue`] bits on nursery hit, or `0` when slow-path allocation is needed.
#[inline(never)]
fn try_fast_young_bump_raw(wosize: usize, tag_byte: u8, fill_word: u64) -> u64 {
    if wosize > 256 {
        return 0;
    }
    let raw_tctx = tls_get_domain_ctx();
    if raw_tctx.is_null() {
        return 0;
    }
    // SAFETY: `raw_tctx` is uniquely owned by the calling OS thread.
    unsafe {
        let tctx = &mut *raw_tctx;
        if tctx.memprof_trigger.active_rate > 0.0 {
            return 0;
        }
        let wo_u64 = usize_to_u64_fast(wosize);
        let total_bytes_u64 = wo_u64.wrapping_add(1) << 3;
        let cur_u64 = tctx.state.young_ptr.raw();
        let new_u64 = cur_u64.saturating_sub(total_bytes_u64);
        if new_u64 < tctx.state.young_start.raw().max(1)
            || new_u64 < *tctx.state.young_limit.as_ptr()
        {
            return 0;
        }
        tctx.state.young_ptr = AbiPtr64::from_raw_u64(new_u64);
        #[cfg(target_pointer_width = "64")]
        let hdr_addr = usize::from_ne_bytes(new_u64.to_ne_bytes());
        #[cfg(target_pointer_width = "32")]
        let hdr_addr = usize::try_from(new_u64).unwrap_or(0);
        let hdr_ptr = ptr::with_exposed_provenance_mut::<u64>(hdr_addr);
        hdr_ptr.write((wo_u64 << 10) | u64::from(tag_byte));
        let mut idx = 1_usize;
        while idx <= wosize {
            hdr_ptr.add(idx).write(fill_word);
            idx = idx.wrapping_add(1);
        }
        tctx.minor_stats.minor_allocated_words = tctx
            .minor_stats
            .minor_allocated_words
            .saturating_add(wo_u64);
        new_u64.wrapping_add(8)
    }
}

/// Cold slow-path block allocator executed on `CamlDomainState::c_stack` (`64 KiB`).
///
/// # Arguments
/// * `wosize` - Non-zero payload word count.
/// * `tag` -Decoded [`BlockTag`].
/// * `fill_word` - Initial 64-bit payload fill word.
/// * `target` - [`AllocTarget::YoungPreferred`] or [`AllocTarget::MajorOnly`].
/// * `source` - [`memprof::MemprofAllocSource`] classification.
///
/// # Returns
/// Allocated [`RuntimeValue`].
#[cold]
#[inline(never)]
fn alloc_block_slow_on_c_stack(
    wosize: usize,
    tag: BlockTag,
    fill_word: u64,
    target: AllocTarget,
    source: memprof::MemprofAllocSource,
) -> RuntimeValue {
    fiber_engine::run_on_domain_c_stack(|| {
        let wo = or_raise_invalid_arg(Wosize::new(u64::try_from(wosize).unwrap_or(u64::MAX)));
        or_raise_invalid_arg(alloc_block_with_fill_slow(
            wo, tag, fill_word, target, source,
        ))
    })
}

/// Allocates a heap block with zero `OlangResult` stack temporaries on `2 KiB` (`Dynamic2KiB`) fiber frames,
/// attempting a lock-free minor bump in-place and routing slow-path GC / `Invalid_argument` raising onto `c_stack`.
///
/// # Arguments
/// * `wosize` - Payload word count (`0` returns canonical atom).
/// * `tag_byte` - Raw header tag byte.
/// * `fill_word` - Initial 64-bit word written to payload slots.
/// * `target` - [`AllocTarget::YoungPreferred`] or [`AllocTarget::MajorOnly`].
/// * `source` - [`memprof::MemprofAllocSource`] origin classification.
///
/// # Returns
/// Allocated [`RuntimeValue`].
pub(crate) fn alloc_block_with_fill_or_raise(
    wosize: usize,
    tag_byte: u8,
    fill_word: u64,
    target: AllocTarget,
    source: memprof::MemprofAllocSource,
) -> RuntimeValue {
    let tag = BlockTag::from_byte(tag_byte);
    if wosize == 0 {
        return RuntimeValue::atom(tag);
    }
    if target == AllocTarget::YoungPreferred {
        let raw_young = try_fast_young_bump_raw(wosize, tag_byte, fill_word);
        if raw_young != 0 {
            return RuntimeValue::from_raw(raw_young);
        }
    }
    alloc_block_slow_on_c_stack(wosize, tag, fill_word, target, source)
}

/// Allocates a block of `wosize` words with C `tag_t` (`<caml/alloc.h>`).
///
/// # Arguments
/// * `wosize` - Payload word count (`0` returns canonical atom).
/// * `tag` - C `tag_t` (`unsigned int`, valid range `0..=255`).
///
/// # Returns
/// Newly allocated `value`.
///
/// # Safety
/// Caller must ensure live `value` locals are rooted via `CAMLparam*` / `CAMLlocal*`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_alloc(wosize: CamlSize, tag: c_uint) -> CamlValue {
    let tag_byte = or_raise_invalid_arg(CAbiBlockTag::new(tag)).to_byte();
    let wo_usize = usize::try_from(wosize).unwrap_or(usize::MAX);
    to_c_val(alloc_block_with_fill_or_raise(
        wo_usize,
        tag_byte,
        RuntimeValue::UNIT.raw(),
        AllocTarget::YoungPreferred,
        memprof::MemprofAllocSource::Normal,
    ))
}

/// Allocates a small young block (`1 <= wosize <= Max_young_wosize`, `<caml/alloc.h>`).
///
/// # Arguments
/// * `wosize` - Payload word count (`1..=256`).
/// * `tag` - C `tag_t` (`unsigned int`, valid range `0..=255`).
///
/// # Returns
/// Newly allocated young `value`.
///
/// # Safety
/// Caller must initialize all `wosize` fields before the next GC safepoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_alloc_small(wosize: CamlSize, tag: c_uint) -> CamlValue {
    let tag_byte = or_raise_invalid_arg(CAbiBlockTag::new(tag)).to_byte();
    if wosize == 0 || wosize > MAX_YOUNG_WOSIZE {
        return fiber_engine::run_on_domain_c_stack(|| {
            raise_named_with_rust_str(
                "Invalid_argument",
                &format!("caml_alloc_small: wosize {wosize} outside 1..={MAX_YOUNG_WOSIZE}"),
            )
        });
    }
    let wo_usize = usize::try_from(wosize).unwrap_or(usize::MAX);
    to_c_val(alloc_block_with_fill_or_raise(
        wo_usize,
        tag_byte,
        RuntimeValue::UNIT.raw(),
        AllocTarget::YoungPreferred,
        memprof::MemprofAllocSource::Normal,
    ))
}

/// Allocates a block directly in the shared non-moving major heap (`<caml/alloc.h>`).
///
/// # Arguments
/// * `wosize` - Payload word count.
/// * `tag` - C `tag_t` (`unsigned int`, valid range `0..=255`).
///
/// # Returns
/// Newly allocated major-heap `value`.
///
/// # Safety
/// Safe when called from an attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_alloc_shr(wosize: CamlSize, tag: c_uint) -> CamlValue {
    let tag_byte = or_raise_invalid_arg(CAbiBlockTag::new(tag)).to_byte();
    let wo_usize = usize::try_from(wosize).unwrap_or(usize::MAX);
    to_c_val(alloc_block_with_fill_or_raise(
        wo_usize,
        tag_byte,
        RuntimeValue::UNIT.raw(),
        AllocTarget::MajorOnly,
        memprof::MemprofAllocSource::Normal,
    ))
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

/// Allocates an uninitialized/zero-padded `String_tag` block of `len_bytes` (`<caml/alloc.h>`),
/// routing `wosize <= MAX_YOUNG_WOSIZE` through lock-free minor-heap bump allocation.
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
    let rv = fiber_engine::run_on_domain_c_stack(|| {
        let len_usize = usize::try_from(len_bytes).unwrap_or(usize::MAX);
        let res = compute_string_layout(len_usize).and_then(|(wo, pad_byte)| {
            let wo_usize = usize::try_from(wo.words()).unwrap_or(usize::MAX);
            let blk = alloc_block_with_fill(
                wo_usize,
                BlockTag::String.to_byte(),
                0,
                AllocTarget::YoungPreferred,
                memprof::MemprofAllocSource::Normal,
            )?;
            let total_bytes = wo_usize.saturating_mul(8);
            let u8_ptr = blk.as_block_ptr()?.cast::<u8>();
            // SAFETY: `blk` was zero-filled with `total_bytes >= 8` bytes; writing trailing OCaml pad byte.
            unsafe { u8_ptr.add(total_bytes.saturating_sub(1)).write(pad_byte) };
            Ok(blk)
        });
        or_raise_invalid_arg(res)
    });
    to_c_val(rv)
}

/// Allocates an OCaml `string` initialized from `bytes[0..len_bytes]` (`<caml/alloc.h>`),
/// routing `wosize <= MAX_YOUNG_WOSIZE` through lock-free minor-heap bump allocation.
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
    let rv = fiber_engine::run_on_domain_c_stack(|| {
        let len_usize = usize::try_from(len_bytes).unwrap_or(usize::MAX);
        let res = if len_usize > 0 && bytes.is_null() {
            Err(OlangError::RuntimeFault {
                subsystem: "alloc",
                reason: String::from(
                    "caml_alloc_initialized_string: null source with len_bytes > 0",
                ),
            })
        } else {
            compute_string_layout(len_usize).and_then(|(wo, _)| {
                // Snapshot source bytes before allocation in case `bytes` aliases a movable OCaml string across minor GC!
                let owned_copy: Vec<u8> = if len_usize == 0 {
                    Vec::new()
                } else {
                    // SAFETY: `bytes` was checked non-null and has `len_usize` readable bytes.
                    unsafe { core::slice::from_raw_parts(bytes.cast::<u8>(), len_usize) }.to_vec()
                };
                let wo_usize = usize::try_from(wo.words()).unwrap_or(usize::MAX);
                let blk = alloc_block_with_fill(
                    wo_usize,
                    BlockTag::String.to_byte(),
                    0,
                    AllocTarget::YoungPreferred,
                    memprof::MemprofAllocSource::Normal,
                )?;
                // SAFETY: `blk` was allocated with `compute_string_layout(len_usize)` words and `BlockTag::String`.
                unsafe { blk.init_string_bytes(&owned_copy)? };
                Ok(blk)
            })
        };
        or_raise_invalid_arg(res)
    });
    to_c_val(rv)
}

/// Allocates an OCaml `string` copied from NUL-terminated `c_str` (`<caml/alloc.h>`),
/// routing `wosize <= MAX_YOUNG_WOSIZE` through lock-free minor-heap bump allocation.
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
    let (ptr, len_u64) = fiber_engine::run_on_domain_c_stack(|| {
        // SAFETY: `c_str` is `NULL` or NUL-terminated per contract.
        let bytes = unsafe { c_str_bytes(c_str) };
        (
            bytes.as_ptr().cast::<c_char>(),
            u64::try_from(bytes.len()).unwrap_or(0),
        )
    });
    // SAFETY: `(ptr, len_u64)` points to `c_str` bytes.
    unsafe { caml_alloc_initialized_string(len_u64, ptr) }
}

/// Boxes an IEEE-754 `double` into a `Double_tag` (`253`) block via lock-free minor-heap bump allocation (`<caml/alloc.h>`).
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
    to_c_val(alloc_block_with_fill_or_raise(
        1,
        BlockTag::Double.to_byte(),
        d.to_bits(),
        AllocTarget::YoungPreferred,
        memprof::MemprofAllocSource::Normal,
    ))
}

/// Boxes a signed `int32_t` into a 2-word `Custom_tag` (`"_i"`) block via lock-free minor-heap bump allocation (`<caml/alloc.h>`).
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
    let ops_word = u64::try_from((&raw const INT32_CUSTOM_OPS).addr()).unwrap_or(0);
    let blk = alloc_block_with_fill_or_raise(
        2,
        BlockTag::Custom.to_byte(),
        ops_word,
        AllocTarget::YoungPreferred,
        memprof::MemprofAllocSource::Custom,
    );
    let ptr = ptr::with_exposed_provenance_mut::<u64>(usize::try_from(blk.raw()).unwrap_or(0));
    // SAFETY: `blk` has 2 words; word 0 holds `&INT32_CUSTOM_OPS` and word 1 holds the `i32` payload.
    unsafe {
        ptr.add(1).write(0);
        ptr.add(1).cast::<i32>().write_unaligned(i);
    }
    to_c_val(blk)
}

/// Boxes a signed `int64_t` into a 2-word `Custom_tag` (`"_j"`) block via lock-free minor-heap bump allocation (`<caml/alloc.h>`).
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
    let ops_word = u64::try_from((&raw const INT64_CUSTOM_OPS).addr()).unwrap_or(0);
    let blk = alloc_block_with_fill_or_raise(
        2,
        BlockTag::Custom.to_byte(),
        ops_word,
        AllocTarget::YoungPreferred,
        memprof::MemprofAllocSource::Custom,
    );
    let ptr = ptr::with_exposed_provenance_mut::<u64>(usize::try_from(blk.raw()).unwrap_or(0));
    // SAFETY: `blk` has 2 words; word 0 holds `&INT64_CUSTOM_OPS` and word 1 holds the `i64` payload.
    unsafe { ptr.add(1).write(i.cast_unsigned()) };
    to_c_val(blk)
}

/// Boxes a signed `intnat` into a 2-word `Custom_tag` (`"_n"`) block via lock-free minor-heap bump allocation (`<caml/alloc.h>`).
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
    let ops_word = u64::try_from((&raw const NATIVEINT_CUSTOM_OPS).addr()).unwrap_or(0);
    let blk = alloc_block_with_fill_or_raise(
        2,
        BlockTag::Custom.to_byte(),
        ops_word,
        AllocTarget::YoungPreferred,
        memprof::MemprofAllocSource::Custom,
    );
    let ptr = ptr::with_exposed_provenance_mut::<u64>(usize::try_from(blk.raw()).unwrap_or(0));
    // SAFETY: `blk` has 2 words; word 0 holds `&NATIVEINT_CUSTOM_OPS` and word 1 holds `i`.
    unsafe { ptr.add(1).write(i.cast_unsigned()) };
    to_c_val(blk)
}

/// Allocates a flat `Double_array_tag` (`254`) float array of `len` elements (`<caml/alloc.h>`),
/// routing `len <= MAX_YOUNG_WOSIZE` through lock-free minor-heap bump allocation.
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
    let len_usize = usize::try_from(len).unwrap_or(usize::MAX);
    to_c_val(alloc_block_with_fill_or_raise(
        len_usize,
        BlockTag::DoubleArray.to_byte(),
        0,
        AllocTarget::YoungPreferred,
        memprof::MemprofAllocSource::Normal,
    ))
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
    let blk = alloc_block_with_fill_or_raise(
        1,
        0,
        from_c_val(v).raw(),
        AllocTarget::YoungPreferred,
        memprof::MemprofAllocSource::Normal,
    );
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
/// * `tag` - Registered `Object_tag` (`248`) exception constructor `value`.
///
/// # Safety
/// Must be called inside an active OCaml exception trap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_raise_constant(tag: CamlValue) -> ! {
    let slot = normalize_exn_slot(from_c_val(tag));
    let bucket = alloc_exn_packet_with_slot(slot, &[]);
    // SAFETY: Unwinding to active exception trap.
    unsafe { raise_raw_bucket_noreturn(bucket.raw()) }
}

/// Raises unary exception constructor `(tag, arg)` as a standard tag-`0` `[tag, arg]` block (`<caml/fail.h>`).
///
/// # Arguments
/// * `tag` - Registered `Object_tag` (`248`) exception constructor `value`.
/// * `arg` - Exception payload `value`.
///
/// # Safety
/// Must be called inside an active OCaml exception trap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_raise_with_arg(tag: CamlValue, arg: CamlValue) -> ! {
    let slot = normalize_exn_slot(from_c_val(tag));
    let bucket = alloc_exn_packet_with_slot(slot, &[from_c_val(arg).raw()]);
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
    let ds = ensure_thread_domain_ptr();
    // SAFETY: Delegating to compact-frame `olang_rt_apply2`.
    unsafe { runtime_ops::olang_rt_apply2(ds, closure, arg1, arg2) }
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
    let ds = ensure_thread_domain_ptr();
    // SAFETY: Delegating to compact-frame `olang_rt_apply3`.
    unsafe { runtime_ops::olang_rt_apply3(ds, closure, arg1, arg2, arg3) }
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

/// Initializes the `olang-rt` domain state, populates `Sys.argv` from `argv` (when non-null), and
/// invokes any registered `@__olang_linked_units_init` hook (`<caml/callback.h>`).
///
/// # Arguments
/// * `argv` - Optional NUL-pointer-terminated C argument vector (`NULL` preserves existing `Sys.argv`).
///
/// # Safety
/// Caller must pass `NULL` or a NUL-pointer-terminated array of NUL-terminated C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_startup(argv: *mut *mut c_char) {
    program_entry::olang_rt_enable_all_subsystems();
    // SAFETY: Caller upholds the `argv` NUL-terminated vector contract.
    unsafe { startup_with_argv_and_hooks(argv) };
}

/// Legacy alias for [`caml_startup`] (`<caml/callback.h>`).
///
/// # Arguments
/// * `argv` - Optional NUL-pointer-terminated C argument vector.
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
    let rv = fiber_engine::run_on_domain_c_stack(|| {
        or_raise_invalid_arg(alloc_custom_internal(ops, sz_usize, mem_usize))
    });
    to_c_val(rv)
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
    let rv = fiber_engine::run_on_domain_c_stack(|| {
        or_raise_invalid_arg(alloc_custom_internal(ops, sz_usize, mem_usize))
    });
    to_c_val(rv)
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
    with_global_inner(|guard| {
        guard.custom_ops.insert(id, ops.addr());
    });
}

/// Releases the current domain's mutator participation for blocking C calls (`<caml/threads.h>`).
///
/// # Safety
/// Caller must not dereference or allocate OCaml heap blocks until `caml_acquire_runtime_system`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_release_runtime_system() {
    invoke_domain_external_unlock_hook();
    let sp_anchor: u64 = 0;
    let sp = (&raw const sp_anchor).addr();
    if systhreads::try_systhread_release_domain(sp) {
        return;
    }
    let bounds =
        with_thread_domain(|tctx| tctx.hw_fibers.active_fiber_stack_bounds().unwrap_or((0, 0)));
    let (eff_sp, mc_opt) = crate::arch::capture_blocking_caller_paused_context(sp, bounds);
    let dom = with_thread_domain(|tctx| {
        let prev_blk_sp = tctx.blocking_paused_sp.swap(0, Ordering::AcqRel);
        crate::arch::remove_paused_context_for_sp(prev_blk_sp);
        if let Some(mc) = mc_opt {
            crate::arch::record_paused_context_for_sp(eff_sp, mc);
            tctx.blocking_paused_sp.store(eff_sp, Ordering::Release);
        }
        tctx.last_safepoint_sp.store(eff_sp, Ordering::Release);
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
    if systhreads::try_systhread_acquire_domain() {
        invoke_domain_external_lock_hook();
        signals::poll_and_deliver_pending_signals();
        return;
    }
    let ds = ensure_thread_domain_ptr();
    // SAFETY: `ds` is valid on the calling thread.
    let dom = unsafe { (*ds).domain_id_typed() };
    let _ = global_runtime().stw.leave_blocking_section(dom);
    with_thread_domain(|tctx| {
        let prev_blk_sp = tctx.blocking_paused_sp.swap(0, Ordering::AcqRel);
        crate::arch::remove_paused_context_for_sp(prev_blk_sp);
    });
    invoke_domain_external_lock_hook();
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
    let sp_anchor: u64 = 0;
    let caller_sp = (&raw const sp_anchor).addr();
    let actions = with_thread_domain(|tctx| {
        if tctx.state.young_ptr.raw() < tctx.state.young_end.raw() || !tctx.remembered.is_empty() {
            concurrency_and_gc::promote_domain_minor_auto(tctx, caller_sp)
        } else {
            Ok(Vec::new())
        }
    });
    let acts = actions.unwrap_or_default();
    if !acts.is_empty() {
        memprof::run_post_minor_memprof_actions(acts);
    }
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

/// `<caml/roots.h>` flag indicating only stack frames modified since the last scan need scanning (`2`).
pub const CAML_SCANNING_ONLY_RECENT_FRAMES: i32 = 2;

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
    #[cfg(windows)]
    {
        unsafe extern "C" {
            fn malloc(size: usize) -> *mut c_void;
        }
        // SAFETY: CRT `malloc` is thread-safe for any positive allocation size.
        unsafe { malloc(bytes.max(1)) }
    }
    #[cfg(not(any(unix, windows)))]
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
        #[cfg(windows)]
        {
            unsafe extern "C" {
                fn free(p: *mut c_void);
            }
            // SAFETY: Caller guarantees `block` came from CRT `malloc`/`realloc`.
            unsafe {
                free(block);
            }
        }
        #[cfg(not(any(unix, windows)))]
        core::sync::atomic::compiler_fence(Ordering::SeqCst);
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
    #[cfg(windows)]
    {
        unsafe extern "C" {
            fn realloc(p: *mut c_void, size: usize) -> *mut c_void;
        }
        // SAFETY: `block` is `NULL` or a live CRT `malloc` pointer.
        unsafe { realloc(block, bytes.max(1)) }
    }
    #[cfg(not(any(unix, windows)))]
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
