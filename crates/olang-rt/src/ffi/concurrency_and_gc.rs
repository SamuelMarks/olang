// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Multicore `Domain`/`DLS` primitives and generational/concurrent GC orchestration for `olang-rt`.
//!
//! Implements `Mutex`/`Condition`, `Lazy`/`Weak`/`Ephemeron`/`Gc`/`finalise`, `Array`/`Obj`/`Sys`,
//! and exact `%gc_frame` native stack root scanning.

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
#[cfg(any(not(target_family = "wasm"), olang_wasm_threads))]
use std::thread::JoinHandle;
use std::time::{SystemTime, UNIX_EPOCH};

use olang_error::OlangResult;
use olang_types::ocaml_abi::{BlockTag, GcHeaderWord, OcamlInt63, Wosize};

use crate::arch::ArchCatchOutcome;
use crate::domain::{AbiPtr64, CamlDomainState, CamlRootsBlock, DomainId};
use crate::frametable::{DerivedPointerFixup, StackMapArch, apply_post_promotion_fixups};
use crate::gc_major::{
    DomainMarkStack, DomainSweepCursor, EphemeronId, FinalizerCallbackId, GcHeapStatSnapshot,
    LazyEvalOutcome, LazyForceMode, MajorGcPhase, MajorHeap, MajorSliceMode, RunnableFinalizer,
    SatbBarrierMode, WeakArrayId, atomic_set_block_tag_preserving_color,
    build_lazy_cached_exn_words, claim_lazy_inline_atomic, poison_lazy_inline_undefined,
};
use crate::gc_minor::{
    FrametableRegistry, GlobalRootSet, MAX_YOUNG_WOSIZE, MinorPromotionSink, MinorRootBundle,
    YoungNurseryBounds, collect_c_local_roots, collect_minor_with_sink,
    evacuate_minor_roots_parallel_worker, is_young_in_nurseries,
};
#[cfg(not(target_family = "wasm"))]
use crate::gc_minor::{collect_minor_with_stackmaps, collect_minor_with_stackmaps_and_sink};
use crate::gc_slab::DomainMajorSlabCache;
use crate::marshal::alloc_boxed_nativeint;
use crate::ports::{
    DomainThreadingSupport, HostMemoryPort, SINGLE_THREADED_WASM_SPAWN_ERR,
    active_domain_threading_support, active_wasm_host_io_port,
};
use crate::value::{
    CONT_TAG_BYTE, DecodedHeader, FORCING_TAG_BYTE, FORWARD_TAG_BYTE, LAZY_TAG_BYTE, RuntimeValue,
};

#[cfg(not(target_family = "wasm"))]
use super::with_gc_roots_frametables_and_inner;
use super::{
    AllocTarget, CAML_SCANNING_ONLY_YOUNG_VALUES, GlobalFfiInner, StackFirstBuf,
    ThreadDomainContext, alloc_block_internal, caml_acquire_runtime_system,
    caml_release_runtime_system, catch_caml_exception, collect_scan_roots_hook_slots,
    ensure_thread_domain_ptr, fiber_engine::dispatch_effect_stdlib_prim, global_runtime,
    or_raise_invalid_arg, poll_current_domain_stw_if_attached, raise_named_with_rust_str,
    raise_raw_bucket_noreturn, register_named_value_rust, runtime_ops::olang_rt_apply1,
    with_all_thread_domains, with_gc_roots_and_frametables,
    with_gc_roots_frametables_and_inner_no_poll, with_global_inner, with_global_inner_no_poll,
    with_global_roots_write, with_thread_domain, write_block_words_unchecked,
};
#[cfg(any(not(target_family = "wasm"), olang_wasm_threads))]
use super::{allocate_fresh_domain_id, attach_thread_domain_with_id, detach_current_thread_domain};

/// Monotonic identifier generator for OS mutexes, condition variables, and spawned domains.
static NEXT_SYNC_HANDLE_ID: AtomicI64 = AtomicI64::new(1);

/// Monotonic token generator keying leak-free `Gc.finalise` / `Gc.finalise_last` callback roots.
static NEXT_FINALISER_TOKEN: AtomicU64 = AtomicU64::new(1);

/// Re-entrancy guard preventing recursive finaliser execution until completion or `Gc.finalise_release`.
static FINALISER_RUNNING_GUARD: AtomicBool = AtomicBool::new(false);

/// Global flag tracking `Sys.enable_runtime_warnings` / `Sys.runtime_warnings_enabled`.
static RUNTIME_WARNINGS_ENABLED: AtomicBool = AtomicBool::new(false);

/// Lock-free atomic cache backing $O(1)$ `Gc.quick_stat ()` without locking or scanning `MajorHeap`.
struct CachedGcQuickStat {
    /// Set `true` after the first heap snapshot populates this cache.
    initialized: AtomicBool,
    /// Cumulative `major_words` counter.
    major_allocated_words: AtomicU64,
    /// Completed `major_collections`.
    major_collections: AtomicU64,
    /// Mapped `heap_words`.
    heap_words: AtomicUsize,
    /// Mapped `heap_chunks`.
    heap_chunks: AtomicUsize,
    /// Live payload `live_words`.
    live_words: AtomicUsize,
    /// Live major `live_blocks`.
    live_blocks: AtomicUsize,
    /// Available `free_words`.
    free_words: AtomicUsize,
    /// Available `free_blocks`.
    free_blocks: AtomicUsize,
    /// Largest single free slot `largest_free`.
    largest_free: AtomicUsize,
    /// Slab tail padding `fragments`.
    fragments: AtomicUsize,
    /// Completed evacuating `compactions`.
    compactions: AtomicU64,
    /// High-water mark `top_heap_words`.
    top_heap_words: AtomicUsize,
    /// Calling fiber `stack_size`.
    stack_size: AtomicUsize,
    /// Explicit `forced_major_collections`.
    forced_major_collections: AtomicU64,
    /// OCaml 5.5 cumulative `live_stacks_words`.
    live_stacks_words: AtomicUsize,
}

impl CachedGcQuickStat {
    /// Atomically publishes `snap` and `(stack_size, live_stacks_words)` for lock-free `Gc.quick_stat`.
    ///
    /// # Arguments
    /// * `snap` - Exact [`GcHeapStatSnapshot`] computed from [`MajorHeap`].
    /// * `stack_size` - Active fiber stack words on the calling domain.
    /// * `live_stacks_words` - Total live fiber + continuation stack words across all domains.
    fn store_snapshot(
        &self,
        snap: GcHeapStatSnapshot,
        stack_size: usize,
        live_stacks_words: usize,
    ) {
        self.major_allocated_words
            .store(snap.major_allocated_words, Ordering::Relaxed);
        self.major_collections
            .store(snap.major_collections, Ordering::Relaxed);
        self.heap_words.store(snap.heap_words, Ordering::Relaxed);
        self.heap_chunks.store(snap.heap_chunks, Ordering::Relaxed);
        self.live_words.store(snap.live_words, Ordering::Relaxed);
        self.live_blocks.store(snap.live_blocks, Ordering::Relaxed);
        self.free_words.store(snap.free_words, Ordering::Relaxed);
        self.free_blocks.store(snap.free_blocks, Ordering::Relaxed);
        self.largest_free
            .store(snap.largest_free, Ordering::Relaxed);
        self.fragments.store(snap.fragments, Ordering::Relaxed);
        self.compactions.store(snap.compactions, Ordering::Relaxed);
        self.top_heap_words
            .store(snap.top_heap_words, Ordering::Relaxed);
        self.stack_size.store(stack_size, Ordering::Relaxed);
        self.forced_major_collections
            .store(snap.forced_major_collections, Ordering::Relaxed);
        self.live_stacks_words
            .store(live_stacks_words, Ordering::Relaxed);
        self.initialized.store(true, Ordering::Release);
    }

    /// Reads the cached [`GcHeapStatSnapshot`] plus `(stack_size, live_stacks_words)` in $O(1)$ without locking.
    ///
    /// # Returns
    /// Tuple `(snapshot, stack_size, live_stacks_words)`.
    fn load_snapshot(&self) -> (GcHeapStatSnapshot, usize, usize) {
        let snap = GcHeapStatSnapshot {
            heap_words: self.heap_words.load(Ordering::Relaxed),
            heap_chunks: self.heap_chunks.load(Ordering::Relaxed),
            live_words: self.live_words.load(Ordering::Relaxed),
            live_blocks: self.live_blocks.load(Ordering::Relaxed),
            free_words: self.free_words.load(Ordering::Relaxed),
            free_blocks: self.free_blocks.load(Ordering::Relaxed),
            largest_free: self.largest_free.load(Ordering::Relaxed),
            fragments: self.fragments.load(Ordering::Relaxed),
            compactions: self.compactions.load(Ordering::Relaxed),
            top_heap_words: self.top_heap_words.load(Ordering::Relaxed),
            major_collections: self.major_collections.load(Ordering::Relaxed),
            forced_major_collections: self.forced_major_collections.load(Ordering::Relaxed),
            major_allocated_words: self.major_allocated_words.load(Ordering::Relaxed),
        };
        (
            snap,
            self.stack_size.load(Ordering::Relaxed),
            self.live_stacks_words.load(Ordering::Relaxed),
        )
    }
}

/// Process-wide lock-free cache read by `caml_gc_quick_stat`.
static CACHED_QUICK_STAT: CachedGcQuickStat = CachedGcQuickStat {
    initialized: AtomicBool::new(false),
    major_allocated_words: AtomicU64::new(0),
    major_collections: AtomicU64::new(0),
    heap_words: AtomicUsize::new(0),
    heap_chunks: AtomicUsize::new(0),
    live_words: AtomicUsize::new(0),
    live_blocks: AtomicUsize::new(0),
    free_words: AtomicUsize::new(0),
    free_blocks: AtomicUsize::new(0),
    largest_free: AtomicUsize::new(0),
    fragments: AtomicUsize::new(0),
    compactions: AtomicU64::new(0),
    top_heap_words: AtomicUsize::new(0),
    stack_size: AtomicUsize::new(0),
    forced_major_collections: AtomicU64::new(0),
    live_stacks_words: AtomicUsize::new(0),
};

/// Monotonic counter assigning non-zero 64-bit owner tokens to threads acquiring [`ManagedMutex`].
static NEXT_MUTEX_OWNER_ID: AtomicU64 = AtomicU64::new(1);

thread_local! {
    /// Per-thread non-zero [`ManagedMutex`] owner token (`0` prior to first acquisition on this thread).
    static TLS_MUTEX_OWNER_ID: Cell<u64> = const { Cell::new(0) };
}

/// Returns the calling thread's unique non-zero 64-bit [`ManagedMutex`] owner token without invoking
/// `std::thread::current()` (which hangs on single-threaded `wasm32-wasip1` outside `std::rt::lang_start`).
///
/// # Returns
/// Non-zero 64-bit thread owner token.
fn current_mutex_owner_id() -> u64 {
    let cur = TLS_MUTEX_OWNER_ID.get();
    if cur != 0 {
        cur
    } else {
        let fresh = NEXT_MUTEX_OWNER_ID.fetch_add(1, Ordering::Relaxed);
        TLS_MUTEX_OWNER_ID.set(fresh);
        fresh
    }
}

/// Safe error-checking OS mutex (`PTHREAD_MUTEX_ERRORCHECK` semantics) backing `Mutex.t`.
struct ManagedMutex {
    /// Current lock holder (`None` when unlocked, `Some(owner_id)` when held by `owner_id`).
    owner: Mutex<Option<u64>>,
    /// Queue of threads waiting for `owner` to become `None`.
    ready_cv: Condvar,
}

impl ManagedMutex {
    /// Creates an unlocked [`ManagedMutex`].
    ///
    /// # Returns
    /// Fresh unlocked [`ManagedMutex`].
    const fn new() -> Self {
        Self {
            owner: Mutex::new(None),
            ready_cv: Condvar::new(),
        }
    }

    /// Acquires this mutex on the calling thread, raising `Sys_error` on recursive self-deadlock.
    fn lock_current(&self) {
        let me = current_mutex_owner_id();
        let mut guard = self
            .owner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if *guard == Some(me) {
            drop(guard);
            // SAFETY: Re-acquiring runtime mutator status before raising `Sys_error`.
            unsafe { caml_acquire_runtime_system() };
            raise_named_with_rust_str("Sys_error", "Mutex.lock: Resource deadlock avoided");
        }
        while guard.is_some() {
            guard = self
                .ready_cv
                .wait(guard)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        *guard = Some(me);
    }

    /// Attempts non-blocking acquisition on the calling thread.
    ///
    /// # Returns
    /// `true` if the lock was acquired, or `false` if already held.
    fn try_lock_current(&self) -> bool {
        let me = current_mutex_owner_id();
        let mut guard = self
            .owner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.is_none() {
            *guard = Some(me);
            true
        } else {
            false
        }
    }

    /// Releases this mutex, raising `Sys_error` if not currently held by the calling thread.
    fn unlock_current(&self) {
        let me = current_mutex_owner_id();
        let mut guard = self
            .owner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if *guard != Some(me) {
            drop(guard);
            raise_named_with_rust_str("Sys_error", "Mutex.unlock: Operation not permitted");
        }
        *guard = None;
        drop(guard);
        self.ready_cv.notify_one();
    }
}

/// Safe condition variable backing `Condition.t` (`caml_ml_condition_*`).
struct ManagedCondvar {
    /// Monotonic signal generation counter guarding wait/notify pairing.
    epoch: Mutex<u64>,
    /// Underlying OS condition variable.
    cv: Condvar,
}

/// Global registry of live `Mutex.t` handles.
///
/// # Returns
/// Static mutex-guarded handle map.
fn mutex_table() -> &'static Mutex<BTreeMap<i64, Arc<ManagedMutex>>> {
    static TABLE: OnceLock<Mutex<BTreeMap<i64, Arc<ManagedMutex>>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Global registry of live `Condition.t` handles.
///
/// # Returns
/// Static mutex-guarded handle map.
fn condvar_table() -> &'static Mutex<BTreeMap<i64, Arc<ManagedCondvar>>> {
    static TABLE: OnceLock<Mutex<BTreeMap<i64, Arc<ManagedCondvar>>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Global registry of unjoined `Domain.raw_domain` OS thread handles.
///
/// # Returns
/// Static mutex-guarded join-handle map.
#[cfg(any(not(target_family = "wasm"), olang_wasm_threads))]
fn spawned_domain_table() -> &'static Mutex<BTreeMap<i64, JoinHandle<()>>> {
    static TABLE: OnceLock<Mutex<BTreeMap<i64, JoinHandle<()>>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Walks `[young_ptr .. young_end)` header-by-header to build the exact set of allocated young
/// block `RuntimeValue` addresses on `tctx`.
///
/// # Arguments
/// * `tctx` - Thread-local [`ThreadDomainContext`] owning the minor arena.
///
/// # Returns
/// Exact set of live young block first-field addresses (`u64`).
#[cfg(not(target_family = "wasm"))]
fn build_exact_young_block_set(tctx: &ThreadDomainContext) -> BTreeSet<u64> {
    let mut set = BTreeSet::new();
    let mut cur = tctx.state.young_ptr.addr();
    let yend = tctx.state.young_end.addr();
    while cur.saturating_add(8) <= yend {
        let hdr_ptr = core::ptr::with_exposed_provenance::<u64>(cur);
        // SAFETY: `cur` lies within the mapped 8-byte-aligned `[young_ptr .. young_end)` region.
        let raw_hdr = unsafe { hdr_ptr.read() };
        let hdr = DecodedHeader::from_raw(raw_hdr);
        let step_bytes = usize::try_from(hdr.wosize_words.saturating_add(1))
            .unwrap_or(1)
            .saturating_mul(8);
        let val_addr = u64::try_from(cur.saturating_add(8)).unwrap_or(0);
        set.insert(val_addr);
        cur = cur.saturating_add(step_bytes);
    }
    set
}

/// Scans 8-byte-aligned native stack words in `ranges`, returning mutable slot pointers whose
/// contents satisfy `pred`.
///
/// # Arguments
/// * `ranges` - `(low_sp, high_top)` native stack address ranges to inspect.
/// * `pred` - Word predicate selecting candidate GC root slots.
///
/// # Returns
/// Mutable pointers to stack words matching `pred`.
#[cfg(not(target_family = "wasm"))]
fn scan_native_stack_ranges<F: Fn(u64) -> bool>(
    ranges: &[(usize, usize)],
    pred: F,
) -> Vec<*mut u64> {
    let mut out = Vec::new();
    let csr_words = StackMapArch::current_host().machine_context_gpr_csr_words();
    for &(low, high) in ranges {
        let mut aligned = (low.saturating_add(7)) & !7_usize;
        while aligned.saturating_add(8) <= high {
            let slot_ptr = core::ptr::with_exposed_provenance_mut::<u64>(aligned);
            // SAFETY: `[low .. high)` is an active or suspended fiber/thread stack on this thread.
            let word = unsafe { slot_ptr.read() };
            if pred(word) {
                out.push(slot_ptr);
            }
            aligned = aligned.saturating_add(8);
        }
        if let Some(mc_addr) = crate::arch::lookup_paused_context_mut_addr_by_sp(low) {
            for &(_, word_idx) in csr_words {
                let csr_ptr = core::ptr::with_exposed_provenance_mut::<u64>(
                    mc_addr.saturating_add(word_idx.saturating_mul(8)),
                );
                // SAFETY: `mc_addr` points to a live heap-pinned `MachineContext` registered for `low`.
                let word = unsafe { csr_ptr.read() };
                if pred(word) {
                    out.push(csr_ptr);
                }
            }
        }
    }
    out
}

/// Visits every slot pointer from a `CAMLparam` / `CAMLlocal` [`CamlRootsBlock`] chain via `on_slot`.
///
/// # Arguments
/// * `head` - Head pointer of the [`CamlRootsBlock`] linked list.
/// * `on_slot` - Callback receiving each `*mut u64` root slot pointer.
///
/// # Safety
/// Every node reachable from `head` must be a live [`CamlRootsBlock`] with valid `tables` pointers.
unsafe fn collect_caml_roots_chain_slots_with<F: FnMut(*mut u64)>(
    mut head: *mut CamlRootsBlock,
    mut on_slot: F,
) {
    while !head.is_null() {
        // SAFETY: `head` points to a valid `CAMLparam` frame on an active or suspended stack.
        let frame = unsafe { &*head };
        let tables = usize::try_from(frame.ntables.max(0)).unwrap_or(0).min(5);
        let items = usize::try_from(frame.nitems.max(0)).unwrap_or(0);
        for &tbl_abi in frame.tables.iter().take(tables) {
            let tbl = tbl_abi.as_mut_ptr();
            if !tbl.is_null() {
                for i in 0..items {
                    // SAFETY: Each registered table has `nitems` contiguous `u64` value slots.
                    on_slot(unsafe { tbl.add(i) });
                }
            }
        }
        head = frame.next.as_mut_ptr();
    }
}

/// Appends every slot pointer from a `CAMLparam` / `CAMLlocal` [`CamlRootsBlock`] chain to `out`.
///
/// # Arguments
/// * `head` - Head pointer of the [`CamlRootsBlock`] linked list.
/// * `out` - Destination root-slot pointer accumulator.
///
/// # Safety
/// Every node reachable from `head` must be a live [`CamlRootsBlock`] with valid `tables` pointers.
unsafe fn collect_caml_roots_chain_slots(head: *mut CamlRootsBlock, out: &mut Vec<*mut u64>) {
    // SAFETY: Caller upholds all `collect_caml_roots_chain_slots_with` invariants.
    unsafe { collect_caml_roots_chain_slots_with(head, |slot| out.push(slot)) };
}

/// Appends scannable field pointers of `MajorHeap` blocks that currently hold young values in
/// `young_set` (covering lock-free `Atomic.compare_and_set` / `Atomic.exchange` writes).
///
/// # Arguments
/// * `major_heap` - Shared [`MajorHeap`] inspected for major-to-young references.
/// * `young_set` - Exact set of young block addresses on the promoting domain.
/// * `out` - Destination root-slot pointer accumulator.
#[cfg(not(target_family = "wasm"))]
fn collect_major_to_young_atomic_slots(
    major_heap: &MajorHeap<HostMemoryPort>,
    young_set: &BTreeSet<u64>,
    out: &mut Vec<*mut u64>,
) {
    for addr in major_heap.live_block_addresses() {
        let base =
            core::ptr::with_exposed_provenance_mut::<u64>(usize::try_from(addr).unwrap_or(0));
        // SAFETY: `addr` is a registered live 8-byte-aligned block in `major_heap` with header at `base[-1]`.
        let hdr = DecodedHeader::from_raw(unsafe { base.sub(1).read() });
        if !hdr.is_scannable() {
            continue;
        }
        let n = usize::try_from(hdr.wosize_words).unwrap_or(0);
        let mut idx = usize::from(hdr.tag == BlockTag::Closure);
        while idx < n {
            // SAFETY: `idx < wosize_words` on live block at `base`.
            let fptr = unsafe { base.add(idx) };
            let word = unsafe { fptr.read() };
            if hdr.tag == BlockTag::Closure && DecodedHeader::from_raw(word).tag == BlockTag::Infix
            {
                idx = idx.saturating_add(2);
                continue;
            }
            if young_set.contains(&word) {
                out.push(fptr);
            }
            idx = idx.saturating_add(1);
        }
    }
}

/// Lock-free [`MinorPromotionSink`] allocating Cheney-promoted blocks directly from the calling
/// domain's thread-local [`DomainMajorSlabCache`] across all major GC phases (`BornBlack` during
/// concurrent Yuasa SATB marking) and pushing promoted major children onto [`DomainMarkStack`].
struct ConcurrentSlabPromotionSink {
    /// Promoting domain's concurrent mark stack receiving shaded major children when SATB is active.
    mark_stack: Arc<DomainMarkStack>,
    /// Active [`SatbBarrierMode`] observed at minor-GC start.
    barrier_mode: SatbBarrierMode,
}

impl ConcurrentSlabPromotionSink {
    /// Creates a [`ConcurrentSlabPromotionSink`] bound to `mark_stack` and the current SATB phase.
    ///
    /// # Arguments
    /// * `mark_stack` - Promoting domain's [`DomainMarkStack`].
    ///
    /// # Returns
    /// Configured [`ConcurrentSlabPromotionSink`].
    fn new(mark_stack: Arc<DomainMarkStack>) -> Self {
        let barrier_mode = if global_runtime().satb_marking_active.load(Ordering::Acquire) {
            SatbBarrierMode::ActiveSnapshotAtTheBeginning
        } else {
            SatbBarrierMode::Inactive
        };
        Self {
            mark_stack,
            barrier_mode,
        }
    }
}

impl MinorPromotionSink for ConcurrentSlabPromotionSink {
    fn alloc_promoted_block(
        &mut self,
        cache: &mut DomainMajorSlabCache,
        wosize: Wosize,
        tag: BlockTag,
    ) -> OlangResult<RuntimeValue> {
        // SAFETY: Claimed domain slabs (`claimed_flag == 1`) are disjoint from concurrent sweep cursors
        // and use atomic `SlabMarkBitmap` CAS + `BornBlack` coloring during `ActiveSnapshotAtTheBeginning`.
        if let Some(fast_val) =
            unsafe { cache.try_alloc_local_with_barrier(wosize, tag, 0, self.barrier_mode)? }
        {
            return Ok(fast_val);
        }
        with_global_inner_no_poll(|inner| {
            inner
                .major_heap
                .alloc_shr_with_domain_cache(cache, wosize, tag, 0)
        })
    }

    unsafe fn shade_if_marking(&mut self, child: RuntimeValue) -> OlangResult<()> {
        if self.barrier_mode == SatbBarrierMode::ActiveSnapshotAtTheBeginning && child.is_block() {
            self.mark_stack.push_local(child);
        }
        Ok(())
    }
}

/// Scans scannable `MajorHeap` blocks allocated directly via `alloc_shr` since the last GC for
/// unbarriered young fields residing in any nursery in `nurseries`.
///
/// # Arguments
/// * `nurseries` - Active domain [`YoungNurseryBounds`] intervals.
/// * `dirty_blocks` - Drained raw addresses from [`MajorHeap::take_dirty_direct_shr_blocks`].
/// * `out` - Stack-first destination root-slot pointer accumulator.
fn collect_dirty_direct_shr_young_slots_in_nurseries<const S: usize>(
    nurseries: &[YoungNurseryBounds],
    dirty_blocks: &[u64],
    out: &mut StackFirstBuf<*mut u64, S>,
) {
    for &addr in dirty_blocks {
        let base =
            core::ptr::with_exposed_provenance_mut::<u64>(usize::try_from(addr).unwrap_or(0));
        // SAFETY: `addr` is a live scannable block in `MajorHeap` with header at `base[-1]`.
        let hdr = DecodedHeader::from_raw(unsafe { base.sub(1).read() });
        let n = usize::try_from(hdr.wosize_words).unwrap_or(0);
        let mut idx = usize::from(hdr.tag == BlockTag::Closure);
        while idx < n {
            // SAFETY: `idx < wosize_words` on live block at `base`.
            let fptr = unsafe { base.add(idx) };
            let word = unsafe { fptr.read() };
            if hdr.tag == BlockTag::Closure && DecodedHeader::from_raw(word).tag == BlockTag::Infix
            {
                idx = idx.saturating_add(2);
                continue;
            }
            if is_young_in_nurseries(nurseries, RuntimeValue::from_raw(word)) {
                out.push(fptr);
            }
            idx = idx.saturating_add(1);
        }
    }
}

/// Reads the active hardware frame pointer register (`x29` on `aarch64`, `rbp` on `x86_64`, `0` on Wasm).
///
/// Reads the caller's active hardware frame pointer (`x29` on `aarch64`, `rbp` on `x86_64`).
///
/// # Returns
/// Current frame pointer address as `usize`.
#[cfg(all(
    not(target_family = "wasm"),
    not(any(
        windows,
        all(unix, not(target_vendor = "apple"), target_arch = "aarch64")
    ))
))]
#[inline]
fn current_frame_pointer() -> usize {
    let fp: usize;
    #[cfg(target_arch = "aarch64")]
    // SAFETY: Reading `x29` has no memory or stack side effects.
    unsafe {
        core::arch::asm!("mov {}, x29", out(reg) fp, options(nomem, nostack, preserves_flags));
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: Reading `rbp` has no memory or stack side effects.
    unsafe {
        core::arch::asm!("mov {}, rbp", out(reg) fp, options(nomem, nostack, preserves_flags));
    }
    fp
}

/// Narrows `ranges[0]` via the active frame-pointer chain on Darwin and `x86_64` ELF targets.
///
/// # Arguments
/// * `frametables` - Active [`FrametableRegistry`].
/// * `ranges` - Mutable `(low_sp, stack_top)` scan intervals.
///
/// # Safety
/// Caller must ensure `ranges[0]`, if present, spans a readable pinned stack segment.
#[cfg(all(
    not(target_family = "wasm"),
    not(any(
        windows,
        all(unix, not(target_vendor = "apple"), target_arch = "aarch64")
    ))
))]
unsafe fn maybe_narrow_active_range(
    frametables: &FrametableRegistry,
    ranges: &mut [(usize, usize)],
) {
    // SAFETY: Caller upholds pinned stack readability for `ranges[0]`.
    unsafe {
        frametables.narrow_active_range_via_fp(current_frame_pointer(), ranges);
    }
}

/// Leaves `ranges` intact on `.pdata` (Windows) and `.eh_frame` (Linux `aarch64`) virtual-unwind targets.
///
/// # Arguments
/// * `frametables` - Active [`FrametableRegistry`].
/// * `ranges` - Mutable `(low_sp, stack_top)` scan intervals.
///
/// # Safety
/// Safe no-op preserving caller signature parity across target OSes.
#[cfg(any(
    windows,
    all(unix, not(target_vendor = "apple"), target_arch = "aarch64")
))]
const unsafe fn maybe_narrow_active_range(
    frametables: &FrametableRegistry,
    ranges: &mut [(usize, usize)],
) {
    let _ = (frametables, ranges);
}

/// Drains dirty direct-`alloc_shr` block addresses and invalidates OO method caches when flagged.
///
/// # Returns
/// Drained scannable major-block addresses allocated since the previous minor collection.
fn take_dirty_shr_if_needed() -> Vec<u64> {
    let rt = global_runtime();
    let need_dirty = rt.has_dirty_direct_shr.load(Ordering::Acquire);
    let need_icache = rt.has_inline_method_caches.load(Ordering::Acquire);
    if need_dirty || need_icache {
        with_global_inner(|inner| {
            inner.invalidate_inline_method_caches();
            inner.major_heap.take_dirty_direct_shr_blocks()
        })
    } else {
        Vec::new()
    }
}

/// Promotes all live young blocks on `tctx`, dispatching to the lock-free stackmap or exact
/// shadow-stack + thread-local `BiBOP` slab fast path when `.llvm_stackmaps` or
/// `ExactShadowStackActive` is enabled, or falling back to conservative scanning in C FFI tests.
///
/// # Arguments
/// * `tctx` - Promoting domain's [`ThreadDomainContext`].
/// * `caller_sp` - Approximate native stack pointer of the mutator triggering minor GC.
///
/// Runs minor GC on `tctx` using exact `.llvm_stackmaps` or `ExactShadowStackActive` root buffers.
///
/// # Arguments
/// * `tctx` - Calling domain's [`ThreadDomainContext`].
/// * `caller_sp` - Active native stack pointer at the safepoint.
/// * `has_stackmaps` - Whether at least one `.llvm_stackmaps` section is registered.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on minor promotion failure.
fn promote_domain_minor_exact_or_stackmap(
    tctx: &mut ThreadDomainContext,
    caller_sp: usize,
    has_stackmaps: bool,
) -> OlangResult<()> {
    let dirty = take_dirty_shr_if_needed();
    with_gc_roots_and_frametables(|global_roots, frametables| {
        let mut ranges = StackFirstBuf::<(usize, usize), 4>::new((0, 0));
        let mut extra_slots = StackFirstBuf::<*mut u64, 32>::new(core::ptr::null_mut());
        let mut saved_chains = StackFirstBuf::<*mut CamlRootsBlock, 4>::new(core::ptr::null_mut());
        tctx.hw_fibers.collect_active_and_parent_gc_scan_into(
            caller_sp,
            &mut ranges,
            &mut extra_slots,
            &mut saved_chains,
        );
        tctx.hw_fibers.collect_all_continuations_minor_scan_into(
            &mut ranges,
            &mut extra_slots,
            &mut saved_chains,
        );
        super::systhreads::collect_suspended_systhread_scan_into(
            tctx,
            &mut ranges,
            &mut extra_slots,
            &mut saved_chains,
        );
        extra_slots.push(&raw mut *tctx.dls_state);
        extra_slots.push(&raw mut *tctx.caught_exn_slot);
        let mut hook_slots = Vec::new();
        collect_scan_roots_hook_slots(
            CAML_SCANNING_ONLY_YOUNG_VALUES,
            &raw mut *tctx.state,
            &mut hook_slots,
        );
        extra_slots.extend_slice(&hook_slots);
        for &chain in saved_chains.as_slice() {
            // SAFETY: `chain` was saved from a valid fiber's `CamlDomainState::local_roots`.
            unsafe {
                collect_caml_roots_chain_slots_with(chain, |slot| extra_slots.push(slot));
            };
        }
        if !dirty.is_empty() {
            let single = [YoungNurseryBounds::from_domain_state(&tctx.state)];
            collect_dirty_direct_shr_young_slots_in_nurseries(&single, &dirty, &mut extra_slots);
        }
        let mut bundle = MinorRootBundle {
            frametables,
            fiber_stacks: &[],
            globals: global_roots,
            remembered_set: &mut tctx.remembered,
            extra_root_slots: extra_slots.as_slice(),
        };
        let mut sink = ConcurrentSlabPromotionSink::new(Arc::clone(&tctx.mark_stack));
        #[cfg(target_family = "wasm")]
        {
            let _ = (has_stackmaps, &mut ranges);
            // SAFETY: WebAssembly always uses `WasmLinearShadowStack` (`local_roots` chains).
            unsafe {
                collect_minor_with_sink(
                    &mut tctx.state,
                    &mut sink,
                    &mut bundle,
                    &mut tctx.minor_stats,
                )
            }
        }
        #[cfg(not(target_family = "wasm"))]
        if has_stackmaps {
            // SAFETY: `ranges` spans the active pinned thread/fiber stack on this domain.
            unsafe {
                maybe_narrow_active_range(frametables, ranges.as_mut_slice());
            }
            // SAFETY: All root slots in `bundle` and stack intervals in `ranges` are valid.
            unsafe {
                collect_minor_with_stackmaps_and_sink(
                    &mut tctx.state,
                    &mut sink,
                    &mut bundle,
                    ranges.as_slice(),
                    StackMapArch::current_host(),
                    &mut tctx.minor_stats,
                )
            }
        } else {
            // SAFETY: Under `ExactShadowStackActive`, all live mutator roots are registered.
            unsafe {
                collect_minor_with_sink(
                    &mut tctx.state,
                    &mut sink,
                    &mut bundle,
                    &mut tctx.minor_stats,
                )
            }
        }
    })
}

/// Promotes the calling domain's minor heap automatically using `StackMap`, exact shadow stack, or conservative scan,
/// returning any post-minor `Gc.Memprof` actions to execute once `&mut ThreadDomainContext` is released.
///
/// # Arguments
/// * `tctx` - Calling domain's [`ThreadDomainContext`].
/// * `caller_sp` - Active native stack pointer at the safepoint.
///
/// # Returns
/// Vector of post-minor [`super::memprof::PendingMinorMemprofAction`]s to deliver outside `with_thread_domain`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if minor-to-major promotion fails.
pub(super) fn promote_domain_minor_auto(
    tctx: &mut ThreadDomainContext,
    caller_sp: usize,
) -> OlangResult<Vec<super::memprof::PendingMinorMemprofAction>> {
    tctx.last_safepoint_sp.store(caller_sp, Ordering::Release);
    if tctx.state.young_ptr == tctx.state.young_end {
        tctx.remembered.clear();
        tctx.minor_stats.minor_collections = tctx.minor_stats.minor_collections.saturating_add(1);
        return Ok(Vec::new());
    }
    let dom_id = tctx.state.domain_id_typed().0;
    let (has_stackmaps, exact_shadow) = with_gc_roots_and_frametables(|_, ft| {
        (ft.has_llvm_stackmaps(), ft.is_exact_shadow_stack_mode())
    });
    let res = if has_stackmaps || exact_shadow {
        promote_domain_minor_exact_or_stackmap(tctx, caller_sp, has_stackmaps)
    } else {
        #[cfg(target_family = "wasm")]
        {
            let _ = caller_sp;
            Ok(())
        }
        #[cfg(not(target_family = "wasm"))]
        with_gc_roots_frametables_and_inner(|roots, frametables, inner| {
            promote_domain_minor_with_sp(tctx, roots, frametables, inner, caller_sp)
        })
    };
    res?;
    let actions = super::memprof::collect_post_minor_memprof_actions(dom_id);
    tctx.memprof_trigger.rearm_for_domain_state(&tctx.state);
    Ok(actions)
}

/// Prepared per-domain root slots and stackmap derived-pointer fixups for parallel STW minor GC.
struct ParallelDomainMinorPlan {
    /// Disjoint `*mut u64` root and `DomainRefTable` slot pointers assigned to this domain worker.
    slots: Vec<*mut u64>,
    /// Post-promotion `.llvm_stackmaps` derived interior-pointer fixups for this domain's stacks.
    derived_fixups: Vec<DerivedPointerFixup>,
}

/// Wrapper sending `*mut u64` slot slices across scoped parallel STW minor-GC threads.
struct SendSlotVec(Vec<*mut u64>);

// SAFETY: All mutator domains are paused inside `StwCoordinator::run_stw_handshake` and `slots` are
// partitioned disjointly across workers before entering `std::thread::scope`.
unsafe impl Send for SendSlotVec {}

/// Shared read-only environment passed across per-domain minor root preparation at STW.
struct ParallelMinorScanEnv<'a> {
    /// Snapshot of all active [`YoungNurseryBounds`].
    nurseries: &'a [YoungNurseryBounds],
    /// Exact young block set populated only when running in conservative C/Rust test mode.
    all_young_conservative: &'a BTreeSet<u64>,
    /// Drained direct-`alloc_shr` scannable major block addresses.
    dirty_shr: &'a [u64],
    /// Shared [`GlobalRootSet`].
    global_roots: &'a GlobalRootSet,
    /// Shared [`FrametableRegistry`].
    frametables: &'a FrametableRegistry,
}

/// Collects root and `DomainRefTable` slots for `dom_ctx` during a coordinated multi-domain STW minor GC.
///
/// # Arguments
/// * `dom_ctx` - Paused or leader [`ThreadDomainContext`].
/// * `is_worker_zero` - Whether this worker also scans shared global minor roots, continuations, and `dirty_shr`.
/// * `sp` - Domain safepoint stack pointer.
/// * `env` - Shared [`ParallelMinorScanEnv`].
///
/// # Returns
/// [`ParallelDomainMinorPlan`] for `dom_ctx`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if a `CAMLparam` `local_roots` frame is corrupted.
fn prepare_single_domain_parallel_minor_plan(
    dom_ctx: &mut ThreadDomainContext,
    is_worker_zero: bool,
    sp: usize,
    env: &ParallelMinorScanEnv<'_>,
) -> OlangResult<ParallelDomainMinorPlan> {
    let mut ranges = StackFirstBuf::<(usize, usize), 4>::new((0, 0));
    let mut extra = StackFirstBuf::<*mut u64, 32>::new(core::ptr::null_mut());
    let mut chains = StackFirstBuf::<*mut CamlRootsBlock, 4>::new(core::ptr::null_mut());
    dom_ctx.hw_fibers.collect_active_and_parent_gc_scan_into(
        sp,
        &mut ranges,
        &mut extra,
        &mut chains,
    );
    if is_worker_zero {
        dom_ctx.hw_fibers.collect_all_continuations_minor_scan_into(
            &mut ranges,
            &mut extra,
            &mut chains,
        );
        super::systhreads::collect_suspended_systhread_scan_into(
            dom_ctx,
            &mut ranges,
            &mut extra,
            &mut chains,
        );
        if !env.dirty_shr.is_empty() {
            collect_dirty_direct_shr_young_slots_in_nurseries(
                env.nurseries,
                env.dirty_shr,
                &mut extra,
            );
        }
    }
    let mut raw_slots: Vec<*mut u64> =
        Vec::with_capacity(dom_ctx.remembered.len().saturating_add(32));
    // SAFETY: `local_roots` is a valid `CamlRootsBlock` chain on a paused/leader domain at STW.
    unsafe { collect_c_local_roots(dom_ctx.state.local_roots.as_mut_ptr(), &mut raw_slots)? };
    for &chain in chains.as_slice() {
        // SAFETY: `chain` was saved from a valid suspended fiber's `local_roots`.
        unsafe { collect_caml_roots_chain_slots(chain, &mut raw_slots) };
    }
    if is_worker_zero {
        env.global_roots.collect_minor_slots(&mut raw_slots);
    }
    dom_ctx.remembered.collect_slots(&mut raw_slots);
    raw_slots.extend_from_slice(extra.as_slice());
    raw_slots.push(&raw mut *dom_ctx.dls_state);
    raw_slots.push(&raw mut *dom_ctx.caught_exn_slot);
    raw_slots.push(&raw mut dom_ctx.state.dls_root);
    collect_scan_roots_hook_slots(
        CAML_SCANNING_ONLY_YOUNG_VALUES,
        &raw mut *dom_ctx.state,
        &mut raw_slots,
    );

    #[cfg(not(target_family = "wasm"))]
    let mut derived_fixups = Vec::new();
    #[cfg(target_family = "wasm")]
    let derived_fixups: Vec<DerivedPointerFixup> = Vec::new();
    #[cfg(target_family = "wasm")]
    let _ = (env.all_young_conservative, env.frametables, &mut ranges);
    #[cfg(not(target_family = "wasm"))]
    if env.frametables.has_llvm_stackmaps() {
        // SAFETY: `ranges` belong to paused/leader stacks at STW.
        unsafe {
            env.frametables.walk_native_stack_ranges(
                ranges.as_slice(),
                StackMapArch::current_host(),
                &mut raw_slots,
                &mut derived_fixups,
            );
        }
    } else if !env.frametables.is_exact_shadow_stack_mode() {
        let conservative = scan_native_stack_ranges(ranges.as_slice(), |w| {
            env.all_young_conservative.contains(&w)
        });
        raw_slots.extend(conservative);
    }
    if !derived_fixups.is_empty() {
        raw_slots.retain(|s| {
            let addr = s.expose_provenance();
            !derived_fixups
                .iter()
                .any(|f: &DerivedPointerFixup| f.derived_slot.expose_provenance() == addr)
        });
    }
    Ok(ParallelDomainMinorPlan {
        slots: raw_slots,
        derived_fixups,
    })
}

/// Runs parallel Cheney minor evacuation across all stopped `domains` inside an active STW handshake.
///
/// # Arguments
/// * `domains` - Mutable slice of all attached [`ThreadDomainContext`]s.
/// * `leader_dom` - [`DomainId`] initiating the minor GC.
/// * `caller_sp` - Native stack pointer of `leader_dom`.
/// * `global_roots` - Shared [`GlobalRootSet`].
/// * `frametables` - Shared [`FrametableRegistry`].
///
/// # Returns
/// Collected post-minor [`super::memprof::PendingMinorMemprofAction`]s across all domains.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on corrupted root metadata or major-heap OOM.
fn run_parallel_stw_minor_on_domains(
    domains: &mut [Box<ThreadDomainContext>],
    leader_dom: DomainId,
    caller_sp: usize,
    global_roots: &GlobalRootSet,
    frametables: &FrametableRegistry,
) -> OlangResult<Vec<super::memprof::PendingMinorMemprofAction>> {
    let nurseries: Vec<YoungNurseryBounds> = domains
        .iter()
        .map(|d| YoungNurseryBounds::from_domain_state(&d.state))
        .collect();
    if !nurseries.iter().any(|b| b.floor_addr < b.end_addr) {
        for dom in domains.iter_mut() {
            dom.remembered.clear();
            dom.minor_stats.minor_collections = dom.minor_stats.minor_collections.saturating_add(1);
            dom.memprof_trigger.rearm_for_domain_state(&dom.state);
        }
        global_roots.clear_dirty_generational();
        return Ok(Vec::new());
    }
    let dirty_shr = with_global_inner_no_poll(|inner| {
        inner.invalidate_inline_method_caches();
        inner.major_heap.take_dirty_direct_shr_blocks()
    });
    let conservative_mode =
        !frametables.has_llvm_stackmaps() && !frametables.is_exact_shadow_stack_mode();
    #[cfg(not(target_family = "wasm"))]
    let all_young_conservative = {
        let mut set = BTreeSet::new();
        if conservative_mode {
            for dom in domains.iter() {
                set.extend(build_exact_young_block_set(dom));
            }
        }
        set
    };
    #[cfg(target_family = "wasm")]
    let all_young_conservative = {
        let _ = conservative_mode;
        BTreeSet::new()
    };

    let env = ParallelMinorScanEnv {
        nurseries: &nurseries,
        all_young_conservative: &all_young_conservative,
        dirty_shr: &dirty_shr,
        global_roots,
        frametables,
    };
    let mut plans = Vec::with_capacity(domains.len());
    let mut seen_slot_addrs = BTreeSet::new();
    for (idx, dom_ctx) in domains.iter_mut().enumerate() {
        let dom_id = dom_ctx.state.domain_id_typed();
        let sp = if dom_id == leader_dom {
            caller_sp
        } else {
            global_runtime()
                .stw
                .paused_safepoint_sp(dom_id)
                .unwrap_or_else(|| dom_ctx.last_safepoint_sp.load(Ordering::Acquire))
        };
        let mut plan = prepare_single_domain_parallel_minor_plan(dom_ctx, idx == 0, sp, &env)?;
        #[cfg(not(target_family = "wasm"))]
        if idx == 0 && conservative_mode {
            with_global_inner_no_poll(|inner| {
                collect_major_to_young_atomic_slots(
                    &inner.major_heap,
                    &all_young_conservative,
                    &mut plan.slots,
                );
            });
        }
        plan.slots
            .retain(|ptr| seen_slot_addrs.insert(ptr.expose_provenance()));
        plans.push(plan);
    }

    execute_parallel_minor_workers(domains, &nurseries, plans)?;
    let mut memprof_actions = Vec::new();
    for dom in domains.iter_mut() {
        let did = dom.state.domain_id_typed().0;
        memprof_actions.extend(super::memprof::collect_post_minor_memprof_actions(did));
        dom.remembered.clear();
        dom.minor_stats.minor_allocated_words = dom.minor_stats.effective_minor_words(&dom.state);
        dom.minor_stats.accounted_arena_words = 0;
        dom.state.young_ptr = dom.state.young_end;
        dom.minor_stats.minor_collections = dom.minor_stats.minor_collections.saturating_add(1);
        dom.memprof_trigger.rearm_for_domain_state(&dom.state);
    }
    global_roots.clear_dirty_generational();
    Ok(memprof_actions)
}

/// Spawns parallel scoped OS worker threads evacuating each domain's disjoint `ParallelDomainMinorPlan`
/// into its own [`DomainMajorSlabCache`] and applies `.llvm_stackmaps` derived-pointer fixups.
///
/// # Arguments
/// * `domains` - Mutable slice of paused [`ThreadDomainContext`]s.
/// * `nurseries` - Slice of all active [`YoungNurseryBounds`].
/// * `plans` - Disjoint per-domain [`ParallelDomainMinorPlan`]s matching `domains`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if any parallel worker encounters a promotion fault.
fn execute_parallel_minor_workers(
    domains: &mut [Box<ThreadDomainContext>],
    nurseries: &[YoungNurseryBounds],
    plans: Vec<ParallelDomainMinorPlan>,
) -> OlangResult<()> {
    let mut fixup_lists: Vec<Vec<DerivedPointerFixup>> = Vec::with_capacity(plans.len());
    let mut slot_batches: Vec<SendSlotVec> = Vec::with_capacity(plans.len());
    for plan in plans {
        fixup_lists.push(plan.derived_fixups);
        slot_batches.push(SendSlotVec(plan.slots));
    }
    #[cfg(target_family = "wasm")]
    {
        for (dom, batch) in domains.iter_mut().zip(slot_batches) {
            let mut sink = ConcurrentSlabPromotionSink::new(Arc::clone(&dom.mark_stack));
            // SAFETY: Single-threaded Wasm STW evacuation over disjoint `batch.0` root slots.
            unsafe {
                evacuate_minor_roots_parallel_worker(
                    nurseries,
                    &mut dom.state.major_slab_cache,
                    &mut sink,
                    &batch.0,
                    &mut dom.minor_stats,
                )?;
            }
        }
    }
    #[cfg(not(target_family = "wasm"))]
    {
        let mut worker_results: Vec<OlangResult<()>> = (0..domains.len()).map(|_| Ok(())).collect();
        std::thread::scope(|scope| {
            for ((dom, batch), out_slot) in domains
                .iter_mut()
                .zip(slot_batches)
                .zip(worker_results.iter_mut())
            {
                let _ = scope.spawn(move || {
                    let send_batch = batch;
                    let mut sink = ConcurrentSlabPromotionSink::new(Arc::clone(&dom.mark_stack));
                    // SAFETY: All mutator domains are stopped at STW; `send_batch.0` is disjoint across
                    // workers and `evacuate_minor_roots_parallel_worker` synchronizes shared young blocks
                    // via 3-state `AtomicU64` forwarding-header CAS.
                    *out_slot = unsafe {
                        evacuate_minor_roots_parallel_worker(
                            nurseries,
                            &mut dom.state.major_slab_cache,
                            &mut sink,
                            &send_batch.0,
                            &mut dom.minor_stats,
                        )
                    };
                });
            }
        });
        for r in worker_results {
            r?;
        }
    }
    for fixups in &fixup_lists {
        if !fixups.is_empty() {
            // SAFETY: All base roots have finished promotion; updating derived interior stack slots.
            unsafe { apply_post_promotion_fixups(fixups) };
        }
    }
    Ok(())
}

/// Runs OCaml 5-style coordinated minor GC: single-domain fast path when `active_thread_domain_count() <= 1`,
/// or a coordinated parallel STW handshake evacuating all domains' nurseries and `DomainRefTable`s in parallel.
/// Executes the single-domain or STW-coordinated minor promotion step and dispatches any queued
/// `Gc.Memprof` tracker actions.
///
/// # Arguments
/// * `caller_sp` - Approximate native stack pointer of the mutator triggering minor GC.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if STW coordination or minor-to-major promotion fails.
fn run_minor_gc_coordinated_inner(caller_sp: usize) -> OlangResult<()> {
    let actions = if super::active_thread_domain_count() <= 1 {
        with_thread_domain(|tctx| promote_domain_minor_auto(tctx, caller_sp))?
    } else {
        let leader_dom = with_thread_domain(|tctx| {
            tctx.last_safepoint_sp.store(caller_sp, Ordering::Release);
            tctx.state.domain_id_typed()
        });
        let stw_out = global_runtime().stw.run_stw_handshake(leader_dom, |_live| {
            with_all_thread_domains(|domains| {
                with_gc_roots_and_frametables(|global_roots, frametables| {
                    run_parallel_stw_minor_on_domains(
                        domains,
                        leader_dom,
                        caller_sp,
                        global_roots,
                        frametables,
                    )
                })
            })
        });
        stw_out.and_then(core::convert::identity)?
    };
    if !actions.is_empty() {
        super::memprof::run_post_minor_memprof_actions(actions);
    }
    Ok(())
}

/// Coordinates a minor GC across active domains (fast direct promotion when `active_domains <= 1`,
/// or full STW barrier draining every active domain's nursery and [`crate::gc_minor::DomainRefTable`] in parallel).
///
/// # Arguments
/// * `caller_sp` - Approximate native stack pointer of the mutator triggering minor GC.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if STW coordination or minor-to-major promotion fails.
pub(super) fn run_minor_gc_coordinated(caller_sp: usize) -> OlangResult<()> {
    let ev_active = crate::runtime_events::is_runtime_events_active_fast();
    let (cur_dom, before_alloc, before_prom) = if ev_active {
        with_thread_domain(|tctx| {
            (
                tctx.state.domain_id_typed().0,
                tctx.minor_stats.effective_minor_words(&tctx.state),
                tctx.minor_stats.promoted_words,
            )
        })
    } else {
        (0, 0, 0)
    };
    if ev_active {
        super::emit_live_runtime_phase_if_active(
            cur_dom,
            crate::runtime_events::PhaseEdge::Begin,
            crate::runtime_events::RuntimePhase::Minor,
        );
    }
    let res = run_minor_gc_coordinated_inner(caller_sp);
    if ev_active {
        let (after_alloc, after_prom) = with_thread_domain(|tctx| {
            (
                tctx.minor_stats.effective_minor_words(&tctx.state),
                tctx.minor_stats.promoted_words,
            )
        });
        super::emit_live_runtime_counter_if_active(
            cur_dom,
            crate::runtime_events::RuntimeCounter::MinorAllocatedWords,
            after_alloc.saturating_sub(before_alloc),
        );
        super::emit_live_runtime_counter_if_active(
            cur_dom,
            crate::runtime_events::RuntimeCounter::MinorPromotedWords,
            after_prom.saturating_sub(before_prom),
        );
        super::emit_live_runtime_phase_if_active(
            cur_dom,
            crate::runtime_events::PhaseEdge::End,
            crate::runtime_events::RuntimePhase::Minor,
        );
    }
    res
}

/// Promotes all live young blocks on `tctx` (scanning `%gc_frame` native stack slots, suspended
/// fibers, `dls_state`, `local_roots`, `globals`, and `MajorHeap` fields) into `inner.major_heap`.
///
/// # Arguments
/// * `tctx` - Promoting domain's [`ThreadDomainContext`].
/// * `global_roots` - Shared read view of [`GlobalRootSet`].
/// * `frametables` - Shared read view of [`FrametableRegistry`].
/// * `inner` - Locked [`GlobalFfiInner`] state owning `MajorHeap`.
/// * `caller_sp` - Approximate native stack pointer of the mutator triggering minor GC.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if minor-to-major promotion fails.
#[cfg(not(target_family = "wasm"))]
pub(super) fn promote_domain_minor_with_sp(
    tctx: &mut ThreadDomainContext,
    global_roots: &GlobalRootSet,
    frametables: &FrametableRegistry,
    inner: &mut GlobalFfiInner,
    caller_sp: usize,
) -> OlangResult<()> {
    inner.invalidate_inline_method_caches();
    let young_set = build_exact_young_block_set(tctx);
    let (mut ranges, mut extra_slots, mut saved_chains) =
        tctx.hw_fibers.active_and_parent_gc_scan_data(caller_sp);
    let (cont_ranges, cont_slots, cont_chains) = tctx.hw_fibers.all_continuations_minor_scan_data();
    ranges.extend(cont_ranges);
    extra_slots.extend(cont_slots);
    saved_chains.extend(cont_chains);
    super::systhreads::collect_suspended_systhread_vec_into(
        tctx,
        &mut ranges,
        &mut extra_slots,
        &mut saved_chains,
    );

    extra_slots.push(&raw mut *tctx.dls_state);
    extra_slots.push(&raw mut *tctx.caught_exn_slot);
    collect_scan_roots_hook_slots(
        CAML_SCANNING_ONLY_YOUNG_VALUES,
        &raw mut *tctx.state,
        &mut extra_slots,
    );
    for chain in saved_chains {
        // SAFETY: `chain` was saved from a valid fiber's `CamlDomainState::local_roots`.
        unsafe { collect_caml_roots_chain_slots(chain, &mut extra_slots) };
    }
    let stack_slots = scan_native_stack_ranges(&ranges, |w| young_set.contains(&w));
    extra_slots.extend(stack_slots);
    collect_major_to_young_atomic_slots(&inner.major_heap, &young_set, &mut extra_slots);

    let mut bundle = MinorRootBundle {
        frametables,
        fiber_stacks: &[],
        globals: global_roots,
        remembered_set: &mut tctx.remembered,
        extra_root_slots: &extra_slots,
    };
    // SAFETY: All root slots in `bundle` and stack intervals in `ranges` address valid live 64-bit value locations.
    unsafe {
        collect_minor_with_stackmaps(
            &mut tctx.state,
            &mut inner.major_heap,
            &mut bundle,
            &ranges,
            StackMapArch::current_host(),
            &mut tctx.minor_stats,
        )
    }
}

/// Discovers all `Cont_tag` continuation IDs transitively reachable from `seed_slots` across `domains`.
///
/// Appends each newly reached continuation's suspended fiber stack and handler slots to `seed_slots`
/// until fixed-point convergence.
///
/// # Arguments
/// * `domains` - Slice of all attached [`ThreadDomainContext`]s.
/// * `major_heap` - Shared [`MajorHeap`].
/// * `frametables` - [`FrametableRegistry`] indexing `.llvm_stackmaps` return PCs.
/// * `seed_slots` - Root slot worklist extended with reachable continuation roots.
///
/// # Returns
/// Set of transitively reachable continuation IDs across all domains.
fn expand_reachable_continuations_all_domains(
    #[cfg(target_family = "wasm")] domains: &mut [Box<ThreadDomainContext>],
    #[cfg(not(target_family = "wasm"))] domains: &[Box<ThreadDomainContext>],
    major_heap: &MajorHeap<HostMemoryPort>,
    frametables: &FrametableRegistry,
    seed_slots: &mut Vec<*mut u64>,
) -> BTreeSet<i64> {
    #[cfg(target_family = "wasm")]
    {
        expand_reachable_continuations_with(major_heap, frametables, seed_slots, |cid| {
            domains
                .iter_mut()
                .find_map(|dom| dom.hw_fibers.continuation_gc_scan_data(cid))
        })
    }
    #[cfg(not(target_family = "wasm"))]
    {
        expand_reachable_continuations_with(major_heap, frametables, seed_slots, |cid| {
            domains
                .first()
                .and_then(|dom| dom.hw_fibers.continuation_gc_scan_data(cid))
        })
    }
}

/// Fixed-point graph expander collecting reachable `Cont_tag` continuations using `lookup_cont`.
///
/// # Arguments
/// * `major_heap` - Shared [`MajorHeap`].
/// * `frametables` - [`FrametableRegistry`] indexing `.llvm_stackmaps` return PCs.
/// * `seed_slots` - Root slot worklist extended with reachable continuation roots.
/// * `lookup_cont` - Closure resolving a continuation ID into its [`super::fiber_engine::ContinuationGcScan`].
///
/// # Returns
/// Set of transitively reachable continuation IDs.
fn expand_reachable_continuations_with<
    F: FnMut(i64) -> Option<super::fiber_engine::ContinuationGcScan>,
>(
    major_heap: &MajorHeap<HostMemoryPort>,
    frametables: &FrametableRegistry,
    seed_slots: &mut Vec<*mut u64>,
    mut lookup_cont: F,
) -> BTreeSet<i64> {
    let mut visited_blocks = BTreeSet::new();
    let mut reached_conts = BTreeSet::new();
    let mut cursor = 0_usize;
    let mut worklist = Vec::new();
    let arch = StackMapArch::current_host();

    loop {
        while let Some(&s_ptr) = seed_slots.get(cursor) {
            cursor = cursor.saturating_add(1);
            // SAFETY: `s_ptr` is a validated non-null root slot.
            let w = unsafe { s_ptr.read() };
            if major_heap.has_block_raw(w) && visited_blocks.insert(w) {
                worklist.push(w);
            }
        }
        let Some(blk_raw) = worklist.pop() else {
            break;
        };
        let base =
            core::ptr::with_exposed_provenance_mut::<u64>(usize::try_from(blk_raw).unwrap_or(0));
        // SAFETY: `blk_raw` is a live 8-byte-aligned block in `major_heap` with header at `base[-1]`.
        let hdr = DecodedHeader::from_raw(unsafe { base.sub(1).read() });
        if hdr.tag.to_byte() == CONT_TAG_BYTE {
            // SAFETY: Every `MajorHeap` block has `wosize_words >= 1`; `Cont_tag` slot 0 holds `cont_id`.
            let cid = RuntimeValue::from_raw(unsafe { base.read() })
                .to_int63()
                .map_or(-1, OcamlInt63::raw);
            if let Some((ranges, h_slots, l_chains)) = lookup_cont(cid) {
                let _ = reached_conts.insert(cid);
                seed_slots.extend(h_slots);
                for l_chain in l_chains {
                    // SAFETY: Every `l_chain` in `l_chains` is a non-null saved `CAMLparam` chain.
                    unsafe { collect_caml_roots_chain_slots(l_chain, seed_slots) };
                }
                #[cfg(target_family = "wasm")]
                let _ = (ranges, frametables, arch);
                #[cfg(not(target_family = "wasm"))]
                if !ranges.is_empty() {
                    if frametables.has_llvm_stackmaps() {
                        let mut unused_derived = Vec::new();
                        // SAFETY: `ranges` holds the pinned stack segments of unconsumed continuation `cid`.
                        unsafe {
                            frametables.walk_native_stack_ranges(
                                &ranges,
                                arch,
                                seed_slots,
                                &mut unused_derived,
                            );
                        }
                    } else if !frametables.is_exact_shadow_stack_mode() {
                        let s = scan_native_stack_ranges(&ranges, |w| major_heap.has_block_raw(w));
                        seed_slots.extend(s);
                    }
                }
            }
        }
        enqueue_block_children(base, hdr, major_heap, &mut visited_blocks, &mut worklist);
    }
    reached_conts
}

/// Pushes scannable child pointers of `base` onto `worklist` during continuation reachability BFS.
///
/// # Arguments
/// * `base` - Field-0 pointer of the inspected `MajorHeap` block.
/// * `hdr` - Decoded header of the block at `base`.
/// * `major_heap` - Shared [`MajorHeap`] membership oracle.
/// * `visited` - Visited block address set.
/// * `worklist` - Pending block address BFS queue.
fn enqueue_block_children(
    base: *const u64,
    hdr: DecodedHeader,
    major_heap: &MajorHeap<HostMemoryPort>,
    visited: &mut BTreeSet<u64>,
    worklist: &mut Vec<u64>,
) {
    if !hdr.is_scannable() {
        return;
    }
    let n = usize::try_from(hdr.wosize_words).unwrap_or(0);
    let mut i = usize::from(hdr.tag == BlockTag::Closure);
    while i < n {
        // SAFETY: `i < wosize_words` on live `MajorHeap` block at `base`.
        let child = unsafe { base.add(i).read() };
        if hdr.tag == BlockTag::Closure && DecodedHeader::from_raw(child).tag == BlockTag::Infix {
            i = i.saturating_add(2);
            continue;
        }
        if major_heap.has_block_raw(child) && visited.insert(child) {
            worklist.push(child);
        }
        i = i.saturating_add(1);
    }
}

/// Scans unpromoted young nursery blocks `[young_ptr, young_end)` on a paused peer domain,
/// pushing any payload `*mut u64` slots that reference `MajorHeap` blocks into `root_slots`.
///
/// # Arguments
/// * `state` - Paused peer domain's [`CamlDomainState`].
/// * `major_heap` - Shared [`MajorHeap`] membership oracle.
/// * `root_slots` - Destination root-slot buffer.
fn collect_peer_young_to_major_slots(
    state: &CamlDomainState,
    major_heap: &MajorHeap<HostMemoryPort>,
    root_slots: &mut Vec<*mut u64>,
) {
    let mut cur = state.young_ptr.addr();
    let end = state.young_end.addr();
    while cur.saturating_add(8) <= end {
        let hdr_ptr = core::ptr::with_exposed_provenance_mut::<u64>(cur);
        // SAFETY: `cur` walks aligned block headers inside `[young_ptr, young_end)` of a paused domain.
        let hdr = DecodedHeader::from_raw(unsafe { hdr_ptr.read() });
        let wo = usize::try_from(hdr.wosize_words).unwrap_or(0);
        let step_bytes = wo.saturating_add(1).saturating_mul(8);
        if hdr.is_scannable() {
            // SAFETY: `[hdr_ptr + 1 .. hdr_ptr + 1 + wo)` lies inside `[young_ptr, young_end)`.
            let base = unsafe { hdr_ptr.add(1) };
            let mut idx = usize::from(hdr.tag == BlockTag::Closure);
            while idx < wo {
                // SAFETY: `idx < wo` inside validated young block.
                let fptr = unsafe { base.add(idx) };
                // SAFETY: Reading aligned 64-bit payload slot.
                let word = unsafe { fptr.read() };
                if hdr.tag == BlockTag::Closure
                    && DecodedHeader::from_raw(word).tag == BlockTag::Infix
                {
                    idx = idx.saturating_add(2);
                    continue;
                }
                if major_heap.has_block_raw(word) {
                    root_slots.push(fptr);
                }
                idx = idx.saturating_add(1);
            }
        }
        cur = cur.saturating_add(step_bytes);
    }
}

/// Policy controlling whether domain-local claimed `BiBOP` slabs are retained for concurrent mutator
/// allocation or released back to [`MajorHeap`] during an STW barrier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DomainSlabReleasePolicy {
    /// Keep claimed slabs attached (`claimed_flag == 1`) so mutators allocate `BornBlack` lock-free.
    KeepClaimedForConcurrentMutators,
    /// Release all claimed slabs (`claimed_flag = 0`) for full STW sweep or evacuating compaction.
    ReleaseAllForCompactionOrFullStw,
}

/// Snapshot of roots, reachable continuations, and conservatively pinned slabs collected at STW.
struct AllDomainsMajorRootSnapshot {
    /// All live relocateable/traceable `*mut u64` root slots across domains, fibers, and globals.
    root_slots: Vec<*mut u64>,
    /// Continuation IDs transitively reachable from `root_slots`.
    live_continuations: BTreeSet<i64>,
    /// `32 KiB` slab bases conservatively pinned by raw C/Rust stack words when `.llvm_stackmaps` is inactive.
    pinned_slabs: BTreeSet<usize>,
}

/// Collects root slots across all live attached domains under an active STW barrier.
///
/// # Arguments
/// * `domains` - Mutable slice of all attached [`ThreadDomainContext`] boxes.
/// * `leader_dom` - [`DomainId`] of the domain driving the STW barrier.
/// * `caller_sp` - Native stack pointer of `leader_dom`.
/// * `slab_policy` - [`DomainSlabReleasePolicy`] governing claimed `DomainMajorSlabCache` slabs.
/// * `global_roots` - Shared [`GlobalRootSet`].
/// * `frametables` - Shared [`FrametableRegistry`].
/// * `inner` - Locked [`GlobalFfiInner`].
///
/// # Returns
/// [`AllDomainsMajorRootSnapshot`] capturing all root slots, live continuations, and conservative pins.
fn collect_all_domains_major_roots(
    domains: &mut [Box<ThreadDomainContext>],
    leader_dom: DomainId,
    caller_sp: usize,
    slab_policy: DomainSlabReleasePolicy,
    global_roots: &GlobalRootSet,
    frametables: &FrametableRegistry,
    inner: &mut GlobalFfiInner,
) -> AllDomainsMajorRootSnapshot {
    let mut root_slots = Vec::new();
    let mut pinned_slabs = BTreeSet::new();
    global_roots.collect_slots(&mut root_slots);
    for dom_ctx in domains.iter_mut() {
        match slab_policy {
            DomainSlabReleasePolicy::KeepClaimedForConcurrentMutators => {
                inner
                    .major_heap
                    .flush_domain_cache_stats(&mut dom_ctx.state.major_slab_cache);
            }
            DomainSlabReleasePolicy::ReleaseAllForCompactionOrFullStw => {
                inner
                    .major_heap
                    .release_domain_slabs(&mut dom_ctx.state.major_slab_cache);
            }
        }
        let dom_id = dom_ctx.state.domain_id_typed();
        let sp = if dom_id == leader_dom {
            caller_sp
        } else {
            global_runtime()
                .stw
                .paused_safepoint_sp(dom_id)
                .unwrap_or_else(|| dom_ctx.last_safepoint_sp.load(Ordering::Acquire))
        };
        let (mut ranges, slots, mut chains) = dom_ctx.hw_fibers.active_and_parent_gc_scan_data(sp);
        root_slots.extend(slots);
        super::systhreads::collect_suspended_systhread_vec_into(
            dom_ctx,
            &mut ranges,
            &mut root_slots,
            &mut chains,
        );
        root_slots.push(&raw mut *dom_ctx.dls_state);
        root_slots.push(&raw mut *dom_ctx.caught_exn_slot);
        root_slots.push(&raw mut dom_ctx.state.dls_root);
        collect_scan_roots_hook_slots(0, &raw mut *dom_ctx.state, &mut root_slots);
        chains.push(dom_ctx.state.local_roots.as_mut_ptr());
        for chain in chains {
            // SAFETY: Valid `CAMLparam` / `%gc_frame` root chains on stopped domain stacks.
            unsafe { collect_caml_roots_chain_slots(chain, &mut root_slots) };
        }
        #[cfg(target_family = "wasm")]
        let _ = (&mut ranges, &mut pinned_slabs);
        #[cfg(not(target_family = "wasm"))]
        if frametables.has_llvm_stackmaps() {
            let mut unused_derived = Vec::new();
            // SAFETY: `ranges` belong to stopped/leader domain stacks during STW.
            unsafe {
                if dom_id == leader_dom {
                    maybe_narrow_active_range(frametables, &mut ranges);
                }
                frametables.walk_native_stack_ranges(
                    &ranges,
                    StackMapArch::current_host(),
                    &mut root_slots,
                    &mut unused_derived,
                );
            }
        } else if !frametables.is_exact_shadow_stack_mode() {
            let stack_slots =
                scan_native_stack_ranges(&ranges, |w| inner.major_heap.has_block_raw(w));
            for &s_ptr in &stack_slots {
                // SAFETY: `s_ptr` was just read inside `scan_native_stack_ranges`.
                let word = unsafe { s_ptr.read() };
                if let Some(sb) = inner.major_heap.enclosing_slab_base(word) {
                    pinned_slabs.insert(sb);
                }
            }
            root_slots.extend(stack_slots);
        }
        collect_peer_young_to_major_slots(&dom_ctx.state, &inner.major_heap, &mut root_slots);
    }
    let live_continuations = expand_reachable_continuations_all_domains(
        domains,
        &inner.major_heap,
        frametables,
        &mut root_slots,
    );
    AllDomainsMajorRootSnapshot {
        root_slots,
        live_continuations,
        pinned_slabs,
    }
}

/// Drains and executes queued `RunnableFinalizer`s under [`FINALISER_RUNNING_GUARD`], unregistering
/// and freeing each completed finaliser's `Box<u64>` root slot and isolating per-callback exceptions.
pub(super) fn drain_and_run_finalisers() {
    if FINALISER_RUNNING_GUARD
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return;
    }
    let ds = ensure_thread_domain_ptr();
    loop {
        let next_opt = with_global_inner(|inner| {
            let fin = inner.major_heap.pop_runnable_finalizer()?;
            let tok = match fin {
                RunnableFinalizer::FirstPass { callback, .. }
                | RunnableFinalizer::LastPass { callback } => callback.0,
            };
            let slot_box = inner.finaliser_roots.remove(&tok);
            Some((fin, slot_box))
        });
        let Some((fin, slot_opt)) = next_opt else {
            break;
        };
        let _ = slot_opt.map(|mut boxed| {
            let cb_raw = *boxed;
            let ptr = &raw mut *boxed;
            with_global_roots_write(|roots| {
                roots.remove_global(ptr);
            });
            drop(boxed);
            let arg_raw = match fin {
                RunnableFinalizer::FirstPass { target, .. } => target.raw(),
                RunnableFinalizer::LastPass { .. } => RuntimeValue::UNIT.raw(),
            };
            catch_caml_exception(|| {
                // SAFETY: `cb_raw` and `arg_raw` are valid live `MajorHeap` values; exceptions are isolated per finaliser.
                let r = unsafe { olang_rt_apply1(ds, cb_raw.cast_signed(), arg_raw.cast_signed()) };
                RuntimeValue::from_raw(r.cast_unsigned())
            })
        });
    }
    FINALISER_RUNNING_GUARD.store(false, Ordering::Release);
}

/// Refreshes [`CACHED_QUICK_STAT`] from an already-locked [`MajorHeap`] and domain stack snapshot.
///
/// # Arguments
/// * `domains` - Slice of attached [`ThreadDomainContext`]s.
/// * `leader_dom` - Calling [`DomainId`].
/// * `caller_sp` - Calling domain stack pointer.
/// * `major_heap` - Mutable [`MajorHeap`] whose slab statistics are snapshotted.
fn refresh_quick_stat_locked(
    domains: &[Box<ThreadDomainContext>],
    leader_dom: DomainId,
    caller_sp: usize,
    major_heap: &mut MajorHeap<HostMemoryPort>,
) {
    let mut caller_stack_words = 0_usize;
    let mut all_stacks_words = 0_usize;
    for (idx, dom) in domains.iter().enumerate() {
        let dom_id = dom.state.domain_id_typed();
        let sp = if dom_id == leader_dom {
            caller_sp
        } else {
            global_runtime()
                .stw
                .paused_safepoint_sp(dom_id)
                .unwrap_or_else(|| dom.last_safepoint_sp.load(Ordering::Acquire))
        };
        let (active_w, dom_w) = dom.hw_fibers.domain_active_stack_words(sp);
        if dom.state.domain_id_typed() == leader_dom {
            caller_stack_words = active_w;
        }
        all_stacks_words = all_stacks_words.saturating_add(dom_w);
        #[cfg(target_family = "wasm")]
        {
            let _ = idx;
            all_stacks_words =
                all_stacks_words.saturating_add(dom.hw_fibers.suspended_continuation_stack_words());
        }
        #[cfg(not(target_family = "wasm"))]
        if idx == 0 {
            all_stacks_words =
                all_stacks_words.saturating_add(dom.hw_fibers.suspended_continuation_stack_words());
        }
    }
    let snap = major_heap.compute_heap_stat_snapshot();
    CACHED_QUICK_STAT.store_snapshot(snap, caller_stack_words, all_stacks_words);
}

/// Executes Stage 1 (Brief Mark-Init STW) when `MajorHeap` is `Idle`: snapshots all domain roots,
/// flips the mark epoch + SATB barrier flag, and partitions initial gray roots across `DomainMarkStack`s.
///
/// # Arguments
/// * `leader_dom` - [`DomainId`] initiating the major cycle.
/// * `caller_sp` - Native stack pointer of `leader_dom`.
fn run_major_mark_init_stw(leader_dom: DomainId, caller_sp: usize) {
    or_raise_invalid_arg(run_minor_gc_coordinated(caller_sp));
    let stw_res = global_runtime().stw.run_stw_handshake(leader_dom, |_live| {
        with_all_thread_domains(|domains| {
            with_gc_roots_frametables_and_inner_no_poll(|global_roots, frametables, inner| {
                inner.invalidate_inline_method_caches();
                let snap = collect_all_domains_major_roots(
                    domains,
                    leader_dom,
                    caller_sp,
                    DomainSlabReleasePolicy::KeepClaimedForConcurrentMutators,
                    global_roots,
                    frametables,
                    inner,
                );
                // SAFETY: `snap.root_slots` contains validated `*mut u64` slots at Mark-Init STW.
                let _cycle = or_raise_invalid_arg(unsafe {
                    inner.major_heap.start_marking_cycle(&snap.root_slots)
                });
                let stacks: Vec<&DomainMarkStack> =
                    domains.iter().map(|d| d.mark_stack.as_ref()).collect();
                inner
                    .major_heap
                    .distribute_initial_gray_across_domains(&stacks);
            });
        });
    });
    or_raise_invalid_arg(stw_res);
}

/// Executes Stage 2 (Concurrent Mutator-Paced Marking Slice) **without stopping peer domains**,
/// blackening up to `budget` gray blocks using local LIFO pop and peer FIFO work stealing.
///
/// # Arguments
/// * `budget` - Maximum gray blocks to blacken in this slice.
///
/// # Returns
/// Pair `(marked_blocks, all_mark_stacks_empty)`.
fn run_concurrent_marking_slice_no_stw(budget: usize) -> (usize, bool) {
    let local_stack = with_thread_domain(|tctx| Arc::clone(&tctx.mark_stack));
    let peer_stacks: Vec<Arc<DomainMarkStack>> = with_all_thread_domains(|domains| {
        domains.iter().map(|d| Arc::clone(&d.mark_stack)).collect()
    });
    with_global_inner(|inner| {
        if inner.major_heap.phase() != MajorGcPhase::Marking {
            return (0, false);
        }
        let peer_refs: Vec<&DomainMarkStack> = peer_stacks.iter().map(Arc::as_ref).collect();
        // SAFETY: `local_stack` and `peer_refs` hold live major block values shaded via atomic bitmap CAS.
        let marked = or_raise_invalid_arg(unsafe {
            inner
                .major_heap
                .advance_concurrent_domain_marking(&local_stack, &peer_refs, budget)
        });
        let all_empty =
            inner.major_heap.central_gray_is_empty() && peer_refs.iter().all(|s| s.is_empty());
        (marked, all_empty)
    })
}

/// Drains all per-domain [`DomainMarkStack`] entries into central `inner.major_heap` at STW while `Marking` is active.
///
/// # Arguments
/// * `domains` - Slice of all paused [`ThreadDomainContext`]s.
/// * `inner` - Locked [`GlobalFfiInner`].
fn drain_all_domain_mark_stacks_at_stw(
    domains: &[Box<ThreadDomainContext>],
    inner: &mut GlobalFfiInner,
) {
    if inner.major_heap.phase() == MajorGcPhase::Marking {
        for dom in domains {
            for satb_val in dom.mark_stack.drain_all() {
                // SAFETY: `satb_val` is either an already-`Gray` work item or a `White` Yuasa SATB capture.
                or_raise_invalid_arg(unsafe {
                    inner.major_heap.reenqueue_domain_mark_entry(satb_val)
                });
            }
        }
    }
}

/// Executes Stage 3 (Brief Mark-Termination & $O(E)$ Ephemeron Fixpoint STW): drains final SATB
/// stacks + mutator roots, resolves chained ephemerons in $O(E)$, sweeps unreachable continuations
/// across **all** domains, and partitions slabs across per-domain [`DomainSweepCursor`]s.
///
/// # Arguments
/// * `leader_dom` - [`DomainId`] driving mark termination.
/// * `caller_sp` - Native stack pointer of `leader_dom`.
fn run_major_mark_termination_stw(leader_dom: DomainId, caller_sp: usize) {
    let stw_res = global_runtime().stw.run_stw_handshake(leader_dom, |_live| {
        with_all_thread_domains(|domains| {
            with_gc_roots_frametables_and_inner_no_poll(|global_roots, frametables, inner| {
                drain_all_domain_mark_stacks_at_stw(domains, inner);
                let snap = collect_all_domains_major_roots(
                    domains,
                    leader_dom,
                    caller_sp,
                    DomainSlabReleasePolicy::ReleaseAllForCompactionOrFullStw,
                    global_roots,
                    frametables,
                    inner,
                );
                for &slot_ptr in &snap.root_slots {
                    // SAFETY: `slot_ptr` is a validated mutator/global/continuation root slot at STW.
                    or_raise_invalid_arg(unsafe {
                        inner.major_heap.trace_and_shortcut_slot(slot_ptr)
                    });
                }
                // SAFETY: Draining final gray stack and converging $O(E)$ ephemerons + finalisers at STW.
                let _ =
                    or_raise_invalid_arg(unsafe { inner.major_heap.advance_marking(usize::MAX) });
                let _ = or_raise_invalid_arg(unsafe {
                    inner.major_heap.finish_marking_into_sweeping()
                });
                for dom in domains.iter_mut() {
                    dom.hw_fibers
                        .sweep_unreachable_continuations(&snap.live_continuations);
                }
                let mut cursors: Vec<&mut DomainSweepCursor> =
                    domains.iter_mut().map(|d| &mut d.sweep_cursor).collect();
                inner
                    .major_heap
                    .partition_sweep_slabs_across_domains(&mut cursors);
            });
        });
    });
    or_raise_invalid_arg(stw_res);
}

/// Executes Stage 4 (Concurrent Per-Domain `BiBOP` Bitmap Sweeping) **without stopping peer domains**,
/// sweeping the calling domain's [`DomainSweepCursor`] and stealing untouched slabs from slower peers.
///
/// # Arguments
/// * `leader_dom` - Calling [`DomainId`].
/// * `caller_sp` - Calling domain stack pointer.
/// * `budget` - Maximum occupied slots/arenas to sweep in this slice.
///
/// # Returns
/// Pair `(swept_blocks, cycle_completed_to_idle)`.
fn run_concurrent_sweeping_slice_no_stw(
    leader_dom: DomainId,
    caller_sp: usize,
    budget: usize,
) -> (usize, bool) {
    let mut swept_total = 0_usize;
    let mut my_cursor = with_thread_domain(|tctx| core::mem::take(&mut tctx.sweep_cursor));
    while swept_total < budget {
        if my_cursor.is_finished() {
            let stole = with_all_thread_domains(|domains| {
                for dom in domains.iter_mut() {
                    let n = my_cursor.steal_untouched_from(&mut dom.sweep_cursor);
                    if n > 0 {
                        return true;
                    }
                }
                false
            });
            let has_central =
                with_global_inner(|inner| !inner.major_heap.central_sweep_is_finished());
            if !stole && !has_central {
                break;
            }
        }
        let rem = budget.saturating_sub(swept_total);
        let step = with_global_inner(|inner| {
            // SAFETY: Reserved sweep slabs (`claimed_flag == 1`) have zero concurrent mutator allocations.
            or_raise_invalid_arg(unsafe {
                inner.major_heap.advance_sweep_cursor(&mut my_cursor, rem)
            })
        });
        swept_total = swept_total.saturating_add(step);
        if step == 0 {
            break;
        }
    }
    with_thread_domain(|tctx| {
        tctx.sweep_cursor = my_cursor;
    });
    poll_current_domain_stw_if_attached();
    let completed = with_all_thread_domains(|domains| {
        let all_dom_done = domains.iter().all(|d| d.sweep_cursor.is_finished());
        if !all_dom_done {
            return false;
        }
        with_global_inner_no_poll(|inner| {
            let done = inner.major_heap.central_sweep_is_finished();
            if done {
                inner.major_heap.complete_sweeping_cycle();
                refresh_quick_stat_locked(domains, leader_dom, caller_sp, &mut inner.major_heap);
            }
            done
        })
    });
    (swept_total, completed)
}

/// Computes the exact remaining work budget estimate across central and per-domain mark/sweep queues.
///
/// # Returns
/// Remaining work units (`0` when `MajorHeap::phase() == MajorGcPhase::Idle`).
fn current_remaining_major_work_estimate() -> usize {
    let (extra_gray, extra_sweep) = with_all_thread_domains(|domains| {
        let g: usize = domains.iter().map(|d| d.mark_stack.len()).sum();
        let s: usize = domains
            .iter()
            .map(|d| d.sweep_cursor.remaining_slabs())
            .sum();
        (g, s)
    });
    with_global_inner(|inner| {
        inner
            .major_heap
            .remaining_work_estimate(extra_gray, extra_sweep)
    })
}

/// Executes the root-mark, concurrent-mark, mark-termination, and concurrent-sweep sub-phases of
/// [`run_major_slice_concurrent`] while emitting `Runtime_events` phase spans.
///
/// # Arguments
/// * `leader_dom` - [`DomainId`] driving the slice.
/// * `caller_sp` - Approximate caller stack pointer.
/// * `cur_phase` - Observed [`MajorGcPhase`] at slice entry.
/// * `mode` - Requested [`MajorSliceMode`].
/// * `budget` - Non-zero slice work budget.
///
/// # Returns
/// `true` iff this slice completed a sweeping cycle back to [`MajorGcPhase::Idle`].
fn execute_major_slice_phases(
    leader_dom: DomainId,
    caller_sp: usize,
    cur_phase: MajorGcPhase,
    mode: MajorSliceMode,
    budget: usize,
) -> bool {
    let dom_idx = leader_dom.0;
    if cur_phase == MajorGcPhase::Idle {
        super::emit_live_runtime_phase_if_active(
            dom_idx,
            crate::runtime_events::PhaseEdge::Begin,
            crate::runtime_events::RuntimePhase::MajorMarkRoots,
        );
        run_major_mark_init_stw(leader_dom, caller_sp);
        super::emit_live_runtime_phase_if_active(
            dom_idx,
            crate::runtime_events::PhaseEdge::End,
            crate::runtime_events::RuntimePhase::MajorMarkRoots,
        );
    }
    let mut used = 0_usize;
    if !matches!(mode, MajorSliceMode::SweepOnly { .. }) {
        let mark_phase = if matches!(mode, MajorSliceMode::Idle { .. }) {
            crate::runtime_events::RuntimePhase::MajorMarkOpportunistic
        } else {
            crate::runtime_events::RuntimePhase::MajorMark
        };
        super::emit_live_runtime_phase_if_active(
            dom_idx,
            crate::runtime_events::PhaseEdge::Begin,
            mark_phase,
        );
        let (marked, all_empty) = run_concurrent_marking_slice_no_stw(budget);
        super::emit_live_runtime_phase_if_active(
            dom_idx,
            crate::runtime_events::PhaseEdge::End,
            mark_phase,
        );
        used = used.saturating_add(marked);
        if all_empty {
            super::emit_live_runtime_phase_if_active(
                dom_idx,
                crate::runtime_events::PhaseEdge::Begin,
                crate::runtime_events::RuntimePhase::MajorFinishMarking,
            );
            run_major_mark_termination_stw(leader_dom, caller_sp);
            super::emit_live_runtime_phase_if_active(
                dom_idx,
                crate::runtime_events::PhaseEdge::End,
                crate::runtime_events::RuntimePhase::MajorFinishMarking,
            );
        }
    }
    if used < budget {
        super::emit_live_runtime_phase_if_active(
            dom_idx,
            crate::runtime_events::PhaseEdge::Begin,
            crate::runtime_events::RuntimePhase::MajorSweep,
        );
        let (_, done_now) = run_concurrent_sweeping_slice_no_stw(
            leader_dom,
            caller_sp,
            budget.saturating_sub(used),
        );
        super::emit_live_runtime_phase_if_active(
            dom_idx,
            crate::runtime_events::PhaseEdge::End,
            crate::runtime_events::RuntimePhase::MajorSweep,
        );
        done_now
    } else {
        false
    }
}

/// Runs a concurrent mutator-paced major GC slice (`Standard`, **OCaml 5.5** `SweepOnly`, or `Idle`)
/// and returns the true remaining major-cycle work estimate.
///
/// # Arguments
/// * `caller_sp` - Approximate caller stack pointer for root scanning.
/// * `mode` - Requested [`MajorSliceMode`].
///
/// # Returns
/// Remaining major-cycle work budget (`0` once the cycle returns to `Idle`).
pub(super) fn run_major_slice_concurrent(caller_sp: usize, mode: MajorSliceMode) -> usize {
    super::memprof::drain_pending_memprof_samples_at_safepoint();
    let (leader_dom, auto_budget) = with_thread_domain(|tctx| {
        tctx.last_safepoint_sp.store(caller_sp, Ordering::Release);
        let min_work = super::memprof::tweak_major_slice_min_work();
        (
            tctx.state.domain_id_typed(),
            tctx.runparam.major_slice.value().max(min_work),
        )
    });
    let cur_phase = with_global_inner(|inner| inner.major_heap.phase());
    let budget = match mode {
        MajorSliceMode::Standard { work_budget } => {
            if work_budget == 0 {
                auto_budget
            } else {
                work_budget
            }
        }
        MajorSliceMode::SweepOnly { work_budget } => {
            if cur_phase != MajorGcPhase::Sweeping || work_budget == 0 {
                return current_remaining_major_work_estimate();
            }
            work_budget
        }
        MajorSliceMode::Idle { work_budget } => {
            if cur_phase == MajorGcPhase::Idle || work_budget == 0 {
                return current_remaining_major_work_estimate();
            }
            work_budget
        }
    };

    let dom_idx = leader_dom.0;
    super::emit_live_runtime_phase_if_active(
        dom_idx,
        crate::runtime_events::PhaseEdge::Begin,
        crate::runtime_events::RuntimePhase::MajorSlice,
    );
    let finished_cycle = execute_major_slice_phases(leader_dom, caller_sp, cur_phase, mode, budget);
    if finished_cycle {
        super::memprof::run_post_major_memprof_deallocs(|raw| {
            with_global_inner(|inner| inner.major_heap.has_block_raw(raw))
        });
    }
    drain_and_run_finalisers();
    super::emit_live_major_heap_counters_if_active(dom_idx);
    super::emit_live_runtime_phase_if_active(
        dom_idx,
        crate::runtime_events::PhaseEdge::End,
        crate::runtime_events::RuntimePhase::MajorSlice,
    );
    current_remaining_major_work_estimate()
}

/// Drains any active concurrent domain mark stacks and domain sweep cursors back into `MajorHeap` at STW
/// prior to synchronous `collect_full_major` or evacuating `compact_with_pinned_slabs`.
///
/// # Arguments
/// * `domains` - Mutable slice of all paused [`ThreadDomainContext`]s.
/// * `inner` - Locked [`GlobalFfiInner`].
fn consolidate_domain_major_queues_at_stw(
    domains: &mut [Box<ThreadDomainContext>],
    inner: &mut GlobalFfiInner,
) {
    drain_all_domain_mark_stacks_at_stw(domains, inner);
    for dom in domains.iter_mut() {
        if !dom.sweep_cursor.is_finished() {
            let mut cur = core::mem::take(&mut dom.sweep_cursor);
            // SAFETY: Finishing `dom`'s reserved sweep slabs at STW before releasing domain caches.
            let _ = or_raise_invalid_arg(unsafe {
                inner.major_heap.advance_sweep_cursor(&mut cur, usize::MAX)
            });
        }
    }
    if inner.major_heap.phase() == MajorGcPhase::Sweeping {
        inner.major_heap.complete_sweeping_cycle();
    }
}

/// Runs a complete synchronous multi-domain major GC cycle (`Gc.full_major` / auto-major).
///
/// # Arguments
/// * `caller_sp` - Approximate caller stack pointer for root scanning.
pub(super) fn run_full_major_gc_cycle(caller_sp: usize) {
    or_raise_invalid_arg(run_minor_gc_coordinated(caller_sp));
    let leader_dom = with_thread_domain(|tctx| {
        tctx.last_safepoint_sp.store(caller_sp, Ordering::Release);
        tctx.state.domain_id_typed()
    });
    super::emit_live_runtime_phase_if_active(
        leader_dom.0,
        crate::runtime_events::PhaseEdge::Begin,
        crate::runtime_events::RuntimePhase::Major,
    );
    let stw_res = global_runtime().stw.run_stw_handshake(leader_dom, |_live| {
        with_all_thread_domains(|domains| {
            with_gc_roots_frametables_and_inner_no_poll(|global_roots, frametables, inner| {
                inner.invalidate_inline_method_caches();
                consolidate_domain_major_queues_at_stw(domains, inner);
                let snap = collect_all_domains_major_roots(
                    domains,
                    leader_dom,
                    caller_sp,
                    DomainSlabReleasePolicy::ReleaseAllForCompactionOrFullStw,
                    global_roots,
                    frametables,
                    inner,
                );
                // SAFETY: `snap.root_slots` contains validated `*mut u64` slots across all live domains.
                let _ = or_raise_invalid_arg(unsafe {
                    inner.major_heap.collect_full_major(&snap.root_slots)
                });
                for dom in domains.iter_mut() {
                    dom.hw_fibers
                        .sweep_unreachable_continuations(&snap.live_continuations);
                }
                refresh_quick_stat_locked(domains, leader_dom, caller_sp, &mut inner.major_heap);
            });
        });
    });
    or_raise_invalid_arg(stw_res);
    super::memprof::run_post_major_memprof_deallocs(|raw| {
        with_global_inner(|inner| inner.major_heap.has_block_raw(raw))
    });
    drain_and_run_finalisers();
    super::emit_live_major_heap_counters_if_active(leader_dom.0);
    super::emit_live_runtime_phase_if_active(
        leader_dom.0,
        crate::runtime_events::PhaseEdge::End,
        crate::runtime_events::RuntimePhase::Major,
    );
}

/// Completes the currently active major GC cycle (`Gc.major`), or runs one cycle if currently `Idle`.
///
/// # Arguments
/// * `caller_sp` - Approximate caller stack pointer for root scanning.
fn run_finish_current_major_cycle(caller_sp: usize) {
    with_global_inner(|inner| inner.major_heap.note_forced_major_collection());
    let active = with_global_inner(|inner| inner.major_heap.phase() != MajorGcPhase::Idle);
    if active {
        while run_major_slice_concurrent(caller_sp, MajorSliceMode::Standard { work_budget: 128 })
            > 0
        {}
    } else {
        run_full_major_gc_cycle(caller_sp);
    }
}

/// Executes evacuating `BiBOP` pool compaction (`Gc.compact`), relocating surviving blocks out of
/// sparse `32 KiB` slabs, rewriting all roots/heap/weak/ephemeron/`Infix_tag` pointers, releasing
/// emptied slabs to the OS, and relocating tracked `Gc.Memprof` major entries.
///
/// # Arguments
/// * `caller_sp` - Approximate caller stack pointer for root scanning.
fn run_evacuating_compaction_cycle(caller_sp: usize) {
    or_raise_invalid_arg(run_minor_gc_coordinated(caller_sp));
    let leader_dom = with_thread_domain(|tctx| {
        tctx.last_safepoint_sp.store(caller_sp, Ordering::Release);
        tctx.state.domain_id_typed()
    });
    super::emit_live_runtime_phase_if_active(
        leader_dom.0,
        crate::runtime_events::PhaseEdge::Begin,
        crate::runtime_events::RuntimePhase::Compact,
    );
    let stw_res = global_runtime().stw.run_stw_handshake(leader_dom, |_live| {
        with_all_thread_domains(|domains| {
            with_gc_roots_frametables_and_inner_no_poll(|global_roots, frametables, inner| {
                consolidate_domain_major_queues_at_stw(domains, inner);
                inner.major_heap.note_forced_major_collection();
                let snap = collect_all_domains_major_roots(
                    domains,
                    leader_dom,
                    caller_sp,
                    DomainSlabReleasePolicy::ReleaseAllForCompactionOrFullStw,
                    global_roots,
                    frametables,
                    inner,
                );
                // SAFETY: All mutators are paused at STW, domain slab caches were released, and
                // `snap.pinned_slabs` pins any conservative C/Rust stack-referenced slabs.
                let (_, relocations) = or_raise_invalid_arg(unsafe {
                    inner
                        .major_heap
                        .compact_with_pinned_slabs(&snap.root_slots, &snap.pinned_slabs)
                });
                for dom in domains.iter_mut() {
                    dom.hw_fibers
                        .sweep_unreachable_continuations(&snap.live_continuations);
                }
                inner.invalidate_inline_method_caches();
                refresh_quick_stat_locked(domains, leader_dom, caller_sp, &mut inner.major_heap);
                relocations
            })
        })
    });
    let relocations = or_raise_invalid_arg(stw_res);
    super::memprof::relocate_tracked_major_blocks(&relocations);
    super::memprof::run_post_major_memprof_deallocs(|raw| {
        with_global_inner(|inner| inner.major_heap.has_block_raw(raw))
    });
    drain_and_run_finalisers();
    super::emit_live_major_heap_counters_if_active(leader_dom.0);
    super::emit_live_runtime_phase_if_active(
        leader_dom.0,
        crate::runtime_events::PhaseEdge::End,
        crate::runtime_events::RuntimePhase::Compact,
    );
}

/// Promotes `vals` to `MajorHeap` if any value currently resides in any active domain's young
/// minor arena, returning the updated post-promotion [`RuntimeValue`] array.
///
/// # Arguments
/// * `vals` - Candidate [`RuntimeValue`] array.
/// * `caller_sp` - Approximate caller stack pointer for root scanning.
///
/// # Returns
/// Post-promotion [`RuntimeValue`] array.
pub(super) fn ensure_promoted_to_major<const N: usize>(
    vals: [RuntimeValue; N],
    caller_sp: usize,
) -> [RuntimeValue; N] {
    if !vals.iter().any(|v| v.is_block()) {
        return vals;
    }
    let mut raw_words: [u64; N] = vals.map(RuntimeValue::raw);
    let needs_minor = with_thread_domain(|tctx| {
        vals.iter()
            .any(|v| super::is_any_domain_young_block(&tctx.state, *v))
    });
    if needs_minor {
        let ds = ensure_thread_domain_ptr();
        // SAFETY: `ds` is valid on the calling thread; `frame` is popped before returning.
        unsafe {
            let tbl_ptr: *mut u64 = raw_words.as_mut_ptr();
            let mut frame = CamlRootsBlock {
                next: (*ds).local_roots,
                ntables: 1,
                nitems: i64::try_from(N).unwrap_or(0),
                tables: [
                    AbiPtr64::from_mut_ptr(tbl_ptr),
                    AbiPtr64::null(),
                    AbiPtr64::null(),
                    AbiPtr64::null(),
                    AbiPtr64::null(),
                ],
            };
            (*ds).local_roots = AbiPtr64::from_mut_ptr(&raw mut frame);
            let res = run_minor_gc_coordinated(caller_sp);
            (*ds).local_roots = frame.next;
            or_raise_invalid_arg(res);
        }
    }
    raw_words.map(RuntimeValue::from_raw)
}

/// Allocates a block via `alloc_block_internal(wosize, tag_u8, AllocTarget::YoungPreferred)` while
/// rooting `vals` in a stack [`CamlRootsBlock`] across any triggered nursery collection.
///
/// # Arguments
/// * `wosize` - Payload word count.
/// * `tag_u8` - Raw OCaml block tag byte.
/// * `vals` - Live [`RuntimeValue`]s rooted across allocation.
///
/// # Returns
/// Pair `(allocated_block, updated_rooted_vals)`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on allocation failure.
fn alloc_young_rooted<const N: usize>(
    wosize: usize,
    tag_u8: u8,
    vals: [RuntimeValue; N],
) -> OlangResult<(RuntimeValue, [RuntimeValue; N])> {
    if !vals.iter().any(|v| v.is_block()) {
        let blk = alloc_block_internal(wosize, tag_u8, AllocTarget::YoungPreferred)?;
        return Ok((blk, vals));
    }
    let mut raw_words: [u64; N] = vals.map(RuntimeValue::raw);
    let ds = ensure_thread_domain_ptr();
    // SAFETY: `ds` is valid on the calling thread; `frame` is unlinked before returning even on `Err`.
    let blk_res = unsafe {
        let tbl_ptr: *mut u64 = raw_words.as_mut_ptr();
        let mut frame = CamlRootsBlock {
            next: (*ds).local_roots,
            ntables: 1,
            nitems: i64::try_from(N).unwrap_or(0),
            tables: [
                AbiPtr64::from_mut_ptr(tbl_ptr),
                AbiPtr64::null(),
                AbiPtr64::null(),
                AbiPtr64::null(),
                AbiPtr64::null(),
            ],
        };
        (*ds).local_roots = AbiPtr64::from_mut_ptr(&raw mut frame);
        let res = alloc_block_internal(wosize, tag_u8, AllocTarget::YoungPreferred);
        (*ds).local_roots = frame.next;
        res
    };
    let blk = blk_res?;
    Ok((blk, raw_words.map(RuntimeValue::from_raw)))
}

/// Constructs an OCaml `Option` (`None = Val_int(0)`, `Some x = Block(0, [x])`) in the minor nursery.
///
/// # Arguments
/// * `opt` - Optional [`RuntimeValue`] payload.
///
/// # Returns
/// Encoded OCaml `'a option` word.
fn encode_ocaml_option(opt: Option<RuntimeValue>) -> i64 {
    opt.map_or_else(
        || RuntimeValue::from_i64_wrapping(0).raw().cast_signed(),
        |v| {
            let (blk, [rooted_v]) = or_raise_invalid_arg(alloc_young_rooted(1, 0, [v]));
            // SAFETY: `blk` was freshly allocated with 1 payload word.
            unsafe { write_block_words_unchecked(blk, &[rooted_v.raw()]) };
            blk.raw().cast_signed()
        },
    )
}

/// Decodes an OCaml `'a option` (`None` -> `None`, `Some x` -> `Some(x)`).
///
/// # Arguments
/// * `val` - Encoded OCaml `'a option` [`RuntimeValue`].
///
/// # Returns
/// `Some(payload)` for `Some`, or `None` for `None`.
fn decode_ocaml_option(val: RuntimeValue) -> Option<RuntimeValue> {
    if val.is_immediate() {
        None
    } else {
        // SAFETY: Non-immediate `'a option` is `Some(x)` with field 0 = `x`.
        Some(or_raise_invalid_arg(unsafe { val.read_field(0) }))
    }
}

/// Shallowly clones a heap block into `MajorHeap` (used by `Weak.get_copy` / `Ephemeron.get_*_copy`).
///
/// # Arguments
/// * `val` - Source [`RuntimeValue`] to duplicate if heap-allocated.
///
/// # Returns
/// Cloned `MajorHeap` [`RuntimeValue`] (or `val` unchanged when immediate/zero-sized).
fn shallow_clone_value(val: RuntimeValue) -> RuntimeValue {
    if val.is_immediate() {
        return val;
    }
    // SAFETY: `val` is a live managed block.
    let hdr = or_raise_invalid_arg(unsafe { val.read_header() });
    let n = usize::try_from(hdr.wosize_words).unwrap_or(0);
    if n == 0 {
        return RuntimeValue::atom(hdr.tag);
    }
    let wo = or_raise_invalid_arg(Wosize::new(hdr.wosize_words));
    let dst = or_raise_invalid_arg(with_global_inner(|inner| {
        inner
            .major_heap
            .alloc_shr(wo, hdr.tag, RuntimeValue::UNIT.raw(), None)
    }));
    let s_ptr = or_raise_invalid_arg(val.as_block_ptr());
    let d_ptr = or_raise_invalid_arg(dst.as_block_ptr());
    // SAFETY: Copying `n` payload words from `val` to `dst`.
    unsafe { core::ptr::copy_nonoverlapping(s_ptr, d_ptr, n) };
    dst
}

/// Top-level dispatcher for concurrency, GC, weak/ephemeron, lazy, array, `Obj`, and `Sys` primitives.
///
/// # Arguments
/// * `prim` - C primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
/// * `caller_sp` - Approximate caller stack pointer for GC scanning.
///
/// # Returns
/// `Some(result_word)` if `prim` is handled here, else `None`.
pub(super) fn dispatch_concurrency_gc_sys_prim(
    prim: &str,
    params: &[i64],
    caller_sp: usize,
) -> Option<i64> {
    dispatch_effect_stdlib_prim(prim, params)
        .or_else(|| super::program_entry::try_dispatch_optional_bigarray_prim(prim, params))
        .or_else(|| dispatch_array_prim(prim, params))
        .or_else(|| dispatch_obj_prim(prim, params, caller_sp))
        .or_else(|| dispatch_domain_prim(prim, params, caller_sp))
        .or_else(|| dispatch_mutex_cond_prim(prim, params))
        .or_else(|| dispatch_lazy_prim(prim, params))
        .or_else(|| dispatch_weak_prim(prim, params))
        .or_else(|| dispatch_ephemeron_prim(prim, params))
        .or_else(|| dispatch_gc_cycle_and_finaliser_prim(prim, params, caller_sp))
        .or_else(|| dispatch_gc_stats_prim(prim, params, caller_sp))
        .or_else(|| dispatch_sys_env_prim(prim, params))
        .or_else(|| dispatch_sys_misc_prim(prim, params))
}

/// Extracts `params[idx]` as [`RuntimeValue`] (defaulting to `Val_unit`).
///
/// # Arguments
/// * `params` - Raw signed `i64` parameter slice.
/// * `idx` - Zero-based parameter index.
///
/// # Returns
/// Decoded [`RuntimeValue`].
#[inline]
fn param_rv(params: &[i64], idx: usize) -> RuntimeValue {
    RuntimeValue::from_raw(
        params
            .get(idx)
            .copied()
            .unwrap_or(RuntimeValue::UNIT.raw().cast_signed())
            .cast_unsigned(),
    )
}

/// Extracts `params[idx]` as untagged `i64`.
///
/// # Arguments
/// * `params` - Raw signed `i64` parameter slice.
/// * `idx` - Zero-based parameter index.
///
/// # Returns
/// Untagged 63-bit integer value (`0` if non-immediate).
#[inline]
fn param_int(params: &[i64], idx: usize) -> i64 {
    param_rv(params, idx).to_int63().map_or(0, OcamlInt63::raw)
}

/// Allocates an OCaml array of `len_bits` elements initialized to `init_bits`, using lock-free
/// minor-nursery bump allocation when `len <= MAX_YOUNG_WOSIZE` without forcing synchronous minor GC.
///
/// # Arguments
/// * `len_bits` - Tagged integer element count.
/// * `init_bits` - Initial element `RuntimeValue` word.
/// * `caller_sp` - Unused native stack anchor retained for caller ABI compatibility.
///
/// # Returns
/// Raw signed `RuntimeValue` of the allocated array or `Atom(0)`.
pub(super) fn make_vect_from_raw(len_bits: i64, init_bits: i64, caller_sp: usize) -> i64 {
    let _ = caller_sp;
    let Ok(len) = usize::try_from(len_bits >> 1) else {
        raise_named_with_rust_str("Invalid_argument", "Array.make");
    };
    if len == 0 {
        return RuntimeValue::atom(BlockTag::Structured(0))
            .raw()
            .cast_signed();
    }
    let init_arg = RuntimeValue::from_raw(init_bits.cast_unsigned());
    let len_u64 = u64::try_from(len).unwrap_or(u64::MAX);
    // SAFETY: `init_arg` is a valid OCaml value; `read_double` succeeds iff `init_arg` is a `Double_tag` block.
    if let Ok(flt) = unsafe { init_arg.read_double() } {
        let bits = flt.to_bits();
        if len_u64 <= MAX_YOUNG_WOSIZE {
            let blk = or_raise_invalid_arg(alloc_block_internal(
                len,
                BlockTag::DoubleArray.to_byte(),
                AllocTarget::YoungPreferred,
            ));
            let ptr = or_raise_invalid_arg(blk.as_block_ptr());
            for idx in 0..len {
                // SAFETY: `blk` was freshly allocated with `len` words.
                unsafe { ptr.add(idx).write(bits) };
            }
            return blk.raw().cast_signed();
        }
        let wo = or_raise_invalid_arg(Wosize::new(len_u64));
        let arr = or_raise_invalid_arg(with_global_inner(|inner| {
            inner
                .major_heap
                .alloc_shr(wo, BlockTag::DoubleArray, bits, None)
        }));
        return arr.raw().cast_signed();
    }

    if len_u64 <= MAX_YOUNG_WOSIZE {
        let (blk, [rooted_init]) = or_raise_invalid_arg(alloc_young_rooted(len, 0, [init_arg]));
        let fill = rooted_init.raw();
        let ptr = or_raise_invalid_arg(blk.as_block_ptr());
        for idx in 0..len {
            // SAFETY: `blk` was freshly allocated with `len` words.
            unsafe { ptr.add(idx).write(fill) };
        }
        return blk.raw().cast_signed();
    }

    let wo = or_raise_invalid_arg(Wosize::new(len_u64));
    let arr = or_raise_invalid_arg(with_global_inner(|inner| {
        if inner.major_heap.phase() == MajorGcPhase::Marking {
            // SAFETY: `init_arg` is a valid runtime value stored into a `BornBlack` large array.
            let _ = unsafe { inner.major_heap.shade_value(init_arg) };
        }
        inner
            .major_heap
            .alloc_shr(wo, BlockTag::Structured(0), init_arg.raw(), None)
    }));
    arr.raw().cast_signed()
}

/// Dispatches `Array`, `Float.Array`, and `Atomic.make_contended` primitives.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// `Some(result_word)` if `prim` matches, else `None`.
fn dispatch_array_prim(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "%floatarray_length" => {
            // SAFETY: Reading `wosize` of `Double_array_tag` block.
            let hdr = or_raise_invalid_arg(unsafe { param_rv(params, 0).read_header() });
            Some(
                RuntimeValue::from_i64_wrapping(i64::try_from(hdr.wosize_words).unwrap_or(0))
                    .raw()
                    .cast_signed(),
            )
        }
        "%floatarray_unsafe_get" | "caml_floatarray_get" => {
            let blk = param_rv(params, 0);
            let idx = usize::try_from(param_int(params, 1)).unwrap_or_else(|_| {
                raise_named_with_rust_str("Invalid_argument", "index out of bounds")
            });
            // SAFETY: `read_double_field` bounds-checks `idx` against `wosize`.
            let f = or_raise_invalid_arg(unsafe { blk.read_double_field(idx) });
            let (boxed, _) = or_raise_invalid_arg(alloc_young_rooted(
                1,
                BlockTag::Double.to_byte(),
                [RuntimeValue::UNIT],
            ));
            // SAFETY: `boxed` has 1 `Double_tag` word.
            unsafe { write_block_words_unchecked(boxed, &[f.to_bits()]) };
            Some(boxed.raw().cast_signed())
        }
        "%floatarray_unsafe_set" | "caml_floatarray_set" => {
            let blk = param_rv(params, 0);
            let idx = usize::try_from(param_int(params, 1)).unwrap_or_else(|_| {
                raise_named_with_rust_str("Invalid_argument", "index out of bounds")
            });
            // SAFETY: `read_double` and `write_double_field` bounds-check `idx` against `wosize`.
            let f = or_raise_invalid_arg(unsafe { param_rv(params, 2).read_double() });
            or_raise_invalid_arg(unsafe { blk.write_double_field(idx, f) });
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_make_vect" => Some(make_vect_from_raw(
            params.first().copied().unwrap_or(1),
            params.get(1).copied().unwrap_or(1),
            0,
        )),
        "caml_floatarray_create" | "caml_make_float_vect" => {
            let Ok(len) = usize::try_from(param_int(params, 0)) else {
                raise_named_with_rust_str("Invalid_argument", "Float.Array.create");
            };
            if len == 0 {
                return Some(
                    RuntimeValue::atom(BlockTag::Structured(0))
                        .raw()
                        .cast_signed(),
                );
            }
            let arr = or_raise_invalid_arg(alloc_block_internal(
                len,
                BlockTag::DoubleArray.to_byte(),
                AllocTarget::YoungPreferred,
            ));
            Some(arr.raw().cast_signed())
        }
        "caml_atomic_make_contended" => {
            let init = param_rv(params, 0);
            let wo = or_raise_invalid_arg(Wosize::new(16));
            let cell = or_raise_invalid_arg(with_global_inner(|inner| {
                inner.major_heap.alloc_shr(
                    wo,
                    BlockTag::Structured(0),
                    RuntimeValue::UNIT.raw(),
                    None,
                )
            }));
            let f0_ptr = or_raise_invalid_arg(cell.as_block_ptr());
            // SAFETY: `f0_ptr` addresses slot 0 of the 16-word contended atomic block; `caml_modify`
            // performs Yuasa SATB shading and `DomainRefTable` recording in $O(1)$ without minor GC.
            unsafe {
                f0_ptr.write(init.raw());
                super::runtime_ops::olang_rt_atomic_write_barrier(
                    f0_ptr.cast(),
                    super::to_c_val(RuntimeValue::UNIT),
                    super::to_c_val(init),
                );
            }
            Some(cell.raw().cast_signed())
        }
        _ => None,
    }
}

/// Dispatches `Obj` (`%obj_*`, `caml_obj_*`) primitives.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
/// * `caller_sp` - Approximate caller stack pointer for GC scanning.
///
/// # Returns
/// `Some(result_word)` if `prim` matches, else `None`.
fn dispatch_obj_prim(prim: &str, params: &[i64], caller_sp: usize) -> Option<i64> {
    match prim {
        "%obj_is_int" => Some(
            RuntimeValue::from_bool(param_rv(params, 0).is_immediate())
                .raw()
                .cast_signed(),
        ),
        "caml_obj_tag" => {
            let rv = param_rv(params, 0);
            let tag_i64 = if rv.is_immediate() {
                1000_i64
            } else {
                // SAFETY: Reading tag byte of live block `rv`.
                i64::from(
                    or_raise_invalid_arg(unsafe { rv.read_header() })
                        .tag
                        .to_byte(),
                )
            };
            Some(RuntimeValue::from_i64_wrapping(tag_i64).raw().cast_signed())
        }
        "caml_obj_block" => {
            let tag_u8 = u8::try_from(param_int(params, 0).clamp(0, 255)).unwrap_or(0);
            let sz = usize::try_from(param_int(params, 1).max(0)).unwrap_or(0);
            Some(
                or_raise_invalid_arg(alloc_block_internal(sz, tag_u8, AllocTarget::MajorOnly))
                    .raw()
                    .cast_signed(),
            )
        }
        "caml_obj_dup" | "caml_obj_with_tag" => Some(obj_dup_or_retag(prim, params, caller_sp)),
        "caml_obj_raw_field" => {
            let ptr = or_raise_invalid_arg(param_rv(params, 0).as_block_ptr());
            let idx = usize::try_from(param_int(params, 1).max(0)).unwrap_or(0);
            // SAFETY: Reading raw 64-bit word at `idx` and boxing as `nativeint`.
            let word = unsafe { ptr.add(idx).read() }.cast_signed();
            let boxed = or_raise_invalid_arg(with_global_inner(|inner| {
                alloc_boxed_nativeint(&mut inner.major_heap, word)
            }));
            Some(boxed.raw().cast_signed())
        }
        "caml_obj_set_raw_field" => {
            let ptr = or_raise_invalid_arg(param_rv(params, 0).as_block_ptr());
            let idx = usize::try_from(param_int(params, 1).max(0)).unwrap_or(0);
            let cptr = or_raise_invalid_arg(param_rv(params, 2).as_block_ptr());
            // SAFETY: Reading `nativeint` payload at word 1 and writing raw slot `idx`.
            unsafe { ptr.add(idx).write(cptr.add(1).read()) };
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_obj_reachable_words" => {
            Some(compute_obj_reachable_words(param_rv(params, 0), caller_sp))
        }
        "caml_obj_truncate" => Some(obj_truncate_impl(params)),
        "caml_obj_add_offset" => Some(obj_add_offset_impl(params)),
        _ => None,
    }
}

/// Traverses the reachable heap subgraph from `raw_root` (`Obj.reachable_words`), handling sharing,
/// cycles, zero-sized atoms (`0` words), `Closure_tag`, and `Infix_tag` interior pointers.
///
/// # Arguments
/// * `raw_root` - Starting [`RuntimeValue`].
/// * `caller_sp` - Approximate caller stack pointer for nursery promotion.
///
/// # Returns
/// Tagged OCaml integer word count (`sum(wosize + 1)` across distinct reachable heap blocks).
fn compute_obj_reachable_words(raw_root: RuntimeValue, caller_sp: usize) -> i64 {
    let _ = caller_sp;
    if raw_root.is_immediate() {
        return RuntimeValue::from_i64_wrapping(0).raw().cast_signed();
    }
    let ds_ptr = ensure_thread_domain_ptr();
    let total = with_global_inner(|inner| -> u64 {
        let mut visited = BTreeSet::new();
        let mut worklist = vec![raw_root];
        let mut words_sum = 0_u64;
        while let Some(cur) = worklist.pop() {
            // SAFETY: `cur` is a live young/major or heap-reachable non-immediate `RuntimeValue`.
            let Some(hdr) = (unsafe { cur.read_header() })
                .ok()
                .filter(|h| h.wosize_words > 0)
            else {
                continue;
            };
            let resolved_opt = if hdr.tag == BlockTag::Infix {
                // SAFETY: `cur` carries `Infix_tag` inside an enclosing `Closure_tag` block.
                unsafe { cur.resolve_enclosing_closure() }
                    .ok()
                    .and_then(|enc| unsafe { enc.read_header() }.ok().map(|ehdr| (enc, ehdr)))
            } else {
                Some((cur, hdr))
            };
            let Some((blk, blk_hdr)) = resolved_opt else {
                continue;
            };
            // SAFETY: `ds_ptr` points to the calling thread's pinned `CamlDomainState`.
            let is_managed = inner.major_heap.contains_block(blk)
                || unsafe { super::is_any_domain_young_block(&*ds_ptr, blk) };
            if !is_managed || !visited.insert(blk.raw()) {
                continue;
            }
            words_sum = words_sum.saturating_add(blk_hdr.wosize_words.saturating_add(1));
            if !blk_hdr.is_scannable() {
                continue;
            }
            let _ = blk.as_block_ptr().ok().map(|base| {
                let len = usize::try_from(blk_hdr.wosize_words).unwrap_or(0);
                let mut idx = usize::from(blk_hdr.tag == BlockTag::Closure);
                while idx < len {
                    // SAFETY: `idx < blk_hdr.wosize_words` on live `MajorHeap` block `blk`.
                    let child_raw = unsafe { base.add(idx).read() };
                    if blk_hdr.tag == BlockTag::Closure
                        && DecodedHeader::from_raw(child_raw).tag == BlockTag::Infix
                    {
                        idx = idx.saturating_add(2);
                        continue;
                    }
                    let child_rv = RuntimeValue::from_raw(child_raw);
                    if child_rv.is_block() {
                        worklist.push(child_rv);
                    }
                    idx = idx.saturating_add(1);
                }
            });
        }
        words_sum
    });
    let count_i64 = i64::try_from(total).unwrap_or(i64::MAX >> 1);
    RuntimeValue::from_i64_wrapping(count_i64)
        .raw()
        .cast_signed()
}

/// Shrinks a heap block's `wosize` in-place (`Obj.truncate : t -> int -> unit`).
///
/// # Arguments
/// * `params` - `[block_val, new_wosize_int]`.
///
/// # Returns
/// `Val_unit` bits.
fn obj_truncate_impl(params: &[i64]) -> i64 {
    let blk = param_rv(params, 0);
    let new_sz = param_int(params, 1);
    if blk.is_immediate() || new_sz <= 0 {
        raise_named_with_rust_str("Invalid_argument", "Obj.truncate");
    }
    // SAFETY: `blk` was verified non-immediate.
    let hdr = or_raise_invalid_arg(unsafe { blk.read_header() });
    let new_u64 = u64::try_from(new_sz).unwrap_or(0);
    if new_u64 > hdr.wosize_words
        || hdr.tag == BlockTag::Infix
        || hdr.tag == BlockTag::Forward
        || hdr.tag.to_byte() >= 251
    {
        raise_named_with_rust_str("Invalid_argument", "Obj.truncate");
    }
    if new_u64 < hdr.wosize_words {
        let new_wo = or_raise_invalid_arg(Wosize::new(new_u64));
        let new_hdr = GcHeaderWord::encode(new_wo, hdr.color, hdr.tag);
        // SAFETY: Rewriting `blk`'s header with `0 < new_wosize < old_wosize` preserves block alignment and color.
        or_raise_invalid_arg(unsafe { blk.write_raw_header(new_hdr.raw()) });
    }
    RuntimeValue::UNIT.raw().cast_signed()
}

/// Advances a block pointer by a word-aligned byte offset (`Obj.add_offset : t -> int32 -> t`).
///
/// # Arguments
/// * `params` - `[block_val, byte_offset_int32_or_int]`.
///
/// # Returns
/// Interior [`RuntimeValue`] pointer (`Infix_tag` or `ofs == 0`).
fn obj_add_offset_impl(params: &[i64]) -> i64 {
    let blk = param_rv(params, 0);
    let ofs_arg = param_rv(params, 1);
    let byte_ofs = if ofs_arg.is_immediate() {
        or_raise_invalid_arg(ofs_arg.to_int63()).raw()
    } else {
        let cptr = or_raise_invalid_arg(ofs_arg.as_block_ptr());
        // SAFETY: `ofs_arg` is a 2-word boxed `Int32` (`"_i"`) custom block per `stdlib/obj.ml`.
        i64::from(unsafe { cptr.add(1).cast::<i32>().read_unaligned() })
    };
    if byte_ofs == 0 {
        return blk.raw().cast_signed();
    }
    if blk.is_immediate() || byte_ofs < 0 || (byte_ofs & 7) != 0 {
        raise_named_with_rust_str("Invalid_argument", "Obj.add_offset");
    }
    // SAFETY: `blk` was verified non-immediate.
    let hdr = or_raise_invalid_arg(unsafe { blk.read_header() });
    let word_ofs = u64::try_from(byte_ofs / 8).unwrap_or(u64::MAX);
    if word_ofs >= hdr.wosize_words {
        raise_named_with_rust_str("Invalid_argument", "Obj.add_offset");
    }
    let base = or_raise_invalid_arg(blk.as_block_ptr());
    let ofs_usize = usize::try_from(word_ofs).unwrap_or(0);
    // SAFETY: `word_ofs < hdr.wosize_words` within live heap block `blk`.
    let interior =
        or_raise_invalid_arg(RuntimeValue::from_block_ptr(unsafe { base.add(ofs_usize) }));
    interior.raw().cast_signed()
}

/// Implements `caml_obj_dup` and `caml_obj_with_tag`.
///
/// # Arguments
/// * `prim` - `"caml_obj_dup"` or `"caml_obj_with_tag"`.
/// * `params` - Raw parameter slice.
/// * `caller_sp` - Approximate caller stack pointer for GC scanning.
///
/// # Returns
/// Duplicated block word.
fn obj_dup_or_retag(prim: &str, params: &[i64], caller_sp: usize) -> i64 {
    let (new_tag_opt, raw_src) = if prim == "caml_obj_with_tag" {
        let t = BlockTag::from_byte(u8::try_from(param_int(params, 0).clamp(0, 255)).unwrap_or(0));
        (Some(t), param_rv(params, 1))
    } else {
        (None, param_rv(params, 0))
    };
    if raw_src.is_immediate() {
        return raw_src.raw().cast_signed();
    }
    let [actual_src] = ensure_promoted_to_major([raw_src], caller_sp);
    // SAFETY: Reading payload words of `actual_src`.
    let src_hdr = or_raise_invalid_arg(unsafe { actual_src.read_header() });
    let new_tag = new_tag_opt.unwrap_or(src_hdr.tag);
    let n = usize::try_from(src_hdr.wosize_words).unwrap_or(0);
    if n == 0 {
        return RuntimeValue::atom(new_tag).raw().cast_signed();
    }
    let wo = or_raise_invalid_arg(Wosize::new(src_hdr.wosize_words));
    let dst = or_raise_invalid_arg(with_global_inner(|inner| {
        inner
            .major_heap
            .alloc_shr(wo, new_tag, RuntimeValue::UNIT.raw(), None)
    }));
    let s_ptr = or_raise_invalid_arg(actual_src.as_block_ptr());
    let d_ptr = or_raise_invalid_arg(dst.as_block_ptr());
    // SAFETY: Copying `n` words from `actual_src` to `dst`.
    unsafe { core::ptr::copy_nonoverlapping(s_ptr, d_ptr, n) };
    dst.raw().cast_signed()
}

/// Executes one root quantum of a spawned child domain's `entry_raw` thunk under `catch_caml_exception`.
///
/// # Arguments
/// * `ds` - Child domain `*mut CamlDomainState`.
/// * `entry_raw` - Raw `unit -> unit` closure word.
///
/// # Returns
/// [`crate::arch::ArchCatchOutcome`] of the child domain quantum.
///
/// # Safety
/// Caller must pass a valid child-domain `ds` and pinned `entry_raw` closure word.
#[cfg(any(not(target_family = "wasm"), olang_wasm_threads))]
#[inline(never)]
unsafe fn run_child_domain_quantum(ds: *mut CamlDomainState, entry_raw: u64) -> ArchCatchOutcome {
    catch_caml_exception(|| {
        // SAFETY: Executing child domain entry thunk `entry ()` under exception trap.
        let r = unsafe {
            olang_rt_apply1(
                ds,
                entry_raw.cast_signed(),
                RuntimeValue::UNIT.raw().cast_signed(),
            )
        };
        RuntimeValue::from_raw(r.cast_unsigned())
    })
}

/// Drives a spawned child domain's `entry_raw` thunk across `Binaryen` `Asyncify` fiber switches on `WebAssembly`.
///
/// # Arguments
/// * `ds` - Child domain `*mut super::CamlDomainState`.
/// * `entry_raw` - Raw `unit -> unit` closure word.
///
/// # Returns
/// Final [`ArchCatchOutcome`] once the child domain root and all its fibers settle.
///
/// # Safety
/// Caller must pass a valid child-domain `ds` and pinned `entry_raw` closure word.
#[cfg(all(target_family = "wasm", olang_wasm_threads))]
#[inline(never)]
unsafe fn drive_wasm_child_domain_with_asyncify(
    ds: *mut CamlDomainState,
    entry_raw: u64,
) -> ArchCatchOutcome {
    use crate::arch::wasm_fiber::WasmDirectTrampolineStep;
    let initial_sp = crate::arch::wasm_get_shadow_sp();
    let (arch_ptr, mut active_ctx) = super::program_entry::wasm_current_arch_and_root_ctx();
    // SAFETY: Running initial child-domain root quantum on `ds`.
    let mut outcome = unsafe { run_child_domain_quantum(ds, entry_raw) };
    loop {
        // SAFETY: `arch_ptr` borrows the child domain's `HostFiberArchPort` for the thread lifetime.
        if !unsafe { (*arch_ptr).wasm_has_vtable() } {
            break;
        }
        // SAFETY: Direct top-level call to `asyncify_get_state`/`asyncify_stop_unwind` so Binaryen
        // `--asyncify` unconditionally treats this function as a coroutine driver.
        let unwound_sp = if unsafe { crate::arch::wasm_fiber::asyncify_get_state() } == 1 {
            unsafe { crate::arch::wasm_fiber::asyncify_stop_unwind() };
            Some(crate::arch::wasm_get_shadow_sp())
        } else {
            None
        };
        // SAFETY: Updating `active_ctx` and reading target stack/header on `arch_ptr`.
        let Some((target_sp, rewind_hdr, step)) =
            (unsafe { (*arch_ptr).wasm_prepare_next_step(&mut active_ctx, unwound_sp) })
        else {
            break;
        };
        // SAFETY: Switching linear shadow stack to `target`'s saved `__stack_pointer` before rewind/start.
        unsafe { crate::arch::wasm_set_shadow_sp(target_sp) };
        if let Some(hdr_addr) = rewind_hdr {
            let hdr_ptr = core::ptr::with_exposed_provenance_mut(hdr_addr);
            // SAFETY: Direct top-level call to `asyncify_start_rewind` right before re-entering target.
            unsafe { crate::arch::wasm_fiber::asyncify_start_rewind(hdr_ptr) };
        }
        match step {
            WasmDirectTrampolineStep::Idle => break,
            WasmDirectTrampolineStep::DriveRoot => {
                // SAFETY: Rewinding suspended child-domain root context back to its active yield site.
                outcome = unsafe { run_child_domain_quantum(ds, entry_raw) };
            }
            WasmDirectTrampolineStep::DriveChild { fid_usize } => {
                unsafe extern "C" {
                    fn __olang_wasm_drive_child_fiber(fid_usize: usize);
                }
                // SAFETY: Direct call into `olang_startup.o`'s `@__olang_wasm_drive_child_fiber` bridge.
                unsafe { __olang_wasm_drive_child_fiber(fid_usize) };
            }
        }
    }
    // SAFETY: Restoring child domain's initial linear shadow-stack pointer before thread exit.
    unsafe { crate::arch::wasm_set_shadow_sp(initial_sp) };
    outcome
}

/// Spawns a child OS domain thread and returns `(raw_handle, domain_id)`.
///
/// # Arguments
/// * `raw_entry` - Child domain entry `unit -> unit` closure [`RuntimeValue`].
/// * `caller_sp` - Approximate caller stack pointer for pre-spawn coordinated minor GC.
///
/// # Returns
/// 2-tuple `(raw_handle, domain_id)` word.
#[cfg(any(not(target_family = "wasm"), olang_wasm_threads))]
fn spawn_child_domain(raw_entry: RuntimeValue, caller_sp: usize) -> i64 {
    // Ensure the spawning parent domain has claimed its own domain ID before reserving the child's ID.
    let _ = ensure_thread_domain_ptr();
    let parent_dom_id = with_thread_domain(|tctx| tctx.state.domain_id_typed().0);
    let child_dom_id = allocate_fresh_domain_id();
    let inherited_rate =
        super::memprof::inherit_memprof_for_child_domain(parent_dom_id, child_dom_id);
    let mut pin_slot = Box::new(raw_entry.raw());
    let pin_addr = (&raw mut *pin_slot).expose_provenance();
    with_global_roots_write(|roots| {
        let _ = roots.register_global(core::ptr::with_exposed_provenance_mut::<u64>(pin_addr));
    });
    or_raise_invalid_arg(run_minor_gc_coordinated(caller_sp));
    let entry_raw = *pin_slot;

    let join_handle = std::thread::spawn(move || {
        attach_thread_domain_with_id(child_dom_id);
        let anchor: u64 = 0;
        let top_sp = (&raw const anchor).addr();
        with_thread_domain(|tctx| {
            tctx.hw_fibers.update_root_stack_top(top_sp);
            if inherited_rate > 0.0 {
                tctx.memprof_trigger.active_rate = inherited_rate;
                tctx.memprof_trigger.rearm_for_domain_state(&tctx.state);
            }
        });

        let ds = ensure_thread_domain_ptr();
        #[cfg(target_family = "wasm")]
        // SAFETY: Driving child domain `entry_raw` under the WebAssembly Asyncify fiber trampoline loop.
        let _ = unsafe { drive_wasm_child_domain_with_asyncify(ds, entry_raw) };
        #[cfg(not(target_family = "wasm"))]
        // SAFETY: Executing child domain `entry_raw` on the native thread stack.
        let _ = unsafe { run_child_domain_quantum(ds, entry_raw) };

        super::memprof::drain_pending_memprof_samples_at_safepoint();
        let exit_anchor: u64 = 0;
        let exit_sp = (&raw const exit_anchor).addr();
        let needs_minor = with_thread_domain(|tctx| {
            tctx.state.young_ptr.raw() < tctx.state.young_end.raw() || !tctx.remembered.is_empty()
        });
        if needs_minor {
            let _ = run_minor_gc_coordinated(exit_sp);
        }
        with_global_roots_write(|roots| {
            roots.remove_global(core::ptr::with_exposed_provenance_mut::<u64>(pin_addr));
        });
        drop(pin_slot);
        detach_current_thread_domain();
    });

    let raw_id = NEXT_SYNC_HANDLE_ID.fetch_add(1, Ordering::SeqCst);
    spawned_domain_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(raw_id, join_handle);

    let pair = or_raise_invalid_arg(alloc_block_internal(2, 0, AllocTarget::MajorOnly));
    let w0 = RuntimeValue::from_i64_wrapping(raw_id).raw();
    let w1 = RuntimeValue::from_i64_wrapping(i64::try_from(child_dom_id).unwrap_or(1)).raw();
    // SAFETY: Writing `(raw_handle, dom_id)` into 2-tuple.
    unsafe { write_block_words_unchecked(pair, &[w0, w1]) };
    pair.raw().cast_signed()
}

/// Dispatches `Domain` and `Domain.DLS` primitives.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
/// * `caller_sp` - Approximate caller stack pointer for GC scanning.
///
/// # Returns
/// `Some(result_word)` if `prim` matches, else `None`.
fn dispatch_domain_prim(prim: &str, params: &[i64], caller_sp: usize) -> Option<i64> {
    match prim {
        "caml_domain_self" => {
            let id = with_thread_domain(|tctx| i64::try_from(tctx.state.domain_id).unwrap_or(0));
            Some(RuntimeValue::from_i64_wrapping(id).raw().cast_signed())
        }
        "caml_ml_domain_cpu_relax" => {
            std::hint::spin_loop();
            std::thread::yield_now();
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_recommended_domain_count" => {
            let n = if active_domain_threading_support()
                == DomainThreadingSupport::SingleThreadedWasm
            {
                1_i64
            } else {
                std::thread::available_parallelism()
                    .map_or(4_i64, |nz| i64::try_from(nz.get()).unwrap_or(4))
            };
            Some(
                RuntimeValue::from_i64_wrapping(n.max(1))
                    .raw()
                    .cast_signed(),
            )
        }
        "caml_domain_dls_get" => Some(with_thread_domain(|tctx| *tctx.dls_state).cast_signed()),
        "caml_domain_dls_set" => {
            let [arr] = ensure_promoted_to_major([param_rv(params, 0)], caller_sp);
            with_thread_domain(|tctx| *tctx.dls_state = arr.raw());
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_domain_spawn" => {
            if active_domain_threading_support() == DomainThreadingSupport::SingleThreadedWasm {
                raise_named_with_rust_str("Sys_error", SINGLE_THREADED_WASM_SPAWN_ERR);
            }
            #[cfg(all(target_family = "wasm", not(olang_wasm_threads)))]
            {
                let _ = caller_sp;
                raise_named_with_rust_str("Sys_error", SINGLE_THREADED_WASM_SPAWN_ERR);
            }
            #[cfg(any(not(target_family = "wasm"), olang_wasm_threads))]
            {
                let raw_entry = param_rv(params, 0);
                Some(spawn_child_domain(raw_entry, caller_sp))
            }
        }
        "caml_domain_join" => {
            #[cfg(all(target_family = "wasm", not(olang_wasm_threads)))]
            {
                let _ = params;
            }
            #[cfg(any(not(target_family = "wasm"), olang_wasm_threads))]
            {
                let handle_opt = spawned_domain_table()
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .remove(&param_int(params, 0));
                if let Some(handle) = handle_opt {
                    // SAFETY: Release STW mutator participation while blocked in OS thread join.
                    unsafe { caml_release_runtime_system() };
                    let _ = handle.join();
                    unsafe { caml_acquire_runtime_system() };
                }
            }
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_domain_register_hooks" => {
            let [sp_cl, jn_cl, get_cl, set_cl] = ensure_promoted_to_major(
                [
                    param_rv(params, 0),
                    param_rv(params, 1),
                    param_rv(params, 2),
                    param_rv(params, 3),
                ],
                caller_sp,
            );
            let hooks = [sp_cl.raw(), jn_cl.raw(), get_cl.raw(), set_cl.raw()];
            let mut boxed = Box::new(hooks);
            with_global_roots_write(|roots| {
                for slot in &mut *boxed {
                    let _ = roots.register_global(core::ptr::from_mut(slot));
                }
            });
            with_global_inner(|inner| {
                inner.domain_hooks = Some(*boxed);
            });
            std::mem::forget(boxed);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        _ => super::program_entry::try_dispatch_optional_systhread_prim(prim, params, caller_sp),
    }
}

/// Reports whether single-threaded WebAssembly domain/systhread restriction is currently active.
///
/// # Returns
/// `true` when `active_domain_threading_support()` equals [`DomainThreadingSupport::SingleThreadedWasm`].
#[must_use]
pub(super) fn is_single_threaded_wasm_mode() -> bool {
    active_domain_threading_support() == DomainThreadingSupport::SingleThreadedWasm
}

/// Promotes any minor-heap values in `vals` to the shared major heap before cross-thread handoff.
///
/// # Arguments
/// * `vals` - Fixed-size array of [`RuntimeValue`] handles.
/// * `caller_sp` - Active caller stack pointer if a minor collection is triggered.
///
/// # Returns
/// Promoted [`RuntimeValue`] array guaranteed to reside outside any young nursery.
pub(super) fn promote_values_to_major<const N: usize>(
    vals: [RuntimeValue; N],
    caller_sp: usize,
) -> [RuntimeValue; N] {
    ensure_promoted_to_major(vals, caller_sp)
}

/// Looks up `id` in [`mutex_table`], dropping the table lock before raising `Invalid_argument` if absent.
///
/// # Arguments
/// * `id` - Candidate `Mutex.t` handle ID.
/// * `ctx` - Diagnostic primitive name for `Invalid_argument`.
///
/// # Returns
/// Cloned [`ManagedMutex`] handle.
fn lookup_mutex_or_raise(id: i64, ctx: &str) -> Arc<ManagedMutex> {
    let found = mutex_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&id)
        .cloned();
    let Some(mtx) = found else {
        raise_named_with_rust_str("Invalid_argument", ctx);
    };
    mtx
}

/// Looks up `id` in [`condvar_table`], dropping the table lock before raising `Invalid_argument` if absent.
///
/// # Arguments
/// * `id` - Candidate `Condition.t` handle ID.
/// * `ctx` - Diagnostic primitive name for `Invalid_argument`.
///
/// # Returns
/// Cloned [`ManagedCondvar`] handle.
fn lookup_condvar_or_raise(id: i64, ctx: &str) -> Arc<ManagedCondvar> {
    let found = condvar_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&id)
        .cloned();
    let Some(cond) = found else {
        raise_named_with_rust_str("Invalid_argument", ctx);
    };
    cond
}

/// Dispatches `Mutex` and `Condition` primitives.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// `Some(result_word)` if `prim` matches, else `None`.
fn dispatch_mutex_cond_prim(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_ml_mutex_new" => {
            let id = NEXT_SYNC_HANDLE_ID.fetch_add(1, Ordering::SeqCst);
            mutex_table()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(id, Arc::new(ManagedMutex::new()));
            Some(RuntimeValue::from_i64_wrapping(id).raw().cast_signed())
        }
        "caml_ml_mutex_lock" => {
            let mtx = lookup_mutex_or_raise(param_int(params, 0), "Mutex.lock");
            // SAFETY: Release STW participation across blocking OS mutex wait.
            unsafe { caml_release_runtime_system() };
            mtx.lock_current();
            unsafe { caml_acquire_runtime_system() };
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_ml_mutex_try_lock" => {
            let mtx = lookup_mutex_or_raise(param_int(params, 0), "Mutex.try_lock");
            Some(
                RuntimeValue::from_bool(mtx.try_lock_current())
                    .raw()
                    .cast_signed(),
            )
        }
        "caml_ml_mutex_unlock" => {
            let mtx = lookup_mutex_or_raise(param_int(params, 0), "Mutex.unlock");
            mtx.unlock_current();
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_ml_condition_new" => {
            let id = NEXT_SYNC_HANDLE_ID.fetch_add(1, Ordering::SeqCst);
            condvar_table()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(
                    id,
                    Arc::new(ManagedCondvar {
                        epoch: Mutex::new(0),
                        cv: Condvar::new(),
                    }),
                );
            Some(RuntimeValue::from_i64_wrapping(id).raw().cast_signed())
        }
        "caml_ml_condition_wait" => {
            condition_wait_impl(param_int(params, 0), param_int(params, 1));
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_ml_condition_signal" | "caml_ml_condition_broadcast" => {
            let cond_opt = condvar_table()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&param_int(params, 0))
                .cloned();
            if let Some(cond) = cond_opt {
                let mut ep = cond
                    .epoch
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                *ep = ep.wrapping_add(1);
                drop(ep);
                if prim == "caml_ml_condition_signal" {
                    cond.cv.notify_one();
                } else {
                    cond.cv.notify_all();
                }
            }
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        _ => None,
    }
}

/// Atomically releases `mtx_id`, sleeps on `cond_id`, and re-locks `mtx_id`.
///
/// # Arguments
/// * `cond_id` - Registered `Condition.t` handle ID.
/// * `mtx_id` - Registered `Mutex.t` handle ID.
fn condition_wait_impl(cond_id: i64, mtx_id: i64) {
    let cond = lookup_condvar_or_raise(cond_id, "Condition.wait");
    let mtx = lookup_mutex_or_raise(mtx_id, "Condition.wait");
    let mut ep_guard = cond
        .epoch
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let start_ep = *ep_guard;
    mtx.unlock_current();
    // SAFETY: Release STW participation while sleeping on `Condvar`.
    unsafe { caml_release_runtime_system() };
    while *ep_guard == start_ep {
        ep_guard = cond
            .cv
            .wait(ep_guard)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
    }
    drop(ep_guard);
    mtx.lock_current();
    unsafe { caml_acquire_runtime_system() };
}

/// Evaluates a newly claimed inline `Forcing_tag (244)` `thunk` while keeping `target_lazy` rooted
/// in a stack [`CamlRootsBlock`], then completes `target_lazy` lock-free via `caml_modify` + atomic tag CAS.
///
/// # Arguments
/// * `thunk` - Claimed `unit -> 'a` closure [`RuntimeValue`].
/// * `target_lazy` - Claimed `Forcing_tag` block [`RuntimeValue`] (minor or major heap).
/// * `mode` - [`LazyForceMode`] (`CacheExceptions` or `UncachedExceptions`).
///
/// # Returns
/// Forced value word.
fn eval_claimed_lazy_thunk(
    thunk: RuntimeValue,
    target_lazy: RuntimeValue,
    mode: LazyForceMode,
) -> i64 {
    let ds = ensure_thread_domain_ptr();
    let mut rooted_lazy_raw = target_lazy.raw();
    // SAFETY: Linking `rooted_lazy_raw` into `local_roots` across `olang_rt_apply1` so any minor GC
    // or `Gc.compact` inside `thunk ()` updates `rooted_lazy_raw` in place.
    let eval_res = unsafe {
        let tbl_ptr: *mut u64 = &raw mut rooted_lazy_raw;
        let mut frame = CamlRootsBlock {
            next: (*ds).local_roots,
            ntables: 1,
            nitems: 1,
            tables: [
                AbiPtr64::from_mut_ptr(tbl_ptr),
                AbiPtr64::null(),
                AbiPtr64::null(),
                AbiPtr64::null(),
                AbiPtr64::null(),
            ],
        };
        (*ds).local_roots = AbiPtr64::from_mut_ptr(&raw mut frame);
        let out = catch_caml_exception(|| {
            let r = olang_rt_apply1(
                ds,
                thunk.raw().cast_signed(),
                RuntimeValue::UNIT.raw().cast_signed(),
            );
            RuntimeValue::from_raw(r.cast_unsigned())
        });
        (*ds).local_roots = frame.next;
        out
    };
    let live_lazy = RuntimeValue::from_raw(rooted_lazy_raw);

    match eval_res {
        ArchCatchOutcome::Returned(res_raw) => {
            let field0_ptr = or_raise_invalid_arg(live_lazy.as_block_ptr());
            // SAFETY: `caml_modify` applies Yuasa SATB + `DomainRefTable` recording if `live_lazy` is major and `res_raw` is young.
            unsafe {
                super::caml_modify(field0_ptr.cast(), res_raw.cast_signed());
                or_raise_invalid_arg(atomic_set_block_tag_preserving_color(
                    live_lazy,
                    BlockTag::Forward,
                ));
            }
            res_raw.cast_signed()
        }
        ArchCatchOutcome::Raised(exn_raw) => {
            let exn_rv = RuntimeValue::from_raw(exn_raw);
            match mode {
                LazyForceMode::UncachedExceptions => {
                    // SAFETY: Poisoning `live_lazy` inline to permanent `Undefined`.
                    or_raise_invalid_arg(unsafe { poison_lazy_inline_undefined(live_lazy) });
                    // SAFETY: Re-raising `exn_raw`.
                    unsafe { raise_raw_bucket_noreturn(exn_raw) }
                }
                LazyForceMode::CacheExceptions => {
                    let (wrapper, [post_lazy, post_exn]) =
                        or_raise_invalid_arg(alloc_young_rooted(2, 0, [live_lazy, exn_rv]));
                    let words = build_lazy_cached_exn_words(post_exn);
                    let f0_ptr = or_raise_invalid_arg(post_lazy.as_block_ptr());
                    // SAFETY: Initializing 2-word cached-exception wrapper and publishing via `caml_modify`.
                    unsafe {
                        write_block_words_unchecked(wrapper, &words);
                        super::caml_modify(f0_ptr.cast(), wrapper.raw().cast_signed());
                        raise_raw_bucket_noreturn(post_exn.raw())
                    }
                }
            }
        }
    }
}

/// Dispatches `Lazy` and `CamlinternalLazy` runtime primitives using inline lock-free atomic header
/// CAS (`Lazy_tag 246 -> Forcing_tag 244 -> Forward_tag 250`) and minor-nursery allocation.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// `Some(result_word)` if `prim` matches, else `None`.
fn dispatch_lazy_prim(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_lazy_make_block" => {
            let thunk = param_rv(params, 0);
            let (blk, [rooted_thunk]) =
                or_raise_invalid_arg(alloc_young_rooted(1, LAZY_TAG_BYTE, [thunk]));
            // SAFETY: `blk` was freshly allocated with 1 `Lazy_tag` payload word.
            unsafe { write_block_words_unchecked(blk, &[rooted_thunk.raw()]) };
            Some(blk.raw().cast_signed())
        }
        "caml_lazy_from_val" => {
            let v = param_rv(params, 0);
            if v.is_immediate() {
                return Some(v.raw().cast_signed());
            }
            // SAFETY: Checking if `v` needs `Forward_tag` wrapping (`Lazy_tag` / `Forcing_tag` / `Forward_tag`).
            let tag_b = or_raise_invalid_arg(unsafe { v.read_header() })
                .tag
                .to_byte();
            if matches!(tag_b, LAZY_TAG_BYTE | FORCING_TAG_BYTE | FORWARD_TAG_BYTE) {
                let (fwd, [rooted_v]) =
                    or_raise_invalid_arg(alloc_young_rooted(1, FORWARD_TAG_BYTE, [v]));
                // SAFETY: `fwd` was freshly allocated with 1 `Forward_tag` payload word.
                unsafe { write_block_words_unchecked(fwd, &[rooted_v.raw()]) };
                Some(fwd.raw().cast_signed())
            } else {
                Some(v.raw().cast_signed())
            }
        }
        "caml_lazy_is_val" => {
            let lv = param_rv(params, 0);
            let is_val = lv.is_immediate() || {
                // SAFETY: Reading header tag of `lv`.
                !matches!(
                    or_raise_invalid_arg(unsafe { lv.read_header() })
                        .tag
                        .to_byte(),
                    LAZY_TAG_BYTE | FORCING_TAG_BYTE
                )
            };
            Some(RuntimeValue::from_bool(is_val).raw().cast_signed())
        }
        "caml_lazy_force_block" | "caml_lazy_force_val_block" => {
            let mode = if prim == "caml_lazy_force_block" {
                LazyForceMode::CacheExceptions
            } else {
                LazyForceMode::UncachedExceptions
            };
            let undef_exn = param_rv(params, 0);
            let racy_exn = param_rv(params, 1);
            let lazy_blk = param_rv(params, 2);
            // SAFETY: `lazy_blk` is a live block or immediate.
            let target_lazy = or_raise_invalid_arg(unsafe { lazy_blk.shortcut_forward() });
            let dom_id = with_thread_domain(|tctx| tctx.state.domain_id_typed());
            // SAFETY: Lock-free inline atomic header CAS (`Lazy_tag 246 -> Forcing_tag 244`).
            let claim =
                or_raise_invalid_arg(unsafe { claim_lazy_inline_atomic(dom_id, target_lazy) });
            match claim {
                Ok(LazyEvalOutcome::Value(val)) => Some(val.raw().cast_signed()),
                Ok(LazyEvalOutcome::RaisedExn(exn)) => {
                    // SAFETY: Re-raising cached lazy exception.
                    unsafe { raise_raw_bucket_noreturn(exn.raw()) }
                }
                Ok(LazyEvalOutcome::UndefinedFault) => {
                    // SAFETY: Single-domain cycle or poisoned `force_val` raises `CamlinternalLazy.Undefined`.
                    unsafe { raise_raw_bucket_noreturn(undef_exn.raw()) }
                }
                Ok(LazyEvalOutcome::RacyLazyFault) => {
                    // SAFETY: Cross-domain unsynchronized contention raises `CamlinternalLazy.RacyLazy`.
                    unsafe { raise_raw_bucket_noreturn(racy_exn.raw()) }
                }
                Err(thunk) => Some(eval_claimed_lazy_thunk(thunk, target_lazy, mode)),
            }
        }
        _ => None,
    }
}

/// Allocates an inline `Lazy_tag` suspension block around `thunk_bits` in the minor nursery.
///
/// # Arguments
/// * `thunk_bits` - Closure `RuntimeValue` bits.
/// * `caller_sp` - Unused native stack pointer retained for caller ABI compatibility.
///
/// # Returns
/// Newly allocated `Lazy_tag` `RuntimeValue` bits.
pub(super) fn make_lazy_block_rt(thunk_bits: i64, caller_sp: usize) -> i64 {
    let _ = caller_sp;
    dispatch_lazy_prim("caml_lazy_make_block", &[thunk_bits])
        .unwrap_or(RuntimeValue::UNIT.raw().cast_signed())
}

/// Forces `lazy_bits` with full `Lazy_tag` / `Forcing_tag` / `Forward_tag` / `Undefined` / `RacyLazy` semantics.
///
/// # Arguments
/// * `lazy_bits` - Candidate `Lazy.t` suspension or evaluated `RuntimeValue` bits.
/// * `caller_sp` - Unused native stack pointer retained for caller ABI compatibility.
///
/// # Returns
/// Evaluated `RuntimeValue` bits.
pub(super) fn force_lazy_block_rt(lazy_bits: i64, caller_sp: usize) -> i64 {
    let _ = caller_sp;
    let rv = RuntimeValue::from_raw(lazy_bits.cast_unsigned());
    if rv.is_immediate() {
        return lazy_bits;
    }
    // SAFETY: `rv` is a live heap block.
    let target = or_raise_invalid_arg(unsafe { rv.shortcut_forward() });
    if target.is_immediate() {
        return target.raw().cast_signed();
    }
    // SAFETY: `target` is a live heap block.
    let hdr = or_raise_invalid_arg(unsafe { target.read_header() });
    if !matches!(hdr.tag.to_byte(), LAZY_TAG_BYTE | FORCING_TAG_BYTE) {
        return target.raw().cast_signed();
    }
    let ds = ensure_thread_domain_ptr();
    let mut rooted_target_raw = target.raw();
    // SAFETY: Rooting `rooted_target_raw` across `alloc_exn_packet_named` in case a peer domain runs STW minor GC.
    let (undef, racy, live_target) = unsafe {
        let tbl_ptr: *mut u64 = &raw mut rooted_target_raw;
        let mut frame = CamlRootsBlock {
            next: (*ds).local_roots,
            ntables: 1,
            nitems: 1,
            tables: [
                AbiPtr64::from_mut_ptr(tbl_ptr),
                AbiPtr64::null(),
                AbiPtr64::null(),
                AbiPtr64::null(),
                AbiPtr64::null(),
            ],
        };
        (*ds).local_roots = AbiPtr64::from_mut_ptr(&raw mut frame);
        let u_pkt = super::alloc_exn_packet_named("Undefined", &[])
            .raw()
            .cast_signed();
        (*ds).local_roots = frame.next;
        (u_pkt, u_pkt, rooted_target_raw.cast_signed())
    };
    let args = [undef, racy, live_target];
    dispatch_lazy_prim("caml_lazy_force_block", &args).unwrap_or(live_target)
}

/// Converts an inline `Weak.t` owner [`RuntimeValue`] into its [`WeakArrayId`].
///
/// # Arguments
/// * `owner` - Inline `Abstract_tag` `Weak.t` block [`RuntimeValue`].
///
/// # Returns
/// [`WeakArrayId`] wrapping `owner.raw()`.
#[inline]
const fn extract_weak_id(owner: RuntimeValue) -> WeakArrayId {
    WeakArrayId(owner.raw())
}

/// Converts an inline `Ephemeron` owner [`RuntimeValue`] into its [`EphemeronId`].
///
/// # Arguments
/// * `owner` - Inline `Abstract_tag` `Ephemeron` block [`RuntimeValue`].
///
/// # Returns
/// [`EphemeronId`] wrapping `owner.raw()`.
#[inline]
const fn extract_ephem_id(owner: RuntimeValue) -> EphemeronId {
    EphemeronId(owner.raw())
}

/// Records `slot_ptr` in the calling domain's [`crate::gc_minor::DomainRefTable`] if `val_opt` is a young block.
///
/// # Arguments
/// * `slot_ptr` - Inline `Weak` or `Ephemeron` `*mut u64` slot inside `MajorHeap`.
/// * `val_opt` - Newly stored optional [`RuntimeValue`].
fn note_inline_weak_or_ephem_slot_barrier(slot_ptr: *mut u64, val_opt: Option<RuntimeValue>) {
    if let Some(v) = val_opt
        && v.is_block()
    {
        with_thread_domain(|tctx| {
            if super::is_any_domain_young_block(&tctx.state, v) {
                tctx.remembered.insert(slot_ptr);
            }
        });
    }
}

/// Sets inline weak slot `(wid, idx)` to `target` with Yuasa SATB deletion shading and `DomainRefTable` recording.
///
/// # Arguments
/// * `wid` - Target [`WeakArrayId`].
/// * `idx` - Zero-based weak slot index.
/// * `target` - Replacement optional [`RuntimeValue`].
fn weak_set_with_barriers(wid: WeakArrayId, idx: usize, target: Option<RuntimeValue>) {
    let slot_ptr = with_global_inner(|inner| {
        let ptr = or_raise_invalid_arg(inner.major_heap.weak_raw_slot_ptr(wid, idx));
        if inner.major_heap.phase() == MajorGcPhase::Marking {
            // SAFETY: `ptr` is a validated inline weak slot in `MajorHeap`.
            let old_raw = unsafe { ptr.read() };
            if old_raw != crate::value::ephe_none_sentinel_raw() {
                // SAFETY: `old_raw` is a valid stored weak value shaded on Yuasa deletion.
                or_raise_invalid_arg(unsafe {
                    inner
                        .major_heap
                        .shade_value(RuntimeValue::from_raw(old_raw))
                });
            }
        }
        or_raise_invalid_arg(inner.major_heap.weak_set(wid, idx, target));
        ptr
    });
    note_inline_weak_or_ephem_slot_barrier(slot_ptr, target);
}

/// Sets inline ephemeron key `(eid, idx)` to `kv` with Yuasa SATB deletion shading and `DomainRefTable` recording.
///
/// # Arguments
/// * `eid` - Target [`EphemeronId`].
/// * `idx` - Zero-based key slot index.
/// * `kv` - Replacement optional key [`RuntimeValue`].
fn ephemeron_set_key_with_barriers(eid: EphemeronId, idx: usize, kv: Option<RuntimeValue>) {
    let slot_ptr = with_global_inner(|inner| {
        let ptr = or_raise_invalid_arg(inner.major_heap.ephemeron_key_slot_ptr(eid, idx));
        if inner.major_heap.phase() == MajorGcPhase::Marking {
            // SAFETY: `ptr` is a validated inline ephemeron key slot in `MajorHeap`.
            let old_raw = unsafe { ptr.read() };
            if old_raw != crate::value::ephe_none_sentinel_raw() {
                // SAFETY: `old_raw` is a valid stored key shaded on Yuasa deletion.
                or_raise_invalid_arg(unsafe {
                    inner
                        .major_heap
                        .shade_value(RuntimeValue::from_raw(old_raw))
                });
            }
        }
        or_raise_invalid_arg(inner.major_heap.ephemeron_set_key(eid, idx, kv));
        ptr
    });
    note_inline_weak_or_ephem_slot_barrier(slot_ptr, kv);
}

/// Sets inline ephemeron data `eid` to `dv` with Yuasa SATB deletion shading and `DomainRefTable` recording.
///
/// # Arguments
/// * `eid` - Target [`EphemeronId`].
/// * `dv` - Replacement optional data [`RuntimeValue`].
fn ephemeron_set_data_with_barriers(eid: EphemeronId, dv: Option<RuntimeValue>) {
    let slot_ptr = with_global_inner(|inner| {
        let ptr = or_raise_invalid_arg(inner.major_heap.ephemeron_data_slot_ptr(eid));
        if inner.major_heap.phase() == MajorGcPhase::Marking {
            // SAFETY: `ptr` is a validated inline ephemeron data slot in `MajorHeap`.
            let old_raw = unsafe { ptr.read() };
            if old_raw != crate::value::ephe_none_sentinel_raw() {
                // SAFETY: `old_raw` is a valid stored data value shaded on Yuasa deletion.
                or_raise_invalid_arg(unsafe {
                    inner
                        .major_heap
                        .shade_value(RuntimeValue::from_raw(old_raw))
                });
            }
        }
        or_raise_invalid_arg(inner.major_heap.ephemeron_set_data(eid, dv));
        ptr
    });
    note_inline_weak_or_ephem_slot_barrier(slot_ptr, dv);
}

/// Dispatches `Weak` (`caml_weak_*`) primitives without forcing synchronous minor GC.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// `Some(result_word)` if `prim` matches, else `None`.
fn dispatch_weak_prim(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_weak_create" => {
            let Ok(len) = usize::try_from(param_int(params, 0)) else {
                raise_named_with_rust_str("Invalid_argument", "Weak.create");
            };
            let (_, owner) =
                or_raise_invalid_arg(with_global_inner(|inner| inner.major_heap.weak_create(len)));
            Some(owner.raw().cast_signed())
        }
        "caml_weak_set" => {
            let wid = extract_weak_id(param_rv(params, 0));
            let idx = usize::try_from(param_int(params, 1).max(0)).unwrap_or(0);
            let target = decode_ocaml_option(param_rv(params, 2));
            weak_set_with_barriers(wid, idx, target);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_weak_get" | "caml_weak_get_copy" => {
            let wid = extract_weak_id(param_rv(params, 0));
            let idx = usize::try_from(param_int(params, 1).max(0)).unwrap_or(0);
            let got = with_global_inner(|inner| {
                // SAFETY: Reading weak slot `idx`.
                or_raise_invalid_arg(unsafe { inner.major_heap.weak_get(wid, idx) })
            });
            let out = if prim == "caml_weak_get_copy" {
                got.map(shallow_clone_value)
            } else {
                got
            };
            Some(encode_ocaml_option(out))
        }
        "caml_weak_check" => {
            let wid = extract_weak_id(param_rv(params, 0));
            let idx = usize::try_from(param_int(params, 1).max(0)).unwrap_or(0);
            let live = with_global_inner(|inner| {
                or_raise_invalid_arg(inner.major_heap.weak_check(wid, idx))
            });
            Some(RuntimeValue::from_bool(live).raw().cast_signed())
        }
        "caml_weak_blit" => {
            let src = extract_weak_id(param_rv(params, 0));
            let sofs = usize::try_from(param_int(params, 1).max(0)).unwrap_or(0);
            let dst = extract_weak_id(param_rv(params, 2));
            let dofs = usize::try_from(param_int(params, 3).max(0)).unwrap_or(0);
            let len = usize::try_from(param_int(params, 4).max(0)).unwrap_or(0);
            let copied: Vec<Option<RuntimeValue>> = with_global_inner(|inner| {
                let mut tmp = Vec::with_capacity(len);
                for i in 0..len {
                    // SAFETY: Validated weak handle `src`.
                    tmp.push(or_raise_invalid_arg(unsafe {
                        inner.major_heap.weak_get(src, sofs.saturating_add(i))
                    }));
                }
                tmp
            });
            for (i, val) in copied.into_iter().enumerate() {
                weak_set_with_barriers(dst, dofs.saturating_add(i), val);
            }
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        _ => None,
    }
}

/// Dispatches `Ephemeron` (`caml_ephemeron_*`) primitives without forcing synchronous minor GC.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// `Some(result_word)` if `prim` matches, else `None`.
fn dispatch_ephemeron_prim(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_ephemeron_create" => {
            let Ok(nkeys) = usize::try_from(param_int(params, 0)) else {
                raise_named_with_rust_str("Invalid_argument", "Ephemeron.create");
            };
            let (_, owner) = or_raise_invalid_arg(with_global_inner(|inner| {
                inner.major_heap.ephemeron_create(nkeys)
            }));
            Some(owner.raw().cast_signed())
        }
        "caml_ephemeron_set_key" | "caml_ephemeron_unset_key" => {
            let eid = extract_ephem_id(param_rv(params, 0));
            let idx = usize::try_from(param_int(params, 1).max(0)).unwrap_or(0);
            let kv = (prim == "caml_ephemeron_set_key").then(|| param_rv(params, 2));
            ephemeron_set_key_with_barriers(eid, idx, kv);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_ephemeron_get_key" | "caml_ephemeron_get_key_copy" => {
            let eid = extract_ephem_id(param_rv(params, 0));
            let idx = usize::try_from(param_int(params, 1).max(0)).unwrap_or(0);
            let got = with_global_inner(|inner| {
                // SAFETY: Reading ephemeron key `idx`.
                or_raise_invalid_arg(unsafe { inner.major_heap.ephemeron_get_key(eid, idx) })
            });
            let out = if prim == "caml_ephemeron_get_key_copy" {
                got.map(shallow_clone_value)
            } else {
                got
            };
            Some(encode_ocaml_option(out))
        }
        "caml_ephemeron_check_key" => {
            let eid = extract_ephem_id(param_rv(params, 0));
            let idx = usize::try_from(param_int(params, 1).max(0)).unwrap_or(0);
            let ok = with_global_inner(|inner| {
                or_raise_invalid_arg(inner.major_heap.ephemeron_check_key(eid, idx))
            });
            Some(RuntimeValue::from_bool(ok).raw().cast_signed())
        }
        "caml_ephemeron_blit_key" => Some(ephemeron_blit_key_impl(params)),
        "caml_ephemeron_set_data" | "caml_ephemeron_unset_data" => {
            let eid = extract_ephem_id(param_rv(params, 0));
            let dv = (prim == "caml_ephemeron_set_data").then(|| param_rv(params, 1));
            ephemeron_set_data_with_barriers(eid, dv);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_ephemeron_get_data" | "caml_ephemeron_get_data_copy" => {
            let eid = extract_ephem_id(param_rv(params, 0));
            let got = with_global_inner(|inner| {
                // SAFETY: Reading ephemeron data.
                or_raise_invalid_arg(unsafe { inner.major_heap.ephemeron_get_data(eid) })
            });
            let out = if prim == "caml_ephemeron_get_data_copy" {
                got.map(shallow_clone_value)
            } else {
                got
            };
            Some(encode_ocaml_option(out))
        }
        "caml_ephemeron_check_data" => {
            let eid = extract_ephem_id(param_rv(params, 0));
            let ok = with_global_inner(|inner| {
                or_raise_invalid_arg(inner.major_heap.ephemeron_check_data(eid))
            });
            Some(RuntimeValue::from_bool(ok).raw().cast_signed())
        }
        "caml_ephemeron_blit_data" => {
            let s = extract_ephem_id(param_rv(params, 0));
            let d = extract_ephem_id(param_rv(params, 1));
            let dv = with_global_inner(|inner| {
                // SAFETY: Copying ephemeron data slot.
                or_raise_invalid_arg(unsafe { inner.major_heap.ephemeron_get_data(s) })
            });
            ephemeron_set_data_with_barriers(d, dv);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        _ => None,
    }
}

/// Implements `caml_ephemeron_blit_key` with Yuasa SATB and `DomainRefTable` write barriers.
///
/// # Arguments
/// * `params` - `[src, src_ofs, dst, dst_ofs, len]` raw parameter slice.
///
/// # Returns
/// `Val_unit` word.
fn ephemeron_blit_key_impl(params: &[i64]) -> i64 {
    let s = extract_ephem_id(param_rv(params, 0));
    let sofs = usize::try_from(param_int(params, 1).max(0)).unwrap_or(0);
    let d = extract_ephem_id(param_rv(params, 2));
    let dofs = usize::try_from(param_int(params, 3).max(0)).unwrap_or(0);
    let len = usize::try_from(param_int(params, 4).max(0)).unwrap_or(0);
    let copied: Vec<Option<RuntimeValue>> = with_global_inner(|inner| {
        let mut tmp = Vec::with_capacity(len);
        for i in 0..len {
            // SAFETY: Reading source ephemeron key.
            tmp.push(or_raise_invalid_arg(unsafe {
                inner
                    .major_heap
                    .ephemeron_get_key(s, sofs.saturating_add(i))
            }));
        }
        tmp
    });
    for (i, k) in copied.into_iter().enumerate() {
        ephemeron_set_key_with_barriers(d, dofs.saturating_add(i), k);
    }
    RuntimeValue::UNIT.raw().cast_signed()
}

/// Registers a `Gc.finalise` or `Gc.finalise_last` callback on `params`.
///
/// # Arguments
/// * `prim` - `"caml_final_register"` or `"caml_final_register_called_without_value"`.
/// * `params` - `[callback_closure, target_block]` slice.
/// * `caller_sp` - Native stack pointer for young-to-major promotion.
///
/// # Returns
/// `Val_unit` word.
fn register_gc_finaliser_prim(prim: &str, params: &[i64], caller_sp: usize) -> i64 {
    let raw_cb = param_rv(params, 0);
    let raw_tgt = param_rv(params, 1);
    if raw_tgt.is_immediate() {
        raise_named_with_rust_str("Invalid_argument", "Gc.finalise");
    }
    let [cb, tgt] = ensure_promoted_to_major([raw_cb, raw_tgt], caller_sp);
    let token = NEXT_FINALISER_TOKEN.fetch_add(1, Ordering::Relaxed);
    let mut cb_pin = Box::new(cb.raw());
    let cb_pin_ptr = &raw mut *cb_pin;
    with_global_roots_write(|roots| {
        let _ = roots.register_global(cb_pin_ptr);
    });
    let reg_res = with_global_inner(|inner| {
        let cb_id = FinalizerCallbackId(token);
        let res = if prim == "caml_final_register" {
            inner.major_heap.register_finalise(cb_id, tgt)
        } else {
            inner.major_heap.register_finalise_last(cb_id, tgt)
        };
        if res.is_ok() {
            inner.finaliser_roots.insert(token, cb_pin);
            None
        } else {
            Some((res, cb_pin))
        }
    });
    if let Some((err_res, mut rejected_box)) = reg_res {
        let ptr = &raw mut *rejected_box;
        with_global_roots_write(|roots| {
            roots.remove_global(ptr);
        });
        drop(rejected_box);
        or_raise_invalid_arg(err_res);
    }
    RuntimeValue::UNIT.raw().cast_signed()
}

/// Dispatches `Gc.ramp_up` and `Gc.ramp_down` (`caml_gc_ramp_*`) primitives.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// `Some(result_word)` if `prim` matches, else `None`.
fn dispatch_gc_ramp_prim(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_gc_ramp_up_begin" => {
            let base = with_global_inner(|inner| inner.major_heap.begin_ramp_up());
            let base_i64 = i64::try_from(base).unwrap_or(i64::MAX >> 1);
            Some(
                RuntimeValue::from_i64_wrapping(base_i64)
                    .raw()
                    .cast_signed(),
            )
        }
        "caml_gc_ramp_up_end" => {
            let start = u64::try_from(param_int(params, 0).max(0)).unwrap_or(0);
            let delta = with_global_inner(|inner| inner.major_heap.end_ramp_up(start));
            let delta_i64 = i64::try_from(delta).unwrap_or(i64::MAX >> 1);
            Some(
                RuntimeValue::from_i64_wrapping(delta_i64)
                    .raw()
                    .cast_signed(),
            )
        }
        "caml_gc_ramp_down" => {
            let words = usize::try_from(param_int(params, 0).max(0)).unwrap_or(0);
            with_global_inner(|inner| inner.major_heap.ramp_down(words));
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        _ => None,
    }
}

/// Dispatches `Gc` collection, ramp-up/down, finaliser, and `Memprof` primitives.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
/// * `caller_sp` - Approximate caller stack pointer for GC scanning.
///
/// # Returns
/// `Some(result_word)` if `prim` matches, else `None`.
fn dispatch_gc_cycle_and_finaliser_prim(
    prim: &str,
    params: &[i64],
    caller_sp: usize,
) -> Option<i64> {
    if let Some(ramp_res) = dispatch_gc_ramp_prim(prim, params) {
        return Some(ramp_res);
    }
    match prim {
        "caml_gc_minor" => {
            or_raise_invalid_arg(run_minor_gc_coordinated(caller_sp));
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_gc_major" => {
            run_finish_current_major_cycle(caller_sp);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_gc_full_major" => {
            with_global_inner(|inner| inner.major_heap.note_forced_major_collection());
            run_full_major_gc_cycle(caller_sp);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_gc_compaction" => {
            run_evacuating_compaction_cycle(caller_sp);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_gc_major_slice" | "caml_gc_major_slice_mode" => {
            let budget = usize::try_from(param_int(params, 0).max(0)).unwrap_or(0);
            let mode = if prim == "caml_gc_major_slice_mode" {
                match param_int(params, 1) {
                    1 => MajorSliceMode::SweepOnly {
                        work_budget: budget,
                    },
                    2 => MajorSliceMode::Idle {
                        work_budget: budget,
                    },
                    _ => MajorSliceMode::Standard {
                        work_budget: budget,
                    },
                }
            } else {
                MajorSliceMode::Standard {
                    work_budget: budget,
                }
            };
            let rem = run_major_slice_concurrent(caller_sp, mode);
            let rem_i64 = i64::try_from(rem).unwrap_or(i64::MAX >> 1);
            Some(RuntimeValue::from_i64_wrapping(rem_i64).raw().cast_signed())
        }
        "caml_final_register" | "caml_final_register_called_without_value" => {
            Some(register_gc_finaliser_prim(prim, params, caller_sp))
        }
        "caml_pin_immortal_const" => {
            let raw = param_rv(params, 0);
            let [promoted] = ensure_promoted_to_major([raw], caller_sp);
            let token = NEXT_FINALISER_TOKEN.fetch_add(1, Ordering::Relaxed);
            let mut pin = Box::new(promoted.raw());
            let pin_ptr = &raw mut *pin;
            with_global_roots_write(|roots| {
                let _ = roots.register_global(pin_ptr);
            });
            with_global_inner(|inner| {
                inner.finaliser_roots.insert(token, pin);
            });
            Some(promoted.raw().cast_signed())
        }
        "caml_final_release" => {
            FINALISER_RUNNING_GUARD.store(false, Ordering::Release);
            drain_and_run_finalisers();
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        p if p.starts_with("caml_eventlog_") => {
            super::program_entry::try_dispatch_optional_runtime_events_prim(prim, params)
        }
        "caml_gc_set" => Some(super::memprof::handle_caml_gc_set(params)),
        "caml_memprof_start" => Some(super::memprof::handle_caml_memprof_start(params)),
        "caml_memprof_stop" => Some(super::memprof::handle_caml_memprof_stop()),
        "caml_memprof_stop_checked" => Some(super::memprof::handle_caml_memprof_stop_checked()),
        "caml_memprof_discard" => Some(super::memprof::handle_caml_memprof_discard(params)),
        _ => None,
    }
}

/// Sums `(minor_words, promoted_words, minor_collections)` across all currently attached domains
/// plus previously retired secondary domains.
///
/// # Returns
/// Cumulative `(minor_words, promoted_words, minor_collections)` tuple.
#[must_use]
fn aggregate_process_minor_counters() -> (u64, u64, u64) {
    let (mut min_w, mut prom_w, mut min_c) = super::memprof::retired_domain_minor_totals();
    with_all_thread_domains(|domains| {
        for dom in domains.iter() {
            min_w = min_w.saturating_add(dom.minor_stats.effective_minor_words(&dom.state));
            prom_w = prom_w.saturating_add(dom.minor_stats.promoted_words);
            min_c = min_c.saturating_add(dom.minor_stats.minor_collections);
        }
    });
    (min_w, prom_w, min_c)
}

/// Dispatches `Gc` statistics, `Gc.control`, and OCaml 5.5 `Gc.Tweak` primitives.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
/// * `caller_sp` - Approximate caller stack pointer for stack-size accounting.
///
/// # Returns
/// `Some(result_word)` if `prim` matches, else `None`.
fn dispatch_gc_stats_prim(prim: &str, params: &[i64], caller_sp: usize) -> Option<i64> {
    match prim {
        "caml_get_minor_free" => {
            let free = with_thread_domain(|tctx| {
                let yp = tctx.state.young_ptr.addr();
                let ys = tctx.state.young_start.addr();
                i64::try_from(yp.saturating_sub(ys) / 8).unwrap_or(0)
            });
            Some(RuntimeValue::from_i64_wrapping(free).raw().cast_signed())
        }
        "caml_gc_minor_words" => {
            let (min_w, _, _) = aggregate_process_minor_counters();
            let mw = super::memprof::u64_to_f64(min_w);
            let b =
                or_raise_invalid_arg(with_global_inner(|inner| inner.major_heap.alloc_double(mw)));
            Some(b.raw().cast_signed())
        }
        "caml_gc_counters" => {
            poll_current_domain_stw_if_attached();
            let (min_w, prom_w, _) = aggregate_process_minor_counters();
            with_all_thread_domains(|domains| {
                with_global_inner_no_poll(|inner| {
                    for dom in domains.iter_mut() {
                        inner
                            .major_heap
                            .flush_domain_cache_stats(&mut dom.state.major_slab_cache);
                    }
                });
            });
            let tup = with_global_inner(|inner| -> OlangResult<RuntimeValue> {
                let min_f = super::memprof::u64_to_f64(min_w);
                let prom_f = super::memprof::u64_to_f64(prom_w);
                let maj_f =
                    super::memprof::u64_to_f64(inner.major_heap.stats().major_allocated_words);
                let f0 = inner.major_heap.alloc_double(min_f)?;
                let f1 = inner.major_heap.alloc_double(prom_f)?;
                let f2 = inner.major_heap.alloc_double(maj_f)?;
                let (tag0, unit) = (BlockTag::Structured(0), RuntimeValue::UNIT.raw());
                let blk = inner
                    .major_heap
                    .alloc_shr(Wosize::new(3)?, tag0, unit, None)?;
                // SAFETY: `blk` has 3 words.
                unsafe { write_block_words_unchecked(blk, &[f0.raw(), f1.raw(), f2.raw()]) };
                Ok(blk)
            });
            Some(or_raise_invalid_arg(tup).raw().cast_signed())
        }
        "caml_gc_stat" => Some(build_exact_gc_stat_record(caller_sp)),
        "caml_gc_quick_stat" => Some(build_cached_gc_quick_stat_record(caller_sp)),
        "caml_gc_get" => Some(super::memprof::handle_caml_gc_get()),
        "caml_gc_tweak_set" => Some(super::memprof::handle_caml_gc_tweak_set(params)),
        "caml_gc_tweak_get" => Some(super::memprof::handle_caml_gc_tweak_get(params)),
        "caml_gc_tweak_list_active" => Some(super::memprof::handle_caml_gc_tweak_list_active()),
        _ => None,
    }
}

/// Allocates and initializes an 18-field OCaml 5.5 `Gc.stat` record from `(min_w, prom_w, min_cols)`,
/// `snap`, and `(stack_size, live_stacks_words)`.
///
/// # Arguments
/// * `minor_counters` - `(minor_words, promoted_words, minor_collections)` tuple.
/// * `snap` - [`GcHeapStatSnapshot`] metrics.
/// * `stack_size` - Active fiber stack size in words on the calling domain.
/// * `live_stacks_words` - OCaml 5.5 cumulative live fiber/continuation stack words.
///
/// # Returns
/// Tagged OCaml pointer to the 18-field `Gc.stat` block.
fn alloc_gc_stat_record_from_snapshot(
    minor_counters: (u64, u64, u64),
    snap: GcHeapStatSnapshot,
    stack_size: usize,
    live_stacks_words: usize,
) -> i64 {
    let (min_w, prom_w, min_cols) = minor_counters;
    let dtag = BlockTag::Double.to_byte();
    let (f_min, _) = or_raise_invalid_arg(alloc_young_rooted(1, dtag, [RuntimeValue::UNIT]));
    // SAFETY: `f_min` is a 1-word `Double_tag` block.
    unsafe { write_block_words_unchecked(f_min, &[super::memprof::u64_to_f64(min_w).to_bits()]) };
    let (f_prom, [f_min]) = or_raise_invalid_arg(alloc_young_rooted(1, dtag, [f_min]));
    // SAFETY: `f_prom` is a 1-word `Double_tag` block.
    unsafe { write_block_words_unchecked(f_prom, &[super::memprof::u64_to_f64(prom_w).to_bits()]) };
    let (f_maj, [f_min, f_prom]) =
        or_raise_invalid_arg(alloc_young_rooted(1, dtag, [f_min, f_prom]));
    // SAFETY: `f_maj` is a 1-word `Double_tag` block.
    unsafe {
        write_block_words_unchecked(
            f_maj,
            &[super::memprof::u64_to_f64(snap.major_allocated_words).to_bits()],
        );
    }
    let (blk, [f_min, f_prom, f_maj]) =
        or_raise_invalid_arg(alloc_young_rooted(18, 0, [f_min, f_prom, f_maj]));
    let tag_u64 =
        |u: u64| RuntimeValue::from_i64_wrapping(i64::try_from(u).unwrap_or(i64::MAX >> 1)).raw();
    let tag_us =
        |u: usize| RuntimeValue::from_i64_wrapping(i64::try_from(u).unwrap_or(i64::MAX >> 1)).raw();
    let words = [
        f_min.raw(),
        f_prom.raw(),
        f_maj.raw(),
        tag_u64(min_cols),
        tag_u64(snap.major_collections),
        tag_us(snap.heap_words),
        tag_us(snap.heap_chunks),
        tag_us(snap.live_words),
        tag_us(snap.live_blocks),
        tag_us(snap.free_words),
        tag_us(snap.free_blocks),
        tag_us(snap.largest_free),
        tag_us(snap.fragments),
        tag_u64(snap.compactions),
        tag_us(snap.top_heap_words),
        tag_us(stack_size),
        tag_u64(snap.forced_major_collections),
        tag_us(live_stacks_words),
    ];
    // SAFETY: `blk` was freshly allocated with 18 payload words matching OCaml 5.5 `Gc.stat`.
    unsafe { write_block_words_unchecked(blk, &words) };
    blk.raw().cast_signed()
}

/// Scans all `BiBOP` slabs, large blocks, and domain fiber stacks to compute exact `Gc.stat ()`
/// and refreshes [`CACHED_QUICK_STAT`].
///
/// # Arguments
/// * `caller_sp` - Calling domain stack pointer.
///
/// # Returns
/// Tagged OCaml heap pointer to the 18-field `Gc.stat` record.
fn build_exact_gc_stat_record(caller_sp: usize) -> i64 {
    poll_current_domain_stw_if_attached();
    let leader_dom = with_thread_domain(|tctx| tctx.state.domain_id_typed());
    let minor_counters = aggregate_process_minor_counters();
    with_all_thread_domains(|domains| {
        with_global_inner_no_poll(|inner| {
            for dom in domains.iter_mut() {
                inner
                    .major_heap
                    .flush_domain_cache_stats(&mut dom.state.major_slab_cache);
            }
            refresh_quick_stat_locked(domains, leader_dom, caller_sp, &mut inner.major_heap);
        });
    });
    let (snap, stack_sz, live_stacks) = CACHED_QUICK_STAT.load_snapshot();
    alloc_gc_stat_record_from_snapshot(minor_counters, snap, stack_sz, live_stacks)
}

/// Builds the 18-field `Gc.quick_stat ()` record in $O(1)$ lock-free time from [`CACHED_QUICK_STAT`].
///
/// # Arguments
/// * `caller_sp` - Calling domain stack pointer (used only on first uninitialized cold call).
///
/// # Returns
/// Tagged OCaml heap pointer to the 18-field `Gc.stat` record.
fn build_cached_gc_quick_stat_record(caller_sp: usize) -> i64 {
    if !CACHED_QUICK_STAT.initialized.load(Ordering::Acquire) {
        return build_exact_gc_stat_record(caller_sp);
    }
    let minor_counters = aggregate_process_minor_counters();
    let (snap, stack_sz, live_stacks) = CACHED_QUICK_STAT.load_snapshot();
    alloc_gc_stat_record_from_snapshot(minor_counters, snap, stack_sz, live_stacks)
}

/// Dispatches optional `Sys` environment query primitives (`caml_sys_unsafe_getenv_opt`).
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// `Some(result_word)` if `prim` matches, else `None`.
fn dispatch_sys_env_prim(prim: &str, params: &[i64]) -> Option<i64> {
    if prim != "caml_sys_unsafe_getenv_opt" {
        return None;
    }
    // SAFETY: Reading env var name from `String_tag`.
    let key_b = or_raise_invalid_arg(unsafe { param_rv(params, 0).string_bytes() }).to_vec();
    let key = String::from_utf8_lossy(&key_b);
    let opt = std::env::var(key.as_ref()).ok().map(|v| {
        or_raise_invalid_arg(with_global_inner(|inner| {
            inner.major_heap.alloc_string(v.as_bytes())
        }))
    });
    Some(encode_ocaml_option(opt))
}

/// Dispatches `Callback`, filesystem-query `Sys`, and `Printexc` primitives.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// `Some(result_word)` if `prim` matches, else `None`.
fn dispatch_sys_misc_prim(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_register_named_value" => {
            let name_rv = param_rv(params, 0);
            let val_rv = param_rv(params, 1);
            // SAFETY: `name_rv` is a live `String_tag` block.
            let bytes = or_raise_invalid_arg(unsafe { name_rv.string_bytes() }).to_vec();
            let name = String::from_utf8_lossy(&bytes).into_owned();
            let [vp] = ensure_promoted_to_major([val_rv], (&raw const val_rv).addr());
            register_named_value_rust(&name, vp);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_sys_random_seed" => {
            let nanos = active_wasm_host_io_port().map_or_else(
                || {
                    SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map_or(0x5A5A_5A5A_i64, |d| {
                            i64::try_from(d.as_nanos() & 0x3FFF_FFFF_FFFF_FFFF).unwrap_or(1)
                        })
                },
                |host_io| i64::try_from(host_io.random_u64() & 0x3FFF_FFFF_FFFF_FFFF).unwrap_or(1),
            );
            let arr = or_raise_invalid_arg(with_global_inner(|inner| {
                inner.major_heap.alloc_shr(
                    Wosize::new(1)?,
                    BlockTag::Structured(0),
                    RuntimeValue::from_i64_wrapping(nanos).raw(),
                    None,
                )
            }));
            Some(arr.raw().cast_signed())
        }
        "caml_sys_is_directory" | "caml_sys_is_regular_file" => {
            // SAFETY: Reading path string.
            let pb = or_raise_invalid_arg(unsafe { param_rv(params, 0).string_bytes() }).to_vec();
            let path = std::path::Path::new(std::str::from_utf8(&pb).unwrap_or(""));
            let res = if prim == "caml_sys_is_directory" {
                path.is_dir()
            } else {
                path.is_file()
            };
            Some(RuntimeValue::from_bool(res).raw().cast_signed())
        }
        "caml_sys_time" => {
            let secs = query_process_cpu_time_seconds();
            let b = or_raise_invalid_arg(with_global_inner(|inner| {
                inner.major_heap.alloc_double(secs)
            }));
            Some(b.raw().cast_signed())
        }
        "caml_unix_gettimeofday" => {
            let secs = active_wasm_host_io_port().map_or_else(
                || {
                    SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .unwrap_or_default()
                        .as_secs_f64()
                },
                |host_io| host_io.clock_seconds_f64(),
            );
            let b = or_raise_invalid_arg(with_global_inner(|inner| {
                inner.major_heap.alloc_double(secs)
            }));
            Some(b.raw().cast_signed())
        }
        "caml_runtime_variant" => {
            let s = or_raise_invalid_arg(with_global_inner(|inner| {
                inner.major_heap.alloc_string(b"")
            }));
            Some(s.raw().cast_signed())
        }
        "caml_runtime_parameters" => {
            let (bt, min_w, maj_i, sp_o, verb) = with_thread_domain(|tctx| {
                let verb = with_global_inner(|inn| inn.gc_control.map_or(0, |c| c.verbose));
                (
                    u8::from(tctx.backtrace_enabled),
                    tctx.runparam.minor_heap.words(),
                    tctx.runparam.major_slice.value(),
                    tctx.runparam.space_overhead.percent(),
                    verb,
                )
            });
            let formatted = format!("b={bt},s={min_w},i={maj_i},o={sp_o},v={verb}");
            let s = or_raise_invalid_arg(with_global_inner(|inner| {
                inner.major_heap.alloc_string(formatted.as_bytes())
            }));
            Some(s.raw().cast_signed())
        }
        "caml_install_signal_handler" => {
            let sp_anchor: u64 = 0;
            Some(super::signals::handle_caml_install_signal_handler(
                params,
                (&raw const sp_anchor).addr(),
            ))
        }
        _ => dispatch_warnings_and_backtrace_prim(prim, params),
    }
}

/// Dispatches runtime-warning toggles and `Printexc` backtrace primitives.
///
/// # Arguments
/// * `prim` - C primitive symbol name.
/// * `params` - Raw `i64` parameter slice.
///
/// # Returns
/// `Some(result_word)` if `prim` matches, else `None`.
fn dispatch_warnings_and_backtrace_prim(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_sys_enable_runtime_warnings" | "caml_ml_enable_runtime_warnings" => {
            let enable = param_rv(params, 0) != RuntimeValue::FALSE;
            RUNTIME_WARNINGS_ENABLED.store(enable, Ordering::Release);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_sys_runtime_warnings_enabled" | "caml_ml_runtime_warnings_enabled" => {
            let enabled = RUNTIME_WARNINGS_ENABLED.load(Ordering::Acquire);
            Some(RuntimeValue::from_bool(enabled).raw().cast_signed())
        }
        "caml_record_backtrace" => Some(super::backtrace::handle_caml_record_backtrace(params)),
        "caml_backtrace_status" => Some(super::backtrace::handle_caml_backtrace_status()),
        "caml_get_exception_raw_backtrace" => {
            Some(super::backtrace::handle_caml_get_exception_raw_backtrace())
        }
        "caml_get_current_callstack" => {
            Some(super::backtrace::handle_caml_get_current_callstack(params))
        }
        "caml_resolve_raw_backtrace_slot" => Some(
            super::backtrace::handle_caml_resolve_raw_backtrace_slot(params),
        ),
        _ => None,
    }
}

/// Queries cumulative user + system CPU time consumed by the current process in seconds (`Sys.time`).
///
/// # Returns
/// Process CPU time in seconds (`getrusage(RUSAGE_SELF)` on Unix).
#[must_use]
fn query_process_cpu_time_seconds() -> f64 {
    if let Some(host_io) = active_wasm_host_io_port() {
        return host_io.clock_seconds_f64();
    }
    #[cfg(unix)]
    {
        // SAFETY: `libc::rusage` is a plain-old-data C struct safe to zero-initialize and pass to `getrusage`.
        let mut usage: libc::rusage = unsafe { core::mem::zeroed() };
        // SAFETY: `getrusage(RUSAGE_SELF, &mut usage)` is thread-safe and writes into `usage`.
        let _ = unsafe { libc::getrusage(libc::RUSAGE_SELF, &raw mut usage) };
        let user_whole = super::memprof::u64_to_f64(usage.ru_utime.tv_sec.max(0).cast_unsigned());
        let user_micros =
            f64::from(u32::try_from(usage.ru_utime.tv_usec.max(0)).unwrap_or(0)) * 1.0e-6;
        let sys_whole = super::memprof::u64_to_f64(usage.ru_stime.tv_sec.max(0).cast_unsigned());
        let sys_micros =
            f64::from(u32::try_from(usage.ru_stime.tv_usec.max(0)).unwrap_or(0)) * 1.0e-6;
        (user_whole + user_micros) + (sys_whole + sys_micros)
    }
    #[cfg(not(unix))]
    {
        0.0
    }
}
