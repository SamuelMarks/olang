// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Multicore `Domain`/`DLS`/`Mutex`/`Condition`, `Lazy`/`Weak`/`Ephemeron`/`Gc`/`finalise`,
//! `Array`/`Obj`/`Sys`, and exact `%gc_frame` native stack root scanning for `olang-rt`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{JoinHandle, ThreadId};
use std::time::{SystemTime, UNIX_EPOCH};

use olang_error::OlangResult;
use olang_types::ocaml_abi::{BlockTag, OcamlInt63, Wosize};

use crate::arch::ArchCatchOutcome;
use crate::domain::{AbiPtr64, CamlRootsBlock, DomainOutcome};
use crate::frametable::StackMapArch;
use crate::gc_major::{
    EphemeronId, FinalizerCallbackId, LazyEvalOutcome, LazyForceMode, MajorHeap, MajorSliceMode,
    RunnableFinalizer, WeakArrayId,
};
use crate::gc_minor::{
    FrametableRegistry, MinorPromotionSink, MinorRootBundle, collect_minor_with_sink,
    is_young_block,
};
#[cfg(not(target_family = "wasm"))]
use crate::gc_minor::{
    GlobalRootSet, collect_minor_with_stackmaps, collect_minor_with_stackmaps_and_sink,
};
use crate::gc_slab::DomainMajorSlabCache;
use crate::marshal::alloc_boxed_nativeint;
use crate::ports::{
    DomainThreadingSupport, HostMemoryPort, SINGLE_THREADED_WASM_SPAWN_ERR,
    active_domain_threading_support, active_wasm_host_io_port,
};
use crate::value::{CONT_TAG_BYTE, DecodedHeader, FORWARD_TAG_BYTE, LAZY_TAG_BYTE, RuntimeValue};

#[cfg(not(target_family = "wasm"))]
use super::GlobalFfiInner;
use super::{
    AllocTarget, StackFirstBuf, ThreadDomainContext, active_thread_domain_count,
    alloc_block_internal, allocate_fresh_domain_id, attach_thread_domain_with_id,
    caml_acquire_runtime_system, caml_release_runtime_system, catch_caml_exception,
    detach_current_thread_domain, ensure_thread_domain_ptr,
    fiber_engine::dispatch_effect_stdlib_prim, global_runtime, or_raise_invalid_arg,
    raise_named_with_rust_str, raise_raw_bucket_noreturn, register_named_value_rust,
    runtime_ops::olang_rt_apply1, with_gc_roots_and_frametables,
    with_gc_roots_frametables_and_inner, with_global_inner, with_global_roots_write,
    with_thread_domain, write_block_words_unchecked,
};

/// Monotonic identifier generator for OS mutexes, condition variables, and spawned domains.
static NEXT_SYNC_HANDLE_ID: AtomicI64 = AtomicI64::new(1);

/// Safe error-checking OS mutex (`PTHREAD_MUTEX_ERRORCHECK` semantics) backing `Mutex.t`.
struct ManagedMutex {
    /// Current lock holder (`None` when unlocked, `Some(tid)` when held by `tid`).
    owner: Mutex<Option<ThreadId>>,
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
        let me = std::thread::current().id();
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
        let me = std::thread::current().id();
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
        let me = std::thread::current().id();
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
/// domain's thread-local [`DomainMajorSlabCache`] without locking [`GlobalFfiInner`], synchronizing
/// with [`MajorHeap`] **only** when claiming a fresh `32 KiB` slab or promoting blocks `> 128` words.
struct ConcurrentSlabPromotionSink;

impl MinorPromotionSink for ConcurrentSlabPromotionSink {
    fn alloc_promoted_block(
        &mut self,
        cache: &mut DomainMajorSlabCache,
        wosize: Wosize,
        tag: BlockTag,
    ) -> OlangResult<RuntimeValue> {
        // SAFETY: `GlobalFfiInner::major_heap` sweeps exclusively inside `run_full_major_gc_cycle`
        // after releasing domain slabs at single-domain STW.
        if let Some(fast_val) = unsafe { cache.try_alloc_local_fast(wosize, tag, 0)? } {
            return Ok(fast_val);
        }
        with_global_inner(|inner| {
            inner
                .major_heap
                .alloc_shr_with_domain_cache(cache, wosize, tag, 0)
        })
    }

    unsafe fn shade_if_marking(&mut self, _child: RuntimeValue) -> OlangResult<()> {
        Ok(())
    }
}

/// Scans only scannable `MajorHeap` blocks allocated directly via `alloc_shr` since the last GC
/// for unbarriered young fields (`oml.store_init` on `> 256`-word blocks or `[%atomic.loc]`).
///
/// # Arguments
/// * `state` - Promoting domain's [`crate::domain::CamlDomainState`].
/// * `dirty_blocks` - Drained raw addresses from [`MajorHeap::take_dirty_direct_shr_blocks`].
/// * `out` - Stack-first destination root-slot pointer accumulator.
fn collect_dirty_direct_shr_young_slots<const S: usize>(
    state: &crate::domain::CamlDomainState,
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
            if is_young_block(state, RuntimeValue::from_raw(word)) {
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
/// # Errors
/// Returns [`olang_error::OlangError`] if minor-to-major promotion fails.
pub(super) fn promote_domain_minor_auto(
    tctx: &mut ThreadDomainContext,
    caller_sp: usize,
) -> OlangResult<()> {
    if tctx.state.young_ptr == tctx.state.young_end {
        tctx.remembered.clear();
        tctx.minor_stats.minor_collections = tctx.minor_stats.minor_collections.saturating_add(1);
        return Ok(());
    }
    let (has_stackmaps, exact_shadow) = with_gc_roots_and_frametables(|_, ft| {
        (ft.has_llvm_stackmaps(), ft.is_exact_shadow_stack_mode())
    });
    if has_stackmaps || exact_shadow {
        let dirty = take_dirty_shr_if_needed();
        with_gc_roots_and_frametables(|global_roots, frametables| {
            let mut ranges = StackFirstBuf::<(usize, usize), 4>::new((0, 0));
            let mut extra_slots = StackFirstBuf::<*mut u64, 16>::new(core::ptr::null_mut());
            let mut saved_chains =
                StackFirstBuf::<*mut CamlRootsBlock, 4>::new(core::ptr::null_mut());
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
            extra_slots.push(&raw mut *tctx.dls_state);
            for &chain in saved_chains.as_slice() {
                // SAFETY: `chain` was saved from a valid fiber's `CamlDomainState::local_roots`.
                unsafe {
                    collect_caml_roots_chain_slots_with(chain, |slot| extra_slots.push(slot));
                };
            }
            if !dirty.is_empty() {
                collect_dirty_direct_shr_young_slots(&tctx.state, &dirty, &mut extra_slots);
            }
            let mut bundle = MinorRootBundle {
                frametables,
                fiber_stacks: &[],
                globals: global_roots,
                remembered_set: &mut tctx.remembered,
                extra_root_slots: extra_slots.as_slice(),
            };
            let mut sink = ConcurrentSlabPromotionSink;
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
                // SAFETY: Under `ExactShadowStackActive`, all live mutator roots are registered in
                // `local_roots`, suspended fiber `saved_chains`/handler slots, `dls_state`, `globals`,
                // `remembered_set`, and `dirty` direct-`alloc_shr` blocks.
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
    }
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

    extra_slots.push(&raw mut *tctx.dls_state);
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

/// Discovers all `Cont_tag` continuation IDs transitively reachable from `seed_slots` in
/// `major_heap`, appending each newly reached continuation's suspended fiber stack & handler slots
/// to `seed_slots` until fixed-point convergence.
///
/// # Arguments
/// * `tctx` - Active [`ThreadDomainContext`].
/// * `major_heap` - Shared [`MajorHeap`].
/// * `frametables` - [`FrametableRegistry`] indexing `.llvm_stackmaps` return PCs.
/// * `seed_slots` - Root slot worklist extended with reachable continuation roots.
///
/// # Returns
/// Set of transitively reachable continuation IDs.
fn expand_reachable_continuations_fixed_point(
    tctx: &mut ThreadDomainContext,
    major_heap: &MajorHeap<HostMemoryPort>,
    frametables: &FrametableRegistry,
    seed_slots: &mut Vec<*mut u64>,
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
            if let Some((range_opt, h_slots, l_chain)) =
                tctx.hw_fibers.continuation_gc_scan_data(cid)
            {
                let _ = reached_conts.insert(cid);
                seed_slots.extend(h_slots);
                if !l_chain.is_null() {
                    // SAFETY: `l_chain` is the suspended fiber's saved `CAMLparam` chain.
                    unsafe { collect_caml_roots_chain_slots(l_chain, seed_slots) };
                }
                #[cfg(target_family = "wasm")]
                let _ = (range_opt, frametables, arch);
                #[cfg(not(target_family = "wasm"))]
                if let Some(r) = range_opt {
                    if frametables.has_llvm_stackmaps() {
                        let mut unused_derived = Vec::new();
                        // SAFETY: `r` is the pinned stack range of unconsumed continuation `cid`.
                        unsafe {
                            frametables.walk_native_stack_ranges(
                                &[r],
                                arch,
                                seed_slots,
                                &mut unused_derived,
                            );
                        }
                    } else if !frametables.is_exact_shadow_stack_mode() {
                        let s = scan_native_stack_ranges(&[r], |w| major_heap.has_block_raw(w));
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

/// Runs a complete major GC cycle (`Gc.full_major` / `Gc.major` / `Gc.compact`), sweeping dead
/// blocks, clearing dead `Weak`/`Ephemeron` entries, releasing unreachable fibers, and invoking
/// queued `Gc.finalise` and `Gc.finalise_last` callbacks.
///
/// # Arguments
/// * `caller_sp` - Approximate caller stack pointer for root scanning.
pub(super) fn run_full_major_gc_cycle(caller_sp: usize) {
    let runnable = with_thread_domain(|tctx| {
        or_raise_invalid_arg(promote_domain_minor_auto(tctx, caller_sp));
        if active_thread_domain_count() > 1 {
            return Vec::new();
        }
        with_gc_roots_frametables_and_inner(|global_roots, frametables, inner| {
            inner.invalidate_inline_method_caches();
            inner
                .major_heap
                .release_domain_slabs(&mut tctx.state.major_slab_cache);
            let (mut ranges, mut root_slots, mut saved_chains) =
                tctx.hw_fibers.active_and_parent_gc_scan_data(caller_sp);
            root_slots.push(&raw mut *tctx.dls_state);
            global_roots.collect_slots(&mut root_slots);
            saved_chains.push(tctx.state.local_roots.as_mut_ptr());
            for chain in saved_chains {
                // SAFETY: Valid `CAMLparam` / `%gc_frame` root chains on active/parent stacks.
                unsafe { collect_caml_roots_chain_slots(chain, &mut root_slots) };
            }
            #[cfg(target_family = "wasm")]
            let _ = &mut ranges;
            #[cfg(not(target_family = "wasm"))]
            if frametables.has_llvm_stackmaps() {
                let mut unused_derived = Vec::new();
                // SAFETY: `ranges` are the active and parent-handler stacks on this domain.
                unsafe {
                    maybe_narrow_active_range(frametables, &mut ranges);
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
                root_slots.extend(stack_slots);
            }

            let live_conts = expand_reachable_continuations_fixed_point(
                tctx,
                &inner.major_heap,
                frametables,
                &mut root_slots,
            );

            // SAFETY: `root_slots` contains only validated `*mut u64` slots.
            or_raise_invalid_arg(unsafe { inner.major_heap.collect_full_major(&root_slots) });
            tctx.hw_fibers.sweep_unreachable_continuations(&live_conts);
            tctx.remembered.clear();

            let mut ready = Vec::new();
            while let Some(fin) = inner.major_heap.pop_runnable_finalizer() {
                ready.push(fin);
            }
            ready
        })
    });

    if !runnable.is_empty() {
        let ds = ensure_thread_domain_ptr();
        for fin in runnable {
            match fin {
                RunnableFinalizer::FirstPass { callback, target } => {
                    // SAFETY: Invoking `Gc.finalise` callback with resurrected `target`.
                    let _ = unsafe {
                        olang_rt_apply1(ds, callback.0.cast_signed(), target.raw().cast_signed())
                    };
                }
                RunnableFinalizer::LastPass { callback } => {
                    // SAFETY: Invoking `Gc.finalise_last` callback with `()`.
                    let _ = unsafe {
                        olang_rt_apply1(
                            ds,
                            callback.0.cast_signed(),
                            RuntimeValue::UNIT.raw().cast_signed(),
                        )
                    };
                }
            }
        }
    }
}

/// Promotes `vals` to `MajorHeap` if any value currently resides in the calling thread's young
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
    let needs_minor =
        with_thread_domain(|tctx| vals.iter().any(|v| is_young_block(&tctx.state, *v)));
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
            with_thread_domain(|tctx| {
                or_raise_invalid_arg(promote_domain_minor_auto(tctx, caller_sp));
            });
            (*ds).local_roots = frame.next;
        }
    }
    raw_words.map(RuntimeValue::from_raw)
}

/// Constructs an OCaml `Option` (`None = Val_int(0)`, `Some x = Block(0, [x])`).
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
            let [promoted] = ensure_promoted_to_major([v], (&raw const v).addr());
            let blk = or_raise_invalid_arg(alloc_block_internal(1, 0, AllocTarget::MajorOnly));
            // SAFETY: `blk` has 1 payload word.
            unsafe { write_block_words_unchecked(blk, &[promoted.raw()]) };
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
        .or_else(|| super::bigarray::dispatch_bigarray_stdlib_prim(prim, params))
        .or_else(|| dispatch_array_prim(prim, params, caller_sp))
        .or_else(|| dispatch_obj_prim(prim, params, caller_sp))
        .or_else(|| dispatch_domain_prim(prim, params, caller_sp))
        .or_else(|| dispatch_mutex_cond_prim(prim, params))
        .or_else(|| dispatch_lazy_prim(prim, params, caller_sp))
        .or_else(|| dispatch_weak_prim(prim, params, caller_sp))
        .or_else(|| dispatch_ephemeron_prim(prim, params, caller_sp))
        .or_else(|| dispatch_gc_cycle_and_finaliser_prim(prim, params, caller_sp))
        .or_else(|| dispatch_gc_stats_prim(prim))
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

/// Allocates an OCaml array of `len_bits` elements initialized to `init_bits`.
///
/// # Arguments
/// * `len_bits` - Tagged integer element count.
/// * `init_bits` - Initial element `RuntimeValue` word.
/// * `caller_sp` - Native stack anchor for young-to-major root promotion.
///
/// # Returns
/// Raw signed `RuntimeValue` of the allocated array or `Atom(0)`.
pub(super) fn make_vect_from_raw(len_bits: i64, init_bits: i64, caller_sp: usize) -> i64 {
    let Ok(len) = usize::try_from(len_bits >> 1) else {
        raise_named_with_rust_str("Invalid_argument", "Array.make");
    };
    if len == 0 {
        return RuntimeValue::atom(BlockTag::Structured(0))
            .raw()
            .cast_signed();
    }
    let init_arg = RuntimeValue::from_raw(init_bits.cast_unsigned());
    let wo = or_raise_invalid_arg(Wosize::new(u64::try_from(len).unwrap_or(0)));
    // SAFETY: `init_arg` is a valid OCaml value; `read_double` succeeds iff `init_arg` is a `Double_tag` block.
    let (tag, fill_word) = unsafe { init_arg.read_double() }.map_or_else(
        |_| {
            let [init] = ensure_promoted_to_major([init_arg], caller_sp);
            (BlockTag::Structured(0), init.raw())
        },
        |f| (BlockTag::DoubleArray, f.to_bits()),
    );
    let arr = or_raise_invalid_arg(with_global_inner(|inner| {
        inner.major_heap.alloc_shr(wo, tag, fill_word, None)
    }));
    arr.raw().cast_signed()
}

/// Dispatches `Array`, `Float.Array`, and `Atomic.make_contended` primitives.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
/// * `caller_sp` - Approximate caller stack pointer for GC scanning.
///
/// # Returns
/// `Some(result_word)` if `prim` matches, else `None`.
fn dispatch_array_prim(prim: &str, params: &[i64], caller_sp: usize) -> Option<i64> {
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
            let boxed =
                or_raise_invalid_arg(with_global_inner(|inner| inner.major_heap.alloc_double(f)));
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
            caller_sp,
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
            let wo = or_raise_invalid_arg(Wosize::new(u64::try_from(len).unwrap_or(0)));
            let arr = or_raise_invalid_arg(with_global_inner(|inner| {
                inner
                    .major_heap
                    .alloc_shr(wo, BlockTag::DoubleArray, 0, None)
            }));
            Some(arr.raw().cast_signed())
        }
        "caml_atomic_make_contended" => {
            let [init] = ensure_promoted_to_major([param_rv(params, 0)], caller_sp);
            let wo = or_raise_invalid_arg(Wosize::new(16));
            let cell = or_raise_invalid_arg(with_global_inner(|inner| {
                inner
                    .major_heap
                    .alloc_shr(wo, BlockTag::Structured(0), init.raw(), None)
            }));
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
            let rv = param_rv(params, 0);
            let count = if rv.is_immediate() {
                0_i64
            } else {
                // SAFETY: Reading header of root block.
                let hdr = or_raise_invalid_arg(unsafe { rv.read_header() });
                i64::try_from(hdr.wosize_words.saturating_add(1)).unwrap_or(1)
            };
            Some(RuntimeValue::from_i64_wrapping(count).raw().cast_signed())
        }
        _ => None,
    }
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
#[inline(never)]
unsafe fn run_child_domain_quantum(
    ds: *mut super::CamlDomainState,
    entry_raw: u64,
) -> ArchCatchOutcome {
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
#[cfg(target_family = "wasm")]
#[inline(never)]
unsafe fn drive_wasm_child_domain_with_asyncify(
    ds: *mut super::CamlDomainState,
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
/// * `entry_fn` - Child domain entry `unit -> unit` closure [`RuntimeValue`].
///
/// # Returns
/// 2-tuple `(raw_handle, domain_id)` word.
fn spawn_child_domain(entry_fn: RuntimeValue) -> i64 {
    // Ensure the spawning parent domain has claimed its own domain ID before reserving the child's ID.
    let _ = ensure_thread_domain_ptr();
    let child_dom_id = allocate_fresh_domain_id();
    let entry_raw = entry_fn.raw();
    let mut pin_slot = Box::new(entry_raw);
    let pin_addr = (&raw mut *pin_slot).expose_provenance();
    with_global_roots_write(|roots| {
        let _ = roots.register_global(core::ptr::with_exposed_provenance_mut::<u64>(pin_addr));
    });

    let join_handle = std::thread::spawn(move || {
        attach_thread_domain_with_id(child_dom_id);
        let anchor: u64 = 0;
        let top_sp = (&raw const anchor).addr();
        with_thread_domain(|tctx| {
            tctx.hw_fibers.update_root_stack_top(top_sp);
        });

        let ds = ensure_thread_domain_ptr();
        #[cfg(target_family = "wasm")]
        // SAFETY: Driving child domain `entry_raw` under the WebAssembly Asyncify fiber trampoline loop.
        let _ = unsafe { drive_wasm_child_domain_with_asyncify(ds, entry_raw) };
        #[cfg(not(target_family = "wasm"))]
        // SAFETY: Executing child domain `entry_raw` on the native thread stack.
        let _ = unsafe { run_child_domain_quantum(ds, entry_raw) };

        let exit_anchor: u64 = 0;
        let exit_sp = (&raw const exit_anchor).addr();
        with_thread_domain(|tctx| {
            let _ = promote_domain_minor_auto(tctx, exit_sp);
        });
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
            let raw_entry = param_rv(params, 0);
            let entry_fn = if with_thread_domain(|tctx| is_young_block(&tctx.state, raw_entry)) {
                let [promoted] = ensure_promoted_to_major([raw_entry], caller_sp);
                promoted
            } else {
                raw_entry
            };
            Some(spawn_child_domain(entry_fn))
        }
        "caml_domain_join" => {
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
        _ => None,
    }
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

/// Evaluates a newly claimed `Lazy` `thunk` and transitions `target_lazy` in `MajorHeap`.
///
/// # Arguments
/// * `thunk` - Claimed `unit -> 'a` closure [`RuntimeValue`].
/// * `target_lazy` - Target `Lazy_tag` block [`RuntimeValue`].
/// * `mode` - [`LazyForceMode`] (`Standard` or `ValOnly`).
/// * `caller_sp` - Approximate caller stack pointer for GC scanning.
///
/// # Returns
/// Forced value word.
fn eval_claimed_lazy_thunk(
    thunk: RuntimeValue,
    target_lazy: RuntimeValue,
    mode: LazyForceMode,
    caller_sp: usize,
) -> i64 {
    let ds = ensure_thread_domain_ptr();
    let eval_res = catch_caml_exception(|| {
        // SAFETY: Evaluating `thunk ()` under exception trap.
        let r = unsafe {
            olang_rt_apply1(
                ds,
                thunk.raw().cast_signed(),
                RuntimeValue::UNIT.raw().cast_signed(),
            )
        };
        RuntimeValue::from_raw(r.cast_unsigned())
    });
    match eval_res {
        ArchCatchOutcome::Returned(res_raw) => {
            let [res_p] = ensure_promoted_to_major([RuntimeValue::from_raw(res_raw)], caller_sp);
            let comp_res = with_global_inner(|inner| {
                // SAFETY: Transitioning `target_lazy` to `Forward_tag` (`res_p`).
                unsafe {
                    inner.major_heap.complete_lazy(
                        target_lazy,
                        DomainOutcome::Returned(res_p),
                        mode,
                    )
                }
            });
            or_raise_invalid_arg(comp_res);
            res_p.raw().cast_signed()
        }
        ArchCatchOutcome::Raised(exn_raw) => {
            let [exn_p] = ensure_promoted_to_major([RuntimeValue::from_raw(exn_raw)], caller_sp);
            with_global_inner(|inner| {
                // SAFETY: Recording failed lazy evaluation according to `mode`.
                let _ = unsafe {
                    inner
                        .major_heap
                        .complete_lazy(target_lazy, DomainOutcome::Raised(exn_p), mode)
                };
            });
            // SAFETY: Re-raising `exn_p`.
            unsafe { raise_raw_bucket_noreturn(exn_p.raw()) }
        }
    }
}

/// Dispatches `Lazy` and `CamlinternalLazy` runtime primitives (`Lazy_tag`, `Forward_tag`, `Undefined`).
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
/// * `caller_sp` - Approximate caller stack pointer for GC scanning.
///
/// # Returns
/// `Some(result_word)` if `prim` matches, else `None`.
fn dispatch_lazy_prim(prim: &str, params: &[i64], caller_sp: usize) -> Option<i64> {
    match prim {
        "caml_lazy_make_block" => {
            let [thunk] = ensure_promoted_to_major([param_rv(params, 0)], caller_sp);
            let blk = or_raise_invalid_arg(with_global_inner(|inner| {
                inner.major_heap.alloc_lazy(thunk)
            }));
            Some(blk.raw().cast_signed())
        }
        "caml_lazy_from_val" => {
            let v = param_rv(params, 0);
            if v.is_immediate() {
                return Some(v.raw().cast_signed());
            }
            let [vp] = ensure_promoted_to_major([v], caller_sp);
            // SAFETY: Checking if `vp` needs `Forward_tag` wrapping (`Lazy_tag` / `Forward_tag`).
            let tag_b = or_raise_invalid_arg(unsafe { vp.read_header() })
                .tag
                .to_byte();
            if matches!(tag_b, LAZY_TAG_BYTE | FORWARD_TAG_BYTE) {
                let one = or_raise_invalid_arg(Wosize::new(1));
                let fwd = or_raise_invalid_arg(with_global_inner(|inner| {
                    inner
                        .major_heap
                        .alloc_shr(one, BlockTag::Forward, vp.raw(), None)
                }));
                Some(fwd.raw().cast_signed())
            } else {
                Some(vp.raw().cast_signed())
            }
        }
        "caml_lazy_is_val" => {
            let lv = param_rv(params, 0);
            let is_val = lv.is_immediate() || {
                // SAFETY: Reading header tag of `lv`.
                or_raise_invalid_arg(unsafe { lv.read_header() }).tag != BlockTag::Lazy
            };
            Some(RuntimeValue::from_bool(is_val).raw().cast_signed())
        }
        "caml_lazy_force_block" | "caml_lazy_force_val_block" => {
            let mode = if prim == "caml_lazy_force_block" {
                LazyForceMode::CacheExceptions
            } else {
                LazyForceMode::UncachedExceptions
            };
            let [undef_exn, _racy_exn, lazy_blk] = ensure_promoted_to_major(
                [
                    param_rv(params, 0),
                    param_rv(params, 1),
                    param_rv(params, 2),
                ],
                caller_sp,
            );
            // SAFETY: `lazy_blk` is a live block or immediate.
            let target_lazy = or_raise_invalid_arg(unsafe { lazy_blk.shortcut_forward() });
            let dom_id = with_thread_domain(|tctx| tctx.state.domain_id_typed());
            let claim_res = with_global_inner(|inner| {
                // SAFETY: `target_lazy` is a promoted live block in `inner.major_heap`.
                unsafe {
                    inner.major_heap.ensure_lazy_registered(target_lazy)?;
                    inner.major_heap.claim_lazy(dom_id, target_lazy)
                }
            });
            let claim = or_raise_invalid_arg(claim_res);
            match claim {
                Ok(LazyEvalOutcome::Value(val)) => Some(val.raw().cast_signed()),
                Ok(LazyEvalOutcome::RaisedExn(exn)) => {
                    // SAFETY: Re-raising cached lazy exception.
                    unsafe { raise_raw_bucket_noreturn(exn.raw()) }
                }
                Ok(LazyEvalOutcome::UndefinedFault | LazyEvalOutcome::RacyLazyFault) => {
                    // SAFETY: Raising `CamlinternalLazy.Undefined`.
                    unsafe { raise_raw_bucket_noreturn(undef_exn.raw()) }
                }
                Err(thunk) => Some(eval_claimed_lazy_thunk(thunk, target_lazy, mode, caller_sp)),
            }
        }
        _ => None,
    }
}

/// Allocates a `MajorHeap`-registered `Lazy_tag` suspension block around `thunk_bits`.
///
/// # Arguments
/// * `thunk_bits` - Closure `RuntimeValue` bits.
/// * `caller_sp` - Native stack pointer for GC scanning.
///
/// # Returns
/// Newly allocated `Lazy_tag` `RuntimeValue` bits.
pub(super) fn make_lazy_block_rt(thunk_bits: i64, caller_sp: usize) -> i64 {
    dispatch_lazy_prim("caml_lazy_make_block", &[thunk_bits], caller_sp)
        .unwrap_or(RuntimeValue::UNIT.raw().cast_signed())
}

/// Forces `lazy_bits` with full `Lazy_tag` / `Forward_tag` / `Undefined` / `RacyLazy` semantics.
///
/// # Arguments
/// * `lazy_bits` - Candidate `Lazy.t` suspension or evaluated `RuntimeValue` bits.
/// * `caller_sp` - Native stack pointer for GC scanning.
///
/// # Returns
/// Evaluated `RuntimeValue` bits.
pub(super) fn force_lazy_block_rt(lazy_bits: i64, caller_sp: usize) -> i64 {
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
    if hdr.tag != BlockTag::Lazy {
        return target.raw().cast_signed();
    }
    let undef = super::alloc_exn_packet_named("Undefined", &[])
        .raw()
        .cast_signed();
    let default_ret = target.raw().cast_signed();
    let args = [undef, undef, default_ret];
    dispatch_lazy_prim("caml_lazy_force_block", &args, caller_sp).unwrap_or(default_ret)
}

/// Extracts `WeakArrayId` stored in `Field(owner, 0)`.
///
/// # Arguments
/// * `owner` - `Weak.t` owner block [`RuntimeValue`].
///
/// # Returns
/// Extracted [`WeakArrayId`].
fn extract_weak_id(owner: RuntimeValue) -> WeakArrayId {
    // SAFETY: `owner` is a `caml_weak_create` block with `WeakArrayId` in slot 0.
    let raw = or_raise_invalid_arg(unsafe { owner.read_field(0) })
        .to_int63()
        .map_or(0, OcamlInt63::raw);
    WeakArrayId(u64::try_from(raw.max(0)).unwrap_or(0))
}

/// Extracts `EphemeronId` stored in `Field(owner, 0)`.
///
/// # Arguments
/// * `owner` - Ephemeron owner block [`RuntimeValue`].
///
/// # Returns
/// Extracted [`EphemeronId`].
fn extract_ephem_id(owner: RuntimeValue) -> EphemeronId {
    // SAFETY: `owner` is a `caml_ephemeron_create` block with `EphemeronId` in slot 0.
    let raw = or_raise_invalid_arg(unsafe { owner.read_field(0) })
        .to_int63()
        .map_or(0, OcamlInt63::raw);
    EphemeronId(u64::try_from(raw.max(0)).unwrap_or(0))
}

/// Dispatches `Weak` (`caml_weak_*`) primitives.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
/// * `caller_sp` - Approximate caller stack pointer for GC scanning.
///
/// # Returns
/// `Some(result_word)` if `prim` matches, else `None`.
fn dispatch_weak_prim(prim: &str, params: &[i64], caller_sp: usize) -> Option<i64> {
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
            let target = decode_ocaml_option(param_rv(params, 2))
                .map(|v| ensure_promoted_to_major([v], caller_sp)[0]);
            with_global_inner(|inner| {
                or_raise_invalid_arg(inner.major_heap.weak_set(wid, idx, target));
            });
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
            with_global_inner(|inner| {
                let mut tmp = Vec::with_capacity(len);
                for i in 0..len {
                    // SAFETY: Validated weak handle `src`.
                    tmp.push(or_raise_invalid_arg(unsafe {
                        inner.major_heap.weak_get(src, sofs.saturating_add(i))
                    }));
                }
                for (i, val) in tmp.into_iter().enumerate() {
                    or_raise_invalid_arg(inner.major_heap.weak_set(
                        dst,
                        dofs.saturating_add(i),
                        val,
                    ));
                }
            });
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        _ => None,
    }
}

/// Dispatches `Ephemeron` (`caml_ephemeron_*`) primitives.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
/// * `caller_sp` - Approximate caller stack pointer for GC scanning.
///
/// # Returns
/// `Some(result_word)` if `prim` matches, else `None`.
fn dispatch_ephemeron_prim(prim: &str, params: &[i64], caller_sp: usize) -> Option<i64> {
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
            let kv = (prim == "caml_ephemeron_set_key")
                .then(|| ensure_promoted_to_major([param_rv(params, 2)], caller_sp)[0]);
            with_global_inner(|inner| {
                or_raise_invalid_arg(inner.major_heap.ephemeron_set_key(eid, idx, kv));
            });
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
                // SAFETY: Checking ephemeron key `idx`.
                or_raise_invalid_arg(unsafe { inner.major_heap.ephemeron_get_key(eid, idx) })
                    .is_some()
            });
            Some(RuntimeValue::from_bool(ok).raw().cast_signed())
        }
        "caml_ephemeron_blit_key" => Some(ephemeron_blit_key_impl(params)),
        "caml_ephemeron_set_data" | "caml_ephemeron_unset_data" => {
            let eid = extract_ephem_id(param_rv(params, 0));
            let dv = (prim == "caml_ephemeron_set_data")
                .then(|| ensure_promoted_to_major([param_rv(params, 1)], caller_sp)[0]);
            with_global_inner(|inner| {
                or_raise_invalid_arg(inner.major_heap.ephemeron_set_data(eid, dv));
            });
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
                // SAFETY: Checking ephemeron data.
                or_raise_invalid_arg(unsafe { inner.major_heap.ephemeron_get_data(eid) }).is_some()
            });
            Some(RuntimeValue::from_bool(ok).raw().cast_signed())
        }
        "caml_ephemeron_blit_data" => {
            let s = extract_ephem_id(param_rv(params, 0));
            let d = extract_ephem_id(param_rv(params, 1));
            with_global_inner(|inner| {
                // SAFETY: Copying ephemeron data slot.
                let dv = or_raise_invalid_arg(unsafe { inner.major_heap.ephemeron_get_data(s) });
                or_raise_invalid_arg(inner.major_heap.ephemeron_set_data(d, dv));
            });
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        _ => None,
    }
}

/// Implements `caml_ephemeron_blit_key`.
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
    with_global_inner(|inner| {
        let mut tmp = Vec::with_capacity(len);
        for i in 0..len {
            // SAFETY: Reading source ephemeron key.
            tmp.push(or_raise_invalid_arg(unsafe {
                inner
                    .major_heap
                    .ephemeron_get_key(s, sofs.saturating_add(i))
            }));
        }
        for (i, k) in tmp.into_iter().enumerate() {
            or_raise_invalid_arg(
                inner
                    .major_heap
                    .ephemeron_set_key(d, dofs.saturating_add(i), k),
            );
        }
    });
    RuntimeValue::UNIT.raw().cast_signed()
}

/// Dispatches `Gc` collection, finaliser, and `Memprof` primitives.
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
    match prim {
        "caml_gc_minor" => {
            with_thread_domain(|tctx| {
                or_raise_invalid_arg(promote_domain_minor_auto(tctx, caller_sp));
            });
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_gc_major" | "caml_gc_full_major" | "caml_gc_compaction" => {
            run_full_major_gc_cycle(caller_sp);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_gc_major_slice" => {
            let budget = usize::try_from(param_int(params, 0).max(0)).unwrap_or(0);
            with_global_inner(|inner| {
                // SAFETY: `Idle` slice only advances an already-started cycle.
                let _ = unsafe {
                    inner.major_heap.major_slice(
                        MajorSliceMode::Idle {
                            work_budget: budget,
                        },
                        &[],
                    )
                };
            });
            Some(RuntimeValue::from_i64_wrapping(0).raw().cast_signed())
        }
        "caml_final_register" | "caml_final_register_called_without_value" => {
            let raw_cb = param_rv(params, 0);
            let raw_tgt = param_rv(params, 1);
            if raw_tgt.is_immediate() {
                raise_named_with_rust_str("Invalid_argument", "Gc.finalise");
            }
            let [cb, tgt] = ensure_promoted_to_major([raw_cb, raw_tgt], caller_sp);
            let mut cb_pin = Box::new(cb.raw());
            let cb_pin_ptr = &raw mut *cb_pin;
            with_global_roots_write(|roots| {
                let _ = roots.register_global(cb_pin_ptr);
            });
            with_global_inner(|inner| {
                let cb_id = FinalizerCallbackId(cb.raw());
                let res = if prim == "caml_final_register" {
                    inner.major_heap.register_finalise(cb_id, tgt)
                } else {
                    inner.major_heap.register_finalise_last(cb_id, tgt)
                };
                or_raise_invalid_arg(res);
            });
            core::mem::forget(cb_pin);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_pin_immortal_const" => {
            let raw = param_rv(params, 0);
            let [promoted] = ensure_promoted_to_major([raw], caller_sp);
            let mut pin = Box::new(promoted.raw());
            let pin_ptr = &raw mut *pin;
            with_global_roots_write(|roots| {
                let _ = roots.register_global(pin_ptr);
            });
            core::mem::forget(pin);
            Some(promoted.raw().cast_signed())
        }
        "caml_final_release"
        | "caml_eventlog_pause"
        | "caml_eventlog_resume"
        | "caml_gc_set"
        | "caml_memprof_stop"
        | "caml_memprof_discard" => Some(RuntimeValue::UNIT.raw().cast_signed()),
        "caml_memprof_start" => Some(RuntimeValue::from_i64_wrapping(1).raw().cast_signed()),
        _ => None,
    }
}

/// Dispatches `Gc` statistics and control-record primitives.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
///
/// # Returns
/// `Some(result_word)` if `prim` matches, else `None`.
fn dispatch_gc_stats_prim(prim: &str) -> Option<i64> {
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
            let mw = with_thread_domain(|tctx| {
                f64::from(u32::try_from(tctx.minor_stats.promoted_words).unwrap_or(u32::MAX))
            });
            let b =
                or_raise_invalid_arg(with_global_inner(|inner| inner.major_heap.alloc_double(mw)));
            Some(b.raw().cast_signed())
        }
        "caml_gc_counters" => {
            let promoted_cnt = with_thread_domain(|tctx| {
                f64::from(u32::try_from(tctx.minor_stats.promoted_words).unwrap_or(u32::MAX))
            });
            let tup = with_global_inner(|inner| -> OlangResult<RuntimeValue> {
                let maj = f64::from(
                    u32::try_from(inner.major_heap.stats().live_words).unwrap_or(u32::MAX),
                );
                let f0 = inner.major_heap.alloc_double(promoted_cnt)?;
                let f1 = inner.major_heap.alloc_double(promoted_cnt)?;
                let f2 = inner.major_heap.alloc_double(maj)?;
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
        "caml_gc_stat" | "caml_gc_quick_stat" => Some(build_gc_stat_record()),
        "caml_gc_get" => {
            let cfg = with_thread_domain(|tctx| tctx.runparam);
            let ctrl = with_global_inner(|inner| -> OlangResult<RuntimeValue> {
                let ti = |n: i64| RuntimeValue::from_i64_wrapping(n).raw();
                let minor_words = i64::try_from(cfg.minor_heap.words()).unwrap_or(262_144);
                let major_inc = i64::try_from(cfg.major_slice.value()).unwrap_or(15);
                let space_ovh = i64::from(cfg.space_overhead.percent());
                let words = [
                    ti(minor_words),
                    ti(major_inc),
                    ti(space_ovh),
                    ti(0),
                    ti(500),
                    ti(1_048_576),
                    ti(2),
                    ti(1),
                    ti(44),
                    ti(100),
                    ti(70_000),
                ];
                let (tag0, unit) = (BlockTag::Structured(0), RuntimeValue::UNIT.raw());
                let blk = inner
                    .major_heap
                    .alloc_shr(Wosize::new(11)?, tag0, unit, None)?;
                // SAFETY: `blk` has 11 words matching `Gc.control`.
                unsafe { write_block_words_unchecked(blk, &words) };
                Ok(blk)
            });
            Some(or_raise_invalid_arg(ctrl).raw().cast_signed())
        }
        _ => None,
    }
}

/// Allocates the 17-field `Gc.stat` record in `MajorHeap`.
///
/// # Returns
/// Tagged OCaml heap pointer to the allocated `Gc.stat` record.
fn build_gc_stat_record() -> i64 {
    let mstats = with_thread_domain(|tctx| {
        with_global_inner(|inner| {
            inner
                .major_heap
                .flush_domain_cache_stats(&mut tctx.state.major_slab_cache);
        });
        tctx.minor_stats
    });
    let rec = with_global_inner(|inner| -> OlangResult<RuntimeValue> {
        let st = inner.major_heap.stats();
        let prom_f = f64::from(u32::try_from(mstats.promoted_words).unwrap_or(u32::MAX));
        let maj_f = f64::from(u32::try_from(st.live_words).unwrap_or(u32::MAX));
        let f_min = inner.major_heap.alloc_double(prom_f)?;
        let f_prom = inner.major_heap.alloc_double(prom_f)?;
        let f_maj = inner.major_heap.alloc_double(maj_f)?;
        let tag_int = |u: u64| RuntimeValue::from_i64_wrapping(i64::try_from(u).unwrap_or(0)).raw();
        let tag_us =
            |u: usize| RuntimeValue::from_i64_wrapping(i64::try_from(u).unwrap_or(0)).raw();
        let words = [
            f_min.raw(),
            f_prom.raw(),
            f_maj.raw(),
            tag_int(mstats.minor_collections),
            tag_int(st.major_collections),
            tag_us(st.live_words),
            tag_int(1),
            tag_us(st.live_words),
            tag_us(st.live_blocks),
            tag_int(0),
            tag_int(0),
            tag_int(0),
            tag_int(0),
            tag_int(0),
            tag_us(st.live_words),
            tag_int(0),
            tag_int(st.major_collections),
        ];
        let (tag0, unit) = (BlockTag::Structured(0), RuntimeValue::UNIT.raw());
        let blk = inner
            .major_heap
            .alloc_shr(Wosize::new(17)?, tag0, unit, None)?;
        // SAFETY: `blk` has 17 words matching `Gc.stat`.
        unsafe { write_block_words_unchecked(blk, &words) };
        Ok(blk)
    });
    or_raise_invalid_arg(rec).raw().cast_signed()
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
        "caml_sys_time" | "caml_unix_gettimeofday" => {
            let secs = active_wasm_host_io_port().map_or_else(
                || {
                    SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map_or(0.0, |d| d.as_secs_f64())
                },
                |host_io| host_io.clock_seconds_f64(),
            );
            let b = or_raise_invalid_arg(with_global_inner(|inner| {
                inner.major_heap.alloc_double(secs)
            }));
            Some(b.raw().cast_signed())
        }
        "caml_runtime_variant" | "caml_runtime_parameters" => {
            let s = or_raise_invalid_arg(with_global_inner(|inner| {
                inner.major_heap.alloc_string(b"")
            }));
            Some(s.raw().cast_signed())
        }
        "caml_get_exception_raw_backtrace" | "caml_get_current_callstack" => Some(
            RuntimeValue::atom(BlockTag::Structured(0))
                .raw()
                .cast_signed(),
        ),
        "caml_resolve_raw_backtrace_slot" => Some(encode_ocaml_option(None)),
        _ => None,
    }
}
