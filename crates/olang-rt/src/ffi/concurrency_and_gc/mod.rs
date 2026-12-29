// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Multicore `Domain.spawn`/`join`, `CachedGcQuickStat`, `ManagedMutex`/`ManagedCondvar`, and `Lazy` primitives.

use super::fiber_engine::dispatch_effect_stdlib_prim;
use super::runtime_ops::olang_rt_apply1;
#[cfg(any(not(target_family = "wasm"), olang_wasm_threads))]
use super::{
    AllocTarget, alloc_block_internal, allocate_fresh_domain_id, attach_thread_domain_with_id,
    detach_current_thread_domain,
};
use super::{
    caml_acquire_runtime_system, caml_release_runtime_system, catch_caml_exception,
    ensure_thread_domain_ptr, or_raise_invalid_arg, raise_named_with_rust_str,
    raise_raw_bucket_noreturn, with_global_inner, with_global_roots_write, with_thread_domain,
    write_block_words_unchecked,
};
use crate::arch::ArchCatchOutcome;
#[cfg(any(
    any(not(target_family = "wasm"), olang_wasm_threads),
    all(target_family = "wasm", olang_wasm_threads)
))]
use crate::domain::CamlDomainState;
use crate::domain::{AbiPtr64, CamlRootsBlock};
use crate::gc_major::{
    GcHeapStatSnapshot, LazyEvalOutcome, LazyForceMode, atomic_set_block_tag_preserving_color,
    build_lazy_cached_exn_words, claim_lazy_inline_atomic, poison_lazy_inline_undefined,
};
use crate::ports::{
    DomainThreadingSupport, SINGLE_THREADED_WASM_SPAWN_ERR, active_domain_threading_support,
};
use crate::value::{FORCING_TAG_BYTE, FORWARD_TAG_BYTE, LAZY_TAG_BYTE, RuntimeValue};
use olang_types::ocaml_abi::{BlockTag, OcamlInt63};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
#[cfg(any(not(target_family = "wasm"), olang_wasm_threads))]
use std::thread::JoinHandle;

/// `ConcurrentSlabPromotionSink`, `ParallelDomainMinorPlan`, STW rendezvous, and parallel minor-GC evacuation.
mod parallel_minor;
pub(in crate::ffi) use parallel_minor::{promote_domain_minor_auto, run_minor_gc_coordinated};
/// `AllDomainsMajorRootSnapshot`, `run_major_slice_concurrent`, `drain_and_run_finalisers`, and `Gc.*` primitives.
mod major_and_finalisers;
pub(in crate::ffi) use major_and_finalisers::run_full_major_gc_cycle;
/// `Obj.*` reflection (`shallow_clone_value`, `obj_add_offset_impl`), `Weak.*`/`Ephemeron.*` SATB barriers, and `Sys` helpers.
mod obj_weak_ephem;
pub(in crate::ffi) use obj_weak_ephem::{
    ensure_promoted_to_major, make_vect_from_raw, query_wall_clock_seconds,
};

use major_and_finalisers::{dispatch_gc_cycle_and_finaliser_prim, dispatch_gc_stats_prim};
use obj_weak_ephem::{
    alloc_young_rooted, dispatch_array_prim, dispatch_ephemeron_prim, dispatch_obj_prim,
    dispatch_sys_env_prim, dispatch_sys_misc_prim, dispatch_weak_prim,
};

/// Monotonic identifier generator for OS mutexes, condition variables, and spawned domains.
static NEXT_SYNC_HANDLE_ID: AtomicI64 = AtomicI64::new(1);

/// Monotonic token generator keying leak-free `Gc.finalise` / `Gc.finalise_last` callback roots.
pub(super) static NEXT_FINALISER_TOKEN: AtomicU64 = AtomicU64::new(1);

/// Re-entrancy guard preventing recursive finaliser execution until completion or `Gc.finalise_release`.
pub(super) static FINALISER_RUNNING_GUARD: AtomicBool = AtomicBool::new(false);

/// Global flag tracking `Sys.enable_runtime_warnings` / `Sys.runtime_warnings_enabled`.
pub(super) static RUNTIME_WARNINGS_ENABLED: AtomicBool = AtomicBool::new(false);

/// Lock-free atomic cache backing $O(1)$ `Gc.quick_stat ()` without locking or scanning `MajorHeap`.
pub(super) struct CachedGcQuickStat {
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
    /// * `snap` - Exact [`GcHeapStatSnapshot`] computed from [`MajorHeap`](crate::gc_major::MajorHeap).
    /// * `stack_size` - Active fiber stack words on the calling domain.
    /// * `live_stacks_words` - Total live fiber + continuation stack words across all domains.
    pub(super) fn store_snapshot(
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
    pub(super) fn load_snapshot(&self) -> (GcHeapStatSnapshot, usize, usize) {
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
pub(super) static CACHED_QUICK_STAT: CachedGcQuickStat = CachedGcQuickStat {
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
    pub(super) const fn new() -> Self {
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
pub(super) fn param_rv(params: &[i64], idx: usize) -> RuntimeValue {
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
pub(super) fn param_int(params: &[i64], idx: usize) -> i64 {
    param_rv(params, idx).to_int63().map_or(0, OcamlInt63::raw)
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
        // SAFETY: Direct top-level call to `asyncify_get_state`/`asyncify_stop_unwind` MUST run
        // immediately after an unwinding quantum returns, before invoking any helper function,
        // so Binaryen `--asyncify` exits unwinding state (`1` -> `0`) prior to stack/mutex queries.
        let unwound_sp = if unsafe { crate::arch::wasm_fiber::asyncify_get_state() } == 1 {
            unsafe { crate::arch::wasm_fiber::asyncify_stop_unwind() };
            Some(crate::arch::wasm_get_shadow_sp())
        } else {
            None
        };
        // SAFETY: `arch_ptr` borrows the child domain's `HostFiberArchPort` for the thread lifetime.
        if !unsafe { (*arch_ptr).wasm_has_vtable() } {
            break;
        }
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
    // SAFETY: Restoring child domain's frame base pointer before LLVM's epilogue pops this frame.
    unsafe { crate::arch::wasm_set_shadow_sp(initial_sp) };
    let _ = core::hint::black_box(&active_ctx);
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
