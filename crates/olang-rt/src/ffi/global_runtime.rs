// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `GlobalFfiInner`, `GlobalFfiRuntime`, bootstrap global roots, OS thread stack geometry, and `with_thread_domain` accessors.

use crate::domain::{CamlDomainState, DomainExecMode, DomainId, StwCoordinator};
use crate::gc_major::{MajorHeap, SatbBarrierMode};
use crate::gc_minor::{FrametableRegistry, GlobalRootSet};
use crate::marshal::{INT32_CUSTOM_OPS, INT64_CUSTOM_OPS, NATIVEINT_CUSTOM_OPS};
use crate::ports::HostMemoryPort;
use crate::runtime_events::{
    EventsMmapBackend, LifecycleKind, PhaseEdge, RuntimeCounter, RuntimeEventsEnvConfig,
    RuntimeEventsHub, RuntimePhase, is_runtime_events_active_fast, monotonic_now_ns,
    set_global_runtime_events_status_flag,
};
use std::collections::{BTreeMap, BTreeSet};
#[cfg(any(
    target_os = "linux",
    target_os = "android",
    target_os = "freebsd",
    target_os = "netbsd",
    target_os = "dragonfly",
))]
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, RwLock};

use super::tls_domain::{attach_current_thread_domain_inner, thread_domain_table};
use super::{
    CamlValue, RetiredMinorArenaPool, ThreadDomainContext, backtrace, bigarray, memprof,
    program_entry, runtime_ops, tls_get_domain_ctx,
};

/// Shared Channel table alias mapping descriptor IDs to independently locked [`program_entry::RuntimeChannel`]s.
pub(super) type ChannelTable = BTreeMap<i64, Arc<Mutex<program_entry::RuntimeChannel>>>;

/// Process-wide GC, custom-ops, and `Runtime_events` state shared across C FFI calls.
pub(super) struct GlobalFfiInner {
    /// Shared non-moving major heap.
    pub(super) major_heap: MajorHeap<HostMemoryPort>,
    /// Registered `custom_operations` vtable addresses keyed by C identifier bytes.
    pub(super) custom_ops: BTreeMap<Vec<u8>, usize>,
    /// Multi-domain `Runtime_events` coordinator.
    pub(super) events: RuntimeEventsHub,
    /// Inline method-dispatch cache `((cache_slot, tag_hash) -> (vtable_raw, closure_raw))`.
    pub(super) method_cache: BTreeMap<(i64, i64), (u64, i64)>,
    /// Registered module-private 2-word `{ last_vtable, cached_closure }` slot addresses cleared on GC.
    pub(super) inline_method_cache_slots: BTreeSet<usize>,
    /// Command-line `Sys.argv` strings initialized by `olang_rt_init_argv`.
    pub(super) argv_strings: Vec<String>,
    /// Optional `Stdlib` `Domain` hooks `[spawn, join, dls_get, dls_set]` pinned in `global_roots`.
    pub(super) domain_hooks: Option<[u64; 4]>,
    /// Optional user-configured `Gc.control` settings applied via `caml_gc_set`.
    pub(super) gc_control: Option<memprof::GcControlParams>,
    /// Managed GC-rooted `Box<u64>` slots for active `Gc.finalise` / `Gc.finalise_last` closures.
    pub(super) finaliser_roots: BTreeMap<u64, Box<u64>>,
}

impl GlobalFfiInner {
    /// Clears both the fallback `method_cache` map and all registered 2-word module-private
    /// `{ last_vtable, cached_closure }` inline method cache slots across GC relocation or sweep.
    pub(super) fn invalidate_inline_method_caches(&mut self) {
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
pub(super) struct GlobalFfiRuntime {
    /// Lock-free / condvar STW safepoint coordinator.
    pub(super) stw: StwCoordinator,
    /// Contention-isolated pool of warm retired minor-nursery [`ArenaRegion`](crate::ports::ArenaRegion)s.
    pub(super) minor_arena_pool: RetiredMinorArenaPool,
    /// Lock-free indicator set `Release` when [`MajorHeap::alloc_shr`] records a scannable block.
    pub(super) has_dirty_direct_shr: AtomicBool,
    /// Lock-free indicator set `Release` when OO inline method caches are active.
    pub(super) has_inline_method_caches: AtomicBool,
    /// Lock-free indicator set `Release` while concurrent major marking (`SatbBarrierMode::ActiveSnapshotAtTheBeginning`) is active.
    pub(super) satb_marking_active: AtomicBool,
    /// Reader-writer table of `Callback.register` and built-in exception slots.
    pub(super) named_values: RwLock<BTreeMap<String, Box<CamlValue>>>,
    /// Reader-writer table of per-channel mutexes isolating I/O from GC and other channels.
    pub(super) channels: RwLock<ChannelTable>,
    /// Reader-writer C global and generational root registry isolated from `major_heap` allocation.
    pub(super) global_roots: RwLock<GlobalRootSet>,
    /// Reader-writer `.llvm_stackmaps` / `@olang_frametable_*` PC registry shared lock-free across domains.
    pub(super) frametables: RwLock<FrametableRegistry>,
    /// Shared major heap, custom ops, and events state.
    pub(super) inner: Mutex<GlobalFfiInner>,
}

/// Built-in standard OCaml exception names pre-registered in `named_values`.
pub(super) const BUILTIN_EXN_NAMES: [&str; 12] = [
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
pub(super) static BOOTSTRAP_GLOBAL_ROOTS: [AtomicUsize; BOOTSTRAP_GLOBAL_ROOT_CAP] =
    [const { AtomicUsize::new(0) }; BOOTSTRAP_GLOBAL_ROOT_CAP];

/// Monotonic count of entries written into [`BOOTSTRAP_GLOBAL_ROOTS`].
pub(super) static BOOTSTRAP_GLOBAL_ROOT_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Function-pointer signature installed in [`HOOK_REGISTER_GLOBAL_ROOT`].
pub(super) type RegisterGlobalRootHookFn = fn(*mut u64);

/// Lock-free registration hook switched on once [`global_runtime`] initializes.
pub(super) static HOOK_REGISTER_GLOBAL_ROOT: std::sync::atomic::AtomicPtr<()> =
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
pub(super) fn ensure_bigarray_custom_ops_registered() {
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
pub(super) fn ensure_runtime_events_mmap_configured() {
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
pub(super) fn global_runtime() -> &'static GlobalFfiRuntime {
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

/// Queries the calling OS thread's `(stack_top, (guard_low, guard_high))` geometry once on domain attach
/// so conservative GC scanning covers caller frames and `SIGSEGV`/`SIGBUS` handlers classify stack overflows lock-free.
///
/// # Arguments
/// * `fallback_sp` - Observed stack pointer inside runtime attachment.
///
/// # Returns
/// Pair `(stack_top, (guard_low, guard_high))`.
pub(super) fn query_os_thread_stack_geometry(fallback_sp: usize) -> (usize, (usize, usize)) {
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
        let (low, sz, gsz) = unsafe {
            let mut attr: libc::pthread_attr_t = core::mem::zeroed();
            let mut base: *mut c_void = ptr::null_mut();
            let mut sz_out: usize = 0;
            let mut gsz_out: usize = 0;
            let _ = libc::pthread_getattr_np(libc::pthread_self(), &raw mut attr);
            let _ = libc::pthread_attr_getstack(&raw const attr, &raw mut base, &raw mut sz_out);
            let _ = libc::pthread_attr_getguardsize(&raw const attr, &raw mut gsz_out);
            let _ = libc::pthread_attr_destroy(&raw mut attr);
            (base.addr(), sz_out, gsz_out)
        };
        let guard = gsz.max(65_536);
        (
            low.saturating_add(sz).max(fallback_sp),
            (low.saturating_sub(guard), low),
        )
    }
    #[cfg(any(target_os = "freebsd", target_os = "netbsd", target_os = "openbsd"))]
    {
        // SAFETY: `pthread_attr_init` / `pthread_attr_get_np` / `pthread_attr_destroy` query the calling BSD thread.
        unsafe {
            let mut attr: libc::pthread_attr_t = core::mem::zeroed();
            if libc::pthread_attr_init(&raw mut attr) == 0 {
                let got = libc::pthread_attr_get_np(libc::pthread_self(), &raw mut attr);
                let mut base: *mut c_void = ptr::null_mut();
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
    #[cfg(windows)]
    {
        unsafe extern "system" {
            /// Queries the calling Win32 thread's reserved `[low_limit, high_limit)` stack bounds.
            fn GetCurrentThreadStackLimits(low_limit: *mut usize, high_limit: *mut usize);
        }
        let mut low_lim: usize = 0;
        let mut high_lim: usize = 0;
        // SAFETY: `GetCurrentThreadStackLimits` writes the calling Win32 thread's `DeallocationStack` and `StackBase`.
        unsafe { GetCurrentThreadStackLimits(&raw mut low_lim, &raw mut high_lim) };
        (
            high_lim.max(fallback_sp),
            (low_lim, low_lim.saturating_add(16_384)),
        )
    }
    #[cfg(not(any(
        target_vendor = "apple",
        all(target_os = "linux", not(target_env = "musl")),
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "openbsd",
        windows,
    )))]
    {
        core::sync::atomic::compiler_fence(Ordering::SeqCst);
        (fallback_sp, (0, 0))
    }
}

/// Emits a live [`RuntimePhase`] `Begin`/`End` event when `Runtime_events` is active (`1` relaxed load when idle).
///
/// # Arguments
/// * `dom_id` - Emitting domain identifier.
/// * `edge` - [`PhaseEdge::Begin`] or [`PhaseEdge::End`].
/// * `phase` - [`RuntimePhase`] variant.
pub(super) fn emit_live_runtime_phase_if_active(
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
pub(super) fn emit_live_runtime_counter_if_active(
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
pub(super) fn emit_live_major_heap_counters_if_active(dom_id: usize) {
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
pub(super) fn emit_live_domain_lifecycle_if_active(dom_id: usize, kind: LifecycleKind) {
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
pub(super) fn with_all_thread_domains<R, F: FnOnce(&mut [Box<ThreadDomainContext>]) -> R>(
    f: F,
) -> R {
    let mut guard = thread_domain_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    f(&mut guard)
}

/// Runs `f` with mutable references to only the non-terminated `live` [`ThreadDomainContext`]s
/// participating in an active STW handshake (`rank 1`).
///
/// Excludes any concurrently exiting thread that has already transitioned to
/// [`DomainExecMode::Terminated`] in `StwCoordinator` prior to removing its entry from
/// `thread_domain_table()`, preventing STW GC from scanning an unmapping OS thread stack.
///
/// # Arguments
/// * `live` - Slice of non-terminated [`DomainId`]s supplied by `StwCoordinator::run_stw_handshake`.
/// * `f` - Closure inspecting or mutating `&mut [&mut ThreadDomainContext]`.
///
/// # Returns
/// Result of `f`.
pub(super) fn with_live_stw_thread_domains<R, F: FnOnce(&mut [&mut ThreadDomainContext]) -> R>(
    live: &[DomainId],
    f: F,
) -> R {
    with_all_thread_domains(|domains| {
        let mut live_refs: Vec<&mut ThreadDomainContext> = domains
            .iter_mut()
            .map(Box::as_mut)
            .filter(|dom| live.contains(&dom.state.domain_id_typed()))
            .collect();
        f(&mut live_refs)
    })
}

/// Routes a signal safepoint interrupt to a **single** eligible domain (preferring the calling
/// domain when attached in `Mutator` mode, else the first `Mutator` domain, else the first attached
/// domain) so asynchronous signals do not stall all peer domains.
pub(super) fn interrupt_single_eligible_domain_for_signal() {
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
pub(super) fn clear_all_domains_signal_interrupt() {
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
pub(super) struct ScopedMutatorEntry {
    /// `Some(dom)` when this guard transitioned `dom` from `BlockingSection` to `Mutator`.
    pub(super) reenter_blocking: Option<DomainId>,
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
    pub(super) fn enter(caller_sp: usize) -> Self {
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
/// * `preassigned_id` - Domain identifier reserved on the spawning parent thread via [`allocate_fresh_domain_id`](super::allocate_fresh_domain_id).
#[cfg(any(not(target_family = "wasm"), olang_wasm_threads))]
pub(super) fn attach_thread_domain_with_id(preassigned_id: usize) {
    let _ = attach_current_thread_domain_inner(Some(preassigned_id));
}

/// Returns the non-null `*mut ThreadDomainContext` for the calling OS thread via zero-cost TLS lookup.
///
/// # Returns
/// Non-null `*mut ThreadDomainContext`.
#[inline(never)]
pub(super) fn ensure_thread_domain_ctx_ptr() -> *mut ThreadDomainContext {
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
pub(super) fn with_channel_mut<R, F: FnOnce(&mut program_entry::RuntimeChannel) -> R>(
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
pub(super) fn with_channels_read<R, F: FnOnce(&ChannelTable) -> R>(f: F) -> R {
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
pub(super) fn with_channels_write<R, F: FnOnce(&mut ChannelTable) -> R>(f: F) -> R {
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
pub(super) fn with_thread_domain<R, F: FnOnce(&mut ThreadDomainContext) -> R>(f: F) -> R {
    let ctx_ptr = ensure_thread_domain_ctx_ptr();
    // SAFETY: `ctx_ptr` points to a heap-pinned `Box<ThreadDomainContext>` owned exclusively by this thread.
    unsafe { f(&mut *ctx_ptr) }
}

/// Ensures the calling thread has an attached [`ThreadDomainContext`], returning its `*mut CamlDomainState`.
///
/// # Returns
/// Non-null `*mut CamlDomainState`.
#[inline(never)]
pub(super) fn ensure_thread_domain_ptr() -> *mut CamlDomainState {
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
pub(super) fn with_global_roots_write<R, F: FnOnce(&mut GlobalRootSet) -> R>(f: F) -> R {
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
pub(super) fn with_frametables_write<R, F: FnOnce(&mut FrametableRegistry) -> R>(f: F) -> R {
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
pub(super) fn with_gc_roots_and_frametables<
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
pub(super) fn poll_current_domain_stw_if_attached() {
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
pub(super) fn with_gc_roots_frametables_and_inner<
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
pub(super) fn with_gc_roots_frametables_and_inner_no_poll<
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
pub(super) fn with_global_inner_no_poll<R, F: FnOnce(&mut GlobalFfiInner) -> R>(f: F) -> R {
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
pub(super) fn with_global_inner<R, F: FnOnce(&mut GlobalFfiInner) -> R>(f: F) -> R {
    let rt = global_runtime();
    let mut guard = lock_inner_stw_aware(rt);
    let out = f(&mut guard);
    sync_global_inner_atomic_flags(rt, &guard);
    drop(guard);
    out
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
