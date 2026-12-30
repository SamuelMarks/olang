// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! OCaml 5 domain-multiplexed system threads (`Thread` / `systhreads`).
//!
//! Multiplexes `Thread.create` OS threads onto the **calling domain's runtime lock, `2 MiB` minor
//! nursery, and `Domain.DLS` state** so threads created on the same domain share `Domain.DLS`,
//! allocate `0` extra `2 MiB` minor arenas, cooperate via FIFO ticket-ordered domain lock handoff
//! across `caml_release_runtime_system` / `caml_acquire_runtime_system` and `caml_thread_yield`,
//! and expose every suspended sibling systhread's native stack, `local_roots`, effect fibers, and
//! `Thread.t` descriptor to Minor and Major GC root scanning.

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::ptr;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};

use olang_types::ocaml_abi::OcamlInt63;

use crate::domain::{AbiPtr64, CamlRootsBlock, DomainId};
use crate::ffi::StackFirstBuf;
use crate::value::RuntimeValue;

use super::{
    ActiveExnTrap, AllocTarget, DomainExitToken, ThreadDomainContext, alloc_block_internal,
    caml_acquire_runtime_system, caml_release_runtime_system, catch_caml_exception,
    concurrency_and_gc, ensure_thread_domain_ctx_ptr, ensure_thread_domain_ptr, fiber_engine,
    global_runtime, or_raise_invalid_arg, query_os_thread_stack_geometry,
    raise_named_with_rust_str, runtime_ops::olang_rt_apply1, signals, tls_clear_domain_ctx,
    tls_set_domain_ctx, with_global_roots_write, write_block_words_unchecked,
};

/// Global monotonic `Thread.id` counter (`0` is reserved for the main domain's initial systhread).
static NEXT_SYSTHREAD_ID: AtomicI64 = AtomicI64::new(1);

/// Global directory mapping spawned `tid -> Weak<DomainSysthreadCoord>` so `Thread.join` works both within and across domains.
static SYSTHREAD_HOME_COORDS: OnceLock<Mutex<BTreeMap<i64, Weak<DomainSysthreadCoord>>>> =
    OnceLock::new();

thread_local! {
    /// Per-OS-thread binding `(systhread_id, raw_coord_ptr)` when attached to a domain systhread pool.
    static SYSTHREAD_BINDING: Cell<Option<(i64, *const DomainSysthreadCoord)>> = const { Cell::new(None) };
}

/// Clears any thread-local systhread coordinator binding prior to detaching a `ThreadDomainContext`.
pub(crate) fn clear_thread_systhread_binding() {
    SYSTHREAD_BINDING.with(|cell| cell.set(None));
}

/// Returns the process-wide `tid -> Weak<DomainSysthreadCoord>` table.
///
/// # Returns
/// Static mutex-guarded map of spawned systhread home coordinators.
fn systhread_home_table() -> &'static Mutex<BTreeMap<i64, Weak<DomainSysthreadCoord>>> {
    SYSTHREAD_HOME_COORDS.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Per-systhread execution state swapped in and out of [`ThreadDomainContext`] on domain lock handoff.
pub(super) struct SavedSysthreadExecState {
    /// Saved `<caml/memory.h>` `CAMLparam*` `local_roots` linked-list head.
    pub(super) local_roots: AbiPtr64<CamlRootsBlock>,
    /// Saved `CamlDomainState::exn_handler` inline/C exception trap chain head.
    pub(super) exn_handler: AbiPtr64<u8>,
    /// Saved `CamlDomainState::fiber_tail_elig` tail-call eligibility flag.
    pub(super) fiber_tail_elig: u64,
    /// Saved `CamlDomainState::current_stack` active OCaml fiber descriptor pointer.
    pub(super) current_stack: AbiPtr64<u8>,
    /// Saved `CamlDomainState::c_stack` active domain C-stack descriptor pointer.
    pub(super) c_stack: AbiPtr64<u8>,
    /// Saved per-systhread caught OCaml exception value word (`ThreadDomainContext::caught_exn_slot`).
    pub(super) caught_exn_val: u64,
    /// Saved per-systhread hardware coroutine fiber engine and native root stack top.
    pub(super) hw_fibers: fiber_engine::DomainFiberEngine,
    /// Saved dynamic exception trap frames (`olang_rt_push_exn_trap`).
    pub(super) dynamic_traps: BTreeMap<i64, Box<ActiveExnTrap>>,
    /// Saved next dynamic trap token counter.
    pub(super) next_trap_tok: i64,
    /// Saved OS thread stack guard-page interval `[low, high)`.
    pub(super) os_stack_guard_range: (usize, usize),
    /// Native stack pointer captured when this systhread entered a blocking section or yielded.
    pub(super) last_sp: usize,
    /// Registered paused-context stack-pointer key (`0` when no paused context was recorded).
    pub(super) paused_sp: usize,
    /// GC-rooted 1-field OCaml `Thread.t` descriptor block word (`[Val_int(tid)]`).
    pub(super) descriptor_slot: Box<u64>,
}

// SAFETY: Access to `SavedSysthreadExecState` is serialized by `DomainSysthreadCoord::inner`.
unsafe impl Send for SavedSysthreadExecState {}

/// Mutex-protected scheduling and root-tracking table for one domain's multiplexed systhreads.
struct DomainSysthreadInner {
    /// Next FIFO ticket number dispensed to an acquiring systhread.
    next_ticket: u64,
    /// Ticket number currently permitted to hold the domain mutator lock.
    serving_ticket: u64,
    /// Active systhread's GC-rooted OCaml `Thread.t` descriptor slot while running.
    active_desc_slot: Option<Box<u64>>,
    /// Suspended sibling systhreads on this domain awaiting wakeup or turn acquisition.
    suspended: BTreeMap<i64, SavedSysthreadExecState>,
    /// Set of spawned child systhread IDs that have not yet exited (`caml_thread_join`).
    live_tids: BTreeSet<i64>,
    /// Join handles for spawned OS systhreads keyed by `tid`, reclaimed on `caml_thread_join`.
    #[cfg(any(not(target_family = "wasm"), olang_wasm_threads))]
    join_handles: BTreeMap<i64, std::thread::JoinHandle<()>>,
}

/// Shared coordinator multiplexing OS systhreads onto a single domain's [`ThreadDomainContext`].
pub(crate) struct DomainSysthreadCoord {
    /// Owning [`DomainId`].
    domain_id: DomainId,
    /// Pinned heap address of the owning `Box<ThreadDomainContext>` in `thread_domain_table()`.
    tctx_addr: usize,
    /// Scheduling state, suspended thread root map, and live thread set.
    inner: Mutex<DomainSysthreadInner>,
    /// Condition variable waking ticket waiters when the active systhread releases the domain lock.
    turn_cv: Condvar,
    /// Condition variable waking `Thread.join` waiters when a systhread terminates.
    join_cv: Condvar,
}

impl DomainSysthreadCoord {
    /// Allocates a fresh [`DomainSysthreadCoord`] initialized with the domain's root systhread `root_tid`.
    ///
    /// # Arguments
    /// * `domain_id` - Owning [`DomainId`].
    /// * `tctx_addr` - Heap address of the owning [`ThreadDomainContext`].
    /// * `root_tid` - Initial systhread identifier (`0` on main domain, fresh ID on child domains).
    /// * `root_desc_raw` - Major-heap OCaml `Thread.t` descriptor block word for `root_tid`.
    ///
    /// # Returns
    /// Reference-counted [`DomainSysthreadCoord`].
    fn new_with_root(
        domain_id: DomainId,
        tctx_addr: usize,
        root_tid: i64,
        root_desc_raw: u64,
    ) -> Arc<Self> {
        let _ = root_tid;
        Arc::new(Self {
            domain_id,
            tctx_addr,
            inner: Mutex::new(DomainSysthreadInner {
                next_ticket: 1,
                serving_ticket: 0,
                active_desc_slot: Some(Box::new(root_desc_raw)),
                suspended: BTreeMap::new(),
                live_tids: BTreeSet::new(),
                #[cfg(any(not(target_family = "wasm"), olang_wasm_threads))]
                join_handles: BTreeMap::new(),
            }),
            turn_cv: Condvar::new(),
            join_cv: Condvar::new(),
        })
    }
}

/// Allocates a 1-field major-heap OCaml `Thread.t` descriptor block `[Val_int(tid)]`.
///
/// # Arguments
/// * `tid` - Integer systhread identifier.
///
/// # Returns
/// Major-heap `Thread.t` [`RuntimeValue`].
fn alloc_thread_descriptor_major(tid: i64) -> RuntimeValue {
    let tid_imm = RuntimeValue::from_i64_wrapping(tid).raw();
    let blk = or_raise_invalid_arg(alloc_block_internal(1, 0, AllocTarget::MajorOnly));
    // SAFETY: `blk` was freshly allocated with 1 payload word.
    unsafe { write_block_words_unchecked(blk, &[tid_imm]) };
    blk
}

/// Ensures the calling domain has an initialized [`DomainSysthreadCoord`] and attaches the calling
/// root thread to `SYSTHREAD_BINDING` if not already bound.
///
/// # Returns
/// Pair `(calling_tid, Arc<DomainSysthreadCoord>)`.
fn ensure_current_domain_systhread_coord() -> (i64, Arc<DomainSysthreadCoord>) {
    if let Some((tid, raw_coord)) = SYSTHREAD_BINDING.with(Cell::get) {
        // SAFETY: `ThreadDomainContext::systhread_coord` holds a strong `Arc` keeping `raw_coord` valid.
        let coord = unsafe {
            Arc::increment_strong_count(raw_coord);
            Arc::from_raw(raw_coord)
        };
        return (tid, coord);
    }
    let tctx_ptr = ensure_thread_domain_ctx_ptr();
    // SAFETY: Calling thread holds its own `ThreadDomainContext`.
    let dom_id = unsafe { (*tctx_ptr).state.domain_id_typed() };
    let root_tid = if dom_id.0 == 0 {
        0
    } else {
        NEXT_SYSTHREAD_ID.fetch_add(1, Ordering::SeqCst)
    };
    let root_desc = alloc_thread_descriptor_major(root_tid);
    let coord =
        DomainSysthreadCoord::new_with_root(dom_id, tctx_ptr.addr(), root_tid, root_desc.raw());
    let raw_ptr = Arc::as_ptr(&coord);
    // SAFETY: Storing `coord` on the calling domain's `ThreadDomainContext`.
    unsafe {
        (*tctx_ptr).systhread_coord = Some(Arc::clone(&coord));
    }
    SYSTHREAD_BINDING.with(|cell| cell.set(Some((root_tid, raw_ptr))));
    (root_tid, coord)
}

/// Releases the calling systhread's multiplexed domain lock, saves its per-thread execution state,
/// transitions `StwCoordinator` to `BlockingSection`, and wakes the next FIFO ticket waiter.
///
/// # Arguments
/// * `caller_sp` - Native stack pointer at the blocking-section entry site.
///
/// # Returns
/// `true` if handled via multiplexed systhread handoff, or `false` if the thread is not systhread-bound.
pub(crate) fn try_systhread_release_domain(caller_sp: usize) -> bool {
    let Some((tid, raw_coord)) = SYSTHREAD_BINDING.with(Cell::get) else {
        return false;
    };
    // SAFETY: `raw_coord` remains live in `ThreadDomainContext::systhread_coord` for the domain's lifetime.
    let coord = unsafe { &*raw_coord };
    let tctx_ptr = ptr::with_exposed_provenance_mut::<ThreadDomainContext>(coord.tctx_addr);
    let mut guard = coord
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let desc_slot = guard.active_desc_slot.take().unwrap_or_default();
    // SAFETY: `tid` currently owns `tctx_ptr` under `coord.inner`.
    unsafe {
        let bounds = (*tctx_ptr)
            .hw_fibers
            .active_fiber_stack_bounds()
            .unwrap_or((0, 0));
        let (eff_sp, mc_opt) =
            crate::arch::capture_blocking_caller_paused_context(caller_sp, bounds);
        let paused_sp = crate::arch::record_optional_paused_context_for_sp(eff_sp, mc_opt);
        let local_roots = core::mem::take(&mut (*tctx_ptr).state.local_roots);
        let exn_handler = core::mem::take(&mut (*tctx_ptr).state.exn_handler);
        let fiber_tail_elig = core::mem::take(&mut (*tctx_ptr).state.fiber_tail_elig);
        let current_stack = core::mem::take(&mut (*tctx_ptr).state.current_stack);
        let c_stack = core::mem::take(&mut (*tctx_ptr).state.c_stack);
        let caught_exn_val =
            core::mem::replace(&mut *(*tctx_ptr).caught_exn_slot, RuntimeValue::UNIT.raw());
        let hw_fibers = core::mem::replace(
            &mut (*tctx_ptr).hw_fibers,
            fiber_engine::DomainFiberEngine::new(eff_sp),
        );
        let dynamic_traps = core::mem::take(&mut (*tctx_ptr).dynamic_traps);
        let next_trap_tok = (*tctx_ptr).next_trap_tok;
        (*tctx_ptr).next_trap_tok = 1;
        let os_stack_guard_range = (*tctx_ptr).os_stack_guard_range;
        (*tctx_ptr)
            .last_safepoint_sp
            .store(eff_sp, Ordering::Release);
        guard.suspended.insert(
            tid,
            SavedSysthreadExecState {
                local_roots,
                exn_handler,
                fiber_tail_elig,
                current_stack,
                c_stack,
                caught_exn_val,
                hw_fibers,
                dynamic_traps,
                next_trap_tok,
                os_stack_guard_range,
                last_sp: eff_sp,
                paused_sp,
                descriptor_slot: desc_slot,
            },
        );
    }
    let _ = global_runtime().stw.enter_blocking_section(coord.domain_id);
    guard.serving_ticket = guard.serving_ticket.wrapping_add(1);
    drop(guard);
    coord.turn_cv.notify_all();
    true
}

/// Acquires the multiplexed domain lock in FIFO ticket order, transitions `StwCoordinator` back to
/// `Mutator` without holding `coord.inner` across STW barriers, and restores this systhread's state.
///
/// # Returns
/// `true` if handled via multiplexed systhread handoff, or `false` if the thread is not systhread-bound.
pub(crate) fn try_systhread_acquire_domain() -> bool {
    let Some((tid, raw_coord)) = SYSTHREAD_BINDING.with(Cell::get) else {
        return false;
    };
    // SAFETY: `raw_coord` remains live in `ThreadDomainContext::systhread_coord`.
    let coord = unsafe { &*raw_coord };
    systhread_claim_and_restore(coord, tid);
    true
}

/// Restores a [`SavedSysthreadExecState`] back onto `tctx_ptr` and `active_desc_slot`.
///
/// # Arguments
/// * `tctx_ptr` - Domain context pointer claimed by the resuming systhread.
/// * `active_desc_slot` - Active descriptor root slot on [`DomainSysthreadInner`].
/// * `saved` - Previously saved per-systhread execution state.
fn restore_saved_systhread_state(
    tctx_ptr: *mut ThreadDomainContext,
    active_desc_slot: &mut Option<Box<u64>>,
    saved: SavedSysthreadExecState,
) {
    crate::arch::remove_paused_context_for_sp(saved.paused_sp);
    // SAFETY: Caller has exclusively claimed `tctx_ptr` and entered `Mutator` mode.
    unsafe {
        (*tctx_ptr).state.local_roots = saved.local_roots;
        (*tctx_ptr).state.exn_handler = saved.exn_handler;
        (*tctx_ptr).state.fiber_tail_elig = saved.fiber_tail_elig;
        (*tctx_ptr).state.current_stack = saved.current_stack;
        (*tctx_ptr).state.c_stack = saved.c_stack;
        *(*tctx_ptr).caught_exn_slot = saved.caught_exn_val;
        (*tctx_ptr).hw_fibers = saved.hw_fibers;
        (*tctx_ptr).dynamic_traps = saved.dynamic_traps;
        (*tctx_ptr).next_trap_tok = saved.next_trap_tok;
        (*tctx_ptr).os_stack_guard_range = saved.os_stack_guard_range;
        (*tctx_ptr)
            .last_safepoint_sp
            .store(saved.last_sp, Ordering::Release);
    }
    *active_desc_slot = Some(saved.descriptor_slot);
}

/// Waits for a FIFO ticket on `coord`, runs `leave_blocking_section` unlocked so STW root scans can
/// inspect `coord.inner.suspended` deadlock-free, and restores `tid`'s saved state onto `tctx`.
///
/// # Arguments
/// * `coord` - Domain's [`DomainSysthreadCoord`].
/// * `tid` - Acquiring systhread identifier.
fn systhread_claim_and_restore(coord: &DomainSysthreadCoord, tid: i64) {
    let mut guard = coord
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let my_ticket = guard.next_ticket;
    guard.next_ticket = guard.next_ticket.wrapping_add(1);
    while guard.serving_ticket != my_ticket {
        guard = coord
            .turn_cv
            .wait(guard)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
    }
    drop(guard);

    let _ = global_runtime().stw.leave_blocking_section(coord.domain_id);

    let mut guard = coord
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let tctx_ptr = ptr::with_exposed_provenance_mut::<ThreadDomainContext>(coord.tctx_addr);
    let removed = guard.suspended.remove(&tid);
    let _ = removed
        .map(|saved| restore_saved_systhread_state(tctx_ptr, &mut guard.active_desc_slot, saved));
    drop(guard);
}

/// Appends stack scan ranges, `Thread.t` descriptor slots, and `local_roots` chains for all
/// suspended sibling systhreads (plus the active systhread's descriptor slot) on `tctx`.
///
/// # Arguments
/// * `tctx` - Domain context being scanned during Minor or Major GC.
/// * `ranges` - Destination `(low_sp, high_sp)` native stack range buffer.
/// * `extra_slots` - Destination direct `*mut u64` root slot buffer.
/// * `saved_chains` - Destination `*mut CamlRootsBlock` chain buffer.
pub(super) fn collect_suspended_systhread_scan_into(
    tctx: &ThreadDomainContext,
    ranges: &mut StackFirstBuf<(usize, usize), 4>,
    extra_slots: &mut StackFirstBuf<*mut u64, 32>,
    saved_chains: &mut StackFirstBuf<*mut CamlRootsBlock, 4>,
) {
    let Some(coord) = tctx.systhread_coord.as_ref() else {
        return;
    };
    let mut guard = coord
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(desc_box) = guard.active_desc_slot.as_mut() {
        extra_slots.push(&raw mut **desc_box);
    }
    for saved in guard.suspended.values_mut() {
        extra_slots.push(&raw mut *saved.descriptor_slot);
        extra_slots.push(&raw mut saved.caught_exn_val);
        if !saved.local_roots.is_null() {
            saved_chains.push(saved.local_roots.as_mut_ptr());
        }
        saved.hw_fibers.collect_active_and_parent_gc_scan_into(
            saved.last_sp,
            ranges,
            extra_slots,
            saved_chains,
        );
        saved.hw_fibers.collect_all_continuations_minor_scan_into(
            ranges,
            extra_slots,
            saved_chains,
        );
    }
}

/// Appends suspended sibling systhread stack ranges, descriptor slots, and `local_roots` chains into `Vec` buffers.
///
/// # Arguments
/// * `tctx` - Domain context being scanned during Minor/Major GC or compaction.
/// * `ranges` - Destination `(low_sp, high_sp)` native stack ranges.
/// * `extra_slots` - Destination direct `*mut u64` root slots.
/// * `saved_chains` - Destination `*mut CamlRootsBlock` chains.
pub(super) fn collect_suspended_systhread_vec_into(
    tctx: &ThreadDomainContext,
    ranges: &mut Vec<(usize, usize)>,
    extra_slots: &mut Vec<*mut u64>,
    saved_chains: &mut Vec<*mut CamlRootsBlock>,
) {
    let mut r_buf = StackFirstBuf::<(usize, usize), 4>::new((0, 0));
    let mut s_buf = StackFirstBuf::<*mut u64, 32>::new(ptr::null_mut());
    let mut c_buf = StackFirstBuf::<*mut CamlRootsBlock, 4>::new(ptr::null_mut());
    collect_suspended_systhread_scan_into(tctx, &mut r_buf, &mut s_buf, &mut c_buf);
    ranges.extend_from_slice(r_buf.as_slice());
    extra_slots.extend_from_slice(s_buf.as_slice());
    saved_chains.extend_from_slice(c_buf.as_slice());
}

/// Spawns a new OS systhread multiplexed onto the calling domain's [`ThreadDomainContext`].
///
/// # Arguments
/// * `closure_rv` - `unit -> unit` OCaml entry closure [`RuntimeValue`].
/// * `caller_sp` - Caller stack pointer used if `closure_rv` requires minor-to-major promotion.
///
/// # Returns
/// Major-heap OCaml `Thread.t` descriptor block `[Val_int(child_tid)]` bits.
fn spawn_multiplexed_systhread(closure_rv: RuntimeValue, caller_sp: usize) -> i64 {
    if concurrency_and_gc::is_single_threaded_wasm_mode() {
        raise_named_with_rust_str(
            "Sys_error",
            "Thread.create: unsupported on single-threaded Wasm",
        );
    }
    let (_, coord) = ensure_current_domain_systhread_coord();
    let [promoted_closure] = concurrency_and_gc::promote_values_to_major([closure_rv], caller_sp);
    let mut pin_closure = Box::new(promoted_closure.raw());
    let pin_addr = (&raw mut *pin_closure).expose_provenance();
    with_global_roots_write(|roots| {
        let _ = roots.register_global(ptr::with_exposed_provenance_mut::<u64>(pin_addr));
    });
    let child_tid = NEXT_SYSTHREAD_ID.fetch_add(1, Ordering::SeqCst);
    let child_desc = alloc_thread_descriptor_major(child_tid);
    let child_desc_raw = child_desc.raw();

    systhread_home_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(child_tid, Arc::downgrade(&coord));
    let mut guard = coord
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.live_tids.insert(child_tid);
    let child_coord = Arc::clone(&coord);
    #[cfg(any(not(target_family = "wasm"), olang_wasm_threads))]
    {
        let handle = std::thread::spawn(move || {
            run_multiplexed_systhread_body(&child_coord, child_tid, child_desc_raw, pin_addr);
            drop(pin_closure);
        });
        guard.join_handles.insert(child_tid, handle);
        drop(guard);
    }
    #[cfg(all(target_family = "wasm", not(olang_wasm_threads)))]
    {
        drop(guard);
        run_multiplexed_systhread_body(&child_coord, child_tid, child_desc_raw, pin_addr);
        drop(pin_closure);
    }
    child_desc_raw.cast_signed()
}

/// Entry routine executed on a newly spawned OS systhread multiplexed onto `coord`.
///
/// # Arguments
/// * `coord` - Parent domain's [`DomainSysthreadCoord`].
/// * `child_tid` - Assigned systhread ID.
/// * `child_desc_raw` - Major-heap `Thread.t` descriptor word.
/// * `pin_addr` - Global-root slot address holding the entry closure word.
fn run_multiplexed_systhread_body(
    coord: &Arc<DomainSysthreadCoord>,
    child_tid: i64,
    child_desc_raw: u64,
    pin_addr: usize,
) {
    let stack_anchor: u64 = 0;
    let init_sp = (&raw const stack_anchor).addr();
    let (stack_top, os_guard) = query_os_thread_stack_geometry(init_sp);
    #[cfg(unix)]
    let _alt_stack = signals::PosixAltSignalStack::install_for_current_thread();

    let tctx_ptr = ptr::with_exposed_provenance_mut::<ThreadDomainContext>(coord.tctx_addr);
    tls_set_domain_ctx(tctx_ptr, DomainExitToken::UNATTACHED);
    SYSTHREAD_BINDING.with(|c| c.set(Some((child_tid, Arc::as_ptr(coord)))));

    {
        let mut guard = coord
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.suspended.insert(
            child_tid,
            SavedSysthreadExecState {
                local_roots: AbiPtr64::null(),
                exn_handler: AbiPtr64::null(),
                fiber_tail_elig: 0,
                current_stack: AbiPtr64::null(),
                c_stack: AbiPtr64::null(),
                caught_exn_val: RuntimeValue::UNIT.raw(),
                hw_fibers: fiber_engine::DomainFiberEngine::new(stack_top),
                dynamic_traps: BTreeMap::new(),
                next_trap_tok: 1,
                os_stack_guard_range: os_guard,
                last_sp: init_sp,
                paused_sp: 0,
                descriptor_slot: Box::new(child_desc_raw),
            },
        );
    }

    systhread_claim_and_restore(coord, child_tid);
    signals::poll_and_deliver_pending_signals();

    // SAFETY: Reading pinned closure word while holding the domain mutator lock.
    let closure_raw = unsafe { ptr::with_exposed_provenance::<u64>(pin_addr).read() };
    with_global_roots_write(|roots| {
        roots.remove_global(ptr::with_exposed_provenance_mut::<u64>(pin_addr));
    });

    let ds = ensure_thread_domain_ptr();
    let _ = catch_caml_exception(|| {
        // SAFETY: Executing `closure ()` on the multiplexed domain under an exception trap.
        let r = unsafe {
            olang_rt_apply1(
                ds,
                closure_raw.cast_signed(),
                RuntimeValue::UNIT.raw().cast_signed(),
            )
        };
        RuntimeValue::from_raw(r.cast_unsigned())
    });

    finalize_exiting_systhread(coord, child_tid);
}

/// Detaches a terminating child systhread from `coord`, notifies `Thread.join` waiters, and hands
/// off the domain lock to the next waiting systhread.
///
/// # Arguments
/// * `coord` - Domain's [`DomainSysthreadCoord`].
/// * `child_tid` - Exiting systhread ID.
fn finalize_exiting_systhread(coord: &DomainSysthreadCoord, child_tid: i64) {
    let tctx_ptr = ptr::with_exposed_provenance_mut::<ThreadDomainContext>(coord.tctx_addr);
    SYSTHREAD_BINDING.with(|c| c.set(None));
    let _ = tls_clear_domain_ctx();

    let mut guard = coord
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _ = guard.active_desc_slot.take();
    let _ = guard.live_tids.remove(&child_tid);
    // SAFETY: Clearing per-thread fields and replacing `hw_fibers` with a zero-range engine
    // before Windows `NtTerminateThread` unmaps the exiting systhread's user stack.
    let retired_fibers = unsafe {
        (*tctx_ptr).state.local_roots = AbiPtr64::null();
        (*tctx_ptr).state.exn_handler = AbiPtr64::null();
        (*tctx_ptr).state.fiber_tail_elig = 0;
        (*tctx_ptr).state.current_stack = AbiPtr64::null();
        (*tctx_ptr).state.c_stack = AbiPtr64::null();
        *(*tctx_ptr).caught_exn_slot = RuntimeValue::UNIT.raw();
        (*tctx_ptr).dynamic_traps.clear();
        (*tctx_ptr).next_trap_tok = 1;
        (*tctx_ptr).os_stack_guard_range = (0, 0);
        (*tctx_ptr).last_safepoint_sp.store(0, Ordering::Release);
        core::mem::replace(
            &mut (*tctx_ptr).hw_fibers,
            fiber_engine::DomainFiberEngine::new(0),
        )
    };
    let _ = global_runtime().stw.enter_blocking_section(coord.domain_id);
    guard.serving_ticket = guard.serving_ticket.wrapping_add(1);
    drop(guard);
    drop(retired_fibers);
    coord.join_cv.notify_all();
    coord.turn_cv.notify_all();
}

/// Reads the `tid` field (`Val_int(tid)`) from an OCaml `Thread.t` descriptor value.
///
/// # Arguments
/// * `desc_rv` - OCaml `Thread.t` descriptor block `[Val_int(tid)]` (or immediate integer).
///
/// # Returns
/// Decoded `i64` thread ID.
fn decode_thread_descriptor_id(desc_rv: RuntimeValue) -> i64 {
    if let Ok(n) = desc_rv.to_int63() {
        return n.raw();
    }
    // SAFETY: Reading field `0` of 1-field `Thread.t` block while holding the domain lock.
    unsafe {
        desc_rv
            .read_field(0)
            .and_then(RuntimeValue::to_int63)
            .map_or(0, OcamlInt63::raw)
    }
}

/// Blocks until systhread `target_tid` terminates, releasing the calling domain's lock while waiting.
///
/// # Arguments
/// * `target_tid` - Target systhread identifier from `Thread.id`.
fn join_multiplexed_systhread(target_tid: i64) {
    let (self_tid, _) = ensure_current_domain_systhread_coord();
    if target_tid == self_tid {
        raise_named_with_rust_str("Sys_error", "Thread.join: cannot join current thread");
    }
    let target_coord_opt = systhread_home_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&target_tid)
        .and_then(Weak::upgrade);
    let Some(target_coord) = target_coord_opt else {
        return;
    };
    // SAFETY: Release domain lock so `target_tid` (which may share this domain!) can run and exit.
    unsafe { caml_release_runtime_system() };
    let mut guard = target_coord
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    while guard.live_tids.contains(&target_tid) {
        guard = target_coord
            .join_cv
            .wait(guard)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
    }
    #[cfg(any(not(target_family = "wasm"), olang_wasm_threads))]
    let handle_opt = guard.join_handles.remove(&target_tid);
    drop(guard);
    let _ = systhread_home_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&target_tid);
    #[cfg(any(not(target_family = "wasm"), olang_wasm_threads))]
    let _ = handle_opt.map(std::thread::JoinHandle::join);
    // SAFETY: Re-acquire domain mutator lock before returning to OCaml.
    unsafe { caml_acquire_runtime_system() };
}

/// Hands off the calling domain's runtime lock to any waiting sibling systhread (`Thread.yield`).
fn yield_multiplexed_systhread() {
    if let Some((_, raw_coord)) = SYSTHREAD_BINDING.with(Cell::get) {
        // SAFETY: `raw_coord` is valid while `SYSTHREAD_BINDING` is active.
        let coord = unsafe { &*raw_coord };
        let has_waiters = {
            let guard = coord
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.next_ticket != guard.serving_ticket.wrapping_add(1)
        };
        if has_waiters {
            // SAFETY: FIFO ticket release/acquire hands the domain lock to waiting sibling systhreads.
            unsafe { caml_release_runtime_system() };
            std::thread::yield_now();
            unsafe { caml_acquire_runtime_system() };
            return;
        }
    }
    std::thread::yield_now();
}

/// Dispatches `caml_thread_*` runtime primitives (`initialize`, `new`, `self`, `id`, `join`, `yield`).
///
/// # Arguments
/// * `prim` - Runtime primitive symbol name.
/// * `params` - Raw signed `i64` OCaml argument slice.
/// * `caller_sp` - Caller stack pointer for GC root promotion.
///
/// # Returns
/// `Some(result_bits)` when `prim` is a `caml_thread_*` primitive, or `None`.
pub(crate) fn dispatch_systhread_prim(prim: &str, params: &[i64], caller_sp: usize) -> Option<i64> {
    match prim {
        "caml_thread_initialize" => {
            let _ = ensure_current_domain_systhread_coord();
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_thread_new" => {
            let cl_bits = params
                .first()
                .copied()
                .unwrap_or(RuntimeValue::UNIT.raw().cast_signed());
            let cl_rv = RuntimeValue::from_raw(cl_bits.cast_unsigned());
            Some(spawn_multiplexed_systhread(cl_rv, caller_sp))
        }
        "caml_thread_self" => {
            let (_, coord) = ensure_current_domain_systhread_coord();
            let raw = coord
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .active_desc_slot
                .as_ref()
                .map_or(RuntimeValue::UNIT.raw(), |b| **b);
            Some(raw.cast_signed())
        }
        "caml_thread_id" => {
            let desc_bits = params
                .first()
                .copied()
                .unwrap_or(RuntimeValue::UNIT.raw().cast_signed());
            let tid =
                decode_thread_descriptor_id(RuntimeValue::from_raw(desc_bits.cast_unsigned()));
            Some(RuntimeValue::from_i64_wrapping(tid).raw().cast_signed())
        }
        "caml_thread_join" => {
            let desc_bits = params
                .first()
                .copied()
                .unwrap_or(RuntimeValue::UNIT.raw().cast_signed());
            let tid =
                decode_thread_descriptor_id(RuntimeValue::from_raw(desc_bits.cast_unsigned()));
            join_multiplexed_systhread(tid);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_thread_yield" => {
            yield_multiplexed_systhread();
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        _ => None,
    }
}
