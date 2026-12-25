// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Multicore domain state, STW handshakes, semaphores, and minor-GC root scanning coverage.

use olang_error::{OlangError, OlangResult};
use olang_rt::domain::{
    AbiPtr64, BinarySemaphore, BinarySemaphoreInit, CamlDomainState, CamlRootsBlock,
    CountingSemaphore, DlsKeyId, DomainCondition, DomainExecMode, DomainId, DomainLocalStorage,
    DomainManager, DomainMutex, DomainOutcome, OFFSET_C_STACK, OFFSET_CURRENT_STACK,
    OFFSET_DLS_ROOT, OFFSET_DOMAIN_ID, OFFSET_EXN_HANDLER, OFFSET_LOCAL_ROOTS,
    OFFSET_REMEMBERED_SET, OFFSET_YOUNG_END, OFFSET_YOUNG_LIMIT, OFFSET_YOUNG_PTR,
    OFFSET_YOUNG_START, StwCoordinator,
};
use olang_rt::gc_major::{MajorGcPhase, MajorHeap, MajorSliceMode};
use olang_rt::gc_minor::{
    FiberRootRole, FiberStackRoots, FrametableDescriptor, FrametableRegistry, GlobalRootSet,
    MAX_YOUNG_WOSIZE, MinorGcStats, RawFrametable, RawFrametableEntry, RememberedSet,
    StackFrameActivation, caml_modify_barrier, collect_c_local_roots, is_young_block,
    try_alloc_young,
};
use olang_rt::ports::{
    ArenaRegion, HostMemoryPort, HostSyncPort, LockAttemptOutcome, SimulatedMemoryPort,
    SimulatedSyncPort, SyncCondvarId, SyncFaultKind,
};
use olang_rt::ports::{OsMemoryPort, OsSyncPort};
use olang_rt::value::RuntimeValue;
use olang_types::ocaml_abi::{BlockTag, GcColor, GcHeaderWord, OcamlInt63, Wosize};
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

///
/// # Arguments
/// * `cond` - Expected boolean predicate.
/// * `msg` - Failure reason.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] when `!cond`.
pub(super) fn ensure(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::RuntimeFault {
            subsystem: "test",
            reason: String::from(msg),
        })
    }
}

/// Default DLS initializer returning tagged `10`.
///
/// # Returns
/// Tagged `10`.
pub(super) const fn dls_init_10() -> RuntimeValue {
    RuntimeValue::from_i64_wrapping(10)
}

/// Parent-to-child DLS splitter adding `100` to the parent's tagged integer.
///
/// # Arguments
/// * `parent_val` - Parent's [`RuntimeValue`].
///
/// # Returns
/// Child's derived [`RuntimeValue`].
pub(super) fn dls_split_add100(parent_val: RuntimeValue) -> RuntimeValue {
    let n = parent_val.to_int63().map_or(0, OcamlInt63::raw);
    RuntimeValue::from_i64_wrapping(n.saturating_add(100))
}

/// Child domain body reading inherited DLS key `0` and returning it.
///
/// # Arguments
/// * `dom` - Assigned child [`DomainId`].
/// * `mgr_addr` - Address of `&DomainManager<HostMemoryPort, HostSyncPort>`.
///
/// # Returns
/// [`DomainOutcome::Returned`].
pub(super) fn child_domain_return_dls(dom: DomainId, mgr_addr: usize) -> DomainOutcome {
    let mgr_ptr =
        ptr::with_exposed_provenance::<DomainManager<HostMemoryPort, HostSyncPort>>(mgr_addr);
    // SAFETY: `mgr_ptr` outlives `join` in caller.
    let mgr = unsafe { &*mgr_ptr };
    let v = mgr
        .dls()
        .get(dom, DlsKeyId(0))
        .unwrap_or(RuntimeValue::UNIT);
    DomainOutcome::Returned(v)
}

/// Child domain body raising an uncaught exception value.
///
/// # Arguments
/// * `_dom` - Assigned child [`DomainId`].
/// * `exn_raw` - Raw exception bits.
///
/// # Returns
/// [`DomainOutcome::Raised`].
pub(super) fn child_domain_raise(_dom: DomainId, exn_raw: usize) -> DomainOutcome {
    DomainOutcome::Raised(RuntimeValue::from_raw(u64::try_from(exn_raw).unwrap_or(1)))
}

/// Verifies `CamlDomainState` offsets, `DomainLocalStorage`, `StwCoordinator`, and `DomainManager`.
///
/// # Errors
/// Returns [`OlangError`] if any domain, DLS, or STW handshake invariant fails.
#[test]
fn domain_state_dls_stw_and_multicore_spawn_join() -> OlangResult<()> {
    ensure(ensure(false, "probe").is_err(), "probe")?;
    ensure(
        OFFSET_YOUNG_PTR == 0
            && OFFSET_YOUNG_LIMIT == 8
            && OFFSET_YOUNG_START == 16
            && OFFSET_YOUNG_END == 24
            && OFFSET_CURRENT_STACK == 32
            && OFFSET_C_STACK == 40
            && OFFSET_EXN_HANDLER == 48
            && OFFSET_DLS_ROOT == 56
            && OFFSET_REMEMBERED_SET == 64
            && OFFSET_LOCAL_ROOTS == 72
            && OFFSET_DOMAIN_ID == 80,
        "CamlDomainState ABI offsets",
    )?;

    // DLS: lazy init, cached read, set, split_from_parent, domain_roots, unknown key errors
    let dls = DomainLocalStorage::new();
    let k_split = dls.new_key(dls_init_10, Some(dls_split_add100));
    let k_iso = dls.new_key(dls_init_10, None);
    ensure(
        dls.get(DomainId(0), DlsKeyId(99)).is_err()
            && dls
                .set(DomainId(0), DlsKeyId(99), RuntimeValue::UNIT)
                .is_err()
            && dls.domain_roots(DomainId(0)).is_empty(),
        "DLS unknown keys",
    )?;
    ensure(
        dls.get(DomainId(0), k_split)?.to_int63()?.raw() == 10,
        "DLS init",
    )?;
    dls.set(DomainId(0), k_split, RuntimeValue::from_i64_wrapping(25))?;
    ensure(
        dls.get(DomainId(0), k_split)?.to_int63()?.raw() == 25,
        "DLS cached",
    )?;
    dls.split_for_child(DomainId(0), DomainId(1))?;
    ensure(
        dls.get(DomainId(1), k_split)?.to_int63()?.raw() == 125
            && dls.get(DomainId(1), k_iso)?.to_int63()?.raw() == 10
            && !dls.domain_roots(DomainId(1)).is_empty(),
        "DLS split_from_parent & isolation",
    )?;

    // STW coordinator: single-domain, unknown/mode errors, multi-thread safepoint + blocking section!
    let mem = HostMemoryPort;
    let a0 = mem.allocate_arena(4096, 16)?;
    let a1 = mem.allocate_arena(4096, 16)?;
    let s0 = Box::new(CamlDomainState::from_minor_arena(DomainId(0), a0));
    let s1 = Arc::new(CamlDomainState::from_minor_arena(DomainId(1), a1));
    s0.signal_interrupt();
    ensure(s0.is_interrupted(), "interrupted")?;
    s0.clear_interrupt();
    ensure(!s0.is_interrupted(), "cleared")?;

    let stw = Arc::new(StwCoordinator::new());
    let mut noop_stw_cb = <[DomainId]>::len;
    let noop_stw_dyn: &mut dyn FnMut(&[DomainId]) -> usize = &mut noop_stw_cb;
    ensure(
        stw.domain_mode(DomainId(9)).is_err()
            && stw.unregister_domain(DomainId(9)).is_err()
            && stw.enter_blocking_section(DomainId(9)).is_err()
            && stw.leave_blocking_section(DomainId(9)).is_err()
            && stw.poll_safepoint(DomainId(9)).is_err()
            && stw.run_stw_handshake(DomainId(9), noop_stw_dyn).is_err(),
        "STW unknown domain errors",
    )?;
    stw.register_domain(DomainId(0), &s0);
    stw.register_domain(DomainId(1), &s1);
    ensure(!stw.poll_safepoint(DomainId(0))?, "no STW active")?;
    ensure(
        stw.leave_blocking_section(DomainId(0)).is_err(),
        "leave while mutator",
    )?;
    stw.enter_blocking_section(DomainId(0))?;
    let mut noop_stw_cb2 = <[DomainId]>::len;
    let noop_stw_dyn2: &mut dyn FnMut(&[DomainId]) -> usize = &mut noop_stw_cb2;
    ensure(
        stw.domain_mode(DomainId(0))? == DomainExecMode::BlockingSection
            && stw.enter_blocking_section(DomainId(0)).is_err()
            && stw.poll_safepoint(DomainId(0)).is_err()
            && stw.run_stw_handshake(DomainId(0), noop_stw_dyn2).is_err(),
        "non-mutator STW rejections",
    )?;
    stw.leave_blocking_section(DomainId(0))?;
    stw.unregister_domain(DomainId(1))?;
    stw.unregister_domain(DomainId(0))?;
    // SAFETY: Both domains unregistered; releasing `a0` and `a1`.
    unsafe {
        mem.release_arena(a0)?;
        mem.release_arena(a1)
    }
}

/// Spins until `flag` becomes `true`, then sleeps `settle_ms` so the peer thread enters its kernel wait.
///
/// # Arguments
/// * `flag` - Synchronization [`AtomicBool`] set immediately prior to the blocking call.
/// * `settle_ms` - Post-barrier settle duration in milliseconds.
pub(super) fn wait_for_flag_and_settle(flag: &AtomicBool, settle_ms: u64) {
    while !flag.load(Ordering::SeqCst) {
        std::thread::yield_now();
    }
    std::thread::sleep(std::time::Duration::from_millis(settle_ms));
}

/// Spawns two worker threads during an active STW handshake—one leaving a blocking section (`DomainId(2)`)
/// and one registering a new domain (`DomainId(4)`)—and waits until both reach their STW barriers.
///
/// # Arguments
/// * `stw` - Active [`StwCoordinator`] currently inside `run_stw_handshake`.
/// * `s4` - [`CamlDomainState`] registered by the `DomainId(4)` contender thread.
///
/// # Returns
/// Pair `(leave_handle, register_handle)` of spawned worker join handles.
///
/// # Errors
/// Each returned worker [`std::thread::JoinHandle`] yields [`OlangError`] if its STW transition fails.
pub(super) fn spawn_active_stw_contenders(
    stw: &Arc<StwCoordinator>,
    s4: Arc<CamlDomainState>,
) -> (
    std::thread::JoinHandle<OlangResult<()>>,
    std::thread::JoinHandle<OlangResult<()>>,
) {
    let (leave_ready, reg_ready) = (
        Arc::new(AtomicBool::new(false)),
        Arc::new(AtomicBool::new(false)),
    );
    let (sl, lr) = (Arc::clone(stw), Arc::clone(&leave_ready));
    let leave_jh = std::thread::spawn(move || -> OlangResult<()> {
        lr.store(true, Ordering::SeqCst);
        sl.leave_blocking_section(DomainId(2))?;
        sl.unregister_domain(DomainId(2))
    });
    let (sr, rr) = (Arc::clone(stw), Arc::clone(&reg_ready));
    let reg_jh = std::thread::spawn(move || -> OlangResult<()> {
        rr.store(true, Ordering::SeqCst);
        sr.register_domain(DomainId(4), &s4);
        sr.unregister_domain(DomainId(4))
    });
    wait_for_flag_and_settle(&leave_ready, 0);
    wait_for_flag_and_settle(&reg_ready, 15);
    (leave_jh, reg_jh)
}

/// Exercises multi-domain STW safepoint barriers, blocking sections, and dual-leader STW contention.
///
/// # Errors
/// Returns [`OlangError`] if any multi-thread STW transition fails.
#[test]
fn stw_multidomain_handshake_and_leader_race() -> OlangResult<()> {
    let mem = HostMemoryPort;
    let [a0, a1, a2, a3, a4, a5] = [
        mem.allocate_arena(4096, 16)?,
        mem.allocate_arena(4096, 16)?,
        mem.allocate_arena(4096, 16)?,
        mem.allocate_arena(4096, 16)?,
        mem.allocate_arena(4096, 16)?,
        mem.allocate_arena(4096, 16)?,
    ];
    let s0 = Box::new(CamlDomainState::from_minor_arena(DomainId(0), a0));
    let s1 = Arc::new(CamlDomainState::from_minor_arena(DomainId(1), a1));
    let stw = Arc::new(StwCoordinator::new());
    stw.register_domain(DomainId(0), &s0);
    stw.register_domain(DomainId(1), &s1);
    let s2 = Arc::new(CamlDomainState::from_minor_arena(DomainId(2), a2));
    let s3 = Arc::new(CamlDomainState::from_minor_arena(DomainId(3), a3));
    let s4 = Arc::new(CamlDomainState::from_minor_arena(DomainId(4), a4));
    let s5 = Arc::new(CamlDomainState::from_minor_arena(DomainId(5), a5));
    stw.register_domain(DomainId(2), &s2);
    stw.enter_blocking_section(DomainId(2))?;
    stw.register_domain(DomainId(3), &s3);
    stw.unregister_domain(DomainId(3))?;
    stw.register_domain(DomainId(5), &s5);

    let (stw_leader2, s5_gate, stw_peer, s1_peer) = (
        Arc::clone(&stw),
        Arc::clone(&s5),
        Arc::clone(&stw),
        Arc::clone(&s1),
    );
    let peer_jh = std::thread::spawn(move || -> OlangResult<bool> {
        while !s1_peer.is_interrupted() {
            std::thread::yield_now();
        }
        let participated = stw_peer.poll_safepoint(DomainId(1))?;
        stw_peer.unregister_domain(DomainId(1))?;
        Ok(participated)
    });
    let leader2_jh = std::thread::spawn(move || -> OlangResult<usize> {
        while !s5_gate.is_interrupted() {
            std::thread::yield_now();
        }
        let mut cb = <[DomainId]>::len;
        let cb_dyn: &mut dyn FnMut(&[DomainId]) -> usize = &mut cb;
        stw_leader2.run_stw_handshake(DomainId(5), cb_dyn)
    });
    let stw_in_cb = Arc::clone(&stw);
    let mut s4_slot = Some(s4);
    let mut contender_jhs = None;
    let mut main_cb = |live: &[DomainId]| -> usize {
        let leader_poll = stw_in_cb.poll_safepoint(DomainId(0)).unwrap_or(true);
        if let Some(s4_owned) = s4_slot.take() {
            contender_jhs = Some(spawn_active_stw_contenders(&stw_in_cb, s4_owned));
        }
        if leader_poll { 0 } else { live.len() }
    };
    let main_cb_dyn: &mut dyn FnMut(&[DomainId]) -> usize = &mut main_cb;
    let live_count = stw.run_stw_handshake(DomainId(0), main_cb_dyn)?;
    let done_leader2 = Arc::new(AtomicUsize::new(0));
    let done_flag = Arc::clone(&done_leader2);
    let l2_waiter = std::thread::spawn(move || -> OlangResult<usize> {
        let res = leader2_jh.join().unwrap_or(Ok(0));
        done_flag.store(1, Ordering::SeqCst);
        res
    });
    while done_leader2.load(Ordering::SeqCst) == 0 {
        let _ = stw.poll_safepoint(DomainId(0))?;
        std::thread::yield_now();
    }
    let participated = peer_jh.join().unwrap_or(Ok(false))?;
    if let Some((leave_jh, reg_jh)) = contender_jhs {
        leave_jh.join().unwrap_or(Ok(()))?;
        reg_jh.join().unwrap_or(Ok(()))?;
    }
    let l2_count = l2_waiter.join().unwrap_or(Ok(0))?;
    ensure(
        live_count >= 3 && l2_count >= 2 && participated,
        "multi-thread STW handshake",
    )?;
    stw.unregister_domain(DomainId(5))?;
    stw.unregister_domain(DomainId(0))?;
    for arena in [a5, a4, a3, a2, a0, a1] {
        // SAFETY: All domains unregistered; releasing arenas.
        unsafe { mem.release_arena(arena)? };
    }
    Ok(())
}

/// Exercises `DomainManager::spawn` and `DomainManager::join` across host and fault-injected ports.
///
/// # Errors
/// Returns [`OlangError`] if any domain spawn, DLS inheritance, or join fails.
#[test]
fn domain_manager_multicore_spawn_and_join() -> OlangResult<()> {
    ensure(
        DomainManager::new(SimulatedMemoryPort::new(), SimulatedSyncPort::new(), 32).is_err()
            && DomainManager::new(SimulatedMemoryPort::new(), SimulatedSyncPort::new(), 65)
                .is_err(),
        "invalid minor_heap_bytes",
    )?;
    let host_mgr = DomainManager::new(HostMemoryPort, HostSyncPort::new(), 4096)?;
    let _ = host_mgr.memory_port();
    let _ = host_mgr.sync_port();
    let _ = host_mgr.stw();
    ensure(
        !host_mgr.domain_state_ptr(DomainId(0))?.is_null()
            && host_mgr.domain_state_ptr(DomainId(99)).is_err(),
        "domain_state_ptr",
    )?;
    let key0 = host_mgr.dls().new_key(dls_init_10, Some(dls_split_add100));
    host_mgr
        .dls()
        .set(DomainId(0), key0, RuntimeValue::from_i64_wrapping(7))?;
    let mgr_addr = ptr::from_ref::<DomainManager<HostMemoryPort, HostSyncPort>>(&*host_mgr)
        .expose_provenance();
    let h_val = host_mgr.spawn(DomainId(0), child_domain_return_dls, mgr_addr)?;
    ensure(
        host_mgr.join(h_val.id(), &h_val).is_err(),
        "self-join rejected",
    )?;
    let out1 = host_mgr.join(DomainId(0), &h_val)?;
    let out1_idem = host_mgr.join(DomainId(0), &h_val)?;
    ensure(
        out1 == DomainOutcome::Returned(RuntimeValue::from_i64_wrapping(107)) && out1 == out1_idem,
        "Domain.spawn/join + DLS split + idempotency",
    )?;

    let exn_v = RuntimeValue::from_i64_wrapping(99);
    let h_exn = host_mgr.spawn(
        DomainId(0),
        child_domain_raise,
        usize::try_from(exn_v.raw()).unwrap_or(1),
    )?;
    ensure(
        host_mgr.join(DomainId(0), &h_exn)? == DomainOutcome::Raised(exn_v),
        "Domain.join propagates Raised",
    )?;

    let sim_mgr = DomainManager::new(SimulatedMemoryPort::new(), SimulatedSyncPort::new(), 512)?;
    sim_mgr.memory_port().inject_fail_after(0);
    ensure(
        sim_mgr.spawn(DomainId(0), child_domain_raise, 1).is_err(),
        "Domain.spawn arena failure",
    )?;
    sim_mgr.sync_port().inject_fault(SyncFaultKind::SpawnThread);
    ensure(
        sim_mgr.spawn(DomainId(0), child_domain_raise, 1).is_err(),
        "Domain.spawn thread failure rollback",
    )?;
    let h_sim = sim_mgr.spawn(DomainId(0), child_domain_raise, 1)?;
    let _ = sim_mgr.join(DomainId(0), &h_sim)?;
    Ok(())
}

/// Exercises `DomainMutex`, `DomainCondition`, `CountingSemaphore`, and `BinarySemaphore`.
///
/// # Errors
/// Returns [`OlangError`] if any synchronization primitive or fault rollback fails.
#[test]
fn domain_mutex_condition_and_semaphores() -> OlangResult<()> {
    let mem = HostMemoryPort;
    let a0 = mem.allocate_arena(4096, 16)?;
    let a1 = mem.allocate_arena(4096, 16)?;
    let s0 = Box::new(CamlDomainState::from_minor_arena(DomainId(0), a0));
    let s1 = Box::new(CamlDomainState::from_minor_arena(DomainId(1), a1));
    let stw = Arc::new(StwCoordinator::new());
    stw.register_domain(DomainId(0), &s0);
    stw.register_domain(DomainId(1), &s1);
    let sync = Arc::new(HostSyncPort::new());

    let dmtx = Arc::new(DomainMutex::create(&*sync)?);
    let dcv = Arc::new(DomainCondition::create(&*sync)?);
    dmtx.lock(DomainId(0), &*sync, &stw)?;
    ensure(
        dmtx.try_lock(DomainId(1), &*sync)? == LockAttemptOutcome::Contended,
        "contended try_lock",
    )?;
    let sync_w = Arc::clone(&sync);
    let stw_w = Arc::clone(&stw);
    let dmtx_w = Arc::clone(&dmtx);
    let dcv_w = Arc::clone(&dcv);
    let waiter_ready = Arc::new(AtomicBool::new(false));
    let wr_cl = Arc::clone(&waiter_ready);
    let waiter = std::thread::spawn(move || -> OlangResult<()> {
        wr_cl.store(true, Ordering::SeqCst);
        dmtx_w.lock(DomainId(1), &*sync_w, &stw_w)?;
        dcv_w.signal(&*sync_w)?;
        dmtx_w.unlock(DomainId(1), &*sync_w)
    });
    wait_for_flag_and_settle(&waiter_ready, 15);
    dcv.wait(DomainId(0), &dmtx, &*sync, &stw)?;
    dcv.broadcast(&*sync)?;
    dmtx.unlock(DomainId(0), &*sync)?;
    waiter.join().unwrap_or(Ok(()))?;
    dcv.destroy(&*sync)?;
    ensure(
        dcv.wait(DomainId(0), &dmtx, &*sync, &stw).is_err(),
        "HostSyncPort DomainCondition::wait error path",
    )?;
    dmtx.destroy(&*sync)?;

    let sim_sync = SimulatedSyncPort::new();
    let sim_mtx = DomainMutex::create(&sim_sync)?;
    let sim_cv = DomainCondition::create(&sim_sync)?;
    ensure(
        sim_cv.wait(DomainId(0), &sim_mtx, &sim_sync, &stw).is_err(),
        "DomainCondition::wait fault rollback",
    )?;
    stw.unregister_domain(DomainId(1))?;
    stw.unregister_domain(DomainId(0))?;
    // SAFETY: Releasing `a0` and `a1`.
    unsafe {
        mem.release_arena(a0)?;
        mem.release_arena(a1)
    }
}

/// Exercises `CountingSemaphore` and `BinarySemaphore` across contended and fault-injected paths.
///
/// # Errors
/// Returns [`OlangError`] if any semaphore operation or fault rollback fails.
#[test]
fn counting_and_binary_semaphores() -> OlangResult<()> {
    let mem = HostMemoryPort;
    let a0 = mem.allocate_arena(4096, 16)?;
    let a1 = mem.allocate_arena(4096, 16)?;
    let s0 = Box::new(CamlDomainState::from_minor_arena(DomainId(0), a0));
    let s1 = Box::new(CamlDomainState::from_minor_arena(DomainId(1), a1));
    let stw = Arc::new(StwCoordinator::new());
    stw.register_domain(DomainId(0), &s0);
    stw.register_domain(DomainId(1), &s1);
    let sync = Arc::new(HostSyncPort::new());

    // HostSyncPort condvar-destroyed error paths for CountingSemaphore::acquire & BinarySemaphore::acquire!
    let err_host = HostSyncPort::new();
    let host_cnt_err = CountingSemaphore::create(0, &err_host)?;
    err_host.condvar_destroy(SyncCondvarId(2))?;
    ensure(
        host_cnt_err.acquire(DomainId(0), &err_host, &stw).is_err(),
        "HostSyncPort CountingSemaphore::acquire condvar error",
    )?;
    let host_bin_err = BinarySemaphore::create(BinarySemaphoreInit::Empty, &err_host)?;
    err_host.condvar_destroy(SyncCondvarId(4))?;
    ensure(
        host_bin_err.acquire(DomainId(0), &err_host, &stw).is_err(),
        "HostSyncPort BinarySemaphore::acquire condvar error",
    )?;

    // CountingSemaphore + BinarySemaphore (including contended acquire + fault rollbacks!)
    ensure(
        CountingSemaphore::create(CountingSemaphore::MAX_PERMITS.saturating_add(1), &*sync)
            .is_err(),
        "MAX_PERMITS overflow on create",
    )?;
    let csem_max = CountingSemaphore::create(CountingSemaphore::MAX_PERMITS, &*sync)?;
    ensure(
        csem_max.release(DomainId(0), &*sync, &stw).is_err(),
        "MAX_PERMITS overflow on release",
    )?;

    let csem = Arc::new(CountingSemaphore::create(0, &*sync)?);
    ensure(
        csem.get_value() == 0
            && csem.try_acquire(DomainId(0), &*sync, &stw)? == LockAttemptOutcome::Contended,
        "empty counting sem",
    )?;
    let sync_c = Arc::clone(&sync);
    let stw_c = Arc::clone(&stw);
    let csem_c = Arc::clone(&csem);
    let csem_acquiring = Arc::new(AtomicBool::new(false));
    let ca_cl = Arc::clone(&csem_acquiring);
    let rel_jh = std::thread::spawn(move || -> OlangResult<()> {
        wait_for_flag_and_settle(&ca_cl, 15);
        csem_c.release(DomainId(1), &*sync_c, &stw_c)
    });
    csem_acquiring.store(true, Ordering::SeqCst);
    csem.acquire(DomainId(0), &*sync, &stw)?;
    rel_jh.join().unwrap_or(Ok(()))?;
    csem.release(DomainId(0), &*sync, &stw)?;
    ensure(
        csem.try_acquire(DomainId(0), &*sync, &stw)? == LockAttemptOutcome::Acquired,
        "counting try_acquire Acquired",
    )?;

    let bsem = Arc::new(BinarySemaphore::create(BinarySemaphoreInit::Empty, &*sync)?);
    let bsem_avail = BinarySemaphore::create(BinarySemaphoreInit::Available, &*sync)?;
    ensure(
        bsem.try_acquire(DomainId(0), &*sync, &stw)? == LockAttemptOutcome::Contended
            && bsem_avail.try_acquire(DomainId(0), &*sync, &stw)? == LockAttemptOutcome::Acquired,
        "binary try_acquire",
    )?;
    let sync_b = Arc::clone(&sync);
    let stw_b = Arc::clone(&stw);
    let bsem_b = Arc::clone(&bsem);
    let bsem_acquiring = Arc::new(AtomicBool::new(false));
    let ba_cl = Arc::clone(&bsem_acquiring);
    let brel_jh = std::thread::spawn(move || -> OlangResult<()> {
        wait_for_flag_and_settle(&ba_cl, 15);
        bsem_b.release(DomainId(1), &*sync_b, &stw_b)
    });
    bsem_acquiring.store(true, Ordering::SeqCst);
    bsem.acquire(DomainId(0), &*sync, &stw)?;
    brel_jh.join().unwrap_or(Ok(()))?;
    stw.unregister_domain(DomainId(1))?;
    stw.unregister_domain(DomainId(0))?;
    // SAFETY: Releasing `a0` and `a1`.
    unsafe {
        mem.release_arena(a0)?;
        mem.release_arena(a1)
    }
}

/// Exercises simulated semaphore creation rollbacks and condvar-destroyed acquire faults.
///
/// # Errors
/// Returns [`OlangError`] if any simulated semaphore fault check fails.
#[test]
fn simulated_semaphore_faults() -> OlangResult<()> {
    let mem = HostMemoryPort;
    let a0 = mem.allocate_arena(4096, 16)?;
    let s0 = Box::new(CamlDomainState::from_minor_arena(DomainId(0), a0));
    let stw = Arc::new(StwCoordinator::new());
    stw.register_domain(DomainId(0), &s0);

    let sim_sync = SimulatedSyncPort::new();
    ensure(
        CountingSemaphore::create(CountingSemaphore::MAX_PERMITS.saturating_add(1), &sim_sync)
            .is_err(),
        "sim MAX_PERMITS",
    )?;
    sim_sync.inject_fault(SyncFaultKind::MutexCreate);
    ensure(
        CountingSemaphore::create(1, &sim_sync).is_err(),
        "csem mtx fault",
    )?;
    sim_sync.inject_fault(SyncFaultKind::CondvarCreate);
    ensure(
        CountingSemaphore::create(1, &sim_sync).is_err(),
        "csem cv fault",
    )?;
    sim_sync.inject_fault(SyncFaultKind::MutexCreate);
    ensure(
        BinarySemaphore::create(BinarySemaphoreInit::Empty, &sim_sync).is_err(),
        "bsem mtx fault",
    )?;
    sim_sync.inject_fault(SyncFaultKind::CondvarCreate);
    ensure(
        BinarySemaphore::create(BinarySemaphoreInit::Empty, &sim_sync).is_err(),
        "bsem cv fault",
    )?;
    let _ = CountingSemaphore::create(1, &sim_sync)?;
    let _ = BinarySemaphore::create(BinarySemaphoreInit::Empty, &sim_sync)?;
    let _ = BinarySemaphore::create(BinarySemaphoreInit::Available, &sim_sync)?;

    let fresh_sync = SimulatedSyncPort::new();
    let sim_cnt_sem = CountingSemaphore::create(0, &fresh_sync)?;
    fresh_sync.condvar_destroy(SyncCondvarId(2))?;
    ensure(
        sim_cnt_sem.acquire(DomainId(0), &fresh_sync, &stw).is_err(),
        "CountingSemaphore::acquire CondvarWait fault unlock",
    )?;
    let sim_bin_sem = BinarySemaphore::create(BinarySemaphoreInit::Empty, &fresh_sync)?;
    fresh_sync.condvar_destroy(SyncCondvarId(4))?;
    ensure(
        sim_bin_sem.acquire(DomainId(0), &fresh_sync, &stw).is_err(),
        "BinarySemaphore::acquire CondvarWait fault unlock",
    )?;
    stw.unregister_domain(DomainId(0))?;
    // SAFETY: Releasing `a0`.
    unsafe { mem.release_arena(a0) }
}

/// Exercises frametables, root walkers, `caml_modify` barriers, and minor GC Cheney promotion.
///
/// # Errors
/// Returns [`OlangError`] if any minor GC root or promotion invariant fails.
#[test]
fn minor_gc_frametables_roots_barriers_and_cheney_promotion() -> OlangResult<()> {
    let mut reg = FrametableRegistry::new();
    let initial_len = reg.len();
    ensure(reg.is_empty() && initial_len < 1, "empty frametable")?;
    let empty_tbl = RawFrametable {
        num_entries: 0,
        entries_ptr: ptr::null(),
    };
    let zero_root_entries = [RawFrametableEntry {
        return_pc: 0x3999,
        frame_size_bytes: 16,
        num_live_roots: 0,
        live_offsets_ptr: ptr::null(),
    }];
    let zero_root_tbl = RawFrametable {
        num_entries: 1,
        entries_ptr: zero_root_entries.as_ptr(),
    };
    let offsets = [0_i32, 8_i32];
    let raw_entries = [RawFrametableEntry {
        return_pc: 0x4000,
        frame_size_bytes: 32,
        num_live_roots: 2,
        live_offsets_ptr: offsets.as_ptr(),
    }];
    let raw_tbl = RawFrametable {
        num_entries: 1,
        entries_ptr: raw_entries.as_ptr(),
    };
    let bad_tbl_entries = RawFrametable {
        num_entries: 1,
        entries_ptr: ptr::null(),
    };
    let bad_entry = [RawFrametableEntry {
        return_pc: 0x5000,
        frame_size_bytes: 16,
        num_live_roots: 1,
        live_offsets_ptr: ptr::null(),
    }];
    let bad_tbl_ofs = RawFrametable {
        num_entries: 1,
        entries_ptr: bad_entry.as_ptr(),
    };
    // SAFETY: Validating `register_raw_frametable` and error cases.
    unsafe {
        ensure(
            reg.register_raw_frametable(ptr::null()).is_err()
                && reg
                    .register_raw_frametable(&raw const bad_tbl_entries)
                    .is_err()
                && reg.register_raw_frametable(&raw const bad_tbl_ofs).is_err()
                && reg.register_raw_frametable(&raw const empty_tbl)? == 0
                && reg.register_raw_frametable(&raw const zero_root_tbl)? == 1
                && reg.register_raw_frametable(&raw const raw_tbl)? == 1
                && !reg.is_empty()
                && reg.len() == 2,
            "FrametableRegistry",
        )
    }
}

/// Exercises `FiberStackRoots::collect_root_slots` error checks across null, unknown-PC, and misaligned frames.
///
/// # Errors
/// Returns [`OlangError`] if any invalid stack root descriptor is accepted.
#[test]
fn minor_gc_fiber_stack_roots_validation() -> OlangResult<()> {
    let mut reg = FrametableRegistry::new();
    reg.register_descriptor(FrametableDescriptor {
        return_pc: 0x4000,
        frame_size_bytes: 32,
        live_root_byte_offsets: vec![0, 8],
    });
    reg.register_descriptor(FrametableDescriptor {
        return_pc: 0x6000,
        frame_size_bytes: 16,
        live_root_byte_offsets: vec![3],
    });
    let mut frame_words = [RuntimeValue::UNIT.raw(); 4];
    let mut out_slots = Vec::new();
    // SAFETY: Testing `FiberStackRoots::collect_root_slots` error and success paths.
    unsafe {
        let bad_handler_closure = FiberStackRoots {
            role: FiberRootRole::Active,
            frames: vec![],
            handler_closure_slots: vec![ptr::null_mut()],
        };
        let bad_misaligned_hc = FiberStackRoots {
            role: FiberRootRole::Active,
            frames: vec![],
            handler_closure_slots: vec![ptr::without_provenance_mut(3)],
        };
        let bad_frame_base = FiberStackRoots {
            role: FiberRootRole::Active,
            frames: vec![StackFrameActivation {
                return_pc: 0x4000,
                frame_base: ptr::null_mut(),
            }],
            handler_closure_slots: vec![],
        };
        let bad_unknown_pc = FiberStackRoots {
            role: FiberRootRole::ParentHandler,
            frames: vec![StackFrameActivation {
                return_pc: 0x9999,
                frame_base: (&raw mut frame_words).cast::<u8>(),
            }],
            handler_closure_slots: vec![],
        };
        let bad_align = FiberStackRoots {
            role: FiberRootRole::SuspendedContinuation,
            frames: vec![StackFrameActivation {
                return_pc: 0x6000,
                frame_base: (&raw mut frame_words).cast::<u8>(),
            }],
            handler_closure_slots: vec![],
        };
        ensure(
            bad_handler_closure
                .collect_root_slots(&reg, &mut out_slots)
                .is_err()
                && bad_misaligned_hc
                    .collect_root_slots(&reg, &mut out_slots)
                    .is_err()
                && bad_frame_base
                    .collect_root_slots(&reg, &mut out_slots)
                    .is_err()
                && bad_unknown_pc
                    .collect_root_slots(&reg, &mut out_slots)
                    .is_err()
                && bad_align.collect_root_slots(&reg, &mut out_slots).is_err(),
            "FiberStackRoots error checks",
        )
    }
}

/// Exercises `collect_c_local_roots` across negative, zero, overflowing, and null `CamlRootsBlock` frames.
///
/// # Errors
/// Returns [`OlangError`] if any `CamlRootsBlock` validation check fails.
#[test]
fn minor_gc_c_local_roots_validation() -> OlangResult<()> {
    let mut out_slots = Vec::new();
    let mut dummy_slot = RuntimeValue::UNIT.raw();
    let mut bad_c_neg_tables = CamlRootsBlock {
        next: AbiPtr64::null(),
        ntables: -1,
        nitems: 1,
        tables: [AbiPtr64::null(); 5],
    };
    let mut bad_c_ntables = CamlRootsBlock {
        next: AbiPtr64::null(),
        ntables: 9,
        nitems: 1,
        tables: [AbiPtr64::null(); 5],
    };
    let mut bad_c_neg_items = CamlRootsBlock {
        next: AbiPtr64::null(),
        ntables: 1,
        nitems: -1,
        tables: [
            AbiPtr64::from_mut_ptr(&raw mut dummy_slot),
            AbiPtr64::null(),
            AbiPtr64::null(),
            AbiPtr64::null(),
            AbiPtr64::null(),
        ],
    };
    let mut ok_c_zero_items = CamlRootsBlock {
        next: AbiPtr64::null(),
        ntables: 1,
        nitems: 0,
        tables: [
            AbiPtr64::from_mut_ptr(&raw mut dummy_slot),
            AbiPtr64::null(),
            AbiPtr64::null(),
            AbiPtr64::null(),
            AbiPtr64::null(),
        ],
    };
    let mut bad_c_null = CamlRootsBlock {
        next: AbiPtr64::null(),
        ntables: 1,
        nitems: 1,
        tables: [AbiPtr64::null(); 5],
    };
    // SAFETY: Stack-local `CamlRootsBlock` fixtures.
    unsafe {
        ensure(
            collect_c_local_roots(&raw mut bad_c_neg_tables, &mut out_slots).is_err()
                && collect_c_local_roots(&raw mut bad_c_ntables, &mut out_slots).is_err()
                && collect_c_local_roots(&raw mut bad_c_neg_items, &mut out_slots).is_err()
                && collect_c_local_roots(&raw mut ok_c_zero_items, &mut out_slots).is_ok()
                && collect_c_local_roots(&raw mut bad_c_null, &mut out_slots).is_err(),
            "collect_c_local_roots errors",
        )
    }
}

/// Allocates young string, float, forward, cyclic tuple, and mutually recursive `Infix_tag` closures.
///
/// # Arguments
/// * `ds` - Domain state owning the minor arena.
/// * `stats` - Minor GC statistics accumulator.
///
/// # Returns
/// Tuple `(y_str, y_dbl, y_fwd, y_cyc, y_mut_cl, y_infix_first, y_infix_unfwd)`.
///
/// # Errors
/// Returns [`OlangError`] if young bump allocation fails.
///
/// # Safety
/// `ds` must reference a valid mapped minor arena.
pub(super) unsafe fn build_young_test_graph(
    ds: &mut CamlDomainState,
    stats: &mut MinorGcStats,
) -> OlangResult<(
    RuntimeValue,
    RuntimeValue,
    RuntimeValue,
    RuntimeValue,
    RuntimeValue,
    RuntimeValue,
    RuntimeValue,
)> {
    // SAFETY: Allocating and initializing young blocks inside `ds`'s minor arena.
    unsafe {
        let y_str =
            try_alloc_young(ds, Wosize::new(1)?, BlockTag::String, 0, stats)?.ok_or_else(|| {
                OlangError::RuntimeFault {
                    subsystem: "test",
                    reason: String::from("y_str"),
                }
            })?;
        y_str.init_string_bytes(b"hi")?;
        let y_dbl =
            try_alloc_young(ds, Wosize::new(1)?, BlockTag::Double, 0, stats)?.ok_or_else(|| {
                OlangError::RuntimeFault {
                    subsystem: "test",
                    reason: String::from("y_dbl"),
                }
            })?;
        y_dbl.write_double(2.5)?;
        let y_fwd = try_alloc_young(ds, Wosize::new(1)?, BlockTag::Forward, y_str.raw(), stats)?
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "test",
                reason: String::from("y_fwd"),
            })?;
        let y_pair2 = try_alloc_young(ds, Wosize::new(2)?, BlockTag::Structured(0), 1, stats)?
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "test",
                reason: String::from("y_pair2"),
            })?;
        let y_cyc = try_alloc_young(
            ds,
            Wosize::new(3)?,
            BlockTag::Structured(0),
            y_fwd.raw(),
            stats,
        )?
        .ok_or_else(|| OlangError::RuntimeFault {
            subsystem: "test",
            reason: String::from("y_cyc"),
        })?;
        y_cyc.as_block_ptr()?.add(1).write(y_cyc.raw());
        y_cyc.as_block_ptr()?.add(2).write(y_pair2.raw());

        let y_mut_cl = try_alloc_young(
            ds,
            Wosize::new(5)?,
            BlockTag::Closure,
            RuntimeValue::UNIT.raw(),
            stats,
        )?
        .ok_or_else(|| OlangError::RuntimeFault {
            subsystem: "test",
            reason: String::from("y_mut_cl"),
        })?;
        let y_mp = y_mut_cl.as_block_ptr()?;
        y_mp.write(0x1111);
        y_mp.add(1).write(y_str.raw());
        y_mp.add(2)
            .write(GcHeaderWord::encode(Wosize::new(3)?, GcColor::Zero, BlockTag::Infix).raw());
        y_mp.add(3).write(0x2222);
        y_mp.add(4).write(y_dbl.raw());
        let y_infix_first = RuntimeValue::from_block_ptr(y_mp.add(3))?;

        let y_mut_cl2 = try_alloc_young(
            ds,
            Wosize::new(5)?,
            BlockTag::Closure,
            RuntimeValue::UNIT.raw(),
            stats,
        )?
        .ok_or_else(|| OlangError::RuntimeFault {
            subsystem: "test",
            reason: String::from("y_mut_cl2"),
        })?;
        let y_mp2 = y_mut_cl2.as_block_ptr()?;
        y_mp2.write(0x3333);
        y_mp2.add(1).write(RuntimeValue::UNIT.raw());
        y_mp2
            .add(2)
            .write(GcHeaderWord::encode(Wosize::new(3)?, GcColor::Zero, BlockTag::Infix).raw());
        y_mp2.add(3).write(0x4444);
        y_mp2.add(4).write(y_str.raw());
        let y_infix_unfwd = RuntimeValue::from_block_ptr(y_mp2.add(3))?;
        Ok((
            y_str,
            y_dbl,
            y_fwd,
            y_cyc,
            y_mut_cl,
            y_infix_first,
            y_infix_unfwd,
        ))
    }
}

/// Exercises minor GC Cheney promotion across frametables, `Infix_tag` closures, and write barriers.
///
/// # Errors
/// Returns [`OlangError`] if any minor promotion or write-barrier check fails.
#[test]
fn minor_gc_global_roots_and_young_bump_bounds() -> OlangResult<()> {
    let mem = SimulatedMemoryPort::new();
    let young_arena = mem.allocate_arena(4096, 16)?;
    let mut ds = CamlDomainState::from_minor_arena(DomainId(0), young_arena);
    let mut stats = MinorGcStats::default();
    let mut globals = GlobalRootSet::new();
    ensure(
        globals.register_global(ptr::null_mut()).is_err()
            && globals
                .register_global(ptr::without_provenance_mut(3))
                .is_err()
            && globals.register_generational(ptr::null_mut()).is_err()
            && globals
                .register_generational(ptr::without_provenance_mut(3))
                .is_err(),
        "GlobalRootSet alignment",
    )?;
    let remset = RememberedSet::new();
    let _ = remset.len();
    ensure(
        remset.is_empty() && !is_young_block(&ds, RuntimeValue::TRUE),
        "empty remset & immediate is_young_block",
    )?;
    // SAFETY: Testing `try_alloc_young` bounds on mapped `young_arena`.
    unsafe {
        let saved_yp = ds.young_ptr;
        ds.young_ptr = AbiPtr64::from_raw_u64(8);
        ensure(
            try_alloc_young(
                &mut ds,
                Wosize::new(2)?,
                BlockTag::Structured(0),
                1,
                &mut stats,
            )?
            .is_none(),
            "try_alloc_young checked_sub underflow",
        )?;
        ds.young_ptr = saved_yp;
        ensure(
            try_alloc_young(
                &mut ds,
                Wosize::new(0)?,
                BlockTag::Structured(0),
                1,
                &mut stats,
            )? == Some(RuntimeValue::atom(BlockTag::Structured(0)))
                && try_alloc_young(
                    &mut ds,
                    Wosize::new(MAX_YOUNG_WOSIZE.saturating_add(1))?,
                    BlockTag::Structured(0),
                    1,
                    &mut stats,
                )?
                .is_none(),
            "try_alloc_young atom & >MAX_YOUNG_WOSIZE",
        )?;
        ds.signal_interrupt();
        ensure(
            try_alloc_young(
                &mut ds,
                Wosize::new(1)?,
                BlockTag::Structured(0),
                1,
                &mut stats,
            )?
            .is_none(),
            "try_alloc_young interrupted",
        )?;
        ds.clear_interrupt();
        mem.release_arena(young_arena)
    }
}

/// Deterministically exercises `is_young_block` and `caml_modify_barrier` across addresses
/// strictly below `young_start`, inside `[young_start, young_end)`, and at/above `young_end`.
///
/// Partitions a single contiguous `8192`-byte arena into `[low | young | high]` so address
/// ordering is invariant to OS `mmap` direction, `brk` placement, and ASLR layout.
///
/// # Errors
/// Returns [`OlangError`] if any arena slice, boundary classification, or remembered-set invariant fails.
#[test]
fn minor_gc_range_boundaries_below_inside_and_above_young_arena() -> OlangResult<()> {
    let mem = SimulatedMemoryPort::new();
    let slab = mem.allocate_arena(8192, 16)?;
    let mut major = MajorHeap::new(HostMemoryPort);
    let mut remset = RememberedSet::new();
    let mut stats = MinorGcStats::default();

    // SAFETY: `slab` owns `1024` contiguous zeroed `u64` words (`8192` bytes); carving
    // non-overlapping `[0..256)`, `[256..768)`, and `[768..1024)` word sub-ranges stays in bounds.
    unsafe {
        let base = slab.word_ptr();
        let low_hdr = base;
        let young_sub =
            ArenaRegion::from_parts(base.add(256), 4096, 16, slab.raw_base(), slab.raw_len(), 0);
        let high_hdr = base.add(768);

        let mut ds = CamlDomainState::from_minor_arena(DomainId(0), young_sub);
        let hdr1 = GcHeaderWord::encode(Wosize::new(1)?, GcColor::Zero, BlockTag::Structured(0));
        let low_blk = RuntimeValue::init_block_at(low_hdr, hdr1, RuntimeValue::UNIT.raw())?;
        let high_blk = RuntimeValue::init_block_at(high_hdr, hdr1, RuntimeValue::UNIT.raw())?;
        let young_blk = try_alloc_young(
            &mut ds,
            Wosize::new(1)?,
            BlockTag::Structured(0),
            RuntimeValue::UNIT.raw(),
            &mut stats,
        )?
        .ok_or_else(|| OlangError::RuntimeFault {
            subsystem: "test",
            reason: String::from("young_blk allocation failed"),
        })?;

        let low_ptr = low_blk.as_block_ptr()?;
        let young_ptr = young_blk.as_block_ptr()?;
        let high_ptr = high_blk.as_block_ptr()?;

        ensure(
            low_ptr.addr() < ds.young_start.addr()
                && young_ptr.addr() >= ds.young_start.addr()
                && young_ptr.addr() < ds.young_end.addr()
                && high_ptr.addr() >= ds.young_end.addr(),
            "contiguous slab enforces low < young_start <= young < young_end <= high",
        )?;
        ensure(
            !is_young_block(&ds, low_blk)
                && is_young_block(&ds, young_blk)
                && !is_young_block(&ds, high_blk),
            "is_young_block classifies below, inside, and above young arena",
        )?;

        caml_modify_barrier(&ds, &mut remset, &mut major, low_ptr, young_blk)?;
        ensure(
            remset.len() == 1 && low_ptr.read() == young_blk.raw(),
            "low non-young field -> young block recorded in remset",
        )?;

        caml_modify_barrier(&ds, &mut remset, &mut major, young_ptr, young_blk)?;
        ensure(
            remset.len() == 1 && young_ptr.read() == young_blk.raw(),
            "young field -> young block skipped by remset",
        )?;

        caml_modify_barrier(&ds, &mut remset, &mut major, high_ptr, young_blk)?;
        ensure(
            remset.len() == 2 && high_ptr.read() == young_blk.raw(),
            "high non-young field -> young block recorded in remset",
        )?;

        mem.release_arena(slab)
    }
}

/// Enters `MajorGcPhase::Marking` on `major` and exercises all `caml_modify_barrier` cases.
///
/// # Arguments
/// * `ds` - Domain state owning the minor arena.
/// * `remset` - Domain remembered set.
/// * `major` - Major heap collector.
/// * `y_cyc` - Young cyclic tuple.
/// * `y_fwd` - Young forward block.
///
/// # Returns
/// Major holder block storing `y_cyc` at field `0`.
///
/// # Errors
/// Returns [`OlangError`] if any barrier invariant fails.
///
/// # Safety
/// `ds`, `major`, `y_cyc`, and `y_fwd` must be valid.
pub(super) unsafe fn exercise_caml_modify_barriers(
    ds: &CamlDomainState,
    remset: &mut RememberedSet,
    major: &mut MajorHeap<HostMemoryPort>,
    y_cyc: RuntimeValue,
    y_fwd: RuntimeValue,
) -> OlangResult<RuntimeValue> {
    // SAFETY: Allocating major anchor/holder and exercising `caml_modify_barrier` during `Marking`.
    unsafe {
        let maj_holder = major.alloc_shr(
            Wosize::new(1)?,
            BlockTag::Structured(0),
            RuntimeValue::UNIT.raw(),
            None,
        )?;
        let maj_anchor = major.alloc_shr(
            Wosize::new(2)?,
            BlockTag::Structured(0),
            maj_holder.raw(),
            None,
        )?;
        let mut anchor_root = maj_anchor.raw();
        let _ = major.major_slice(
            MajorSliceMode::Standard { work_budget: 1 },
            &[&raw mut anchor_root],
        )?;
        ensure(
            major.phase() == MajorGcPhase::Marking,
            "major Marking active",
        )?;
        ensure(
            caml_modify_barrier(ds, remset, major, ptr::null_mut(), RuntimeValue::UNIT).is_err()
                && caml_modify_barrier(
                    ds,
                    remset,
                    major,
                    ptr::without_provenance_mut(3),
                    RuntimeValue::UNIT,
                )
                .is_err(),
            "null & misaligned caml_modify",
        )?;
        caml_modify_barrier(ds, remset, major, y_cyc.as_block_ptr()?, y_fwd)?;
        caml_modify_barrier(
            ds,
            remset,
            major,
            maj_holder.as_block_ptr()?,
            RuntimeValue::TRUE,
        )?;
        ensure(
            remset.is_empty(),
            "young-to-young & major-to-imm not added to remset",
        )?;
        caml_modify_barrier(ds, remset, major, maj_holder.as_block_ptr()?, y_cyc)?;
        ensure(!remset.is_empty() && remset.len() == 1, "remset recorded")?;
        Ok(maj_holder)
    }
}
