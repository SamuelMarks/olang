// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! 100% function, line, and branch coverage suite for `olang_rt::ports` and `olang_rt::value`.

use std::ptr;
use std::sync::Arc;

use olang_error::{OlangError, OlangResult};
use olang_rt::ports::OsSyncPort;
use olang_rt::ports::{
    ArenaRegion, FiberArchPort, HostMemoryPort, HostSyncPort, LockAttemptOutcome, OsMemoryPort,
    SimulatedFiberArchPort, SimulatedMemoryPort, SimulatedSyncPort, StackContextId, SyncCondvarId,
    SyncFaultKind, SyncMutexId, SyncParkId, SyncThreadId, ThreadTask,
};
use olang_rt::value::{DecodedHeader, RuntimeValue, compute_string_layout};
use olang_types::ocaml_abi::{
    BlockTag, ClosureArity, GcColor, GcHeaderWord, OcamlInt63, PolyVariantTagHash, Wosize,
};
use olang_types::paths::NonEmptyText;

/// Non-panicking test assertion helper.
///
/// # Arguments
/// * `cond` - Expected condition.
/// * `msg` - Diagnostic message.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] when `!cond`.
fn ensure(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::RuntimeFault {
            subsystem: "test",
            reason: String::from(msg),
        })
    }
}

/// Dummy `FiberEntryFn` used when testing `SimulatedFiberArchPort::init_stack_context`.
///
/// # Arguments
/// * `_arg` - Unused opaque word.
extern "C" fn dummy_fiber_entry(_arg: usize) -> ! {
    loop {
        core::hint::spin_loop();
    }
}

/// Sample `ThreadTask` entry doubling `arg`.
///
/// # Arguments
/// * `arg` - Input word.
///
/// # Returns
/// `2 * arg`.
fn double_task(arg: usize) -> u64 {
    u64::try_from(arg).unwrap_or(0).saturating_mul(2)
}

/// Barrier set by [`host_contend_worker`] immediately before contending on `mtx`.
static CONTEND_WORKER_ENTERED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Barrier set by the parent thread immediately before blocking in `HostSyncPort::park`.
static PARENT_ENTERING_PARK: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Thread task parking and contending on a mutex + condvar + park slot in `HostSyncPort`.
///
/// # Arguments
/// * `ctx_addr` - Address of shared `(Arc<HostSyncPort>, SyncMutexId, SyncCondvarId, SyncParkId)`.
///
/// # Returns
/// Exit status `1`.
fn host_contend_worker(ctx_addr: usize) -> u64 {
    use std::sync::atomic::Ordering;

    let ptr = ptr::with_exposed_provenance::<(
        Arc<HostSyncPort>,
        SyncMutexId,
        SyncCondvarId,
        SyncParkId,
    )>(ctx_addr);
    // SAFETY: `ptr` lives on the parent stack until `join_thread` completes.
    let (sync, mtx, cv, park) = unsafe { &*ptr };
    CONTEND_WORKER_ENTERED.store(true, Ordering::SeqCst);
    // Contend on `mtx` (initially held by owner 1), signal `cv`, then wait for parent to block on `park`.
    let _ = sync.mutex_lock(*mtx, 2);
    let _ = sync.condvar_signal(*cv);
    let _ = sync.mutex_unlock(*mtx, 2);
    while !PARENT_ENTERING_PARK.load(Ordering::SeqCst) {
        std::thread::yield_now();
    }
    std::thread::sleep(std::time::Duration::from_millis(15));
    let _ = sync.unpark(*park);
    1
}

/// Thread task waiting on `condvar_broadcast` in `HostSyncPort`.
///
/// # Arguments
/// * `ctx_addr` - Address of `(Arc<HostSyncPort>, SyncMutexId, SyncCondvarId, SyncParkId)`.
///
/// # Returns
/// Exit status `7`.
fn host_bcast_waiter(ctx_addr: usize) -> u64 {
    let ptr = ptr::with_exposed_provenance::<(
        Arc<HostSyncPort>,
        SyncMutexId,
        SyncCondvarId,
        SyncParkId,
    )>(ctx_addr);
    // SAFETY: `ptr` lives on the parent stack until `join_thread` completes.
    let (sync, mtx, cv, ready_park) = unsafe { &*ptr };
    let _ = sync.mutex_lock(*mtx, 3);
    let _ = sync.unpark(*ready_park);
    let _ = sync.condvar_wait(*cv, *mtx, 3);
    let _ = sync.mutex_unlock(*mtx, 3);
    7
}

/// Sample `ThreadTask` entry unwinding via `resume_unwind` to test `HostSyncPort::join_thread` error path.
///
/// # Arguments
/// * `_arg` - Unused word.
///
/// # Returns
/// Never returns normally.
fn unwind_task(_arg: usize) -> u64 {
    std::panic::resume_unwind(Box::new(0_u8))
}

/// Exercises `HostMemoryPort` and `SimulatedMemoryPort` across all valid and fault-injected branches.
///
/// # Errors
/// Returns [`OlangError`] if any port invariant fails.
#[test]
fn host_and_simulated_memory_ports_all_branches() -> OlangResult<()> {
    ensure(ensure(false, "probe").is_err(), "probe")?;
    let host = HostMemoryPort;
    ensure(
        host.allocate_arena(0, 8).is_err()
            && host.allocate_arena(64, 4).is_err()
            && host.allocate_arena(64, 12).is_err()
            && host.allocate_arena(usize::MAX, 131_072).is_err()
            && host.allocate_arena(1_usize << 60, 4096).is_err(),
        "HostMemoryPort validation & mmap failure",
    )?;

    let r1 = host.allocate_arena(4096, 4096)?;
    let r2 = host.allocate_arena(4096, 131_072)?;
    ensure(
        !r1.base_ptr().is_null()
            && !r1.word_ptr().is_null()
            && r1.byte_len() == 4096
            && r1.align() == 4096
            && !r1.raw_base().is_null()
            && r1.raw_len() >= 4096
            && r1.region_id() == 0
            && r2.base_ptr().addr().trailing_zeros() >= 17,
        "ArenaRegion getters & >64KiB alignment",
    )?;
    // SAFETY: Releasing freshly allocated arenas and testing invalid munmap inputs.
    unsafe {
        host.release_arena(r1)?;
        host.release_arena(r2)?;
        let null_reg = ArenaRegion::from_parts(ptr::null_mut(), 0, 8, ptr::null_mut(), 0, 0);
        let zero_len_reg = ArenaRegion::from_parts(
            ptr::without_provenance_mut(8),
            0,
            8,
            ptr::without_provenance_mut(4096),
            0,
            0,
        );
        let bad_munmap = ArenaRegion::from_parts(
            ptr::without_provenance_mut(8),
            8,
            8,
            ptr::without_provenance_mut(1),
            4096,
            0,
        );
        ensure(
            host.release_arena(null_reg).is_err()
                && host.release_arena(zero_len_reg).is_err()
                && host.release_arena(bad_munmap).is_err(),
            "HostMemoryPort invalid release_arena",
        )?;
    }

    let sim = SimulatedMemoryPort::default();
    sim.inject_fail_after(1);
    let s1 = sim.allocate_arena(64, 16)?;
    ensure(
        sim.live_bytes() == 64
            && sim.active_region_count() == 1
            && sim.allocate_arena(64, 16).is_err(),
        "SimulatedMemoryPort countdown fault",
    )?;
    ensure(
        sim.allocate_arena(usize::MAX, 16).is_err()
            && sim
                .allocate_arena(usize::MAX.saturating_sub(64), 128)
                .is_err(),
        "SimulatedMemoryPort overflow checks",
    )?;
    sim.set_max_bytes_budget(80);
    ensure(
        sim.allocate_arena(64, 16).is_err(),
        "SimulatedMemoryPort OOM",
    )?;
    sim.set_max_bytes_budget(usize::MAX);

    sim.inject_release_failure();
    // SAFETY: Testing simulated release failure, normal release, double-release, and unknown region!
    unsafe {
        ensure(sim.release_arena(s1).is_err(), "injected release fault")?;
        sim.release_arena(s1)?;
        ensure(
            sim.live_bytes() == 0 && sim.active_region_count() == 0,
            "released",
        )?;
        ensure(sim.release_arena(s1).is_err(), "double release rejected")?;
        let unknown = ArenaRegion::from_parts(ptr::null_mut(), 8, 8, ptr::null_mut(), 8, 999);
        ensure(
            sim.release_arena(unknown).is_err(),
            "unknown region rejected",
        )?;
    }
    Ok(())
}

/// Exercises `HostSyncPort`, `SimulatedSyncPort`, and `SimulatedFiberArchPort` across all branches.
///
/// # Errors
/// Returns [`OlangError`] if any synchronization or fiber arch port assertion fails.
#[test]
fn host_and_simulated_sync_and_fiber_arch_ports() -> OlangResult<()> {
    let host_sync = Arc::new(HostSyncPort::new());
    let tid = host_sync.spawn_thread(ThreadTask {
        entry: double_task,
        arg: 21,
    })?;
    let tid_panic = host_sync.spawn_thread(ThreadTask {
        entry: unwind_task,
        arg: 0,
    })?;
    ensure(
        host_sync.join_thread(tid)? == 42
            && host_sync.join_thread(tid).is_err()
            && host_sync.join_thread(tid_panic).is_err(),
        "HostSyncPort spawn/join & unwind error",
    )?;

    let mtx = host_sync.mutex_create()?;
    let cv = host_sync.condvar_create()?;
    let park = host_sync.park_create()?;
    ensure(
        host_sync.mutex_lock(mtx, 0).is_err()
            && host_sync.mutex_try_lock(mtx, 0).is_err()
            && host_sync.mutex_lock(SyncMutexId(999), 1).is_err()
            && host_sync.condvar_signal(SyncCondvarId(999)).is_err()
            && host_sync.park(SyncParkId(999)).is_err(),
        "HostSyncPort invalid IDs/owners",
    )?;

    host_sync.mutex_lock(mtx, 1)?;
    ensure(
        host_sync.mutex_lock(mtx, 1).is_err()
            && host_sync.mutex_try_lock(mtx, 2)? == LockAttemptOutcome::Contended
            && host_sync.mutex_unlock(mtx, 2).is_err()
            && host_sync.mutex_destroy(mtx).is_err(),
        "HostSyncPort error-checking mutex",
    )?;

    CONTEND_WORKER_ENTERED.store(false, std::sync::atomic::Ordering::SeqCst);
    PARENT_ENTERING_PARK.store(false, std::sync::atomic::Ordering::SeqCst);
    let shared = (Arc::clone(&host_sync), mtx, cv, park);
    let worker_tid = host_sync.spawn_thread(ThreadTask {
        entry: host_contend_worker,
        arg: (&raw const shared).expose_provenance(),
    })?;
    while !CONTEND_WORKER_ENTERED.load(std::sync::atomic::Ordering::SeqCst) {
        std::thread::yield_now();
    }
    std::thread::sleep(std::time::Duration::from_millis(15));
    host_sync.condvar_wait(cv, mtx, 1)?;
    host_sync.mutex_unlock(mtx, 1)?;
    PARENT_ENTERING_PARK.store(true, std::sync::atomic::Ordering::SeqCst);
    host_sync.park(park)?;
    ensure(host_sync.join_thread(worker_tid)? == 1, "contend worker")?;

    // Cover pre-notified `park` fast path (`!*permit == false`) deterministically, then `condvar_broadcast`:
    host_sync.unpark(park)?;
    host_sync.park(park)?;
    let waiter_tid = host_sync.spawn_thread(ThreadTask {
        entry: host_bcast_waiter,
        arg: (&raw const shared).expose_provenance(),
    })?;
    host_sync.park(park)?;
    std::thread::sleep(std::time::Duration::from_millis(15));
    host_sync.condvar_broadcast(cv)?;
    ensure(host_sync.join_thread(waiter_tid)? == 7, "bcast waiter")?;
    ensure(
        host_sync.mutex_try_lock(mtx, 1)? == LockAttemptOutcome::Acquired,
        "try_lock acquired",
    )?;
    host_sync.mutex_unlock(mtx, 1)?;
    host_sync.mutex_destroy(mtx)?;
    host_sync.condvar_destroy(cv)?;
    host_sync.park_destroy(park)?;
    ensure(
        host_sync.condvar_destroy(cv).is_err() && host_sync.park_destroy(park).is_err(),
        "double destroy rejected",
    )
}

/// Exercises `SimulatedSyncPort` across all valid and fault-injected branches.
///
/// # Errors
/// Returns [`OlangError`] if any simulated synchronization check fails.
#[test]
fn simulated_sync_port_all_branches() -> OlangResult<()> {
    let sim = SimulatedSyncPort::new();
    for fault in [
        SyncFaultKind::SpawnThread,
        SyncFaultKind::MutexCreate,
        SyncFaultKind::CondvarCreate,
        SyncFaultKind::ParkCreate,
    ] {
        sim.inject_fault(fault);
        let failed = match fault {
            SyncFaultKind::SpawnThread => sim
                .spawn_thread(ThreadTask {
                    entry: double_task,
                    arg: 1,
                })
                .is_err(),
            SyncFaultKind::MutexCreate => sim.mutex_create().is_err(),
            SyncFaultKind::CondvarCreate => sim.condvar_create().is_err(),
            SyncFaultKind::ParkCreate => sim.park_create().is_err(),
        };
        ensure(failed, "SimulatedSyncPort injected fault")?;
    }
    let st = sim.spawn_thread(ThreadTask {
        entry: double_task,
        arg: 5,
    })?;
    ensure(
        sim.join_thread(st)? == 10 && sim.join_thread(SyncThreadId(99)).is_err(),
        "sim thread",
    )?;
    let sm = sim.mutex_create()?;
    let sc = sim.condvar_create()?;
    let sp = sim.park_create()?;
    ensure(
        sim.mutex_lock(sm, 0).is_err()
            && sim.mutex_try_lock(sm, 0).is_err()
            && sim.mutex_lock(SyncMutexId(99), 1).is_err()
            && sim.mutex_try_lock(SyncMutexId(99), 1).is_err()
            && sim.mutex_unlock(SyncMutexId(99), 1).is_err()
            && sim.mutex_destroy(SyncMutexId(99)).is_err(),
        "sim mutex invalid args",
    )?;
    ensure(
        sim.mutex_try_lock(sm, 1)? == LockAttemptOutcome::Acquired
            && sim.mutex_try_lock(sm, 2)? == LockAttemptOutcome::Contended
            && sim.mutex_lock(sm, 2).is_err()
            && sim.mutex_unlock(sm, 2).is_err()
            && sim.mutex_destroy(sm).is_err(),
        "sim mutex contention",
    )?;
    ensure(
        sim.condvar_wait(SyncCondvarId(99), sm, 1).is_err() && sim.condvar_wait(sc, sm, 1).is_err(),
        "sim condvar wait errors",
    )?;
    sim.condvar_signal(sc)?;
    sim.condvar_wait(sc, sm, 1)?;
    sim.condvar_broadcast(sc)?;
    sim.condvar_wait(sc, sm, 1)?;
    sim.mutex_unlock(sm, 1)?;
    sim.mutex_destroy(sm)?;
    sim.condvar_destroy(sc)?;
    ensure(
        sim.condvar_signal(sc).is_err()
            && sim.condvar_broadcast(sc).is_err()
            && sim.condvar_destroy(sc).is_err(),
        "sim condvar post-destroy",
    )?;
    ensure(sim.park(sp).is_err(), "sim park without permit")?;
    sim.unpark(sp)?;
    sim.park(sp)?;
    sim.park_destroy(sp)?;
    ensure(
        sim.park(sp).is_err() && sim.unpark(sp).is_err() && sim.park_destroy(sp).is_err(),
        "sim park post-destroy",
    )
}

/// Exercises `SimulatedFiberArchPort` across context validation, fault injection, and switches.
///
/// # Errors
/// Returns [`OlangError`] if any simulated fiber arch port check fails.
#[test]
fn simulated_fiber_arch_port_all_branches() -> OlangResult<()> {
    let farch = SimulatedFiberArchPort::new();
    farch.inject_alloc_failure();
    ensure(farch.create_root_context().is_err(), "root alloc fault")?;
    let root = farch.create_root_context()?;
    let mem = SimulatedMemoryPort::new();
    let stk = mem.allocate_arena(8192, 16)?;
    ensure(
        farch
            .init_stack_context(ptr::null_mut(), 8192, dummy_fiber_entry, 0)
            .is_err()
            && farch
                .init_stack_context(ptr::without_provenance_mut(4), 8192, dummy_fiber_entry, 0)
                .is_err()
            && farch
                .init_stack_context(stk.base_ptr(), 1024, dummy_fiber_entry, 0)
                .is_err()
            && farch
                .init_stack_context(stk.base_ptr(), 4100, dummy_fiber_entry, 0)
                .is_err(),
        "init_stack_context validation",
    )?;
    farch.inject_alloc_failure();
    ensure(
        farch
            .init_stack_context(stk.base_ptr(), 8192, dummy_fiber_entry, 0)
            .is_err(),
        "stack alloc fault",
    )?;
    let child = farch.init_stack_context(stk.base_ptr(), 8192, dummy_fiber_entry, 0)?;
    // SAFETY: Simulated stack switch only updates counters/logs.
    unsafe {
        ensure(farch.switch_stacks(root, root).is_err(), "self switch")?;
        farch.inject_switch_failure();
        ensure(farch.switch_stacks(root, child).is_err(), "switch fault")?;
        ensure(
            farch.switch_stacks(StackContextId(99), child).is_err()
                && farch.switch_stacks(root, StackContextId(99)).is_err(),
            "unknown switch ctx",
        )?;
        farch.switch_stacks(root, child)?;
    }
    let (_, slen, enters) = farch.inspect_context(child)?;
    ensure(
        slen == 8192
            && enters == 1
            && farch.switch_history().len() == 1
            && farch.inspect_context(StackContextId(99)).is_err(),
        "inspect_context & switch_history",
    )?;
    farch.destroy_context(child)?;
    farch.destroy_context(root)?;
    ensure(farch.destroy_context(child).is_err(), "double destroy")?;
    // SAFETY: Releasing `stk`.
    unsafe { mem.release_arena(stk) }
}

/// Exercises `RuntimeValue` headers, immediates, closures, `Infix_tag` pointers, and `Forward_tag` chains.
///
/// # Errors
/// Returns [`OlangError`] if any `RuntimeValue` encoding or header check fails.
#[test]
fn runtime_value_headers_closures_infix_and_forwards() -> OlangResult<()> {
    let hdr = DecodedHeader::from_raw(
        GcHeaderWord::encode(Wosize::new(3)?, GcColor::One, BlockTag::Structured(2)).raw(),
    );
    let recolored = DecodedHeader::from_raw(hdr.with_color_raw(GcColor::Two));
    let retagged = DecodedHeader::from_raw(hdr.with_tag_raw(BlockTag::String));
    ensure(
        hdr.is_scannable()
            && recolored.color == GcColor::Two
            && !retagged.is_scannable()
            && compute_string_layout(usize::MAX).is_err(),
        "DecodedHeader & string layout",
    )?;

    let ok_name = NonEmptyText::new("Ok")?;
    let pv = PolyVariantTagHash::from_tag_name(&ok_name);
    ensure(
        RuntimeValue::from_poly_variant_hash(pv).is_immediate()
            && !RuntimeValue::from_raw(0).is_block()
            && RuntimeValue::from_bool(true) == RuntimeValue::TRUE
            && RuntimeValue::from_bool(false) == RuntimeValue::FALSE
            && RuntimeValue::from_block_ptr(ptr::null_mut()).is_err()
            && RuntimeValue::from_block_ptr(ptr::without_provenance_mut(3)).is_err()
            && RuntimeValue::from_raw(0).as_block_ptr().is_err()
            && RuntimeValue::from_raw(2).as_block_ptr().is_err()
            && RuntimeValue::UNIT.as_block_ptr().is_err(),
        "immediate/pointer checks",
    )?;

    let ar = ClosureArity::new(3)?;
    let ci = RuntimeValue::encode_closure_info(ar, 4);
    let (dec_ar, dec_env) = ci.decode_closure_info()?;
    ensure(
        dec_ar.get() == 3
            && dec_env == 4
            && RuntimeValue::from_raw(0).decode_closure_info().is_err()
            && RuntimeValue::from_raw(1).decode_closure_info().is_err(),
        "closure info word",
    )
}

/// Exercises structured block fields, boxed doubles, float arrays, and OCaml string padding.
///
/// # Errors
/// Returns [`OlangError`] if any heap block or string layout check fails.
#[test]
fn runtime_value_blocks_doubles_and_strings() -> OlangResult<()> {
    let mem = SimulatedMemoryPort::new();
    let arena = mem.allocate_arena(4096, 16)?;
    let base = arena.word_ptr();
    // SAFETY: Initializing synthetic blocks inside 4096-byte `arena` for exhaustive `value.rs` validation.
    unsafe {
        ensure(
            RuntimeValue::init_block_at(
                ptr::null_mut(),
                GcHeaderWord::encode(Wosize::new(1)?, GcColor::Zero, BlockTag::Structured(0)),
                0,
            )
            .is_err()
                && RuntimeValue::init_block_at(
                    ptr::without_provenance_mut(2),
                    GcHeaderWord::encode(Wosize::new(1)?, GcColor::Zero, BlockTag::Structured(0)),
                    0,
                )
                .is_err(),
            "null & misaligned init_block_at",
        )?;

        // Structured block field read/write & out-of-bounds
        let b2 = RuntimeValue::init_block_at(
            base,
            GcHeaderWord::encode(Wosize::new(2)?, GcColor::Zero, BlockTag::Structured(0)),
            RuntimeValue::UNIT.raw(),
        )?;
        b2.write_raw_header(
            GcHeaderWord::encode(Wosize::new(2)?, GcColor::Two, BlockTag::Structured(0)).raw(),
        )?;
        b2.write_field_init(0, RuntimeValue::TRUE)?;
        ensure(
            b2.read_field(0)? == RuntimeValue::TRUE
                && b2.read_field(5).is_err()
                && b2.write_field_init(5, RuntimeValue::UNIT).is_err(),
            "field read/write bounds",
        )?;

        // Double & Double_array validation
        let dbl = RuntimeValue::init_block_at(
            base.add(4),
            GcHeaderWord::encode(Wosize::new(1)?, GcColor::Zero, BlockTag::Double),
            0,
        )?;
        dbl.write_double(9.5)?;
        ensure(
            (dbl.read_double()? - 9.5).abs() < f64::EPSILON
                && b2.read_double().is_err()
                && b2.write_double(1.0).is_err(),
            "double checks",
        )?;

        let da = RuntimeValue::init_block_at(
            base.add(8),
            GcHeaderWord::encode(Wosize::new(2)?, GcColor::Zero, BlockTag::DoubleArray),
            0,
        )?;
        da.write_double_field(1, -4.5)?;
        ensure(
            (da.read_double_field(1)? + 4.5).abs() < f64::EPSILON
                && da.read_double_field(9).is_err()
                && da.write_double_field(9, 0.0).is_err()
                && b2.read_double_field(0).is_err()
                && b2.write_double_field(0, 0.0).is_err(),
            "double_array checks",
        )?;

        // String_tag init, corrupted pad byte, wrong wosize/tag
        let s_blk = RuntimeValue::init_block_at(
            base.add(12),
            GcHeaderWord::encode(Wosize::new(1)?, GcColor::Zero, BlockTag::String),
            0,
        )?;
        s_blk.init_string_bytes(b"abc")?;
        ensure(
            s_blk.string_bytes()? == b"abc"
                && b2.init_string_bytes(b"abc").is_err()
                && s_blk.init_string_bytes(b"too_long_for_1_word").is_err()
                && b2.string_len().is_err(),
            "string init & mismatch",
        )?;
        s_blk.as_block_ptr()?.cast::<u8>().add(7).write(99);
        ensure(s_blk.string_len().is_err(), "corrupted string pad byte")?;
        mem.release_arena(arena)?;
    }
    Ok(())
}

/// Exercises `Closure_tag`, `Infix_tag`, `Object_tag`, `Forward_tag`, and wrong-wosize errors.
///
/// # Errors
/// Returns [`OlangError`] if any closure, object, or forward block invariant fails.
#[test]
fn runtime_value_closures_objects_and_forwards() -> OlangResult<()> {
    let mem = SimulatedMemoryPort::new();
    let arena = mem.allocate_arena(4096, 16)?;
    let base = arena.word_ptr();
    // SAFETY: Initializing synthetic closure/object/forward blocks inside 4096-byte `arena`.
    unsafe {
        let b2 = RuntimeValue::init_block_at(
            base,
            GcHeaderWord::encode(Wosize::new(2)?, GcColor::Zero, BlockTag::Structured(0)),
            RuntimeValue::UNIT.raw(),
        )?;

        // `Closure_tag` + `Infix_tag` enclosing closure resolution!
        let parent_cl = RuntimeValue::init_block_at(
            base.add(20),
            GcHeaderWord::encode(Wosize::new(6)?, GcColor::Zero, BlockTag::Closure),
            0,
        )?;
        let infix_cl = RuntimeValue::init_block_at(
            base.add(23),
            GcHeaderWord::encode(Wosize::new(3)?, GcColor::Zero, BlockTag::Infix),
            0,
        )?;
        let bad_infix_0 = RuntimeValue::init_block_at(
            base.add(30),
            GcHeaderWord::encode(Wosize::new(0)?, GcColor::Zero, BlockTag::Infix),
            0,
        )?;
        let bad_infix_parent = RuntimeValue::init_block_at(
            base.add(34),
            GcHeaderWord::encode(Wosize::new(3)?, GcColor::Zero, BlockTag::Infix),
            0,
        )?;
        ensure(
            parent_cl.resolve_enclosing_closure()? == parent_cl
                && infix_cl.resolve_enclosing_closure()? == parent_cl
                && bad_infix_0.resolve_enclosing_closure().is_err()
                && bad_infix_parent.resolve_enclosing_closure().is_err()
                && b2.resolve_enclosing_closure().is_err(),
            "Infix_tag resolution",
        )?;
        verify_closure_infix_scan_limit_and_immediate_collisions(b2, parent_cl)?;

        // `Object_tag` header fields & invalid tag/wosize
        let obj = RuntimeValue::init_block_at(
            base.add(40),
            GcHeaderWord::encode(Wosize::new(2)?, GcColor::Zero, BlockTag::Object),
            0,
        )?;
        obj.write_field_init(0, b2)?;
        obj.write_field_init(1, RuntimeValue::from_i64_wrapping(77))?;
        let (mt, oid) = obj.read_object_header_fields()?;
        ensure(
            mt == b2 && oid.raw() == 77 && b2.read_object_header_fields().is_err(),
            "Object_tag header",
        )?;

        // `Forward_tag` zero-wosize error & >64-hop cycle error!
        let fwd_zero = RuntimeValue::init_block_at(
            base.add(46),
            GcHeaderWord::encode(Wosize::new(0)?, GcColor::Zero, BlockTag::Forward),
            0,
        )?;
        let fwd_cyc = RuntimeValue::init_block_at(
            base.add(50),
            GcHeaderWord::encode(Wosize::new(1)?, GcColor::Zero, BlockTag::Forward),
            0,
        )?;
        fwd_cyc.write_field_init(0, fwd_cyc)?;
        ensure(
            fwd_zero.shortcut_forward().is_err()
                && fwd_cyc.shortcut_forward().is_err()
                && RuntimeValue::TRUE.shortcut_forward()? == RuntimeValue::TRUE,
            "Forward_tag zero & cycle detection",
        )?;

        // Wrong-wosize Double (`wosize = 2`), String (`wosize = 0`), and Object (`wosize = 1`)
        let bad_dbl_wo = RuntimeValue::init_block_at(
            base.add(56),
            GcHeaderWord::encode(Wosize::new(2)?, GcColor::Zero, BlockTag::Double),
            0,
        )?;
        let bad_str_wo = RuntimeValue::init_block_at(
            base.add(62),
            GcHeaderWord::encode(Wosize::new(0)?, GcColor::Zero, BlockTag::String),
            0,
        )?;
        let bad_obj_wo = RuntimeValue::init_block_at(
            base.add(66),
            GcHeaderWord::encode(Wosize::new(1)?, GcColor::Zero, BlockTag::Object),
            0,
        )?;
        ensure(
            bad_dbl_wo.read_double().is_err()
                && bad_dbl_wo.write_double(1.0).is_err()
                && bad_str_wo.init_string_bytes(b"").is_err()
                && bad_str_wo.string_len().is_err()
                && bad_obj_wo.read_object_header_fields().is_err(),
            "wrong-wosize Double/String/Object checks",
        )?;

        mem.release_arena(arena)?;
    }
    let _ = OcamlInt63::new(0)?;
    Ok(())
}

/// Exercises every branch of [`DecodedHeader::closure_infix_scan_limit`] and
/// [`DecodedHeader::is_embedded_infix_header_at`], including `Val_int(-4)` (`0xFFFF_FFFF_FFFF_FFF9`)
/// and `Val_int(124)` (`249`) immediate byte collisions with `Infix_tag` (`249`).
///
/// # Arguments
/// * `b2` - Structured 2-word non-closure block fixture.
/// * `parent_cl` - 6-word `Closure_tag` block fixture.
///
/// # Errors
/// Returns [`OlangError`] if any closure `Infix_tag` scan-limit or header predicate branch deviates.
///
/// # Safety
/// `b2` and `parent_cl` must point to live blocks inside the caller's simulated arena.
unsafe fn verify_closure_infix_scan_limit_and_immediate_collisions(
    b2: RuntimeValue,
    parent_cl: RuntimeValue,
) -> OlangResult<()> {
    let short_cl_hdr = DecodedHeader::from_raw(
        GcHeaderWord::encode(Wosize::new(3)?, GcColor::Zero, BlockTag::Closure).raw(),
    );
    // SAFETY: Caller guarantees `b2` (2-word block) and `parent_cl` (6-word closure) are live in `arena`.
    let (non_lim, short_lim, lim_packed, lim_oob_legacy, lim_uniform, lim_legacy) = unsafe {
        let non_cl_hdr = b2.read_header()?;
        let cl6_hdr = parent_cl.read_header()?;
        let cl6_ptr = parent_cl.as_block_ptr()?;
        cl6_ptr.add(1).write((((4_u64 << 32) | 1_u64) << 1) | 1_u64);
        let lp = cl6_hdr.closure_infix_scan_limit(cl6_ptr);
        cl6_ptr
            .add(1)
            .write((((99_u64 << 32) | 1_u64) << 1) | 1_u64);
        let lo = cl6_hdr.closure_infix_scan_limit(cl6_ptr);
        cl6_ptr.add(1).write((1_u64 << 62) | 3_u64);
        let lu = cl6_hdr.closure_infix_scan_limit(cl6_ptr);
        cl6_ptr.add(1).write(3_u64);
        let ll = cl6_hdr.closure_infix_scan_limit(cl6_ptr);
        let nl = non_cl_hdr.closure_infix_scan_limit(b2.as_block_ptr()?);
        let sl = short_cl_hdr.closure_infix_scan_limit(cl6_ptr);
        (nl, sl, lp, lo, lu, ll)
    };
    let valid_inf = GcHeaderWord::encode(Wosize::new(3)?, GcColor::Zero, BlockTag::Infix).raw();
    let colored_inf = GcHeaderWord::encode(Wosize::new(3)?, GcColor::Three, BlockTag::Infix).raw();
    let zero_wo_inf = GcHeaderWord::encode(Wosize::new(0)?, GcColor::Zero, BlockTag::Infix).raw();
    let huge_wo_inf = GcHeaderWord::encode(Wosize::new(9)?, GcColor::Zero, BlockTag::Infix).raw();
    let neg4_raw = RuntimeValue::from_i64_wrapping(-4).raw();
    ensure(
        non_lim == 0
            && short_lim == 0
            && lim_packed == 4
            && lim_oob_legacy == 5
            && lim_uniform == 2
            && lim_legacy == 5
            && !DecodedHeader::is_embedded_infix_header_at(valid_inf, 1, 6, 5)
            && !DecodedHeader::is_embedded_infix_header_at(valid_inf, 5, 6, 5)
            && !DecodedHeader::is_embedded_infix_header_at(3_u64, 2, 6, 5)
            && !DecodedHeader::is_embedded_infix_header_at(colored_inf, 2, 6, 5)
            && !DecodedHeader::is_embedded_infix_header_at(neg4_raw, 2, 6, 5)
            && !DecodedHeader::is_embedded_infix_header_at(zero_wo_inf, 2, 6, 5)
            && !DecodedHeader::is_embedded_infix_header_at(huge_wo_inf, 2, 6, 5)
            && DecodedHeader::is_embedded_infix_header_at(valid_inf, 2, 6, 5),
        "closure_infix_scan_limit and is_embedded_infix_header_at branches",
    )
}

/// Exercises `config.rs` (`MinorHeapWords`, `MajorSliceIncrement`, `SpaceOverheadPct`,
/// `BacktraceRecordingMode`, and `OcamlRunparamConfig::parse` / `from_env_pair` / `from_process_env`).
///
/// # Errors
/// Returns [`OlangError`] if any runtime configuration validation or parser invariant fails.
#[test]
fn runparam_config_and_domain_types_cover_all_branches() -> OlangResult<()> {
    use olang_rt::config::{
        BacktraceRecordingMode, DEFAULT_MINOR_HEAP_WORDS, MAX_MINOR_HEAP_WORDS,
        MIN_MINOR_HEAP_WORDS, MajorSliceIncrement, MinorHeapWords, OcamlRunparamConfig,
        SpaceOverheadPct,
    };

    let clone_copy = |x: OcamlRunparamConfig| x;
    let valid_minor = MinorHeapWords::try_new(65_536)?;
    ensure(
        MinorHeapWords::DEFAULT.words() == DEFAULT_MINOR_HEAP_WORDS
            && MinorHeapWords::DEFAULT.byte_len() == 2 * 1024 * 1024
            && valid_minor.words() == 65_536
            && MinorHeapWords::try_new(MIN_MINOR_HEAP_WORDS - 1).is_err()
            && MinorHeapWords::try_new(MAX_MINOR_HEAP_WORDS + 1).is_err()
            && MinorHeapWords::clamped(1).words() == MIN_MINOR_HEAP_WORDS
            && MinorHeapWords::clamped(usize::MAX).words() == MAX_MINOR_HEAP_WORDS
            && MajorSliceIncrement::new(42).value() == 42
            && SpaceOverheadPct::clamped(1).percent() == 10
            && SpaceOverheadPct::clamped(99_999).percent() == 10_000,
        "MinorHeapWords, MajorSliceIncrement, and SpaceOverheadPct bounds",
    )?;

    let parsed_all =
        OcamlRunparamConfig::parse("s=512k, i=2M, o=1G, b=1, unknown=7, malformed, s=bad, i=, o=x");
    let parsed_b_bare = OcamlRunparamConfig::parse("b, s=8192");
    let parsed_b_zero = OcamlRunparamConfig::parse("b=0, o=80");
    let from_primary = OcamlRunparamConfig::from_env_pair(Some("s=16k"), Some("s=32k"));
    let from_legacy = OcamlRunparamConfig::from_env_pair(None, Some("s=32k"));
    let from_none = OcamlRunparamConfig::from_env_pair(None, None);
    let from_proc = OcamlRunparamConfig::from_process_env();

    ensure(
        parsed_all.minor_heap.words() == 524_288
            && parsed_all.major_slice.value() == 2_097_152
            && parsed_all.space_overhead.percent() == 10_000
            && parsed_all.backtrace == BacktraceRecordingMode::Enabled
            && parsed_b_bare.backtrace == BacktraceRecordingMode::Enabled
            && parsed_b_bare.minor_heap.words() == 8_192
            && parsed_b_zero.backtrace == BacktraceRecordingMode::Disabled
            && parsed_b_zero.space_overhead.percent() == 80
            && from_primary.minor_heap.words() == 16_384
            && from_legacy.minor_heap.words() == 32_768
            && from_none == OcamlRunparamConfig::DEFAULT
            && clone_copy(from_proc) == from_proc
            && parsed_all != parsed_b_zero
            && !format!(
                "{parsed_all:?}{:?}{:?}{:?}",
                valid_minor, parsed_all.major_slice, parsed_all.space_overhead
            )
            .is_empty(),
        "OcamlRunparamConfig parsing, env resolution, and traits",
    )
}

/// Covers demand-paged [`OsMemoryPort::reserve_arena`], [`olang_rt::ffi::ArenaPoolCapacity`], and
/// [`olang_rt::ffi::RetiredMinorArenaPool`] across misses, exact hits, capacity eviction, and traits.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn reserve_arena_and_retired_minor_arena_pool_cover_all_branches() -> OlangResult<()> {
    use olang_rt::ffi::{ArenaPoolCapacity, RetiredMinorArenaPool};
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    let host = HostMemoryPort;
    ensure(
        host.reserve_arena(0, 4096).is_err() && host.reserve_arena(4096, 3).is_err(),
        "HostMemoryPort::reserve_arena validates byte_len and alignment",
    )?;
    let host_r = host.reserve_arena(65_536, 4096)?;
    // SAFETY: Releasing freshly reserved host arena with no live pointers.
    unsafe { host.release_arena(host_r)? };

    let cap_def = ArenaPoolCapacity::default();
    let cap_two = ArenaPoolCapacity::new(2);
    let copy_cap = |c: ArenaPoolCapacity| c;
    let mut hasher = DefaultHasher::new();
    cap_two.hash(&mut hasher);
    ensure(
        cap_def == ArenaPoolCapacity::DEFAULT
            && cap_def.max_arenas() == 8
            && copy_cap(cap_two).max_arenas() == 2
            && cap_two < cap_def
            && hasher.finish() != 0
            && !format!("{cap_two:?}").is_empty(),
        "ArenaPoolCapacity constructors and derived traits",
    )?;

    let default_pool = RetiredMinorArenaPool::default();
    ensure(
        default_pool.capacity() == ArenaPoolCapacity::DEFAULT
            && default_pool.cached_count() == 0
            && default_pool.acquire_matching(4096, 4096).is_none()
            && !format!("{default_pool:?}").is_empty(),
        "RetiredMinorArenaPool default and empty miss",
    )?;

    let sim = SimulatedMemoryPort::new();
    let pool = RetiredMinorArenaPool::new(cap_two);
    let a1 = sim.reserve_arena(8192, 4096)?;
    let a2 = sim.reserve_arena(16_384, 64)?;
    let a3 = sim.reserve_arena(8192, 4096)?;
    let a4 = sim.reserve_arena(8192, 4096)?;

    // SAFETY: `a1..a4` were allocated from `sim` and have no live mutator references.
    unsafe {
        pool.recycle_or_release(a1, &sim)?;
        pool.recycle_or_release(a2, &sim)?;
        ensure(
            pool.cached_count() == 2 && sim.active_region_count() == 4,
            "two arenas retained under capacity",
        )?;

        // Non-matching byte_len and non-matching align both miss:
        ensure(
            pool.acquire_matching(32_768, 4096).is_none()
                && pool.acquire_matching(8192, 64).is_none(),
            "non-matching byte_len and align miss",
        )?;

        // Capacity-full eviction calls `sim.release_arena(a3)`:
        pool.recycle_or_release(a3, &sim)?;
        ensure(
            pool.cached_count() == 2 && sim.active_region_count() == 3,
            "capacity-full recycle_or_release evicts via release_arena",
        )?;

        // Capacity-full fault propagation when `release_arena` fails:
        sim.inject_release_failure();
        ensure(
            pool.recycle_or_release(a4, &sim).is_err(),
            "release_arena error propagated when pool is full",
        )?;
        sim.release_arena(a4)?;

        // Exact-match hits drain the pool cleanly:
        let hit_16k =
            pool.acquire_matching(16_384, 64)
                .ok_or_else(|| OlangError::RuntimeFault {
                    subsystem: "test",
                    reason: String::from("expected 16_384-byte arena hit"),
                })?;
        let hit_8k = pool
            .acquire_matching(8192, 4096)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "test",
                reason: String::from("expected 8192-byte arena hit"),
            })?;
        ensure(
            hit_16k.byte_len() == 16_384 && hit_8k.byte_len() == 8192 && pool.cached_count() == 0,
            "exact-size arena hits drained pool",
        )?;
        sim.release_arena(hit_16k)?;
        sim.release_arena(hit_8k)?;
        ensure(
            sim.active_region_count() == 0,
            "all simulated arenas released",
        )
    }
}

/// Covers [`OsMemoryPort::reset_arena_pages`] on [`HostMemoryPort`] and [`SimulatedMemoryPort`]
/// plus `>= 1 MiB` page-reset recycling in [`olang_rt::ffi::RetiredMinorArenaPool`].
///
/// # Errors
/// Returns [`OlangError`] if any page-reset or fault-injection branch fails.
#[test]
fn reset_arena_pages_host_simulated_and_large_pool_recycle() -> OlangResult<()> {
    use olang_rt::ffi::{ArenaPoolCapacity, RetiredMinorArenaPool};

    let host = HostMemoryPort;
    let mapped = host.allocate_arena(16_384, 4096)?;
    let null_reg = ArenaRegion::from_parts(ptr::null_mut(), 0, 8, ptr::null_mut(), 0, 0);
    let zero_len_reg = ArenaRegion::from_parts(
        ptr::without_provenance_mut(8),
        0,
        8,
        ptr::without_provenance_mut(4096),
        0,
        0,
    );
    let bad_addr_reg = ArenaRegion::from_parts(
        ptr::without_provenance_mut(8),
        8,
        8,
        ptr::without_provenance_mut(1),
        4096,
        0,
    );
    // SAFETY: Writing non-zero word, resetting `mapped`, testing invalid descriptors, and releasing `mapped`.
    unsafe {
        mapped.word_ptr().write(0xDEAD_BEEF_CAFE_BABE);
        host.reset_arena_pages(mapped)?;
        ensure(
            host.reset_arena_pages(null_reg).is_err()
                && host.reset_arena_pages(zero_len_reg).is_err()
                && host.reset_arena_pages(bad_addr_reg).is_err(),
            "HostMemoryPort::reset_arena_pages error paths",
        )?;
        host.release_arena(mapped)?;
    }

    let sim = SimulatedMemoryPort::new();
    let s_big = sim.reserve_arena(2 * 1024 * 1024, 4096)?;
    let pool = RetiredMinorArenaPool::new(ArenaPoolCapacity::new(2));
    // SAFETY: Testing simulated reset fault, normal reset, unknown reset, and large-arena pool reset.
    unsafe {
        s_big.word_ptr().write(0x1234_5678);
        sim.inject_reset_failure();
        ensure(
            sim.reset_arena_pages(s_big).is_err() && sim.reset_count() == 0,
            "injected SimulatedMemoryPort reset failure",
        )?;
        sim.reset_arena_pages(s_big)?;
        ensure(
            s_big.word_ptr().read() == 0 && sim.reset_count() == 1,
            "SimulatedMemoryPort::reset_arena_pages zeroes words and increments reset_count",
        )?;
        let unknown = ArenaRegion::from_parts(ptr::null_mut(), 8, 8, ptr::null_mut(), 8, 777);
        ensure(
            sim.reset_arena_pages(unknown).is_err(),
            "SimulatedMemoryPort::reset_arena_pages rejects unknown region",
        )?;

        pool.recycle_or_release(s_big, &sim)?;
        ensure(
            sim.reset_count() == 2 && pool.cached_count() == 1,
            "RetiredMinorArenaPool resets >= 1 MiB retired minor arenas",
        )?;
        if let Some(reclaimed) = pool.acquire_matching(2 * 1024 * 1024, 4096) {
            sim.release_arena(reclaimed)?;
        }
    }
    Ok(())
}
