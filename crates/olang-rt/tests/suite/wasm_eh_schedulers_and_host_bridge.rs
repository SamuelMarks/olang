// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Phase W2 WebAssembly EH trampolines, `Asyncify`/`WasmFX` schedulers, WASI host bridge, and SP hooks.

use super::wasm_arenas_closures_and_shadow_gc::{
    call_prim, cl_identity, clone_via_bound, default_via_bound, ensure, exact_shadow_fiber_body,
    fn_addr, mk_str, ti,
};
use olang_error::OlangResult;
use olang_rt::arch::wasm_fiber::{
    AsyncifyFiberScheduler, AsyncifyHeader, AsyncifyStackPartition, AsyncifyState,
    AsyncifyTrampolineAction, SimulatedAsyncifyBackend, SimulatedWasmFxBackend, WasmFxContPort,
    WasmFxContRef, WasmFxFiberScheduler, WasmFxResumeOutcome,
};
use olang_rt::arch::{
    ArchCatchOutcome, MIN_FIBER_STACK_BYTES, MachineContext, WasmEhMode, WasmTryBodyFn,
    active_wasm_eh_asyncify_vtable, active_wasm_eh_mode, olang_rt_register_wasm_eh_asyncify_vtable,
    olang_rt_register_wasm_eh_throw_trampoline, olang_rt_register_wasm_eh_trampoline,
    olang_rt_register_wasm_sp_hooks, wasm_eh_begin_unwind, wasm_eh_try_call, wasm_get_shadow_sp,
    wasm_set_shadow_sp,
};
use olang_rt::domain::{AbiPtr64, CamlDomainState, CamlRootsBlock};
use olang_rt::ffi::program_entry::{
    decode_wasm32_ptr_for_host, encode_wasm32_ptr_for_host, olang_rt_run_main,
    olang_rt_wasi_populate_argv, olang_wasm_alloc, olang_wasm_alloc_ocaml_string, olang_wasm_free,
    olang_wasm_ocaml_string_len, olang_wasm_ocaml_string_ptr, populate_argv_from_vec,
};
use olang_rt::ffi::runtime_ops::{olang_rt_alloc_stack, olang_rt_domain_spawn, olang_rt_runstack};
use olang_rt::ffi::{
    caml_alloc_shr, caml_alloc_small, caml_local_roots_ptr, catch_caml_exception, from_c_val,
    write_block_words_unchecked,
};
use olang_rt::ports::OsMemoryPort;
use olang_rt::ports::OsSyncPort;
use olang_rt::ports::{
    ArenaRegion, DomainThreadingSupport, FiberArchPort, HostSyncPort,
    SINGLE_THREADED_WASM_SPAWN_ERR, SimulatedMemoryPort, SimulatedWasmHostIo,
    SimulatedWasmHostIoState, StackContextId, ThreadTask, WasmHostIoPort,
    WasmMulticoreThreadsPolicy, active_domain_threading_support, active_wasm_host_io_port,
    olang_rt_enable_wasm_multicore_threads, set_domain_threading_override,
    set_wasm_host_io_override, set_wasm_multicore_threads_enabled,
};
use olang_rt::value::RuntimeValue;
use olang_types::ocaml_abi::BlockTag;
use std::collections::HashSet;
use std::ptr;

/// Runs minor + full-major GC while `ExactShadowStackActive` is enabled, verifying promotion of rooted
/// young blocks, dirty `Infix_tag` closure fields, and suspended continuation `local_roots`.
///
/// # Arguments
/// * `infix_hdr` - Encoded `Infix_tag` interior header word.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on failure.
///
/// # Safety
/// Must be called on an attached runtime thread domain; caller restores `ConservativeFallback`.
pub(super) unsafe fn run_exact_shadow_gc_cycle(infix_hdr: u64) -> OlangResult<()> {
    // SAFETY: All heap allocations are rooted in `CamlRootsBlock` across `caml_gc_minor` and `caml_gc_full_major`.
    unsafe {
        let fib_fp: unsafe extern "C" fn(*mut CamlDomainState, i64) -> i64 =
            exact_shadow_fiber_body;
        let id_fp: unsafe extern "C" fn(*mut CamlDomainState, i64) -> i64 = cl_identity;
        let fib_fn_addr = u64::try_from(fn_addr(fib_fp)).unwrap_or(0);
        let id_fn_addr = u64::try_from(fn_addr(id_fp)).unwrap_or(0);
        let cl_fib = from_c_val(caml_alloc_shr(2, u32::from(BlockTag::Closure.to_byte())));
        write_block_words_unchecked(cl_fib, &[fib_fn_addr, 3]);
        let cl_id = from_c_val(caml_alloc_shr(2, u32::from(BlockTag::Closure.to_byte())));
        write_block_words_unchecked(cl_id, &[id_fn_addr, 3]);

        let cont0 = olang_rt_alloc_stack(1, 1, 1);
        let k_susp = olang_rt_runstack(cont0, cl_fib.raw().cast_signed(), 1);

        let y_dirty = from_c_val(caml_alloc_small(1, 0));
        write_block_words_unchecked(y_dirty, &[ti(515).cast_unsigned()]);
        let dirty_infix_cl = from_c_val(caml_alloc_shr(5, u32::from(BlockTag::Closure.to_byte())));
        write_block_words_unchecked(
            dirty_infix_cl,
            &[0x3333, 3, infix_hdr, 0x4444, y_dirty.raw()],
        );

        let mut roots_arr = [k_susp.cast_unsigned(), cl_id.raw(), dirty_infix_cl.raw()];
        let head = caml_local_roots_ptr();
        let prev = *head;
        let mut frame = CamlRootsBlock {
            next: prev,
            ntables: 1,
            nitems: 3,
            tables: [
                AbiPtr64::from_mut_ptr(roots_arr.as_mut_ptr()),
                AbiPtr64::null(),
                AbiPtr64::null(),
                AbiPtr64::null(),
                AbiPtr64::null(),
            ],
        };
        *head = AbiPtr64::from_mut_ptr(&raw mut frame);
        let _ = call_prim("caml_gc_minor", &[]);
        let _ = call_prim("caml_gc_full_major", &[]);
        *head = prev;

        let [k_u, id_u, dcl_u] = roots_arr;
        let resumed = call_prim("%resume", &[k_u.cast_signed(), id_u.cast_signed(), ti(0)]);
        let promoted_child = RuntimeValue::from_raw(dcl_u).read_field(4)?.read_field(0)?;
        ensure(
            resumed == ti(919) && promoted_child.raw().cast_signed() == ti(515),
            "ExactShadowStackActive minor + major GC preserved fiber & Infix_tag closure roots",
        )
    }
}

/// Counter recording invocations of `test_native_wasm_throw_hook`.
static THROW_HOOK_LAST_PAYLOAD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Simulated native Wasm EH `try_table` trampoline returning `0` when `arg < 100`, or `1` (`Raised`) otherwise.
///
/// # Arguments
/// * `_jmp_ctx` - Active `MachineContext` pointer.
/// * `body` - Body function pointer.
/// * `arg` - Body argument.
/// * `out_payload` - Output `u64` slot.
///
/// # Returns
/// `0` on normal return or `1` on simulated Wasm tag catch.
///
/// # Safety
/// `out_payload` must be a valid writable `*mut u64`.
unsafe extern "C" fn test_native_wasm_try_hook(
    _jmp_ctx: *mut MachineContext,
    body: WasmTryBodyFn,
    arg: usize,
    out_payload: *mut u64,
) -> i32 {
    if arg >= 100 {
        // SAFETY: `out_payload` is stack-pinned in `wasm_eh_try_call`.
        unsafe { out_payload.write(u64::try_from(arg).unwrap_or(0) ^ 0xBEEF) };
        1
    } else {
        let res = body(arg);
        // SAFETY: `out_payload` is stack-pinned in `wasm_eh_try_call`.
        unsafe { out_payload.write(res) };
        0
    }
}

/// Simulated native Wasm EH `throw $__olang_caml_exn` trampoline recording `raised_payload`.
///
/// # Arguments
/// * `_jmp_ctx` - Active `MachineContext` pointer.
/// * `raised_payload` - Raised exception packet bits.
///
/// # Safety
/// Lock-free atomic store.
unsafe extern "C" fn test_native_wasm_throw_hook(
    _jmp_ctx: *const MachineContext,
    raised_payload: u64,
) {
    THROW_HOOK_LAST_PAYLOAD.store(raised_payload, std::sync::atomic::Ordering::SeqCst);
}

/// Normal `WasmTryBodyFn` doubling `arg`.
///
/// # Arguments
/// * `arg` - Input word.
///
/// # Returns
/// `arg * 2` as `u64`.
extern "C" fn wasm_try_body_normal(arg: usize) -> u64 {
    u64::try_from(arg).unwrap_or(0).saturating_mul(2)
}

/// Unwinding `WasmTryBodyFn` invoking `wasm_eh_begin_unwind` on the `*mut MachineContext` passed via `ctx_addr`.
///
/// # Arguments
/// * `ctx_addr` - Exposed address of the enclosing `MachineContext`.
///
/// # Returns
/// `0` after arming Asyncify/portable unwind state.
extern "C" fn wasm_try_body_unwind(ctx_addr: usize) -> u64 {
    let ctx_ptr = ptr::with_exposed_provenance::<MachineContext>(ctx_addr);
    // SAFETY: `ctx_ptr` points to the enclosing `MachineContext` in `verify_wasm_eh_trampolines_and_asyncify_unwind`.
    unsafe {
        wasm_eh_begin_unwind(ctx_ptr, 0xCAFE_7777, active_wasm_eh_asyncify_vtable());
    }
    0
}

/// Exercises `WasmEhMode`, `olang_rt_register_wasm_eh_*`, `wasm_eh_try_call`, and `wasm_eh_begin_unwind`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if any native Wasm EH hook or Asyncify unwind state transition fails.
fn verify_wasm_eh_trampolines_and_asyncify_unwind() -> OlangResult<()> {
    SimulatedAsyncifyBackend::reset();
    olang_rt_register_wasm_eh_trampoline(None);
    olang_rt_register_wasm_eh_throw_trampoline(None);
    olang_rt_register_wasm_eh_asyncify_vtable(None);

    let m0 = WasmEhMode::default();
    let m1 = WasmEhMode::NativeWasmTag;
    let mut eh_set = HashSet::new();
    let _ = eh_set.insert(clone_via_bound(&m0));
    let _ = eh_set.insert(m1);
    ensure(
        m0 == WasmEhMode::AsyncifyUnwind
            && active_wasm_eh_mode() == WasmEhMode::AsyncifyUnwind
            && active_wasm_eh_asyncify_vtable().is_none()
            && eh_set.len() == 2
            && !format!("{m0:?} {m1:?}").is_empty(),
        "WasmEhMode traits & initial state",
    )?;

    let mut ctx = MachineContext::zeroed();
    let ctx_addr = (&raw mut ctx).expose_provenance();
    // SAFETY: Exercising null `jmp_ctx`, portable fallback, Asyncify unwind, and native Wasm EH hooks.
    unsafe {
        let null_ret = wasm_eh_try_call(ptr::null_mut(), wasm_try_body_normal, 21, None);
        wasm_eh_begin_unwind(
            ptr::null(),
            0x1111,
            Some(SimulatedAsyncifyBackend::vtable()),
        );
        let port_ok = wasm_eh_try_call(&raw mut ctx, wasm_try_body_normal, 15, None);
        let port_exn = wasm_eh_try_call(&raw mut ctx, wasm_try_body_unwind, ctx_addr, None);

        let vt = SimulatedAsyncifyBackend::vtable();
        olang_rt_register_wasm_eh_asyncify_vtable(Some(vt));
        ensure(
            active_wasm_eh_asyncify_vtable().is_some(),
            "asyncify vtable registered",
        )?;
        let as_ok = wasm_eh_try_call(&raw mut ctx, wasm_try_body_normal, 9, Some(vt));
        let as_exn = wasm_eh_try_call(&raw mut ctx, wasm_try_body_unwind, ctx_addr, Some(vt));
        ensure(
            SimulatedAsyncifyBackend::current_state() == AsyncifyState::Normal
                && null_ret == ArchCatchOutcome::Returned(42)
                && port_ok == ArchCatchOutcome::Returned(30)
                && port_exn == ArchCatchOutcome::Raised(0xCAFE_7777)
                && as_ok == ArchCatchOutcome::Returned(18)
                && as_exn == ArchCatchOutcome::Raised(0xCAFE_7777),
            "portable & Asyncify wasm_eh_try_call outcomes",
        )?;

        olang_rt_register_wasm_eh_trampoline(Some(test_native_wasm_try_hook));
        olang_rt_register_wasm_eh_throw_trampoline(Some(test_native_wasm_throw_hook));
        ensure(
            active_wasm_eh_mode() == WasmEhMode::NativeWasmTag,
            "NativeWasmTag active",
        )?;
        let nat_ok = wasm_eh_try_call(&raw mut ctx, wasm_try_body_normal, 12, None);
        let nat_exn = wasm_eh_try_call(&raw mut ctx, wasm_try_body_normal, 128, None);
        wasm_eh_begin_unwind(&raw const ctx, 0xABCD_EF01, None);
        ensure(
            nat_ok == ArchCatchOutcome::Returned(24)
                && nat_exn == ArchCatchOutcome::Raised(128 ^ 0xBEEF)
                && THROW_HOOK_LAST_PAYLOAD.load(std::sync::atomic::Ordering::SeqCst) == 0xABCD_EF01,
            "NativeWasmTag try_hook and throw_hook outcomes",
        )?;
    }

    olang_rt_register_wasm_eh_trampoline(None);
    olang_rt_register_wasm_eh_throw_trampoline(None);
    olang_rt_register_wasm_eh_asyncify_vtable(None);
    SimulatedAsyncifyBackend::reset();
    Ok(())
}

/// Dummy `FiberEntryFn` aborting if ever invoked directly outside simulated schedulers.
///
/// # Arguments
/// * `_arg` - Unused fiber argument.
extern "C" fn dummy_wasm_fiber_entry(_arg: usize) -> ! {
    std::process::abort()
}

/// Exercises `AsyncifyHeader`, `AsyncifyState`, `AsyncifyStackPartition`, `SimulatedAsyncifyBackend`,
/// and every state-machine branch of `AsyncifyFiberScheduler`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if any Asyncify fiber scheduler transition or error guard fails.
fn verify_asyncify_fiber_scheduler_all_branches() -> OlangResult<()> {
    SimulatedAsyncifyBackend::reset();
    let hdr_def = AsyncifyHeader::default();
    let st_def = AsyncifyState::default();
    let mut h_set = HashSet::new();
    let _ = h_set.insert(clone_via_bound(&hdr_def));
    let mut s_set = HashSet::new();
    let _ = s_set.insert(clone_via_bound(&st_def));
    let sim_be = clone_via_bound(&default_via_bound::<SimulatedAsyncifyBackend>());
    ensure(
        st_def == AsyncifyState::Normal
            && AsyncifyState::from_raw(0) == AsyncifyState::Normal
            && AsyncifyState::from_raw(1) == AsyncifyState::Unwinding
            && AsyncifyState::from_raw(2) == AsyncifyState::Rewinding
            && AsyncifyState::from_raw(99) == AsyncifyState::Normal
            && AsyncifyState::Normal.to_raw() == 0
            && AsyncifyState::Unwinding.to_raw() == 1
            && AsyncifyState::Rewinding.to_raw() == 2
            && sim_be == SimulatedAsyncifyBackend
            && h_set.len() == 1
            && s_set.len() == 1
            && AsyncifyStackPartition::carve(0, MIN_FIBER_STACK_BYTES).is_err(),
        "AsyncifyState, AsyncifyHeader, and carve error bounds",
    )?;

    let vt = SimulatedAsyncifyBackend::vtable();
    // SAFETY: Exercising null and non-null `AsyncifyHeader` pointers on `SimulatedAsyncifyBackend`.
    unsafe {
        (vt.start_unwind)(ptr::null_mut());
        (vt.stop_unwind)();
        (vt.start_rewind)(ptr::null_mut());
        (vt.stop_rewind)();
    }

    let mem = SimulatedMemoryPort::new();
    let arena = mem.allocate_arena(65_536, 16)?;
    let part = AsyncifyStackPartition::carve(arena.raw_base().expose_provenance(), 65_536)?;
    let mut p_set = HashSet::new();
    let _ = p_set.insert(clone_via_bound(&part));
    ensure(
        p_set.len() == 1
            && !format!("{hdr_def:?} {st_def:?} {part:?} {vt:?} {sim_be:?}").is_empty(),
        "AsyncifyStackPartition traits",
    )?;

    let uninit_sched = AsyncifyFiberScheduler::new();
    let r0 = uninit_sched.create_root_context()?;
    let c0 =
        uninit_sched.init_stack_context(arena.raw_base(), 65_536, dummy_wasm_fiber_entry, 7)?;
    // SAFETY: Testing missing-vtable error branches on `uninit_sched`.
    unsafe {
        ensure(
            uninit_sched.switch_stacks(r0, r0).is_err()
                && uninit_sched.switch_stacks(r0, c0).is_err()
                && uninit_sched.prepare_return_to_context(r0).is_err()
                && uninit_sched.poll_trampoline_step().is_err(),
            "AsyncifyFiberScheduler unconfigured vtable guards",
        )?;
    }
    uninit_sched.set_vtable(Some(vt));
    exercise_asyncify_scheduler_transitions(&mem, arena, vt)
}

/// Drives full `Normal -> Unwinding -> StartChild -> RewindSuspended -> Rewinding` and error transitions
/// on [`AsyncifyFiberScheduler`].
///
/// # Arguments
/// * `mem` - Backing [`SimulatedMemoryPort`].
/// * `arena` - `64 KiB` 16-byte-aligned fiber stack arena.
/// * `vt` - Simulated [`olang_rt::arch::wasm_fiber::AsyncifyVtable`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on failure.
fn exercise_asyncify_scheduler_transitions(
    mem: &SimulatedMemoryPort,
    arena: ArenaRegion,
    vt: olang_rt::arch::wasm_fiber::AsyncifyVtable,
) -> OlangResult<()> {
    SimulatedAsyncifyBackend::reset();
    let sched = AsyncifyFiberScheduler::with_vtable(vt);
    let root = sched.create_root_context()?;
    ensure(
        sched
            .init_stack_context(ptr::null_mut(), 64, dummy_wasm_fiber_entry, 0)
            .is_err()
            && sched.partition_of(root).is_none()
            && sched.saved_sp(root).is_none()
            && sched.update_saved_sp(StackContextId(999), 16).is_err()
            && matches!(
                sched.poll_trampoline_step()?,
                AsyncifyTrampolineAction::Idle
            ),
        "AsyncifyFiberScheduler initial queries & Idle trampoline",
    )?;
    let child = sched.init_stack_context(arena.raw_base(), 65_536, dummy_wasm_fiber_entry, 55)?;
    let ghost = sched.init_stack_context(arena.raw_base(), 65_536, dummy_wasm_fiber_entry, 66)?;
    sched.update_saved_sp(child, 0x8000)?;
    ensure(
        sched.partition_of(child).is_some()
            && sched.saved_sp(child) == Some(0x8000)
            && !format!("{sched:?}").is_empty(),
        "child partition & saved_sp",
    )?;

    // SAFETY: Exercising full Asyncify unwind/trampoline/rewind cycle and all error branches.
    unsafe {
        ensure(
            sched.switch_stacks(root, StackContextId(999)).is_err()
                && sched.switch_stacks(StackContextId(999), child).is_err()
                && sched
                    .prepare_return_to_context(StackContextId(999))
                    .is_err(),
            "unknown source/target guards",
        )?;
        sched.switch_stacks(root, child)?;
        ensure(
            sched.switch_stacks(child, root).is_err(),
            "switch_stacks while already Unwinding rejected",
        )?;
        let step1 = sched.poll_trampoline_step()?;
        ensure(
            matches!(step1, AsyncifyTrampolineAction::StartChild { arg: 55, .. })
                && !format!("{step1:?}").is_empty(),
            "first trampoline poll starts unstarted child",
        )?;

        // Suspend child back to root (exercises `ensure_header_addr` cached non-zero path on root & child!):
        let ret_hdr = sched.prepare_return_to_context(root)?;
        let (active_hdr, transitions) = SimulatedAsyncifyBackend::snapshot_metrics();
        ensure(
            ret_hdr == active_hdr && transitions >= 2,
            "prepare_return_to_context unwinds",
        )?;
        let step2 = sched.poll_trampoline_step()?;
        ensure(
            matches!(step2, AsyncifyTrampolineAction::RewindSuspended { ctx, .. } if ctx == root)
                && SimulatedAsyncifyBackend::current_state() == AsyncifyState::Rewinding,
            "second trampoline poll starts rewinding suspended root",
        )?;
        sched.switch_stacks(root, child)?;
        ensure(
            SimulatedAsyncifyBackend::current_state() == AsyncifyState::Normal,
            "switch_stacks in Rewinding stops rewind",
        )?;

        // Destroyed-target error during `poll_trampoline_step` and destroyed-source error during `Rewinding`:
        sched.switch_stacks(root, ghost)?;
        sched.destroy_context(ghost)?;
        ensure(
            sched.destroy_context(ghost).is_err() && sched.poll_trampoline_step().is_err(),
            "destroyed pending target & double destroy rejected",
        )?;
        SimulatedAsyncifyBackend::set_state(AsyncifyState::Rewinding);
        ensure(
            sched.switch_stacks(StackContextId(888), root).is_err(),
            "rewinding unknown source context rejected",
        )?;
        SimulatedAsyncifyBackend::reset();
        sched.destroy_context(child)?;
        sched.destroy_context(root)?;
        mem.release_arena(arena)
    }
}

/// Exercises `WasmFxContRef`, `WasmFxResumeOutcome`, and direct `SimulatedWasmFxBackend` operations.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if any `WasmFX` typed-continuation primitive check fails.
fn verify_wasmfx_port_primitives() -> OlangResult<()> {
    let r_def = WasmFxContRef::default();
    let r_two = WasmFxContRef(2);
    let out_ret = WasmFxResumeOutcome::Returned(42);
    let out_sus = WasmFxResumeOutcome::Suspended {
        tag_id: 7,
        payload: 99,
        next_cont: r_two,
    };
    let mut fx_set = HashSet::new();
    let _ = fx_set.insert(clone_via_bound(&r_def));
    let _ = fx_set.insert(r_two);
    let mut outcomes_seen = HashSet::new();
    let _ = outcomes_seen.insert(clone_via_bound(&out_ret));
    let _ = outcomes_seen.insert(out_sus);
    ensure(
        r_def < r_two
            && fx_set.len() == 2
            && outcomes_seen.len() == 2
            && !format!("{r_def:?} {out_ret:?} {out_sus:?}").is_empty(),
        "WasmFxContRef & WasmFxResumeOutcome traits",
    )?;

    let sim_fx = SimulatedWasmFxBackend::new();
    ensure(
        sim_fx.cont_suspend(7, 123).is_err(),
        "unhandled cont_suspend",
    )?;
    sim_fx.set_suspend_reply(Some(888));
    ensure(
        sim_fx.cont_suspend(7, 123)? == 888
            && sim_fx.cont_resume(WasmFxContRef(999), 7).is_err()
            && sim_fx.cont_drop(WasmFxContRef(999)).is_err(),
        "SimulatedWasmFxBackend suspend reply & unknown cont errors",
    )?;
    let c_direct = sim_fx.cont_new(dummy_wasm_fiber_entry, 10)?;
    let _ = sim_fx.cont_resume(c_direct, 7)?;
    ensure(
        sim_fx.cont_resume(c_direct, 7).is_err(),
        "already consumed cont_resume",
    )
}

/// Exercises `WasmFxContRef`, `WasmFxResumeOutcome`, `SimulatedWasmFxBackend`, and `WasmFxFiberScheduler`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if any `WasmFX` typed-continuation port or scheduler check fails.
fn verify_wasmfx_continuation_scheduler_all_branches() -> OlangResult<()> {
    verify_wasmfx_port_primitives()?;

    let mem = SimulatedMemoryPort::new();
    let arena = mem.allocate_arena(65_536, 16)?;
    let sched = WasmFxFiberScheduler::new(SimulatedWasmFxBackend::new(), 7);
    let root = sched.create_root_context()?;
    sched.port().script_fail_next_new();
    ensure(
        sched
            .init_stack_context(ptr::null_mut(), 64, dummy_wasm_fiber_entry, 0)
            .is_err()
            && sched
                .init_stack_context(arena.raw_base(), 65_536, dummy_wasm_fiber_entry, 1)
                .is_err()
            && sched.saved_sp(root).is_none()
            && sched.last_outcome().is_none()
            && !format!("{sched:?}").is_empty(),
        "WasmFxFiberScheduler init_stack_context guards",
    )?;

    let child = sched.init_stack_context(arena.raw_base(), 65_536, dummy_wasm_fiber_entry, 77)?;
    let bad_tag_child =
        sched.init_stack_context(arena.raw_base(), 65_536, dummy_wasm_fiber_entry, 11)?;
    let drop_err_child =
        sched.init_stack_context(arena.raw_base(), 65_536, dummy_wasm_fiber_entry, 22)?;
    ensure(sched.saved_sp(child).is_some(), "WasmFx child saved_sp")?;

    // SAFETY: Exercising WasmFX `switch_stacks` (suspend, resume return, root switch, tag mismatch) & `destroy_context`.
    unsafe {
        ensure(
            sched.switch_stacks(root, root).is_err()
                && sched.switch_stacks(StackContextId(999), child).is_err()
                && sched.switch_stacks(root, StackContextId(999)).is_err(),
            "WasmFx switch_stacks validation guards",
        )?;
        sched.port().script_next_suspend(7, 0xFACE);
        sched.switch_stacks(root, child)?;
        ensure(
            matches!(
                sched.last_outcome(),
                Some(WasmFxResumeOutcome::Suspended {
                    payload: 0xFACE,
                    ..
                })
            ),
            "WasmFx switch_stacks suspended outcome",
        )?;
        sched.switch_stacks(child, root)?;
        sched.switch_stacks(root, child)?;
        ensure(
            sched.last_outcome() == Some(WasmFxResumeOutcome::Returned(77)),
            "WasmFx switch_stacks resumed return outcome",
        )?;

        sched.port().script_next_suspend(99, 0);
        ensure(
            sched.switch_stacks(root, bad_tag_child).is_err(),
            "WasmFx unhandled tag mismatch error",
        )?;
        // Drop `drop_err_child`'s underlying continuation ref early (`WasmFxContRef(3)`) so `destroy_context` hits `cont_drop` `Err`!
        let _ = sched.port().cont_drop(WasmFxContRef(3));
        ensure(
            sched.destroy_context(StackContextId(999)).is_err()
                && sched.destroy_context(drop_err_child).is_err(),
            "WasmFx destroy_context unknown & cont_drop error branches",
        )?;
        let fresh_child =
            sched.init_stack_context(arena.raw_base(), 65_536, dummy_wasm_fiber_entry, 33)?;
        sched.destroy_context(fresh_child)?;
        sched.destroy_context(bad_tag_child)?;
        sched.destroy_context(child)?;
        sched.destroy_context(root)?;
        mem.release_arena(arena)
    }
}

/// Entrypoint raising an uncaught `Failure("wasm_boom")` inside `olang_rt_run_main` to test `"olang_host"` `stderr`.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
///
/// # Returns
/// Never returns normally (`raises` OCaml exception).
///
/// # Safety
/// Any raw pointer parameters must satisfy the runtime C-ABI callback contract when non-null.
unsafe extern "C" fn failing_wasm_main(_ds: *mut CamlDomainState) -> i64 {
    let _ = call_prim("caml_ml_open_descriptor_out", &[ti(1)]);
    // SAFETY: Raising built-in `Failure` via `caml_failwith`.
    unsafe { olang_rt::ffi::caml_failwith(c"wasm_boom".as_ptr()) }
}

/// Dummy thread body for testing `HostSyncPort::spawn_thread` rejection under `SingleThreadedWasm`.
///
/// # Arguments
/// * `arg` - Input word.
///
/// # Returns
/// `arg` as `u64`.
fn unreachable_thread_body(arg: usize) -> u64 {
    u64::try_from(arg).unwrap_or(0)
}

/// Exercises `DomainThreadingSupport::SingleThreadedWasm`, `WasmHostIoPort` / `SimulatedWasmHostIo`,
/// WASI `Sys.argv` population, and all 5 `olang_wasm_*` linear-memory JS/Host string exports.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if any freestanding host bridge, single-threaded `Domain`, or Wasm ABI check fails.
fn verify_freestanding_host_bridge_threading_and_wasm_exports() -> OlangResult<()> {
    let default_cap = DomainThreadingSupport::target_default();
    let single_wasm_cap = DomainThreadingSupport::SingleThreadedWasm;
    let mut cap_set = HashSet::new();
    let _ = cap_set.insert(clone_via_bound(&default_cap));
    let _ = cap_set.insert(single_wasm_cap);
    set_domain_threading_override(Some(single_wasm_cap));
    let sync = HostSyncPort::new();
    let th_err = sync.spawn_thread(ThreadTask {
        entry: unreachable_thread_body,
        arg: 1,
    });
    let rec_cnt = call_prim("caml_recommended_domain_count", &[]);
    let sp_prim_exn = catch_caml_exception(|| {
        let _ = call_prim("caml_domain_spawn", &[ti(0), ti(0)]);
        RuntimeValue::UNIT
    });
    let sp_op_exn = catch_caml_exception(|| {
        // SAFETY: Invoking `olang_rt_domain_spawn` inside `catch_caml_exception` under `SingleThreadedWasm`.
        let _ = unsafe { olang_rt_domain_spawn(ti(0)) };
        RuntimeValue::UNIT
    });
    let cur_mode = active_domain_threading_support();
    set_domain_threading_override(None);
    ensure(
        cur_mode == single_wasm_cap
            && active_domain_threading_support() == default_cap
            && cap_set.len() == 2
            && th_err.is_err()
            && SINGLE_THREADED_WASM_SPAWN_ERR.contains("wasm32-wasip1-threads")
            && rec_cnt == ti(1)
            && matches!(sp_prim_exn, ArchCatchOutcome::Raised(_))
            && matches!(sp_op_exn, ArchCatchOutcome::Raised(_)),
        "SingleThreadedWasm Domain.spawn Sys_error & recommended_domain_count == 1",
    )?;

    exercise_wasm_host_io_bridge()?;
    exercise_wasi_argv_and_wasm_string_abi()
}

/// Exercises `WasmHostIoPort` and `SimulatedWasmHostIo` across partial writes, errors, stdout/stderr flushes,
/// uncaught exception reporting, clock queries, and `Random.self_init` entropy.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on failure.
fn exercise_wasm_host_io_bridge() -> OlangResult<()> {
    SimulatedWasmHostIo::reset(2_500_000_000, 0x1234_5678_9ABC_DEF0);
    let st_dbg = format!("{:?}", SimulatedWasmHostIoState::default());
    let sim_io = clone_via_bound(&default_via_bound::<SimulatedWasmHostIo>());
    let port = WasmHostIoPort::new(SimulatedWasmHostIo::vtable());
    let port_copy = clone_via_bound(&port);
    let _vt = port_copy.vtable();
    ensure(
        sim_io == SimulatedWasmHostIo
            && !st_dbg.is_empty()
            && !format!("{port:?}").is_empty()
            && port.write_stream(1, b"")? == 0,
        "WasmHostIoPort traits & empty write",
    )?;
    SimulatedWasmHostIo::inject_next_write_rc(2);
    ensure(port.write_stream(1, b"hello")? == 5, "partial write loop")?;
    SimulatedWasmHostIo::inject_next_write_rc(0);
    ensure(port.write_stream(1, b"x").is_err(), "0-byte write error")?;
    SimulatedWasmHostIo::inject_next_write_rc(-5);
    ensure(
        port.write_stream(2, b"x").is_err(),
        "negative errno write error",
    )?;
    SimulatedWasmHostIo::inject_next_write_rc(2);
    ensure(
        port.write_stream(2, b"err!")? == 4,
        "partial stderr write loop",
    )?;
    let (out0, err0) = SimulatedWasmHostIo::take_outputs();
    ensure(
        out0 == b"hello" && err0 == b"err!",
        "direct write_stream outputs",
    )?;

    set_wasm_host_io_override(Some(SimulatedWasmHostIo::vtable()));
    let out_ch = call_prim("caml_ml_open_descriptor_out", &[ti(1)]);
    let err_ch = call_prim("caml_ml_open_descriptor_out", &[ti(2)]);
    let _ = call_prim("caml_ml_set_binary_mode", &[out_ch, ti(1)]);
    let _ = call_prim("caml_ml_set_binary_mode", &[err_ch, ti(1)]);
    let msg_out = mk_str("out_line\n");
    let msg_err = mk_str("err_line\n");
    let _ = call_prim("caml_ml_output", &[out_ch, msg_out, ti(0), ti(9)]);
    let _ = call_prim("caml_ml_flush", &[out_ch]);
    let _ = call_prim("caml_ml_output", &[err_ch, msg_err, ti(0), ti(9)]);
    let _ = call_prim("caml_ml_flush", &[err_ch]);
    let t_sys = from_c_val(call_prim("caml_sys_time", &[ti(1)]));
    let t_unix = from_c_val(call_prim("caml_unix_gettimeofday", &[ti(1)]));
    let seed_arr = from_c_val(call_prim("caml_sys_random_seed", &[ti(1)]));
    // SAFETY: Running `failing_wasm_main` routes uncaught exception diagnostic to `WasmHostIoPort` `fd 2`.
    let rc_main = unsafe { olang_rt_run_main(Some(failing_wasm_main)) };
    let active_opt = active_wasm_host_io_port();
    set_wasm_host_io_override(None);
    let (out1, err1) = SimulatedWasmHostIo::take_outputs();
    // SAFETY: Reading boxed `Double_tag` results from `caml_sys_time` and `caml_unix_gettimeofday`.
    let (secs1, secs2) = unsafe { (t_sys.read_double()?, t_unix.read_double()?) };
    ensure(
        active_opt.is_some()
            && active_wasm_host_io_port().is_none()
            && rc_main == 2
            && out1 == b"out_line\n"
            && String::from_utf8_lossy(&err1).contains("err_line\n")
            && String::from_utf8_lossy(&err1).contains("wasm_boom")
            && (secs1 - 2.5).abs() < 1.0e-6
            && (secs2 - 2.5).abs() < 1.0e-6
            && seed_arr.is_block(),
        "freestanding olang_host stdout, stderr, uncaught exn, clock, and random_seed",
    )
}

/// Exercises `populate_argv_from_vec`, `olang_rt_wasi_populate_argv`, and all 5 `olang_wasm_*` exports.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on failure.
fn exercise_wasi_argv_and_wasm_string_abi() -> OlangResult<()> {
    populate_argv_from_vec(Vec::new());
    let argv_default = from_c_val(call_prim("caml_sys_argv", &[ti(1)]));
    populate_argv_from_vec(vec![String::from("wasi_mod.wasm"), String::from("--ok")]);
    let argv_custom = from_c_val(call_prim("caml_sys_argv", &[ti(1)]));
    olang_rt_wasi_populate_argv();
    let argv_env = from_c_val(call_prim("caml_sys_argv", &[ti(1)]));

    ensure(
        encode_wasm32_ptr_for_host(ptr::null()) == 0
            && decode_wasm32_ptr_for_host(0).is_null()
            && decode_wasm32_ptr_for_host(0xDEAD_BEEF).is_null()
            && olang_wasm_alloc(0) == 0,
        "wasm32 pointer aperture null & zero-length guards",
    )?;
    let buf_h = olang_wasm_alloc(16);
    let host_ptr = decode_wasm32_ptr_for_host(buf_h);
    ensure(
        buf_h != 0 && !host_ptr.is_null(),
        "olang_wasm_alloc non-zero",
    )?;
    // SAFETY: Writing 5 bytes into the 16-byte `olang_wasm_alloc` buffer and marshaling to/from OCaml `String_tag`.
    unsafe {
        ptr::copy_nonoverlapping(b"olang".as_ptr(), host_ptr, 5);
        let empty_a = olang_wasm_alloc_ocaml_string(0, 0);
        let empty_b = olang_wasm_alloc_ocaml_string(0xDEAD_BEEF, 4);
        let s_val = olang_wasm_alloc_ocaml_string(buf_h, 5);
        let s_len = olang_wasm_ocaml_string_len(s_val);
        let s_ptr1 = olang_wasm_ocaml_string_ptr(s_val);
        let s_ptr2 = olang_wasm_ocaml_string_ptr(s_val);
        let decoded_s = decode_wasm32_ptr_for_host(s_ptr1);
        let slice = core::slice::from_raw_parts(decoded_s.cast_const(), 5);
        ensure(
            argv_default.is_block()
                && argv_custom.read_header()?.wosize_words == 2
                && argv_env.is_block()
                && olang_wasm_ocaml_string_len(empty_a) == 0
                && olang_wasm_ocaml_string_len(empty_b) == 0
                && olang_wasm_ocaml_string_len(ti(0)) == 0
                && olang_wasm_ocaml_string_ptr(ti(0)) == 0
                && s_len == 5
                && s_ptr1 != 0
                && s_ptr1 == s_ptr2
                && slice == b"olang",
            "olang_wasm_* zero-copy string/bytes ABI & WASI argv",
        )?;
        olang_wasm_free(0, 16);
        olang_wasm_free(buf_h, 0);
        olang_wasm_free(0xDEAD_BEEF, 16);
        olang_wasm_free(buf_h, 16);
    }
    Ok(())
}

/// Simulated `__olang_wasm_get_sp` hook reading `MOCK_WASM_SP`.
///
/// # Returns
/// Current simulated shadow stack pointer.
///
/// # Safety
/// Safe atomic load for host unit testing.
unsafe extern "C" fn mock_get_wasm_sp() -> usize {
    MOCK_WASM_SP.load(std::sync::atomic::Ordering::Relaxed)
}

/// Simulated `__olang_wasm_set_sp` hook updating `MOCK_WASM_SP`.
///
/// # Arguments
/// * `new_sp` - Target shadow stack pointer.
///
/// # Safety
/// Safe atomic store for host unit testing.
unsafe extern "C" fn mock_set_wasm_sp(new_sp: usize) {
    MOCK_WASM_SP.store(new_sp, std::sync::atomic::Ordering::Relaxed);
}

/// Atomic cell backing [`mock_get_wasm_sp`] and [`mock_set_wasm_sp`].
static MOCK_WASM_SP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0x4000);

/// Exercises `olang_rt_register_wasm_sp_hooks` and `olang_rt_enable_wasm_multicore_threads`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if any hook or threading-flag branch check fails.
fn verify_wasm_sp_hooks_and_multicore_flag() -> OlangResult<()> {
    olang_rt_register_wasm_sp_hooks(None, None);
    let unset_sp = wasm_get_shadow_sp();
    // SAFETY: Exercising unregistered and zero-value `wasm_set_shadow_sp` branches.
    unsafe {
        wasm_set_shadow_sp(0);
        wasm_set_shadow_sp(0x9000);
    }
    MOCK_WASM_SP.store(0x4000, std::sync::atomic::Ordering::Relaxed);
    olang_rt_register_wasm_sp_hooks(Some(mock_get_wasm_sp), Some(mock_set_wasm_sp));
    let before = wasm_get_shadow_sp();
    // SAFETY: Exercising registered `wasm_set_shadow_sp` with `0` (ignored) and non-zero.
    unsafe {
        wasm_set_shadow_sp(0);
        let unchanged = wasm_get_shadow_sp();
        wasm_set_shadow_sp(0x8800);
        let updated = wasm_get_shadow_sp();
        ensure(
            unset_sp == 0 && before == 0x4000 && unchanged == 0x4000 && updated == 0x8800,
            "wasm_get_shadow_sp & wasm_set_shadow_sp all branches",
        )?;
    }
    olang_rt_register_wasm_sp_hooks(None, None);

    set_domain_threading_override(None);
    olang_rt_enable_wasm_multicore_threads();
    let enabled_mode = active_domain_threading_support();
    set_wasm_multicore_threads_enabled(WasmMulticoreThreadsPolicy::ResetToTargetDefault);
    let reset_mode = active_domain_threading_support();
    set_wasm_multicore_threads_enabled(WasmMulticoreThreadsPolicy::ForceEnabled);
    let forced_mode = active_domain_threading_support();
    set_wasm_multicore_threads_enabled(WasmMulticoreThreadsPolicy::ResetToTargetDefault);
    ensure(
        enabled_mode == DomainThreadingSupport::MulticoreThreads
            && forced_mode == DomainThreadingSupport::MulticoreThreads
            && reset_mode == DomainThreadingSupport::target_default(),
        "olang_rt_enable_wasm_multicore_threads & reset branches",
    )
}

/// Executes all `wasm_eh_schedulers_and_host_bridge` test stages sequentially on the active test thread.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if any sub-test fails.
pub(super) fn run_wasm_eh_schedulers_and_host_bridge_suite() -> OlangResult<()> {
    verify_wasm_eh_trampolines_and_asyncify_unwind()?;
    verify_asyncify_fiber_scheduler_all_branches()?;
    verify_wasmfx_port_primitives()?;
    verify_wasmfx_continuation_scheduler_all_branches()?;
    verify_freestanding_host_bridge_threading_and_wasm_exports()?;
    verify_wasm_sp_hooks_and_multicore_flag()
}
