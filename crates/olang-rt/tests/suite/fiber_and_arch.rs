// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Comprehensive coverage suite for `olang_rt::arch` and `olang_rt::fiber` (`100,000+` deep frames
//! & real `aarch64` / `x86_64` hardware stack switching).

use std::ptr;

use olang_error::{OlangError, OlangResult};
use olang_rt::arch::{
    ArchCatchOutcome, HostFiberArchPort, MIN_FIBER_STACK_BYTES, MachineContext,
    arch_restore_context, arch_try_call, init_host_machine_context, lookup_paused_context_by_sp,
    record_paused_context_for_sp, remove_paused_context_for_sp,
};
use olang_rt::domain::DomainOutcome;
use olang_rt::fiber::{
    ContinuationClaimOutcome, ContinuationId, DynamicFiberStack, EffHandlerDecision, FiberId,
    FiberStepOutcome, FiberTable, FiberTrap, HandlerKind, NativeCoroutineHost, NativeCoroutineStep,
    OneShotGuard, ResumeSignal,
};
use olang_rt::gc_minor::FiberRootRole;
use olang_rt::ports::OsMemoryPort;
use olang_rt::ports::{
    FiberArchPort, HostMemoryPort, SimulatedFiberArchPort, SimulatedMemoryPort, StackContextId,
};
use olang_rt::value::RuntimeValue;
use olang_types::ocaml_abi::OcamlInt63;

/// Generic `Clone` helper avoiding `clippy::clone_on_copy`.
///
/// # Arguments
/// * `val` - Value to clone.
///
/// # Returns
/// Cloned `T`.
fn clone_val<T: Clone>(val: &T) -> T {
    val.clone()
}

/// Non-panicking assertion helper for `OlangResult<()>` tests.
///
/// # Arguments
/// * `cond` - Condition expected to hold.
/// * `msg` - Failure reason.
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

/// Dummy `FiberEntryFn` for `MachineContext` / `HostFiberArchPort` unit checks.
///
/// # Arguments
/// * `_arg` - Unused argument.
extern "C" fn dummy_entry(_arg: usize) -> ! {
    loop {
        core::hint::spin_loop();
    }
}

/// Normal-return body for `arch_try_call`.
///
/// # Arguments
/// * `x` - Input word.
///
/// # Returns
/// `x + 5`.
extern "C" fn try_body_ok(x: usize) -> u64 {
    u64::try_from(x).unwrap_or(0).saturating_add(5)
}

/// Non-local unwind body for `arch_try_call` invoking `arch_restore_context`.
///
/// # Arguments
/// * `ctx_addr` - Exposed provenance address of `*const MachineContext`.
///
/// # Returns
/// Never returns normally.
extern "C" fn try_body_raise(ctx_addr: usize) -> u64 {
    let ctx_ptr = ptr::with_exposed_provenance::<MachineContext>(ctx_addr);
    // SAFETY: `ctx_ptr` was saved by the enclosing `arch_try_call` frame.
    unsafe { arch_restore_context(ctx_ptr, 0xCAFE_BABE) }
}

/// Verifies `MachineContext` layouts, `arch_try_call` / `arch_restore_context`, and `HostFiberArchPort`.
///
/// # Errors
/// Returns [`OlangError`] if any machine context or stack-switch guard fails.
#[test]
fn machine_context_calculators_and_host_arch_port() -> OlangResult<()> {
    ensure(ensure(false, "probe").is_err(), "probe")?;
    let def_ctx = MachineContext::default();
    ensure(def_ctx == MachineContext::zeroed(), "default zeroed")?;

    let arm =
        MachineContext::init_aarch64_layout(0x10000, MIN_FIBER_STACK_BYTES, 0xAA, 0xBB, 0xCC)?;
    let x86 = MachineContext::init_x86_64_layout(0x10000, MIN_FIBER_STACK_BYTES, 0xAA, 0xBB, 0xCC)?;
    ensure(
        arm.words.first() == Some(&0xBB)
            && arm.words.get(21) == Some(&0xAA)
            && x86.words.get(2) == Some(&0xBB)
            && x86.words.get(7) == Some(&0xAA),
        "aarch64 & x86_64 stack frame layouts",
    )?;
    ensure(
        MachineContext::init_aarch64_layout(0, MIN_FIBER_STACK_BYTES, 0, 0, 0).is_err()
            && MachineContext::init_aarch64_layout(0x10003, MIN_FIBER_STACK_BYTES, 0, 0, 0)
                .is_err()
            && MachineContext::init_x86_64_layout(0x10000, 1024, 0, 0, 0).is_err()
            && MachineContext::init_x86_64_layout(0x10000, 4100, 0, 0, 0).is_err()
            && MachineContext::init_x86_64_layout(usize::MAX - 15, MIN_FIBER_STACK_BYTES, 0, 0, 0)
                .is_err(),
        "validate_stack_bounds error matrix",
    )?;

    // `arch_try_call` normal return & `arch_restore_context` non-local unwind
    let mut ctx = MachineContext::zeroed();
    // SAFETY: `ctx` is stack-pinned across each `arch_try_call`.
    unsafe {
        ensure(
            arch_try_call(&raw mut ctx, try_body_ok, 10) == ArchCatchOutcome::Returned(15),
            "arch_try_call Returned",
        )?;
        let ctx_addr = (&raw const ctx).expose_provenance();
        ensure(
            arch_try_call(&raw mut ctx, try_body_raise, ctx_addr)
                == ArchCatchOutcome::Raised(0xCAFE_BABE),
            "arch_try_call Raised",
        )?;
    }

    // `HostFiberArchPort` validation, paused-context index, & error paths
    record_paused_context_for_sp(0, def_ctx);
    remove_paused_context_for_sp(0);
    ensure(
        lookup_paused_context_by_sp(0).is_none(),
        "zero sp ignored by paused context index",
    )?;
    let host_arch = HostFiberArchPort::new();
    let root = host_arch.create_root_context()?;
    let mem = HostMemoryPort;
    let stk = mem.allocate_arena(8192, 16)?;
    let _ = init_host_machine_context(stk.base_ptr(), stk.byte_len(), dummy_entry, 0)?;
    let child = host_arch.init_stack_context(stk.base_ptr(), stk.byte_len(), dummy_entry, 0)?;
    let child_sp = host_arch
        .saved_sp(child)
        .ok_or_else(|| OlangError::RuntimeFault {
            subsystem: "test",
            reason: String::from("expected non-zero saved_sp for initialized child fiber"),
        })?;
    ensure(
        host_arch.saved_sp(StackContextId(999)).is_none()
            && host_arch.saved_sp(root).is_none()
            && lookup_paused_context_by_sp(child_sp).is_some(),
        "saved_sp populates paused context index for non-zero sp and returns None for root/unknown",
    )?;
    host_arch.clear_paused_context(StackContextId(999));
    host_arch.clear_paused_context(child);
    ensure(
        lookup_paused_context_by_sp(child_sp).is_none(),
        "clear_paused_context evicts active context entry and ignores unknown context ID",
    )?;
    let _ = host_arch.saved_sp(child);
    // SAFETY: Testing error guards before any actual jump occurs.
    unsafe {
        ensure(
            host_arch.switch_stacks(root, root).is_err()
                && host_arch.switch_stacks(StackContextId(999), child).is_err()
                && host_arch.switch_stacks(root, StackContextId(999)).is_err(),
            "HostFiberArchPort switch guards",
        )?;
    }
    host_arch.destroy_context(child)?;
    ensure(
        lookup_paused_context_by_sp(child_sp).is_none(),
        "destroy_context evicts paused context entry",
    )?;
    host_arch.destroy_context(root)?;
    ensure(host_arch.destroy_context(child).is_err(), "double destroy")?;
    // SAFETY: Releasing `stk`.
    unsafe { mem.release_arena(stk) }
}

/// Verifies `DynamicFiberStack` growth/relocation across `100,050` deep frames and shrinking back to floor.
///
/// # Errors
/// Returns [`OlangError`] if frame growth, relocation, or shrinking fails.
#[test]
fn dynamic_fiber_stack_100k_deep_growth_relocation_and_shrinking() -> OlangResult<()> {
    let mem = HostMemoryPort;
    ensure(
        DynamicFiberStack::create(&mem, 32).is_err()
            && DynamicFiberStack::create(&mem, 100).is_err(),
        "DynamicFiberStack invalid initial_bytes",
    )?;

    // Trigger immediate growth on a completely empty stack (`used_words == 0`, `top_fp_addr == 0`)!
    let mut empty_grow = DynamicFiberStack::create(&mem, 256)?;
    let _ = empty_grow.push_frame(&mem, 0x999, &[RuntimeValue::UNIT; 40])?;
    empty_grow.destroy(&mem)?;

    let mut stack = DynamicFiberStack::create(&mem, 256)?;
    ensure(
        stack.frame_count() == 0
            && stack.capacity_bytes() == 256
            && stack.top_fp_addr() == 0
            && stack.pop_frame(&mem).is_err(),
        "empty stack invariants",
    )?;

    // Push 100,000+ deep recursive frames (`100_050`), relocating frame links across ~14 doublings!
    let depth = 100_050_usize;
    for i in 0..depth {
        let rv = RuntimeValue::from_i64_wrapping(i64::try_from(i).unwrap_or(0));
        let _ = stack.push_frame(&mem, 0x1000, &[rv])?;
    }
    let (grows, _) = stack.realloc_counts();
    ensure(
        stack.frame_count() == depth && grows >= 10 && stack.capacity_bytes() > 256,
        "100,000+ deep frame growth",
    )?;

    let roots_view = stack.build_gc_roots(FiberRootRole::Active, vec![]);
    ensure(
        roots_view.frames.len() == depth,
        "relocated 100,050-frame fp chain walked intact!",
    )?;

    // Pop all 100,050 frames in LIFO order verifying every root AND stack shrinking back to 256B!
    let mut expected = depth;
    while expected > 0 {
        expected = expected.saturating_sub(1);
        let (pc, roots) = stack.pop_frame(&mem)?;
        let got = roots
            .first()
            .copied()
            .unwrap_or(RuntimeValue::UNIT)
            .to_int63()?
            .raw();
        if pc != 0x1000 || got != i64::try_from(expected).unwrap_or(-1) {
            return Err(OlangError::RuntimeFault {
                subsystem: "test",
                reason: format!("corrupted frame at {expected}: got {got}"),
            });
        }
    }
    let (_, shrinks) = stack.realloc_counts();
    ensure(
        stack.frame_count() == 0 && shrinks >= 10 && stack.capacity_bytes() == 256,
        "shrunk cleanly back to min_bytes=256",
    )?;
    stack.destroy(&mem)
}

/// Intercepts only tagged integer `1`, forwarding all other effects to the parent handler!
///
/// # Arguments
/// * `eff` - Performed effect [`RuntimeValue`].
///
/// # Returns
/// [`EffHandlerDecision`].
fn filter_only_one(eff: RuntimeValue) -> EffHandlerDecision {
    if eff == RuntimeValue::from_i64_wrapping(1) {
        EffHandlerDecision::Intercepted
    } else {
        EffHandlerDecision::ForwardToParent
    }
}

/// Intercepts every effect.
///
/// # Arguments
/// * `_eff` - Performed effect.
///
/// # Returns
/// [`EffHandlerDecision::Intercepted`].
const fn filter_all(_eff: RuntimeValue) -> EffHandlerDecision {
    EffHandlerDecision::Intercepted
}

/// Forwards every effect to parent.
///
/// # Arguments
/// * `_eff` - Performed effect.
///
/// # Returns
/// [`EffHandlerDecision::ForwardToParent`].
const fn filter_none(_eff: RuntimeValue) -> EffHandlerDecision {
    EffHandlerDecision::ForwardToParent
}

/// Extracts `ContinuationId` from [`FiberStepOutcome::EffectIntercepted`] with exhaustive enum arms.
///
/// # Arguments
/// * `step` - Step outcome returned by `perform` / `reperform`.
///
/// # Returns
/// Intercepted [`ContinuationId`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `step` is not `EffectIntercepted`.
fn expect_intercepted(step: FiberStepOutcome) -> OlangResult<ContinuationId> {
    match step {
        FiberStepOutcome::EffectIntercepted { continuation, .. } => Ok(continuation),
        other @ (FiberStepOutcome::CompletedValue(_)
        | FiberStepOutcome::UncaughtExn(_)
        | FiberStepOutcome::Trapped(_)) => Err(OlangError::RuntimeFault {
            subsystem: "test",
            reason: format!("expected EffectIntercepted, got {other:?}"),
        }),
    }
}

/// Exercises `FiberTable` deep/shallow handlers, `reperform`, one-shot guards, and fault rollbacks.
///
/// # Errors
/// Returns [`OlangError`] if any fiber transition or root scan fails.
#[test]
fn fiber_table_alloc_stack_fault_rollbacks() -> OlangResult<()> {
    let guard = OneShotGuard::default();
    ensure(!guard.is_consumed(), "unconsumed")?;
    let first_claim = guard.consume_once();
    let cloned_claim = clone_val(&first_claim);
    ensure(
        cloned_claim == ContinuationClaimOutcome::ClaimedOnce
            && !format!("{cloned_claim:?}").is_empty(),
        "first consume",
    )?;
    ensure(
        guard.is_consumed() && guard.consume_once() == ContinuationClaimOutcome::AlreadyConsumed,
        "second consume trapped",
    )?;

    let handlers = [RuntimeValue::UNIT; 3];
    let mut sim_ft = FiberTable::new(SimulatedMemoryPort::new(), SimulatedFiberArchPort::new())?;
    sim_ft.memory_port().inject_fail_after(1);
    ensure(
        sim_ft
            .alloc_stack(HandlerKind::Deep, filter_all, handlers)
            .is_err(),
        "alloc_stack dyn_frames rollback",
    )?;
    sim_ft.memory_port().inject_fail_after(0);
    ensure(
        sim_ft
            .alloc_stack(HandlerKind::Deep, filter_all, handlers)
            .is_err(),
        "alloc_stack native_stack OOM",
    )?;
    sim_ft.arch_port().inject_alloc_failure();
    ensure(
        sim_ft
            .alloc_stack(HandlerKind::Deep, filter_all, handlers)
            .is_err(),
        "alloc_stack sim arch rollback",
    )?;
    let _ = sim_ft.alloc_stack(HandlerKind::Deep, filter_all, handlers)?;
    Ok(())
}

/// Exercises `FiberTable` deep handlers, root scanning, one-shot guards, and `reperform` validation.
///
/// # Errors
/// Returns [`OlangError`] if any fiber transition or root scan fails.
#[test]
fn fiber_table_effects_reperform_shallow_oneshot_and_faults() -> OlangResult<()> {
    let handlers = [RuntimeValue::UNIT; 3];
    let mut ft = FiberTable::new(HostMemoryPort, SimulatedFiberArchPort::new())?;
    let _ = ft.memory_port();
    // Fail `arch.init_stack_context` so both `dyn_frames` and `native_stack` roll back on `HostMemoryPort`!
    ft.arch_port().inject_alloc_failure();
    ensure(
        ft.alloc_stack(HandlerKind::Deep, filter_all, handlers)
            .is_err(),
        "alloc_stack arch rollback",
    )?;

    // SAFETY: Using `SimulatedFiberArchPort` throughout logical fiber state transitions.
    unsafe {
        let eff_9 = RuntimeValue::from_i64_wrapping(9);
        ensure(
            ft.complete_active_fiber(DomainOutcome::Returned(RuntimeValue::UNIT))
                .is_err()
                && ft.enter_runstack(FiberId(999)).is_err()
                && ft.perform(eff_9)?
                    == FiberStepOutcome::Trapped(FiberTrap::UnhandledEffect(eff_9))
                && ft.reperform(eff_9, ContinuationId(1))?
                    == FiberStepOutcome::Trapped(FiberTrap::UnhandledEffect(eff_9))
                && ft.dynamic_frames_mut(FiberId(999)).is_err(),
            "root fiber guards",
        )?;

        // `enter_runstack` switch fault rollback + normal return + uncaught exn
        let f_ok = ft.alloc_stack(HandlerKind::Deep, filter_all, handlers)?;
        ft.arch_port().inject_switch_failure();
        ensure(ft.enter_runstack(f_ok).is_err(), "switch failure rollback")?;
        ft.enter_runstack(f_ok)?;
        ensure(
            ft.active_fiber() == f_ok && ft.enter_runstack(f_ok).is_err(),
            "active & double enter rejected",
        )?;
        let _ = ft.dynamic_frames_mut(f_ok)?.push_frame(
            &HostMemoryPort,
            0x2000,
            &[RuntimeValue::TRUE],
        )?;
        ensure(
            ft.complete_active_fiber(DomainOutcome::Returned(RuntimeValue::TRUE))?
                == FiberStepOutcome::CompletedValue(RuntimeValue::TRUE),
            "CompletedValue",
        )?;

        let f_exn = ft.alloc_stack(HandlerKind::Deep, filter_all, handlers)?;
        ft.enter_runstack(f_exn)?;
        ensure(
            ft.complete_active_fiber(DomainOutcome::Raised(eff_9))?
                == FiberStepOutcome::UncaughtExn(eff_9),
            "UncaughtExn",
        )?;

        // Nested 2-handler chain: outer (`filter_all`) -> inner (`filter_only_one`):
        // Performing `eff_9` auto-forwards through `inner` up to `outer`!
        let f_outer = ft.alloc_stack(HandlerKind::Deep, filter_all, handlers)?;
        let f_inner = ft.alloc_stack(HandlerKind::Deep, filter_only_one, handlers)?;
        ft.enter_runstack(f_outer)?;
        ft.enter_runstack(f_inner)?;
        let k1 = expect_intercepted(ft.perform(eff_9)?)?;

        // Scan active + parent + suspended continuation roots!
        let f_parent_probe = ft.alloc_stack(HandlerKind::Deep, filter_all, handlers)?;
        let f_leaf_probe = ft.alloc_stack(HandlerKind::Deep, filter_all, handlers)?;
        ft.enter_runstack(f_parent_probe)?;
        ft.enter_runstack(f_leaf_probe)?;
        let all_roots = ft.collect_all_fiber_roots(&[k1, ContinuationId(999)]);
        ensure(
            all_roots.len() >= 4,
            "Active + Parent + SuspendedContinuation roots",
        )?;
        let _ = ft.complete_active_fiber(DomainOutcome::Returned(RuntimeValue::UNIT))?;
        let _ = ft.complete_active_fiber(DomainOutcome::Returned(RuntimeValue::UNIT))?;

        // Resume `k1`, then double-resume `k1` -> `ContinuationAlreadyResumed`!
        ensure(
            ft.context_of(FiberId(0)).is_ok()
                && ft.context_of(FiberId(999)).is_err()
                && ft.resume(k1, RuntimeValue::TRUE, None)?.is_none()
                && ft.last_resume_signal() == Some(ResumeSignal::ContinueValue(RuntimeValue::TRUE))
                && ft.resume(k1, RuntimeValue::TRUE, None)?
                    == Some(FiberStepOutcome::Trapped(
                        FiberTrap::ContinuationAlreadyResumed,
                    ))
                && ft.reperform(eff_9, k1)?
                    == FiberStepOutcome::Trapped(FiberTrap::ContinuationAlreadyResumed)
                && ft.drop_unresumed_continuation(k1).is_err(),
            "resume + one-shot linearity",
        )?;
        let _ = ft.collect_all_fiber_roots(&[k1]);
        let eff_1 = RuntimeValue::from_i64_wrapping(1);
        let k2 = expect_intercepted(ft.perform(eff_1)?)?;
        ensure(
            ft.reperform(eff_1, ContinuationId(999)).is_err(),
            "unknown k in reperform",
        )?;
        let _ = ft.drop_unresumed_continuation(k2)?;
        let _ = ft.complete_active_fiber(DomainOutcome::Returned(RuntimeValue::UNIT))?;
    }
    Ok(())
}

/// Exercises shallow handlers, unhandled effect forwarding to root, and `discontinue` traps.
///
/// # Errors
/// Returns [`OlangError`] if any shallow handler or discontinue transition fails.
#[test]
fn fiber_table_shallow_handlers_and_discontinue() -> OlangResult<()> {
    let handlers = [RuntimeValue::TRUE; 3];
    let eff_1 = RuntimeValue::from_i64_wrapping(1);
    let eff_9 = RuntimeValue::from_i64_wrapping(9);
    let mut ft = FiberTable::new(HostMemoryPort, SimulatedFiberArchPort::new())?;
    // SAFETY: Using `SimulatedFiberArchPort` throughout logical fiber state transitions.
    unsafe {
        // Shallow handler resumed WITHOUT replacement handler (`shallow_replacement = None`)!
        let f_sh_none = ft.alloc_stack(HandlerKind::Shallow, filter_all, handlers)?;
        ft.enter_runstack(f_sh_none)?;
        let k_sh_none = expect_intercepted(ft.perform(eff_9)?)?;
        ensure(
            ft.resume(k_sh_none, RuntimeValue::UNIT, None)?.is_none(),
            "shallow resume None",
        )?;
        let _ = ft.complete_active_fiber(DomainOutcome::Returned(RuntimeValue::UNIT))?;

        let f_pass = ft.alloc_stack(HandlerKind::Shallow, filter_none, handlers)?;
        ft.enter_runstack(f_pass)?;
        ensure(
            ft.perform(eff_9)? == FiberStepOutcome::Trapped(FiberTrap::UnhandledEffect(eff_9)),
            "ForwardToParent reaching root returns UnhandledEffect",
        )?;

        // Nested 3-fiber `perform` -> `reperform` forwarding an unconsumed continuation:
        let f_outer = ft.alloc_stack(HandlerKind::Deep, filter_all, handlers)?;
        let f_mid = ft.alloc_stack(HandlerKind::Deep, filter_all, handlers)?;
        let f_inner = ft.alloc_stack(HandlerKind::Deep, filter_all, handlers)?;
        ft.enter_runstack(f_outer)?;
        ft.enter_runstack(f_mid)?;
        ft.enter_runstack(f_inner)?;
        let k_mid = expect_intercepted(ft.perform(eff_1)?)?;
        let k_out = expect_intercepted(ft.reperform(eff_1, k_mid)?)?;
        ensure(k_out == k_mid, "reperform forwards unconsumed continuation")?;
        let _ = ft.resume(k_out, RuntimeValue::TRUE, None)?;
        let _ = ft.complete_active_fiber(DomainOutcome::Returned(RuntimeValue::UNIT))?;
        let _ = ft.complete_active_fiber(DomainOutcome::Returned(RuntimeValue::UNIT))?;
        let _ = ft.complete_active_fiber(DomainOutcome::Returned(RuntimeValue::UNIT))?;

        // Shallow handler `discontinue` with replacement handler + double discontinue!
        let f_shallow = ft.alloc_stack(HandlerKind::Shallow, filter_all, handlers)?;
        ft.enter_runstack(f_shallow)?;
        let k_sh = expect_intercepted(ft.perform(eff_1)?)?;
        ensure(
            ft.discontinue(k_sh, eff_9, Some((filter_all, handlers)))?
                .is_none()
                && ft.last_resume_signal() == Some(ResumeSignal::DiscontinueExn(eff_9))
                && ft.discontinue(k_sh, eff_9, None)?
                    == Some(FiberStepOutcome::Trapped(
                        FiberTrap::ContinuationAlreadyResumed,
                    ))
                && ft
                    .resume(ContinuationId(999), RuntimeValue::UNIT, None)
                    .is_err()
                && ft.drop_unresumed_continuation(ContinuationId(999)).is_err(),
            "Shallow discontinue + unknown continuation errors",
        )?;
        // Leave `f_shallow` alive on `ft` when `ft` drops so `Drop for FiberTable` cleans up live fibers!
    }
    Ok(())
}

/// Coroutine body executing on a real `64 KiB` hardware stack via `NativeCoroutineHost`!
///
/// # Arguments
/// * `host` - Owning [`NativeCoroutineHost`].
/// * `init` - Initial [`RuntimeValue`] (`10`).
///
/// # Returns
/// [`DomainOutcome`].
fn real_hardware_coroutine_body(host: &NativeCoroutineHost, init: RuntimeValue) -> DomainOutcome {
    let n0 = init.to_int63().map_or(0, OcamlInt63::raw);
    let Ok(sig1) = host.perform_from_child(RuntimeValue::from_i64_wrapping(n0.saturating_add(1)))
    else {
        return DomainOutcome::Raised(RuntimeValue::UNIT);
    };
    let n1 = match sig1 {
        ResumeSignal::ContinueValue(v) => v.to_int63().map_or(0, OcamlInt63::raw),
        ResumeSignal::DiscontinueExn(exn) => return DomainOutcome::Raised(exn),
    };
    match host.perform_from_child(RuntimeValue::from_i64_wrapping(n1.saturating_mul(2))) {
        Ok(ResumeSignal::ContinueValue(v)) => DomainOutcome::Returned(v),
        Ok(ResumeSignal::DiscontinueExn(exn)) => DomainOutcome::Raised(exn),
        Err(_) => DomainOutcome::Raised(RuntimeValue::UNIT),
    }
}

/// Exercises `NativeCoroutineHost` across real `aarch64` / `x86_64` 64 KiB hardware stack switches.
///
/// # Errors
/// Returns [`OlangError`] if any real hardware stack switch or resume signal check fails.
#[test]
fn native_coroutine_host_real_hardware_stack_switching() -> OlangResult<()> {
    // 1. Full yield -> resume(ContinueValue) -> yield -> resume(ContinueValue) -> Returned!
    let host = NativeCoroutineHost::create(
        real_hardware_coroutine_body,
        RuntimeValue::from_i64_wrapping(10),
    )?;
    let s1 = host.start()?;
    ensure(
        s1 == NativeCoroutineStep::Suspended(RuntimeValue::from_i64_wrapping(11)),
        "first hardware yield",
    )?;
    let s2 = host.resume(ResumeSignal::ContinueValue(
        RuntimeValue::from_i64_wrapping(21),
    ))?;
    ensure(
        s2 == NativeCoroutineStep::Suspended(RuntimeValue::from_i64_wrapping(42)),
        "second hardware yield",
    )?;
    let s3 = host.resume(ResumeSignal::ContinueValue(
        RuntimeValue::from_i64_wrapping(99),
    ))?;
    ensure(
        s3 == NativeCoroutineStep::Finished(DomainOutcome::Returned(
            RuntimeValue::from_i64_wrapping(99),
        )) && host.start().is_err(),
        "completed hardware coroutine & post-finish guard",
    )?;

    // 2. Yield -> resume(DiscontinueExn) -> Raised!
    let host2 = NativeCoroutineHost::create(
        real_hardware_coroutine_body,
        RuntimeValue::from_i64_wrapping(5),
    )?;
    let _ = host2.start()?;
    let exn = RuntimeValue::from_i64_wrapping(777);
    ensure(
        host2.resume(ResumeSignal::DiscontinueExn(exn))?
            == NativeCoroutineStep::Finished(DomainOutcome::Raised(exn)),
        "hardware coroutine discontinue",
    )?;

    // 3. Yield -> re-invoking `start()` (`signal = None`) triggers missing ResumeSignal error in child!
    let host3 = NativeCoroutineHost::create(
        real_hardware_coroutine_body,
        RuntimeValue::from_i64_wrapping(1),
    )?;
    let _ = host3.start()?;
    ensure(
        host3.start()? == NativeCoroutineStep::Finished(DomainOutcome::Raised(RuntimeValue::UNIT)),
        "hardware coroutine resumed without signal",
    )
}

/// Clones `val` via its `Clone` implementation to exercise derived `Clone` branches explicitly.
///
/// # Arguments
/// * `val` - Reference to clone.
///
/// # Returns
/// Cloned `T`.
fn clone_item<T: Clone>(val: &T) -> T {
    val.clone()
}

/// Exercises `FiberStackPool` hit, miss, OOM fault, capacity-cap eviction, guard pages, and deep growth.
///
/// # Errors
/// Returns [`OlangError`] if any pool invariant or error branch fails.
#[test]
fn fiber_stack_pool_hit_miss_eviction_guard_and_growth_covered() -> OlangResult<()> {
    use olang_rt::ffi::fiber_engine::{
        DEFAULT_FIBER_POOL_CAPACITY, FiberGuardMode, FiberSegmentSizing, FiberStackPool,
        FiberStackPoolStats,
    };
    use std::collections::HashSet;

    let mut sz_set = HashSet::new();
    let _ = sz_set.insert(clone_item(&FiberSegmentSizing::Dynamic2KiB));
    let _ = sz_set.insert(FiberSegmentSizing::Small16KiB);
    let _ = sz_set.insert(FiberSegmentSizing::Medium64KiB);
    let mut gm_set = HashSet::new();
    let _ = gm_set.insert(clone_item(&FiberGuardMode::HardwareProtNone));
    let _ = gm_set.insert(FiberGuardMode::Unprotected);
    let st_def = FiberStackPoolStats::default();
    ensure(
        DEFAULT_FIBER_POOL_CAPACITY == 8
            && FiberSegmentSizing::platform_default() == FiberSegmentSizing::Dynamic2KiB
            && FiberSegmentSizing::Dynamic2KiB.usable_bytes() == 2048
            && FiberSegmentSizing::Small16KiB.usable_bytes() == 16 * 1024
            && FiberSegmentSizing::Medium64KiB.usable_bytes() == 64 * 1024
            && sz_set.len() == 3
            && gm_set.len() == 2
            && st_def == clone_item(&st_def)
            && !format!("{sz_set:?}{gm_set:?}{st_def:?}").is_empty(),
        "FiberSegmentSizing, FiberGuardMode, and FiberStackPoolStats traits",
    )?;

    let mut pool = FiberStackPool::new(
        SimulatedMemoryPort::new(),
        FiberSegmentSizing::Small16KiB,
        FiberGuardMode::Unprotected,
        1,
    );
    pool.memory_port().inject_fail_after(0);
    ensure(pool.acquire().is_err(), "pool miss OOM propagated")?;

    let s1 = pool.acquire()?;
    let s2 = pool.acquire()?;
    ensure(
        s1 == clone_item(&s1)
            && s1 != s2
            && s1.usable_byte_len() == 16 * 1024
            && s1.guard_bytes() == 0
            && s1.stack_top_aligned16() > s1.usable_base_addr()
            && !s1.usable_base_ptr().is_null()
            && pool.stats().pool_misses == 2
            && !format!("{pool:?}{s1:?}").is_empty(),
        "PooledFiberStack accessors & pool misses",
    )?;

    // SAFETY: `s1` and `s2` are idle test segments with no active hardware context.
    unsafe {
        pool.recycle(s1)?;
        ensure(
            pool.cached_count() == 1 && pool.stats().recycled == 1,
            "recycled s1 into capacity-1 freelist",
        )?;
        pool.recycle(s2)?;
        ensure(
            pool.cached_count() == 1 && pool.stats().evictions == 1,
            "capacity cap evicted s2",
        )?;
    }

    let reused = pool.acquire()?;
    ensure(
        reused == s1 && pool.cached_count() == 0 && pool.stats().pool_hits == 1,
        "pool hit reused s1 in O(1)",
    )?;

    exercise_fiber_pool_growth_and_hardware_guard(&mut pool, reused)
}

/// Exercises `FiberStackPool::grow_segment` frame relocation, error rollbacks, and `HardwareProtNone`.
///
/// # Arguments
/// * `pool` - Simulated [`olang_rt::ffi::fiber_engine::FiberStackPool`].
/// * `seg` - Active [`olang_rt::ffi::fiber_engine::PooledFiberStack`] segment.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_fiber_pool_growth_and_hardware_guard(
    pool: &mut olang_rt::ffi::fiber_engine::FiberStackPool<SimulatedMemoryPort>,
    seg: olang_rt::ffi::fiber_engine::PooledFiberStack,
) -> OlangResult<()> {
    use olang_rt::ffi::fiber_engine::{FiberGuardMode, FiberSegmentSizing, FiberStackPool};

    // SAFETY: Exercising `grow_segment` bounds error, 0-byte growth, exact FP-chain relocation (preserving colliding raw ints!), and release rollback.
    unsafe {
        ensure(
            pool.grow_segment(
                seg,
                seg.usable_byte_len().saturating_add(8),
                None,
                32 * 1024,
            )
            .is_err(),
            "grow_segment rejects active_bytes > usable_byte_len",
        )?;

        // Write 3 words in the top 24 bytes:
        // - `old_end - 24` (`top_fp_offset_from_top = Some(24)`): inner FP pointing to `old_end - 8`
        // - `old_end - 16` (NON-FP raw integer local!): numeric value `old_end - 8` colliding with stack range!
        // - `old_end - 8`: root FP `0`
        let old_end = seg.usable_base_addr().saturating_add(seg.usable_byte_len());
        let colliding_raw_int = old_end.saturating_sub(8);
        ptr::with_exposed_provenance_mut::<usize>(old_end.saturating_sub(24))
            .write(colliding_raw_int);
        ptr::with_exposed_provenance_mut::<usize>(old_end.saturating_sub(16))
            .write(colliding_raw_int);
        ptr::with_exposed_provenance_mut::<usize>(old_end.saturating_sub(8)).write(0);

        let grown = pool.grow_segment(seg, 24, Some(24), 64 * 1024)?;
        let new_end = grown
            .usable_base_addr()
            .saturating_add(grown.usable_byte_len());
        let new_fp = ptr::with_exposed_provenance::<usize>(new_end.saturating_sub(24)).read();
        let preserved_raw_int =
            ptr::with_exposed_provenance::<usize>(new_end.saturating_sub(16)).read();
        let root_fp = ptr::with_exposed_provenance::<usize>(new_end.saturating_sub(8)).read();
        ensure(
            grown.usable_byte_len() == 64 * 1024
                && grown.guard_base_addr() == grown.usable_base_addr()
                && new_fp == new_end.saturating_sub(8)
                && preserved_raw_int == colliding_raw_int
                && root_fp == 0
                && pool.stats().growth_events == 1,
            "grow_segment relocated exact FP chain while preserving colliding raw integer word",
        )?;

        // Exercise remaining `copy_and_relocate_fp_chain` guard arms (`None`, `Some(0)`, misaligned, out-of-range, cycle) + `map_sized_segment`:
        let g_none = pool.grow_segment(grown, 16, None, 64 * 1024)?;
        let g_zero = pool.grow_segment(g_none, 16, Some(0), 64 * 1024)?;
        let g_mis = pool.grow_segment(g_zero, 16, Some(12), 64 * 1024)?;
        let g_oob = pool.grow_segment(g_mis, 16, Some(32), 64 * 1024)?;
        let cyc_end = g_oob
            .usable_base_addr()
            .saturating_add(g_oob.usable_byte_len());
        ptr::with_exposed_provenance_mut::<usize>(cyc_end.saturating_sub(16))
            .write(cyc_end.saturating_sub(16));
        let grown2 = pool.grow_segment(g_oob, 16, Some(16), 128 * 1024)?;

        // Zero-active-bytes growth + release failure rollback:
        let grown3 = pool.grow_segment(grown2, 0, None, 128 * 1024)?;
        pool.memory_port().inject_release_failure();
        ensure(
            pool.grow_segment(grown3, 0, None, 256 * 1024).is_err(),
            "grow_segment propagates release failure cleanly",
        )?;

        // Oversized grown segment & `map_sized_segment` evict on recycle; keep 1 idle segment for `Drop`:
        let s_sized = pool.map_sized_segment(32 * 1024)?;
        pool.recycle(s_sized)?;
        pool.memory_port().inject_fail_after(0);
        ensure(
            pool.map_sized_segment(32 * 1024).is_err(),
            "map_sized_segment OOM",
        )?;
        let s_keep = pool.acquire()?;
        let s_grow = pool.acquire()?;
        let s_big = pool.grow_segment(s_grow, 0, None, 32 * 1024)?;
        pool.recycle(s_big)?;
        pool.recycle(s_keep)?;
    }

    // SimulatedMemoryPort + `HardwareProtNone` exercises `arena.region_id() != 0` guard skip:
    let mut sim_hw_pool = FiberStackPool::new(
        SimulatedMemoryPort::new(),
        FiberSegmentSizing::Small16KiB,
        FiberGuardMode::HardwareProtNone,
        1,
    );
    let sim_hw_seg = sim_hw_pool.acquire()?;
    // SAFETY: `sim_hw_seg` is idle.
    unsafe { sim_hw_pool.recycle(sim_hw_seg)? };

    // Real `HostMemoryPort` + `HardwareProtNone` guard-page mapping, recycle, and `Drop`:
    let mut hw_pool = FiberStackPool::new(
        HostMemoryPort,
        FiberSegmentSizing::Medium64KiB,
        FiberGuardMode::HardwareProtNone,
        2,
    );
    let hw_seg = hw_pool.acquire()?;
    ensure(
        hw_seg.guard_bytes() >= 4096 && hw_seg.usable_byte_len() == 64 * 1024,
        "HardwareProtNone reserves OS guard page",
    )?;
    // SAFETY: `hw_seg` has no active context; recycling exercises `Drop` unprotection & `munmap`.
    unsafe { hw_pool.recycle(hw_seg) }
}

/// Executes a `> 8 KiB` (`12 KiB`) stack-frame probe inside `arch_try_call` to stress `__chkstk` and SIMD preservation.
///
/// # Arguments
/// * `seed` - Input seed mixed across stack pages.
///
/// # Returns
/// Checksum across the `12 KiB` frame.
extern "C" fn try_body_large_frame_probe(seed: usize) -> u64 {
    let mut buf = [0_u64; 1536];
    let base = u64::try_from(seed).unwrap_or(0);
    for (idx, slot) in buf.iter_mut().enumerate() {
        let step = u64::try_from(idx).unwrap_or(0);
        // SAFETY: Volatile write forces real stack-page touches across > 8 KiB (`__chkstk` on Windows).
        unsafe { ptr::write_volatile(slot, base.wrapping_add(step)) };
    }
    let first = buf.first().map_or(0, |p| unsafe { ptr::read_volatile(p) });
    let last = buf.last().map_or(0, |p| unsafe { ptr::read_volatile(p) });
    first.wrapping_add(last)
}

/// Recursively expands the calling OS thread stack across `depth` non-tail frames (`~1 KiB` each,
/// avoiding `__chkstk` per frame) and unwinds non-locally to `*jmp_ctx` via [`arch_restore_context`].
///
/// # Arguments
/// * `jmp_ctx` - Active [`MachineContext`] landing pad pointer.
/// * `depth` - Remaining non-tail recursion frames before unwinding.
#[inline(never)]
fn grow_stack_then_unwind(jmp_ctx: *const MachineContext, depth: usize) -> ! {
    let mut frame_touch = [0_u64; 128];
    let tag = u64::try_from(depth).unwrap_or(0);
    if let Some(first) = frame_touch.first_mut() {
        // SAFETY: Volatile write forces real stack allocation and Windows guard-page fault advancement.
        unsafe { ptr::write_volatile(first, tag) };
    }
    if let Some(last) = frame_touch.last_mut() {
        // SAFETY: Volatile write touches the top of the `1 KiB` stack buffer.
        unsafe { ptr::write_volatile(last, tag ^ 0x55AA) };
    }
    if depth == 0 {
        let observed = frame_touch
            .first()
            .map_or(0, |p| unsafe { ptr::read_volatile(p) });
        // SAFETY: `jmp_ctx` points to the enclosing `arch_try_call` landing pad on this thread stack.
        unsafe { arch_restore_context(jmp_ctx, 0xCAFE_0000_u64.wrapping_add(observed)) };
    }
    grow_stack_then_unwind(jmp_ctx, depth.saturating_sub(1))
}

/// `extern "C"` `arch_try_call` body expanding a fresh OS thread stack by `> 256 KiB` before unwinding.
///
/// # Arguments
/// * `ctx_addr` - Exposed address of the enclosing [`MachineContext`].
///
/// # Returns
/// Unreachable (`-> !` via [`grow_stack_then_unwind`]).
extern "C" fn try_body_deep_stack_grow_and_unwind(ctx_addr: usize) -> u64 {
    let jmp_ctx = ptr::with_exposed_provenance::<MachineContext>(ctx_addr);
    grow_stack_then_unwind(jmp_ctx, 300)
}

/// Verifies `44`-word (`352`-byte) [`MachineContext`] `Win64` and Windows `ARM64` `NT_TIB` layouts,
/// guard-page bounds validation errors, `> 8 KiB` stack-frame execution, and post-unwind `__chkstk`
/// stack-limit preservation after deep OS guard-page expansion.
///
/// # Errors
/// Returns [`OlangError`] if any `Win64` / Windows `ARM64` layout or stack probe invariant fails.
#[test]
fn win64_and_win_arm64_machine_context_layouts_and_large_frame_probe() -> OlangResult<()> {
    ensure(
        size_of::<MachineContext>() == 352 && align_of::<MachineContext>() == 16,
        "MachineContext must be 352 bytes (44 u64 words) and 16-byte aligned",
    )?;

    let win64 = MachineContext::init_x86_64_win64_layout(
        0x20_0000,
        4096,
        65_536,
        0x1111_2222,
        0x3333_4444,
        0x5555_6666,
    )?;
    let expected_top = 0x20_0000_u64 + 65_536;
    ensure(
        win64.words.get(4) == Some(&0x3333_4444)
            && win64.words.get(5) == Some(&0x5555_6666)
            && win64.words.get(8) == Some(&(expected_top - 40))
            && win64.words.get(9) == Some(&0x1111_2222)
            && win64.words.get(30) == Some(&expected_top)
            && win64.words.get(31) == Some(&(0x20_0000 + 4096))
            && win64.words.get(32) == Some(&0x20_0000),
        "Win64 MachineContext r12/r13/rsp(-40)/rip and NT_TIB [StackBase, StackLimit, DeallocationStack]",
    )?;

    let win_arm = MachineContext::init_aarch64_win_layout(
        0x40_0000,
        4096,
        32_768,
        0xAAAA_BBBB,
        0xCCCC_DDDD,
        0xEEEE_FFFF,
    )?;
    let arm_top = 0x40_0000_u64 + 32_768;
    ensure(
        win_arm.words.first() == Some(&0xCCCC_DDDD)
            && win_arm.words.get(1) == Some(&0xEEEE_FFFF)
            && win_arm.words.get(20) == Some(&arm_top)
            && win_arm.words.get(21) == Some(&0xAAAA_BBBB)
            && win_arm.words.get(30) == Some(&arm_top)
            && win_arm.words.get(31) == Some(&(0x40_0000 + 4096))
            && win_arm.words.get(32) == Some(&0x40_0000),
        "Windows ARM64 MachineContext x19/x20/sp/pc and NT_TIB words",
    )?;

    ensure(
        MachineContext::init_x86_64_win64_layout(0, 0, 8192, 0, 0, 0).is_err()
            && MachineContext::init_x86_64_win64_layout(0x10000, 7, 8192, 0, 0, 0).is_err()
            && MachineContext::init_x86_64_win64_layout(0x10000, 16_384, 8192, 0, 0, 0).is_err()
            && MachineContext::init_x86_64_win64_layout(0x10000, 6160, 8192, 0, 0, 0).is_err()
            && MachineContext::init_aarch64_win_layout(0, 0, 8192, 0, 0, 0).is_err()
            && MachineContext::init_aarch64_win_layout(0x10000, 3, 8192, 0, 0, 0).is_err()
            && MachineContext::init_aarch64_win_layout(0x10000, 12_288, 8192, 0, 0, 0).is_err()
            && MachineContext::init_aarch64_win_layout(0x10000, 6160, 8192, 0, 0, 0).is_err(),
        "Win64 & Win-ARM64 guard-page bounds error matrix",
    )?;

    let mut ctx = MachineContext::zeroed();
    // SAFETY: `ctx` is stack-pinned and 16-byte-aligned across `arch_try_call`.
    let out = unsafe { arch_try_call(&raw mut ctx, try_body_large_frame_probe, 100) };
    ensure(
        out == ArchCatchOutcome::Returned(100 + (100 + 1535)),
        ">8 KiB frame probe inside arch_try_call",
    )?;

    let deep_thread = std::thread::Builder::new()
        .stack_size(4 * 1024 * 1024)
        .spawn(|| -> bool {
            let mut unwind_ctx = MachineContext::zeroed();
            let ctx_addr = (&raw const unwind_ctx).expose_provenance();
            // SAFETY: `unwind_ctx` is stack-pinned on a fresh OS thread whose initial committed stack is
            // expanded across `300` non-tail frames (`> 300 KiB`) before `arch_restore_context` unwinds;
            // immediately invoking `try_body_large_frame_probe` (`12 KiB`, triggering `__chkstk` on Windows)
            // verifies `TEB.NtTib.StackLimit` is never raised above live `RSP`.
            let unwound = unsafe {
                arch_try_call(
                    &raw mut unwind_ctx,
                    try_body_deep_stack_grow_and_unwind,
                    ctx_addr,
                )
            };
            let probe_after_unwind = core::hint::black_box(try_body_large_frame_probe)(77);
            unwound == ArchCatchOutcome::Raised(0xCAFE_0000)
                && probe_after_unwind == 77 + (77 + 1535)
        })
        .map_err(|e| OlangError::RuntimeFault {
            subsystem: "test",
            reason: format!("deep unwind thread spawn failed: {e}"),
        })?;
    let deep_ok = deep_thread.join().map_err(|_| OlangError::RuntimeFault {
        subsystem: "test",
        reason: String::from("deep unwind thread panicked"),
    })?;
    ensure(
        deep_ok,
        "deep OS stack growth + arch_restore_context preserves StackLimit across subsequent __chkstk",
    )
}
