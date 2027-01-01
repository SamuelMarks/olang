// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `Effect.perform`/`reperform`, `complete_perform_wakeup`, deep/shallow handler switching, and one-shot linearity traps.

use crate::arch::{ArchCatchOutcome, HostFiberArchPort};
#[cfg(not(target_family = "wasm"))]
use crate::arch::{MachineContext, raw_switch_stacks};
use crate::domain::{AbiPtr64, CamlDomainState, CamlRootsBlock};
use crate::ffi::runtime_ops::olang_rt_apply1;
#[cfg(not(target_family = "wasm"))]
use crate::ffi::tls_get_domain_ctx;
use crate::ffi::{
    ActiveExnTrap, CamlValue, alloc_exn_packet_named, caml_callback2, caml_initialize,
    catch_caml_exception_in_trap, ensure_thread_domain_ctx_ptr, ensure_thread_domain_ptr,
    or_raise_invalid_arg, raise_invalid_arg_err, raise_raw_bucket_noreturn, with_global_inner,
    with_thread_domain,
};
use crate::fiber::SuspendedFiber;
use crate::ports::StackContextId;
use crate::value::RuntimeValue;
use olang_types::ocaml_abi::{BlockTag, Wosize};
#[cfg(target_family = "wasm")]
use std::sync::atomic::Ordering;

#[cfg(any(target_family = "wasm", not(target_family = "wasm")))]
use super::ROOT_HW_FIBER_ID;
use super::continuation_table::{
    FiberYieldEvent, PendingTailFiberBounce, ResumeCmd, alloc_cont_block_with_rooted_words,
    detach_cont_for_reperform, next_global_cont_id,
};
#[cfg(not(target_family = "wasm"))]
use super::continuation_table::{
    GlobalSuspendedContinuation, HwFiberSlot, global_continuation_table,
};
use super::gc_fiber_roots::recycle_fiber_slot;
#[cfg(not(target_family = "wasm"))]
use super::gc_fiber_roots::{
    export_slot_chained_contexts, import_slot_chained_contexts, promote_yielding_fiber_roots,
    recycle_detached_entry_native,
};
use super::run_on_chained_fiber_segment_raw;
#[cfg(not(target_family = "wasm"))]
use super::trampolines_and_prims::cold_spawn_c_worker_or_raise;
use super::{
    EffDispatchMode, HwFiberKind, consume_cont_or_raw_fiber,
    run_on_chained_fiber_segment_if_low_headroom, run_on_domain_c_stack,
};

/// Raises `Stack_overflow` across the active exception trap (`-> !`).
#[cfg(not(target_family = "wasm"))]
pub(super) fn raise_stack_overflow() -> ! {
    let pkt = alloc_exn_packet_named("Stack_overflow", &[]);
    // SAFETY: Unwinds across active OCaml exception trap.
    unsafe { raise_raw_bucket_noreturn(pkt.raw()) }
}

/// Raises `Effect.Continuation_already_resumed` across the active exception trap (`-> !`).
pub(super) fn raise_continuation_already_resumed() -> ! {
    let pkt = alloc_exn_packet_named("Continuation_already_resumed", &[]);
    // SAFETY: Unwinds across active OCaml exception trap.
    unsafe { raise_raw_bucket_noreturn(pkt.raw()) }
}

/// Raises `Effect.Unhandled(eff)` across the active exception trap (`-> !`).
///
/// # Arguments
/// * `eff` - Unhandled effect packet raw word.
fn raise_unhandled_effect(eff: u64) -> ! {
    let pkt = alloc_exn_packet_named("Unhandled", &[eff]);
    // SAFETY: Unwinds across active OCaml exception trap.
    unsafe { raise_raw_bucket_noreturn(pkt.raw()) }
}

/// Evaluates `cmd` on the currently active fiber stack.
///
/// # Arguments
/// * `ds` - Active `*mut CamlDomainState`.
/// * `cmd` - [`ResumeCmd`] action to execute upon entry or resumption.
///
/// # Returns
/// Raw `u64` result word returned on the active fiber stack.
///
/// # Safety
/// `ds` must point to the executing thread's valid [`CamlDomainState`].
unsafe fn eval_resume_cmd(ds: *mut CamlDomainState, cmd: ResumeCmd) -> u64 {
    match cmd {
        ResumeCmd::ApplyFn { step_fn, step_arg } => {
            // SAFETY: Executing step closure on active fiber stack.
            (unsafe { olang_rt_apply1(ds, step_fn.cast_signed(), step_arg.cast_signed()) })
                .cast_unsigned()
        }
        ResumeCmd::ReturnVal(v) => v,
        ResumeCmd::RaiseExn(exn) => {
            // SAFETY: Raising discontinued exception at the suspended `perform` site.
            unsafe { raise_raw_bucket_noreturn(exn) }
        }
    }
}

/// Invokes a unary parent handler closure `handler_raw(arg_raw)` on `ds` with `fiber_tail_elig = 1`,
/// restoring the enclosing `fiber_tail_elig` word afterward.
///
/// # Arguments
/// * `ds` - Parent `*mut CamlDomainState`.
/// * `handler_raw` - Unary handler closure raw word.
/// * `arg_raw` - Argument raw word passed to `handler_raw`.
///
/// # Returns
/// Handler return value word.
///
/// # Safety
/// `ds` must point to the calling thread's valid [`CamlDomainState`].
unsafe fn invoke_tail_eligible_unary_handler(
    ds: *mut CamlDomainState,
    handler_raw: u64,
    arg_raw: u64,
) -> i64 {
    // SAFETY: Arming `fiber_tail_elig = 1` across unary handler invocation and restoring afterward.
    unsafe {
        let prev_elig = core::mem::replace(&mut (*ds).fiber_tail_elig, 1);
        let res = olang_rt_apply1(ds, handler_raw.cast_signed(), arg_raw.cast_signed());
        (*ensure_thread_domain_ptr()).fiber_tail_elig = prev_elig;
        res
    }
}

/// Dispatches the child `FiberYieldEvent` (`retc` / `exnc` / `effc`) on the parent stack.
///
/// # Arguments
/// * `ds` - Parent `*mut CamlDomainState`.
/// * `child_fid` - Yielding child fiber identifier.
/// * `event` - Captured [`FiberYieldEvent`].
/// * `handlers` - `[retc, exnc, effc]` handler closure words.
/// * `eff_mode` - [`EffDispatchMode`] calling convention for `effc`.
///
/// # Returns
/// Handler return value word.
///
/// # Safety
/// `ds` must be valid on the calling parent stack.
unsafe fn dispatch_parent_yield_event(
    ds: *mut CamlDomainState,
    child_fid: u64,
    event: FiberYieldEvent,
    mut handlers: [u64; 3],
    eff_mode: EffDispatchMode,
) -> i64 {
    match event {
        FiberYieldEvent::Completed(val_raw) => {
            if RuntimeValue::from_raw(handlers[0]).is_immediate() {
                return val_raw.cast_signed();
            }
            // SAFETY: Calling `retc(val)` on parent stack with `fiber_tail_elig = 1`.
            unsafe { invoke_tail_eligible_unary_handler(ds, handlers[0], val_raw) }
        }
        FiberYieldEvent::Raised(exn_raw) => {
            if RuntimeValue::from_raw(handlers[1]).is_immediate() {
                // SAFETY: Re-raising unhandled fiber exception onto parent stack.
                unsafe { raise_raw_bucket_noreturn(exn_raw) };
            }
            // SAFETY: Calling `exnc(exn)` on parent stack with `fiber_tail_elig = 1`.
            unsafe { invoke_tail_eligible_unary_handler(ds, handlers[1], exn_raw) }
        }
        FiberYieldEvent::Performed(init_eff_raw) => {
            let (eff_raw, next_handlers, k_blk) = run_on_domain_c_stack(|| {
                #[cfg(not(target_family = "wasm"))]
                let (eff, hs) = if crate::ffi::active_thread_domain_count() > 1 {
                    // SAFETY: `ds` is valid on the calling domain.
                    unsafe { promote_yielding_fiber_roots(ds, init_eff_raw, handlers) }
                } else {
                    (init_eff_raw, handlers)
                };
                #[cfg(target_family = "wasm")]
                let (eff, hs) = (init_eff_raw, handlers);
                let cid = next_global_cont_id();
                let cur_ds = ensure_thread_domain_ptr();
                let mut words = [eff, hs[0], hs[1], hs[2]];
                let kb = or_raise_invalid_arg(alloc_cont_block_with_rooted_words(
                    cur_ds, cid, &mut words,
                ));
                let [post_eff, h0, h1, h2] = words;
                #[cfg(target_family = "wasm")]
                with_thread_domain(|tctx| {
                    tctx.hw_fibers.continuations.insert(cid, child_fid);
                });
                #[cfg(not(target_family = "wasm"))]
                {
                    let mut detached = with_thread_domain(|tctx| {
                        let origin_dom = tctx.state.domain_id_typed();
                        let eng = &mut tctx.hw_fibers;
                        eng.fibers.remove(child_fid).and_then(|mut slot| {
                            export_slot_chained_contexts(&eng.arch, &mut slot);
                            let depth = slot.reperform_chain.len();
                            eng.arch
                                .export_and_remove_context(slot.arch_ctx)
                                .ok()
                                .map(|mc| {
                                    (mc, slot, SuspendedFiber::new(child_fid, origin_dom, depth))
                                })
                        })
                    });
                    for (mc, slot, typestate) in core::iter::from_fn(|| detached.take()) {
                        global_continuation_table()
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .insert(
                                cid,
                                GlobalSuspendedContinuation {
                                    fid: child_fid,
                                    typestate,
                                    machine_ctx: Box::new(mc),
                                    slot,
                                },
                            );
                    }
                }
                (post_eff, [h0, h1, h2], kb)
            });
            handlers = next_handlers;
            if RuntimeValue::from_raw(handlers[2]).is_immediate() {
                return k_blk.raw().cast_signed();
            }
            match eff_mode {
                EffDispatchMode::TwoArgs => {
                    let h2 = handlers[2].cast_signed();
                    let er = eff_raw.cast_signed();
                    let kr = k_blk.raw().cast_signed();
                    run_on_chained_fiber_segment_if_low_headroom(2304, || {
                        let cur_ds = ensure_thread_domain_ptr();
                        // SAFETY: Calling `effc eff k_blk` with `fiber_tail_elig = 1` and `>= 2304`B headroom.
                        unsafe {
                            let prev_elig = core::mem::replace(&mut (*cur_ds).fiber_tail_elig, 1);
                            let res = caml_callback2(h2, er, kr);
                            (*ensure_thread_domain_ptr()).fiber_tail_elig = prev_elig;
                            res
                        }
                    })
                }
                EffDispatchMode::TuplePair => {
                    let (h2_post, pair) =
                        alloc_effect_tuple_pair(handlers[2], eff_raw, k_blk.raw());
                    let cur_ds = ensure_thread_domain_ptr();
                    // SAFETY: Calling `effc (eff_raw, k_blk)` with `fiber_tail_elig = 1`.
                    unsafe { invoke_tail_eligible_unary_handler(cur_ds, h2_post, pair.raw()) }
                }
            }
        }
    }
}

/// Allocates the `(eff, k)` 2-tuple in `MajorHeap` for [`EffDispatchMode::TuplePair`] while rooting
/// `[eff_handler, eff_raw, k_raw]` on `(*ds).local_roots` across any STW safepoint poll.
///
/// # Arguments
/// * `eff_handler` - Raw OCaml effect handler closure word (`handlers[2]`).
/// * `eff_raw` - Raw OCaml performed effect payload word.
/// * `k_raw` - Raw OCaml `Cont_tag` block word.
///
/// # Returns
/// `(relocated_eff_handler, allocated_tuple_pair)`.
fn alloc_effect_tuple_pair(eff_handler: u64, eff_raw: u64, k_raw: u64) -> (u64, RuntimeValue) {
    run_on_domain_c_stack(|| {
        let cur_ds = ensure_thread_domain_ptr();
        let mut tup_roots = [eff_handler, eff_raw, k_raw];
        let mut frame = CamlRootsBlock {
            // SAFETY: `cur_ds` belongs to the calling domain thread.
            next: unsafe { (*cur_ds).local_roots },
            ntables: 1,
            nitems: 3,
            tables: [
                AbiPtr64::from_mut_ptr(tup_roots.as_mut_ptr()),
                AbiPtr64::null(),
                AbiPtr64::null(),
                AbiPtr64::null(),
                AbiPtr64::null(),
            ],
        };
        let two = or_raise_invalid_arg(Wosize::new(2));
        // SAFETY: `frame` keeps `[eff_handler, eff_raw, k_raw]` live across STW in `with_global_inner`.
        let p = unsafe {
            (*cur_ds).local_roots = AbiPtr64::from_mut_ptr(&raw mut frame);
            let alloc_res = with_global_inner(|inner| {
                inner.major_heap.alloc_shr(
                    two,
                    BlockTag::Structured(0),
                    RuntimeValue::UNIT.raw(),
                    None,
                )
            });
            (*cur_ds).local_roots = frame.next;
            or_raise_invalid_arg(alloc_res)
        };
        let [h2_reloc, eff_reloc, k_reloc] = tup_roots;
        let p_ptr = or_raise_invalid_arg(p.as_block_ptr()).cast::<CamlValue>();
        // SAFETY: `p_ptr` addresses the 2 freshly `UNIT`-initialized payload words of `MajorHeap` tuple `p`;
        // `caml_initialize` records any young `eff_reloc`/`k_reloc` slot in `tctx.remembered` (`DomainRefTable`)
        // and shades under active SATB major marking.
        unsafe {
            caml_initialize(p_ptr, eff_reloc.cast_signed());
            caml_initialize(p_ptr.add(1), k_reloc.cast_signed());
        }
        (h2_reloc, p)
    })
}

/// Drives one execution quantum of `child_fid` from the currently active parent fiber.
///
/// # Arguments
/// * `ds` - Executing `*mut CamlDomainState`.
/// * `child_fid` - Target child fiber identifier.
/// * `cmd` - [`ResumeCmd`] to run upon entering `child_fid`.
/// * `shallow_handlers` - Optional replacement `[retc, exnc, effc]` closures for shallow resume.
///
/// # Returns
/// Handler result word returned onto the parent stack.
///
/// # Safety
/// `ds` must point to the calling thread's valid [`CamlDomainState`].
pub(super) unsafe fn drive_fiber_step(
    ds: *mut CamlDomainState,
    child_fid: u64,
    cmd: ResumeCmd,
    shallow_handlers: Option<[u64; 3]>,
) -> i64 {
    let _ = ds;
    run_on_chained_fiber_segment_if_low_headroom(1664, || {
        let cur_ds = ensure_thread_domain_ptr();
        // SAFETY: Running `drive_fiber_step_on_active_segment` with guaranteed `>= 1664` bytes of fiber stack headroom.
        unsafe { drive_fiber_step_on_active_segment(cur_ds, child_fid, cmd, shallow_handlers) }
    })
}

/// Prepares domain state and returns `(arch_ptr, caller_ctx, child_ctx)` before entering `child_fid`
/// in an isolated leaf frame so `with_thread_domain` locals pop before `switch_stacks`.
///
/// # Arguments
/// * `ds` - Executing `*mut CamlDomainState`.
/// * `anchor_addr` - Stack anchor address of the active parent frame.
/// * `child_fid` - Target child fiber identifier.
/// * `cmd` - [`ResumeCmd`] to run upon entering `child_fid`.
/// * `shallow_handlers` - Optional replacement `[retc, exnc, effc]` closures for shallow resume.
///
/// # Returns
/// `Some((arch_ptr, caller_ctx, child_ctx))` when `child_fid` is ready, or `None` if already active/missing.
///
/// # Safety
/// `ds` must point to the calling thread's valid [`CamlDomainState`].
#[inline(never)]
unsafe fn prepare_drive_switch(
    ds: *mut CamlDomainState,
    anchor_addr: usize,
    child_fid: u64,
    cmd: ResumeCmd,
    shallow_handlers: Option<[u64; 3]>,
) -> Option<(*const HostFiberArchPort, StackContextId, StackContextId)> {
    with_thread_domain(|tctx| {
        let eng = &mut tctx.hw_fibers;
        eng.update_root_stack_top(anchor_addr);
        #[cfg(not(target_family = "wasm"))]
        if eng.fast_c_mc.is_null() && eng.idle_c_workers.is_empty() {
            let pair = cold_spawn_c_worker_or_raise(eng);
            eng.idle_c_workers.push(pair);
        }
        let caller_id = eng.active_fiber;
        if child_fid == caller_id {
            return None;
        }
        let caller_ctx = {
            let caller_slot = eng.fibers.get_mut(caller_id)?;
            // SAFETY: Saving caller's `exn_handler` and `local_roots` before entering `child_fid`.
            unsafe {
                caller_slot.saved_exn_handler = (*ds).exn_handler;
                caller_slot.saved_local_roots = (*ds).local_roots;
            }
            caller_slot.arch_ctx
        };
        let child_slot = eng.fibers.get_mut(child_fid)?;
        if let Some(sh) = shallow_handlers {
            *child_slot.handlers = sh;
        }
        child_slot.parent = Some(caller_id);
        // SAFETY: Installing `child_fid`'s saved `exn_handler`, `local_roots`, `current_stack`, and clearing `fiber_tail_elig`.
        unsafe {
            (*ds).exn_handler = child_slot.saved_exn_handler;
            (*ds).local_roots = child_slot.saved_local_roots;
            (*ds).fiber_tail_elig = 0;
            (*ds).current_stack = AbiPtr64::from_mut_ptr(core::ptr::with_exposed_provenance_mut::<
                u8,
            >(child_slot.stack_base));
        }
        let child_ctx = child_slot.arch_ctx;
        eng.resume_cmd = cmd;
        eng.active_fiber = child_fid;
        eng.refresh_active_guard_bounds();
        Some((&raw const *eng.arch, caller_ctx, child_ctx))
    })
}

/// Collects `child_fid`'s post-switch yield event, clears the awakened parent's paused-context
/// entry, and recycles finished fiber slots in an isolated leaf frame.
///
/// # Arguments
/// * `caller_ctx` - Awakened parent [`StackContextId`].
/// * `child_fid` - Yielded child fiber identifier.
///
/// # Returns
/// Tuple `(post_switch_ds, event, handlers, eff_mode)`.
#[inline(never)]
fn complete_drive_switch(
    caller_ctx: StackContextId,
    child_fid: u64,
) -> (
    *mut CamlDomainState,
    FiberYieldEvent,
    [u64; 3],
    EffDispatchMode,
) {
    run_on_domain_c_stack(|| {
        let post_switch_ds = ensure_thread_domain_ptr();
        let (event, handlers, eff_mode) = with_thread_domain(|tctx| {
            let eng = &mut tctx.hw_fibers;
            eng.arch.clear_paused_context(caller_ctx);
            let ev = eng.yield_event;
            let (h, mode) = eng.fibers.get_mut(child_fid).map_or(
                ([RuntimeValue::UNIT.raw(); 3], EffDispatchMode::TwoArgs),
                |s| {
                    s.parent = None;
                    (*s.handlers, s.eff_mode)
                },
            );
            if matches!(
                ev,
                FiberYieldEvent::Completed(_) | FiberYieldEvent::Raised(_)
            ) {
                for slot in core::iter::once(child_fid).filter_map(|fid| eng.fibers.remove(fid)) {
                    recycle_fiber_slot(&eng.arch, &mut eng.stack_pool, &slot);
                }
            }
            (ev, h, mode)
        });
        (post_switch_ds, event, handlers, eff_mode)
    })
}

/// Queues `(child_fid, cmd, shallow_handlers)` into [`super::DomainFiberEngine::pending_tail_bounce`] when
/// `ds` is currently in exact tail position of an active parent fiber handler clause.
///
/// # Arguments
/// * `ds` - Executing `*mut CamlDomainState`.
/// * `child_fid` - Target child fiber identifier.
/// * `cmd` - [`ResumeCmd`] to run upon entering `child_fid`.
/// * `shallow_handlers` - Optional replacement `[retc, exnc, effc]` closures for shallow resume.
///
/// # Returns
/// `true` if a constant-stack tail bounce was queued, `false` to execute the fiber switch synchronously.
///
/// # Safety
/// `ds` must point to the calling thread's valid [`CamlDomainState`].
#[inline(never)]
unsafe fn try_schedule_tail_fiber_bounce(
    ds: *mut CamlDomainState,
    child_fid: u64,
    cmd: ResumeCmd,
    shallow_handlers: Option<[u64; 3]>,
) -> bool {
    // SAFETY: `ds` points to the calling thread's valid `CamlDomainState`.
    if unsafe { (*ds).fiber_tail_elig } == 0 {
        return false;
    }
    // SAFETY: Clearing `fiber_tail_elig` before unwinding the handler tail frames back to `drive_fiber_step_on_active_segment`.
    unsafe { (*ds).fiber_tail_elig = 0 };
    with_thread_domain(|tctx| {
        tctx.hw_fibers.pending_tail_bounce = Some(PendingTailFiberBounce {
            child_fid,
            cmd,
            shallow_handlers,
        });
    });
    true
}

/// Pops any queued [`PendingTailFiberBounce`] from the active domain's [`super::DomainFiberEngine`].
///
/// # Returns
/// `Some(PendingTailFiberBounce)` when the preceding handler clause tail-resumed a fiber, else `None`.
#[inline(never)]
fn take_pending_tail_bounce() -> Option<PendingTailFiberBounce> {
    with_thread_domain(|tctx| tctx.hw_fibers.pending_tail_bounce.take())
}

/// Inner implementation of [`drive_fiber_step`] after prologue stack-headroom verification.
///
/// Executes tail-position cooperative handler resumptions (`effc -> ... -> Effect.Deep.continue`) via
/// an $O(1)$-stack trampoline loop instead of nesting recursive runtime frames.
///
/// # Arguments
/// * `ds` - Executing `*mut CamlDomainState`.
/// * `child_fid` - Target child fiber identifier.
/// * `cmd` - [`ResumeCmd`] to run upon entering `child_fid`.
/// * `shallow_handlers` - Optional replacement `[retc, exnc, effc]` closures for shallow resume.
///
/// # Returns
/// Handler result word returned onto the parent stack.
///
/// # Safety
/// `ds` must point to the calling thread's valid [`CamlDomainState`].
unsafe fn drive_fiber_step_on_active_segment(
    ds: *mut CamlDomainState,
    mut child_fid: u64,
    mut cmd: ResumeCmd,
    mut shallow_handlers: Option<[u64; 3]>,
) -> i64 {
    // SAFETY: `ds` is valid on the calling thread.
    if unsafe { try_schedule_tail_fiber_bounce(ds, child_fid, cmd, shallow_handlers) } {
        return RuntimeValue::UNIT.raw().cast_signed();
    }
    loop {
        let cur_ds = ensure_thread_domain_ptr();
        let frame_anchor: u64 = 0;
        let anchor_addr = (&raw const frame_anchor).addr();
        // SAFETY: `cur_ds` is valid on the calling thread.
        let Some((arch_ptr, caller_ctx, child_ctx)) = (unsafe {
            prepare_drive_switch(cur_ds, anchor_addr, child_fid, cmd, shallow_handlers)
        }) else {
            raise_continuation_already_resumed();
        };

        // SAFETY: Switching from `caller_ctx` to `child_ctx` with zero `OlangResult` stack temporaries.
        unsafe { (*arch_ptr).switch_stacks_or_abort(caller_ctx, child_ctx, raise_invalid_arg_err) };

        let (post_switch_ds, event, handlers, eff_mode) =
            complete_drive_switch(caller_ctx, child_fid);
        // SAFETY: Invoking `retc`/`exnc`/`effc` on parent stack using freshly reloaded `post_switch_ds`.
        let handler_res = unsafe {
            dispatch_parent_yield_event(post_switch_ds, child_fid, event, handlers, eff_mode)
        };
        let Some(next_bounce) = take_pending_tail_bounce() else {
            return handler_res;
        };
        child_fid = next_bounce.child_fid;
        cmd = next_bounce.cmd;
        shallow_handlers = next_bounce.shallow_handlers;
    }
}

/// Enters an allocated continuation/fiber `cont_or_fib` from `@olang_rt_runstack` running `fn_val(arg_val)`.
///
/// # Arguments
/// * `ds` - Executing `*mut CamlDomainState`.
/// * `cont_or_fib` - Raw `Cont_tag` or `raw_fiber` word.
/// * `fn_val` - Body closure word.
/// * `arg_val` - Initial argument word.
///
/// # Returns
/// Handler return value word.
///
/// # Safety
/// `ds` must point to the calling thread's valid [`CamlDomainState`].
pub(in crate::ffi) unsafe fn runstack_from_compiler_op(
    ds: *mut CamlDomainState,
    cont_or_fib: i64,
    fn_val: i64,
    arg_val: i64,
) -> i64 {
    let fid = consume_cont_or_raw_fiber(RuntimeValue::from_raw(cont_or_fib.cast_unsigned()));
    let cmd = ResumeCmd::ApplyFn {
        step_fn: fn_val.cast_unsigned(),
        step_arg: arg_val.cast_unsigned(),
    };
    // SAFETY: Entering `fid` on `ds`.
    unsafe { drive_fiber_step(ds, fid, cmd, None) }
}

/// Prepares `%perform` yield state in an isolated leaf frame so `with_thread_domain` locals pop
/// before `switch_stacks` executes on a `2 KiB` fiber segment.
///
/// # Arguments
/// * `ds` - Executing `*mut CamlDomainState`.
/// * `eff_raw` - Performed effect packet `u64` word.
///
/// # Returns
/// `Some((arch_ptr, cur_ctx, parent_ctx))` on an active effect fiber, or `None` on the root/C stack.
///
/// # Safety
/// `ds` must point to the calling thread's valid [`CamlDomainState`].
#[cfg(target_family = "wasm")]
#[inline(never)]
unsafe fn prepare_perform_yield(
    ds: *mut CamlDomainState,
    eff_raw: u64,
) -> Option<(*const HostFiberArchPort, StackContextId, StackContextId)> {
    let ctx_ptr = ensure_thread_domain_ctx_ptr();
    // SAFETY: `ctx_ptr` is uniquely owned by the calling OS thread before `switch_stacks`.
    let (active_ds, eng) = unsafe {
        let d = if ds.is_null() {
            &raw mut *(*ctx_ptr).state
        } else {
            ds
        };
        (d, &mut (*ctx_ptr).hw_fibers)
    };
    let cur_id = eng.active_fiber;
    let cur_ref = eng.fibers.get(cur_id)?;
    let (cur_kind, Some(parent_id)) = (cur_ref.kind, cur_ref.parent) else {
        return None;
    };
    if cur_id == ROOT_HW_FIBER_ID || cur_kind == HwFiberKind::CStack {
        return None;
    }
    let cur_slot = eng.fibers.get_mut(cur_id)?;
    // SAFETY: Saving child's `exn_handler` and `local_roots` before yielding to parent.
    let cur_ctx = unsafe {
        cur_slot.saved_exn_handler = (*active_ds).exn_handler;
        cur_slot.saved_local_roots = (*active_ds).local_roots;
        cur_slot.arch_ctx
    };
    let p_slot = eng.fibers.get(parent_id)?;
    let (p_lo, p_hi) = p_slot.pooled_stack.map_or((0, 0), |stk| {
        (stk.guard_base_addr(), stk.usable_base_addr())
    });
    let p_eff_base = if matches!(p_slot.kind, HwFiberKind::Deep | HwFiberKind::Shallow) {
        p_slot.stack_base
    } else {
        0
    };
    // SAFETY: Restoring parent's `exn_handler`, `local_roots`, `fiber_tail_elig`, and `current_stack`.
    let parent_ctx = unsafe {
        (*active_ds).exn_handler = p_slot.saved_exn_handler;
        (*active_ds).local_roots = p_slot.saved_local_roots;
        (*active_ds).fiber_tail_elig = 0;
        (*active_ds).current_stack = AbiPtr64::from_mut_ptr(
            core::ptr::with_exposed_provenance_mut::<u8>(p_slot.stack_base),
        );
        p_slot.arch_ctx
    };
    eng.yield_event = FiberYieldEvent::Performed(eff_raw);
    eng.active_fiber = parent_id;
    eng.active_guard_low.store(p_lo, Ordering::Release);
    eng.active_guard_high.store(p_hi, Ordering::Release);
    eng.active_effect_base = p_eff_base;
    #[cfg(not(target_family = "wasm"))]
    {
        eng.active_mc_ptr = eng
            .arch
            .context_mut_ptr(parent_ctx)
            .unwrap_or(core::ptr::null_mut());
    }
    Some((&raw const *eng.arch, cur_ctx, parent_ctx))
}

/// Reloads TLS `*mut CamlDomainState` and transitions the resumed fiber's cross-domain typestate
/// in an isolated leaf frame after `switch_stacks` returns.
///
/// # Returns
/// Pair `(refreshed_domain_state_ptr, resume_cmd)`.
#[inline(never)]
fn complete_perform_wakeup() -> (*mut CamlDomainState, ResumeCmd) {
    let ctx_ptr = ensure_thread_domain_ctx_ptr();
    // SAFETY: `ctx_ptr` was reloaded directly from the executing domain's TLS post-switch.
    let (resumed_ds, cmd, claim) = unsafe {
        let tctx = &mut *ctx_ptr;
        let ds_ptr = &raw mut *tctx.state;
        let cur_dom = tctx.state.domain_id_typed();
        let eng = &mut tctx.hw_fibers;
        let active_id = eng.active_fiber;
        let cur_id = eng
            .fibers
            .get(active_id)
            .filter(|s| s.kind == HwFiberKind::CStack)
            .and_then(|s| s.parent)
            .unwrap_or(active_id);
        let fallback = SuspendedFiber::new(cur_id, cur_dom, 0).claim_for_domain(cur_dom);
        let lf = eng.fibers.get(cur_id).map_or(fallback, |s| {
            eng.arch.clear_paused_context(s.arch_ctx);
            s.lifecycle
        });
        (ds_ptr, eng.resume_cmd, lf)
    };
    // SAFETY: `resumed_ds` was reloaded directly from the executing domain's TLS post-switch.
    let refreshed = or_raise_invalid_arg(unsafe { claim.refresh_domain_ptr(resumed_ds) });
    (refreshed.domain_state_ptr(), cmd)
}

/// Pre-computed native `%perform` context-switch pointers resolved on `64 KiB` `c_stack` so
/// `perform_on_active_fiber` executes zero `FiberSlotMap` lookups on a `2 KiB` fiber segment.
#[cfg(not(target_family = "wasm"))]
#[derive(Clone, Copy)]
pub(super) struct NativePerformSwitchPlan {
    /// Yielding child fiber's `*mut MachineContext`.
    pub(super) cur_mc: *mut MachineContext,
    /// Enclosing parent fiber's `*const MachineContext`.
    pub(super) parent_mc: *const MachineContext,
    /// Executing `*mut CamlDomainState`.
    pub(super) active_ds: *mut CamlDomainState,
    /// Yielding child fiber's `*mut HwFiberSlot`.
    pub(super) cur_slot: *mut HwFiberSlot,
    /// Enclosing parent fiber ID.
    pub(super) parent_id: u64,
    /// Parent saved `exn_handler`.
    pub(super) p_exn: AbiPtr64<u8>,
    /// Parent saved `local_roots`.
    pub(super) p_roots: AbiPtr64<CamlRootsBlock>,
    /// Parent `current_stack`.
    pub(super) p_cur_stk: AbiPtr64<u8>,
    /// Parent guard low byte address.
    pub(super) p_lo: usize,
    /// Parent guard high byte address.
    pub(super) p_hi: usize,
    /// Parent effect base (`0` for root/`CStack`).
    pub(super) p_eff_base: usize,
    /// Parent `*mut MachineContext`.
    pub(super) p_mc_ptr: *mut MachineContext,
}

// SAFETY: `NativePerformSwitchPlan` is transient per-domain switch metadata accessed solely by its owning domain thread.

#[cfg(not(target_family = "wasm"))]
unsafe impl Send for NativePerformSwitchPlan {}

/// Resolves [`NativePerformSwitchPlan`] on the `64 KiB` domain C stack into `eng.pending_perform_plan`
/// (`None` when invoked outside an effect fiber; `0`-byte return slot!).
///
/// # Arguments
/// * `ds` - Caller-supplied `*mut CamlDomainState` (may be `NULL`).
#[cfg(not(target_family = "wasm"))]
fn resolve_native_perform_plan_on_c_stack(ds: *mut CamlDomainState) {
    run_on_domain_c_stack(|| {
        let ctx_ptr = ensure_thread_domain_ctx_ptr();
        // SAFETY: `ctx_ptr` is uniquely owned by the calling OS thread; while inside `run_on_domain_c_stack`,
        // `eng.active_fiber` is the `CStack` worker whose `.parent` points to the yielding effect fiber!
        unsafe {
            let active_ds = if ds.is_null() {
                &raw mut *(*ctx_ptr).state
            } else {
                ds
            };
            let eng = &mut (*ctx_ptr).hw_fibers;
            let active_id = eng.active_fiber;
            let cur_id = eng
                .fibers
                .get(active_id)
                .filter(|s| s.kind == HwFiberKind::CStack)
                .and_then(|s| s.parent)
                .unwrap_or(active_id);
            let arch_ref = &eng.arch;
            let fibers_ref = &eng.fibers;
            let opt_plan = (cur_id != ROOT_HW_FIBER_ID)
                .then(|| fibers_ref.get(cur_id))
                .flatten()
                .filter(|s| s.kind != HwFiberKind::CStack)
                .and_then(|cur_ref| {
                    let parent_id = cur_ref.parent?;
                    let cur_slot = core::ptr::from_ref::<HwFiberSlot>(cur_ref).cast_mut();
                    let p_slot = fibers_ref.get(parent_id)?;
                    let cur_mc = arch_ref.context_mut_ptr(cur_ref.arch_ctx)?;
                    let parent_mc_mut = arch_ref.context_mut_ptr(p_slot.arch_ctx)?;
                    let (p_lo, p_hi) = p_slot.pooled_stack.map_or((0, 0), |stk| {
                        (stk.guard_base_addr(), stk.usable_base_addr())
                    });
                    let p_eff_base =
                        if matches!(p_slot.kind, HwFiberKind::Deep | HwFiberKind::Shallow) {
                            p_slot.stack_base
                        } else {
                            0
                        };
                    Some(NativePerformSwitchPlan {
                        cur_mc,
                        parent_mc: parent_mc_mut,
                        active_ds,
                        cur_slot,
                        parent_id,
                        p_exn: p_slot.saved_exn_handler,
                        p_roots: p_slot.saved_local_roots,
                        p_cur_stk: AbiPtr64::from_mut_ptr(
                            core::ptr::with_exposed_provenance_mut::<u8>(p_slot.stack_base),
                        ),
                        p_lo,
                        p_hi,
                        p_eff_base,
                        p_mc_ptr: parent_mc_mut,
                    })
                });
            eng.pending_perform_plan = opt_plan;
        }
    });
}

/// Commits `eng.pending_perform_plan` onto the active thread's `CamlDomainState` and `DomainFiberEngine`
/// in a `< 48`-byte leaf frame and returns `(cur_mc, parent_mc)` for `raw_switch_stacks`.
///
/// # Arguments
/// * `eff_raw` - Performed effect word.
///
/// # Returns
/// Pair `(cur_mc, parent_mc)` ready for `raw_switch_stacks`.
///
/// # Safety
/// Caller must have populated `eng.pending_perform_plan` via [`resolve_native_perform_plan_on_c_stack`].
#[cfg(not(target_family = "wasm"))]
#[inline(never)]
unsafe fn commit_native_perform_plan_leaf(
    eff_raw: u64,
) -> (*mut MachineContext, *const MachineContext) {
    let raw_tctx = tls_get_domain_ctx();
    // SAFETY: Borrowing `pending_perform_plan` in-place on the heap avoids copying 104 bytes onto a `2 KiB` fiber!
    unsafe {
        let eng = &mut (*raw_tctx).hw_fibers;
        let Some(plan) = eng.pending_perform_plan.as_ref() else {
            raise_unhandled_effect(eff_raw);
        };
        let cur_mc = plan.cur_mc;
        let parent_mc = plan.parent_mc;
        let parent_id = plan.parent_id;
        let p_lo = plan.p_lo;
        let p_hi = plan.p_hi;
        let p_eff_base = plan.p_eff_base;
        let p_mc_ptr = plan.p_mc_ptr;
        (*plan.cur_slot).saved_exn_handler = (*plan.active_ds).exn_handler;
        (*plan.cur_slot).saved_local_roots = (*plan.active_ds).local_roots;
        (*plan.active_ds).exn_handler = plan.p_exn;
        (*plan.active_ds).local_roots = plan.p_roots;
        (*plan.active_ds).fiber_tail_elig = 0;
        (*plan.active_ds).current_stack = plan.p_cur_stk;
        eng.pending_perform_plan = None;
        eng.yield_event = FiberYieldEvent::Performed(eff_raw);
        eng.active_fiber = parent_id;
        *eng.active_guard_low.as_ptr() = p_lo;
        *eng.active_guard_high.as_ptr() = p_hi;
        eng.active_effect_base = p_eff_base;
        eng.active_mc_ptr = p_mc_ptr;
        (cur_mc, parent_mc)
    }
}

/// Suspends the currently active child fiber on `eff_raw` and switches back to its parent handler,
/// or raises `Effect.Unhandled(eff_raw)` when invoked on the root stack.
///
/// # Arguments
/// * `ds` - Executing `*mut CamlDomainState`.
/// * `eff_raw` - Performed effect packet `u64` word.
///
/// # Returns
/// Value delivered upon continuation resumption.
///
/// # Safety
/// `ds` must point to the calling thread's valid [`CamlDomainState`].
pub(in crate::ffi) unsafe fn perform_on_active_fiber(
    ds: *mut CamlDomainState,
    eff_raw: u64,
) -> i64 {
    #[cfg(not(target_family = "wasm"))]
    {
        resolve_native_perform_plan_on_c_stack(ds);
        // SAFETY: Committing pre-resolved switch state and switching immediately via naked `raw_switch_stacks`.
        unsafe {
            let (cur_mc, parent_mc) = commit_native_perform_plan_leaf(eff_raw);
            raw_switch_stacks(cur_mc, parent_mc);
        }
        let (refreshed_ds, cmd) = run_on_domain_c_stack(complete_perform_wakeup);
        // SAFETY: Evaluating resumption command (`ApplyFn` / `ReturnVal` / `RaiseExn`) on `refreshed_ds`.
        (unsafe { eval_resume_cmd(refreshed_ds, cmd) }).cast_signed()
    }
    #[cfg(target_family = "wasm")]
    {
        // SAFETY: `ds` is valid on the calling thread.
        let Some((arch_ptr, cur_ctx, parent_ctx)) = (unsafe { prepare_perform_yield(ds, eff_raw) })
        else {
            raise_unhandled_effect(eff_raw);
        };
        // SAFETY: Switching from child `cur_ctx` back to `parent_ctx` on WebAssembly.
        unsafe { (*arch_ptr).switch_stacks_or_abort(cur_ctx, parent_ctx, raise_invalid_arg_err) };
        let (refreshed_ds, cmd) = complete_perform_wakeup();
        // SAFETY: Evaluating resumption command (`ApplyFn` / `ReturnVal` / `RaiseExn`) on `refreshed_ds`.
        (unsafe { eval_resume_cmd(refreshed_ds, cmd) }).cast_signed()
    }
}

/// Materializes the most recently attached [`ChainedInnerFiber`](super::continuation_table::ChainedInnerFiber) from the active fiber's
/// `reperform_chain` onto the currently executing domain and returns its fiber ID (`>= 1`).
///
/// # Arguments
/// * `refreshed_ds` - Reloaded `*mut CamlDomainState` on the resuming domain.
///
/// # Returns
/// Imported inner hardware fiber identifier (`>= 1`).
pub(super) fn pop_and_import_reperformed_inner(refreshed_ds: *mut CamlDomainState) -> u64 {
    let outer_fid = with_thread_domain(|tctx| tctx.hw_fibers.active_fiber);
    run_on_domain_c_stack(|| {
        let imported = with_thread_domain(|tctx| {
            let target_dom = tctx.state.domain_id_typed();
            let eng = &mut tctx.hw_fibers;
            let mut link = eng
                .fibers
                .get_mut(outer_fid)
                .and_then(|s| s.reperform_chain.pop())?;
            let claim = link.typestate.claim_for_domain(target_dom);
            link.slot.lifecycle = claim;
            #[cfg(not(target_family = "wasm"))]
            {
                crate::arch::evict_paused_context_for_pinned_mc(&link.machine_ctx);
                link.slot.arch_ctx = eng.arch.import_context(*link.machine_ctx);
                import_slot_chained_contexts(&eng.arch, &mut link.slot);
            }
            let fid = link.fid;
            eng.fibers.insert(fid, link.slot);
            Some((fid, claim))
        });
        let Some((inner_fid, claim)) = imported else {
            raise_continuation_already_resumed();
        };
        // SAFETY: `refreshed_ds` was reloaded from the active OS thread's TLS on `target_dom`.
        let _ = or_raise_invalid_arg(unsafe { claim.refresh_domain_ptr(refreshed_ds) });
        inner_fid
    })
}

/// Forwards an unhandled effect `eff_raw` from a handler stack to the enclosing handler, keeping the
/// inner continuation inside the outer fiber's explicit `FiberParentChain` (`reperform_chain`) across
/// GC sweep and cross-domain migration, then resumes or discontinues it on the resumed domain (`%reperform`).
///
/// # Arguments
/// * `ds` - Executing `*mut CamlDomainState`.
/// * `eff_raw` - Forwarded effect packet `u64` word.
/// * `cont_val` - Suspended inner continuation [`RuntimeValue`].
///
/// # Returns
/// Final value returned after resuming `cont_val`.
///
/// # Safety
/// `ds` must point to the calling thread's valid [`CamlDomainState`].
pub(in crate::ffi) unsafe fn reperform_and_chain(
    ds: *mut CamlDomainState,
    eff_raw: u64,
    cont_val: RuntimeValue,
) -> i64 {
    let _ = ds;
    run_on_chained_fiber_segment_if_low_headroom(1664, || {
        let cur_ds = ensure_thread_domain_ptr();
        // SAFETY: Running `reperform_and_chain_on_active_segment` with guaranteed `>= 1664` bytes of fiber stack headroom.
        unsafe { reperform_and_chain_on_active_segment(cur_ds, eff_raw, cont_val) }
    })
}

/// Detaches `cont_val` into the active fiber's `reperform_chain` and allocates a heap-pinned
/// `Box<ActiveExnTrap>` in an isolated leaf frame before `%reperform` yields to its parent.
///
/// # Arguments
/// * `eff_raw` - Forwarded effect packet `u64` word (used to raise `Effect.Unhandled` on root stack).
/// * `cont_val` - Suspended inner continuation [`RuntimeValue`].
///
/// # Returns
/// Heap-pinned `Box<ActiveExnTrap>` ready for [`catch_caml_exception_in_trap`].
#[inline(never)]
fn prepare_reperform_yield(eff_raw: u64, cont_val: RuntimeValue) -> Box<ActiveExnTrap> {
    let cur_id = with_thread_domain(|tctx| tctx.hw_fibers.active_fiber);
    run_on_domain_c_stack(|| {
        let inner_link = detach_cont_for_reperform(cont_val);
        let attached = with_thread_domain(|tctx| {
            let eng = &mut tctx.hw_fibers;
            if let Some(cur_slot) = eng
                .fibers
                .get_mut(cur_id)
                .filter(|s| matches!(s.kind, HwFiberKind::Deep | HwFiberKind::Shallow))
            {
                cur_slot.reperform_chain.push(inner_link);
                true
            } else {
                #[cfg(target_family = "wasm")]
                recycle_fiber_slot(&eng.arch, &mut eng.stack_pool, &inner_link.slot);
                #[cfg(not(target_family = "wasm"))]
                recycle_detached_entry_native(
                    &mut eng.stack_pool,
                    &inner_link.machine_ctx,
                    &inner_link.slot,
                );
                false
            }
        });
        if !attached {
            raise_unhandled_effect(eff_raw);
        }
        ActiveExnTrap::zeroed_boxed()
    })
}

/// Inner implementation of [`reperform_and_chain`] after prologue stack-headroom verification.
///
/// # Arguments
/// * `ds` - Executing `*mut CamlDomainState`.
/// * `eff_raw` - Forwarded effect packet `u64` word.
/// * `cont_val` - Suspended inner continuation [`RuntimeValue`].
///
/// # Returns
/// Final value returned after resuming `cont_val`.
///
/// # Safety
/// `ds` must point to the calling thread's valid [`CamlDomainState`].
unsafe fn reperform_and_chain_on_active_segment(
    ds: *mut CamlDomainState,
    eff_raw: u64,
    cont_val: RuntimeValue,
) -> i64 {
    let mut boxed_trap = prepare_reperform_yield(eff_raw, cont_val);
    // SAFETY: `boxed_trap` is heap-pinned across `perform_on_active_fiber`.
    let outer = unsafe {
        catch_caml_exception_in_trap(&raw mut *boxed_trap, || {
            let r = perform_on_active_fiber(ds, eff_raw);
            RuntimeValue::from_raw(r.cast_unsigned())
        })
    };
    drop(boxed_trap);
    let refreshed_ds = ensure_thread_domain_ptr();
    let inner_fid = pop_and_import_reperformed_inner(refreshed_ds);
    match outer {
        ArchCatchOutcome::Returned(rv_raw) => {
            // SAFETY: Resuming migrated/local inner fiber `inner_fid` on freshly reloaded `refreshed_ds`.
            unsafe { drive_fiber_step(refreshed_ds, inner_fid, ResumeCmd::ReturnVal(rv_raw), None) }
        }
        ArchCatchOutcome::Raised(exn_raw) => {
            // SAFETY: Discontinuing migrated/local inner fiber `inner_fid` on freshly reloaded `refreshed_ds`.
            unsafe { drive_fiber_step(refreshed_ds, inner_fid, ResumeCmd::RaiseExn(exn_raw), None) }
        }
    }
}

/// Reads `params[idx]` as `u64` (defaulting to `Val_unit` if out of bounds) without closure captures.
///
/// # Arguments
/// * `params` - Raw signed `i64` parameter slice.
/// * `idx` - Zero-based parameter index.
///
/// # Returns
/// Unsigned 64-bit parameter word.
#[inline]
pub(super) fn prim_arg_u64(params: &[i64], idx: usize) -> u64 {
    params
        .get(idx)
        .copied()
        .unwrap_or(RuntimeValue::UNIT.raw().cast_signed())
        .cast_unsigned()
}

/// Consumes `params[0]` continuation and decodes `ResumeCmd` in an isolated leaf frame so `288` bytes
/// of parameter-parsing locals pop BEFORE `drive_fiber_step` executes on a `2 KiB` fiber.
///
/// # Arguments
/// * `params` - `[cont, fn, arg, ...]`.
///
/// # Returns
/// Triple `(ds, fid, cmd)`.
#[inline(never)]
fn consume_resume_args_leaf(params: &[i64]) -> (*mut CamlDomainState, u64, ResumeCmd) {
    let ds = ensure_thread_domain_ptr();
    let fid = consume_cont_or_raw_fiber(RuntimeValue::from_raw(prim_arg_u64(params, 0)));
    let cmd = ResumeCmd::ApplyFn {
        step_fn: prim_arg_u64(params, 1),
        step_arg: prim_arg_u64(params, 2),
    };
    (ds, fid, cmd)
}

/// Reconstructs `&[i64]` from `(num_args, arg_ptr)` inside leaf handlers after segment chaining.
///
/// # Arguments
/// * `num_args` - Number of `i64` words at `arg_ptr`.
/// * `arg_ptr` - Argument array pointer.
///
/// # Returns
/// Borrowed parameter slice (`&[]` when `num_args <= 0` or `arg_ptr.is_null()`).
///
/// # Safety
/// Caller must guarantee `arg_ptr` exposes `num_args` readable `i64` words when `num_args > 0 && !arg_ptr.is_null()`.
#[inline]
pub(super) unsafe fn raw_params_slice<'a>(num_args: i64, arg_ptr: *const i64) -> &'a [i64] {
    match usize::try_from(num_args) {
        Ok(cnt) if cnt > 0 && !arg_ptr.is_null() => {
            // SAFETY: `arg_ptr` exposes `cnt` readable `i64` words.
            unsafe { core::slice::from_raw_parts(arg_ptr, cnt) }
        }
        _ => &[],
    }
}

/// Dispatch mode for [`ResumePrimDirectSlot`] distinguishing `%resume` from `caml_shallow_continue`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ResumePrimMode {
    /// Standard `%resume` keeping the fiber's existing handler triple.
    Deep,
    /// `caml_shallow_continue` replacing `[retc, exnc, effc]` with `params[3..6]`.
    Shallow,
}

/// Monomorphic parameter packet for `%resume` / `caml_shallow_continue` avoiding generic
/// `CStackClosureSlot` wrapper frames (`saves 96B` on `2 KiB` fibers).
struct ResumePrimDirectSlot {
    /// Number of `i64` words at `arg_ptr`.
    num_args: i64,
    /// Argument array pointer.
    arg_ptr: *const i64,
    /// Deep vs shallow continuation resumption mode.
    mode: ResumePrimMode,
    /// Output slot written on return.
    out: i64,
}

/// Monomorphic trampoline executing `%resume` or `caml_shallow_continue` on the grown fiber segment.
///
/// # Arguments
/// * `raw_slot` - Non-null pointer to [`ResumePrimDirectSlot`].
///
/// # Safety
/// Caller must pass a valid writable [`ResumePrimDirectSlot`].
unsafe fn invoke_resume_prim_direct_slot(raw_slot: *mut u8) {
    // SAFETY: `raw_slot` points to the live `ResumePrimDirectSlot` in `dispatch_resume_prim_leaf`.
    let slot = unsafe {
        &mut *core::ptr::with_exposed_provenance_mut::<ResumePrimDirectSlot>(
            raw_slot.expose_provenance(),
        )
    };
    // SAFETY: Reconstructing parameter slice on the grown segment.
    let params = unsafe { raw_params_slice(slot.num_args, slot.arg_ptr) };
    let (ds, fid, cmd) = consume_resume_args_leaf(params);
    let sh = match slot.mode {
        ResumePrimMode::Shallow => Some([
            prim_arg_u64(params, 3),
            prim_arg_u64(params, 4),
            prim_arg_u64(params, 5),
        ]),
        ResumePrimMode::Deep => None,
    };
    // SAFETY: Resuming consumed fiber `fid` on `ds` with guaranteed `>= 1664`B headroom.
    slot.out = unsafe { drive_fiber_step_on_active_segment(ds, fid, cmd, sh) };
}

/// Leaf handler for `%resume` inside [`dispatch_fiber_stack_prim_by_tag`](super::dispatch_fiber_stack_prim_by_tag), chaining a `2x`
/// segment BEFORE decoding `(num_args, arg_ptr)` so argument decoding executes with `>= 1664`B headroom.
///
/// # Arguments
/// * `num_args` - Number of `i64` words at `arg_ptr`.
/// * `arg_ptr` - Argument array pointer.
///
/// # Returns
/// Handler return value word.
///
/// # Safety
/// Caller must pass `num_args` readable words at `arg_ptr`.
#[inline(never)]
pub(super) unsafe fn dispatch_resume_prim_leaf(num_args: i64, arg_ptr: *const i64) -> i64 {
    let mut slot = ResumePrimDirectSlot {
        num_args,
        arg_ptr,
        mode: ResumePrimMode::Deep,
        out: 1,
    };
    // SAFETY: `slot` lives on this frame across `run_on_chained_fiber_segment_raw`.
    unsafe {
        run_on_chained_fiber_segment_raw(
            1664,
            invoke_resume_prim_direct_slot,
            (&raw mut slot).cast::<u8>(),
        );
    }
    slot.out
}

/// Leaf handler for `caml_shallow_continue` / `caml_shallow_continue_bc`.
///
/// # Arguments
/// * `num_args` - Number of `i64` words at `arg_ptr`.
/// * `arg_ptr` - Argument array pointer.
///
/// # Returns
/// Handler return value word.
///
/// # Safety
/// Caller must pass `num_args` readable words at `arg_ptr`.
#[inline(never)]
pub(super) unsafe fn dispatch_shallow_continue_prim_leaf(
    num_args: i64,
    arg_ptr: *const i64,
) -> i64 {
    let mut slot = ResumePrimDirectSlot {
        num_args,
        arg_ptr,
        mode: ResumePrimMode::Shallow,
        out: 1,
    };
    // SAFETY: `slot` lives on this frame across `run_on_chained_fiber_segment_raw`.
    unsafe {
        run_on_chained_fiber_segment_raw(
            1664,
            invoke_resume_prim_direct_slot,
            (&raw mut slot).cast::<u8>(),
        );
    }
    slot.out
}
