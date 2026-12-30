// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Hardware/WASM fiber entry trampolines, `dispatch_effect_stdlib_prim`, and `run_on_domain_c_stack` worker loop.

#[cfg(not(target_family = "wasm"))]
use crate::arch::raw_switch_stacks;
use crate::arch::{ArchCatchOutcome, HostFiberArchPort, MachineContext, arch_try_call};
use crate::domain::{AbiPtr64, CamlDomainState};
use crate::ffi::runtime_ops::olang_rt_apply1;
#[cfg(not(target_family = "wasm"))]
use crate::ffi::{
    ActiveExnTrap, catch_caml_exception, catch_caml_exception_in_trap, ensure_thread_domain_ptr,
    raise_caml_value_preserving_backtrace, tls_get_domain_ctx,
};
use crate::ffi::{
    ensure_thread_domain_ctx_ptr, or_raise_invalid_arg, raise_raw_bucket_noreturn,
    with_thread_domain,
};
#[cfg(not(target_family = "wasm"))]
use crate::ports::FiberArchPort;
use crate::ports::StackContextId;
use crate::value::RuntimeValue;
#[cfg(not(target_family = "wasm"))]
use olang_error::{OlangError, OlangResult};

#[cfg(not(target_family = "wasm"))]
use super::continuation_table::ChainedStackSegment;
use super::continuation_table::{FiberYieldEvent, ResumeCmd};
use super::gc_fiber_roots::inspect_continuation_callstack;
use super::perform_and_resume::{
    dispatch_resume_prim_leaf, dispatch_shallow_continue_prim_leaf, drive_fiber_step, prim_arg_u64,
    raw_params_slice,
};
#[cfg(not(target_family = "wasm"))]
use super::{DomainFiberEngine, PooledFiberStack, complete_chained_direct_trampoline};
use super::{
    EffDispatchMode, HwFiberKind, ROOT_HW_FIBER_ID, consume_cont_or_raw_fiber,
    create_fiber_continuation, perform_on_active_fiber, reperform_and_chain,
};

/// Unpacked initial fiber activation triplet avoiding `ResumeCmd` enum match frames in [`hw_fiber_trapped_entry`].
struct InitialFiberStep {
    /// Active `*mut CamlDomainState` (`NULL` when returning `fn_or_val` directly without `apply1`).
    ds: *mut CamlDomainState,
    /// Direct unary 0-capture entrypoint when `fn_or_val` is an arity-1 0-capture closure (bypasses `olang_rt_apply1`!).
    direct_fn1: Option<unsafe extern "C" fn(*mut CamlDomainState, i64) -> i64>,
    /// Closure word for `ApplyFn`, or direct return value when `ds.is_null()`.
    fn_or_val: i64,
    /// Initial argument word for `ApplyFn`.
    arg: i64,
}

/// Reads and arms initial activation state for hardware fiber `fid` in an isolated leaf frame,
/// immediately raising if discontinued before first entry (`0` extra locals in [`hw_fiber_trapped_entry`]).
///
/// # Arguments
/// * `fid` - Hardware fiber identifier.
///
/// # Returns
/// [`InitialFiberStep`] ready for direct unary call, `olang_rt_apply1`, or immediate return.
#[inline(never)]
fn begin_hw_fiber_step_flat(fid: u64) -> InitialFiberStep {
    let ctx_ptr = ensure_thread_domain_ctx_ptr();
    // SAFETY: `ctx_ptr` is uniquely owned by the calling OS thread.
    let (ds, cmd) = unsafe {
        let eng = &mut (*ctx_ptr).hw_fibers;
        let _ = eng.fibers.get_mut(fid).map(|slot| slot.started = true);
        (&raw mut *(*ctx_ptr).state, eng.resume_cmd)
    };
    match cmd {
        ResumeCmd::ApplyFn { step_fn, step_arg } => {
            let fn_i64 = step_fn.cast_signed();
            #[cfg(not(target_family = "wasm"))]
            // SAFETY: Decoding unary zero-capture closure code address before entering fiber body.
            let direct_fn1 =
                unsafe { crate::ffi::runtime_ops::decode_unary_zero_cap_code(ds, fn_i64) };
            #[cfg(target_family = "wasm")]
            let direct_fn1 = None;
            InitialFiberStep {
                ds,
                direct_fn1,
                fn_or_val: fn_i64,
                arg: step_arg.cast_signed(),
            }
        }
        ResumeCmd::ReturnVal(v) => InitialFiberStep {
            ds: core::ptr::null_mut(),
            direct_fn1: None,
            fn_or_val: v.cast_signed(),
            arg: 0,
        },
        ResumeCmd::RaiseExn(exn) => {
            // SAFETY: Raising discontinued exception on unstarted fiber stack.
            unsafe { raise_raw_bucket_noreturn(exn) }
        }
    }
}

/// Resolves and installs the heap-pinned `*mut ActiveExnTrap` for hardware fiber `fid_usize` onto
/// `CamlDomainState::exn_handler` in an isolated leaf frame (`0` trap-wrapper frames on `2 KiB` fibers).
///
/// # Arguments
/// * `fid_usize` - Hardware fiber identifier.
///
/// # Returns
/// Non-null `*const MachineContext` of the installed trap landing pad.
#[inline(never)]
fn arm_hw_fiber_entry_trap(fid_usize: usize) -> *const MachineContext {
    let fid = u64::try_from(fid_usize).unwrap_or(1);
    let ctx_ptr = ensure_thread_domain_ctx_ptr();
    // SAFETY: `ctx_ptr` is uniquely owned by the calling OS thread.
    let (ds, eng) = unsafe { (&raw mut *(*ctx_ptr).state, &mut (*ctx_ptr).hw_fibers) };
    eng.fibers.get_mut(fid).map_or(core::ptr::null(), |slot| {
        let trap_ptr = &raw mut *slot.entry_trap;
        // SAFETY: `ds` and `trap_ptr` belong exclusively to this domain/fiber.
        unsafe {
            (*trap_ptr).prev_exn_handler = (*ds).exn_handler;
            (*trap_ptr).saved_local_roots = (*ds).local_roots;
            (*ds).exn_handler = AbiPtr64::from_mut_ptr(trap_ptr.cast::<u8>());
            &raw const (*trap_ptr).ctx
        }
    })
}

/// Checks in an isolated leaf frame whether `fid` is a `Shallow` fiber and, if so, returns
/// `Some((cur_ds, init_thunk))` so `Deep` fibers hold zero `kind`/`init_thunk` locals across `olang_rt_apply1`.
///
/// # Arguments
/// * `fid` - Hardware fiber identifier.
///
/// # Returns
/// `Some((cur_ds, init_thunk))` for `Shallow` fibers, or `None` for `Deep` fibers.
#[inline(never)]
fn query_shallow_fiber_thunk(fid: u64) -> Option<(*mut CamlDomainState, u64)> {
    let ctx_ptr = ensure_thread_domain_ctx_ptr();
    // SAFETY: `ctx_ptr` is uniquely owned by the calling OS thread.
    let (ds, eng) = unsafe { (&raw mut *(*ctx_ptr).state, &mut (*ctx_ptr).hw_fibers) };
    let slot = eng.fibers.get(fid)?;
    if slot.kind == HwFiberKind::Shallow {
        Some((ds, *slot.init_thunk))
    } else {
        None
    }
}

/// Completes optional `Shallow` fiber `init_thunk` invocation after the initial step returns,
/// keeping zero `Shallow` temporaries live on `Deep` fiber stacks during body execution.
///
/// # Arguments
/// * `fid` - Hardware fiber identifier.
/// * `first_v` - Signed result of the initial step.
///
/// # Returns
/// Final `u64` result word of the fiber body.
#[inline(never)]
fn complete_shallow_or_deep_entry(fid: u64, first_v: i64) -> u64 {
    if let Some((cur_ds, thunk)) = query_shallow_fiber_thunk(fid) {
        // SAFETY: Invoking shallow fiber body closure on `cur_ds`.
        (unsafe { olang_rt_apply1(cur_ds, thunk.cast_signed(), first_v) }).cast_unsigned()
    } else {
        first_v.cast_unsigned()
    }
}

/// Direct `extern "C"` body trampoline executed inside [`arch_try_call`] with a `< 64`-byte frame
/// on `2 KiB` (`Dynamic2KiB`) effect fibers.
///
/// # Arguments
/// * `fid_usize` - Hardware fiber identifier.
///
/// # Returns
/// Final `u64` result word of the fiber body.
extern "C" fn hw_fiber_trapped_entry(fid_usize: usize) -> u64 {
    #[cfg(target_pointer_width = "64")]
    let fid = u64::from_ne_bytes(fid_usize.to_ne_bytes());
    #[cfg(target_pointer_width = "32")]
    let fid = u64::from(u32::from_ne_bytes(fid_usize.to_ne_bytes()));
    let step = begin_hw_fiber_step_flat(fid);
    let first_v = if step.ds.is_null() {
        step.fn_or_val
    } else if let Some(f1) = step.direct_fn1 {
        // SAFETY: Direct unary zero-capture call bypassing `olang_rt_apply1` (`saves 112B` on `2 KiB` fibers).
        unsafe { f1(step.ds, step.arg) }
    } else {
        // SAFETY: Executing multi-arg/captured step closure on active fiber stack.
        unsafe { olang_rt_apply1(step.ds, step.fn_or_val, step.arg) }
    };
    complete_shallow_or_deep_entry(fid, first_v)
}

/// Finalizes a completed or raised hardware fiber `fid_usize` in an isolated leaf frame, restoring
/// the enclosing parent's domain state and returning `(arch_ptr, parent_ctx)`.
///
/// # Arguments
/// * `fid_usize` - Exiting hardware fiber identifier.
/// * `outcome` - Captured [`ArchCatchOutcome`].
///
/// # Returns
/// Pair `(arch_ptr, parent_ctx)` identifying the parent context to resume.
#[inline(never)]
fn finish_hw_fiber_body(
    fid_usize: usize,
    outcome: ArchCatchOutcome,
) -> (*const HostFiberArchPort, StackContextId) {
    let fid = u64::try_from(fid_usize).unwrap_or(1);
    let event = match outcome {
        ArchCatchOutcome::Returned(rv_raw) => FiberYieldEvent::Completed(rv_raw),
        ArchCatchOutcome::Raised(exn_raw) => FiberYieldEvent::Raised(exn_raw),
    };
    let ctx_ptr = ensure_thread_domain_ctx_ptr();
    // SAFETY: `ctx_ptr` is uniquely owned by the calling OS thread.
    let (exit_ds, eng) = unsafe { (&raw mut *(*ctx_ptr).state, &mut (*ctx_ptr).hw_fibers) };
    eng.yield_event = event;
    let parent_id = eng
        .fibers
        .get(fid)
        .map_or(ROOT_HW_FIBER_ID, |s| s.parent.unwrap_or(ROOT_HW_FIBER_ID));
    eng.active_fiber = parent_id;
    eng.refresh_active_guard_bounds();
    let p_ctx = eng
        .fibers
        .get(parent_id)
        .map_or(StackContextId(1), |p_slot| {
            // SAFETY: Restoring parent's `exn_handler`, `local_roots`, `fiber_tail_elig`, and `current_stack` on `exit_ds`.
            unsafe {
                (*exit_ds).exn_handler = p_slot.saved_exn_handler;
                (*exit_ds).local_roots = p_slot.saved_local_roots;
                (*exit_ds).fiber_tail_elig = 0;
                (*exit_ds).current_stack = AbiPtr64::from_mut_ptr(
                    core::ptr::with_exposed_provenance_mut::<u8>(p_slot.stack_base),
                );
            }
            p_slot.arch_ctx
        });
    (&raw const *eng.arch, p_ctx)
}

/// Hardware entry function (`FiberEntryFn`) invoked on a newly started fiber's native stack.
///
/// # Arguments
/// * `fid_usize` - Hardware fiber identifier passed via the first register argument.
pub(super) extern "C" fn hw_fiber_entry_trampoline(fid_usize: usize) -> ! {
    let jmp_ctx = arm_hw_fiber_entry_trap(fid_usize).cast_mut();
    // SAFETY: `jmp_ctx` points to `slot.entry_trap.ctx`, heap-pinned for the full lifetime of `fid_usize`.
    let outcome = unsafe { arch_try_call(jmp_ctx, hw_fiber_trapped_entry, fid_usize) };
    let (arch_ptr, parent_ctx) = finish_hw_fiber_body(fid_usize, outcome);
    // SAFETY: `parent_ctx` is a valid suspended parent stack context in `*arch_ptr`.
    unsafe { (*arch_ptr).jump_to_context_noreturn(parent_ctx) }
}

/// Drives a child `WebAssembly` fiber quantum via the startup-synthesized `@__olang_wasm_drive_child_fiber` bridge.
///
/// # Arguments
/// * `fid_usize` - Hardware fiber identifier to enter or rewind.
#[cfg(target_family = "wasm")]
#[unsafe(no_mangle)]
pub extern "C" fn olang_rt_wasm_drive_child_fiber(fid_usize: usize) {
    let jmp_ctx = arm_hw_fiber_entry_trap(fid_usize).cast_mut();
    // SAFETY: `jmp_ctx` points to `slot.entry_trap.ctx` for the lifetime of `fid_usize`.
    let outcome = unsafe { arch_try_call(jmp_ctx, hw_fiber_trapped_entry, fid_usize) };
    let (arch_ptr, parent_ctx) = finish_hw_fiber_body(fid_usize, outcome);
    // SAFETY: `arch_ptr` points to the active domain's `HostFiberArchPort` across normal child completion.
    unsafe { (*arch_ptr).wasm_schedule_completed_parent(parent_ctx) };
}

/// Classifies `prim_bytes` into a compact `1..=5` fiber-stack primitive tag (`0` for non-fiber primitives)
/// on `c_stack` so `olang_rt_stdlib_prim` performs zero `&[u8]` slice matching on `2 KiB` fibers.
///
/// # Arguments
/// * `prim_bytes` - Raw UTF-8 primitive name bytes.
///
/// # Returns
/// `1..=5` for fiber-stack primitives, or `0` for regular `c_stack` primitives.
#[must_use]
pub(in crate::ffi) const fn classify_fiber_stack_prim_tag(prim_bytes: &[u8]) -> u8 {
    match prim_bytes {
        b"%perform" => 1,
        b"%resume" => 2,
        b"caml_shallow_continue" | b"caml_shallow_continue_bc" => 3,
        b"%reperform" => 4,
        b"%raise_with_backtrace" => 5,
        _ => 0,
    }
}

/// Dispatches a pre-classified `1..=5` fiber-stack primitive tag directly on the active fiber stack
/// (`< 64`-byte debug frame on `2 KiB` fibers).
///
/// # Arguments
/// * `tag` - Non-zero tag returned by [`classify_fiber_stack_prim_tag`].
/// * `num_args` - Number of `i64` words at `arg_ptr`.
/// * `arg_ptr` - Argument array pointer.
///
/// # Returns
/// Primitive result word.
///
/// # Safety
/// Caller must pass `num_args` readable `i64` words at `arg_ptr` when `num_args > 0 && !arg_ptr.is_null()`.
#[inline(never)]
pub(in crate::ffi) unsafe fn dispatch_fiber_stack_prim_by_tag(
    tag: u8,
    num_args: i64,
    arg_ptr: *const i64,
) -> i64 {
    let read_arg = |idx: usize| -> u64 {
        // SAFETY: Caller guarantees `(num_args, arg_ptr)` slice preconditions.
        let params = unsafe { raw_params_slice(num_args, arg_ptr) };
        prim_arg_u64(params, idx)
    };
    match tag {
        1 => {
            // SAFETY: Suspending active fiber on `arg 0`.
            unsafe { perform_on_active_fiber(core::ptr::null_mut(), read_arg(0)) }
        }
        2 => {
            // SAFETY: Forwarding `(num_args, arg_ptr)` to `%resume` leaf.
            unsafe { dispatch_resume_prim_leaf(num_args, arg_ptr) }
        }
        3 => {
            // SAFETY: Forwarding `(num_args, arg_ptr)` to `caml_shallow_continue` leaf.
            unsafe { dispatch_shallow_continue_prim_leaf(num_args, arg_ptr) }
        }
        4 => {
            // SAFETY: Forwarding unhandled effect `arg 0` and chaining `arg 1`.
            unsafe {
                reperform_and_chain(
                    core::ptr::null_mut(),
                    read_arg(0),
                    RuntimeValue::from_raw(read_arg(1)),
                )
            }
        }
        _ => {
            crate::ffi::backtrace::handle_raise_with_backtrace(
                RuntimeValue::from_raw(read_arg(0)),
                RuntimeValue::from_raw(read_arg(1)),
            );
        }
    }
}

/// Dispatches non-switching `stdlib/effect.ml` primitives (`caml_alloc_stack`, `caml_continuation_use`,
/// `caml_alloc_shallow_fiber`, `caml_get_continuation_callstack`, `caml_effect_register_exns`).
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// `Some(result_word)` if `prim` is an effect management primitive, else `None`.
pub(in crate::ffi) fn dispatch_effect_stdlib_prim(prim: &str, params: &[i64]) -> Option<i64> {
    let arg_u64 = |idx: usize| -> u64 {
        params
            .get(idx)
            .copied()
            .unwrap_or(RuntimeValue::UNIT.raw().cast_signed())
            .cast_unsigned()
    };
    match prim {
        "caml_effect_register_exns" => Some(RuntimeValue::UNIT.raw().cast_signed()),
        "caml_alloc_stack" => {
            let k = or_raise_invalid_arg(create_fiber_continuation(
                HwFiberKind::Deep,
                EffDispatchMode::TwoArgs,
                [arg_u64(0), arg_u64(1), arg_u64(2)],
                RuntimeValue::UNIT.raw(),
            ));
            Some(k.raw().cast_signed())
        }
        "caml_alloc_shallow_fiber" => {
            let k = or_raise_invalid_arg(create_fiber_continuation(
                HwFiberKind::Shallow,
                EffDispatchMode::TwoArgs,
                [RuntimeValue::UNIT.raw(); 3],
                arg_u64(0),
            ));
            Some(k.raw().cast_signed())
        }
        "caml_continuation_use" => {
            let fid = consume_cont_or_raw_fiber(RuntimeValue::from_raw(arg_u64(0)));
            let fib_i64 = i64::try_from(fid).unwrap_or(1);
            Some(RuntimeValue::from_i64_wrapping(fib_i64).raw().cast_signed())
        }
        "caml_get_continuation_callstack" => {
            Some(inspect_continuation_callstack(arg_u64(0), arg_u64(1)))
        }
        _ => None,
    }
}

/// Helper invoked by `@olang_rt_resume` (`step_fn == Val_unit` returns `arg`, else applies `step_fn(arg)`).
///
/// # Arguments
/// * `ds` - Executing `*mut CamlDomainState`.
/// * `cont_or_fib` - Raw `Cont_tag` or `raw_fiber` word.
/// * `fn_val` - Optional step closure word (`UNIT` for direct value resume).
/// * `arg_val` - Resumption value word.
///
/// # Returns
/// Handler return value word.
///
/// # Safety
/// `ds` must point to the calling thread's valid [`CamlDomainState`].
pub(in crate::ffi) unsafe fn resume_from_compiler_op(
    ds: *mut CamlDomainState,
    cont_or_fib: i64,
    fn_val: i64,
    arg_val: i64,
) -> i64 {
    let fid = consume_cont_or_raw_fiber(RuntimeValue::from_raw(cont_or_fib.cast_unsigned()));
    let fn_u = fn_val.cast_unsigned();
    let is_shallow = with_thread_domain(|tctx| {
        tctx.hw_fibers
            .fibers
            .get(fid)
            .is_some_and(|s| s.kind == HwFiberKind::Shallow)
    });
    if is_shallow && fn_u != RuntimeValue::UNIT.raw() {
        let sh = [RuntimeValue::UNIT.raw(), RuntimeValue::UNIT.raw(), fn_u];
        // SAFETY: Resuming shallow fiber from standalone IR op.
        return unsafe {
            drive_fiber_step(
                ds,
                fid,
                ResumeCmd::ReturnVal(arg_val.cast_unsigned()),
                Some(sh),
            )
        };
    }
    let cmd = if fn_u == RuntimeValue::UNIT.raw() {
        ResumeCmd::ReturnVal(arg_val.cast_unsigned())
    } else {
        ResumeCmd::ApplyFn {
            step_fn: fn_u,
            step_arg: arg_val.cast_unsigned(),
        }
    };
    // SAFETY: Resuming deep fiber `fid`.
    unsafe { drive_fiber_step(ds, fid, cmd, None) }
}

/// Helper invoked by `@olang_rt_discontinue`.
///
/// # Arguments
/// * `ds` - Executing `*mut CamlDomainState`.
/// * `cont_or_fib` - Raw `Cont_tag` or `raw_fiber` word.
/// * `exn_val` - Exception packet word raised inside the discontinued fiber.
///
/// # Returns
/// Handler return value word.
///
/// # Safety
/// `ds` must point to the calling thread's valid [`CamlDomainState`].
pub(in crate::ffi) unsafe fn discontinue_from_compiler_op(
    ds: *mut CamlDomainState,
    cont_or_fib: i64,
    exn_val: i64,
) -> i64 {
    let fid = consume_cont_or_raw_fiber(RuntimeValue::from_raw(cont_or_fib.cast_unsigned()));
    // SAFETY: Discontinuing `fid` with `exn_val`.
    unsafe { drive_fiber_step(ds, fid, ResumeCmd::RaiseExn(exn_val.cast_unsigned()), None) }
}

/// Stack-pinned invocation slot bridging [`run_on_domain_c_stack`] to monomorphic [`run_on_domain_c_stack_raw`].
pub(super) struct CStackClosureSlot<F, R> {
    /// Closure consumed once inside [`invoke_c_stack_slot`].
    pub(super) func: core::mem::ManuallyDrop<F>,
    /// Output written upon normal return from `func`.
    pub(super) out: core::mem::MaybeUninit<R>,
}

/// Zero-branch trampoline invoking `CStackClosureSlot::func` and storing its return value into `out`.
///
/// # Arguments
/// * `raw` - Non-null pointer to an initialized [`CStackClosureSlot<F, R>`].
///
/// # Safety
/// Caller must ensure `raw` points to a live [`CStackClosureSlot<F, R>`] whose `func` has not yet been taken.
pub(super) unsafe fn invoke_c_stack_slot<F: FnOnce() -> R, R>(raw: *mut u8) {
    // SAFETY: `raw` points to the stack-pinned `CStackClosureSlot<F, R>` in `run_on_domain_c_stack`.
    let slot = unsafe {
        &mut *core::ptr::with_exposed_provenance_mut::<CStackClosureSlot<F, R>>(
            raw.expose_provenance(),
        )
    };
    // SAFETY: `slot.func` is initialized and taken at most once.
    let f = unsafe { core::mem::ManuallyDrop::take(&mut slot.func) };
    let _ = slot.out.write(f());
}

/// Monomorphic C-stack activation packet passed across `switch_stacks` onto `HwFiberKind::CStack`.
#[cfg(not(target_family = "wasm"))]
pub(super) struct CStackExecPacket {
    /// Function pointer executing the C/runtime closure.
    pub(super) trampoline: unsafe fn(*mut u8),
    /// Erased pointer to [`CStackClosureSlot`].
    pub(super) ctx_ptr: *mut u8,
    /// Calling `2 KiB` fiber identifier.
    pub(super) caller_fid: u64,
    /// `true` when executed on a secondary worker from `idle_c_workers` (`false` for `fast_c_mc`).
    pub(super) recycle_to_idle: bool,
    /// Caller fiber's `*mut MachineContext` at switch entry.
    pub(super) fast_caller_mc: *mut MachineContext,
    /// Executing C-stack worker's `*mut MachineContext`.
    pub(super) fast_c_mc: *mut MachineContext,
    /// Saved `CamlDomainState::current_stack` restored upon return.
    pub(super) prev_cur_stk: AbiPtr64<u8>,
    /// Saved `CamlDomainState::c_stack` restored upon return.
    pub(super) prev_c_stk: AbiPtr64<u8>,
    /// Outcomes captured by `catch_caml_exception` on the `64 KiB` C stack.
    pub(super) outcome: ArchCatchOutcome,
}

// SAFETY: `CStackExecPacket` is paired 1-to-1 with a single domain's primary C-stack worker and accessed only on that domain thread.

#[cfg(not(target_family = "wasm"))]
unsafe impl Send for CStackExecPacket {}

#[cfg(not(target_family = "wasm"))]
impl CStackExecPacket {
    /// Creates a zeroed placeholder [`CStackExecPacket`] stored in [`DomainFiberEngine::fast_c_packet`].
    ///
    /// # Returns
    /// Idle [`CStackExecPacket`].
    pub(super) fn empty() -> Self {
        Self {
            trampoline: complete_chained_direct_trampoline,
            ctx_ptr: core::ptr::null_mut(),
            caller_fid: ROOT_HW_FIBER_ID,
            recycle_to_idle: false,
            fast_caller_mc: core::ptr::null_mut(),
            fast_c_mc: core::ptr::null_mut(),
            prev_cur_stk: AbiPtr64::null(),
            prev_c_stk: AbiPtr64::null(),
            outcome: ArchCatchOutcome::Returned(RuntimeValue::UNIT.raw()),
        }
    }
}

/// Persistent coroutine worker loop executing C FFI calls and runtime slow paths on a reusable
/// `64 KiB` `HwFiberKind::CStack` segment without per-call `mmap` or `BTreeMap` churn.
///
/// # Arguments
/// * `c_fid_usize` - Persistent `HwFiberKind::CStack` fiber identifier (`>= 1`).
#[cfg(not(target_family = "wasm"))]
pub(super) extern "C" fn persistent_c_stack_worker_loop(c_fid_usize: usize) -> ! {
    let c_fid = u64::try_from(c_fid_usize).unwrap_or(1);
    loop {
        let pkt_addr = with_thread_domain(|tctx| tctx.hw_fibers.pending_c_pkt_addr);
        let pkt_ptr = core::ptr::with_exposed_provenance_mut::<CStackExecPacket>(pkt_addr);
        // SAFETY: `pkt_ptr` points to the paused `caller_fid` stack frame (or `fast_c_packet`) across `raw_switch_stacks`.
        let (caller_fid, recycle_to_idle, fast_caller_mc, fast_c_mc) = unsafe {
            (
                (*pkt_ptr).caller_fid,
                (*pkt_ptr).recycle_to_idle,
                (*pkt_ptr).fast_caller_mc,
                (*pkt_ptr).fast_c_mc,
            )
        };
        let enter_ds = ensure_thread_domain_ptr();
        with_thread_domain(|tctx| {
            let eng = &mut tctx.hw_fibers;
            let _ = eng.fibers.get_mut(caller_fid).map(|caller_slot| unsafe {
                // SAFETY: Saving caller fiber's `exn_handler` and `local_roots` on `64 KiB` C stack.
                caller_slot.saved_exn_handler = (*enter_ds).exn_handler;
                caller_slot.saved_local_roots = (*enter_ds).local_roots;
            });
            let c_base_addr = eng.fibers.get_mut(c_fid).map_or(0, |c_slot| {
                c_slot.parent = Some(caller_fid);
                c_slot.stack_base
            });
            // SAFETY: Updating `CamlDomainState::{current_stack, c_stack}` for C-stack execution.
            unsafe {
                (*pkt_ptr).prev_cur_stk = (*enter_ds).current_stack;
                (*pkt_ptr).prev_c_stk = (*enter_ds).c_stack;
                let c_ptr = AbiPtr64::from_mut_ptr(core::ptr::with_exposed_provenance_mut::<u8>(
                    c_base_addr,
                ));
                (*enter_ds).current_stack = c_ptr;
                (*enter_ds).c_stack = c_ptr;
            }
            eng.active_fiber = c_fid;
            eng.refresh_active_guard_bounds();
        });

        // SAFETY: `pkt_ptr` points to the paused `caller_fid` stack frame across `raw_switch_stacks`.
        let outcome = catch_caml_exception(|| unsafe {
            ((*pkt_ptr).trampoline)((*pkt_ptr).ctx_ptr);
            RuntimeValue::UNIT
        });
        // SAFETY: Writing `outcome` back to `caller_fid`'s pinned `CStackExecPacket`.
        unsafe { (*pkt_ptr).outcome = outcome };

        let exit_ds = ensure_thread_domain_ptr();
        with_thread_domain(|tctx| {
            let eng = &mut tctx.hw_fibers;
            let _ = eng.fibers.get_mut(c_fid).map(|s| s.parent = None);
            if recycle_to_idle {
                eng.idle_c_workers.push((c_fid, fast_c_mc));
            } else {
                eng.fast_c_mc = fast_c_mc;
            }
            eng.active_fiber = caller_fid;
            eng.refresh_active_guard_bounds();
            let _ = eng.fibers.get(caller_fid).map(|c_slot| unsafe {
                eng.arch.clear_paused_context(c_slot.arch_ctx);
                // SAFETY: Restoring caller fiber's `exn_handler`, `local_roots`, `current_stack`, and `c_stack`.
                (*exit_ds).exn_handler = c_slot.saved_exn_handler;
                (*exit_ds).local_roots = c_slot.saved_local_roots;
                (*exit_ds).current_stack = (*pkt_ptr).prev_cur_stk;
                (*exit_ds).c_stack = (*pkt_ptr).prev_c_stk;
            });
        });
        // SAFETY: Switching directly from `fast_c_mc` back to `fast_caller_mc`.
        unsafe { raw_switch_stacks(fast_c_mc, fast_caller_mc) };
    }
}

/// Switches execution onto a pooled `64 KiB` domain C stack (`CamlDomainState::c_stack`) whenever
/// the calling thread is currently running on a `2 KiB` (`Deep`/`Shallow`) effect fiber.
///
/// # Arguments
/// * `trampoline` - Monomorphic callback reading `ctx_ptr`.
/// * `ctx_ptr` - Erased pointer to [`CStackClosureSlot`].
///
/// # Safety
/// Caller must ensure `trampoline(ctx_ptr)` is valid to invoke once.
#[cfg(target_family = "wasm")]
pub(super) unsafe fn run_on_domain_c_stack_raw(trampoline: unsafe fn(*mut u8), ctx_ptr: *mut u8) {
    // SAFETY: WebAssembly uses single-threaded linear memory without MMU `2 KiB` guard pages.
    unsafe { trampoline(ctx_ptr) };
}

/// Cold fallback spawning an overflow `64 KiB` C-stack worker while running on an outer `64 KiB` C stack.
///
/// # Arguments
/// * `eng` - Active [`DomainFiberEngine`].
///
/// # Returns
/// Newly spawned `(c_fid, c_mc_ptr)` pair.
#[cfg(not(target_family = "wasm"))]
#[cold]
#[inline(never)]
pub(super) fn cold_spawn_c_worker_or_raise(
    eng: &mut DomainFiberEngine,
) -> (u64, *mut MachineContext) {
    or_raise_invalid_arg(eng.spawn_persistent_c_worker())
}

/// Cold fallback re-raising an exception caught on `CamlDomainState::c_stack` back onto the calling fiber.
///
/// # Arguments
/// * `exn_raw` - Raw 64-bit OCaml exception packet word.
#[cfg(not(target_family = "wasm"))]
#[cold]
#[inline(never)]
pub(super) fn cold_reraise_c_stack_exn(exn_raw: u64) -> ! {
    raise_caml_value_preserving_backtrace(RuntimeValue::from_raw(exn_raw))
}

/// Cold nested C-stack switch path used only when the primary `fast_c_worker` is already active in a
/// re-entrant callback (`< 96`-byte leaf frame using direct [`raw_switch_stacks`] with zero `BTreeMap`/`RwLock` calls!).
///
/// # Arguments
/// * `raw_tctx` - Non-null `*mut ThreadDomainContext` of the calling thread.
/// * `trampoline` - Monomorphic callback reading `ctx_ptr`.
/// * `ctx_ptr` - Erased pointer to [`CStackClosureSlot`].
///
/// # Safety
/// Caller must ensure `raw_tctx` belongs to the calling thread and `trampoline(ctx_ptr)` is valid once.
#[cfg(not(target_family = "wasm"))]
#[cold]
#[inline(never)]
unsafe fn run_on_domain_c_stack_slow(
    raw_tctx: *mut crate::ffi::ThreadDomainContext,
    trampoline: unsafe fn(*mut u8),
    ctx_ptr: *mut u8,
) {
    // SAFETY: `raw_tctx` is uniquely owned by the calling OS thread; `prepare_drive_switch` pre-warmed `idle_c_workers`.
    let (caller_mc, c_mc, caller_fid) = unsafe {
        let eng = &mut (*raw_tctx).hw_fibers;
        let (_c_fid, mc) = eng
            .idle_c_workers
            .pop()
            .unwrap_or((ROOT_HW_FIBER_ID, core::ptr::null_mut()));
        (eng.active_mc_ptr, mc, eng.active_fiber)
    };
    let mut packet = CStackExecPacket {
        trampoline,
        ctx_ptr,
        caller_fid,
        recycle_to_idle: true,
        fast_caller_mc: caller_mc,
        fast_c_mc: c_mc,
        prev_cur_stk: AbiPtr64::null(),
        prev_c_stk: AbiPtr64::null(),
        outcome: ArchCatchOutcome::Returned(RuntimeValue::UNIT.raw()),
    };
    // SAFETY: Publishing stack-pinned `packet` and switching directly onto secondary `64 KiB` `c_mc`.
    unsafe {
        (*raw_tctx).hw_fibers.pending_c_pkt_addr = (&raw mut packet).expose_provenance();
        raw_switch_stacks(caller_mc, c_mc);
    }
    if let ArchCatchOutcome::Raised(exn_raw) = packet.outcome {
        cold_reraise_c_stack_exn(exn_raw);
    }
}

/// Switches execution onto a pooled `64 KiB` domain C stack using an already-resolved `raw_tctx`
/// (`0` redundant `tls_get_domain_ctx` frames on `2 KiB` fibers!).
///
/// # Arguments
/// * `raw_tctx` - Calling thread's `*mut ThreadDomainContext` (may be `NULL`).
/// * `trampoline` - Monomorphic callback reading `ctx_ptr`.
/// * `ctx_ptr` - Erased pointer to [`CStackClosureSlot`].
///
/// # Safety
/// Caller must ensure `raw_tctx` came from `tls_get_domain_ctx()` on this thread and `trampoline(ctx_ptr)` is valid once.
#[cfg(not(target_family = "wasm"))]
pub(super) unsafe fn run_on_domain_c_stack_with_tctx(
    raw_tctx: *mut crate::ffi::ThreadDomainContext,
    trampoline: unsafe fn(*mut u8),
    ctx_ptr: *mut u8,
) {
    if raw_tctx.is_null() {
        // SAFETY: Unattached OS thread is on its multi-MiB root stack; run directly.
        unsafe { trampoline(ctx_ptr) };
        return;
    }
    // SAFETY: `raw_tctx` is the calling thread's live `ThreadDomainContext` in TLS (`1`-word plain read).
    unsafe {
        if (*raw_tctx).hw_fibers.active_effect_base == 0 {
            trampoline(ctx_ptr);
            return;
        }
        let eng = &mut (*raw_tctx).hw_fibers;
        let caller_mc = eng.active_mc_ptr;
        let c_mc = eng.fast_c_mc;
        if !c_mc.is_null() {
            eng.fast_c_mc = core::ptr::null_mut();
            eng.fast_c_packet.trampoline = trampoline;
            eng.fast_c_packet.ctx_ptr = ctx_ptr;
            eng.fast_c_packet.caller_fid = eng.active_fiber;
            eng.fast_c_packet.fast_caller_mc = caller_mc;
            eng.fast_c_packet.fast_c_mc = c_mc;
            eng.fast_c_packet.outcome = ArchCatchOutcome::Returned(1);
            eng.pending_c_pkt_addr = (&raw mut eng.fast_c_packet).expose_provenance();
            raw_switch_stacks(caller_mc, c_mc);
            if let ArchCatchOutcome::Raised(exn_raw) = (*raw_tctx).hw_fibers.fast_c_packet.outcome {
                cold_reraise_c_stack_exn(exn_raw);
            }
            return;
        }
        run_on_domain_c_stack_slow(raw_tctx, trampoline, ctx_ptr);
    }
}

/// Switches execution onto a pooled `64 KiB` domain C stack (`CamlDomainState::c_stack`) whenever
/// the calling thread is currently running on a `2 KiB` (`Deep`/`Shallow`) effect fiber.
///
/// # Arguments
/// * `trampoline` - Monomorphic callback reading `ctx_ptr`.
/// * `ctx_ptr` - Erased pointer to [`CStackClosureSlot`].
///
/// # Safety
/// Caller must ensure `trampoline(ctx_ptr)` is valid to invoke once.
#[cfg(not(target_family = "wasm"))]
pub(super) unsafe fn run_on_domain_c_stack_raw(trampoline: unsafe fn(*mut u8), ctx_ptr: *mut u8) {
    let raw_tctx = tls_get_domain_ctx();
    // SAFETY: Forwarding resolved TLS context pointer.
    unsafe { run_on_domain_c_stack_with_tctx(raw_tctx, trampoline, ctx_ptr) };
}

/// Executes `body` on the domain's pooled `64 KiB` C stack (`CamlDomainState::c_stack`) when called
/// from a `2 KiB` effect fiber, or in place when already on the OS root stack or `CStack`.
///
/// # Arguments
/// * `body` - C FFI or runtime slow-path closure to execute with full `64 KiB` stack headroom.
///
/// # Returns
/// Return value of `body` (propagating any raised OCaml exception back onto the calling fiber).
#[inline(never)]
pub(in crate::ffi) fn run_on_domain_c_stack<R, F: FnOnce() -> R>(body: F) -> R {
    let mut slot = CStackClosureSlot {
        func: core::mem::ManuallyDrop::new(body),
        out: core::mem::MaybeUninit::uninit(),
    };
    // SAFETY: `slot` lives on the caller stack until `run_on_domain_c_stack_raw` returns or unwinds.
    unsafe {
        run_on_domain_c_stack_raw(invoke_c_stack_slot::<F, R>, (&raw mut slot).cast::<u8>());
        slot.out.assume_init()
    }
}

/// Invocation packet passed across `switch_stacks` onto a dynamically grown chained fiber segment.
#[cfg(not(target_family = "wasm"))]
pub(super) struct ChainedCallPacket {
    /// Owning hardware fiber ID (`>= 1`).
    pub(super) fid: u64,
    /// Heap-pinned `*mut ActiveExnTrap` pre-allocated on `c_stack` (`0` stack bytes on the grown segment).
    pub(super) trap_ptr: *mut ActiveExnTrap,
    /// Monomorphic trampoline invoking [`CStackClosureSlot`].
    pub(super) trampoline: unsafe fn(*mut u8),
    /// Erased pointer to [`CStackClosureSlot`].
    pub(super) ctx_ptr: *mut u8,
    /// Captured `ArchCatchOutcome` (`Returned` or `Raised`) from the grown segment.
    pub(super) outcome: ArchCatchOutcome,
    /// Departing grown segment `PooledFiberStack` to recycle once back on the outer segment.
    pub(super) finished_seg: Option<PooledFiberStack>,
    /// Departing grown segment `StackContextId` to destroy once back on the outer segment.
    pub(super) finished_ctx: StackContextId,
}

/// Restores `fid`'s outer segment metadata in an isolated leaf frame after a chained segment completes.
///
/// # Arguments
/// * `fid` - Active hardware fiber identifier.
///
/// # Returns
/// Tuple `(arch_ptr, outer_ctx, fin_seg, fin_ctx)`.
#[cfg(not(target_family = "wasm"))]
#[inline(never)]
fn finish_chained_segment_body(
    fid: u64,
) -> (
    *const HostFiberArchPort,
    StackContextId,
    Option<PooledFiberStack>,
    StackContextId,
) {
    let exit_ds = ensure_thread_domain_ptr();
    with_thread_domain(|tctx| {
        let eng = &mut tctx.hw_fibers;
        let restored = eng.fibers.get_mut(fid).and_then(|slot| {
            let outer = slot.chained_segments.pop()?;
            let prev_seg = slot.pooled_stack.replace(outer.stack);
            let prev_ctx = core::mem::replace(&mut slot.arch_ctx, outer.arch_ctx);
            slot.stack_base = outer.stack_base;
            slot.stack_top = outer.stack_top;
            // SAFETY: Updating `CamlDomainState::current_stack` back to the outer segment.
            unsafe {
                (*exit_ds).current_stack = AbiPtr64::from_mut_ptr(
                    core::ptr::with_exposed_provenance_mut::<u8>(outer.stack_base),
                );
            }
            Some((outer.arch_ctx, prev_seg, prev_ctx))
        });
        eng.refresh_active_guard_bounds();
        let (o_ctx, f_seg, f_ctx) =
            restored.unwrap_or((StackContextId(1), None, StackContextId(0)));
        (&raw const *eng.arch, o_ctx, f_seg, f_ctx)
    })
}

/// Entry trampoline executed on a newly chained `2x` fiber stack segment (`2 KiB -> 4 KiB -> 8 KiB -> ...`).
///
/// # Arguments
/// * `packet_addr` - Exposed provenance address of [`ChainedCallPacket`] on the paused outer segment.
#[cfg(not(target_family = "wasm"))]
extern "C" fn chained_segment_entry_trampoline(packet_addr: usize) -> ! {
    let pkt_ptr = core::ptr::with_exposed_provenance_mut::<ChainedCallPacket>(packet_addr);
    // SAFETY: `pkt_ptr` points to the virtual address of `ChainedCallPacket` on the paused outer `mmap` segment.
    let (fid, trap_ptr, tramp, ctx_ptr) = unsafe {
        (
            (*pkt_ptr).fid,
            (*pkt_ptr).trap_ptr,
            (*pkt_ptr).trampoline,
            (*pkt_ptr).ctx_ptr,
        )
    };
    // SAFETY: `trap_ptr` was heap-allocated on `c_stack` for this segment invocation.
    let outcome = unsafe {
        catch_caml_exception_in_trap(trap_ptr, || {
            tramp(ctx_ptr);
            RuntimeValue::UNIT
        })
    };
    let (arch_ptr, outer_ctx, fin_seg, fin_ctx) = finish_chained_segment_body(fid);
    // SAFETY: Publishing `outcome` and departing segment handles back to the outer segment's `ChainedCallPacket`.
    unsafe {
        (*pkt_ptr).outcome = outcome;
        (*pkt_ptr).finished_seg = fin_seg;
        (*pkt_ptr).finished_ctx = fin_ctx;
        (*arch_ptr).jump_to_context_noreturn(outer_ctx)
    }
}

/// Maps and installs a `2x` grown segment onto `eng` for `target_fid` while already on `c_stack`.
///
/// # Arguments
/// * `eng` - Active [`DomainFiberEngine`].
/// * `ds` - Active `*mut CamlDomainState`.
/// * `target_fid` - Low-headroom hardware fiber identifier.
/// * `next_bytes` - Target grown usable segment byte size.
/// * `trampoline` - Monomorphic callback reading `ctx_ptr`.
/// * `ctx_ptr` - Erased pointer to [`CStackClosureSlot`].
///
/// # Returns
/// Triple `(pkt_ptr, outer_mc, new_mc)`.
///
/// # Errors
/// Returns [`OlangError`] if mapping or context initialization fails.
#[cfg(not(target_family = "wasm"))]
pub(super) fn build_and_link_chained_segment(
    eng: &mut DomainFiberEngine,
    ds: *mut CamlDomainState,
    target_fid: u64,
    next_bytes: usize,
    trampoline: unsafe fn(*mut u8),
    ctx_ptr: *mut u8,
) -> OlangResult<(
    *mut ChainedCallPacket,
    *mut MachineContext,
    *const MachineContext,
)> {
    let new_seg = eng.stack_pool.map_sized_segment(next_bytes)?;
    let trap_box = ActiveExnTrap::zeroed_boxed();
    let mut pkt_box = Box::new(ChainedCallPacket {
        fid: target_fid,
        trap_ptr: core::ptr::null_mut(),
        trampoline,
        ctx_ptr,
        outcome: ArchCatchOutcome::Returned(RuntimeValue::UNIT.raw()),
        finished_seg: None,
        finished_ctx: StackContextId(0),
    });
    let pkt_addr = (&raw mut *pkt_box).expose_provenance();
    let tramp: extern "C" fn(usize) -> ! = chained_segment_entry_trampoline;
    let new_ctx = eng.arch.init_stack_context(
        new_seg.usable_base_ptr(),
        new_seg.usable_byte_len(),
        tramp,
        pkt_addr,
    )?;
    let outer_ctx = eng
        .fibers
        .get_mut(target_fid)
        .and_then(|slot| {
            let prev_stk = slot.pooled_stack.replace(new_seg)?;
            let prev_ctx = core::mem::replace(&mut slot.arch_ctx, new_ctx);
            let prev_base = core::mem::replace(&mut slot.stack_base, new_seg.usable_base_addr());
            let prev_top = core::mem::replace(&mut slot.stack_top, new_seg.stack_top_aligned16());
            slot.chained_segments.push(ChainedStackSegment {
                stack: prev_stk,
                arch_ctx: prev_ctx,
                exported_mc: None,
                stack_base: prev_base,
                stack_top: prev_top,
            });
            Some(prev_ctx)
        })
        .unwrap_or(StackContextId(0));
    let Some((outer_mc, new_mc)) = eng.arch.try_lookup_switch_ptrs_fast(outer_ctx, new_ctx) else {
        let _ = eng.arch.destroy_context(new_ctx);
        // SAFETY: `new_seg` was not attached to any live fiber when `outer_ctx` is missing.
        let _ = unsafe { eng.stack_pool.recycle(new_seg) };
        return Err(OlangError::RuntimeFault {
            subsystem: "fiber-chain",
            reason: String::from("missing chained segment MachineContext"),
        });
    };
    pkt_box.trap_ptr = Box::into_raw(trap_box);
    let pkt_ptr = Box::into_raw(pkt_box);
    // SAFETY: Updating both `(*ds).current_stack` and the C-stack packet's `prev_cur_stk` restore slot.
    unsafe {
        let new_cur_stk = AbiPtr64::from_mut_ptr(new_seg.usable_base_ptr());
        (*ds).current_stack = new_cur_stk;
        let pkt_c =
            core::ptr::with_exposed_provenance_mut::<CStackExecPacket>(eng.pending_c_pkt_addr);
        let _ = pkt_c.as_mut().map(|p| p.prev_cur_stk = new_cur_stk);
    }
    Ok((pkt_ptr, outer_mc, new_mc))
}
