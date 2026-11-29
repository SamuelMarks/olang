// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Native hardware-coroutine fiber engine for `Effect.Deep`, `Effect.Shallow`, and OCaml 5.3 `effect` arms.
//!
//! Executes every child fiber on a lazy demand-paged `mmap` native stack via [`HostFiberArchPort`](crate::arch::HostFiberArchPort),
//! isolating `CamlDomainState::{exn_handler, local_roots}` across switches, scanning suspended
//! fiber frames during minor/major GC, and releasing unreachable continuations on major sweep.

use std::collections::{BTreeMap, BTreeSet};

use olang_error::{OlangError, OlangResult};
use olang_types::ocaml_abi::{BlockTag, OcamlInt63, Wosize};

use crate::arch::{ArchCatchOutcome, HostFiberArchPort};
use crate::domain::{CamlDomainState, CamlRootsBlock};
use crate::ports::{ArenaRegion, FiberArchPort, HostMemoryPort, OsMemoryPort, StackContextId};
use crate::value::{CONT_TAG_BYTE, RuntimeValue};

use super::{
    alloc_exn_packet_named, caml_callback2, catch_caml_exception, ensure_thread_domain_ptr,
    or_raise_invalid_arg, raise_raw_bucket_noreturn, runtime_ops::olang_rt_apply1,
    with_global_inner, with_thread_domain, write_block_words_unchecked,
};

/// Virtual `mmap` stack size per hardware fiber (`128 MiB`, demand-paged by OS kernel for `100,000+` frames).
const HW_FIBER_STACK_BYTES: usize = 128 * 1024 * 1024;

/// Root fiber identifier representing the OS thread's initial call stack.
const ROOT_HW_FIBER_ID: u64 = 0;

/// Sentinel stored in `Field(k, 0)` once a one-shot continuation `k` has been consumed.
const CONSUMED_CONT_SENTINEL: i64 = -1;

/// GC scan triple returned for a suspended continuation (`(stack_range, handler_slots, saved_local_roots)`).
pub(super) type ContinuationGcScan = (Option<(usize, usize)>, Vec<*mut u64>, *mut CamlRootsBlock);

/// Distinguishes deep vs shallow handler lifetime on a managed hardware fiber.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HwFiberKind {
    /// OS thread root stack (`id == 0`).
    Root,
    /// Deep handler fiber preserving `[retc, exnc, effc]` across resumptions.
    Deep,
    /// Shallow handler fiber installing fresh `[retc, exnc, effc]` on each single-step resume.
    Shallow,
}

/// Calling convention expected by a fiber's `effc` closure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum EffDispatchMode {
    /// Two curried arguments `effc eff k` (`stdlib/effect.ml`).
    TwoArgs,
    /// Single 2-tuple argument `effc (eff, k)` (`@olang_rt_alloc_stack` for OCaml 5.3 `effect` arms).
    TuplePair,
}

/// Command delivered into a fiber upon initial start or resumption at `%perform`.
#[derive(Clone, Copy, Debug)]
enum ResumeCmd {
    /// Evaluate `step_fn(step_arg)` on the resumed fiber stack (`stdlib/effect.ml` `%resume`).
    ApplyFn {
        /// Step closure (`Fun.id`, `raise`, or initial body function).
        step_fn: u64,
        /// Argument word passed to `step_fn`.
        step_arg: u64,
    },
    /// Return raw OCaml `value` directly from `%perform`.
    ReturnVal(u64),
    /// Raise raw OCaml exception packet directly at `%perform` (`discontinue`).
    RaiseExn(u64),
}

/// Outcome delivered from a child fiber back to its parent handler stack.
#[derive(Clone, Copy, Debug)]
enum FiberYieldEvent {
    /// Child fiber returned normal OCaml `value`.
    Completed(u64),
    /// Child fiber terminated with uncaught OCaml exception packet.
    Raised(u64),
    /// Child fiber suspended at `%perform(eff)`.
    Performed(u64),
}

/// Per-fiber state tracked by [`DomainFiberEngine`].
struct HwFiberSlot {
    /// Architecture stack context handle in [`HostFiberArchPort`].
    arch_ctx: StackContextId,
    /// Backing `mmap` stack region (`None` for `ROOT_HW_FIBER_ID`).
    arena: Option<ArenaRegion>,
    /// Lowest mapped stack byte address (`0` for root).
    stack_base: usize,
    /// Highest valid stack byte address (initial `sp` at fiber or thread entry).
    stack_top: usize,
    /// Enclosing parent fiber (`Some` while running, `None` when detached in a continuation).
    parent: Option<u64>,
    /// Root / Deep / Shallow classification.
    kind: HwFiberKind,
    /// Calling convention of `handlers[2]` (`effc`).
    eff_mode: EffDispatchMode,
    /// GC-rooted `[retc, exnc, effc]` closures (`Box` ensures stable slot addresses for GC).
    handlers: Box<[u64; 3]>,
    /// GC-rooted initial body closure for `Shallow` fibers (`Box` ensures stable slot address).
    init_thunk: Box<u64>,
    /// Whether this fiber has already begun executing on its native stack.
    started: bool,
    /// Saved `CamlDomainState::exn_handler` while this fiber is not `active_fiber`.
    saved_exn_handler: *mut u8,
    /// Saved `CamlDomainState::local_roots` while this fiber is not `active_fiber`.
    saved_local_roots: *mut CamlRootsBlock,
}

// SAFETY: `HwFiberSlot` raw pointers belong exclusively to the owning `ThreadDomainContext` thread.
unsafe impl Send for HwFiberSlot {}

/// Per-domain hardware coroutine scheduler, continuation table, and stack-root provider.
pub(super) struct DomainFiberEngine {
    /// Real `aarch64` / `x86_64` context switcher (`Box` gives stable address across switches).
    arch: Box<HostFiberArchPort>,
    /// Currently executing hardware fiber identifier (`0` on domain root stack).
    active_fiber: u64,
    /// Monotonic fiber identifier counter (`>= 1`).
    next_fiber_id: u64,
    /// Monotonic continuation token counter (`>= 1`).
    next_cont_id: i64,
    /// Live fiber table keyed by fiber ID.
    fibers: BTreeMap<u64, HwFiberSlot>,
    /// Unconsumed one-shot continuations mapping `cont_id -> fiber_id`.
    continuations: BTreeMap<i64, u64>,
    /// Mailbox holding the pending [`ResumeCmd`] across `switch_stacks`.
    resume_cmd: ResumeCmd,
    /// Mailbox holding the child [`FiberYieldEvent`] across `switch_stacks`.
    yield_event: FiberYieldEvent,
}

impl DomainFiberEngine {
    /// Creates a new [`DomainFiberEngine`] anchored to `root_stack_top` on the owning OS thread.
    ///
    /// # Arguments
    /// * `root_stack_top` - Approximate top-of-stack address of the OS thread's entry frame.
    ///
    /// # Returns
    /// Initialized [`DomainFiberEngine`].
    #[must_use]
    pub(super) fn new(root_stack_top: usize) -> Self {
        let arch = Box::new(HostFiberArchPort::new());
        let root_ctx = arch.create_root_context().unwrap_or(StackContextId(1));
        let mut fibers = BTreeMap::new();
        fibers.insert(
            ROOT_HW_FIBER_ID,
            HwFiberSlot {
                arch_ctx: root_ctx,
                arena: None,
                stack_base: 0,
                stack_top: root_stack_top,
                parent: None,
                kind: HwFiberKind::Root,
                eff_mode: EffDispatchMode::TwoArgs,
                handlers: Box::new([RuntimeValue::UNIT.raw(); 3]),
                init_thunk: Box::new(RuntimeValue::UNIT.raw()),
                started: true,
                saved_exn_handler: core::ptr::null_mut(),
                saved_local_roots: core::ptr::null_mut(),
            },
        );
        Self {
            arch,
            active_fiber: ROOT_HW_FIBER_ID,
            next_fiber_id: 1,
            next_cont_id: 1,
            fibers,
            continuations: BTreeMap::new(),
            resume_cmd: ResumeCmd::ReturnVal(RuntimeValue::UNIT.raw()),
            yield_event: FiberYieldEvent::Completed(RuntimeValue::UNIT.raw()),
        }
    }

    /// Updates the root stack top if `candidate_top` lies higher on the downward-growing thread stack.
    ///
    /// # Arguments
    /// * `candidate_top` - Observed caller stack frame address.
    pub(super) fn update_root_stack_top(&mut self, candidate_top: usize) {
        if self.active_fiber == ROOT_HW_FIBER_ID
            && let Some(root) = self.fibers.get_mut(&ROOT_HW_FIBER_ID)
            && candidate_top > root.stack_top
        {
            root.stack_top = candidate_top;
        }
    }

    /// Returns `(low_sp, high_top)` native stack bounds for the currently executing fiber,
    /// plus `(saved_sp, stack_top)` for all attached parent-handler fibers.
    ///
    /// # Arguments
    /// * `current_sp` - Active stack pointer of the running fiber.
    ///
    /// # Returns
    /// Tuple `(stack_ranges, handler_root_slots, saved_local_root_chains)`.
    pub(super) fn active_and_parent_gc_scan_data(
        &mut self,
        current_sp: usize,
    ) -> (Vec<(usize, usize)>, Vec<*mut u64>, Vec<*mut CamlRootsBlock>) {
        let mut ranges = Vec::new();
        let mut handler_slots = Vec::new();
        let mut local_chains = Vec::new();

        let mut cur_opt = Some(self.active_fiber);
        let mut is_active = true;
        while let Some(fid) = cur_opt {
            let Some(slot) = self.fibers.get_mut(&fid) else {
                break;
            };
            let sp = if is_active {
                current_sp
            } else {
                local_chains.push(slot.saved_local_roots);
                self.arch.saved_sp(slot.arch_ctx).unwrap_or(0)
            };
            is_active = false;
            if sp != 0 && slot.stack_top > sp && (slot.stack_base == 0 || sp >= slot.stack_base) {
                ranges.push((sp, slot.stack_top));
            }
            let h_ptr = slot.handlers.as_mut_ptr();
            // SAFETY: `slot.handlers` is a heap-pinned `[u64; 3]` array.
            unsafe {
                handler_slots.push(h_ptr);
                handler_slots.push(h_ptr.add(1));
                handler_slots.push(h_ptr.add(2));
            }
            handler_slots.push(&raw mut *slot.init_thunk);
            cur_opt = slot.parent;
        }
        (ranges, handler_slots, local_chains)
    }

    /// Returns native stack range, handler closure slots, and saved `CAMLparam` chain for a
    /// suspended continuation `cont_id`, if still unconsumed.
    ///
    /// # Arguments
    /// * `cont_id` - Monotonic continuation identifier stored inside `Cont_tag`.
    ///
    /// # Returns
    /// `Some((stack_range, handler_slots, saved_local_roots))` when `cont_id` is live.
    pub(super) fn continuation_gc_scan_data(&mut self, cont_id: i64) -> Option<ContinuationGcScan> {
        let fid = *self.continuations.get(&cont_id)?;
        let slot = self.fibers.get_mut(&fid)?;
        let range = if slot.started {
            self.arch.saved_sp(slot.arch_ctx).and_then(|sp| {
                (sp >= slot.stack_base && sp < slot.stack_top).then_some((sp, slot.stack_top))
            })
        } else {
            None
        };
        let h_ptr = slot.handlers.as_mut_ptr();
        // SAFETY: `slot.handlers` is a heap-pinned `[u64; 3]`.
        let slots = unsafe { vec![h_ptr, h_ptr.add(1), h_ptr.add(2), &raw mut *slot.init_thunk] };
        Some((range, slots, slot.saved_local_roots))
    }

    /// Collects GC scan data across ALL unconsumed continuations for minor GC promotion.
    pub(super) fn all_continuations_minor_scan_data(
        &mut self,
    ) -> (Vec<(usize, usize)>, Vec<*mut u64>, Vec<*mut CamlRootsBlock>) {
        let ids: Vec<i64> = self.continuations.keys().copied().collect();
        let mut ranges = Vec::new();
        let mut slots = Vec::new();
        let mut chains = Vec::new();
        for cid in ids {
            if let Some((r_opt, s_vec, l_chain)) = self.continuation_gc_scan_data(cid) {
                if let Some(r) = r_opt {
                    ranges.push(r);
                }
                slots.extend(s_vec);
                if !l_chain.is_null() {
                    chains.push(l_chain);
                }
            }
        }
        (ranges, slots, chains)
    }

    /// Destroys every unconsumed continuation NOT in `live_cont_ids` after major GC marking.
    ///
    /// # Arguments
    /// * `live_cont_ids` - Set of continuation IDs marked reachable during major GC.
    pub(super) fn sweep_unreachable_continuations(&mut self, live_cont_ids: &BTreeSet<i64>) {
        let dead_conts: Vec<i64> = self
            .continuations
            .keys()
            .copied()
            .filter(|cid| !live_cont_ids.contains(cid))
            .collect();
        for cid in dead_conts {
            if let Some(fid) = self.continuations.remove(&cid) {
                self.destroy_fiber_slot(fid);
            }
        }
    }

    /// Releases the native stack arena and architecture context for `fid` (`fid != 0`).
    ///
    /// # Arguments
    /// * `fid` - Hardware fiber identifier (`0` is ignored).
    fn destroy_fiber_slot(&mut self, fid: u64) {
        if fid == ROOT_HW_FIBER_ID {
            return;
        }
        if let Some(slot) = self.fibers.remove(&fid) {
            let _ = self.arch.destroy_context(slot.arch_ctx);
            if let Some(arena) = slot.arena {
                // SAFETY: `arena` is no longer referenced by any live execution context.
                let _ = unsafe { HostMemoryPort.release_arena(arena) };
            }
        }
    }
}

impl Drop for DomainFiberEngine {
    fn drop(&mut self) {
        let fids: Vec<u64> = self.fibers.keys().copied().collect();
        for fid in fids {
            self.destroy_fiber_slot(fid);
        }
        let _ = self.arch.destroy_context(StackContextId(1));
    }
}

/// Allocates a 1-word `Cont_tag` (`245`) block in `MajorHeap` wrapping `cont_id`.
///
/// # Arguments
/// * `cont_id` - Continuation table identifier.
///
/// # Returns
/// Allocated `Cont_tag` [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError`] if `MajorHeap` allocation fails.
fn alloc_cont_block(cont_id: i64) -> OlangResult<RuntimeValue> {
    let one = Wosize::new(1)?;
    let tagged = RuntimeValue::from_i64_wrapping(cont_id).raw();
    with_global_inner(|inner| {
        inner
            .major_heap
            .alloc_shr(one, BlockTag::Structured(CONT_TAG_BYTE), tagged, None)
    })
}

/// Allocates a fresh Deep or Shallow hardware fiber and returns its `Cont_tag` [`RuntimeValue`].
///
/// # Arguments
/// * `kind` - [`HwFiberKind`] (`Deep` or `Shallow`).
/// * `eff_mode` - [`EffDispatchMode`] governing `effc` invocation ABI.
/// * `handlers` - `[retc, exnc, effc]` raw closure words.
/// * `init_thunk` - Initial `unit -> 'a` closure for `Shallow` fibers (`UNIT` for `Deep`).
///
/// # Returns
/// Fresh `Cont_tag` [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError`] on `mmap` stack or `MajorHeap` allocation failure.
pub(super) fn create_fiber_continuation(
    kind: HwFiberKind,
    eff_mode: EffDispatchMode,
    handlers: [u64; 3],
    init_thunk: u64,
) -> OlangResult<RuntimeValue> {
    let cont_id = with_thread_domain(|tctx| -> OlangResult<i64> {
        let eng = &mut tctx.hw_fibers;
        let fid = eng.next_fiber_id;
        eng.next_fiber_id = eng.next_fiber_id.saturating_add(1);
        let arena = HostMemoryPort.allocate_arena(HW_FIBER_STACK_BYTES, 4096)?;
        let fid_usize = usize::try_from(fid).unwrap_or(0);
        let arch_ctx = match eng.arch.init_stack_context(
            arena.base_ptr(),
            arena.byte_len(),
            hw_fiber_entry_trampoline,
            fid_usize,
        ) {
            Ok(c) => c,
            Err(err) => {
                // SAFETY: `arena` was just allocated and context initialization failed.
                let _ = unsafe { HostMemoryPort.release_arena(arena) };
                return Err(err);
            }
        };
        let base_addr = arena.base_ptr().addr();
        let top_addr = base_addr.saturating_add(arena.byte_len()) & !15_usize;
        eng.fibers.insert(
            fid,
            HwFiberSlot {
                arch_ctx,
                arena: Some(arena),
                stack_base: base_addr,
                stack_top: top_addr,
                parent: None,
                kind,
                eff_mode,
                handlers: Box::new(handlers),
                init_thunk: Box::new(init_thunk),
                started: false,
                saved_exn_handler: core::ptr::null_mut(),
                saved_local_roots: core::ptr::null_mut(),
            },
        );
        let cid = eng.next_cont_id;
        eng.next_cont_id = eng.next_cont_id.saturating_add(1);
        eng.continuations.insert(cid, fid);
        Ok(cid)
    })?;
    alloc_cont_block(cont_id)
}

/// Consumes a one-shot `Cont_tag` block (or already-extracted tagged `raw_fiber`), raising
/// `Effect.Continuation_already_resumed` if already consumed.
///
/// # Arguments
/// * `cont_or_fib` - `Cont_tag` block or tagged raw fiber ID [`RuntimeValue`].
///
/// # Returns
/// Consumed hardware fiber identifier (`fid >= 1`).
pub(super) fn consume_cont_or_raw_fiber(cont_or_fib: RuntimeValue) -> u64 {
    if cont_or_fib.is_immediate() {
        let raw_id = cont_or_fib.to_int63().map_or(-1, OcamlInt63::raw);
        if raw_id <= 0 {
            raise_continuation_already_resumed();
        }
        return u64::try_from(raw_id).unwrap_or(1);
    }
    // SAFETY: `cont_or_fib` is a live `Cont_tag` heap block.
    let cid = or_raise_invalid_arg(unsafe { cont_or_fib.read_field(0) })
        .to_int63()
        .map_or(CONSUMED_CONT_SENTINEL, OcamlInt63::raw);
    if cid == CONSUMED_CONT_SENTINEL {
        raise_continuation_already_resumed();
    }
    let sentinel_word = RuntimeValue::from_i64_wrapping(CONSUMED_CONT_SENTINEL).raw();
    if let Ok(ptr) = cont_or_fib.as_block_ptr() {
        // SAFETY: Overwriting `Field(k, 0)` with immediate sentinel `-1`.
        unsafe { ptr.write(sentinel_word) };
    }
    let fid_opt = with_thread_domain(|tctx| tctx.hw_fibers.continuations.remove(&cid));
    let Some(fid) = fid_opt else {
        raise_continuation_already_resumed();
    };
    fid
}

/// Raises `Effect.Continuation_already_resumed` across the active exception trap (`-> !`).
fn raise_continuation_already_resumed() -> ! {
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

/// Hardware entry function (`FiberEntryFn`) invoked on a newly started fiber's `32 MiB` native stack.
///
/// # Arguments
/// * `fid_usize` - Hardware fiber identifier passed via the first register argument.
extern "C" fn hw_fiber_entry_trampoline(fid_usize: usize) -> ! {
    let fid = u64::try_from(fid_usize).unwrap_or(1);
    let ds = ensure_thread_domain_ptr();
    let (kind, init_thunk, cmd) = with_thread_domain(|tctx| {
        let eng = &mut tctx.hw_fibers;
        let cmd = eng.resume_cmd;
        if let Some(slot) = eng.fibers.get_mut(&fid) {
            slot.started = true;
            (slot.kind, *slot.init_thunk, cmd)
        } else {
            (HwFiberKind::Deep, RuntimeValue::UNIT.raw(), cmd)
        }
    });

    let outcome = catch_caml_exception(|| {
        // SAFETY: Running on `fid`'s dedicated native stack with isolated `exn_handler`.
        let first_v = unsafe { eval_resume_cmd(ds, cmd) };
        let final_v = if kind == HwFiberKind::Shallow {
            let refreshed_thunk = with_thread_domain(|tctx| {
                tctx.hw_fibers
                    .fibers
                    .get(&fid)
                    .map_or(init_thunk, |s| *s.init_thunk)
            });
            // SAFETY: Invoking shallow fiber body closure with initial input `first_v`.
            (unsafe { olang_rt_apply1(ds, refreshed_thunk.cast_signed(), first_v.cast_signed()) })
                .cast_unsigned()
        } else {
            first_v
        };
        RuntimeValue::from_raw(final_v)
    });

    let event = match outcome {
        ArchCatchOutcome::Returned(rv_raw) => FiberYieldEvent::Completed(rv_raw),
        ArchCatchOutcome::Raised(exn_raw) => FiberYieldEvent::Raised(exn_raw),
    };

    let (arch_ptr, parent_ctx) = with_thread_domain(|tctx| {
        let eng = &mut tctx.hw_fibers;
        eng.yield_event = event;
        let parent_id = eng
            .fibers
            .get(&fid)
            .and_then(|s| s.parent)
            .unwrap_or(ROOT_HW_FIBER_ID);
        eng.active_fiber = parent_id;
        if let Some(p_slot) = eng.fibers.get(&parent_id) {
            // SAFETY: Restoring parent's `exn_handler` and `local_roots` before jumping to parent stack.
            unsafe {
                (*ds).exn_handler = p_slot.saved_exn_handler;
                (*ds).local_roots = p_slot.saved_local_roots;
            }
            (&raw const *eng.arch, p_slot.arch_ctx)
        } else {
            (&raw const *eng.arch, StackContextId(1))
        }
    });

    // SAFETY: `parent_ctx` is a valid suspended parent stack context in `*arch_ptr`.
    unsafe { (*arch_ptr).jump_to_context_noreturn(parent_ctx) }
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
    handlers: [u64; 3],
    eff_mode: EffDispatchMode,
) -> i64 {
    match event {
        FiberYieldEvent::Completed(val_raw) => {
            if RuntimeValue::from_raw(handlers[0]).is_immediate() {
                return val_raw.cast_signed();
            }
            // SAFETY: Calling `retc(val)` on parent stack after releasing child stack.
            unsafe { olang_rt_apply1(ds, handlers[0].cast_signed(), val_raw.cast_signed()) }
        }
        FiberYieldEvent::Raised(exn_raw) => {
            if RuntimeValue::from_raw(handlers[1]).is_immediate() {
                // SAFETY: Re-raising unhandled fiber exception onto parent stack.
                unsafe { raise_raw_bucket_noreturn(exn_raw) };
            }
            // SAFETY: Calling `exnc(exn)` on parent stack after releasing child stack.
            unsafe { olang_rt_apply1(ds, handlers[1].cast_signed(), exn_raw.cast_signed()) }
        }
        FiberYieldEvent::Performed(eff_raw) => {
            let cid = with_thread_domain(|tctx| {
                let eng = &mut tctx.hw_fibers;
                let cid = eng.next_cont_id;
                eng.next_cont_id = eng.next_cont_id.saturating_add(1);
                eng.continuations.insert(cid, child_fid);
                cid
            });
            let k_blk = or_raise_invalid_arg(alloc_cont_block(cid));
            if RuntimeValue::from_raw(handlers[2]).is_immediate() {
                return k_blk.raw().cast_signed();
            }
            match eff_mode {
                EffDispatchMode::TwoArgs => {
                    // SAFETY: Calling `effc eff k_blk` (2 curried args).
                    let res = unsafe {
                        caml_callback2(
                            isize::from_ne_bytes(handlers[2].to_ne_bytes()),
                            isize::from_ne_bytes(eff_raw.to_ne_bytes()),
                            isize::from_ne_bytes(k_blk.raw().to_ne_bytes()),
                        )
                    };
                    i64::from_ne_bytes(res.to_ne_bytes())
                }
                EffDispatchMode::TuplePair => {
                    let two = or_raise_invalid_arg(Wosize::new(2));
                    let pair = or_raise_invalid_arg(with_global_inner(|inner| {
                        inner.major_heap.alloc_shr(
                            two,
                            BlockTag::Structured(0),
                            RuntimeValue::UNIT.raw(),
                            None,
                        )
                    }));
                    // SAFETY: Writing `(eff_raw, k_blk)` into freshly allocated 2-tuple.
                    unsafe { write_block_words_unchecked(pair, &[eff_raw, k_blk.raw()]) };
                    // SAFETY: Calling `effc (eff_raw, k_blk)`.
                    unsafe {
                        olang_rt_apply1(ds, handlers[2].cast_signed(), pair.raw().cast_signed())
                    }
                }
            }
        }
    }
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
unsafe fn drive_fiber_step(
    ds: *mut CamlDomainState,
    child_fid: u64,
    cmd: ResumeCmd,
    shallow_handlers: Option<[u64; 3]>,
) -> i64 {
    let frame_anchor: u64 = 0;
    let anchor_addr = (&raw const frame_anchor).addr();
    let switch_pair = with_thread_domain(
        |tctx| -> OlangResult<(*const HostFiberArchPort, StackContextId, StackContextId)> {
            let eng = &mut tctx.hw_fibers;
            eng.update_root_stack_top(anchor_addr);
            let caller_id = eng.active_fiber;
            let caller_ctx = {
                let caller_slot =
                    eng.fibers
                        .get_mut(&caller_id)
                        .ok_or_else(|| OlangError::RuntimeFault {
                            subsystem: "fiber",
                            reason: format!("unknown caller fiber {caller_id}"),
                        })?;
                // SAFETY: Saving caller's `exn_handler` and `local_roots` before entering `child_fid`.
                unsafe {
                    caller_slot.saved_exn_handler = (*ds).exn_handler;
                    caller_slot.saved_local_roots = (*ds).local_roots;
                }
                caller_slot.arch_ctx
            };
            let child_slot =
                eng.fibers
                    .get_mut(&child_fid)
                    .ok_or_else(|| OlangError::RuntimeFault {
                        subsystem: "fiber",
                        reason: format!("unknown child fiber {child_fid}"),
                    })?;
            if let Some(sh) = shallow_handlers {
                *child_slot.handlers = sh;
            }
            child_slot.parent = Some(caller_id);
            // SAFETY: Installing `child_fid`'s saved `exn_handler` and `local_roots`.
            unsafe {
                (*ds).exn_handler = child_slot.saved_exn_handler;
                (*ds).local_roots = child_slot.saved_local_roots;
            }
            let child_ctx = child_slot.arch_ctx;
            eng.resume_cmd = cmd;
            eng.active_fiber = child_fid;
            Ok((&raw const *eng.arch, caller_ctx, child_ctx))
        },
    );
    let (arch_ptr, caller_ctx, child_ctx) = or_raise_invalid_arg(switch_pair);

    // SAFETY: Switching from `caller_ctx` to `child_ctx` with no live `&mut ThreadDomainContext` borrow.
    or_raise_invalid_arg(unsafe { (*arch_ptr).switch_stacks(caller_ctx, child_ctx) });

    let (event, handlers, eff_mode) = with_thread_domain(|tctx| {
        let eng = &mut tctx.hw_fibers;
        let ev = eng.yield_event;
        let (h, mode) = eng.fibers.get_mut(&child_fid).map_or(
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
            eng.destroy_fiber_slot(child_fid);
        }
        (ev, h, mode)
    });
    // SAFETY: Invoking `retc`/`exnc`/`effc` on parent stack.
    unsafe { dispatch_parent_yield_event(ds, child_fid, event, handlers, eff_mode) }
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
pub(super) unsafe fn runstack_from_compiler_op(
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
pub(super) unsafe fn perform_on_active_fiber(ds: *mut CamlDomainState, eff_raw: u64) -> i64 {
    let switch_opt = with_thread_domain(
        |tctx| -> Option<(*const HostFiberArchPort, StackContextId, StackContextId)> {
            let eng = &mut tctx.hw_fibers;
            let cur_id = eng.active_fiber;
            if cur_id == ROOT_HW_FIBER_ID {
                return None;
            }
            let parent_id = eng.fibers.get(&cur_id).and_then(|s| s.parent)?;
            let cur_ctx = {
                let cur_slot = eng.fibers.get_mut(&cur_id)?;
                // SAFETY: Saving child's `exn_handler` and `local_roots` before yielding to parent.
                unsafe {
                    cur_slot.saved_exn_handler = (*ds).exn_handler;
                    cur_slot.saved_local_roots = (*ds).local_roots;
                }
                cur_slot.arch_ctx
            };
            let parent_ctx = {
                let p_slot = eng.fibers.get(&parent_id)?;
                // SAFETY: Restoring parent's `exn_handler` and `local_roots`.
                unsafe {
                    (*ds).exn_handler = p_slot.saved_exn_handler;
                    (*ds).local_roots = p_slot.saved_local_roots;
                }
                p_slot.arch_ctx
            };
            eng.yield_event = FiberYieldEvent::Performed(eff_raw);
            eng.active_fiber = parent_id;
            Some((&raw const *eng.arch, cur_ctx, parent_ctx))
        },
    );

    let Some((arch_ptr, cur_ctx, parent_ctx)) = switch_opt else {
        raise_unhandled_effect(eff_raw);
    };

    // SAFETY: Switching from child `cur_ctx` back to `parent_ctx`; resumes here on `continue` / `discontinue`.
    or_raise_invalid_arg(unsafe { (*arch_ptr).switch_stacks(cur_ctx, parent_ctx) });

    let cmd = with_thread_domain(|tctx| tctx.hw_fibers.resume_cmd);
    // SAFETY: Evaluating resumption command (`ApplyFn` / `ReturnVal` / `RaiseExn`) on resumed child stack.
    (unsafe { eval_resume_cmd(ds, cmd) }).cast_signed()
}

/// Forwards an unhandled effect `eff_raw` from a handler stack to the enclosing handler, then
/// resumes or discontinues `cont_val` with the outer handler's response (`%reperform`).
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
pub(super) unsafe fn reperform_and_chain(
    ds: *mut CamlDomainState,
    eff_raw: u64,
    cont_val: RuntimeValue,
) -> i64 {
    let fid = consume_cont_or_raw_fiber(cont_val);
    let outer = catch_caml_exception(|| {
        // SAFETY: Performing `eff_raw` to enclosing handler on current stack.
        let r = unsafe { perform_on_active_fiber(ds, eff_raw) };
        RuntimeValue::from_raw(r.cast_unsigned())
    });
    match outer {
        ArchCatchOutcome::Returned(rv_raw) => {
            // SAFETY: Resuming child fiber `fid` with value `rv_raw` delivered by outer handler.
            unsafe { drive_fiber_step(ds, fid, ResumeCmd::ReturnVal(rv_raw), None) }
        }
        ArchCatchOutcome::Raised(exn_raw) => {
            // SAFETY: Discontinuing child fiber `fid` with `exn_raw`.
            unsafe { drive_fiber_step(ds, fid, ResumeCmd::RaiseExn(exn_raw), None) }
        }
    }
}

/// Dispatches `stdlib/effect.ml` primitives (`caml_alloc_stack`, `caml_continuation_use`, `%resume`,
/// `%perform`, `%reperform`, `caml_alloc_shallow_fiber`, `caml_shallow_continue`, etc.).
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// `Some(result_word)` if `prim` is an effect primitive, else `None`.
pub(super) fn dispatch_effect_stdlib_prim(prim: &str, params: &[i64]) -> Option<i64> {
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
        "%resume" => {
            let ds = ensure_thread_domain_ptr();
            let fid = consume_cont_or_raw_fiber(RuntimeValue::from_raw(arg_u64(0)));
            let cmd = ResumeCmd::ApplyFn {
                step_fn: arg_u64(1),
                step_arg: arg_u64(2),
            };
            // SAFETY: Resuming consumed deep fiber `fid` on `ds`.
            Some(unsafe { drive_fiber_step(ds, fid, cmd, None) })
        }
        "caml_shallow_continue" | "caml_shallow_continue_bc" => {
            let ds = ensure_thread_domain_ptr();
            let fid = consume_cont_or_raw_fiber(RuntimeValue::from_raw(arg_u64(0)));
            let cmd = ResumeCmd::ApplyFn {
                step_fn: arg_u64(1),
                step_arg: arg_u64(2),
            };
            let sh = [arg_u64(3), arg_u64(4), arg_u64(5)];
            // SAFETY: Resuming consumed shallow fiber `fid` with fresh handlers `sh`.
            Some(unsafe { drive_fiber_step(ds, fid, cmd, Some(sh)) })
        }
        "%perform" => {
            let ds = ensure_thread_domain_ptr();
            // SAFETY: Suspending active fiber on `params[0]`.
            Some(unsafe { perform_on_active_fiber(ds, arg_u64(0)) })
        }
        "%reperform" => {
            let ds = ensure_thread_domain_ptr();
            // SAFETY: Forwarding unhandled effect `params[0]` and chaining `params[1]`.
            Some(unsafe { reperform_and_chain(ds, arg_u64(0), RuntimeValue::from_raw(arg_u64(1))) })
        }
        "caml_get_continuation_callstack" => Some(
            RuntimeValue::atom(BlockTag::Structured(0))
                .raw()
                .cast_signed(),
        ),
        "%raise_with_backtrace" => {
            // SAFETY: Raising `params[0]` across active trap.
            unsafe { raise_raw_bucket_noreturn(arg_u64(0)) }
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
pub(super) unsafe fn resume_from_compiler_op(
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
            .get(&fid)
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
pub(super) unsafe fn discontinue_from_compiler_op(
    ds: *mut CamlDomainState,
    cont_or_fib: i64,
    exn_val: i64,
) -> i64 {
    let fid = consume_cont_or_raw_fiber(RuntimeValue::from_raw(cont_or_fib.cast_unsigned()));
    // SAFETY: Discontinuing `fid` with `exn_val`.
    unsafe { drive_fiber_step(ds, fid, ResumeCmd::RaiseExn(exn_val.cast_unsigned()), None) }
}
