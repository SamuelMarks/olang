// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `HwFiberKind`, `EffDispatchMode`, `ResumeCmd`, `ChainedStackSegment`, `ChainedInnerFiber`, and continuation handle tables.

use crate::arch::HostFiberArchPort;
#[cfg(not(target_family = "wasm"))]
use crate::arch::MachineContext;
use crate::domain::{AbiPtr64, CamlDomainState, CamlRootsBlock, DomainId};
use crate::ffi::{
    ActiveExnTrap, ensure_thread_domain_ptr, or_raise_invalid_arg, with_global_inner,
    with_thread_domain,
};
use crate::fiber::{ClaimedByTargetDomain, SuspendedFiber, Unclaimed};
use crate::ports::{FiberArchPort, HostMemoryPort, StackContextId};
use crate::value::{CONT_TAG_BYTE, RuntimeValue};
use olang_error::OlangResult;
use olang_types::ocaml_abi::{BlockTag, OcamlInt63, Wosize};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
#[cfg(not(target_family = "wasm"))]
use std::sync::{Mutex, OnceLock};

#[cfg(not(target_family = "wasm"))]
use super::gc_fiber_roots::{export_slot_chained_contexts, import_slot_chained_contexts};
#[cfg(not(target_family = "wasm"))]
use super::host_vm_page_bytes;
#[cfg(not(target_family = "wasm"))]
use super::perform_and_resume::NativePerformSwitchPlan;
use super::perform_and_resume::raise_continuation_already_resumed;
use super::trampolines_and_prims::hw_fiber_entry_trampoline;
#[cfg(not(target_family = "wasm"))]
use super::trampolines_and_prims::{
    CStackExecPacket, ChainedCallPacket, persistent_c_stack_worker_loop,
};
use super::{
    CONSUMED_CONT_SENTINEL, DEFAULT_FIBER_POOL_CAPACITY, FiberGuardMode, FiberSegmentSizing,
    FiberStackPool, FiberStackPoolStats, NEXT_GLOBAL_CONT_ID, NEXT_GLOBAL_FIBER_ID,
    PooledFiberStack, ROOT_HW_FIBER_ID, run_on_domain_c_stack,
};

/// GC scan triple returned for a suspended continuation (`(stack_ranges, handler_slots, saved_local_root_chains)`).
pub(in crate::ffi) type ContinuationGcScan =
    (Vec<(usize, usize)>, Vec<*mut u64>, Vec<*mut CamlRootsBlock>);

/// Distinguishes root, deep/shallow effect fibers, and the per-domain `64 KiB` C FFI execution stack.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::ffi) enum HwFiberKind {
    /// OS thread root stack (`id == 0`).
    Root,
    /// Deep handler fiber preserving `[retc, exnc, effc]` across resumptions.
    Deep,
    /// Shallow handler fiber installing fresh `[retc, exnc, effc]` on each single-step resume.
    Shallow,
    /// Dedicated `64 KiB` domain C stack (`CamlDomainState::c_stack`) isolating C FFI frames from `2 KiB` fibers.
    CStack,
}

/// Calling convention expected by a fiber's `effc` closure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::ffi) enum EffDispatchMode {
    /// Two curried arguments `effc eff k` (`stdlib/effect.ml`).
    TwoArgs,
    /// Single 2-tuple argument `effc (eff, k)` (`@olang_rt_alloc_stack` for OCaml 5.3 `effect` arms).
    TuplePair,
}

/// Command delivered into a fiber upon initial start or resumption at `%perform`.
#[derive(Clone, Copy, Debug)]
pub(super) enum ResumeCmd {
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
pub(super) enum FiberYieldEvent {
    /// Child fiber returned normal OCaml `value`.
    Completed(u64),
    /// Child fiber terminated with uncaught OCaml exception packet.
    Raised(u64),
    /// Child fiber suspended at `%perform(eff)`.
    Performed(u64),
}

/// Paused outer segment link inside a dynamically grown chained fiber stack (`2 KiB -> 4 KiB -> 8 KiB -> ...`).
pub(super) struct ChainedStackSegment {
    /// Backing pooled/mapped stack segment of the paused outer frame range.
    #[cfg(not(target_family = "wasm"))]
    pub(super) stack: PooledFiberStack,
    /// Architecture stack context ID while attached to an active domain (`StackContextId(0)` while exported).
    pub(super) arch_ctx: StackContextId,
    /// Heap-pinned exported [`MachineContext`] snapshot while detached inside the global continuation table.
    #[cfg(not(target_family = "wasm"))]
    pub(super) exported_mc: Option<Box<MachineContext>>,
    /// Lowest writable byte address of `stack`.
    pub(super) stack_base: usize,
    /// Highest writable 16-byte-aligned top address of `stack`.
    pub(super) stack_top: usize,
}

/// Detached inner `%reperform` continuation link owned inside an outer fiber's `FiberParentChain`.
pub(super) struct ChainedInnerFiber {
    /// Globally unique hardware fiber identifier (`>= 1`).
    pub(super) fid: u64,
    /// Compile-time phantom-typestate token tracking cross-domain migration of this inner link.
    pub(super) typestate: SuspendedFiber<Unclaimed>,
    /// Heap-pinned exported [`MachineContext`] snapshot on native targets.
    #[cfg(not(target_family = "wasm"))]
    pub(super) machine_ctx: Box<MachineContext>,
    /// Detached [`HwFiberSlot`] (which may itself carry nested `reperform_chain` and `chained_segments`).
    pub(super) slot: HwFiberSlot,
}

/// Per-fiber state tracked by [`DomainFiberEngine`].
pub(super) struct HwFiberSlot {
    /// Architecture stack context handle in [`HostFiberArchPort`].
    pub(super) arch_ctx: StackContextId,
    /// Backing pooled stack segment (`None` for `ROOT_HW_FIBER_ID`).
    pub(super) pooled_stack: Option<PooledFiberStack>,
    /// Lowest mapped stack byte address (`0` for root).
    pub(super) stack_base: usize,
    /// Highest valid stack byte address (initial `sp` at fiber or thread entry).
    pub(super) stack_top: usize,
    /// Enclosing parent fiber (`Some` while running, `None` when detached in a continuation).
    pub(super) parent: Option<u64>,
    /// Root / Deep / Shallow / `CStack` classification.
    pub(super) kind: HwFiberKind,
    /// Calling convention of `handlers[2]` (`effc`).
    pub(super) eff_mode: EffDispatchMode,
    /// GC-rooted `[retc, exnc, effc]` closures (`Box` ensures stable slot addresses for GC).
    pub(super) handlers: Box<[u64; 3]>,
    /// GC-rooted initial body closure for `Shallow` fibers (`Box` ensures stable slot address).
    pub(super) init_thunk: Box<u64>,
    /// Whether this fiber has already begun executing on its native stack.
    pub(super) started: bool,
    /// Saved `CamlDomainState::exn_handler` while this fiber is not `active_fiber`.
    pub(super) saved_exn_handler: AbiPtr64<u8>,
    /// Saved `CamlDomainState::local_roots` while this fiber is not `active_fiber`.
    pub(super) saved_local_roots: AbiPtr64<CamlRootsBlock>,
    /// Heap-pinned outer exception trap pre-allocated on `c_stack` so `2 KiB` fiber entry allocates zero bytes.
    pub(super) entry_trap: Box<ActiveExnTrap>,
    /// Dynamically grown outer stack segments paused below the currently executing segment.
    pub(super) chained_segments: Vec<ChainedStackSegment>,
    /// Explicit `FiberParentChain` owning inner `%reperform` continuations across GC sweep and domain migration.
    pub(super) reperform_chain: Vec<ChainedInnerFiber>,
    /// Claimed cross-domain continuation typestate witness validated upon TLS `%domain` reload.
    pub(super) lifecycle: SuspendedFiber<ClaimedByTargetDomain>,
}

// SAFETY: `HwFiberSlot` raw pointers belong exclusively to the active owning domain or synchronized global continuation table.

unsafe impl Send for HwFiberSlot {}

impl HwFiberSlot {
    /// Computes total allocated stack bytes across this fiber's current segment and all `chained_segments`.
    ///
    /// # Returns
    /// Cumulative usable byte capacity across all segments of this fiber.
    #[cfg(not(target_family = "wasm"))]
    #[must_use]
    pub(super) fn total_allocated_chain_bytes(&self) -> usize {
        let cur = self.stack_top.saturating_sub(self.stack_base);
        self.chained_segments.iter().fold(cur, |acc, seg| {
            acc.saturating_add(seg.stack_top.saturating_sub(seg.stack_base))
        })
    }
}

/// Cross-domain suspended continuation record owned by the global continuation registry while unconsumed.
#[cfg(not(target_family = "wasm"))]
pub(super) struct GlobalSuspendedContinuation {
    /// Globally unique hardware fiber ID (`>= 1`).
    pub(super) fid: u64,
    /// Unclaimed cross-domain continuation typestate token.
    pub(super) typestate: SuspendedFiber<Unclaimed>,
    /// Heap-pinned saved register & stack-pointer snapshot exported from the suspending domain's [`HostFiberArchPort`].
    pub(super) machine_ctx: Box<MachineContext>,
    /// Detached fiber stack, chained segments, `%reperform` parent chain, handlers, and `CAMLparam` roots.
    pub(super) slot: HwFiberSlot,
}

#[cfg(not(target_family = "wasm"))]
/// Returns the process-wide table of unconsumed one-shot continuations supporting cross-domain migration.
///
/// # Returns
/// Reference to the global suspended-continuation mutex map.
pub(super) fn global_continuation_table()
-> &'static Mutex<BTreeMap<i64, GlobalSuspendedContinuation>> {
    static TABLE: OnceLock<Mutex<BTreeMap<i64, GlobalSuspendedContinuation>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Allocates a fresh globally unique hardware fiber identifier (`>= 1`).
///
/// # Returns
/// Monotonically increasing fiber identifier.
#[must_use]
fn next_global_fiber_id() -> u64 {
    NEXT_GLOBAL_FIBER_ID.fetch_add(1, Ordering::Relaxed)
}

/// Allocates a fresh globally unique positive continuation identifier (`>= 1`).
///
/// # Returns
/// Monotonically increasing continuation identifier.
#[must_use]
pub(super) fn next_global_cont_id() -> i64 {
    i64::try_from(NEXT_GLOBAL_CONT_ID.fetch_add(1, Ordering::Relaxed)).unwrap_or(1)
}

/// Flat contiguous map of active and enclosing-parent [`HwFiberSlot`]s on a single domain.
///
/// Using a zero-iterator flat `Vec<(u64, Box<HwFiberSlot>)>` instead of `std::collections::BTreeMap`
/// reduces `opt-level = 0` debug lookup stack frames from `~1.9 KiB` (`12` generic `btree::search` frames)
/// to `< 48` bytes so `2 KiB` (`Dynamic2KiB`) fibers switch with `> 1.2 KiB` of free stack headroom.
#[derive(Default)]
pub(super) struct FiberSlotMap(
    /// Contiguous `(fiber_id, boxed_slot)` entries (`2..8` active/parent fibers per domain).
    Vec<(u64, Box<HwFiberSlot>)>,
);

impl FiberSlotMap {
    /// Creates an empty [`FiberSlotMap`] pre-reserved for root + C-stack + handler slots.
    ///
    /// # Returns
    /// Fresh [`FiberSlotMap`].
    #[must_use]
    pub(super) fn new() -> Self {
        Self(Vec::with_capacity(8))
    }

    /// Looks up `&HwFiberSlot` for `id` in a single `< 48`-byte stack frame without iterator adaptors.
    ///
    /// # Arguments
    /// * `id` - Target hardware fiber identifier.
    ///
    /// # Returns
    /// `Some(&HwFiberSlot)` when registered, or `None`.
    #[must_use]
    pub(super) fn get(&self, id: u64) -> Option<&HwFiberSlot> {
        let slice = self.0.as_slice();
        let mut idx = 0_usize;
        while let Some((fid, boxed)) = slice.get(idx) {
            if *fid == id {
                return Some(&**boxed);
            }
            idx = idx.saturating_add(1);
        }
        None
    }

    /// Looks up `&mut HwFiberSlot` for `id` in a single `< 48`-byte stack frame without iterator adaptors.
    ///
    /// # Arguments
    /// * `id` - Target hardware fiber identifier.
    ///
    /// # Returns
    /// `Some(&mut HwFiberSlot)` when registered, or `None`.
    #[must_use]
    pub(super) fn get_mut(&mut self, id: u64) -> Option<&mut HwFiberSlot> {
        let slice = self.0.as_mut_slice();
        let mut idx = 0_usize;
        while let Some((fid, _)) = slice.get(idx) {
            if *fid == id {
                return slice.get_mut(idx).map(|(_, b)| &mut **b);
            }
            idx = idx.saturating_add(1);
        }
        None
    }

    /// Inserts `(id, slot)` into `self` (removing any prior entry with `id`).
    ///
    /// # Arguments
    /// * `id` - Hardware fiber identifier.
    /// * `slot` - [`HwFiberSlot`] to store.
    pub(super) fn insert(&mut self, id: u64, slot: HwFiberSlot) {
        let _ = self.remove(id);
        self.0.push((id, Box::new(slot)));
    }

    /// Removes and returns the [`HwFiberSlot`] for `id`, if present.
    ///
    /// # Arguments
    /// * `id` - Hardware fiber identifier to remove.
    ///
    /// # Returns
    /// `Some(HwFiberSlot)` if present, or `None`.
    pub(super) fn remove(&mut self, id: u64) -> Option<HwFiberSlot> {
        let slice = self.0.as_slice();
        let mut idx = 0_usize;
        while let Some((fid, _)) = slice.get(idx) {
            if *fid == id {
                return Some(*self.0.swap_remove(idx).1);
            }
            idx = idx.saturating_add(1);
        }
        None
    }

    /// Pops an arbitrary remaining `(fiber_id, HwFiberSlot)` entry during [`DomainFiberEngine`] teardown.
    ///
    /// # Returns
    /// `Some((fid, slot))` until empty.
    pub(super) fn pop_first(&mut self) -> Option<(u64, HwFiberSlot)> {
        self.0.pop().map(|(fid, boxed)| (fid, *boxed))
    }

    /// Returns an immutable slice over all `(fiber_id, Box<HwFiberSlot>)` entries.
    ///
    /// # Returns
    /// Slice of `(u64, Box<HwFiberSlot>)` entries.
    pub(super) const fn entries(&self) -> &[(u64, Box<HwFiberSlot>)] {
        self.0.as_slice()
    }

    /// Returns a mutable slice over all `(fiber_id, Box<HwFiberSlot>)` entries for GC root scanning.
    ///
    /// # Returns
    /// Mutable slice of `(u64, Box<HwFiberSlot>)` entries.
    pub(super) const fn entries_mut(&mut self) -> &mut [(u64, Box<HwFiberSlot>)] {
        self.0.as_mut_slice()
    }
}

/// Deferred tail-resumption request scheduled when a fiber switch executes in exact tail position
/// of an active parent handler clause (`retc`, `exnc`, or `effc`).
#[derive(Clone, Copy)]
pub(super) struct PendingTailFiberBounce {
    /// Target child fiber identifier to enter next.
    pub(super) child_fid: u64,
    /// [`ResumeCmd`] action to evaluate upon entering `child_fid`.
    pub(super) cmd: ResumeCmd,
    /// Optional replacement `[retc, exnc, effc]` handler closures for shallow resumptions.
    pub(super) shallow_handlers: Option<[u64; 3]>,
}

/// Per-domain hardware coroutine scheduler, active fiber table, and stack-root provider.
pub(in crate::ffi) struct DomainFiberEngine {
    /// Real `aarch64` / `x86_64` context switcher (`Box` gives stable address across switches).
    pub(super) arch: Box<HostFiberArchPort>,
    /// Per-domain reusable guard-paged `2 KiB` initial fiber stack pool.
    pub(super) stack_pool: FiberStackPool<HostMemoryPort>,
    /// Per-domain reusable guard-paged `64 KiB` C FFI stack pool (`CamlDomainState::c_stack`).
    pub(super) c_stack_pool: FiberStackPool<HostMemoryPort>,
    /// Currently executing hardware fiber identifier (`0` on domain root stack).
    pub(super) active_fiber: u64,
    /// Async-signal-safe low byte address of the currently active segment's `PROT_NONE` guard page (`0` on root).
    pub(super) active_guard_low: AtomicUsize,
    /// Async-signal-safe one-past-end byte address of the currently active segment's `PROT_NONE` guard page (`0` on root).
    pub(super) active_guard_high: AtomicUsize,
    /// Writable `stack_base` when running on a `Deep`/`Shallow` effect fiber, or `0` on `Root`/`CStack`.
    pub(super) active_effect_base: usize,
    /// Stable heap-pinned `*mut MachineContext` of `active_fiber` (`native`).
    #[cfg(not(target_family = "wasm"))]
    pub(super) active_mc_ptr: *mut MachineContext,
    /// Direct fast-path primary `64 KiB` C-stack worker `*mut MachineContext` (`NULL` while in flight).
    #[cfg(not(target_family = "wasm"))]
    pub(super) fast_c_mc: *mut MachineContext,
    /// Heap-resident [`CStackExecPacket`] paired 1-to-1 with `fast_c_mc` (`0` stack bytes on `2 KiB` fibers!).
    #[cfg(not(target_family = "wasm"))]
    pub(super) fast_c_packet: CStackExecPacket,
    /// Heap-resident [`NativePerformSwitchPlan`] mailbox avoiding `96`-byte return slots on `2 KiB` fibers.
    #[cfg(not(target_family = "wasm"))]
    pub(super) pending_perform_plan: Option<NativePerformSwitchPlan>,
    /// Heap-resident `(pkt_ptr, outer_mc, new_mc)` mailbox avoiding `24`-byte return slots on chained segment growth.
    #[cfg(not(target_family = "wasm"))]
    pub(super) pending_chained_switch: Option<(
        *mut ChainedCallPacket,
        *mut MachineContext,
        *const MachineContext,
    )>,
    /// Flat contiguous live fiber table keyed by fiber ID (active + enclosing parent fibers on this domain).
    pub(super) fibers: FiberSlotMap,
    /// Pre-initialized persistent `64 KiB` `HwFiberKind::CStack` `(c_fid, c_mc)` pairs ready for $O(1)$ `raw_switch_stacks`.
    #[cfg(not(target_family = "wasm"))]
    pub(super) idle_c_workers: Vec<(u64, *mut MachineContext)>,
    /// Mailbox delivering [`CStackExecPacket`] address into [`persistent_c_stack_worker_loop`].
    #[cfg(not(target_family = "wasm"))]
    pub(super) pending_c_pkt_addr: usize,
    /// Wasm-only domain-local continuation table (`native` uses `global_continuation_table()`).
    #[cfg(target_family = "wasm")]
    pub(super) continuations: BTreeMap<i64, u64>,
    /// Mailbox holding the pending [`ResumeCmd`] across `switch_stacks`.
    pub(super) resume_cmd: ResumeCmd,
    /// Mailbox holding the child [`FiberYieldEvent`] across `switch_stacks`.
    pub(super) yield_event: FiberYieldEvent,
    /// Tail-position fiber resumption queued by an active handler clause for constant-stack trampolining.
    pub(super) pending_tail_bounce: Option<PendingTailFiberBounce>,
}

// SAFETY: `DomainFiberEngine` is owned by a single `ThreadDomainContext` and accessed exclusively by its owning OS thread or under `thread_domain_table` STW coordination.

unsafe impl Send for DomainFiberEngine {}

impl DomainFiberEngine {
    /// Creates a new [`DomainFiberEngine`] anchored to `root_stack_top` on the owning OS thread.
    ///
    /// # Arguments
    /// * `root_stack_top` - Approximate top-of-stack address of the OS thread's entry frame.
    ///
    /// # Returns
    /// Initialized [`DomainFiberEngine`].
    #[must_use]
    pub(in crate::ffi) fn new(root_stack_top: usize) -> Self {
        let arch = Box::new(HostFiberArchPort::new());
        let stack_pool = FiberStackPool::new(
            HostMemoryPort,
            FiberSegmentSizing::platform_default(),
            FiberGuardMode::platform_default(),
            DEFAULT_FIBER_POOL_CAPACITY,
        );
        let c_stack_pool = FiberStackPool::new(
            HostMemoryPort,
            FiberSegmentSizing::Medium64KiB,
            FiberGuardMode::platform_default(),
            DEFAULT_FIBER_POOL_CAPACITY,
        );
        let root_ctx = arch.create_root_context().unwrap_or(StackContextId(1));
        let root_claim =
            SuspendedFiber::new(ROOT_HW_FIBER_ID, DomainId(0), 0).claim_for_domain(DomainId(0));
        let mut fibers = FiberSlotMap::new();
        fibers.insert(
            ROOT_HW_FIBER_ID,
            HwFiberSlot {
                arch_ctx: root_ctx,
                pooled_stack: None,
                stack_base: 0,
                stack_top: root_stack_top,
                parent: None,
                kind: HwFiberKind::Root,
                eff_mode: EffDispatchMode::TwoArgs,
                handlers: Box::new([RuntimeValue::UNIT.raw(); 3]),
                init_thunk: Box::new(RuntimeValue::UNIT.raw()),
                started: true,
                saved_exn_handler: AbiPtr64::null(),
                saved_local_roots: AbiPtr64::null(),
                entry_trap: ActiveExnTrap::zeroed_boxed(),
                chained_segments: Vec::new(),
                reperform_chain: Vec::new(),
                lifecycle: root_claim,
            },
        );
        #[cfg(not(target_family = "wasm"))]
        let root_mc_ptr = arch
            .context_mut_ptr(root_ctx)
            .unwrap_or(core::ptr::null_mut());
        #[cfg(target_family = "wasm")]
        let eng = Self {
            arch,
            stack_pool,
            c_stack_pool,
            active_fiber: ROOT_HW_FIBER_ID,
            active_guard_low: AtomicUsize::new(0),
            active_guard_high: AtomicUsize::new(0),
            active_effect_base: 0,
            fibers,
            continuations: BTreeMap::new(),
            resume_cmd: ResumeCmd::ReturnVal(RuntimeValue::UNIT.raw()),
            yield_event: FiberYieldEvent::Completed(RuntimeValue::UNIT.raw()),
            pending_tail_bounce: None,
        };
        #[cfg(not(target_family = "wasm"))]
        let mut eng = Self {
            arch,
            stack_pool,
            c_stack_pool,
            active_fiber: ROOT_HW_FIBER_ID,
            active_guard_low: AtomicUsize::new(0),
            active_guard_high: AtomicUsize::new(0),
            active_effect_base: 0,
            #[cfg(not(target_family = "wasm"))]
            active_mc_ptr: root_mc_ptr,
            #[cfg(not(target_family = "wasm"))]
            fast_c_mc: core::ptr::null_mut(),
            #[cfg(not(target_family = "wasm"))]
            fast_c_packet: CStackExecPacket::empty(),
            #[cfg(not(target_family = "wasm"))]
            pending_perform_plan: None,
            #[cfg(not(target_family = "wasm"))]
            pending_chained_switch: None,
            fibers,
            #[cfg(not(target_family = "wasm"))]
            idle_c_workers: Vec::with_capacity(2),
            #[cfg(not(target_family = "wasm"))]
            pending_c_pkt_addr: 0,
            #[cfg(target_family = "wasm")]
            continuations: BTreeMap::new(),
            resume_cmd: ResumeCmd::ReturnVal(RuntimeValue::UNIT.raw()),
            yield_event: FiberYieldEvent::Completed(RuntimeValue::UNIT.raw()),
            pending_tail_bounce: None,
        };
        #[cfg(not(target_family = "wasm"))]
        {
            eng.fast_c_mc = eng
                .spawn_persistent_c_worker()
                .map_or(core::ptr::null_mut(), |(_, mc)| mc);
            let _ = eng
                .spawn_persistent_c_worker()
                .map(|pair| eng.idle_c_workers.push(pair));
        }
        eng
    }

    /// Pre-allocates a persistent `64 KiB` `HwFiberKind::CStack` coroutine worker on the domain's
    /// OS root/C stack so `2 KiB` fibers switch onto `c_stack` with zero `mmap` or `BTreeMap` frames.
    ///
    /// # Returns
    /// Pair `(c_fid, c_mc_ptr)` (`c_fid >= 1`).
    ///
    /// # Errors
    /// Returns [`OlangError`](olang_error::OlangError) if `64 KiB` segment allocation or context setup fails.
    #[cfg(not(target_family = "wasm"))]
    #[inline(never)]
    pub(super) fn spawn_persistent_c_worker(&mut self) -> OlangResult<(u64, *mut MachineContext)> {
        let c_seg = self.c_stack_pool.acquire()?;
        let c_fid = next_global_fiber_id();
        let c_fid_usize = usize::try_from(c_fid).unwrap_or(0);
        let tramp: extern "C" fn(usize) -> ! = persistent_c_stack_worker_loop;
        let c_ctx = self.arch.init_stack_context(
            c_seg.usable_base_ptr(),
            c_seg.usable_byte_len(),
            tramp,
            c_fid_usize,
        )?;
        let c_claim = SuspendedFiber::new(c_fid, DomainId(0), 0).claim_for_domain(DomainId(0));
        self.fibers.insert(
            c_fid,
            HwFiberSlot {
                arch_ctx: c_ctx,
                pooled_stack: Some(c_seg),
                stack_base: c_seg.usable_base_addr(),
                stack_top: c_seg.stack_top_aligned16(),
                parent: None,
                kind: HwFiberKind::CStack,
                eff_mode: EffDispatchMode::TwoArgs,
                handlers: Box::new([RuntimeValue::UNIT.raw(); 3]),
                init_thunk: Box::new(RuntimeValue::UNIT.raw()),
                started: true,
                saved_exn_handler: AbiPtr64::null(),
                saved_local_roots: AbiPtr64::null(),
                entry_trap: ActiveExnTrap::zeroed_boxed(),
                chained_segments: Vec::new(),
                reperform_chain: Vec::new(),
                lifecycle: c_claim,
            },
        );
        let c_mc = self
            .arch
            .context_mut_ptr(c_ctx)
            .unwrap_or(core::ptr::null_mut());
        Ok((c_fid, c_mc))
    }

    /// Publishes the currently active fiber segment's `PROT_NONE` guard-page range into lock-free atomics
    /// so async `SIGSEGV`/`SIGBUS` handlers can classify fiber stack overflows without locking.
    pub(in crate::ffi) fn refresh_active_guard_bounds(&mut self) {
        let (lo, hi, eff_base, act_ctx) =
            self.fibers
                .get(self.active_fiber)
                .map_or((0, 0, 0, None), |slot| {
                    let (g_lo, g_hi) = slot.pooled_stack.map_or((0, 0), |stk| {
                        (stk.guard_base_addr(), stk.usable_base_addr())
                    });
                    let eb = if matches!(slot.kind, HwFiberKind::Deep | HwFiberKind::Shallow) {
                        slot.stack_base
                    } else {
                        0
                    };
                    (g_lo, g_hi, eb, Some(slot.arch_ctx))
                });
        self.active_guard_low.store(lo, Ordering::Release);
        self.active_guard_high.store(hi, Ordering::Release);
        self.active_effect_base = eff_base;
        #[cfg(not(target_family = "wasm"))]
        {
            self.active_mc_ptr = act_ctx
                .and_then(|cid| self.arch.context_mut_ptr(cid))
                .unwrap_or(core::ptr::null_mut());
        }
        #[cfg(target_family = "wasm")]
        let _ = act_ctx;
    }

    /// Reads the currently active fiber or C-stack segment's `PROT_NONE` guard-page interval `[low, high)`.
    ///
    /// # Returns
    /// Lock-free `(guard_low, guard_high)` virtual byte range (`(0, 0)` on the OS root stack).
    #[must_use]
    pub(in crate::ffi) fn active_fiber_guard_range(&self) -> (usize, usize) {
        (
            self.active_guard_low.load(Ordering::Acquire),
            self.active_guard_high.load(Ordering::Acquire),
        )
    }

    /// Overrides the calling domain's cached active fiber guard range during Windows VEH fault testing.
    ///
    /// # Arguments
    /// * `lo` - Lower guard-zone virtual address.
    /// * `hi` - Upper guard-zone virtual address.
    #[cfg(windows)]
    pub(in crate::ffi) fn set_active_fiber_guard_range_for_probe(&self, lo: usize, hi: usize) {
        self.active_guard_low.store(lo, Ordering::Release);
        self.active_guard_high.store(hi, Ordering::Release);
    }

    /// Lock-free async-signal-safe test checking whether `fault_addr` lies inside the currently active
    /// pooled fiber or C-stack segment's `PROT_NONE` guard page.
    ///
    /// # Arguments
    /// * `fault_addr` - Faulting virtual byte address reported by `siginfo_t::si_addr` or Windows `VEH`.
    ///
    /// # Returns
    /// `true` iff `fault_addr` falls within `[active_guard_low .. active_guard_high)`.
    #[must_use]
    pub(in crate::ffi) fn is_in_active_fiber_guard_page(&self, fault_addr: usize) -> bool {
        let (lo, hi) = self.active_fiber_guard_range();
        (lo..hi).contains(&fault_addr)
    }

    /// Returns snapshots of `(fiber_2kib_pool_stats, c_stack_64kib_pool_stats)` for this domain.
    ///
    /// # Returns
    /// Pair of [`FiberStackPoolStats`] counters.
    #[must_use]
    pub(in crate::ffi) const fn pool_stats_pair(
        &self,
    ) -> (FiberStackPoolStats, FiberStackPoolStats) {
        (self.stack_pool.stats(), self.c_stack_pool.stats())
    }

    /// Returns `(low_addr, stack_top)` intervals for the active fiber (including grown `chained_segments`)
    /// and any enclosing parent handler fibers on this domain for native frame-pointer callstack walking.
    ///
    /// # Arguments
    /// * `current_sp` - Current frame/stack pointer on the calling thread.
    ///
    /// # Returns
    /// Vector of mapped `(low_addr, high_addr)` stack bounds.
    #[must_use]
    pub(in crate::ffi) fn active_stack_bounds_for_backtrace(
        &self,
        current_sp: usize,
    ) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut cur_opt = Some(self.active_fiber);
        let mut first = true;
        while let Some(slot) = cur_opt.and_then(|fid| self.fibers.get(fid)) {
            if first {
                self.arch.clear_paused_context(slot.arch_ctx);
            }
            let low = if slot.stack_base != 0 {
                slot.stack_base
            } else if first {
                current_sp
            } else {
                self.arch.saved_sp(slot.arch_ctx).unwrap_or(0)
            };
            first = false;
            out.push((low.min(slot.stack_top), slot.stack_top));
            for cseg in slot.chained_segments.iter().rev() {
                out.push((cseg.stack_base.min(cseg.stack_top), cseg.stack_top));
            }
            cur_opt = slot.parent;
        }
        out
    }

    /// Updates the root stack top if `candidate_top` lies higher on the downward-growing thread stack.
    ///
    /// # Arguments
    /// * `candidate_top` - Observed caller stack frame address.
    pub(in crate::ffi) fn update_root_stack_top(&mut self, candidate_top: usize) {
        if self.active_fiber == ROOT_HW_FIBER_ID {
            let _ = self
                .fibers
                .get_mut(ROOT_HW_FIBER_ID)
                .map(|slot| slot.stack_top = slot.stack_top.max(candidate_top));
        }
    }

    /// Returns the root context's [`StackContextId`] and raw [`HostFiberArchPort`] pointer on `WebAssembly`.
    ///
    /// # Returns
    /// Pair `(arch_ptr, root_ctx)`.
    #[cfg(target_family = "wasm")]
    pub(in crate::ffi) fn wasm_arch_and_root_ctx(
        &self,
    ) -> (*const HostFiberArchPort, StackContextId) {
        let root_ctx = self
            .fibers
            .get(ROOT_HW_FIBER_ID)
            .map_or(StackContextId(1), |s| s.arch_ctx);
        (&raw const *self.arch, root_ctx)
    }
}

/// Allocates a 1-word `Cont_tag` (`245`) block in `MajorHeap` wrapping `cont_id` while rooting
/// `words` on `(*ds).local_roots` across any STW safepoint poll inside `with_global_inner`.
///
/// # Arguments
/// * `ds` - Active domain's `*mut CamlDomainState`.
/// * `cont_id` - Continuation table identifier.
/// * `words` - Raw OCaml words kept live and compaction-relocated across allocation.
///
/// # Returns
/// Allocated `Cont_tag` [`RuntimeValue`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] if `MajorHeap` allocation fails.
pub(super) fn alloc_cont_block_with_rooted_words<const N: usize>(
    ds: *mut CamlDomainState,
    cont_id: i64,
    words: &mut [u64; N],
) -> OlangResult<RuntimeValue> {
    let mut frame = CamlRootsBlock {
        // SAFETY: `ds` belongs to the executing OS thread's `CamlDomainState`.
        next: unsafe { (*ds).local_roots },
        ntables: 1,
        nitems: i64::try_from(N).unwrap_or(0),
        tables: [
            AbiPtr64::from_mut_ptr(words.as_mut_ptr()),
            AbiPtr64::null(),
            AbiPtr64::null(),
            AbiPtr64::null(),
            AbiPtr64::null(),
        ],
    };
    // SAFETY: `frame` lives on the current stack frame and is popped immediately after `alloc_cont_block`.
    unsafe {
        (*ds).local_roots = AbiPtr64::from_mut_ptr(&raw mut frame);
        let res = alloc_cont_block(cont_id);
        (*ds).local_roots = frame.next;
        res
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
/// Returns [`olang_error::OlangError`] if `MajorHeap` allocation fails.
pub(super) fn alloc_cont_block(cont_id: i64) -> OlangResult<RuntimeValue> {
    let one = Wosize::new(1)?;
    let tagged = RuntimeValue::from_i64_wrapping(cont_id).raw();
    with_global_inner(|inner| {
        inner
            .major_heap
            .alloc_shr(one, BlockTag::Structured(CONT_TAG_BYTE), tagged, None)
    })
}

/// Flag enabled while executing a compiled OCaml program via `olang_rt_run_main` so child fibers
/// map demand-paged `Gc.stack_limit` virtual arenas instead of `2 KiB` unit-test probe segments.
static COMPILED_MAIN_FIBER_SIZING: AtomicBool = AtomicBool::new(false);

/// Scoped RAII guard activating demand-paged `Gc.stack_limit` fiber segment sizing during `olang_rt_run_main`.
pub(in crate::ffi) struct CompiledMainFiberSizingGuard {
    /// Previous `COMPILED_MAIN_FIBER_SIZING` state restored on drop.
    prev: bool,
}

impl CompiledMainFiberSizingGuard {
    /// Activates compiled-program demand-paged fiber sizing until the returned guard drops.
    ///
    /// # Returns
    /// Scoped [`CompiledMainFiberSizingGuard`] restoring the prior state on drop.
    #[must_use]
    pub(in crate::ffi) fn enter() -> Self {
        let prev = COMPILED_MAIN_FIBER_SIZING.swap(true, Ordering::AcqRel);
        Self { prev }
    }
}

impl Drop for CompiledMainFiberSizingGuard {
    fn drop(&mut self) {
        COMPILED_MAIN_FIBER_SIZING.store(self.prev, Ordering::Release);
    }
}

/// Computes the demand-paged usable byte capacity for a compiled OCaml fiber when
/// [`CompiledMainFiberSizingGuard`] is active, or `None` for `2 KiB` pooled unit-test fibers.
///
/// # Returns
/// `Some(usable_bytes)` under `olang_rt_run_main`, or `None` outside compiled program entry.
#[must_use]
fn compiled_main_fiber_usable_bytes() -> Option<usize> {
    if !COMPILED_MAIN_FIBER_SIZING.load(Ordering::Acquire) {
        return None;
    }
    let limit_bytes = crate::ffi::memprof::active_gc_stack_limit_words().saturating_mul(8);
    #[cfg(not(target_family = "wasm"))]
    {
        Some(limit_bytes.max(host_vm_page_bytes()))
    }
    #[cfg(target_family = "wasm")]
    {
        Some(limit_bytes.saturating_mul(2).clamp(131_072, 16_777_216))
    }
}

/// Allocates a fresh `Cont_tag` fiber continuation backed by a pooled or demand-paged fiber stack.
///
/// # Arguments
/// * `kind` - [`HwFiberKind::Deep`] or [`HwFiberKind::Shallow`].
/// * `eff_mode` - [`EffDispatchMode`] (`TwoArgs` for `stdlib/effect.ml`, `TuplePair` for `@olang_rt_alloc_stack`).
/// * `handlers` - `[ret_handler, exn_handler, eff_handler]` raw OCaml words.
/// * `init_thunk` - Initial `unit -> 'a` closure for `Shallow` fibers (`UNIT` for `Deep`).
///
/// # Returns
/// Fresh `Cont_tag` [`RuntimeValue`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on `mmap` stack or `MajorHeap` allocation failure.
pub(in crate::ffi) fn create_fiber_continuation(
    kind: HwFiberKind,
    eff_mode: EffDispatchMode,
    handlers: [u64; 3],
    init_thunk: u64,
) -> OlangResult<RuntimeValue> {
    run_on_domain_c_stack(|| {
        let sp_anchor: u64 = 0;
        let promoted = crate::ffi::concurrency_and_gc::ensure_promoted_to_major(
            [
                RuntimeValue::from_raw(handlers[0]),
                RuntimeValue::from_raw(handlers[1]),
                RuntimeValue::from_raw(handlers[2]),
                RuntimeValue::from_raw(init_thunk),
            ],
            (&raw const sp_anchor).addr(),
        );
        let mut words = promoted.map(RuntimeValue::raw);
        let cid = next_global_cont_id();
        let ds = ensure_thread_domain_ptr();
        alloc_cont_block_with_rooted_words(ds, cid, &mut words).and_then(|k_blk| {
            let [h0, h1, h2, th] = words;
            with_thread_domain(|tctx| -> OlangResult<RuntimeValue> {
                let origin_dom = tctx.state.domain_id_typed();
                let eng = &mut tctx.hw_fibers;
                let fid = next_global_fiber_id();
                let pooled = if let Some(target_bytes) = compiled_main_fiber_usable_bytes() {
                    eng.stack_pool.map_sized_segment(target_bytes)?
                } else {
                    eng.stack_pool.acquire()?
                };
                let fid_usize = usize::try_from(fid).unwrap_or(0);
                let (base, len) = (pooled.usable_base_ptr(), pooled.usable_byte_len());
                let tramp: extern "C" fn(usize) -> ! = hw_fiber_entry_trampoline;
                let arch_ctx = eng.arch.init_stack_context(base, len, tramp, fid_usize)?;
                let base_addr = pooled.usable_base_addr();
                let top_addr = pooled.stack_top_aligned16();
                let unclaimed = SuspendedFiber::new(fid, origin_dom, 0);
                let slot = HwFiberSlot {
                    arch_ctx,
                    pooled_stack: Some(pooled),
                    stack_base: base_addr,
                    stack_top: top_addr,
                    parent: None,
                    kind,
                    eff_mode,
                    handlers: Box::new([h0, h1, h2]),
                    init_thunk: Box::new(th),
                    started: false,
                    saved_exn_handler: AbiPtr64::null(),
                    saved_local_roots: AbiPtr64::null(),
                    entry_trap: ActiveExnTrap::zeroed_boxed(),
                    chained_segments: Vec::new(),
                    reperform_chain: Vec::new(),
                    lifecycle: unclaimed.claim_for_domain(origin_dom),
                };
                #[cfg(target_family = "wasm")]
                {
                    eng.fibers.insert(fid, slot);
                    eng.continuations.insert(cid, fid);
                }
                #[cfg(not(target_family = "wasm"))]
                {
                    let mc = eng.arch.export_and_remove_context(arch_ctx)?;
                    global_continuation_table()
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .insert(
                            cid,
                            GlobalSuspendedContinuation {
                                fid,
                                typestate: unclaimed,
                                machine_ctx: Box::new(mc),
                                slot,
                            },
                        );
                }
                Ok(k_blk)
            })
        })
    })
}

/// Atomically claims the positive continuation ID stored inside `Cont_tag` block `cont_blk`,
/// overwriting `Field(k, 0)` with [`CONSUMED_CONT_SENTINEL`] and raising
/// `Effect.Continuation_already_resumed` on double consumption.
///
/// # Arguments
/// * `cont_blk` - Non-immediate `Cont_tag` [`RuntimeValue`].
///
/// # Returns
/// Claimed positive continuation table identifier (`cid >= 1`).
fn claim_cont_block_id(cont_blk: RuntimeValue) -> i64 {
    let sentinel_word = RuntimeValue::from_i64_wrapping(CONSUMED_CONT_SENTINEL).raw();
    let ptr = or_raise_invalid_arg(cont_blk.as_block_ptr());
    // SAFETY: `ptr` is an 8-byte-aligned `u64` slot (`Field(k, 0)`) of live `Cont_tag` block `cont_blk`;
    // atomic `swap` provides a lock-free one-shot cross-domain claim!
    let prev_word = unsafe { AtomicU64::from_ptr(ptr).swap(sentinel_word, Ordering::AcqRel) };
    let cid = RuntimeValue::from_raw(prev_word)
        .to_int63()
        .map_or(CONSUMED_CONT_SENTINEL, OcamlInt63::raw);
    if cid <= 0 {
        raise_continuation_already_resumed();
    }
    cid
}

/// Consumes a one-shot `Cont_tag` block (or already-extracted tagged `raw_fiber`), migrating the
/// suspended fiber onto the calling domain if suspended on another domain and raising
/// `Effect.Continuation_already_resumed` on double consumption.
///
/// # Arguments
/// * `cont_or_fib` - `Cont_tag` block or tagged raw fiber ID [`RuntimeValue`].
///
/// # Returns
/// Consumed hardware fiber identifier (`fid >= 1`) installed on the calling domain.
pub(in crate::ffi) fn consume_cont_or_raw_fiber(cont_or_fib: RuntimeValue) -> u64 {
    run_on_domain_c_stack(|| {
        if cont_or_fib.is_immediate() {
            let raw_id = cont_or_fib.to_int63().map_or(-1, OcamlInt63::raw);
            if raw_id <= 0 {
                raise_continuation_already_resumed();
            }
            let fid = u64::try_from(raw_id).unwrap_or(1);
            let exists = with_thread_domain(|tctx| {
                tctx.hw_fibers
                    .fibers
                    .get(fid)
                    .is_some_and(|s| matches!(s.kind, HwFiberKind::Deep | HwFiberKind::Shallow))
            });
            if !exists {
                raise_continuation_already_resumed();
            }
            return fid;
        }
        let cid = claim_cont_block_id(cont_or_fib);
        #[cfg(target_family = "wasm")]
        {
            let fid_opt = with_thread_domain(|tctx| tctx.hw_fibers.continuations.remove(&cid));
            let Some(fid) = fid_opt else {
                raise_continuation_already_resumed();
            };
            fid
        }
        #[cfg(not(target_family = "wasm"))]
        {
            let entry_opt = global_continuation_table()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&cid);
            let Some(mut entry) = entry_opt else {
                raise_continuation_already_resumed();
            };
            with_thread_domain(|tctx| {
                let target_dom = tctx.state.domain_id_typed();
                let eng = &mut tctx.hw_fibers;
                entry.slot.lifecycle = entry.typestate.claim_for_domain(target_dom);
                crate::arch::evict_paused_context_for_pinned_mc(&entry.machine_ctx);
                entry.slot.arch_ctx = eng.arch.import_context(*entry.machine_ctx);
                import_slot_chained_contexts(&eng.arch, &mut entry.slot);
                eng.fibers.insert(entry.fid, entry.slot);
            });
            entry.fid
        }
    })
}

/// Claims and detaches an inner continuation (`Cont_tag` block or consumed `raw_fiber` immediate)
/// into a standalone [`ChainedInnerFiber`] link without leaving it stranded in the suspending domain's
/// `eng.fibers` table across `%reperform`.
///
/// # Arguments
/// * `cont_or_fib` - Inner `Cont_tag` block or tagged `raw_fiber` [`RuntimeValue`].
///
/// # Returns
/// Detached [`ChainedInnerFiber`] ready to attach to the outer fiber's `reperform_chain`.
pub(super) fn detach_cont_for_reperform(cont_or_fib: RuntimeValue) -> ChainedInnerFiber {
    if cont_or_fib.is_immediate() {
        let raw_id = cont_or_fib.to_int63().map_or(-1, OcamlInt63::raw);
        if raw_id <= 0 {
            raise_continuation_already_resumed();
        }
        let fid = u64::try_from(raw_id).unwrap_or(1);
        let detached_opt = with_thread_domain(|tctx| -> Option<ChainedInnerFiber> {
            let dom = tctx.state.domain_id_typed();
            let eng = &mut tctx.hw_fibers;
            if !eng.fibers.get(fid).is_some_and(|s| {
                fid != eng.active_fiber
                    && s.parent.is_none()
                    && matches!(s.kind, HwFiberKind::Deep | HwFiberKind::Shallow)
            }) {
                return None;
            }
            let depth = eng.fibers.get(fid).map_or(0, |s| s.reperform_chain.len());
            let typestate = SuspendedFiber::new(fid, dom, depth);
            #[cfg(target_family = "wasm")]
            {
                let slot = eng.fibers.remove(fid)?;
                Some(ChainedInnerFiber {
                    fid,
                    typestate,
                    slot,
                })
            }
            #[cfg(not(target_family = "wasm"))]
            {
                let mut slot = eng.fibers.remove(fid)?;
                export_slot_chained_contexts(&eng.arch, &mut slot);
                let mc = eng.arch.export_and_remove_context(slot.arch_ctx).ok()?;
                Some(ChainedInnerFiber {
                    fid,
                    typestate,
                    machine_ctx: Box::new(mc),
                    slot,
                })
            }
        });
        let Some(link) = detached_opt else {
            raise_continuation_already_resumed();
        };
        return link;
    }
    let cid = claim_cont_block_id(cont_or_fib);
    #[cfg(target_family = "wasm")]
    {
        let link_opt = with_thread_domain(|tctx| -> Option<ChainedInnerFiber> {
            let dom = tctx.state.domain_id_typed();
            let eng = &mut tctx.hw_fibers;
            let fid = eng.continuations.remove(&cid)?;
            let slot = eng.fibers.remove(fid)?;
            let depth = slot.reperform_chain.len();
            Some(ChainedInnerFiber {
                fid,
                typestate: SuspendedFiber::new(fid, dom, depth),
                slot,
            })
        });
        let Some(link) = link_opt else {
            raise_continuation_already_resumed();
        };
        link
    }
    #[cfg(not(target_family = "wasm"))]
    {
        let entry_opt = global_continuation_table()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&cid);
        let Some(entry) = entry_opt else {
            raise_continuation_already_resumed();
        };
        ChainedInnerFiber {
            fid: entry.fid,
            typestate: entry.typestate,
            machine_ctx: entry.machine_ctx,
            slot: entry.slot,
        }
    }
}
