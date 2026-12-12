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
use crate::domain::{AbiPtr64, CamlDomainState, CamlRootsBlock};
use crate::ports::{ArenaRegion, FiberArchPort, HostMemoryPort, OsMemoryPort, StackContextId};
use crate::value::{CONT_TAG_BYTE, RuntimeValue};

use super::{
    alloc_exn_packet_named, caml_callback2, catch_caml_exception, ensure_thread_domain_ptr,
    or_raise_invalid_arg, raise_raw_bucket_noreturn, runtime_ops::olang_rt_apply1,
    with_global_inner, with_thread_domain, write_block_words_unchecked,
};

/// Default maximum number of reusable fiber stack segments retained per domain in [`FiberStackPool`].
pub const DEFAULT_FIBER_POOL_CAPACITY: usize = 8;

/// Root fiber identifier representing the OS thread's initial call stack.
const ROOT_HW_FIBER_ID: u64 = 0;

/// Sentinel stored in `Field(k, 0)` once a one-shot continuation `k` has been consumed.
const CONSUMED_CONT_SENTINEL: i64 = -1;

/// Validated usable byte sizing class for pooled per-domain fiber stack segments.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FiberSegmentSizing {
    /// Compact `16 KiB` usable segment (`16,384` bytes).
    Small16KiB,
    /// Standard `64 KiB` usable segment (`65,536` bytes).
    Medium64KiB,
    /// Demand-paged `8 MiB` virtual segment (`16 KiB` initial RSS, supporting `100,000+` native frames).
    DemandPaged8MiB,
}

impl FiberSegmentSizing {
    /// Returns the default fiber stack segment class (`DemandPaged8MiB`, supporting `100,000+` frames).
    ///
    /// # Returns
    /// Platform-appropriate [`FiberSegmentSizing`].
    #[must_use]
    pub const fn platform_default() -> Self {
        Self::DemandPaged8MiB
    }

    /// Returns the usable stack capacity in bytes for this sizing class.
    ///
    /// # Returns
    /// Usable stack size in bytes.
    #[must_use]
    pub const fn usable_bytes(self) -> usize {
        match self {
            Self::Small16KiB => 16 * 1024,
            Self::Medium64KiB => 64 * 1024,
            #[cfg(target_family = "wasm")]
            Self::DemandPaged8MiB => 24 * 1024 * 1024,
            #[cfg(not(target_family = "wasm"))]
            Self::DemandPaged8MiB => 8 * 1024 * 1024,
        }
    }
}

/// Guard-page protection policy at the low-address base of each pooled [`PooledFiberStack`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FiberGuardMode {
    /// Reserves one OS virtual page at the bottom of `mmap`-backed segments protected with `PROT_NONE`.
    HardwareProtNone,
    /// Allocates usable stack bytes without `mprotect` (safe on WebAssembly and heap-backed [`crate::ports::SimulatedMemoryPort`]).
    Unprotected,
}

impl FiberGuardMode {
    /// Returns the compile-target default guard-page mode (`Unprotected` on Wasm, `HardwareProtNone` on native).
    ///
    /// # Returns
    /// Platform-appropriate [`FiberGuardMode`].
    #[must_use]
    pub const fn platform_default() -> Self {
        #[cfg(target_family = "wasm")]
        {
            Self::Unprotected
        }
        #[cfg(not(target_family = "wasm"))]
        {
            Self::HardwareProtNone
        }
    }
}

/// Telemetry counters recorded by a per-domain [`FiberStackPool`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FiberStackPoolStats {
    /// Number of `acquire` calls satisfied in $O(1)$ from the domain-local freelist (`0` syscalls).
    pub pool_hits: u64,
    /// Number of `acquire` calls that allocated a fresh segment from [`OsMemoryPort`].
    pub pool_misses: u64,
    /// Number of completed fiber segments returned to the domain-local freelist.
    pub recycled: u64,
    /// Number of segments unmapped via [`OsMemoryPort::release_arena`] (capacity cap or grown segment).
    pub evictions: u64,
    /// Number of dynamic segment growth reallocations performed via [`FiberStackPool::grow_segment`].
    pub growth_events: u64,
}

/// Reusable fiber stack segment managed by [`FiberStackPool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PooledFiberStack {
    /// Underlying [`ArenaRegion`] encompassing optional guard page + usable stack bytes.
    arena: ArenaRegion,
    /// Lowest writable byte address above any guard page.
    usable_base_addr: usize,
    /// Writable stack byte capacity (`[usable_base_addr .. usable_base_addr + usable_byte_len)`).
    usable_byte_len: usize,
    /// Leading `PROT_NONE` guard byte length (`0` when [`FiberGuardMode::Unprotected`]).
    guard_bytes: usize,
}

impl PooledFiberStack {
    /// Returns the lowest writable byte pointer of this stack segment.
    ///
    /// # Returns
    /// Writable base `*mut u8`.
    #[must_use]
    pub const fn usable_base_ptr(&self) -> *mut u8 {
        core::ptr::with_exposed_provenance_mut::<u8>(self.usable_base_addr)
    }

    /// Returns the lowest writable byte address of this stack segment.
    ///
    /// # Returns
    /// Writable base address.
    #[must_use]
    pub const fn usable_base_addr(&self) -> usize {
        self.usable_base_addr
    }

    /// Returns the writable stack byte capacity of this segment.
    ///
    /// # Returns
    /// Usable byte length.
    #[must_use]
    pub const fn usable_byte_len(&self) -> usize {
        self.usable_byte_len
    }

    /// Returns the 16-byte-aligned top-of-stack address (`usable_base_addr + usable_byte_len`).
    ///
    /// # Returns
    /// Initial downward-growing stack top address.
    #[must_use]
    pub const fn stack_top_aligned16(&self) -> usize {
        self.usable_base_addr.saturating_add(self.usable_byte_len) & !15_usize
    }

    /// Returns the leading guard-page size in bytes (`0` if unprotected).
    ///
    /// # Returns
    /// Guard page byte count.
    #[must_use]
    pub const fn guard_bytes(&self) -> usize {
        self.guard_bytes
    }
}

/// Returns the `WebAssembly` linear-memory page size (`65536`).
///
/// # Returns
/// [`crate::ports::WASM_PAGE_BYTES`] (`65536`).
#[cfg(target_family = "wasm")]
#[must_use]
const fn host_vm_page_bytes() -> usize {
    crate::ports::WASM_PAGE_BYTES
}

/// Queries the host OS virtual memory page size (`4096` or `16384`).
///
/// # Returns
/// Power-of-two page size in bytes.
#[cfg(not(target_family = "wasm"))]
#[must_use]
fn host_vm_page_bytes() -> usize {
    #[cfg(unix)]
    {
        // SAFETY: `sysconf(_SC_PAGESIZE)` is a pure thread-safe query.
        let raw = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        usize::try_from(raw).unwrap_or(4096)
    }
    #[cfg(windows)]
    {
        crate::ports::win32_host_page_size()
    }
}

/// Target hardware protection state for a fiber stack's leading guard page.
enum GuardPageAccess {
    /// Fault on any read/write (`PROT_NONE` on POSIX, `PAGE_NOACCESS` on Windows).
    NoAccess,
    /// Restore normal read/write access prior to releasing the arena (`PROT_READ | PROT_WRITE` / `PAGE_READWRITE`).
    ReadWrite,
}

/// No-op guard page protection hook on `WebAssembly` linear memory (no per-page MMU `mprotect`).
///
/// # Arguments
/// * `arena` - Backing [`ArenaRegion`].
/// * `guard_bytes` - Guard region byte count at `arena.base_ptr()`.
/// * `access` - Desired [`GuardPageAccess`] state.
#[cfg(target_family = "wasm")]
const fn set_guard_page_protection(
    arena: ArenaRegion,
    guard_bytes: usize,
    access: &GuardPageAccess,
) {
    let _ = (arena, guard_bytes, access);
}

/// Applies or removes hardware guard protection on `[arena.base_ptr() .. +guard_bytes)` when
/// `guard_bytes > 0` and `arena` is an OS virtual mapping (`region_id == 0`).
///
/// # Arguments
/// * `arena` - Backing [`ArenaRegion`].
/// * `guard_bytes` - Guard region byte count at `arena.base_ptr()`.
/// * `access` - Desired [`GuardPageAccess`] state.
#[cfg(not(target_family = "wasm"))]
fn set_guard_page_protection(arena: ArenaRegion, guard_bytes: usize, access: &GuardPageAccess) {
    if guard_bytes > 0 && arena.region_id() == 0 {
        #[cfg(unix)]
        {
            let prot_flags = match *access {
                GuardPageAccess::NoAccess => libc::PROT_NONE,
                GuardPageAccess::ReadWrite => libc::PROT_READ | libc::PROT_WRITE,
            };
            // SAFETY: `arena.base_ptr()` is page-aligned and `[0..guard_bytes)` lies inside `arena`.
            let _ = unsafe {
                libc::mprotect(
                    arena.base_ptr().cast::<libc::c_void>(),
                    guard_bytes,
                    prot_flags,
                )
            };
        }
        #[cfg(windows)]
        {
            let allow_rw = match *access {
                GuardPageAccess::NoAccess => 0_u8,
                GuardPageAccess::ReadWrite => 1_u8,
            };
            // SAFETY: `arena.base_ptr()` is page-aligned and `[0..guard_bytes)` is committed in `arena`.
            unsafe {
                crate::ports::win32_protect_pages(arena.base_ptr(), guard_bytes, allow_rw);
            }
        }
    }
}

/// Per-domain reusable fiber stack pool eliminating per-handler `mmap`/`munmap` churn.
#[derive(Debug)]
pub struct FiberStackPool<M: OsMemoryPort> {
    /// Backing [`OsMemoryPort`] arena provider.
    memory: M,
    /// Baseline segment sizing class (`16 KiB` / `64 KiB` / `8 MiB`).
    sizing: FiberSegmentSizing,
    /// Guard-page protection mode.
    guard_mode: FiberGuardMode,
    /// Maximum idle segments retained in `free_list` before `munmap` eviction.
    max_cached: usize,
    /// LIFO freelist keeping cache-warm stack segments ready for $O(1)$ reuse.
    free_list: Vec<PooledFiberStack>,
    /// Cumulative hit/miss/recycle/evict/growth counters.
    stats: FiberStackPoolStats,
}

impl<M: OsMemoryPort> FiberStackPool<M> {
    /// Creates an empty [`FiberStackPool`] parameterized over `memory`, `sizing`, `guard_mode`, and `max_cached`.
    ///
    /// # Arguments
    /// * `memory` - [`OsMemoryPort`] arena allocator.
    /// * `sizing` - Baseline [`FiberSegmentSizing`].
    /// * `guard_mode` - [`FiberGuardMode`] guard-page policy.
    /// * `max_cached` - Maximum idle segments cached before unmapping.
    ///
    /// # Returns
    /// Fresh [`FiberStackPool`].
    #[must_use]
    pub const fn new(
        memory: M,
        sizing: FiberSegmentSizing,
        guard_mode: FiberGuardMode,
        max_cached: usize,
    ) -> Self {
        Self {
            memory,
            sizing,
            guard_mode,
            max_cached,
            free_list: Vec::new(),
            stats: FiberStackPoolStats {
                pool_hits: 0,
                pool_misses: 0,
                recycled: 0,
                evictions: 0,
                growth_events: 0,
            },
        }
    }

    /// Borrows the underlying [`OsMemoryPort`].
    ///
    /// # Returns
    /// Reference to `M`.
    #[must_use]
    pub const fn memory_port(&self) -> &M {
        &self.memory
    }

    /// Returns a snapshot of [`FiberStackPoolStats`].
    ///
    /// # Returns
    /// Current [`FiberStackPoolStats`].
    #[must_use]
    pub const fn stats(&self) -> FiberStackPoolStats {
        self.stats
    }

    /// Returns the number of idle segments currently cached in the freelist.
    ///
    /// # Returns
    /// Cached segment count (`0..=max_cached`).
    #[must_use]
    pub const fn cached_count(&self) -> usize {
        self.free_list.len()
    }

    /// Allocates a fresh segment of `usable_bytes` from `self.memory` and configures its guard page.
    ///
    /// # Arguments
    /// * `usable_bytes` - Writable stack byte capacity.
    ///
    /// # Returns
    /// Newly mapped [`PooledFiberStack`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `OsMemoryPort::allocate_arena` fails.
    fn map_segment(&self, usable_bytes: usize) -> OlangResult<PooledFiberStack> {
        let guard_bytes = match self.guard_mode {
            FiberGuardMode::HardwareProtNone => host_vm_page_bytes(),
            FiberGuardMode::Unprotected => 0,
        };
        let align = guard_bytes.max(4096);
        let total_bytes = usable_bytes.saturating_add(guard_bytes);
        let arena = self.memory.allocate_arena(total_bytes, align)?;
        set_guard_page_protection(arena, guard_bytes, &GuardPageAccess::NoAccess);
        let usable_base_addr = arena
            .base_ptr()
            .expose_provenance()
            .saturating_add(guard_bytes);
        Ok(PooledFiberStack {
            arena,
            usable_base_addr,
            usable_byte_len: usable_bytes,
            guard_bytes,
        })
    }

    /// Unprotects any guard page on `stack` and releases its backing [`ArenaRegion`].
    ///
    /// # Arguments
    /// * `stack` - [`PooledFiberStack`] being unmapped.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `OsMemoryPort::release_arena` fails.
    ///
    /// # Safety
    /// Caller must ensure no live fiber context or stack pointer references `stack`.
    unsafe fn unmap_segment(&self, stack: PooledFiberStack) -> OlangResult<()> {
        set_guard_page_protection(stack.arena, stack.guard_bytes, &GuardPageAccess::ReadWrite);
        // SAFETY: Caller guarantees exclusive ownership with zero remaining references.
        unsafe { self.memory.release_arena(stack.arena) }
    }

    /// Acquires a [`PooledFiberStack`], popping from the domain-local freelist on hit or mapping a
    /// fresh guard-paged segment on miss.
    ///
    /// # Returns
    /// Ready-to-use [`PooledFiberStack`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if mapping a fresh segment fails on pool miss.
    pub fn acquire(&mut self) -> OlangResult<PooledFiberStack> {
        if let Some(cached) = self.free_list.pop() {
            self.stats.pool_hits = self.stats.pool_hits.saturating_add(1);
            return Ok(cached);
        }
        let fresh = self.map_segment(self.sizing.usable_bytes())?;
        self.stats.pool_misses = self.stats.pool_misses.saturating_add(1);
        Ok(fresh)
    }

    /// Recycles a completed [`PooledFiberStack`] into the domain-local freelist when matching the
    /// baseline segment size and below `max_cached`, or unmaps it immediately otherwise.
    ///
    /// # Arguments
    /// * `stack` - Completed fiber stack segment.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if eviction unmapping fails.
    ///
    /// # Safety
    /// Caller must ensure the owning fiber context has finished or been destroyed.
    pub unsafe fn recycle(&mut self, stack: PooledFiberStack) -> OlangResult<()> {
        if stack.usable_byte_len != self.sizing.usable_bytes()
            || self.free_list.len() >= self.max_cached
        {
            self.stats.evictions = self.stats.evictions.saturating_add(1);
            // SAFETY: Caller guarantees `stack` is no longer referenced by any fiber.
            return unsafe { self.unmap_segment(stack) };
        }
        self.stats.recycled = self.stats.recycled.saturating_add(1);
        self.free_list.push(stack);
        Ok(())
    }

    /// Expands `stack` to at least `min_usable_bytes` (doubling capacity), copying the active
    /// downward-growing suffix `[old_top - active_bytes_from_top .. old_top)` to the top of the
    /// new segment, relocating interior 64-bit frame-link pointers, and releasing `stack`.
    ///
    /// # Arguments
    /// * `stack` - Existing [`PooledFiberStack`] to expand.
    /// * `active_bytes_from_top` - Active byte count below `old_top` (`0..=stack.usable_byte_len`).
    /// * `min_usable_bytes` - Minimum required usable byte capacity after growth.
    ///
    /// # Returns
    /// Grown [`PooledFiberStack`] with relocated active frames at its top.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `active_bytes_from_top > stack.usable_byte_len` or
    /// allocating/releasing arenas fails.
    ///
    /// # Safety
    /// Caller must ensure `stack` is suspended and no concurrent thread mutates it during relocation.
    pub unsafe fn grow_segment(
        &mut self,
        stack: PooledFiberStack,
        active_bytes_from_top: usize,
        min_usable_bytes: usize,
    ) -> OlangResult<PooledFiberStack> {
        if active_bytes_from_top > stack.usable_byte_len {
            return Err(OlangError::RuntimeFault {
                subsystem: "fiber-pool",
                reason: format!(
                    "active_bytes_from_top {active_bytes_from_top} exceeds usable_byte_len {}",
                    stack.usable_byte_len
                ),
            });
        }
        let doubled = stack.usable_byte_len.saturating_mul(2);
        let target_usable = doubled.max(min_usable_bytes.next_power_of_two());
        let grown = self.map_segment(target_usable)?;

        if active_bytes_from_top > 0 {
            let old_end = stack.usable_base_addr.saturating_add(stack.usable_byte_len);
            let new_end = grown.usable_base_addr.saturating_add(grown.usable_byte_len);
            let old_active_low = old_end.saturating_sub(active_bytes_from_top);
            let new_active_low = new_end.saturating_sub(active_bytes_from_top);
            let src = core::ptr::with_exposed_provenance::<u8>(old_active_low);
            let dst = core::ptr::with_exposed_provenance_mut::<u8>(new_active_low);
            // SAFETY: Both `[old_active_low..old_end)` and `[new_active_low..new_end)` are valid disjoint ranges.
            unsafe { core::ptr::copy_nonoverlapping(src, dst, active_bytes_from_top) };

            let aligned_start = (new_active_low.saturating_add(7)) & !7_usize;
            let mut cur = aligned_start;
            while cur.saturating_add(8) <= new_end {
                let wptr = core::ptr::with_exposed_provenance_mut::<usize>(cur);
                // SAFETY: `cur` is 8-byte aligned within `[new_active_low..new_end)`.
                let val = unsafe { wptr.read() };
                if (old_active_low..old_end).contains(&val) {
                    let delta_from_top = old_end.saturating_sub(val);
                    let relocated = new_end.saturating_sub(delta_from_top);
                    // SAFETY: Updating interior frame-pointer link in place.
                    unsafe { wptr.write(relocated) };
                }
                cur = cur.saturating_add(8);
            }
        }

        // SAFETY: `stack` contents were copied into `grown`; safe to release old arena.
        if let Err(rel_err) = unsafe { self.unmap_segment(stack) } {
            let _ = unsafe { self.unmap_segment(grown) };
            return Err(rel_err);
        }
        self.stats.growth_events = self.stats.growth_events.saturating_add(1);
        Ok(grown)
    }
}

impl<M: OsMemoryPort> Drop for FiberStackPool<M> {
    fn drop(&mut self) {
        while let Some(stk) = self.free_list.pop() {
            // SAFETY: Pool is dropping with exclusive ownership of all idle cached segments.
            let _ = unsafe { self.unmap_segment(stk) };
        }
    }
}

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
    /// Backing pooled stack segment (`None` for `ROOT_HW_FIBER_ID`).
    pooled_stack: Option<PooledFiberStack>,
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
    saved_exn_handler: AbiPtr64<u8>,
    /// Saved `CamlDomainState::local_roots` while this fiber is not `active_fiber`.
    saved_local_roots: AbiPtr64<CamlRootsBlock>,
}

// SAFETY: `HwFiberSlot` raw pointers belong exclusively to the owning `ThreadDomainContext` thread.
unsafe impl Send for HwFiberSlot {}

/// Per-domain hardware coroutine scheduler, continuation table, and stack-root provider.
pub(super) struct DomainFiberEngine {
    /// Real `aarch64` / `x86_64` context switcher (`Box` gives stable address across switches).
    arch: Box<HostFiberArchPort>,
    /// Per-domain reusable guard-paged fiber stack pool.
    stack_pool: FiberStackPool<HostMemoryPort>,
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
        let stack_pool = FiberStackPool::new(
            HostMemoryPort,
            FiberSegmentSizing::platform_default(),
            FiberGuardMode::platform_default(),
            DEFAULT_FIBER_POOL_CAPACITY,
        );
        let root_ctx = arch.create_root_context().unwrap_or(StackContextId(1));
        let mut fibers = BTreeMap::new();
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
            },
        );
        Self {
            arch,
            stack_pool,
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
            && let Some(top_slot) = self
                .fibers
                .get_mut(&ROOT_HW_FIBER_ID)
                .map(|r| &mut r.stack_top)
                .filter(|top| candidate_top > **top)
        {
            *top_slot = candidate_top;
        }
    }

    /// Returns the root context's [`StackContextId`] and raw [`HostFiberArchPort`] pointer on `WebAssembly`.
    ///
    /// # Returns
    /// Pair `(arch_ptr, root_ctx)`.
    #[cfg(target_family = "wasm")]
    pub(super) fn wasm_arch_and_root_ctx(&self) -> (*const HostFiberArchPort, StackContextId) {
        let root_ctx = self
            .fibers
            .get(&ROOT_HW_FIBER_ID)
            .map_or(StackContextId(1), |s| s.arch_ctx);
        (&raw const *self.arch, root_ctx)
    }

    /// Returns `(low_sp, high_top)` native stack bounds for the currently executing fiber,
    /// plus `(saved_sp, stack_top)` for all attached parent-handler fibers.
    /// Appends GC scan intervals, handler closure slots, and saved `CAMLparam` chains for the active
    /// fiber and any enclosing parent handler fibers directly into stack-first buffers (`0` heap allocations
    /// when `0` continuations/parents are active).
    ///
    /// # Arguments
    /// * `current_sp` - Active stack pointer of the running fiber.
    /// * `ranges` - Stack-first destination receiving `(low_sp, stack_top)` intervals.
    /// * `handler_slots` - Stack-first destination receiving handler/thunk `*mut u64` slots.
    /// * `local_chains` - Stack-first destination receiving saved `*mut CamlRootsBlock` heads.
    pub(super) fn collect_active_and_parent_gc_scan_into<
        const R: usize,
        const S: usize,
        const C: usize,
    >(
        &mut self,
        current_sp: usize,
        ranges: &mut super::StackFirstBuf<(usize, usize), R>,
        handler_slots: &mut super::StackFirstBuf<*mut u64, S>,
        local_chains: &mut super::StackFirstBuf<*mut CamlRootsBlock, C>,
    ) {
        let mut cur_opt = Some(self.active_fiber);
        let mut is_active = true;
        let arch = &*self.arch;
        let fibers = &mut self.fibers;
        while let Some(slot) = cur_opt.and_then(|fid| fibers.get_mut(&fid)) {
            let sp = if is_active {
                current_sp
            } else {
                local_chains.push(slot.saved_local_roots.as_mut_ptr());
                arch.saved_sp(slot.arch_ctx).unwrap_or(0)
            };
            is_active = false;
            if sp < slot.stack_top {
                ranges.push((sp.max(slot.stack_base), slot.stack_top));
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
    }

    /// Collects GC scan data for the active fiber and all parent handler fibers (`Vec`-backed wrapper).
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
        let mut ranges = super::StackFirstBuf::<(usize, usize), 4>::new((0, 0));
        let mut slots = super::StackFirstBuf::<*mut u64, 16>::new(core::ptr::null_mut());
        let mut chains = super::StackFirstBuf::<*mut CamlRootsBlock, 4>::new(core::ptr::null_mut());
        self.collect_active_and_parent_gc_scan_into(
            current_sp,
            &mut ranges,
            &mut slots,
            &mut chains,
        );
        (
            ranges.as_slice().to_vec(),
            slots.as_slice().to_vec(),
            chains.as_slice().to_vec(),
        )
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
            self.arch
                .saved_sp(slot.arch_ctx)
                .map(|sp| (sp.max(slot.stack_base), slot.stack_top))
        } else {
            None
        };
        let h_ptr = slot.handlers.as_mut_ptr();
        // SAFETY: `slot.handlers` is a heap-pinned `[u64; 3]`.
        let slots = unsafe { vec![h_ptr, h_ptr.add(1), h_ptr.add(2), &raw mut *slot.init_thunk] };
        Some((range, slots, slot.saved_local_roots.as_mut_ptr()))
    }

    /// Appends GC scan data across all unconsumed continuations into stack-first buffers, returning
    /// immediately with `0` allocations when `self.continuations.is_empty()`.
    ///
    /// # Arguments
    /// * `ranges` - Stack-first destination receiving `(low_sp, stack_top)` intervals.
    /// * `slots` - Stack-first destination receiving handler/thunk `*mut u64` slots.
    /// * `chains` - Stack-first destination receiving saved `*mut CamlRootsBlock` heads.
    pub(super) fn collect_all_continuations_minor_scan_into<
        const R: usize,
        const S: usize,
        const C: usize,
    >(
        &mut self,
        ranges: &mut super::StackFirstBuf<(usize, usize), R>,
        slots: &mut super::StackFirstBuf<*mut u64, S>,
        chains: &mut super::StackFirstBuf<*mut CamlRootsBlock, C>,
    ) {
        if self.continuations.is_empty() {
            return;
        }
        let ids: Vec<i64> = self.continuations.keys().copied().collect();
        let scans: Vec<ContinuationGcScan> = ids
            .iter()
            .filter_map(|&cid| self.continuation_gc_scan_data(cid))
            .collect();
        for (r_opt, s_vec, l_chain) in scans {
            if let Some(r) = r_opt {
                ranges.push(r);
            }
            slots.extend_slice(&s_vec);
            if !l_chain.is_null() {
                chains.push(l_chain);
            }
        }
    }

    /// Collects GC scan data across ALL unconsumed continuations for minor GC promotion (`Vec`-backed wrapper).
    ///
    /// # Returns
    /// Tuple of `(stack_ranges, handler_root_slots, saved_local_root_chains)`.
    #[cfg(not(target_family = "wasm"))]
    pub(super) fn all_continuations_minor_scan_data(
        &mut self,
    ) -> (Vec<(usize, usize)>, Vec<*mut u64>, Vec<*mut CamlRootsBlock>) {
        let mut ranges = super::StackFirstBuf::<(usize, usize), 4>::new((0, 0));
        let mut slots = super::StackFirstBuf::<*mut u64, 16>::new(core::ptr::null_mut());
        let mut chains = super::StackFirstBuf::<*mut CamlRootsBlock, 4>::new(core::ptr::null_mut());
        self.collect_all_continuations_minor_scan_into(&mut ranges, &mut slots, &mut chains);
        (
            ranges.as_slice().to_vec(),
            slots.as_slice().to_vec(),
            chains.as_slice().to_vec(),
        )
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
        let dead_slots: Vec<HwFiberSlot> = dead_conts
            .iter()
            .filter_map(|cid| self.continuations.remove(cid))
            .filter_map(|fid| self.fibers.remove(&fid))
            .collect();
        for slot in &dead_slots {
            recycle_fiber_slot(&self.arch, &mut self.stack_pool, slot);
        }
    }
}

/// Destroys `slot.arch_ctx` and recycles `slot.pooled_stack` into `pool` (if non-root).
///
/// # Arguments
/// * `arch` - Owning [`HostFiberArchPort`] context table.
/// * `pool` - Domain-local [`FiberStackPool`] receiving reusable stack segments.
/// * `slot` - Removed [`HwFiberSlot`] to recycle.
fn recycle_fiber_slot(
    arch: &HostFiberArchPort,
    pool: &mut FiberStackPool<HostMemoryPort>,
    slot: &HwFiberSlot,
) {
    let _ = arch.destroy_context(slot.arch_ctx);
    if let Some(stk) = slot.pooled_stack {
        // SAFETY: `slot.arch_ctx` was just destroyed and `slot` was removed from `fibers`.
        let _ = unsafe { pool.recycle(stk) };
    }
}

impl Drop for DomainFiberEngine {
    fn drop(&mut self) {
        while let Some((_, slot)) = self.fibers.pop_first() {
            recycle_fiber_slot(&self.arch, &mut self.stack_pool, &slot);
        }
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
/// Returns [`olang_error::OlangError`] on `mmap` stack or `MajorHeap` allocation failure.
pub(super) fn create_fiber_continuation(
    kind: HwFiberKind,
    eff_mode: EffDispatchMode,
    handlers: [u64; 3],
    init_thunk: u64,
) -> OlangResult<RuntimeValue> {
    with_thread_domain(|tctx| -> OlangResult<i64> {
        let eng = &mut tctx.hw_fibers;
        let fid = eng.next_fiber_id;
        eng.next_fiber_id = eng.next_fiber_id.saturating_add(1);
        let pooled = eng.stack_pool.acquire()?;
        let fid_usize = usize::try_from(fid).unwrap_or(0);
        let (base, len) = (pooled.usable_base_ptr(), pooled.usable_byte_len());
        let tramp: extern "C" fn(usize) -> ! = hw_fiber_entry_trampoline;
        let arch_ctx = eng.arch.init_stack_context(base, len, tramp, fid_usize)?;
        let base_addr = pooled.usable_base_addr();
        let top_addr = pooled.stack_top_aligned16();
        eng.fibers.insert(
            fid,
            HwFiberSlot {
                arch_ctx,
                pooled_stack: Some(pooled),
                stack_base: base_addr,
                stack_top: top_addr,
                parent: None,
                kind,
                eff_mode,
                handlers: Box::new(handlers),
                init_thunk: Box::new(init_thunk),
                started: false,
                saved_exn_handler: AbiPtr64::null(),
                saved_local_roots: AbiPtr64::null(),
            },
        );
        let cid = eng.next_cont_id;
        eng.next_cont_id = eng.next_cont_id.saturating_add(1);
        eng.continuations.insert(cid, fid);
        Ok(cid)
    })
    .and_then(alloc_cont_block)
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
    let ptr = or_raise_invalid_arg(cont_or_fib.as_block_ptr());
    // SAFETY: Overwriting `Field(k, 0)` with immediate sentinel `-1`.
    unsafe { ptr.write(sentinel_word) };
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

/// Executes the managed body of hardware fiber `fid_usize` until completion or uncaught exception,
/// restoring the enclosing parent's domain state and returning `(arch_ptr, parent_ctx)`.
///
/// # Arguments
/// * `fid_usize` - Hardware fiber identifier.
///
/// # Returns
/// Pair `(arch_ptr, parent_ctx)` identifying the parent context to resume.
#[inline(never)]
fn execute_hw_fiber_body(fid_usize: usize) -> (*const HostFiberArchPort, StackContextId) {
    let fid = u64::try_from(fid_usize).unwrap_or(1);
    let ds = ensure_thread_domain_ptr();
    let (kind, init_thunk, cmd) = with_thread_domain(|tctx| {
        let eng = &mut tctx.hw_fibers;
        let cmd = eng.resume_cmd;
        let (k, th) = eng.fibers.get_mut(&fid).map_or(
            (HwFiberKind::Deep, RuntimeValue::UNIT.raw()),
            |slot| {
                slot.started = true;
                (slot.kind, *slot.init_thunk)
            },
        );
        (k, th, cmd)
    });

    let outcome = catch_caml_exception(|| {
        // SAFETY: Running on `fid`'s dedicated stack with isolated `exn_handler`.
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

    with_thread_domain(|tctx| {
        let eng = &mut tctx.hw_fibers;
        eng.yield_event = event;
        let parent_id = eng
            .fibers
            .get(&fid)
            .and_then(|s| s.parent)
            .unwrap_or(ROOT_HW_FIBER_ID);
        eng.active_fiber = parent_id;
        let p_ctx = eng
            .fibers
            .get(&parent_id)
            .map_or(StackContextId(1), |p_slot| {
                // SAFETY: Restoring parent's `exn_handler` and `local_roots` before returning to parent.
                unsafe {
                    (*ds).exn_handler = p_slot.saved_exn_handler;
                    (*ds).local_roots = p_slot.saved_local_roots;
                }
                p_slot.arch_ctx
            });
        (&raw const *eng.arch, p_ctx)
    })
}

/// Hardware entry function (`FiberEntryFn`) invoked on a newly started fiber's native stack.
///
/// # Arguments
/// * `fid_usize` - Hardware fiber identifier passed via the first register argument.
extern "C" fn hw_fiber_entry_trampoline(fid_usize: usize) -> ! {
    let (arch_ptr, parent_ctx) = execute_hw_fiber_body(fid_usize);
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
    let (arch_ptr, parent_ctx) = execute_hw_fiber_body(fid_usize);
    // SAFETY: `arch_ptr` points to the active domain's `HostFiberArchPort` across normal child completion.
    unsafe { (*arch_ptr).wasm_schedule_completed_parent(parent_ctx) };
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
                    unsafe {
                        caml_callback2(
                            handlers[2].cast_signed(),
                            eff_raw.cast_signed(),
                            k_blk.raw().cast_signed(),
                        )
                    }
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
    let switch_opt = with_thread_domain(
        |tctx| -> Option<(*const HostFiberArchPort, StackContextId, StackContextId)> {
            let eng = &mut tctx.hw_fibers;
            eng.update_root_stack_top(anchor_addr);
            let caller_id = eng.active_fiber;
            let caller_ctx = {
                let caller_slot = eng.fibers.get_mut(&caller_id)?;
                // SAFETY: Saving caller's `exn_handler` and `local_roots` before entering `child_fid`.
                unsafe {
                    caller_slot.saved_exn_handler = (*ds).exn_handler;
                    caller_slot.saved_local_roots = (*ds).local_roots;
                }
                caller_slot.arch_ctx
            };
            let child_slot = eng.fibers.get_mut(&child_fid)?;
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
            Some((&raw const *eng.arch, caller_ctx, child_ctx))
        },
    );
    let Some((arch_ptr, caller_ctx, child_ctx)) = switch_opt else {
        raise_continuation_already_resumed();
    };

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
            for slot in core::iter::once(child_fid).filter_map(|fid| eng.fibers.remove(&fid)) {
                recycle_fiber_slot(&eng.arch, &mut eng.stack_pool, &slot);
            }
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
