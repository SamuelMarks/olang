// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Native hardware-coroutine fiber engine for `Effect.Deep`, `Effect.Shallow`, and OCaml 5.3 `effect` arms.
//!
//! Executes every child fiber on a lazy demand-paged `mmap` native stack via [`HostFiberArchPort`](crate::arch::HostFiberArchPort),
//! isolating `CamlDomainState::{exn_handler, local_roots}` across switches, scanning suspended
//! fiber frames during minor/major GC, and releasing unreachable continuations on major sweep.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
#[cfg(not(target_family = "wasm"))]
use std::sync::{Mutex, OnceLock};

use olang_error::{OlangError, OlangResult};
use olang_types::ocaml_abi::{BlockTag, OcamlInt63, Wosize};

use crate::arch::{ArchCatchOutcome, HostFiberArchPort, MachineContext, arch_try_call};
#[cfg(not(target_family = "wasm"))]
use crate::arch::{
    extract_machine_context_fp, extract_machine_context_sp, raw_switch_stacks,
    remove_paused_context_for_sp,
};
use crate::domain::{AbiPtr64, CamlDomainState, CamlRootsBlock, DomainId};
use crate::fiber::{ClaimedByTargetDomain, DYNAMIC_2KIB_FIBER_BYTES, SuspendedFiber, Unclaimed};
use crate::ports::{ArenaRegion, FiberArchPort, HostMemoryPort, OsMemoryPort, StackContextId};
use crate::value::{CONT_TAG_BYTE, RuntimeValue};

use super::{
    ActiveExnTrap, alloc_exn_packet_named, caml_callback2, catch_caml_exception_in_trap,
    ensure_thread_domain_ctx_ptr, ensure_thread_domain_ptr, or_raise_invalid_arg,
    raise_invalid_arg_err, raise_raw_bucket_noreturn, runtime_ops::olang_rt_apply1,
    tls_get_domain_ctx, with_global_inner, with_thread_domain, write_block_words_unchecked,
};
#[cfg(not(target_family = "wasm"))]
use super::{catch_caml_exception, raise_caml_value_preserving_backtrace};

/// Default maximum number of reusable fiber stack segments retained per domain in [`FiberStackPool`].
pub const DEFAULT_FIBER_POOL_CAPACITY: usize = 8;

/// Root fiber identifier representing the OS thread's initial call stack.
const ROOT_HW_FIBER_ID: u64 = 0;

/// Sentinel stored in `Field(k, 0)` once a one-shot continuation `k` has been consumed.
const CONSUMED_CONT_SENTINEL: i64 = -1;

/// Process-wide monotonic hardware fiber ID generator (`>= 1`) preventing cross-domain ID collisions.
static NEXT_GLOBAL_FIBER_ID: AtomicU64 = AtomicU64::new(1);

/// Process-wide monotonic continuation token generator (`>= 1`) enabling cross-domain migration.
static NEXT_GLOBAL_CONT_ID: AtomicU64 = AtomicU64::new(1);

/// Validated usable byte sizing class for pooled per-domain fiber stack segments.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FiberSegmentSizing {
    /// Lightweight `2 KiB` initial dynamically grown fiber segment (`2,048` bytes = `256` words).
    Dynamic2KiB,
    /// Compact `16 KiB` usable segment (`16,384` bytes).
    Small16KiB,
    /// Standard `64 KiB` usable segment (`65,536` bytes, used for `CamlDomainState::c_stack`).
    Medium64KiB,
}

impl FiberSegmentSizing {
    /// Returns the default fiber stack segment class ([`Self::Dynamic2KiB`], `2,048` bytes = `256` words).
    ///
    /// # Returns
    /// [`Self::Dynamic2KiB`].
    #[must_use]
    pub const fn platform_default() -> Self {
        Self::Dynamic2KiB
    }

    /// Returns the usable stack capacity in bytes for this sizing class.
    ///
    /// # Returns
    /// Usable stack size in bytes.
    #[must_use]
    pub const fn usable_bytes(self) -> usize {
        match self {
            Self::Dynamic2KiB => DYNAMIC_2KIB_FIBER_BYTES,
            Self::Small16KiB => 16 * 1024,
            Self::Medium64KiB => 64 * 1024,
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

    /// Returns the lowest virtual byte address of the leading guard page (`usable_base_addr - guard_bytes`).
    ///
    /// # Returns
    /// Guard-page base address (`== usable_base_addr` when `guard_bytes == 0`).
    #[must_use]
    pub const fn guard_base_addr(&self) -> usize {
        self.usable_base_addr.saturating_sub(self.guard_bytes)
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

/// Returns the leading hardware guard-zone byte size for a [`FiberGuardMode::HardwareProtNone`] segment on Wasm.
///
/// # Returns
/// Guard region byte count.
#[cfg(target_family = "wasm")]
#[must_use]
const fn hardware_guard_region_bytes() -> usize {
    host_vm_page_bytes()
}

/// Returns the leading hardware guard-zone byte size for a [`FiberGuardMode::HardwareProtNone`] segment.
///
/// Reserves `4` pages on Windows (`[PAGE_NOACCESS | 2x PAGE_READWRITE | PAGE_GUARD]`) so `ntdll`
/// VEH dispatch has `12 KiB` of writable stack headroom after a one-shot `PAGE_GUARD` hit, and `1`
/// `PROT_NONE` page on POSIX (`sigaltstack` handles signal frames off-stack).
///
/// # Returns
/// Guard region byte count.
#[cfg(not(target_family = "wasm"))]
#[must_use]
fn hardware_guard_region_bytes() -> usize {
    #[cfg(windows)]
    {
        host_vm_page_bytes().saturating_mul(4)
    }
    #[cfg(not(windows))]
    {
        host_vm_page_bytes()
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
            FiberGuardMode::HardwareProtNone => hardware_guard_region_bytes(),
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
        #[cfg(windows)]
        set_guard_page_protection(stack.arena, stack.guard_bytes, &GuardPageAccess::NoAccess);
        self.stats.recycled = self.stats.recycled.saturating_add(1);
        self.free_list.push(stack);
        Ok(())
    }

    /// Maps a fresh dynamically sized chained stack segment of at least `usable_bytes` (16-byte aligned).
    ///
    /// # Arguments
    /// * `usable_bytes` - Requested writable stack byte capacity.
    ///
    /// # Returns
    /// Newly mapped [`PooledFiberStack`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `OsMemoryPort::allocate_arena` fails.
    pub fn map_sized_segment(&mut self, usable_bytes: usize) -> OlangResult<PooledFiberStack> {
        let rounded = (usable_bytes
            .max(crate::arch::MIN_FIBER_STACK_BYTES)
            .saturating_add(15))
            & !15_usize;
        let fresh = self.map_segment(rounded)?;
        self.stats.pool_misses = self.stats.pool_misses.saturating_add(1);
        self.stats.growth_events = self.stats.growth_events.saturating_add(1);
        Ok(fresh)
    }

    /// Expands `stack` to at least `min_usable_bytes` (doubling capacity), copying the active
    /// downward-growing suffix `[old_top - active_bytes_from_top .. old_top)` to the top of the
    /// new segment, relocating **only** the exact linked frame-pointer chain anchored at
    /// `top_fp_offset_from_top` (never blind raw-integer word scanning!), and releasing `stack`.
    ///
    /// # Arguments
    /// * `stack` - Existing [`PooledFiberStack`] to expand.
    /// * `active_bytes_from_top` - Active byte count below `old_top` (`0..=stack.usable_byte_len`).
    /// * `top_fp_offset_from_top` - Optional byte distance `old_top - top_fp_addr` of the innermost frame pointer.
    /// * `min_usable_bytes` - Minimum required usable byte capacity after growth.
    ///
    /// # Returns
    /// Grown [`PooledFiberStack`] with relocated frame-pointer links at its top.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `active_bytes_from_top > stack.usable_byte_len` or
    /// allocating/releasing arenas fails.
    ///
    /// # Safety
    /// Caller must ensure `stack` is suspended, `top_fp_offset_from_top` (when `Some`) identifies a valid
    /// frame-pointer chain inside `[old_top - active_bytes_from_top .. old_top)`, and no concurrent thread mutates it.
    pub unsafe fn grow_segment(
        &mut self,
        stack: PooledFiberStack,
        active_bytes_from_top: usize,
        top_fp_offset_from_top: Option<usize>,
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
            // SAFETY: Both old and new active ranges are valid, non-overlapping, and exclusively owned.
            unsafe {
                copy_and_relocate_fp_chain(
                    old_end,
                    new_end,
                    active_bytes_from_top,
                    top_fp_offset_from_top,
                );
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

/// Copies `[old_end - active_bytes_from_top .. old_end)` to `[new_end - active_bytes_from_top .. new_end)`
/// and relocates **only** the exact upward-linked frame-pointer chain anchored at `top_fp_offset_from_top`.
///
/// Raw integer locals whose values numerically collide with `[old_active_low .. old_end)` are never touched.
///
/// # Arguments
/// * `old_end` - One-past-end byte address of the old segment.
/// * `new_end` - One-past-end byte address of the grown segment.
/// * `active_bytes_from_top` - Non-zero active byte count copied from the top of the old segment.
/// * `top_fp_offset_from_top` - Optional byte distance `old_end - top_fp_addr` of the innermost frame pointer.
///
/// # Safety
/// Caller must ensure `[old_end - active_bytes_from_top .. old_end)` is readable and disjoint from
/// writable `[new_end - active_bytes_from_top .. new_end)`.
unsafe fn copy_and_relocate_fp_chain(
    old_end: usize,
    new_end: usize,
    active_bytes_from_top: usize,
    top_fp_offset_from_top: Option<usize>,
) {
    let old_active_low = old_end.saturating_sub(active_bytes_from_top);
    let new_active_low = new_end.saturating_sub(active_bytes_from_top);
    let src = core::ptr::with_exposed_provenance::<u8>(old_active_low);
    let dst = core::ptr::with_exposed_provenance_mut::<u8>(new_active_low);
    // SAFETY: Both `[old_active_low..old_end)` and `[new_active_low..new_end)` are valid disjoint ranges.
    unsafe { core::ptr::copy_nonoverlapping(src, dst, active_bytes_from_top) };

    let Some(mut fp_ofs) = top_fp_offset_from_top else {
        return;
    };
    while fp_ofs >= 8 && fp_ofs <= active_bytes_from_top && fp_ofs.trailing_zeros() >= 3 {
        let wptr = core::ptr::with_exposed_provenance_mut::<usize>(new_end.saturating_sub(fp_ofs));
        // SAFETY: `fp_ofs` is 8-byte aligned inside `[8..=active_bytes_from_top]`.
        let saved_old_fp = unsafe { wptr.read() };
        if !(old_active_low..old_end).contains(&saved_old_fp) {
            break;
        }
        let caller_ofs = old_end.saturating_sub(saved_old_fp);
        if caller_ofs >= fp_ofs {
            break;
        }
        // SAFETY: Updating verified caller frame-pointer link word in place.
        unsafe { wptr.write(new_end.saturating_sub(caller_ofs)) };
        fp_ofs = caller_ofs;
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

/// GC scan triple returned for a suspended continuation (`(stack_ranges, handler_slots, saved_local_root_chains)`).
pub(super) type ContinuationGcScan = (Vec<(usize, usize)>, Vec<*mut u64>, Vec<*mut CamlRootsBlock>);

/// Distinguishes root, deep/shallow effect fibers, and the per-domain `64 KiB` C FFI execution stack.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HwFiberKind {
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

/// Paused outer segment link inside a dynamically grown chained fiber stack (`2 KiB -> 4 KiB -> 8 KiB -> ...`).
struct ChainedStackSegment {
    /// Backing pooled/mapped stack segment of the paused outer frame range.
    #[cfg(not(target_family = "wasm"))]
    stack: PooledFiberStack,
    /// Architecture stack context ID while attached to an active domain (`StackContextId(0)` while exported).
    arch_ctx: StackContextId,
    /// Exported [`MachineContext`] snapshot while detached inside the global continuation table.
    #[cfg(not(target_family = "wasm"))]
    exported_mc: Option<MachineContext>,
    /// Lowest writable byte address of `stack`.
    stack_base: usize,
    /// Highest writable 16-byte-aligned top address of `stack`.
    stack_top: usize,
}

/// Detached inner `%reperform` continuation link owned inside an outer fiber's `FiberParentChain`.
struct ChainedInnerFiber {
    /// Globally unique hardware fiber identifier (`>= 1`).
    fid: u64,
    /// Compile-time phantom-typestate token tracking cross-domain migration of this inner link.
    typestate: SuspendedFiber<Unclaimed>,
    /// Exported [`MachineContext`] snapshot on native targets.
    #[cfg(not(target_family = "wasm"))]
    machine_ctx: MachineContext,
    /// Detached [`HwFiberSlot`] (which may itself carry nested `reperform_chain` and `chained_segments`).
    slot: HwFiberSlot,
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
    /// Root / Deep / Shallow / `CStack` classification.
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
    /// Heap-pinned outer exception trap pre-allocated on `c_stack` so `2 KiB` fiber entry allocates zero bytes.
    entry_trap: Box<ActiveExnTrap>,
    /// Dynamically grown outer stack segments paused below the currently executing segment.
    chained_segments: Vec<ChainedStackSegment>,
    /// Explicit `FiberParentChain` owning inner `%reperform` continuations across GC sweep and domain migration.
    reperform_chain: Vec<ChainedInnerFiber>,
    /// Claimed cross-domain continuation typestate witness validated upon TLS `%domain` reload.
    lifecycle: SuspendedFiber<ClaimedByTargetDomain>,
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
    fn total_allocated_chain_bytes(&self) -> usize {
        let cur = self.stack_top.saturating_sub(self.stack_base);
        self.chained_segments.iter().fold(cur, |acc, seg| {
            acc.saturating_add(seg.stack_top.saturating_sub(seg.stack_base))
        })
    }
}

/// Cross-domain suspended continuation record owned by the global continuation registry while unconsumed.
#[cfg(not(target_family = "wasm"))]
struct GlobalSuspendedContinuation {
    /// Globally unique hardware fiber ID (`>= 1`).
    fid: u64,
    /// Unclaimed cross-domain continuation typestate token.
    typestate: SuspendedFiber<Unclaimed>,
    /// Saved register & stack-pointer snapshot exported from the suspending domain's [`HostFiberArchPort`].
    machine_ctx: MachineContext,
    /// Detached fiber stack, chained segments, `%reperform` parent chain, handlers, and `CAMLparam` roots.
    slot: HwFiberSlot,
}

#[cfg(not(target_family = "wasm"))]
/// Returns the process-wide table of unconsumed one-shot continuations supporting cross-domain migration.
///
/// # Returns
/// Reference to the global suspended-continuation mutex map.
fn global_continuation_table() -> &'static Mutex<BTreeMap<i64, GlobalSuspendedContinuation>> {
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
fn next_global_cont_id() -> i64 {
    i64::try_from(NEXT_GLOBAL_CONT_ID.fetch_add(1, Ordering::Relaxed)).unwrap_or(1)
}

/// Flat contiguous map of active and enclosing-parent [`HwFiberSlot`]s on a single domain.
///
/// Using a zero-iterator flat `Vec<(u64, Box<HwFiberSlot>)>` instead of `std::collections::BTreeMap`
/// reduces `opt-level = 0` debug lookup stack frames from `~1.9 KiB` (`12` generic `btree::search` frames)
/// to `< 48` bytes so `2 KiB` (`Dynamic2KiB`) fibers switch with `> 1.2 KiB` of free stack headroom.
#[derive(Default)]
struct FiberSlotMap(
    /// Contiguous `(fiber_id, boxed_slot)` entries (`2..8` active/parent fibers per domain).
    Vec<(u64, Box<HwFiberSlot>)>,
);

impl FiberSlotMap {
    /// Creates an empty [`FiberSlotMap`] pre-reserved for root + C-stack + handler slots.
    ///
    /// # Returns
    /// Fresh [`FiberSlotMap`].
    #[must_use]
    fn new() -> Self {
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
    fn get(&self, id: u64) -> Option<&HwFiberSlot> {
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
    fn get_mut(&mut self, id: u64) -> Option<&mut HwFiberSlot> {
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
    fn insert(&mut self, id: u64, slot: HwFiberSlot) {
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
    fn remove(&mut self, id: u64) -> Option<HwFiberSlot> {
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
    fn pop_first(&mut self) -> Option<(u64, HwFiberSlot)> {
        self.0.pop().map(|(fid, boxed)| (fid, *boxed))
    }

    /// Returns an immutable slice over all `(fiber_id, Box<HwFiberSlot>)` entries.
    ///
    /// # Returns
    /// Slice of `(u64, Box<HwFiberSlot>)` entries.
    const fn entries(&self) -> &[(u64, Box<HwFiberSlot>)] {
        self.0.as_slice()
    }

    /// Returns a mutable slice over all `(fiber_id, Box<HwFiberSlot>)` entries for GC root scanning.
    ///
    /// # Returns
    /// Mutable slice of `(u64, Box<HwFiberSlot>)` entries.
    #[cfg(not(target_family = "wasm"))]
    const fn entries_mut(&mut self) -> &mut [(u64, Box<HwFiberSlot>)] {
        self.0.as_mut_slice()
    }
}

/// Per-domain hardware coroutine scheduler, active fiber table, and stack-root provider.
pub(crate) struct DomainFiberEngine {
    /// Real `aarch64` / `x86_64` context switcher (`Box` gives stable address across switches).
    arch: Box<HostFiberArchPort>,
    /// Per-domain reusable guard-paged `2 KiB` initial fiber stack pool.
    stack_pool: FiberStackPool<HostMemoryPort>,
    /// Per-domain reusable guard-paged `64 KiB` C FFI stack pool (`CamlDomainState::c_stack`).
    c_stack_pool: FiberStackPool<HostMemoryPort>,
    /// Currently executing hardware fiber identifier (`0` on domain root stack).
    active_fiber: u64,
    /// Async-signal-safe low byte address of the currently active segment's `PROT_NONE` guard page (`0` on root).
    active_guard_low: AtomicUsize,
    /// Async-signal-safe one-past-end byte address of the currently active segment's `PROT_NONE` guard page (`0` on root).
    active_guard_high: AtomicUsize,
    /// Writable `stack_base` when running on a `Deep`/`Shallow` effect fiber, or `0` on `Root`/`CStack`.
    active_effect_base: usize,
    /// Stable heap-pinned `*mut MachineContext` of `active_fiber` (`native`).
    #[cfg(not(target_family = "wasm"))]
    active_mc_ptr: *mut MachineContext,
    /// Direct fast-path primary `64 KiB` C-stack worker `*mut MachineContext` (`NULL` while in flight).
    #[cfg(not(target_family = "wasm"))]
    fast_c_mc: *mut MachineContext,
    /// Heap-resident [`CStackExecPacket`] paired 1-to-1 with `fast_c_mc` (`0` stack bytes on `2 KiB` fibers!).
    #[cfg(not(target_family = "wasm"))]
    fast_c_packet: CStackExecPacket,
    /// Heap-resident [`NativePerformSwitchPlan`] mailbox avoiding `96`-byte return slots on `2 KiB` fibers.
    #[cfg(not(target_family = "wasm"))]
    pending_perform_plan: Option<NativePerformSwitchPlan>,
    /// Heap-resident `(pkt_ptr, outer_mc, new_mc)` mailbox avoiding `24`-byte return slots on chained segment growth.
    #[cfg(not(target_family = "wasm"))]
    pending_chained_switch: Option<(
        *mut ChainedCallPacket,
        *mut MachineContext,
        *const MachineContext,
    )>,
    /// Flat contiguous live fiber table keyed by fiber ID (active + enclosing parent fibers on this domain).
    fibers: FiberSlotMap,
    /// Pre-initialized persistent `64 KiB` `HwFiberKind::CStack` `(c_fid, c_mc)` pairs ready for $O(1)$ `raw_switch_stacks`.
    #[cfg(not(target_family = "wasm"))]
    idle_c_workers: Vec<(u64, *mut MachineContext)>,
    /// Mailbox delivering [`CStackExecPacket`] address into [`persistent_c_stack_worker_loop`].
    #[cfg(not(target_family = "wasm"))]
    pending_c_pkt_addr: usize,
    /// Wasm-only domain-local continuation table (`native` uses `global_continuation_table()`).
    #[cfg(target_family = "wasm")]
    continuations: BTreeMap<i64, u64>,
    /// Mailbox holding the pending [`ResumeCmd`] across `switch_stacks`.
    resume_cmd: ResumeCmd,
    /// Mailbox holding the child [`FiberYieldEvent`] across `switch_stacks`.
    yield_event: FiberYieldEvent,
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
    pub(super) fn new(root_stack_top: usize) -> Self {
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
    /// Returns [`OlangError`] if `64 KiB` segment allocation or context setup fails.
    #[cfg(not(target_family = "wasm"))]
    #[inline(never)]
    fn spawn_persistent_c_worker(&mut self) -> OlangResult<(u64, *mut MachineContext)> {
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
    pub(super) fn refresh_active_guard_bounds(&mut self) {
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
    pub(crate) fn active_fiber_guard_range(&self) -> (usize, usize) {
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
    pub(crate) fn set_active_fiber_guard_range_for_probe(&self, lo: usize, hi: usize) {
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
    pub(super) fn is_in_active_fiber_guard_page(&self, fault_addr: usize) -> bool {
        let (lo, hi) = self.active_fiber_guard_range();
        (lo..hi).contains(&fault_addr)
    }

    /// Returns snapshots of `(fiber_2kib_pool_stats, c_stack_64kib_pool_stats)` for this domain.
    ///
    /// # Returns
    /// Pair of [`FiberStackPoolStats`] counters.
    #[must_use]
    pub(super) const fn pool_stats_pair(&self) -> (FiberStackPoolStats, FiberStackPoolStats) {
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
    pub(super) fn active_stack_bounds_for_backtrace(
        &self,
        current_sp: usize,
    ) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut cur_opt = Some(self.active_fiber);
        let mut first = true;
        while let Some(slot) = cur_opt.and_then(|fid| self.fibers.get(fid)) {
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
    pub(super) fn update_root_stack_top(&mut self, candidate_top: usize) {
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
    pub(super) fn wasm_arch_and_root_ctx(&self) -> (*const HostFiberArchPort, StackContextId) {
        let root_ctx = self
            .fibers
            .get(ROOT_HW_FIBER_ID)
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
        let arch = &*self.arch;
        let active_id = self.active_fiber;
        let fibers = &mut self.fibers;
        #[cfg(target_family = "wasm")]
        {
            let mut cur_opt = Some(active_id);
            let mut is_active = true;
            while let Some(slot) = cur_opt.and_then(|fid| fibers.get_mut(fid)) {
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
                for cseg in &slot.chained_segments {
                    let csp = arch.saved_sp(cseg.arch_ctx).unwrap_or(cseg.stack_base);
                    ranges.push((csp.max(cseg.stack_base).min(cseg.stack_top), cseg.stack_top));
                }
                push_slot_handler_slots_into(slot, handler_slots);
                cur_opt = slot.parent;
            }
        }
        #[cfg(not(target_family = "wasm"))]
        for pass_active in [true, false] {
            for (fid_ref, boxed_slot) in fibers.entries_mut() {
                let fid = *fid_ref;
                if (fid == active_id) != pass_active {
                    continue;
                }
                let slot = &mut **boxed_slot;
                if slot.kind == HwFiberKind::CStack && fid != active_id && slot.parent.is_none() {
                    continue;
                }
                let sp = if pass_active {
                    current_sp
                } else {
                    local_chains.push(slot.saved_local_roots.as_mut_ptr());
                    arch.saved_sp(slot.arch_ctx).unwrap_or(0)
                };
                let clamped_low = sp.max(slot.stack_base).min(slot.stack_top);
                ranges.push((clamped_low, slot.stack_top));
                for cseg in &slot.chained_segments {
                    let csp = arch.saved_sp(cseg.arch_ctx).unwrap_or(cseg.stack_base);
                    ranges.push((csp.max(cseg.stack_base).min(cseg.stack_top), cseg.stack_top));
                }
                push_slot_handler_slots_into(slot, handler_slots);
            }
        }
    }

    /// Returns `(stack_base, stack_top)` for the currently active fiber on this domain.
    ///
    /// # Returns
    /// `Some((stack_base, stack_top))` if the active fiber is registered.
    #[must_use]
    pub(super) fn active_fiber_stack_bounds(&self) -> Option<(usize, usize)> {
        self.fibers
            .get(self.active_fiber)
            .map(|s| (s.stack_base, s.stack_top))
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

    /// Returns native stack ranges, handler closure slots, and saved `CAMLparam` chains for a
    /// suspended continuation `cont_id` (including its `chained_segments` and `reperform_chain`).
    ///
    /// # Arguments
    /// * `cont_id` - Monotonic continuation identifier stored inside `Cont_tag`.
    ///
    /// # Returns
    /// `Some((stack_ranges, handler_slots, saved_local_root_chains))` when `cont_id` is live.
    #[cfg(target_family = "wasm")]
    pub(super) fn continuation_gc_scan_data(&mut self, cont_id: i64) -> Option<ContinuationGcScan> {
        let fid = *self.continuations.get(&cont_id)?;
        let slot = self.fibers.get_mut(fid)?;
        let mut ranges = Vec::new();
        let mut slots = Vec::new();
        let mut chains = Vec::new();
        let sp_opt = slot
            .started
            .then(|| self.arch.saved_sp(slot.arch_ctx))
            .flatten();
        collect_detached_slot_gc_scan(
            &self.arch,
            slot,
            sp_opt,
            &mut ranges,
            &mut slots,
            &mut chains,
        );
        Some((ranges, slots, chains))
    }

    /// Looks up GC root scan metadata for unconsumed continuation `cont_id` on native targets.
    ///
    /// # Arguments
    /// * `cont_id` - Monotonic continuation identifier stored inside `Cont_tag`.
    ///
    /// # Returns
    /// `Some((stack_ranges, handler_slots, saved_local_root_chains))` when `cont_id` is live.
    #[cfg(not(target_family = "wasm"))]
    pub(super) fn continuation_gc_scan_data(&self, cont_id: i64) -> Option<ContinuationGcScan> {
        let mut guard = global_continuation_table()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = guard.get_mut(&cont_id)?;
        let mut ranges = Vec::new();
        let mut slots = Vec::new();
        let mut chains = Vec::new();
        let sp_opt = if entry.slot.started {
            let sp = extract_machine_context_sp(&entry.machine_ctx);
            let low = sp.max(entry.slot.stack_base).min(entry.slot.stack_top);
            crate::arch::record_paused_context_with_ptr_for_sp(
                low,
                entry.machine_ctx,
                &raw mut entry.machine_ctx,
            );
            Some(sp)
        } else {
            None
        };
        collect_detached_slot_gc_scan(
            &self.arch,
            &mut entry.slot,
            sp_opt,
            &mut ranges,
            &mut slots,
            &mut chains,
        );
        drop(guard);
        Some((ranges, slots, chains))
    }

    /// Appends GC scan data across all unconsumed continuations into stack-first buffers, returning
    /// immediately with `0` allocations when no continuations are suspended.
    ///
    /// # Arguments
    /// * `ranges` - Stack-first destination receiving `(low_sp, stack_top)` intervals.
    /// * `slots` - Stack-first destination receiving handler/thunk `*mut u64` slots.
    /// * `chains` - Stack-first destination receiving saved `*mut CamlRootsBlock` heads.
    #[cfg(target_family = "wasm")]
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
        let ids: Vec<i64> = self.continuations.keys().copied().collect();
        if ids.is_empty() {
            return;
        }
        let scans: Vec<ContinuationGcScan> = ids
            .iter()
            .filter_map(|&cid| self.continuation_gc_scan_data(cid))
            .collect();
        for (r_vec, s_vec, l_vec) in scans {
            ranges.extend_slice(&r_vec);
            slots.extend_slice(&s_vec);
            chains.extend_slice(&l_vec);
        }
    }

    /// Appends GC scan data across all unconsumed continuations into stack-first buffers on native targets.
    ///
    /// # Arguments
    /// * `ranges` - Stack-first destination receiving `(low_sp, stack_top)` intervals.
    /// * `slots` - Stack-first destination receiving handler/thunk `*mut u64` slots.
    /// * `chains` - Stack-first destination receiving saved `*mut CamlRootsBlock` heads.
    #[cfg(not(target_family = "wasm"))]
    pub(super) fn collect_all_continuations_minor_scan_into<
        const R: usize,
        const S: usize,
        const C: usize,
    >(
        &self,
        ranges: &mut super::StackFirstBuf<(usize, usize), R>,
        slots: &mut super::StackFirstBuf<*mut u64, S>,
        chains: &mut super::StackFirstBuf<*mut CamlRootsBlock, C>,
    ) {
        let ids: Vec<i64> = global_continuation_table()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .keys()
            .copied()
            .collect();
        if ids.is_empty() {
            return;
        }
        let scans: Vec<ContinuationGcScan> = ids
            .iter()
            .filter_map(|&cid| self.continuation_gc_scan_data(cid))
            .collect();
        for (r_vec, s_vec, l_vec) in scans {
            ranges.extend_slice(&r_vec);
            slots.extend_slice(&s_vec);
            chains.extend_slice(&l_vec);
        }
    }

    /// Computes `(active_fiber_words, all_attached_fiber_words)` across this domain's active and parent fibers.
    ///
    /// # Arguments
    /// * `current_sp` - Observed stack pointer of this domain's currently executing fiber.
    ///
    /// # Returns
    /// Pair `(active_stack_words, domain_live_fiber_words)`.
    #[must_use]
    pub(super) fn domain_active_stack_words(&self, current_sp: usize) -> (usize, usize) {
        let mut active_words = 0_usize;
        let mut total_words = 0_usize;
        for (fid_ref, boxed_slot) in self.fibers.entries() {
            let fid = *fid_ref;
            let slot = &**boxed_slot;
            if slot.kind == HwFiberKind::CStack && fid != self.active_fiber && slot.parent.is_none()
            {
                continue;
            }
            let sp = if fid == self.active_fiber {
                current_sp
            } else {
                self.arch.saved_sp(slot.arch_ctx).unwrap_or(slot.stack_top)
            };
            let mut used_words = slot.stack_top.saturating_sub(sp.max(slot.stack_base)) / 8;
            for cseg in &slot.chained_segments {
                let csp = self.arch.saved_sp(cseg.arch_ctx).unwrap_or(cseg.stack_base);
                used_words = used_words
                    .saturating_add(cseg.stack_top.saturating_sub(csp.max(cseg.stack_base)) / 8);
            }
            if fid == self.active_fiber {
                active_words = used_words;
            }
            total_words = total_words.saturating_add(used_words);
        }
        (active_words, total_words)
    }

    /// Computes total used stack words across all unconsumed suspended continuations
    /// (including grown `chained_segments` and nested `%reperform` parent chains).
    ///
    /// # Returns
    /// Cumulative used words across unconsumed continuation fiber segments.
    #[must_use]
    pub(super) fn suspended_continuation_stack_words(&self) -> usize {
        #[cfg(target_family = "wasm")]
        {
            let mut sum = 0_usize;
            for &fid in self.continuations.values() {
                if let Some(slot) = self.fibers.get(fid) {
                    let sp_opt = slot
                        .started
                        .then(|| self.arch.saved_sp(slot.arch_ctx))
                        .flatten();
                    sum = sum.saturating_add(detached_slot_used_words(&self.arch, slot, sp_opt));
                }
            }
            sum
        }
        #[cfg(not(target_family = "wasm"))]
        {
            let guard = global_continuation_table()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut sum = 0_usize;
            for entry in guard.values() {
                let sp_opt = entry
                    .slot
                    .started
                    .then(|| extract_machine_context_sp(&entry.machine_ctx));
                sum = sum.saturating_add(detached_slot_used_words(&self.arch, &entry.slot, sp_opt));
            }
            drop(guard);
            sum
        }
    }

    /// Collects GC scan data across ALL unconsumed continuations for minor GC promotion (`Vec`-backed wrapper).
    ///
    /// # Returns
    /// Tuple of `(stack_ranges, handler_root_slots, saved_local_root_chains)`.
    #[cfg(not(target_family = "wasm"))]
    pub(super) fn all_continuations_minor_scan_data(
        &self,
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

    /// Destroys every unconsumed continuation NOT in `live_cont_ids` after major GC marking,
    /// sweeping both grown `chained_segments` and entire `%reperform` `FiberParentChain` trees.
    ///
    /// # Arguments
    /// * `live_cont_ids` - Set of continuation IDs marked reachable during major GC.
    pub(super) fn sweep_unreachable_continuations(&mut self, live_cont_ids: &BTreeSet<i64>) {
        #[cfg(target_family = "wasm")]
        {
            let dead_conts: Vec<i64> = self
                .continuations
                .keys()
                .copied()
                .filter(|cid| !live_cont_ids.contains(cid))
                .collect();
            let dead_slots: Vec<HwFiberSlot> = dead_conts
                .iter()
                .filter_map(|cid| self.continuations.remove(cid))
                .filter_map(|fid| self.fibers.remove(fid))
                .collect();
            for slot in &dead_slots {
                recycle_fiber_slot(&self.arch, &mut self.stack_pool, slot);
            }
        }
        #[cfg(not(target_family = "wasm"))]
        {
            let dead_entries: Vec<GlobalSuspendedContinuation> = {
                let mut guard = global_continuation_table()
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let dead_cids: Vec<i64> = guard
                    .keys()
                    .copied()
                    .filter(|cid| !live_cont_ids.contains(cid))
                    .collect();
                let mut removed = Vec::with_capacity(dead_cids.len());
                for cid in dead_cids {
                    let _ = guard.remove(&cid).map(|ent| removed.push(ent));
                }
                drop(guard);
                removed
            };
            for entry in &dead_entries {
                recycle_detached_entry_native(
                    &mut self.stack_pool,
                    &entry.machine_ctx,
                    &entry.slot,
                );
            }
        }
    }
}

/// Appends the 3 handler closure pointers and `init_thunk` pointer of `slot` into `handler_slots`.
///
/// # Arguments
/// * `slot` - Mutable [`HwFiberSlot`] owning heap-pinned `handlers` and `init_thunk`.
/// * `handler_slots` - Stack-first destination receiving `*mut u64` root slots.
fn push_slot_handler_slots_into<const S: usize>(
    slot: &mut HwFiberSlot,
    handler_slots: &mut super::StackFirstBuf<*mut u64, S>,
) {
    let h_ptr = slot.handlers.as_mut_ptr();
    // SAFETY: `slot.handlers` is a heap-pinned `[u64; 3]` array.
    unsafe {
        handler_slots.push(h_ptr);
        handler_slots.push(h_ptr.add(1));
        handler_slots.push(h_ptr.add(2));
    }
    handler_slots.push(&raw mut *slot.init_thunk);
}

/// Recursively collects GC stack ranges, handler slots, and non-null `CAMLparam` root chains
/// across `slot`, its grown `chained_segments`, and its `%reperform` `reperform_chain`.
///
/// # Arguments
/// * `arch` - [`HostFiberArchPort`] for Wasm/active context queries.
/// * `slot` - Detached [`HwFiberSlot`] being scanned.
/// * `sp_opt` - Saved stack pointer of `slot`'s innermost segment (`None` if unstarted).
/// * `ranges` - Destination `(low_sp, stack_top)` vector.
/// * `slots` - Destination `*mut u64` root slot vector.
/// * `chains` - Destination non-null `*mut CamlRootsBlock` vector.
fn collect_detached_slot_gc_scan(
    arch: &HostFiberArchPort,
    slot: &mut HwFiberSlot,
    sp_opt: Option<usize>,
    ranges: &mut Vec<(usize, usize)>,
    slots: &mut Vec<*mut u64>,
    chains: &mut Vec<*mut CamlRootsBlock>,
) {
    #[cfg(not(target_family = "wasm"))]
    let _ = core::ptr::from_ref(arch);
    if let Some(sp) = sp_opt {
        ranges.push((sp.max(slot.stack_base).min(slot.stack_top), slot.stack_top));
    }
    for cseg in &mut slot.chained_segments {
        #[cfg(target_family = "wasm")]
        let csp = arch.saved_sp(cseg.arch_ctx).unwrap_or(cseg.stack_base);
        #[cfg(not(target_family = "wasm"))]
        let csp = {
            let mc_ptr = cseg
                .exported_mc
                .as_mut()
                .map_or(core::ptr::null_mut(), core::ptr::from_mut);
            let cmc = cseg.exported_mc.unwrap_or(MachineContext::zeroed());
            let s = extract_machine_context_sp(&cmc).max(cseg.stack_base);
            let low = s.min(cseg.stack_top);
            crate::arch::record_paused_context_with_ptr_for_sp(low, cmc, mc_ptr);
            s
        };
        ranges.push((csp.max(cseg.stack_base).min(cseg.stack_top), cseg.stack_top));
    }
    let h_ptr = slot.handlers.as_mut_ptr();
    // SAFETY: `slot.handlers` is a heap-pinned `[u64; 3]`.
    unsafe {
        slots.push(h_ptr);
        slots.push(h_ptr.add(1));
        slots.push(h_ptr.add(2));
    }
    slots.push(&raw mut *slot.init_thunk);
    let saved_roots = slot.saved_local_roots.as_mut_ptr();
    if !saved_roots.is_null() {
        chains.push(saved_roots);
    }
    for inner in &mut slot.reperform_chain {
        #[cfg(target_family = "wasm")]
        let inner_sp = inner
            .slot
            .started
            .then(|| arch.saved_sp(inner.slot.arch_ctx))
            .flatten();
        #[cfg(not(target_family = "wasm"))]
        let inner_sp = inner.slot.started.then(|| {
            let sp = extract_machine_context_sp(&inner.machine_ctx);
            let low = sp.max(inner.slot.stack_base).min(inner.slot.stack_top);
            crate::arch::record_paused_context_with_ptr_for_sp(
                low,
                inner.machine_ctx,
                &raw mut inner.machine_ctx,
            );
            sp
        });
        collect_detached_slot_gc_scan(arch, &mut inner.slot, inner_sp, ranges, slots, chains);
    }
}

/// Recursively sums used stack words across `slot`, its `chained_segments`, and its `reperform_chain`.
///
/// # Arguments
/// * `arch` - [`HostFiberArchPort`] for saved stack-pointer queries.
/// * `slot` - Detached [`HwFiberSlot`].
/// * `sp_opt` - Optional saved stack pointer of `slot`.
///
/// # Returns
/// Total used 64-bit stack words.
#[must_use]
fn detached_slot_used_words(
    arch: &HostFiberArchPort,
    slot: &HwFiberSlot,
    sp_opt: Option<usize>,
) -> usize {
    #[cfg(not(target_family = "wasm"))]
    let _ = core::ptr::from_ref(arch);
    let mut sum = sp_opt.map_or(0, |sp| {
        slot.stack_top.saturating_sub(sp.max(slot.stack_base)) / 8
    });
    for cseg in &slot.chained_segments {
        #[cfg(target_family = "wasm")]
        let csp = arch.saved_sp(cseg.arch_ctx).unwrap_or(cseg.stack_base);
        #[cfg(not(target_family = "wasm"))]
        let csp = cseg
            .exported_mc
            .as_ref()
            .map_or(cseg.stack_base, extract_machine_context_sp);
        sum = sum.saturating_add(cseg.stack_top.saturating_sub(csp.max(cseg.stack_base)) / 8);
    }
    for inner in &slot.reperform_chain {
        #[cfg(target_family = "wasm")]
        let inner_sp = inner
            .slot
            .started
            .then(|| arch.saved_sp(inner.slot.arch_ctx))
            .flatten();
        #[cfg(not(target_family = "wasm"))]
        let inner_sp = inner
            .slot
            .started
            .then(|| extract_machine_context_sp(&inner.machine_ctx));
        sum = sum.saturating_add(detached_slot_used_words(arch, &inner.slot, inner_sp));
    }
    sum
}

/// Recursively unregisters paused contexts and recycles all stack segments for a detached native continuation
/// (including grown `chained_segments` and nested `%reperform` `FiberParentChain` links).
///
/// # Arguments
/// * `pool` - Domain-local [`FiberStackPool`] receiving recycled/unmapped stack arenas.
/// * `mc` - Exported [`MachineContext`] of `slot`.
/// * `slot` - Detached [`HwFiberSlot`] being reclaimed.
#[cfg(not(target_family = "wasm"))]
fn recycle_detached_entry_native(
    pool: &mut FiberStackPool<HostMemoryPort>,
    mc: &MachineContext,
    slot: &HwFiberSlot,
) {
    remove_paused_context_for_sp(extract_machine_context_sp(mc));
    // SAFETY: `slot` is detached and unreachable; exclusive ownership of its segments is guaranteed.
    let _ = slot.pooled_stack.map(|stk| unsafe { pool.recycle(stk) });
    for cseg in &slot.chained_segments {
        let _ = cseg
            .exported_mc
            .as_ref()
            .map(|cmc| remove_paused_context_for_sp(extract_machine_context_sp(cmc)));
        // SAFETY: `cseg.stack` belongs exclusively to unreachable `slot`.
        let _ = unsafe { pool.recycle(cseg.stack) };
    }
    for inner in &slot.reperform_chain {
        recycle_detached_entry_native(pool, &inner.machine_ctx, &inner.slot);
    }
}

/// Destroys `slot.arch_ctx` and recycles `slot.pooled_stack`, `chained_segments`, and `reperform_chain` into `pool`.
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
    #[cfg(target_family = "wasm")]
    for inner in &slot.reperform_chain {
        recycle_fiber_slot(arch, pool, &inner.slot);
    }
}

impl Drop for DomainFiberEngine {
    fn drop(&mut self) {
        while let Some((_, slot)) = self.fibers.pop_first() {
            let target_pool = if slot.kind == HwFiberKind::CStack {
                &mut self.c_stack_pool
            } else {
                &mut self.stack_pool
            };
            recycle_fiber_slot(&self.arch, target_pool, &slot);
        }
    }
}

/// Exports any domain-bound `chained_segments` contexts on `slot` into `exported_mc` snapshots before
/// publishing `slot` for cross-domain continuation migration.
///
/// # Arguments
/// * `arch` - Suspending domain's [`HostFiberArchPort`].
/// * `slot` - Suspending [`HwFiberSlot`].
#[cfg(not(target_family = "wasm"))]
fn export_slot_chained_contexts(arch: &HostFiberArchPort, slot: &mut HwFiberSlot) {
    for cseg in &mut slot.chained_segments {
        let exported = cseg
            .exported_mc
            .is_none()
            .then(|| arch.export_and_remove_context(cseg.arch_ctx).ok())
            .flatten();
        let _ = exported.map(|mc| {
            cseg.exported_mc = Some(mc);
            cseg.arch_ctx = StackContextId(0);
        });
    }
}

/// Imports any exported `chained_segments` [`MachineContext`] snapshots on `slot` into `arch`
/// when `slot` is claimed by a target domain.
///
/// # Arguments
/// * `arch` - Claiming domain's [`HostFiberArchPort`].
/// * `slot` - Claimed [`HwFiberSlot`].
#[cfg(not(target_family = "wasm"))]
fn import_slot_chained_contexts(arch: &HostFiberArchPort, slot: &mut HwFiberSlot) {
    for cseg in &mut slot.chained_segments {
        let _ = cseg.exported_mc.take().map(|mc| {
            cseg.arch_ctx = arch.import_context(mc);
        });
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

/// Flag enabled while executing a compiled OCaml program via `olang_rt_run_main` so child fibers
/// map demand-paged `Gc.stack_limit` virtual arenas instead of `2 KiB` unit-test probe segments.
static COMPILED_MAIN_FIBER_SIZING: AtomicBool = AtomicBool::new(false);

/// Scoped RAII guard activating demand-paged `Gc.stack_limit` fiber segment sizing during `olang_rt_run_main`.
pub(super) struct CompiledMainFiberSizingGuard {
    /// Previous `COMPILED_MAIN_FIBER_SIZING` state restored on drop.
    prev: bool,
}

impl CompiledMainFiberSizingGuard {
    /// Activates compiled-program demand-paged fiber sizing until the returned guard drops.
    ///
    /// # Returns
    /// Scoped [`CompiledMainFiberSizingGuard`] restoring the prior state on drop.
    #[must_use]
    pub(super) fn enter() -> Self {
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
    let limit_bytes = super::memprof::active_gc_stack_limit_words().saturating_mul(8);
    #[cfg(not(target_family = "wasm"))]
    {
        Some(limit_bytes.max(host_vm_page_bytes()))
    }
    #[cfg(target_family = "wasm")]
    {
        Some(limit_bytes.clamp(65_536, 524_288))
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
pub(super) fn create_fiber_continuation(
    kind: HwFiberKind,
    eff_mode: EffDispatchMode,
    handlers: [u64; 3],
    init_thunk: u64,
) -> OlangResult<RuntimeValue> {
    run_on_domain_c_stack(|| {
        let sp_anchor: u64 = 0;
        let promoted = super::concurrency_and_gc::ensure_promoted_to_major(
            [
                RuntimeValue::from_raw(handlers[0]),
                RuntimeValue::from_raw(handlers[1]),
                RuntimeValue::from_raw(handlers[2]),
                RuntimeValue::from_raw(init_thunk),
            ],
            (&raw const sp_anchor).addr(),
        );
        let [h0, h1, h2, th] = promoted.map(RuntimeValue::raw);
        with_thread_domain(|tctx| -> OlangResult<i64> {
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
            let cid = next_global_cont_id();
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
                            machine_ctx: mc,
                            slot,
                        },
                    );
            }
            Ok(cid)
        })
        .and_then(alloc_cont_block)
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
pub(super) fn consume_cont_or_raw_fiber(cont_or_fib: RuntimeValue) -> u64 {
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
                entry.slot.arch_ctx = eng.arch.import_context(entry.machine_ctx);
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
fn detach_cont_for_reperform(cont_or_fib: RuntimeValue) -> ChainedInnerFiber {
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
                    machine_ctx: mc,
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

/// Raises `Stack_overflow` across the active exception trap (`-> !`).
#[cfg(not(target_family = "wasm"))]
fn raise_stack_overflow() -> ! {
    let pkt = alloc_exn_packet_named("Stack_overflow", &[]);
    // SAFETY: Unwinds across active OCaml exception trap.
    unsafe { raise_raw_bucket_noreturn(pkt.raw()) }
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
            let direct_fn1 = unsafe { super::runtime_ops::decode_unary_zero_cap_code(ds, fn_i64) };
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
            // SAFETY: Restoring parent's `exn_handler`, `local_roots`, and `current_stack` on `exit_ds`.
            unsafe {
                (*exit_ds).exn_handler = p_slot.saved_exn_handler;
                (*exit_ds).local_roots = p_slot.saved_local_roots;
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
extern "C" fn hw_fiber_entry_trampoline(fid_usize: usize) -> ! {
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

/// Promotes `eff_raw`, `handlers`, and the yielding child fiber's private minor roots to `MajorHeap`
/// before publishing a suspended continuation to `global_continuation_table()` in multi-domain mode.
///
/// # Arguments
/// * `ds` - Executing domain's `*mut CamlDomainState`.
/// * `eff_raw` - Performed effect packet word.
/// * `handlers` - `[retc, exnc, effc]` handler closure words.
///
/// # Returns
/// Post-promotion `(eff_raw, handlers)` pair.
///
/// # Safety
/// `ds` must be valid on the calling thread.
#[cfg(not(target_family = "wasm"))]
unsafe fn promote_yielding_fiber_roots(
    ds: *mut CamlDomainState,
    eff_raw: u64,
    handlers: [u64; 3],
) -> (u64, [u64; 3]) {
    let [h0, h1, h2] = handlers;
    let mut rooted_words = [eff_raw, h0, h1, h2];
    let mut frame = CamlRootsBlock {
        next: unsafe { (*ds).local_roots },
        ntables: 1,
        nitems: 4,
        tables: [
            AbiPtr64::from_mut_ptr(rooted_words.as_mut_ptr()),
            AbiPtr64::null(),
            AbiPtr64::null(),
            AbiPtr64::null(),
            AbiPtr64::null(),
        ],
    };
    // SAFETY: `ds` belongs to the calling thread; `frame` is popped immediately after promotion.
    let res = unsafe {
        (*ds).local_roots = AbiPtr64::from_mut_ptr(&raw mut frame);
        let r = super::promote_current_domain_minor();
        (*ds).local_roots = frame.next;
        r
    };
    or_raise_invalid_arg(res);
    let [prom_eff, nh0, nh1, nh2] = rooted_words;
    (prom_eff, [nh0, nh1, nh2])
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
        FiberYieldEvent::Performed(init_eff_raw) => {
            let (eff_raw, next_handlers, k_blk) = run_on_domain_c_stack(|| {
                let cid = next_global_cont_id();
                #[cfg(target_family = "wasm")]
                let (eff, hs) = {
                    with_thread_domain(|tctx| {
                        tctx.hw_fibers.continuations.insert(cid, child_fid);
                    });
                    (init_eff_raw, handlers)
                };
                #[cfg(not(target_family = "wasm"))]
                let (eff, hs) = {
                    let mut eff = init_eff_raw;
                    let mut hs = handlers;
                    if super::active_thread_domain_count() > 1 {
                        // SAFETY: `ds` is valid on the calling domain.
                        (eff, hs) = unsafe { promote_yielding_fiber_roots(ds, eff, hs) };
                    }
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
                                    machine_ctx: mc,
                                    slot,
                                },
                            );
                    }
                    (eff, hs)
                };
                let kb = or_raise_invalid_arg(alloc_cont_block(cid));
                (eff, hs, kb)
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
                        // SAFETY: Calling `effc eff k_blk` (2 curried args) with guaranteed `>= 2304`B headroom.
                        unsafe { caml_callback2(h2, er, kr) }
                    })
                }
                EffDispatchMode::TuplePair => {
                    let pair = run_on_domain_c_stack(|| {
                        let two = or_raise_invalid_arg(Wosize::new(2));
                        let p = or_raise_invalid_arg(with_global_inner(|inner| {
                            inner.major_heap.alloc_shr(
                                two,
                                BlockTag::Structured(0),
                                RuntimeValue::UNIT.raw(),
                                None,
                            )
                        }));
                        // SAFETY: Writing `(eff_raw, k_blk)` into freshly allocated 2-tuple.
                        unsafe { write_block_words_unchecked(p, &[eff_raw, k_blk.raw()]) };
                        p
                    });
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
        // SAFETY: Installing `child_fid`'s saved `exn_handler`, `local_roots`, and `current_stack`.
        unsafe {
            (*ds).exn_handler = child_slot.saved_exn_handler;
            (*ds).local_roots = child_slot.saved_local_roots;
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

/// Collects `child_fid`'s post-switch yield event and recycles finished fiber slots in an isolated leaf frame.
///
/// # Arguments
/// * `child_fid` - Yielded child fiber identifier.
///
/// # Returns
/// Tuple `(post_switch_ds, event, handlers, eff_mode)`.
#[inline(never)]
fn complete_drive_switch(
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

/// Inner implementation of [`drive_fiber_step`] after prologue stack-headroom verification.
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
    child_fid: u64,
    cmd: ResumeCmd,
    shallow_handlers: Option<[u64; 3]>,
) -> i64 {
    let frame_anchor: u64 = 0;
    let anchor_addr = (&raw const frame_anchor).addr();
    // SAFETY: `ds` is valid on the calling thread.
    let Some((arch_ptr, caller_ctx, child_ctx)) =
        (unsafe { prepare_drive_switch(ds, anchor_addr, child_fid, cmd, shallow_handlers) })
    else {
        raise_continuation_already_resumed();
    };

    // SAFETY: Switching from `caller_ctx` to `child_ctx` with zero `OlangResult` stack temporaries.
    unsafe { (*arch_ptr).switch_stacks_or_abort(caller_ctx, child_ctx, raise_invalid_arg_err) };

    let (post_switch_ds, event, handlers, eff_mode) = complete_drive_switch(child_fid);
    // SAFETY: Invoking `retc`/`exnc`/`effc` on parent stack using freshly reloaded `post_switch_ds`.
    unsafe { dispatch_parent_yield_event(post_switch_ds, child_fid, event, handlers, eff_mode) }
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
    // SAFETY: Restoring parent's `exn_handler`, `local_roots`, and `current_stack`.
    let parent_ctx = unsafe {
        (*active_ds).exn_handler = p_slot.saved_exn_handler;
        (*active_ds).local_roots = p_slot.saved_local_roots;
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
        let lf = eng.fibers.get(cur_id).map_or(fallback, |s| s.lifecycle);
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
struct NativePerformSwitchPlan {
    /// Yielding child fiber's `*mut MachineContext`.
    cur_mc: *mut MachineContext,
    /// Enclosing parent fiber's `*const MachineContext`.
    parent_mc: *const MachineContext,
    /// Executing `*mut CamlDomainState`.
    active_ds: *mut CamlDomainState,
    /// Yielding child fiber's `*mut HwFiberSlot`.
    cur_slot: *mut HwFiberSlot,
    /// Enclosing parent fiber ID.
    parent_id: u64,
    /// Parent saved `exn_handler`.
    p_exn: AbiPtr64<u8>,
    /// Parent saved `local_roots`.
    p_roots: AbiPtr64<CamlRootsBlock>,
    /// Parent `current_stack`.
    p_cur_stk: AbiPtr64<u8>,
    /// Parent guard low byte address.
    p_lo: usize,
    /// Parent guard high byte address.
    p_hi: usize,
    /// Parent effect base (`0` for root/`CStack`).
    p_eff_base: usize,
    /// Parent `*mut MachineContext`.
    p_mc_ptr: *mut MachineContext,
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
pub(super) unsafe fn perform_on_active_fiber(ds: *mut CamlDomainState, eff_raw: u64) -> i64 {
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

/// Materializes the most recently attached [`ChainedInnerFiber`] from the active fiber's
/// `reperform_chain` onto the currently executing domain and returns its fiber ID (`>= 1`).
///
/// # Arguments
/// * `refreshed_ds` - Reloaded `*mut CamlDomainState` on the resuming domain.
///
/// # Returns
/// Imported inner hardware fiber identifier (`>= 1`).
fn pop_and_import_reperformed_inner(refreshed_ds: *mut CamlDomainState) -> u64 {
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
                link.slot.arch_ctx = eng.arch.import_context(link.machine_ctx);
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
pub(super) unsafe fn reperform_and_chain(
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
fn prim_arg_u64(params: &[i64], idx: usize) -> u64 {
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
unsafe fn raw_params_slice<'a>(num_args: i64, arg_ptr: *const i64) -> &'a [i64] {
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

/// Leaf handler for `%resume` inside [`dispatch_fiber_stack_prim_by_tag`], chaining a `2x`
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
unsafe fn dispatch_resume_prim_leaf(num_args: i64, arg_ptr: *const i64) -> i64 {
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
unsafe fn dispatch_shallow_continue_prim_leaf(num_args: i64, arg_ptr: *const i64) -> i64 {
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

/// Classifies `prim_bytes` into a compact `1..=5` fiber-stack primitive tag (`0` for non-fiber primitives)
/// on `c_stack` so `olang_rt_stdlib_prim` performs zero `&[u8]` slice matching on `2 KiB` fibers.
///
/// # Arguments
/// * `prim_bytes` - Raw UTF-8 primitive name bytes.
///
/// # Returns
/// `1..=5` for fiber-stack primitives, or `0` for regular `c_stack` primitives.
#[must_use]
pub(super) const fn classify_fiber_stack_prim_tag(prim_bytes: &[u8]) -> u8 {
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
pub(super) unsafe fn dispatch_fiber_stack_prim_by_tag(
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
            super::backtrace::handle_raise_with_backtrace(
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
pub(super) unsafe fn discontinue_from_compiler_op(
    ds: *mut CamlDomainState,
    cont_or_fib: i64,
    exn_val: i64,
) -> i64 {
    let fid = consume_cont_or_raw_fiber(RuntimeValue::from_raw(cont_or_fib.cast_unsigned()));
    // SAFETY: Discontinuing `fid` with `exn_val`.
    unsafe { drive_fiber_step(ds, fid, ResumeCmd::RaiseExn(exn_val.cast_unsigned()), None) }
}

/// Captures up to `max_raw` frame-pointer return PCs from an unconsumed `Cont_tag` fiber stack
/// without consuming the continuation (`caml_get_continuation_callstack`).
///
/// # Arguments
/// * `cont_raw` - Raw `Cont_tag` block word.
/// * `max_raw` - Tagged maximum frame count word.
///
/// # Returns
/// Allocated OCaml `raw_backtrace` (`int array`) word.
fn inspect_continuation_callstack(cont_raw: u64, max_raw: u64) -> i64 {
    let max_n = RuntimeValue::from_raw(max_raw)
        .to_int63()
        .map_or(16, OcamlInt63::raw);
    let max_frames = usize::try_from(max_n.max(0)).unwrap_or(0).min(4096);
    let cont_rv = RuntimeValue::from_raw(cont_raw);
    if max_frames == 0 || cont_rv.is_immediate() {
        return RuntimeValue::atom(BlockTag::Structured(0))
            .raw()
            .cast_signed();
    }
    // SAFETY: `cont_rv` is a non-immediate `Cont_tag` block.
    let cid = unsafe { cont_rv.read_field(0) }
        .ok()
        .and_then(|v| v.to_int63().ok())
        .map_or(CONSUMED_CONT_SENTINEL, OcamlInt63::raw);
    if cid <= 0 {
        return RuntimeValue::atom(BlockTag::Structured(0))
            .raw()
            .cast_signed();
    }
    #[cfg(target_family = "wasm")]
    {
        let _ = (cid, max_frames);
        RuntimeValue::atom(BlockTag::Structured(0))
            .raw()
            .cast_signed()
    }
    #[cfg(not(target_family = "wasm"))]
    {
        let bounds_opt = {
            let guard = global_continuation_table()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.get(&cid).filter(|e| e.slot.started).map(|e| {
                let mut segs = Vec::with_capacity(e.slot.chained_segments.len().saturating_add(1));
                let sp = extract_machine_context_sp(&e.machine_ctx);
                let low = sp.max(e.slot.stack_base).min(e.slot.stack_top);
                crate::arch::record_paused_context_for_sp(low, e.machine_ctx);
                segs.push((low, e.slot.stack_top));
                for cseg in e.slot.chained_segments.iter().rev() {
                    let cmc = cseg.exported_mc.unwrap_or(MachineContext::zeroed());
                    let csp = extract_machine_context_sp(&cmc).max(cseg.stack_base);
                    let clow = csp.min(cseg.stack_top);
                    crate::arch::record_paused_context_for_sp(clow, cmc);
                    segs.push((clow, cseg.stack_top));
                }
                (extract_machine_context_fp(&e.machine_ctx), segs)
            })
        };
        let pcs = bounds_opt.map_or_else(Vec::new, |(fp, ranges)| {
            super::backtrace::walk_callstack_pcs_within_ranges(fp, &ranges, max_frames)
        });
        super::backtrace::alloc_raw_backtrace_array(&pcs)
            .raw()
            .cast_signed()
    }
}

/// Returns `(fiber_2kib_pool_stats, c_stack_64kib_pool_stats)` for the calling domain.
///
/// # Returns
/// Pair of [`FiberStackPoolStats`] snapshots (`(fiber_pool, c_stack_pool)`).
#[must_use]
pub fn current_domain_fiber_pool_stats() -> (FiberStackPoolStats, FiberStackPoolStats) {
    let _ = ensure_thread_domain_ptr();
    with_thread_domain(|tctx| tctx.hw_fibers.pool_stats_pair())
}

/// Async-signal-safe lock-free check testing whether `fault_addr` lies inside the calling thread's
/// currently active pooled fiber or C-stack segment `PROT_NONE` guard page.
///
/// # Arguments
/// * `fault_addr` - Faulting virtual byte address reported by `siginfo_t::si_addr` or Windows `VEH`.
///
/// # Returns
/// `true` iff the calling thread is attached and `fault_addr` falls inside its active guard page.
#[must_use]
pub fn is_fault_in_current_domain_fiber_guard(fault_addr: usize) -> bool {
    let raw = tls_get_domain_ctx();
    if raw.is_null() {
        return false;
    }
    // SAFETY: `raw` is the calling OS thread's live `ThreadDomainContext` pointer in lock-free TLS.
    unsafe { (*raw).hw_fibers.is_in_active_fiber_guard_page(fault_addr) }
}

/// Stack-pinned invocation slot bridging [`run_on_domain_c_stack`] to monomorphic [`run_on_domain_c_stack_raw`].
struct CStackClosureSlot<F, R> {
    /// Closure consumed once inside [`invoke_c_stack_slot`].
    func: core::mem::ManuallyDrop<F>,
    /// Output written upon normal return from `func`.
    out: core::mem::MaybeUninit<R>,
}

/// Zero-branch trampoline invoking `CStackClosureSlot::func` and storing its return value into `out`.
///
/// # Arguments
/// * `raw` - Non-null pointer to an initialized [`CStackClosureSlot<F, R>`].
///
/// # Safety
/// Caller must ensure `raw` points to a live [`CStackClosureSlot<F, R>`] whose `func` has not yet been taken.
unsafe fn invoke_c_stack_slot<F: FnOnce() -> R, R>(raw: *mut u8) {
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
struct CStackExecPacket {
    /// Function pointer executing the C/runtime closure.
    trampoline: unsafe fn(*mut u8),
    /// Erased pointer to [`CStackClosureSlot`].
    ctx_ptr: *mut u8,
    /// Calling `2 KiB` fiber identifier.
    caller_fid: u64,
    /// `true` when executed on a secondary worker from `idle_c_workers` (`false` for `fast_c_mc`).
    recycle_to_idle: bool,
    /// Caller fiber's `*mut MachineContext` at switch entry.
    fast_caller_mc: *mut MachineContext,
    /// Executing C-stack worker's `*mut MachineContext`.
    fast_c_mc: *mut MachineContext,
    /// Saved `CamlDomainState::current_stack` restored upon return.
    prev_cur_stk: AbiPtr64<u8>,
    /// Saved `CamlDomainState::c_stack` restored upon return.
    prev_c_stk: AbiPtr64<u8>,
    /// Outcomes captured by `catch_caml_exception` on the `64 KiB` C stack.
    outcome: ArchCatchOutcome,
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
    fn empty() -> Self {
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
extern "C" fn persistent_c_stack_worker_loop(c_fid_usize: usize) -> ! {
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
unsafe fn run_on_domain_c_stack_raw(trampoline: unsafe fn(*mut u8), ctx_ptr: *mut u8) {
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
fn cold_spawn_c_worker_or_raise(eng: &mut DomainFiberEngine) -> (u64, *mut MachineContext) {
    or_raise_invalid_arg(eng.spawn_persistent_c_worker())
}

/// Cold fallback re-raising an exception caught on `CamlDomainState::c_stack` back onto the calling fiber.
///
/// # Arguments
/// * `exn_raw` - Raw 64-bit OCaml exception packet word.
#[cfg(not(target_family = "wasm"))]
#[cold]
#[inline(never)]
fn cold_reraise_c_stack_exn(exn_raw: u64) -> ! {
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
    raw_tctx: *mut super::ThreadDomainContext,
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
unsafe fn run_on_domain_c_stack_with_tctx(
    raw_tctx: *mut super::ThreadDomainContext,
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
unsafe fn run_on_domain_c_stack_raw(trampoline: unsafe fn(*mut u8), ctx_ptr: *mut u8) {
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
pub(crate) fn run_on_domain_c_stack<R, F: FnOnce() -> R>(body: F) -> R {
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
struct ChainedCallPacket {
    /// Owning hardware fiber ID (`>= 1`).
    fid: u64,
    /// Heap-pinned `*mut ActiveExnTrap` pre-allocated on `c_stack` (`0` stack bytes on the grown segment).
    trap_ptr: *mut ActiveExnTrap,
    /// Monomorphic trampoline invoking [`CStackClosureSlot`].
    trampoline: unsafe fn(*mut u8),
    /// Erased pointer to [`CStackClosureSlot`].
    ctx_ptr: *mut u8,
    /// Captured `ArchCatchOutcome` (`Returned` or `Raised`) from the grown segment.
    outcome: ArchCatchOutcome,
    /// Departing grown segment `PooledFiberStack` to recycle once back on the outer segment.
    finished_seg: Option<PooledFiberStack>,
    /// Departing grown segment `StackContextId` to destroy once back on the outer segment.
    finished_ctx: StackContextId,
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
fn build_and_link_chained_segment(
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

/// Direct monomorphic request passed to [`run_on_domain_c_stack_raw`] when chaining a `2x` fiber segment
/// (`0` generic `CStackClosureSlot` / wrapper frames between [`run_on_chained_fiber_segment_raw`] and `c_stack`).
#[cfg(not(target_family = "wasm"))]
struct ChainedAllocDirectReq {
    /// Low-headroom hardware fiber identifier.
    target_fid: u64,
    /// Minimum writable headroom required by the callee.
    min_needed_bytes: usize,
    /// Monomorphic callback reading `ctx_ptr`.
    trampoline: unsafe fn(*mut u8),
    /// Erased pointer to [`CStackClosureSlot`].
    ctx_ptr: *mut u8,
}

/// Monomorphic `c_stack` trampoline allocating and linking a `2x` grown segment into `eng.pending_chained_switch`.
///
/// # Arguments
/// * `raw_req` - Non-null pointer to [`ChainedAllocDirectReq`].
///
/// # Safety
/// Caller must ensure `raw_req` points to a valid [`ChainedAllocDirectReq`] on the paused outer segment.
#[cfg(not(target_family = "wasm"))]
unsafe fn alloc_chained_direct_trampoline(raw_req: *mut u8) {
    // SAFETY: `raw_req` points to `req` on the paused outer segment.
    let req = unsafe {
        &*core::ptr::with_exposed_provenance::<ChainedAllocDirectReq>(raw_req.expose_provenance())
    };
    let target_fid = req.target_fid;
    let min_needed_bytes = req.min_needed_bytes;
    let trampoline = req.trampoline;
    let ctx_ptr = req.ctx_ptr;
    let limit_words = super::memprof::active_gc_stack_limit_words();
    let ds = ensure_thread_domain_ptr();
    let opt = with_thread_domain(|tctx| {
        let eng = &mut tctx.hw_fibers;
        let (cur_chain_bytes, prev_seg_len) = eng.fibers.get(target_fid).map_or((0, 0), |slot| {
            (
                slot.total_allocated_chain_bytes(),
                slot.stack_top.saturating_sub(slot.stack_base),
            )
        });
        let next_bytes = prev_seg_len
            .saturating_mul(2)
            .max(min_needed_bytes.next_power_of_two())
            .max(DYNAMIC_2KIB_FIBER_BYTES.saturating_mul(2));
        if cur_chain_bytes.saturating_add(next_bytes) / 8 > limit_words {
            return None;
        }
        Some(build_and_link_chained_segment(
            eng, ds, target_fid, next_bytes, trampoline, ctx_ptr,
        ))
    });
    if let Some(res) = opt {
        let triple = or_raise_invalid_arg(res);
        with_thread_domain(|tctx| {
            tctx.hw_fibers.pending_chained_switch = Some(triple);
        });
    }
}

/// Monomorphic `c_stack` trampoline freeing a completed `*mut ChainedCallPacket` and recycling its grown segment.
///
/// # Arguments
/// * `raw_pkt` - Non-null `*mut ChainedCallPacket` cast to `*mut u8`.
///
/// # Safety
/// Caller must pass a `*mut ChainedCallPacket` allocated by `Box::into_raw` exactly once.
#[cfg(not(target_family = "wasm"))]
unsafe fn complete_chained_direct_trampoline(raw_pkt: *mut u8) {
    // SAFETY: `raw_pkt` was allocated by `Box::into_raw` and is now exclusively owned by the outer segment.
    let mut pkt = unsafe {
        Box::from_raw(core::ptr::with_exposed_provenance_mut::<ChainedCallPacket>(
            raw_pkt.expose_provenance(),
        ))
    };
    // SAFETY: `pkt.trap_ptr` was allocated by `Box::into_raw` in `build_and_link_chained_segment`.
    let _ = (!pkt.trap_ptr.is_null()).then(|| unsafe { Box::from_raw(pkt.trap_ptr) });
    let fin_ctx = pkt.finished_ctx;
    let fin_seg = pkt.finished_seg.take();
    with_thread_domain(|tctx| {
        let eng = &mut tctx.hw_fibers;
        let _ = eng.arch.destroy_context(fin_ctx);
        // SAFETY: `fin_ctx` was destroyed after jumping back to `outer_ctx`.
        let _ = fin_seg.map(|seg| unsafe { eng.stack_pool.recycle(seg) });
    });
}

/// Allocates and links a `2x` grown segment via [`run_on_domain_c_stack_with_tctx`] in an isolated leaf
/// frame so `ChainedAllocDirectReq` (`40`B) pops BEFORE `raw_switch_stacks` and completion teardown.
///
/// # Arguments
/// * `raw_tctx` - Non-null `*mut ThreadDomainContext` of the calling thread.
/// * `target_fid` - Low-headroom hardware fiber identifier.
/// * `min_needed_bytes` - Required writable byte headroom.
/// * `trampoline` - Monomorphic callback reading `ctx_ptr`.
/// * `ctx_ptr` - Erased pointer to [`CStackClosureSlot`].
///
/// # Returns
/// Triple `(pkt_ptr, outer_mc, new_mc)`.
#[cfg(not(target_family = "wasm"))]
#[inline(never)]
fn request_chained_segment_leaf(
    raw_tctx: *mut super::ThreadDomainContext,
    target_fid: u64,
    min_needed_bytes: usize,
    trampoline: unsafe fn(*mut u8),
    ctx_ptr: *mut u8,
) -> (
    *mut ChainedCallPacket,
    *mut MachineContext,
    *const MachineContext,
) {
    let mut req = ChainedAllocDirectReq {
        target_fid,
        min_needed_bytes,
        trampoline,
        ctx_ptr,
    };
    // SAFETY: `req` lives on this leaf frame across `alloc_chained_direct_trampoline` on `c_stack`.
    unsafe {
        run_on_domain_c_stack_with_tctx(
            raw_tctx,
            alloc_chained_direct_trampoline,
            (&raw mut req).cast::<u8>(),
        );
        (*raw_tctx)
            .hw_fibers
            .pending_chained_switch
            .take()
            .unwrap_or_else(|| raise_stack_overflow())
    }
}

/// Tears down a completed [`ChainedCallPacket`] and recycles its grown segment on `c_stack`,
/// returning any uncaught OCaml exception bits so caller frames pop before unwinding.
///
/// # Arguments
/// * `pkt_ptr` - Heap-allocated `*mut ChainedCallPacket`.
///
/// # Returns
/// `Some(exn_raw)` when the chained segment raised an exception, or `None` on normal return.
#[cfg(not(target_family = "wasm"))]
#[inline(never)]
fn complete_chained_segment_on_c_stack(pkt_ptr: *mut ChainedCallPacket) -> Option<u64> {
    // SAFETY: Reading `outcome` before freeing `pkt_ptr` directly on `c_stack` (`0` generic closure frames!).
    let outcome = unsafe {
        let out = (*pkt_ptr).outcome;
        run_on_domain_c_stack_raw(complete_chained_direct_trampoline, pkt_ptr.cast::<u8>());
        out
    };
    match outcome {
        ArchCatchOutcome::Raised(exn_raw) => Some(exn_raw),
        ArchCatchOutcome::Returned(_) => None,
    }
}

/// Monomorphic dispatcher running `trampoline(ctx_ptr)` in place when `min_needed_bytes` of stack
/// headroom remains on the active fiber (or on `WebAssembly`), or chaining a `2x` segment otherwise.
///
/// # Arguments
/// * `min_needed_bytes` - Required writable byte headroom above `slot.stack_base`.
/// * `trampoline` - Monomorphic callback reading `ctx_ptr`.
/// * `ctx_ptr` - Erased pointer to [`CStackClosureSlot`].
///
/// # Safety
/// Caller must ensure `trampoline(ctx_ptr)` is valid to invoke once.
#[cfg(target_family = "wasm")]
unsafe fn run_on_chained_fiber_segment_raw(
    min_needed_bytes: usize,
    trampoline: unsafe fn(*mut u8),
    ctx_ptr: *mut u8,
) {
    let _ = min_needed_bytes;
    // SAFETY: Forwarding call on single-threaded WebAssembly linear stack.
    unsafe { trampoline(ctx_ptr) };
}

/// Monomorphic dispatcher running `trampoline(ctx_ptr)` in place when `min_needed_bytes` of stack
/// headroom remains on the active fiber, or chaining a `2x` segment up to `Gc.control.stack_limit`.
///
/// # Arguments
/// * `min_needed_bytes` - Required writable byte headroom above `slot.stack_base`.
/// * `trampoline` - Monomorphic callback reading `ctx_ptr`.
/// * `ctx_ptr` - Erased pointer to [`CStackClosureSlot`].
///
/// # Safety
/// Caller must ensure `trampoline(ctx_ptr)` is valid to invoke once.
#[cfg(not(target_family = "wasm"))]
unsafe fn run_on_chained_fiber_segment_raw(
    min_needed_bytes: usize,
    trampoline: unsafe fn(*mut u8),
    ctx_ptr: *mut u8,
) {
    let sp_anchor: u64 = 0;
    let raw_tctx = tls_get_domain_ctx();
    if !raw_tctx.is_null() {
        // SAFETY: `raw_tctx` is the calling thread's live `ThreadDomainContext` in TLS.
        let eff_base = unsafe { (*raw_tctx).hw_fibers.active_effect_base };
        if eff_base != 0 {
            let caller_sp = (&raw const sp_anchor).addr();
            if caller_sp < eff_base.saturating_add(min_needed_bytes) {
                // SAFETY: Chaining a `2x` segment directly via `request_chained_segment_leaf` (`saves 112B`!).
                let raised = unsafe {
                    let fid = (*raw_tctx).hw_fibers.active_fiber;
                    let (pkt_ptr, outer_mc, new_mc) = request_chained_segment_leaf(
                        raw_tctx,
                        fid,
                        min_needed_bytes,
                        trampoline,
                        ctx_ptr,
                    );
                    raw_switch_stacks(outer_mc, new_mc);
                    complete_chained_segment_on_c_stack(pkt_ptr)
                };
                if let Some(exn_raw) = raised {
                    cold_reraise_c_stack_exn(exn_raw);
                }
                return;
            }
        }
    }
    // SAFETY: Sufficient headroom remains on the active segment (or running on Root/CStack).
    unsafe { trampoline(ctx_ptr) };
}

/// Zero-branch generic wrapper running `body` on a `2x` chained fiber stack segment whenever
/// the active `Deep`/`Shallow` fiber has fewer than `min_needed_bytes` remaining above `stack_base`.
///
/// # Arguments
/// * `min_needed_bytes` - Minimum free writable bytes required on the active fiber segment.
/// * `body` - Closure executed with guaranteed stack headroom.
///
/// # Returns
/// Return value of `body` (propagating any raised OCaml exception).
pub(super) fn run_on_chained_fiber_segment_if_low_headroom<R, F: FnOnce() -> R>(
    min_needed_bytes: usize,
    body: F,
) -> R {
    let mut slot = CStackClosureSlot {
        func: core::mem::ManuallyDrop::new(body),
        out: core::mem::MaybeUninit::uninit(),
    };
    // SAFETY: `slot` lives on the caller stack until `run_on_chained_fiber_segment_raw` returns or unwinds.
    unsafe {
        run_on_chained_fiber_segment_raw(
            min_needed_bytes,
            invoke_c_stack_slot::<F, R>,
            (&raw mut slot).cast::<u8>(),
        );
        slot.out.assume_init()
    }
}

/// Prologue stack-limit check and `2x` chained segment growth entrypoint (`@olang_rt_grow_fiber_stack_call`).
///
/// Executes `closure_raw(arg_raw)` in place when the active stack has at least `min_needed_bytes`
/// remaining above `stack_base`, or chains a `2x` segment (`2 KiB -> 4 KiB -> 8 KiB -> ...`) up to
/// `Gc.control.stack_limit` (raising catchable OCaml `Stack_overflow` when `stack_limit` is exceeded).
///
/// # Arguments
/// * `min_needed_bytes` - Minimum free writable bytes required on the active fiber segment.
/// * `closure_raw` - Raw OCaml `Closure_tag` word to apply.
/// * `arg_raw` - Raw OCaml argument word passed to `closure_raw`.
///
/// # Returns
/// Raw return word from `closure_raw(arg_raw)`.
///
/// # Safety
/// Caller must pass valid live OCaml runtime values in `closure_raw` and `arg_raw`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_grow_fiber_stack_call(
    min_needed_bytes: usize,
    closure_raw: i64,
    arg_raw: i64,
) -> i64 {
    run_on_chained_fiber_segment_if_low_headroom(min_needed_bytes, || {
        let ds = ensure_thread_domain_ptr();
        // SAFETY: Caller upholds live OCaml runtime values for `closure_raw` and `arg_raw`.
        unsafe { olang_rt_apply1(ds, closure_raw, arg_raw) }
    })
}

/// Diagnostic certification probe verifying internal `build_and_link_chained_segment` unknown-fiber rollback
/// and `pop_and_import_reperformed_inner` empty-chain rejection without `#[cfg(test)]` binary skew.
///
/// # Returns
/// Pair `(unknown_fiber_rolled_back, empty_reperform_chain_raised)`.
#[cfg(not(target_family = "wasm"))]
#[must_use]
pub fn probe_internal_fiber_chain_rollbacks() -> (bool, bool) {
    let ds = ensure_thread_domain_ptr();
    let rollback_err = with_thread_domain(|tctx| {
        build_and_link_chained_segment(
            &mut tctx.hw_fibers,
            ds,
            999_999,
            4096,
            complete_chained_direct_trampoline,
            core::ptr::null_mut(),
        )
        .is_err()
    });
    let empty_chain_out = catch_caml_exception(|| {
        let _ = pop_and_import_reperformed_inner(ds);
        RuntimeValue::UNIT
    });
    (
        rollback_err,
        matches!(empty_chain_out, ArchCatchOutcome::Raised(_)),
    )
}
