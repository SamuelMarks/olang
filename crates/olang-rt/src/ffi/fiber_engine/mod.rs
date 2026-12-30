// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Native hardware-coroutine fiber stack pool (`FiberStackPool<M>`), guard-page management, and chained segment growth.

use super::runtime_ops::olang_rt_apply1;
#[cfg(not(target_family = "wasm"))]
use super::{catch_caml_exception, or_raise_invalid_arg};
use super::{ensure_thread_domain_ptr, tls_get_domain_ctx, with_thread_domain};
#[cfg(not(target_family = "wasm"))]
use crate::arch::{ArchCatchOutcome, MachineContext, raw_switch_stacks};
use crate::fiber::DYNAMIC_2KIB_FIBER_BYTES;
#[cfg(not(target_family = "wasm"))]
use crate::ports::FiberArchPort;
use crate::ports::{ArenaRegion, OsMemoryPort};
#[cfg(not(target_family = "wasm"))]
use crate::value::RuntimeValue;
use olang_error::{OlangError, OlangResult};
use std::sync::atomic::AtomicU64;

/// `HwFiberKind`, `EffDispatchMode`, `ResumeCmd`, `ChainedStackSegment`, `DomainFiberEngine`, and continuation tables.
mod continuation_table;
pub(in crate::ffi) use continuation_table::DomainFiberEngine;
pub(in crate::ffi) use continuation_table::{
    CompiledMainFiberSizingGuard, ContinuationGcScan, EffDispatchMode, HwFiberKind,
    consume_cont_or_raw_fiber, create_fiber_continuation,
};
/// `import_slot_chained_contexts`, `promote_yielding_fiber_roots`, and suspended continuation stackmap GC scanning.
mod gc_fiber_roots;
/// `perform_on_active_fiber`, `reperform_and_chain`, `complete_perform_wakeup`, deep/shallow switching, and one-shot traps.
mod perform_and_resume;
pub(in crate::ffi) use perform_and_resume::{
    perform_on_active_fiber, reperform_and_chain, runstack_from_compiler_op,
};
/// `dispatch_effect_stdlib_prim`, `cold_spawn_c_worker_or_raise`, domain C-stack worker, and hardware/WASM fiber trampolines.
mod trampolines_and_prims;
#[cfg(target_family = "wasm")]
pub use trampolines_and_prims::olang_rt_wasm_drive_child_fiber;
pub(in crate::ffi) use trampolines_and_prims::run_on_domain_c_stack;
pub(in crate::ffi) use trampolines_and_prims::{
    classify_fiber_stack_prim_tag, discontinue_from_compiler_op, dispatch_effect_stdlib_prim,
    dispatch_fiber_stack_prim_by_tag, resume_from_compiler_op,
};

#[cfg(not(target_family = "wasm"))]
use perform_and_resume::{pop_and_import_reperformed_inner, raise_stack_overflow};
use trampolines_and_prims::{CStackClosureSlot, invoke_c_stack_slot};
#[cfg(not(target_family = "wasm"))]
use trampolines_and_prims::{
    ChainedCallPacket, build_and_link_chained_segment, cold_reraise_c_stack_exn,
    run_on_domain_c_stack_raw, run_on_domain_c_stack_with_tctx,
};

/// Default maximum number of reusable fiber stack segments retained per domain in [`FiberStackPool`].
pub const DEFAULT_FIBER_POOL_CAPACITY: usize = 8;

/// Root fiber identifier representing the OS thread's initial call stack.
pub(super) const ROOT_HW_FIBER_ID: u64 = 0;

/// Sentinel stored in `Field(k, 0)` once a one-shot continuation `k` has been consumed.
pub(super) const CONSUMED_CONT_SENTINEL: i64 = -1;

/// Process-wide monotonic hardware fiber ID generator (`>= 1`) preventing cross-domain ID collisions.
pub(super) static NEXT_GLOBAL_FIBER_ID: AtomicU64 = AtomicU64::new(1);

/// Process-wide monotonic continuation token generator (`>= 1`) enabling cross-domain migration.
pub(super) static NEXT_GLOBAL_CONT_ID: AtomicU64 = AtomicU64::new(1);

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
    pub(super) arena: ArenaRegion,
    /// Lowest writable byte address above any guard page.
    pub(super) usable_base_addr: usize,
    /// Writable stack byte capacity (`[usable_base_addr .. usable_base_addr + usable_byte_len)`).
    pub(super) usable_byte_len: usize,
    /// Leading `PROT_NONE` guard byte length (`0` when [`FiberGuardMode::Unprotected`]).
    pub(super) guard_bytes: usize,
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
pub(super) const fn host_vm_page_bytes() -> usize {
    crate::ports::WASM_PAGE_BYTES
}

/// Queries the host OS virtual memory page size (`4096` or `16384`).
///
/// # Returns
/// Power-of-two page size in bytes.
#[cfg(not(target_family = "wasm"))]
#[must_use]
pub(super) fn host_vm_page_bytes() -> usize {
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
    pub(super) memory: M,
    /// Baseline segment sizing class (`16 KiB` / `64 KiB` / `8 MiB`).
    pub(super) sizing: FiberSegmentSizing,
    /// Guard-page protection mode.
    pub(super) guard_mode: FiberGuardMode,
    /// Maximum idle segments retained in `free_list` before `munmap` eviction.
    pub(super) max_cached: usize,
    /// LIFO freelist keeping cache-warm stack segments ready for $O(1)$ reuse.
    pub(super) free_list: Vec<PooledFiberStack>,
    /// Cumulative hit/miss/recycle/evict/growth counters.
    pub(super) stats: FiberStackPoolStats,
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
        #[cfg(target_family = "wasm")]
        let arena = self.memory.reserve_arena(total_bytes, align)?;
        #[cfg(not(target_family = "wasm"))]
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
        crate::arch::remove_paused_contexts_in_range(
            stack.usable_base_addr,
            stack.usable_base_addr.saturating_add(stack.usable_byte_len),
        );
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
        crate::arch::remove_paused_contexts_in_range(
            stack.usable_base_addr,
            stack.usable_base_addr.saturating_add(stack.usable_byte_len),
        );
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
pub(super) unsafe fn complete_chained_direct_trampoline(raw_pkt: *mut u8) {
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
pub(super) unsafe fn run_on_chained_fiber_segment_raw(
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
pub(super) unsafe fn run_on_chained_fiber_segment_raw(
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
