// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! WebAssembly linear-memory `64 KiB` page arena manager and WASI / freestanding host I/O ports.

use super::{ArenaRegion, OsMemoryPort, validate_arena_request};
use olang_error::{OlangError, OlangResult};
use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

/// WebAssembly linear memory page size in bytes (`64 KiB` = `2` `32 KiB` `BiBOP` slabs per page).
pub const WASM_PAGE_BYTES: usize = 65_536;

/// Canonical OCaml `Sys_error` message raised when `Domain.spawn` is invoked without `+atomics`.
pub const SINGLE_THREADED_WASM_SPAWN_ERR: &str =
    "Domain.spawn: target requires wasm32-wasip1-threads (+atomics)";

/// Injectable linear-memory page growth callback returning `Some(new_region_base_addr)` or `None` on OOM.
pub type WasmMemoryGrowFn = fn(delta_pages: usize) -> Option<usize>;

/// Interior free-range and active-region bookkeeping state of [`WasmPageArenaManager`].
#[derive(Debug, Default)]
struct WasmPageArenaState {
    /// Sorted non-overlapping, coalesced free linear-memory intervals `(start_addr -> byte_len)`.
    free_ranges: BTreeMap<usize, usize>,
    /// Currently allocated regions `(raw_base_addr -> raw_byte_len)` tracking double-free safety.
    active_regions: BTreeMap<usize, usize>,
    /// Monotonic identifier generator for allocated [`ArenaRegion`] descriptors.
    next_region_id: u64,
    /// Cumulative count of `64 KiB` Wasm pages obtained from `grow_fn`.
    grown_pages: usize,
    /// Cumulative count of `reset_arena_pages` (`memory.fill` zeroing) calls completed.
    reset_count: u64,
}

/// Pure-Rust WebAssembly `64 KiB` page arena manager carving `32 KiB` `BiBOP` slabs and nurseries
/// directly from `memory.grow` with coalescing free-range recycling (`0` `libc` / `dlmalloc` overhead).
#[derive(Debug)]
pub struct WasmPageArenaManager {
    /// Injectable `64 KiB`-page linear-memory growth provider.
    grow_fn: WasmMemoryGrowFn,
    /// Synchronized free-range tree and active allocation map.
    state: Mutex<WasmPageArenaState>,
}

impl WasmPageArenaManager {
    /// Creates a new [`WasmPageArenaManager`] backed by `grow_fn`.
    ///
    /// # Arguments
    /// * `grow_fn` - Callback growing linear memory by `delta_pages` (`64 KiB` each).
    ///
    /// # Returns
    /// Fresh [`WasmPageArenaManager`].
    #[must_use]
    pub const fn new(grow_fn: WasmMemoryGrowFn) -> Self {
        Self {
            grow_fn,
            state: Mutex::new(WasmPageArenaState {
                free_ranges: BTreeMap::new(),
                active_regions: BTreeMap::new(),
                next_region_id: 1,
                grown_pages: 0,
                reset_count: 0,
            }),
        }
    }

    /// Returns the total number of `64 KiB` Wasm pages grown through this manager.
    ///
    /// # Returns
    /// Cumulative grown page count.
    #[must_use]
    pub fn grown_pages(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .grown_pages
    }

    /// Returns the number of coalesced free intervals currently available for reuse.
    ///
    /// # Returns
    /// Coalesced free-range entry count.
    #[must_use]
    pub fn free_range_count(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .free_ranges
            .len()
    }

    /// Returns the total free byte capacity cached across all coalesced free ranges.
    ///
    /// # Returns
    /// Cached free byte count.
    #[must_use]
    pub fn free_bytes(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .free_ranges
            .values()
            .copied()
            .fold(0_usize, usize::saturating_add)
    }

    /// Returns the number of currently active (unreleased) [`ArenaRegion`]s.
    ///
    /// # Returns
    /// Active region count.
    #[must_use]
    pub fn active_region_count(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .active_regions
            .len()
    }

    /// Returns the cumulative count of [`OsMemoryPort::reset_arena_pages`] calls executed.
    ///
    /// # Returns
    /// Total arena page resets performed.
    #[must_use]
    pub fn reset_count(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .reset_count
    }

    /// Inserts `[start .. start + len)` into `free_ranges`, coalescing adjacent left and right neighbors.
    ///
    /// # Arguments
    /// * `free_ranges` - Sorted free-range map `(addr -> len)`.
    /// * `start` - Non-zero start byte address of the freed range.
    /// * `len` - Non-zero byte length of the freed range.
    fn insert_and_coalesce_free_range(
        free_ranges: &mut BTreeMap<usize, usize>,
        mut start: usize,
        mut len: usize,
    ) {
        if let Some((&prev_start, &prev_len)) = free_ranges.range(..start).next_back()
            && prev_start.saturating_add(prev_len) == start
        {
            free_ranges.remove(&prev_start);
            start = prev_start;
            len = len.saturating_add(prev_len);
        }
        let end = start.saturating_add(len);
        if let Some(next_len) = free_ranges.remove(&end) {
            len = len.saturating_add(next_len);
        }
        free_ranges.insert(start, len);
    }

    /// Carves an `align`-aligned sub-range of `alloc_len` bytes from `free_ranges`, splitting residuals.
    ///
    /// # Arguments
    /// * `free_ranges` - Sorted free-range map `(addr -> len)`.
    /// * `alloc_len` - Word-rounded byte length (`>= 8`).
    /// * `align` - Power-of-two byte alignment (`>= 8`).
    ///
    /// # Returns
    /// `Some(aligned_start_addr)` if a free range satisfied `(alloc_len, align)`, else `None`.
    fn carve_aligned_from_free_ranges(
        free_ranges: &mut BTreeMap<usize, usize>,
        alloc_len: usize,
        align: usize,
    ) -> Option<usize> {
        let mask = align.saturating_sub(1);
        let candidate = free_ranges.iter().find_map(|(&r_start, &r_len)| {
            let aligned = r_start.saturating_add(mask) & !mask;
            let r_end = r_start.saturating_add(r_len);
            let alloc_end = aligned.saturating_add(alloc_len);
            (alloc_end <= r_end).then_some((r_start, r_end, aligned, alloc_end))
        });
        let (r_start, r_end, aligned, alloc_end) = candidate?;
        free_ranges.remove(&r_start);
        if aligned > r_start {
            free_ranges.insert(r_start, aligned.saturating_sub(r_start));
        }
        if alloc_end < r_end {
            free_ranges.insert(alloc_end, r_end.saturating_sub(alloc_end));
        }
        Some(aligned)
    }
}

impl OsMemoryPort for WasmPageArenaManager {
    fn reserve_arena(&self, byte_len: usize, align: usize) -> OlangResult<ArenaRegion> {
        validate_arena_request(byte_len, align)?;
        let alloc_len =
            byte_len
                .checked_add(7)
                .map(|n| n & !7)
                .ok_or_else(|| OlangError::RuntimeFault {
                    subsystem: "wasm-memory",
                    reason: String::from("wasm arena word-rounding size overflow"),
                })?;
        let extra = align.saturating_sub(WASM_PAGE_BYTES);
        let grow_needed = alloc_len
            .checked_add(extra)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "wasm-memory",
                reason: String::from("wasm arena alignment padding size overflow"),
            })?;

        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let aligned_addr = if let Some(addr) =
            Self::carve_aligned_from_free_ranges(&mut guard.free_ranges, alloc_len, align)
        {
            addr
        } else {
            let delta_pages = grow_needed.div_ceil(WASM_PAGE_BYTES);
            let grown_base =
                (self.grow_fn)(delta_pages).ok_or_else(|| OlangError::RuntimeFault {
                    subsystem: "wasm-memory",
                    reason: format!(
                        "wasm memory.grow failed for {delta_pages} pages ({grow_needed} bytes)"
                    ),
                })?;
            let grown_bytes = delta_pages.saturating_mul(WASM_PAGE_BYTES);
            guard.grown_pages = guard.grown_pages.saturating_add(delta_pages);
            Self::insert_and_coalesce_free_range(&mut guard.free_ranges, grown_base, grown_bytes);
            Self::carve_aligned_from_free_ranges(&mut guard.free_ranges, alloc_len, align)
                .ok_or_else(|| OlangError::RuntimeFault {
                    subsystem: "wasm-memory",
                    reason: String::from("wasm grown page block misaligned for arena request"),
                })?
        };

        let id = guard.next_region_id;
        guard.next_region_id = guard.next_region_id.saturating_add(1);
        guard.active_regions.insert(aligned_addr, alloc_len);
        drop(guard);

        let aligned_ptr = std::ptr::with_exposed_provenance_mut::<u64>(aligned_addr);
        let raw_u8 = std::ptr::with_exposed_provenance_mut::<u8>(aligned_addr);
        Ok(ArenaRegion::from_parts(
            aligned_ptr,
            byte_len,
            align,
            raw_u8,
            alloc_len,
            id,
        ))
    }

    fn allocate_arena(&self, byte_len: usize, align: usize) -> OlangResult<ArenaRegion> {
        let region = self.reserve_arena(byte_len, align)?;
        // SAFETY: `reserve_arena` exclusively carved `[raw_base .. raw_base + raw_len)` from linear memory.
        unsafe { core::ptr::write_bytes(region.raw_base(), 0, region.raw_len()) };
        Ok(region)
    }

    unsafe fn release_arena(&self, region: ArenaRegion) -> OlangResult<()> {
        let raw_addr = region.raw_base().expose_provenance();
        let raw_len = region.raw_len();
        if raw_addr == 0 || raw_len == 0 {
            return Err(OlangError::RuntimeFault {
                subsystem: "wasm-memory",
                reason: String::from("cannot release null or zero-length wasm arena"),
            });
        }
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(&recorded_len) = guard.active_regions.get(&raw_addr) else {
            return Err(OlangError::RuntimeFault {
                subsystem: "wasm-memory",
                reason: format!("unknown or double-released wasm arena at 0x{raw_addr:x}"),
            });
        };
        if recorded_len != raw_len {
            return Err(OlangError::RuntimeFault {
                subsystem: "wasm-memory",
                reason: format!(
                    "wasm arena release length mismatch at 0x{raw_addr:x}: expected {recorded_len}, got {raw_len}"
                ),
            });
        }
        guard.active_regions.remove(&raw_addr);
        Self::insert_and_coalesce_free_range(&mut guard.free_ranges, raw_addr, raw_len);
        drop(guard);
        Ok(())
    }

    unsafe fn reset_arena_pages(&self, region: ArenaRegion) -> OlangResult<()> {
        let raw_addr = region.raw_base().expose_provenance();
        let raw_len = region.raw_len();
        if raw_addr == 0 || raw_len == 0 {
            return Err(OlangError::RuntimeFault {
                subsystem: "wasm-memory",
                reason: String::from("cannot reset null or zero-length wasm arena"),
            });
        }
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.active_regions.get(&raw_addr).copied() != Some(raw_len) {
            return Err(OlangError::RuntimeFault {
                subsystem: "wasm-memory",
                reason: format!("cannot reset inactive wasm arena at 0x{raw_addr:x}"),
            });
        }
        // SAFETY: Caller guarantees `[raw_base .. raw_base + raw_len)` is active and discardable;
        // `write_bytes` lowers directly to WebAssembly bulk-memory `memory.fill`.
        unsafe { core::ptr::write_bytes(region.raw_base(), 0, raw_len) };
        guard.reset_count = guard.reset_count.saturating_add(1);
        drop(guard);
        Ok(())
    }
}

/// Host-executable `64 KiB`-aligned linear-memory simulator for 100%-branch testing [`WasmPageArenaManager`].
#[derive(Debug)]
pub struct SimulatedWasmLinearMemory {
    /// Base pointer of the `64 KiB`-aligned backing allocation.
    base_ptr: *mut u8,
    /// Allocation layout retained for deterministic `Drop` deallocation.
    layout: std::alloc::Layout,
    /// Maximum number of `64 KiB` pages available before simulated `memory.grow` OOM.
    max_pages: usize,
    /// Current committed page watermark (`0..=max_pages`).
    committed_pages: Mutex<usize>,
}

// SAFETY: `SimulatedWasmLinearMemory` owns an isolated heap slab synchronized via `committed_pages`.
unsafe impl Send for SimulatedWasmLinearMemory {}
// SAFETY: Shared references synchronize `committed_pages` updates under `Mutex`.
unsafe impl Sync for SimulatedWasmLinearMemory {}

impl SimulatedWasmLinearMemory {
    /// Allocates a real `64 KiB`-aligned host backing buffer simulating up to `max_pages` Wasm pages.
    ///
    /// # Arguments
    /// * `max_pages` - Maximum `64 KiB` pages (`>= 1`).
    ///
    /// # Returns
    /// Initialized [`SimulatedWasmLinearMemory`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `max_pages == 0`, layout overflows, or host allocation fails.
    pub fn new(max_pages: usize) -> OlangResult<Self> {
        if max_pages == 0 {
            return Err(OlangError::RuntimeFault {
                subsystem: "wasm-memory",
                reason: String::from("SimulatedWasmLinearMemory max_pages must be >= 1"),
            });
        }
        let total_bytes =
            max_pages
                .checked_mul(WASM_PAGE_BYTES)
                .ok_or_else(|| OlangError::RuntimeFault {
                    subsystem: "wasm-memory",
                    reason: String::from("SimulatedWasmLinearMemory byte size overflow"),
                })?;
        let layout =
            std::alloc::Layout::from_size_align(total_bytes, WASM_PAGE_BYTES).map_err(|_| {
                OlangError::RuntimeFault {
                    subsystem: "wasm-memory",
                    reason: String::from("SimulatedWasmLinearMemory layout overflow"),
                }
            })?;
        // SAFETY: `layout.size() >= WASM_PAGE_BYTES` and `layout.align() == WASM_PAGE_BYTES`.
        let base_ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        if base_ptr.is_null() {
            return Err(OlangError::RuntimeFault {
                subsystem: "wasm-memory",
                reason: String::from("SimulatedWasmLinearMemory host allocation failed"),
            });
        }
        Ok(Self {
            base_ptr,
            layout,
            max_pages,
            committed_pages: Mutex::new(0),
        })
    }

    /// Returns the `64 KiB`-aligned base address of the simulated linear memory.
    ///
    /// # Returns
    /// Exposed provenance base byte address.
    #[must_use]
    pub fn base_addr(&self) -> usize {
        self.base_ptr.expose_provenance()
    }

    /// Returns the number of `64 KiB` pages committed so far.
    ///
    /// # Returns
    /// Current committed page count.
    #[must_use]
    pub fn committed_pages(&self) -> usize {
        *self
            .committed_pages
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Simulates WebAssembly `memory.grow(delta_pages)`, returning the newly committed byte base address.
    ///
    /// # Arguments
    /// * `delta_pages` - Requested `64 KiB` page increment.
    ///
    /// # Returns
    /// `Some(region_base_addr)` on success, or `None` if `committed_pages + delta_pages > max_pages`.
    #[must_use]
    pub fn grow(&self, delta_pages: usize) -> Option<usize> {
        let mut guard = self
            .committed_pages
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let cur = *guard;
        let next = cur.checked_add(delta_pages)?;
        if next > self.max_pages {
            return None;
        }
        *guard = next;
        drop(guard);
        Some(
            self.base_ptr
                .expose_provenance()
                .saturating_add(cur.saturating_mul(WASM_PAGE_BYTES)),
        )
    }
}

impl Drop for SimulatedWasmLinearMemory {
    fn drop(&mut self) {
        // SAFETY: `self.base_ptr` was allocated with `self.layout` in `SimulatedWasmLinearMemory::new`.
        unsafe { std::alloc::dealloc(self.base_ptr, self.layout) };
    }
}

/// Invokes the hardware WebAssembly `memory.grow` instruction on linear memory index `0`.
///
/// # Arguments
/// * `delta_pages` - Number of `64 KiB` Wasm pages to grow.
///
/// # Returns
/// `Some(new_region_byte_addr)` on success, or `None` when `memory.grow` returns `usize::MAX`.
#[cfg(target_family = "wasm")]
fn wasm_intrinsic_memory_grow(delta_pages: usize) -> Option<usize> {
    #[cfg(target_arch = "wasm32")]
    let prev_pages = core::arch::wasm32::memory_grow::<0>(delta_pages);
    #[cfg(target_arch = "wasm64")]
    let prev_pages = core::arch::wasm64::memory_grow::<0>(delta_pages);
    (prev_pages != usize::MAX).then(|| prev_pages.saturating_mul(WASM_PAGE_BYTES))
}

/// Returns the process-wide WebAssembly [`WasmPageArenaManager`] backing [`HostMemoryPort`] on Wasm targets.
///
/// # Returns
/// Static reference to [`WasmPageArenaManager`].
#[cfg(target_family = "wasm")]
pub(super) fn wasm_host_arena_manager() -> &'static WasmPageArenaManager {
    static MANAGER: std::sync::OnceLock<WasmPageArenaManager> = std::sync::OnceLock::new();
    MANAGER.get_or_init(|| WasmPageArenaManager::new(wasm_intrinsic_memory_grow))
}

/// Multicore worker-thread capability of the active execution target.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DomainThreadingSupport {
    /// Native OS or `wasm32-wasip1-threads` (`+atomics`) target supporting `Domain.spawn`.
    MulticoreThreads,
    /// Single-threaded WebAssembly target without `+atomics`; `Domain.spawn` raises `Sys_error`.
    SingleThreadedWasm,
}

impl DomainThreadingSupport {
    /// Returns the compile-time [`DomainThreadingSupport`] of the active build target.
    ///
    /// # Returns
    /// `SingleThreadedWasm` on Wasm without `+atomics`, or `MulticoreThreads` otherwise.
    #[must_use]
    pub const fn target_default() -> Self {
        #[cfg(all(target_family = "wasm", not(olang_wasm_threads)))]
        {
            Self::SingleThreadedWasm
        }
        #[cfg(not(all(target_family = "wasm", not(olang_wasm_threads))))]
        {
            Self::MulticoreThreads
        }
    }
}

/// Process-wide flag enabled by `wasm32-wasip1-threads` startup so all domains support `Domain.spawn`.
static WASM_MULTICORE_THREADS_ENABLED: AtomicBool = AtomicBool::new(false);

/// Enables process-wide `Domain.spawn` multicore support for `wasm32-wasip1-threads` binaries.
#[cfg_attr(feature = "c-abi", unsafe(no_mangle))]
pub extern "C" fn olang_rt_enable_wasm_multicore_threads() {
    WASM_MULTICORE_THREADS_ENABLED.store(true, Ordering::Release);
}

/// Host-test override policy for global `WebAssembly` multicore thread enablement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WasmMulticoreThreadsPolicy {
    /// Restore target default single-threaded capability until `--wasm-threads` startup enables it.
    ResetToTargetDefault,
    /// Force global `WebAssembly` multicore shared-memory thread support active.
    ForceEnabled,
}

/// Sets or clears `WASM_MULTICORE_THREADS_ENABLED` for deterministic host unit testing.
///
/// # Arguments
/// * `policy` - [`WasmMulticoreThreadsPolicy`] selecting forced multicore enablement or target defaults.
pub fn set_wasm_multicore_threads_enabled(policy: WasmMulticoreThreadsPolicy) {
    let enabled = matches!(policy, WasmMulticoreThreadsPolicy::ForceEnabled);
    WASM_MULTICORE_THREADS_ENABLED.store(enabled, Ordering::Release);
}

thread_local! {
    /// Per-thread test override allowing host unit tests to exercise single-threaded Wasm `Domain` paths.
    static TLS_THREADING_OVERRIDE: core::cell::Cell<Option<DomainThreadingSupport>> =
        const { core::cell::Cell::new(None) };
}

/// Overrides [`active_domain_threading_support`] on the calling thread for deterministic host testing.
///
/// # Arguments
/// * `mode` - `Some(mode)` to force a threading capability, or `None` to restore [`DomainThreadingSupport::target_default`].
pub fn set_domain_threading_override(mode: Option<DomainThreadingSupport>) {
    TLS_THREADING_OVERRIDE.with(|cell| cell.set(mode));
}

/// Queries the active [`DomainThreadingSupport`] (respecting any per-thread test override).
///
/// # Returns
/// Active [`DomainThreadingSupport`].
#[must_use]
pub fn active_domain_threading_support() -> DomainThreadingSupport {
    TLS_THREADING_OVERRIDE
        .with(core::cell::Cell::get)
        .unwrap_or_else(|| {
            if WASM_MULTICORE_THREADS_ENABLED.load(Ordering::Acquire) {
                DomainThreadingSupport::MulticoreThreads
            } else {
                DomainThreadingSupport::target_default()
            }
        })
}

/// C-ABI function table backing freestanding `"olang_host"` I/O, monotonic clock, and CSPRNG imports.
#[derive(Clone, Copy, Debug)]
pub struct WasmHostIoVtable {
    /// Host stream write hook `(fd, ptr, len) -> written_bytes_or_neg_errno`.
    pub write_fn: unsafe extern "C" fn(fd: i32, ptr: *const u8, len: usize) -> i32,
    /// Host monotonic / wall-clock timestamp hook returning nanoseconds.
    pub clock_ns_fn: unsafe extern "C" fn() -> u64,
    /// Host 64-bit random entropy hook.
    pub random_u64_fn: unsafe extern "C" fn() -> u64,
}

/// Hexagonal freestanding WebAssembly host I/O, clock, and entropy adapter (`"olang_host"` bridge).
#[derive(Clone, Copy, Debug)]
pub struct WasmHostIoPort {
    /// Underlying C-ABI import vtable.
    vtable: WasmHostIoVtable,
}

impl WasmHostIoPort {
    /// Wraps `vtable` in a safe [`WasmHostIoPort`].
    ///
    /// # Arguments
    /// * `vtable` - Host I/O function pointers.
    ///
    /// # Returns
    /// Configured [`WasmHostIoPort`].
    #[must_use]
    pub const fn new(vtable: WasmHostIoVtable) -> Self {
        Self { vtable }
    }

    /// Returns the underlying [`WasmHostIoVtable`].
    ///
    /// # Returns
    /// Copy of [`WasmHostIoVtable`].
    #[must_use]
    pub const fn vtable(&self) -> WasmHostIoVtable {
        self.vtable
    }

    /// Writes all bytes of `data` to logical stream `fd` (`1` = stdout, `2` = stderr).
    ///
    /// # Arguments
    /// * `fd` - Stream descriptor (`1` or `2`).
    /// * `data` - Byte payload to emit.
    ///
    /// # Returns
    /// Total bytes written (`data.len()`).
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `write_fn` returns `<= 0` while unwritten bytes remain.
    pub fn write_stream(&self, fd: i32, data: &[u8]) -> OlangResult<usize> {
        let mut offset = 0_usize;
        while offset < data.len() {
            let rem = data.get(offset..).unwrap_or_default();
            // SAFETY: `rem.as_ptr()` is valid for `rem.len()` readable bytes during `write_fn`.
            let rc = unsafe { (self.vtable.write_fn)(fd, rem.as_ptr(), rem.len()) };
            let Ok(written) = usize::try_from(rc) else {
                return Err(OlangError::RuntimeFault {
                    subsystem: "wasm-host-io",
                    reason: format!("olang_host_write(fd={fd}) failed with status {rc}"),
                });
            };
            if written == 0 {
                return Err(OlangError::RuntimeFault {
                    subsystem: "wasm-host-io",
                    reason: format!("olang_host_write(fd={fd}) wrote 0 bytes"),
                });
            }
            offset = offset.saturating_add(written.min(rem.len()));
        }
        Ok(data.len())
    }

    /// Queries the host nanosecond clock (`olang_host_clock_ns`).
    ///
    /// # Returns
    /// Timestamp in nanoseconds.
    #[must_use]
    pub fn clock_nanos(&self) -> u64 {
        // SAFETY: `clock_ns_fn` takes no pointer arguments and returns a `u64` timestamp.
        unsafe { (self.vtable.clock_ns_fn)() }
    }

    /// Queries the host clock converted into IEEE-754 seconds (`Sys.time` / `Unix.gettimeofday`).
    ///
    /// # Returns
    /// Timestamp in floating-point seconds.
    #[must_use]
    pub fn clock_seconds_f64(&self) -> f64 {
        let ns = self.clock_nanos();
        let hi = u32::try_from(ns >> 32).unwrap_or(0);
        let lo = u32::try_from(ns & 0xFFFF_FFFF).unwrap_or(0);
        f64::mul_add(f64::from(hi), 4_294_967_296.0, f64::from(lo)) * 1.0e-9
    }

    /// Queries 64 bits of host entropy (`olang_host_random_u64`).
    ///
    /// # Returns
    /// Random 64-bit integer word.
    #[must_use]
    pub fn random_u64(&self) -> u64 {
        // SAFETY: `random_u64_fn` takes no pointer arguments and returns a `u64` random word.
        unsafe { (self.vtable.random_u64_fn)() }
    }
}

/// Thin freestanding `wasm32-unknown-unknown` `"olang_host"` host import declarations.
#[cfg(all(target_family = "wasm", target_os = "unknown"))]
mod freestanding_olang_host_leaf {
    use super::WasmHostIoVtable;

    #[link(wasm_import_module = "olang_host")]
    unsafe extern "C" {
        /// Writes `len` bytes at `ptr` to host output stream `fd`, returning bytes written or negative errno.
        fn olang_host_write(fd: i32, ptr: *const u8, len: usize) -> i32;
        /// Returns host monotonic or wall-clock time in nanoseconds.
        fn olang_host_clock_ns() -> u64;
        /// Returns 64 bits of host CSPRNG entropy.
        fn olang_host_random_u64() -> u64;
    }

    /// Constructs the default [`WasmHostIoVtable`] bound to `"olang_host"` imports.
    ///
    /// # Returns
    /// Freestanding [`WasmHostIoVtable`].
    pub(super) const fn vtable() -> WasmHostIoVtable {
        WasmHostIoVtable {
            write_fn: olang_host_write,
            clock_ns_fn: olang_host_clock_ns,
            random_u64_fn: olang_host_random_u64,
        }
    }
}

thread_local! {
    /// Per-thread override installing a [`WasmHostIoVtable`] for deterministic host unit tests.
    static TLS_WASM_HOST_IO: core::cell::Cell<Option<WasmHostIoVtable>> =
        const { core::cell::Cell::new(None) };
}

/// Installs or clears a thread-local [`WasmHostIoVtable`] override for deterministic host testing.
///
/// # Arguments
/// * `vtable` - `Some(vtable)` to route stdout/stderr/clock/RNG through `WasmHostIoPort`, or `None` to restore target default.
pub fn set_wasm_host_io_override(vtable: Option<WasmHostIoVtable>) {
    TLS_WASM_HOST_IO.with(|cell| cell.set(vtable));
}

/// Returns the active [`WasmHostIoPort`] when running on freestanding `wasm*-unknown-unknown` or under test override.
///
/// # Returns
/// `Some(WasmHostIoPort)` if freestanding Wasm host bridge is active, else `None`.
#[must_use]
pub fn active_wasm_host_io_port() -> Option<WasmHostIoPort> {
    if let Some(vt) = TLS_WASM_HOST_IO.with(core::cell::Cell::get) {
        return Some(WasmHostIoPort::new(vt));
    }
    #[cfg(all(target_family = "wasm", target_os = "unknown"))]
    {
        Some(WasmHostIoPort::new(freestanding_olang_host_leaf::vtable()))
    }
    #[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
    {
        None
    }
}

/// Thread-local state captured by [`SimulatedWasmHostIo`] during host unit tests.
#[derive(Debug, Default)]
pub struct SimulatedWasmHostIoState {
    /// Captured `fd == 1` (`stdout`) byte stream.
    pub stdout: Vec<u8>,
    /// Captured `fd == 2` (`stderr`) byte stream.
    pub stderr: Vec<u8>,
    /// Simulated nanosecond clock value returned by `clock_ns_fn`.
    pub clock_ns: u64,
    /// Simulated 64-bit random seed word returned by `random_u64_fn`.
    pub random_seed: u64,
    /// Optional one-shot `write_fn` return code override (e.g. `-1` or `0` or partial chunk size).
    pub next_write_rc: Option<i32>,
}

/// Returns the process-wide mutex-guarded [`SimulatedWasmHostIoState`] backing [`SimulatedWasmHostIo`].
///
/// # Returns
/// Static mutex-guarded [`SimulatedWasmHostIoState`].
fn simulated_wasm_host_io_state() -> &'static Mutex<SimulatedWasmHostIoState> {
    static STATE: std::sync::OnceLock<Mutex<SimulatedWasmHostIoState>> = std::sync::OnceLock::new();
    STATE.get_or_init(|| Mutex::new(SimulatedWasmHostIoState::default()))
}

/// Deterministic host-side fake for `"olang_host"` freestanding Wasm imports.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SimulatedWasmHostIo;

impl SimulatedWasmHostIo {
    /// Resets the simulated `"olang_host"` buffers, clock, and random seed.
    ///
    /// # Arguments
    /// * `clock_ns` - Simulated nanosecond timestamp.
    /// * `random_seed` - Simulated 64-bit random entropy word.
    pub fn reset(clock_ns: u64, random_seed: u64) {
        let mut st = simulated_wasm_host_io_state()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.stdout.clear();
        st.stderr.clear();
        st.clock_ns = clock_ns;
        st.random_seed = random_seed;
        st.next_write_rc = None;
    }

    /// Injects a one-shot return code (`<= 0` error or partial byte count) for the next `write_fn` call.
    ///
    /// # Arguments
    /// * `rc` - Return code delivered by the next simulated `olang_host_write` call.
    pub fn inject_next_write_rc(rc: i32) {
        let mut st = simulated_wasm_host_io_state()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.next_write_rc = Some(rc);
    }

    /// Returns a snapshot `(stdout_bytes, stderr_bytes)` captured by the simulator.
    ///
    /// # Returns
    /// Pair `(stdout, stderr)` byte vectors.
    #[must_use]
    pub fn take_outputs() -> (Vec<u8>, Vec<u8>) {
        let mut st = simulated_wasm_host_io_state()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (
            core::mem::take(&mut st.stdout),
            core::mem::take(&mut st.stderr),
        )
    }

    /// Simulated `olang_host_write` C callback appending to `stdout` (`fd == 1`) or `stderr`.
    ///
    /// # Arguments
    /// * `fd` - Stream descriptor (`1` for stdout, any other value for stderr).
    /// * `ptr` - Source byte buffer pointer.
    /// * `len` - Byte count.
    ///
    /// # Returns
    /// Bytes written or injected error status.
    ///
    /// # Safety
    /// Caller must ensure `ptr` is valid for `len` readable bytes when `len > 0`.
    unsafe extern "C" fn sim_write(fd: i32, ptr: *const u8, len: usize) -> i32 {
        let mut st = simulated_wasm_host_io_state()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(forced) = st.next_write_rc.take() {
            if let Ok(partial) = usize::try_from(forced)
                && partial > 0
            {
                let n = partial.min(len);
                // SAFETY: `n <= len` and caller guarantees `ptr` has `len` readable bytes.
                let slice = unsafe { core::slice::from_raw_parts(ptr, n) };
                if fd == 1 {
                    st.stdout.extend_from_slice(slice);
                } else {
                    st.stderr.extend_from_slice(slice);
                }
            }
            return forced;
        }
        // SAFETY: Caller guarantees `ptr` has `len` readable bytes.
        let slice = unsafe { core::slice::from_raw_parts(ptr, len) };
        if fd == 1 {
            st.stdout.extend_from_slice(slice);
        } else {
            st.stderr.extend_from_slice(slice);
        }
        drop(st);
        i32::try_from(len).unwrap_or(i32::MAX)
    }

    /// Simulated `olang_host_clock_ns` C callback.
    ///
    /// # Returns
    /// Configured nanosecond timestamp.
    extern "C" fn sim_clock_ns() -> u64 {
        simulated_wasm_host_io_state()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clock_ns
    }

    /// Simulated `olang_host_random_u64` C callback advancing state deterministically via `SplitMix64` step.
    ///
    /// # Returns
    /// Simulated 64-bit random word.
    extern "C" fn sim_random_u64() -> u64 {
        let mut st = simulated_wasm_host_io_state()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let cur = st.random_seed;
        st.random_seed = cur.wrapping_add(0x9E37_79B9_7F4A_7C15);
        cur
    }

    /// Returns the [`WasmHostIoVtable`] wired to [`SimulatedWasmHostIo`]'s callbacks.
    ///
    /// # Returns
    /// Simulated [`WasmHostIoVtable`].
    #[must_use]
    pub const fn vtable() -> WasmHostIoVtable {
        WasmHostIoVtable {
            write_fn: Self::sim_write,
            clock_ns_fn: Self::sim_clock_ns,
            random_u64_fn: Self::sim_random_u64,
        }
    }
}
