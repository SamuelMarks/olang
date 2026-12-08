// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Hexagonal OS memory, synchronization, and fiber architecture ports for `olang-rt`.
//!
//! Defines [`OsMemoryPort`](crate::ports::OsMemoryPort), [`OsSyncPort`](crate::ports::OsSyncPort), and [`FiberArchPort`](crate::ports::FiberArchPort) alongside production POSIX/host
//! adapters ([`HostMemoryPort`](crate::ports::HostMemoryPort), [`HostSyncPort`](crate::ports::HostSyncPort)) and deterministic fault-injectable simulated
//! adapters ([`SimulatedMemoryPort`](crate::ports::SimulatedMemoryPort), [`SimulatedSyncPort`](crate::ports::SimulatedSyncPort), [`SimulatedFiberArchPort`](crate::ports::SimulatedFiberArchPort)).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use olang_error::{OlangError, OlangResult};

/// Default virtual memory page alignment in bytes (`4096`).
const DEFAULT_PAGE_ALIGN: usize = 4096;

/// Validated aligned memory arena descriptor returned by an [`OsMemoryPort`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArenaRegion {
    /// Aligned usable base word pointer of the arena (`>= 8`-byte aligned).
    base: *mut u64,
    /// Usable byte length requested by the caller (`>= 1`).
    byte_len: usize,
    /// Power-of-two byte alignment satisfied by `base`.
    align: usize,
    /// Underlying OS mapping or slab base pointer used during deallocation.
    raw_base: *mut u8,
    /// Total underlying byte length mapped or reserved from the backing store.
    raw_len: usize,
    /// Monotonic identifier used by simulated arenas (`0` for direct OS `mmap` regions).
    region_id: u64,
}

// SAFETY: `ArenaRegion` represents ownership/metadata of an isolated virtual memory mapping whose
// synchronization is coordinated by the owning domain or GC lock.
unsafe impl Send for ArenaRegion {}
// SAFETY: `ArenaRegion` fields are immutable Copy metadata words safe to inspect across threads.
unsafe impl Sync for ArenaRegion {}

impl ArenaRegion {
    /// Constructs a new [`ArenaRegion`] from validated mapping coordinates.
    ///
    /// # Arguments
    /// * `base` - Aligned start word address of the usable arena slice.
    /// * `byte_len` - Usable byte capacity.
    /// * `align` - Power-of-two byte alignment of `base`.
    /// * `raw_base` - Underlying mapping start pointer passed to unmap.
    /// * `raw_len` - Underlying mapping byte size passed to unmap.
    /// * `region_id` - Arena tracking identifier (`0` for direct OS mappings).
    ///
    /// # Returns
    /// Populated [`ArenaRegion`] descriptor.
    #[must_use]
    pub const fn from_parts(
        base: *mut u64,
        byte_len: usize,
        align: usize,
        raw_base: *mut u8,
        raw_len: usize,
        region_id: u64,
    ) -> Self {
        Self {
            base,
            byte_len,
            align,
            raw_base,
            raw_len,
            region_id,
        }
    }

    /// Returns the aligned usable start pointer of this arena.
    ///
    /// # Returns
    /// Mutable byte pointer aligned to [`Self::align`].
    #[must_use]
    pub const fn base_ptr(self) -> *mut u8 {
        self.base.cast::<u8>()
    }

    /// Returns the aligned start pointer to 64-bit runtime words.
    ///
    /// # Returns
    /// Mutable `u64` word pointer.
    #[must_use]
    pub const fn word_ptr(self) -> *mut u64 {
        self.base
    }

    /// Returns the usable byte length of this arena.
    ///
    /// # Returns
    /// Usable capacity in bytes.
    #[must_use]
    pub const fn byte_len(self) -> usize {
        self.byte_len
    }

    /// Returns the guaranteed power-of-two alignment in bytes.
    ///
    /// # Returns
    /// Alignment in bytes.
    #[must_use]
    pub const fn align(self) -> usize {
        self.align
    }

    /// Returns the underlying raw mapping base pointer.
    ///
    /// # Returns
    /// Raw backing base pointer.
    #[must_use]
    pub const fn raw_base(self) -> *mut u8 {
        self.raw_base
    }

    /// Returns the underlying raw mapping byte size.
    ///
    /// # Returns
    /// Raw backing byte length.
    #[must_use]
    pub const fn raw_len(self) -> usize {
        self.raw_len
    }

    /// Returns the arena identifier (`0` for direct OS mappings).
    ///
    /// # Returns
    /// Monotonic arena identifier.
    #[must_use]
    pub const fn region_id(self) -> u64 {
        self.region_id
    }
}

/// Hexagonal port abstracting aligned virtual memory arena allocation and deallocation.
pub trait OsMemoryPort: std::fmt::Debug + Send + Sync {
    /// Reserves a demand-paged anonymous memory arena of `byte_len` bytes aligned to `align`
    /// without eagerly touching physical pages (`0 KiB` initial RSS until faulted).
    ///
    /// # Arguments
    /// * `byte_len` - Number of usable bytes to reserve (`>= 1`).
    /// * `align` - Required power-of-two byte alignment (`>= 8`).
    ///
    /// # Returns
    /// Newly mapped or reserved [`ArenaRegion`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `byte_len == 0`, `align < 8`, `!align.is_power_of_two()`,
    /// size calculation overflows, or the underlying virtual memory reservation fails.
    fn reserve_arena(&self, byte_len: usize, align: usize) -> OlangResult<ArenaRegion>;

    /// Allocates a zero-initialized memory arena of `byte_len` bytes aligned to `align`.
    ///
    /// # Arguments
    /// * `byte_len` - Number of usable bytes to allocate (`>= 1`).
    /// * `align` - Required power-of-two byte alignment (`>= 8`).
    ///
    /// # Returns
    /// Newly mapped or reserved [`ArenaRegion`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `byte_len == 0`, `align < 8`, `!align.is_power_of_two()`,
    /// size calculation overflows, or the underlying allocator fails.
    fn allocate_arena(&self, byte_len: usize, align: usize) -> OlangResult<ArenaRegion>;

    /// Releases a previously allocated [`ArenaRegion`] back to the backing memory provider.
    ///
    /// # Arguments
    /// * `region` - Arena descriptor previously returned by [`Self::allocate_arena`] or [`Self::reserve_arena`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `region` is invalid or OS unmapping fails.
    ///
    /// # Safety
    /// Caller must guarantee that `region` was allocated by `self`, has not already been released,
    /// and no live references or mutator pointers into `region` will be dereferenced afterward.
    unsafe fn release_arena(&self, region: ArenaRegion) -> OlangResult<()>;

    /// Discards or resets physical backing pages of `region` while retaining its virtual address mapping.
    ///
    /// Invokes `libc::madvise(..., MADV_DONTNEED)` on POSIX and `VirtualAlloc(..., MEM_RESET, PAGE_READWRITE)`
    /// on Windows so recycled arenas release resident physical RAM until faulted again.
    ///
    /// # Arguments
    /// * `region` - Live [`ArenaRegion`] previously allocated by `self`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `region` is invalid or the OS page-reset call fails.
    ///
    /// # Safety
    /// Caller must ensure `region` is currently mapped by `self` and no live data inside `region`
    /// is expected to survive across the page reset.
    unsafe fn reset_arena_pages(&self, region: ArenaRegion) -> OlangResult<()>;
}

/// Zero-dependency Win32 virtual memory bindings to `kernel32.dll` (`VirtualAlloc`, `VirtualFree`, `VirtualProtect`, `GetSystemInfo`).
#[cfg(windows)]
mod win32_mem {
    use core::ffi::c_void;

    /// Win32 `MEM_COMMIT` allocation type flag (`0x0000_1000`).
    pub(super) const MEM_COMMIT: u32 = 0x0000_1000;
    /// Win32 `MEM_RESERVE` allocation type flag (`0x0000_2000`).
    pub(super) const MEM_RESERVE: u32 = 0x0000_2000;
    /// Win32 `MEM_RELEASE` deallocation flag (`0x0000_8000`).
    pub(super) const MEM_RELEASE: u32 = 0x0000_8000;
    /// Win32 `MEM_RESET` page-discard hint flag (`0x0008_0000`).
    pub(super) const MEM_RESET: u32 = 0x0008_0000;
    /// Win32 `PAGE_NOACCESS` guard protection flag (`0x01`).
    pub(super) const PAGE_NOACCESS: u32 = 0x01;
    /// Win32 `PAGE_READWRITE` protection flag (`0x04`).
    pub(super) const PAGE_READWRITE: u32 = 0x04;
    /// Standard Win32 `VirtualAlloc` reservation granularity in bytes (`64 KiB`).
    pub(super) const WIN32_ALLOC_GRANULARITY: usize = 65_536;

    /// ABI-exact Win32 `SYSTEM_INFO` structure populated by [`GetSystemInfo`].
    #[repr(C)]
    pub(super) struct SystemInfo {
        /// Processor architecture and reserved word (`dwOemId`).
        pub(super) dw_oem_id: u32,
        /// Host virtual memory page size in bytes (`dwPageSize`).
        pub(super) dw_page_size: u32,
        /// Lowest accessible user-mode virtual address.
        pub(super) lp_minimum_application_address: *mut c_void,
        /// Highest accessible user-mode virtual address.
        pub(super) lp_maximum_application_address: *mut c_void,
        /// Active processor affinity mask.
        pub(super) dw_active_processor_mask: usize,
        /// Logical processor count in the current group.
        pub(super) dw_number_of_processors: u32,
        /// Legacy processor type identifier.
        pub(super) dw_processor_type: u32,
        /// Virtual memory reservation granularity (`65,536` bytes).
        pub(super) dw_allocation_granularity: u32,
        /// Architecture-dependent processor level.
        pub(super) w_processor_level: u16,
        /// Architecture-dependent processor revision.
        pub(super) w_processor_revision: u16,
    }

    unsafe extern "system" {
        /// Reserves, commits, or resets pages in the calling process virtual address space.
        pub(super) fn VirtualAlloc(
            lp_address: *mut c_void,
            dw_size: usize,
            fl_allocation_type: u32,
            fl_protect: u32,
        ) -> *mut c_void;

        /// Releases or decommits a region of pages in the calling process virtual address space.
        pub(super) fn VirtualFree(
            lp_address: *mut c_void,
            dw_size: usize,
            dw_free_type: u32,
        ) -> i32;

        /// Updates page protection flags on a committed region of virtual pages.
        pub(super) fn VirtualProtect(
            lp_address: *mut c_void,
            dw_size: usize,
            fl_new_protect: u32,
            lpfl_old_protect: *mut u32,
        ) -> i32;

        /// Queries page size and allocation granularity of the running Windows system.
        pub(super) fn GetSystemInfo(lp_system_info: *mut SystemInfo);
    }
}

/// Queries the Windows virtual memory page size (`dwPageSize >= 4096`) via `GetSystemInfo`.
///
/// # Returns
/// Host page size in bytes.
#[cfg(windows)]
pub(crate) fn win32_host_page_size() -> usize {
    let mut info = win32_mem::SystemInfo {
        dw_oem_id: 0,
        dw_page_size: 4096,
        lp_minimum_application_address: core::ptr::null_mut(),
        lp_maximum_application_address: core::ptr::null_mut(),
        dw_active_processor_mask: 0,
        dw_number_of_processors: 1,
        dw_processor_type: 0,
        dw_allocation_granularity: 65_536,
        w_processor_level: 0,
        w_processor_revision: 0,
    };
    // SAFETY: `GetSystemInfo` writes into stack-allocated `SystemInfo` with no preconditions.
    unsafe { win32_mem::GetSystemInfo(&raw mut info) };
    usize::try_from(info.dw_page_size).unwrap_or(4096).max(4096)
}

/// Updates Win32 page protection on `[base_ptr .. base_ptr + byte_len)`.
///
/// # Arguments
/// * `base_ptr` - Page-aligned committed virtual address.
/// * `byte_len` - Region length in bytes.
/// * `allow_rw` - `0` for `PAGE_NOACCESS` guard page, non-zero for `PAGE_READWRITE`.
///
/// # Safety
/// Caller must ensure `[base_ptr .. base_ptr + byte_len)` is a committed virtual memory range.
#[cfg(windows)]
pub(crate) unsafe fn win32_protect_pages(base_ptr: *mut u8, byte_len: usize, allow_rw: u8) {
    let prot_flag = if allow_rw == 0 {
        win32_mem::PAGE_NOACCESS
    } else {
        win32_mem::PAGE_READWRITE
    };
    let mut old_prot: u32 = 0;
    // SAFETY: Caller guarantees `[base_ptr .. base_ptr + byte_len)` is committed.
    let _ = unsafe {
        win32_mem::VirtualProtect(
            base_ptr.cast::<core::ffi::c_void>(),
            byte_len,
            prot_flag,
            &raw mut old_prot,
        )
    };
}

/// Validates requested arena `byte_len` and power-of-two `align`.
///
/// # Arguments
/// * `byte_len` - Requested usable capacity in bytes.
/// * `align` - Requested byte alignment.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `byte_len == 0`, `align < 8`, or `!align.is_power_of_two()`.
fn validate_arena_request(byte_len: usize, align: usize) -> OlangResult<()> {
    if byte_len == 0 {
        return Err(OlangError::RuntimeFault {
            subsystem: "os-memory",
            reason: String::from("arena byte_len must be greater than zero"),
        });
    }
    if align < 8 || !align.is_power_of_two() {
        return Err(OlangError::RuntimeFault {
            subsystem: "os-memory",
            reason: format!("arena alignment {align} must be a power of two >= 8"),
        });
    }
    Ok(())
}

/// Production [`OsMemoryPort`] backed by demand-paged POSIX `mmap`/`munmap` or Win32 `VirtualAlloc`/`VirtualFree`.
#[derive(Clone, Copy, Debug, Default)]
pub struct HostMemoryPort;

impl OsMemoryPort for HostMemoryPort {
    fn reserve_arena(&self, byte_len: usize, align: usize) -> OlangResult<ArenaRegion> {
        validate_arena_request(byte_len, align)?;
        #[cfg(unix)]
        {
            let extra = if align > DEFAULT_PAGE_ALIGN { align } else { 0 };
            let raw_len = byte_len
                .checked_add(extra)
                .ok_or_else(|| OlangError::RuntimeFault {
                    subsystem: "os-memory",
                    reason: String::from("arena allocation size overflow"),
                })?;

            // SAFETY: Demand-paged anonymous private `mmap` with `fd = -1` and `offset = 0` reserves
            // virtual address space whose pages are zero-filled on first fault by the OS kernel.
            let raw_ptr = unsafe {
                libc::mmap(
                    core::ptr::null_mut(),
                    raw_len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANON,
                    -1,
                    0,
                )
            };
            if core::ptr::eq(raw_ptr, libc::MAP_FAILED) {
                return Err(OlangError::RuntimeFault {
                    subsystem: "os-memory",
                    reason: format!("mmap failed for {raw_len} bytes"),
                });
            }
            let raw_u8 = raw_ptr.cast::<u8>();
            let addr = raw_u8.expose_provenance();
            let mask = align.saturating_sub(1);
            let aligned_addr = addr.wrapping_add(mask) & !mask;
            let aligned_ptr = std::ptr::with_exposed_provenance_mut::<u64>(aligned_addr);
            Ok(ArenaRegion::from_parts(
                aligned_ptr,
                byte_len,
                align,
                raw_u8,
                raw_len,
                0,
            ))
        }
        #[cfg(windows)]
        {
            let extra = if align > win32_mem::WIN32_ALLOC_GRANULARITY {
                align
            } else {
                0
            };
            let raw_len = byte_len
                .checked_add(extra)
                .ok_or_else(|| OlangError::RuntimeFault {
                    subsystem: "os-memory",
                    reason: String::from("arena allocation size overflow"),
                })?;
            // SAFETY: Demand-zeroed `VirtualAlloc` reserves and commits anonymous pages without eager writes.
            let raw_ptr = unsafe {
                win32_mem::VirtualAlloc(
                    core::ptr::null_mut(),
                    raw_len,
                    win32_mem::MEM_RESERVE | win32_mem::MEM_COMMIT,
                    win32_mem::PAGE_READWRITE,
                )
            };
            if raw_ptr.is_null() {
                return Err(OlangError::RuntimeFault {
                    subsystem: "os-memory",
                    reason: format!("VirtualAlloc failed for {raw_len} bytes"),
                });
            }
            let raw_u8 = raw_ptr.cast::<u8>();
            let addr = raw_u8.expose_provenance();
            let mask = align.saturating_sub(1);
            let aligned_addr = addr.wrapping_add(mask) & !mask;
            let aligned_ptr = std::ptr::with_exposed_provenance_mut::<u64>(aligned_addr);
            Ok(ArenaRegion::from_parts(
                aligned_ptr,
                byte_len,
                align,
                raw_u8,
                raw_len,
                0,
            ))
        }
    }

    fn allocate_arena(&self, byte_len: usize, align: usize) -> OlangResult<ArenaRegion> {
        self.reserve_arena(byte_len, align)
    }

    unsafe fn release_arena(&self, region: ArenaRegion) -> OlangResult<()> {
        if region.raw_base().is_null() || region.raw_len() == 0 {
            return Err(OlangError::RuntimeFault {
                subsystem: "os-memory",
                reason: String::from("cannot release null or zero-length arena"),
            });
        }
        #[cfg(unix)]
        {
            // SAFETY: Caller upholds `OsMemoryPort::release_arena` contract for `[raw_base, raw_len)`.
            let rc =
                unsafe { libc::munmap(region.raw_base().cast::<libc::c_void>(), region.raw_len()) };
            if rc != 0 {
                return Err(OlangError::RuntimeFault {
                    subsystem: "os-memory",
                    reason: format!("munmap returned non-zero status {rc}"),
                });
            }
            Ok(())
        }
        #[cfg(windows)]
        {
            // SAFETY: Caller upholds `release_arena` contract; Win32 `MEM_RELEASE` mandates `dwSize = 0`.
            let ok = unsafe {
                win32_mem::VirtualFree(
                    region.raw_base().cast::<core::ffi::c_void>(),
                    0,
                    win32_mem::MEM_RELEASE,
                )
            };
            if ok == 0 {
                return Err(OlangError::RuntimeFault {
                    subsystem: "os-memory",
                    reason: String::from("VirtualFree(MEM_RELEASE) failed"),
                });
            }
            Ok(())
        }
    }

    unsafe fn reset_arena_pages(&self, region: ArenaRegion) -> OlangResult<()> {
        if region.raw_base().is_null() || region.raw_len() == 0 {
            return Err(OlangError::RuntimeFault {
                subsystem: "os-memory",
                reason: String::from("cannot reset null or zero-length arena"),
            });
        }
        #[cfg(unix)]
        {
            // SAFETY: Caller guarantees `[raw_base, raw_len)` is a live mapping owned by `self`.
            let rc = unsafe {
                libc::madvise(
                    region.raw_base().cast::<libc::c_void>(),
                    region.raw_len(),
                    libc::MADV_DONTNEED,
                )
            };
            if rc != 0 {
                return Err(OlangError::RuntimeFault {
                    subsystem: "os-memory",
                    reason: format!("madvise(MADV_DONTNEED) returned non-zero status {rc}"),
                });
            }
            Ok(())
        }
        #[cfg(windows)]
        {
            // SAFETY: Caller guarantees `[raw_base, raw_len)` is a committed `VirtualAlloc` region.
            let res = unsafe {
                win32_mem::VirtualAlloc(
                    region.raw_base().cast::<core::ffi::c_void>(),
                    region.raw_len(),
                    win32_mem::MEM_RESET,
                    win32_mem::PAGE_READWRITE,
                )
            };
            if res.is_null() {
                return Err(OlangError::RuntimeFault {
                    subsystem: "os-memory",
                    reason: String::from("VirtualAlloc(MEM_RESET) failed"),
                });
            }
            Ok(())
        }
    }
}

/// Retained slab entry inside [`SimulatedMemoryPort`].
#[derive(Debug)]
struct SimulatedSlab {
    /// Backing 64-bit word buffer keeping heap memory valid while mapped.
    words: Box<[u64]>,
    /// Usable byte size accounted against the simulated budget.
    byte_len: usize,
}

/// Interior state of [`SimulatedMemoryPort`].
#[derive(Debug)]
struct SimulatedMemoryState {
    /// Monotonic counter assigning unique non-zero region IDs.
    next_id: u64,
    /// Active slabs indexed by `region_id`.
    active: BTreeMap<u64, SimulatedSlab>,
    /// Released region IDs retained to detect double-free faults deterministically.
    released: BTreeSet<u64>,
    /// Total currently allocated usable bytes.
    live_bytes: usize,
    /// Maximum allowed live bytes before simulated OOM (`usize::MAX` by default).
    max_bytes_budget: usize,
    /// Optional countdown failing when it reaches `0`.
    fail_countdown: Option<usize>,
    /// Whether the next `release_arena` call should fail with an injected fault.
    fail_next_release: bool,
    /// Whether the next `reset_arena_pages` call should fail with an injected fault.
    fail_next_reset: bool,
    /// Cumulative number of successful `reset_arena_pages` operations executed.
    reset_count: u64,
}

/// Deterministic fault-injectable [`OsMemoryPort`] for 100% branch unit testing.
#[derive(Debug)]
pub struct SimulatedMemoryPort {
    /// Synchronized simulated memory state.
    state: Mutex<SimulatedMemoryState>,
}

impl Default for SimulatedMemoryPort {
    fn default() -> Self {
        Self::new()
    }
}

impl SimulatedMemoryPort {
    /// Creates an unbounded [`SimulatedMemoryPort`] with no injected faults.
    ///
    /// # Returns
    /// Fresh [`SimulatedMemoryPort`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: Mutex::new(SimulatedMemoryState {
                next_id: 1,
                active: BTreeMap::new(),
                released: BTreeSet::new(),
                live_bytes: 0,
                max_bytes_budget: usize::MAX,
                fail_countdown: None,
                fail_next_release: false,
                fail_next_reset: false,
                reset_count: 0,
            }),
        }
    }

    /// Sets the maximum total live byte budget before allocations fail with simulated OOM.
    ///
    /// # Arguments
    /// * `max_bytes` - Maximum concurrent live bytes permitted.
    pub fn set_max_bytes_budget(&self, max_bytes: usize) {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .max_bytes_budget = max_bytes;
    }

    /// Injects an allocation failure after `successful_allocs` further successful allocations.
    ///
    /// # Arguments
    /// * `successful_allocs` - Number of allocations allowed before failing (`0` fails immediately).
    pub fn inject_fail_after(&self, successful_allocs: usize) {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .fail_countdown = Some(successful_allocs);
    }

    /// Injects a one-shot failure on the next [`OsMemoryPort::release_arena`] call.
    pub fn inject_release_failure(&self) {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .fail_next_release = true;
    }

    /// Injects a one-shot failure on the next [`OsMemoryPort::reset_arena_pages`] call.
    pub fn inject_reset_failure(&self) {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .fail_next_reset = true;
    }

    /// Returns the cumulative count of successful [`OsMemoryPort::reset_arena_pages`] calls.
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

    /// Returns the total usable bytes currently live across active simulated arenas.
    ///
    /// # Returns
    /// Live allocated bytes.
    #[must_use]
    pub fn live_bytes(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .live_bytes
    }

    /// Returns the number of currently active simulated arenas.
    ///
    /// # Returns
    /// Count of unreleased arenas.
    #[must_use]
    pub fn active_region_count(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .active
            .len()
    }
}

impl OsMemoryPort for SimulatedMemoryPort {
    fn reserve_arena(&self, byte_len: usize, align: usize) -> OlangResult<ArenaRegion> {
        self.allocate_arena(byte_len, align)
    }

    fn allocate_arena(&self, byte_len: usize, align: usize) -> OlangResult<ArenaRegion> {
        validate_arena_request(byte_len, align)?;
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        if let Some(rem) = guard.fail_countdown {
            if rem == 0 {
                guard.fail_countdown = None;
                return Err(OlangError::RuntimeFault {
                    subsystem: "os-memory",
                    reason: String::from("injected SimulatedMemoryPort allocation fault"),
                });
            }
            guard.fail_countdown = Some(rem.saturating_sub(1));
        }

        let new_live =
            guard
                .live_bytes
                .checked_add(byte_len)
                .ok_or_else(|| OlangError::RuntimeFault {
                    subsystem: "os-memory",
                    reason: String::from("simulated arena live byte counter overflow"),
                })?;
        if new_live > guard.max_bytes_budget {
            return Err(OlangError::RuntimeFault {
                subsystem: "os-memory",
                reason: format!(
                    "simulated OOM: requested {byte_len} bytes exceeds budget {}",
                    guard.max_bytes_budget
                ),
            });
        }

        let padded_bytes = byte_len
            .checked_add(align)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "os-memory",
                reason: String::from("simulated arena alignment padding overflow"),
            })?;
        let word_len = padded_bytes.saturating_add(7) / 8;
        let mut words = vec![0_u64; word_len].into_boxed_slice();
        let raw_u8 = words.as_mut_ptr().cast::<u8>();
        let addr = raw_u8.expose_provenance();
        let mask = align.saturating_sub(1);
        let aligned_addr = addr.wrapping_add(mask) & !mask;
        let aligned_ptr = std::ptr::with_exposed_provenance_mut::<u64>(aligned_addr);

        let id = guard.next_id;
        guard.next_id = guard.next_id.saturating_add(1);
        guard.live_bytes = new_live;
        guard.active.insert(id, SimulatedSlab { words, byte_len });
        drop(guard);

        Ok(ArenaRegion::from_parts(
            aligned_ptr,
            byte_len,
            align,
            raw_u8,
            word_len.saturating_mul(8),
            id,
        ))
    }

    unsafe fn release_arena(&self, region: ArenaRegion) -> OlangResult<()> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.fail_next_release {
            guard.fail_next_release = false;
            return Err(OlangError::RuntimeFault {
                subsystem: "os-memory",
                reason: String::from("injected SimulatedMemoryPort release fault"),
            });
        }
        let id = region.region_id();
        if guard.released.contains(&id) {
            return Err(OlangError::RuntimeFault {
                subsystem: "os-memory",
                reason: format!("double release of simulated arena {id}"),
            });
        }
        let slab = guard
            .active
            .remove(&id)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "os-memory",
                reason: format!("unknown simulated arena {id}"),
            })?;
        guard.live_bytes = guard.live_bytes.saturating_sub(slab.byte_len);
        guard.released.insert(id);
        drop(guard);
        Ok(())
    }

    unsafe fn reset_arena_pages(&self, region: ArenaRegion) -> OlangResult<()> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.fail_next_reset {
            guard.fail_next_reset = false;
            return Err(OlangError::RuntimeFault {
                subsystem: "os-memory",
                reason: String::from("injected SimulatedMemoryPort reset fault"),
            });
        }
        let id = region.region_id();
        let slab = guard
            .active
            .get_mut(&id)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "os-memory",
                reason: format!("cannot reset unknown simulated arena {id}"),
            })?;
        slab.words.fill(0);
        guard.reset_count = guard.reset_count.saturating_add(1);
        drop(guard);
        Ok(())
    }
}

/// Non-blocking mutex acquisition outcome (`try_lock`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LockAttemptOutcome {
    /// Lock was uncontended and is now held by the caller.
    Acquired,
    /// Lock is currently held by another owner.
    Contended,
}

/// Strongly typed identifier for an [`OsSyncPort`] mutex.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SyncMutexId(pub u64);

/// Strongly typed identifier for an [`OsSyncPort`] condition variable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SyncCondvarId(pub u64);

/// Strongly typed identifier for an [`OsSyncPort`] atomic park/unpark token.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SyncParkId(pub u64);

/// Strongly typed identifier for an [`OsSyncPort`] OS thread handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SyncThreadId(pub u64);

/// Function-pointer thread entry descriptor avoiding dynamic trait objects (`Box<dyn FnOnce>`).
#[derive(Clone, Copy, Debug)]
pub struct ThreadTask {
    /// Entry function executed on the spawned thread.
    pub entry: fn(usize) -> u64,
    /// Opaque context word passed to `entry`.
    pub arg: usize,
}

/// Hexagonal port abstracting OS thread spawn/join, error-checking mutexes, condvars, and park/unpark.
pub trait OsSyncPort: std::fmt::Debug + Send + Sync {
    /// Spawns a new execution thread running `task`.
    ///
    /// # Arguments
    /// * `task` - Entry function pointer and context word.
    ///
    /// # Returns
    /// Handle [`SyncThreadId`] for joining the spawned thread.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if thread creation fails.
    fn spawn_thread(&self, task: ThreadTask) -> OlangResult<SyncThreadId>;

    /// Waits for `thread` to finish and returns its 64-bit exit word.
    ///
    /// # Arguments
    /// * `thread` - Handle previously returned by [`Self::spawn_thread`].
    ///
    /// # Returns
    /// 64-bit word returned by `task.entry`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `thread` is unknown or already joined.
    fn join_thread(&self, thread: SyncThreadId) -> OlangResult<u64>;

    /// Allocates a new unlocked error-checking mutex.
    ///
    /// # Returns
    /// Fresh [`SyncMutexId`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if mutex creation fails.
    fn mutex_create(&self) -> OlangResult<SyncMutexId>;

    /// Acquires `mutex` on behalf of `owner_token`, blocking if held by a different owner.
    ///
    /// # Arguments
    /// * `mutex` - Target mutex identifier.
    /// * `owner_token` - Non-zero caller domain/thread owner identifier.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `mutex` is unknown, `owner_token == 0`, or recursive self-deadlock is detected.
    fn mutex_lock(&self, mutex: SyncMutexId, owner_token: u64) -> OlangResult<()>;

    /// Attempts to acquire `mutex` without blocking.
    ///
    /// # Arguments
    /// * `mutex` - Target mutex identifier.
    /// * `owner_token` - Non-zero caller domain/thread owner identifier.
    ///
    /// # Returns
    /// [`LockAttemptOutcome::Acquired`] or [`LockAttemptOutcome::Contended`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `mutex` is unknown or `owner_token == 0`.
    fn mutex_try_lock(
        &self,
        mutex: SyncMutexId,
        owner_token: u64,
    ) -> OlangResult<LockAttemptOutcome>;

    /// Releases `mutex` currently held by `owner_token`.
    ///
    /// # Arguments
    /// * `mutex` - Target mutex identifier.
    /// * `owner_token` - Caller domain/thread owner identifier.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `mutex` is unknown, unlocked, or owned by a different token.
    fn mutex_unlock(&self, mutex: SyncMutexId, owner_token: u64) -> OlangResult<()>;

    /// Destroys an unlocked `mutex`.
    ///
    /// # Arguments
    /// * `mutex` - Target mutex identifier.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `mutex` is unknown or currently locked.
    fn mutex_destroy(&self, mutex: SyncMutexId) -> OlangResult<()>;

    /// Allocates a new condition variable.
    ///
    /// # Returns
    /// Fresh [`SyncCondvarId`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if condition variable creation fails.
    fn condvar_create(&self) -> OlangResult<SyncCondvarId>;

    /// Atomically releases `mutex`, waits on `condvar`, and re-acquires `mutex` for `owner_token`.
    ///
    /// # Arguments
    /// * `condvar` - Condition variable to wait on.
    /// * `mutex` - Held mutex protecting the predicate.
    /// * `owner_token` - Caller owner identifier currently holding `mutex`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `condvar`/`mutex` is unknown or `mutex` is not held by `owner_token`.
    fn condvar_wait(
        &self,
        condvar: SyncCondvarId,
        mutex: SyncMutexId,
        owner_token: u64,
    ) -> OlangResult<()>;

    /// Wakes up to one waiter blocked on `condvar`.
    ///
    /// # Arguments
    /// * `condvar` - Condition variable to signal.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `condvar` is unknown.
    fn condvar_signal(&self, condvar: SyncCondvarId) -> OlangResult<()>;

    /// Wakes all waiters blocked on `condvar`.
    ///
    /// # Arguments
    /// * `condvar` - Condition variable to broadcast.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `condvar` is unknown.
    fn condvar_broadcast(&self, condvar: SyncCondvarId) -> OlangResult<()>;

    /// Destroys `condvar`.
    ///
    /// # Arguments
    /// * `condvar` - Condition variable identifier.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `condvar` is unknown.
    fn condvar_destroy(&self, condvar: SyncCondvarId) -> OlangResult<()>;

    /// Creates a new atomic park/unpark permit slot.
    ///
    /// # Returns
    /// Fresh [`SyncParkId`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if park slot creation fails.
    fn park_create(&self) -> OlangResult<SyncParkId>;

    /// Consumes an available permit on `park_id` or blocks until [`Self::unpark`] supplies one.
    ///
    /// # Arguments
    /// * `park_id` - Target park slot identifier.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `park_id` is unknown.
    fn park(&self, park_id: SyncParkId) -> OlangResult<()>;

    /// Atomically makes a permit available on `park_id` and wakes a parked waiter if present.
    ///
    /// # Arguments
    /// * `park_id` - Target park slot identifier.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `park_id` is unknown.
    fn unpark(&self, park_id: SyncParkId) -> OlangResult<()>;

    /// Destroys `park_id`.
    ///
    /// # Arguments
    /// * `park_id` - Target park slot identifier.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `park_id` is unknown.
    fn park_destroy(&self, park_id: SyncParkId) -> OlangResult<()>;
}

/// Host mutex slot pairing an owner word with a condition variable for blocking acquisition.
#[derive(Debug, Default)]
struct HostMutexSlot {
    /// Current lock owner (`None` when unlocked).
    owner: Mutex<Option<u64>>,
    /// Queue waking contending lockers when `owner` becomes `None`.
    wake: Condvar,
}

/// Host condition variable slot tracking generation counters for deterministic wakeups.
#[derive(Debug, Default)]
struct HostCondvarSlot {
    /// Monotonic signal/broadcast epoch pair `(signal_tickets, broadcast_epoch)`.
    epochs: Mutex<(u64, u64)>,
    /// Underlying OS condition variable.
    cv: Condvar,
}

/// Host park/unpark permit slot.
#[derive(Debug, Default)]
struct HostParkSlot {
    /// Boolean permit flag (`true` if an unconsumed `unpark` occurred).
    permit: Mutex<bool>,
    /// Underlying OS condition variable waking a parked thread.
    cv: Condvar,
}

/// Registry state inside [`HostSyncPort`].
#[derive(Debug, Default)]
struct HostSyncState {
    /// Monotonic handle ID generator.
    next_id: u64,
    /// Spawned OS threads awaiting `join_thread`.
    threads: BTreeMap<SyncThreadId, JoinHandle<u64>>,
    /// Active mutex slots.
    mutexes: BTreeMap<SyncMutexId, Arc<HostMutexSlot>>,
    /// Active condition variable slots.
    condvars: BTreeMap<SyncCondvarId, Arc<HostCondvarSlot>>,
    /// Active park/unpark slots.
    parks: BTreeMap<SyncParkId, Arc<HostParkSlot>>,
}

/// Production [`OsSyncPort`] backed by OS threads, mutexes, and condition variables.
#[derive(Debug, Default)]
pub struct HostSyncPort {
    /// Synchronized handle table.
    state: Mutex<HostSyncState>,
}

impl HostSyncPort {
    /// Creates a new [`HostSyncPort`].
    ///
    /// # Returns
    /// Fresh [`HostSyncPort`] instance.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Allocates the next non-zero handle integer.
    ///
    /// # Arguments
    /// * `guard` - Locked [`HostSyncState`].
    ///
    /// # Returns
    /// Monotonic non-zero `u64` identifier.
    const fn alloc_id(guard: &mut HostSyncState) -> u64 {
        guard.next_id = guard.next_id.saturating_add(1);
        guard.next_id
    }

    /// Looks up a cloned [`HostMutexSlot`] handle.
    ///
    /// # Arguments
    /// * `mutex` - Mutex identifier.
    ///
    /// # Returns
    /// Shared [`HostMutexSlot`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `mutex` is unknown.
    fn get_mutex(&self, mutex: SyncMutexId) -> OlangResult<Arc<HostMutexSlot>> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .mutexes
            .get(&mutex)
            .cloned()
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!("unknown mutex id {}", mutex.0),
            })
    }

    /// Looks up a cloned [`HostCondvarSlot`] handle.
    ///
    /// # Arguments
    /// * `condvar` - Condition variable identifier.
    ///
    /// # Returns
    /// Shared [`HostCondvarSlot`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `condvar` is unknown.
    fn get_condvar(&self, condvar: SyncCondvarId) -> OlangResult<Arc<HostCondvarSlot>> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .condvars
            .get(&condvar)
            .cloned()
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!("unknown condvar id {}", condvar.0),
            })
    }

    /// Looks up a cloned [`HostParkSlot`] handle.
    ///
    /// # Arguments
    /// * `park_id` - Park slot identifier.
    ///
    /// # Returns
    /// Shared [`HostParkSlot`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `park_id` is unknown.
    fn get_park(&self, park_id: SyncParkId) -> OlangResult<Arc<HostParkSlot>> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .parks
            .get(&park_id)
            .cloned()
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!("unknown park id {}", park_id.0),
            })
    }
}

impl OsSyncPort for HostSyncPort {
    fn spawn_thread(&self, task: ThreadTask) -> OlangResult<SyncThreadId> {
        let entry = task.entry;
        let arg = task.arg;
        let handle = std::thread::spawn(move || entry(arg));
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let id = SyncThreadId(Self::alloc_id(&mut guard));
        guard.threads.insert(id, handle);
        drop(guard);
        Ok(id)
    }

    fn join_thread(&self, thread: SyncThreadId) -> OlangResult<u64> {
        let handle = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .threads
            .remove(&thread)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!("unknown or already-joined thread id {}", thread.0),
            })?;
        handle.join().map_err(|_| OlangError::RuntimeFault {
            subsystem: "os-sync",
            reason: format!("OS thread {} terminated unexpectedly", thread.0),
        })
    }

    fn mutex_create(&self) -> OlangResult<SyncMutexId> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let id = SyncMutexId(Self::alloc_id(&mut guard));
        guard.mutexes.insert(id, Arc::new(HostMutexSlot::default()));
        drop(guard);
        Ok(id)
    }

    fn mutex_lock(&self, mutex: SyncMutexId, owner_token: u64) -> OlangResult<()> {
        if owner_token == 0 {
            return Err(OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: String::from("mutex owner_token must be non-zero"),
            });
        }
        let slot = self.get_mutex(mutex)?;
        let mut owner = slot
            .owner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if *owner == Some(owner_token) {
            return Err(OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!("recursive deadlock on error-checking mutex {}", mutex.0),
            });
        }
        while owner.is_some() {
            owner = slot
                .wake
                .wait(owner)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        *owner = Some(owner_token);
        drop(owner);
        Ok(())
    }

    fn mutex_try_lock(
        &self,
        mutex: SyncMutexId,
        owner_token: u64,
    ) -> OlangResult<LockAttemptOutcome> {
        if owner_token == 0 {
            return Err(OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: String::from("mutex owner_token must be non-zero"),
            });
        }
        let slot = self.get_mutex(mutex)?;
        let mut owner = slot
            .owner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let outcome = if owner.is_some() {
            LockAttemptOutcome::Contended
        } else {
            *owner = Some(owner_token);
            LockAttemptOutcome::Acquired
        };
        drop(owner);
        Ok(outcome)
    }

    fn mutex_unlock(&self, mutex: SyncMutexId, owner_token: u64) -> OlangResult<()> {
        let slot = self.get_mutex(mutex)?;
        let mut owner = slot
            .owner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if *owner != Some(owner_token) {
            return Err(OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!(
                    "mutex {} unlock mismatch: caller {owner_token} is not current owner",
                    mutex.0
                ),
            });
        }
        *owner = None;
        drop(owner);
        slot.wake.notify_one();
        Ok(())
    }

    fn mutex_destroy(&self, mutex: SyncMutexId) -> OlangResult<()> {
        let slot = self.get_mutex(mutex)?;
        let is_locked = slot
            .owner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_some();
        if is_locked {
            return Err(OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!("cannot destroy locked mutex {}", mutex.0),
            });
        }
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .mutexes
            .remove(&mutex);
        Ok(())
    }

    fn condvar_create(&self) -> OlangResult<SyncCondvarId> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let id = SyncCondvarId(Self::alloc_id(&mut guard));
        guard
            .condvars
            .insert(id, Arc::new(HostCondvarSlot::default()));
        drop(guard);
        Ok(id)
    }

    fn condvar_wait(
        &self,
        condvar: SyncCondvarId,
        mutex: SyncMutexId,
        owner_token: u64,
    ) -> OlangResult<()> {
        let cv_slot = self.get_condvar(condvar)?;
        let mut epochs = cv_slot
            .epochs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let start_bcast = epochs.1;
        // Unlock `mutex` while holding `epochs` so no signal/broadcast between unlock and wait is lost.
        self.mutex_unlock(mutex, owner_token)?;
        loop {
            if epochs.0 > 0 {
                epochs.0 = epochs.0.saturating_sub(1);
                break;
            }
            if epochs.1 != start_bcast {
                break;
            }
            epochs = cv_slot
                .cv
                .wait(epochs)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        drop(epochs);
        self.mutex_lock(mutex, owner_token)
    }

    fn condvar_signal(&self, condvar: SyncCondvarId) -> OlangResult<()> {
        let cv_slot = self.get_condvar(condvar)?;
        let mut epochs = cv_slot
            .epochs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        epochs.0 = epochs.0.saturating_add(1);
        drop(epochs);
        cv_slot.cv.notify_one();
        Ok(())
    }

    fn condvar_broadcast(&self, condvar: SyncCondvarId) -> OlangResult<()> {
        let cv_slot = self.get_condvar(condvar)?;
        let mut epochs = cv_slot
            .epochs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        epochs.1 = epochs.1.saturating_add(1);
        drop(epochs);
        cv_slot.cv.notify_all();
        Ok(())
    }

    fn condvar_destroy(&self, condvar: SyncCondvarId) -> OlangResult<()> {
        let removed = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .condvars
            .remove(&condvar);
        removed.map(|_| ()).ok_or_else(|| OlangError::RuntimeFault {
            subsystem: "os-sync",
            reason: format!("unknown condvar id {}", condvar.0),
        })
    }

    fn park_create(&self) -> OlangResult<SyncParkId> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let id = SyncParkId(Self::alloc_id(&mut guard));
        guard.parks.insert(id, Arc::new(HostParkSlot::default()));
        drop(guard);
        Ok(id)
    }

    fn park(&self, park_id: SyncParkId) -> OlangResult<()> {
        let slot = self.get_park(park_id)?;
        let mut permit = slot
            .permit
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while !*permit {
            permit = slot
                .cv
                .wait(permit)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        *permit = false;
        drop(permit);
        Ok(())
    }

    fn unpark(&self, park_id: SyncParkId) -> OlangResult<()> {
        let slot = self.get_park(park_id)?;
        let mut permit = slot
            .permit
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *permit = true;
        drop(permit);
        slot.cv.notify_one();
        Ok(())
    }

    fn park_destroy(&self, park_id: SyncParkId) -> OlangResult<()> {
        let removed = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .parks
            .remove(&park_id);
        removed.map(|_| ()).ok_or_else(|| OlangError::RuntimeFault {
            subsystem: "os-sync",
            reason: format!("unknown park id {}", park_id.0),
        })
    }
}

/// Fault categories injectable into [`SimulatedSyncPort`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SyncFaultKind {
    /// Fail the next [`OsSyncPort::spawn_thread`] call.
    SpawnThread,
    /// Fail the next [`OsSyncPort::mutex_create`] call.
    MutexCreate,
    /// Fail the next [`OsSyncPort::condvar_create`] call.
    CondvarCreate,
    /// Fail the next [`OsSyncPort::park_create`] call.
    ParkCreate,
}

/// Interior state of [`SimulatedSyncPort`].
#[derive(Debug, Default)]
struct SimulatedSyncState {
    /// Monotonic handle ID counter.
    next_id: u64,
    /// One-shot injected fault kind.
    next_fault: Option<SyncFaultKind>,
    /// Synchronously evaluated thread results keyed by [`SyncThreadId`].
    thread_results: BTreeMap<SyncThreadId, u64>,
    /// Mutex owners keyed by [`SyncMutexId`].
    mutex_owners: BTreeMap<SyncMutexId, Option<u64>>,
    /// Condvar ticket counters `(signals, broadcasts)` keyed by [`SyncCondvarId`].
    condvars: BTreeMap<SyncCondvarId, (u64, u64)>,
    /// Park permit flags keyed by [`SyncParkId`].
    parks: BTreeMap<SyncParkId, bool>,
}

/// Deterministic single-threaded fault-injectable [`OsSyncPort`] adapter.
#[derive(Debug, Default)]
pub struct SimulatedSyncPort {
    /// Interior synchronized state.
    state: Mutex<SimulatedSyncState>,
}

impl SimulatedSyncPort {
    /// Creates an empty [`SimulatedSyncPort`].
    ///
    /// # Returns
    /// Fresh [`SimulatedSyncPort`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Injects a one-shot fault on the next matching [`OsSyncPort`] operation.
    ///
    /// # Arguments
    /// * `fault` - Fault kind to trigger once.
    pub fn inject_fault(&self, fault: SyncFaultKind) {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .next_fault = Some(fault);
    }

    /// Checks and consumes an injected [`SyncFaultKind`] if it matches `expected`.
    ///
    /// # Arguments
    /// * `guard` - Mutable guard over [`SimulatedSyncState`].
    /// * `expected` - Operation fault kind to check.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `expected` was armed.
    fn check_fault(guard: &mut SimulatedSyncState, expected: SyncFaultKind) -> OlangResult<()> {
        if guard.next_fault == Some(expected) {
            guard.next_fault = None;
            return Err(OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!("injected SimulatedSyncPort fault: {expected:?}"),
            });
        }
        Ok(())
    }
}

impl OsSyncPort for SimulatedSyncPort {
    fn spawn_thread(&self, task: ThreadTask) -> OlangResult<SyncThreadId> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Self::check_fault(&mut guard, SyncFaultKind::SpawnThread)?;
        guard.next_id = guard.next_id.saturating_add(1);
        let id = SyncThreadId(guard.next_id);
        drop(guard);

        let res = (task.entry)(task.arg);
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .thread_results
            .insert(id, res);
        Ok(id)
    }

    fn join_thread(&self, thread: SyncThreadId) -> OlangResult<u64> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .thread_results
            .remove(&thread)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!("unknown simulated thread {}", thread.0),
            })
    }

    fn mutex_create(&self) -> OlangResult<SyncMutexId> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Self::check_fault(&mut guard, SyncFaultKind::MutexCreate)?;
        guard.next_id = guard.next_id.saturating_add(1);
        let id = SyncMutexId(guard.next_id);
        guard.mutex_owners.insert(id, None);
        drop(guard);
        Ok(id)
    }

    fn mutex_lock(&self, mutex: SyncMutexId, owner_token: u64) -> OlangResult<()> {
        if owner_token == 0 {
            return Err(OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: String::from("simulated mutex owner_token must be non-zero"),
            });
        }
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let slot = guard
            .mutex_owners
            .get_mut(&mutex)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!("unknown simulated mutex {}", mutex.0),
            })?;
        if let Some(existing) = *slot {
            return Err(OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!(
                    "simulated single-thread contention/deadlock on mutex {} (held by {existing})",
                    mutex.0
                ),
            });
        }
        *slot = Some(owner_token);
        drop(guard);
        Ok(())
    }

    fn mutex_try_lock(
        &self,
        mutex: SyncMutexId,
        owner_token: u64,
    ) -> OlangResult<LockAttemptOutcome> {
        if owner_token == 0 {
            return Err(OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: String::from("simulated mutex owner_token must be non-zero"),
            });
        }
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let slot = guard
            .mutex_owners
            .get_mut(&mutex)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!("unknown simulated mutex {}", mutex.0),
            })?;
        let outcome = if slot.is_some() {
            LockAttemptOutcome::Contended
        } else {
            *slot = Some(owner_token);
            LockAttemptOutcome::Acquired
        };
        drop(guard);
        Ok(outcome)
    }

    fn mutex_unlock(&self, mutex: SyncMutexId, owner_token: u64) -> OlangResult<()> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let slot = guard
            .mutex_owners
            .get_mut(&mutex)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!("unknown simulated mutex {}", mutex.0),
            })?;
        if *slot != Some(owner_token) {
            return Err(OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!("simulated mutex {} not held by {owner_token}", mutex.0),
            });
        }
        *slot = None;
        drop(guard);
        Ok(())
    }

    fn mutex_destroy(&self, mutex: SyncMutexId) -> OlangResult<()> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let state =
            guard
                .mutex_owners
                .get(&mutex)
                .copied()
                .ok_or_else(|| OlangError::RuntimeFault {
                    subsystem: "os-sync",
                    reason: format!("unknown simulated mutex {}", mutex.0),
                })?;
        if state.is_some() {
            return Err(OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!("cannot destroy locked simulated mutex {}", mutex.0),
            });
        }
        guard.mutex_owners.remove(&mutex);
        drop(guard);
        Ok(())
    }

    fn condvar_create(&self) -> OlangResult<SyncCondvarId> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Self::check_fault(&mut guard, SyncFaultKind::CondvarCreate)?;
        guard.next_id = guard.next_id.saturating_add(1);
        let id = SyncCondvarId(guard.next_id);
        guard.condvars.insert(id, (0, 0));
        drop(guard);
        Ok(id)
    }

    fn condvar_wait(
        &self,
        condvar: SyncCondvarId,
        mutex: SyncMutexId,
        owner_token: u64,
    ) -> OlangResult<()> {
        self.mutex_unlock(mutex, owner_token)?;
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(counts) = guard.condvars.get_mut(&condvar) else {
            drop(guard);
            let _ = self.mutex_lock(mutex, owner_token);
            return Err(OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!("unknown simulated condvar {}", condvar.0),
            });
        };
        if counts.0 == 0 && counts.1 == 0 {
            drop(guard);
            let _ = self.mutex_lock(mutex, owner_token);
            return Err(OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!(
                    "simulated condvar {} waited with no pending signal/broadcast",
                    condvar.0
                ),
            });
        }
        if counts.0 > 0 {
            counts.0 = counts.0.saturating_sub(1);
        } else {
            counts.1 = 0;
        }
        drop(guard);
        self.mutex_lock(mutex, owner_token)
    }

    fn condvar_signal(&self, condvar: SyncCondvarId) -> OlangResult<()> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let counts = guard
            .condvars
            .get_mut(&condvar)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!("unknown simulated condvar {}", condvar.0),
            })?;
        counts.0 = counts.0.saturating_add(1);
        drop(guard);
        Ok(())
    }

    fn condvar_broadcast(&self, condvar: SyncCondvarId) -> OlangResult<()> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let counts = guard
            .condvars
            .get_mut(&condvar)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!("unknown simulated condvar {}", condvar.0),
            })?;
        counts.1 = counts.1.saturating_add(1);
        drop(guard);
        Ok(())
    }

    fn condvar_destroy(&self, condvar: SyncCondvarId) -> OlangResult<()> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .condvars
            .remove(&condvar)
            .map(|_| ())
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!("unknown simulated condvar {}", condvar.0),
            })
    }

    fn park_create(&self) -> OlangResult<SyncParkId> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Self::check_fault(&mut guard, SyncFaultKind::ParkCreate)?;
        guard.next_id = guard.next_id.saturating_add(1);
        let id = SyncParkId(guard.next_id);
        guard.parks.insert(id, false);
        drop(guard);
        Ok(id)
    }

    fn park(&self, park_id: SyncParkId) -> OlangResult<()> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let permit = guard
            .parks
            .get_mut(&park_id)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!("unknown simulated park {}", park_id.0),
            })?;
        if !*permit {
            return Err(OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!("simulated park {} blocked without prior unpark", park_id.0),
            });
        }
        *permit = false;
        drop(guard);
        Ok(())
    }

    fn unpark(&self, park_id: SyncParkId) -> OlangResult<()> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let permit = guard
            .parks
            .get_mut(&park_id)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!("unknown simulated park {}", park_id.0),
            })?;
        *permit = true;
        drop(guard);
        Ok(())
    }

    fn park_destroy(&self, park_id: SyncParkId) -> OlangResult<()> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .parks
            .remove(&park_id)
            .map(|_| ())
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!("unknown simulated park {}", park_id.0),
            })
    }
}

/// Identifier of an initialized fiber machine context managed by a [`FiberArchPort`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StackContextId(pub u64);

/// Entry callback signature executed when a newly initialized fiber stack context is first entered.
pub type FiberEntryFn = extern "C" fn(usize) -> !;

/// Hexagonal port abstracting architecture-specific fiber stack context setup and switching.
pub trait FiberArchPort: std::fmt::Debug + Send + Sync {
    /// Allocates an empty machine-context save slot representing an already-running caller stack.
    ///
    /// # Returns
    /// Fresh [`StackContextId`] suitable as the `from` argument of [`Self::switch_stacks`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if context slot creation fails.
    fn create_root_context(&self) -> OlangResult<StackContextId>;

    /// Initializes a fresh child stack context over `[stack_base, stack_base + stack_byte_len)`.
    ///
    /// # Arguments
    /// * `stack_base` - Low address of the allocated fiber stack buffer (`16`-byte aligned).
    /// * `stack_byte_len` - Capacity of the stack buffer in bytes (`>= 4096`).
    /// * `entry` - Non-returning `extern "C"` trampoline invoked with `arg` upon first switch.
    /// * `arg` - Opaque word delivered to `entry`.
    ///
    /// # Returns
    /// Initialized [`StackContextId`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `stack_base` is null/misaligned or `stack_byte_len < 4096`.
    fn init_stack_context(
        &self,
        stack_base: *mut u8,
        stack_byte_len: usize,
        entry: FiberEntryFn,
        arg: usize,
    ) -> OlangResult<StackContextId>;

    /// Saves callee-saved registers + `sp` into `from` and restores callee-saved registers + `sp` from `to`.
    ///
    /// # Arguments
    /// * `from` - Context slot receiving the suspended caller's machine state.
    /// * `to` - Context slot whose machine state is resumed.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `from`/`to` is unknown or `from == to`.
    ///
    /// # Safety
    /// Caller must ensure `from` and `to` refer to valid disjoint live stacks whose memory remains
    /// pinned while active.
    unsafe fn switch_stacks(&self, from: StackContextId, to: StackContextId) -> OlangResult<()>;

    /// Releases a [`StackContextId`] slot when its owning fiber finishes or is dropped.
    ///
    /// # Arguments
    /// * `ctx` - Context identifier to release.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `ctx` is unknown.
    fn destroy_context(&self, ctx: StackContextId) -> OlangResult<()>;
}

/// Simulated context record inside [`SimulatedFiberArchPort`].
#[derive(Clone, Copy, Debug)]
struct SimulatedArchContext {
    /// Stack base address (`0` for root context).
    stack_base_addr: usize,
    /// Stack byte length (`0` for root context).
    stack_len: usize,
    /// Number of times execution switched into this context.
    enter_count: u64,
}

/// Interior state of [`SimulatedFiberArchPort`].
#[derive(Debug, Default)]
struct SimulatedFiberArchState {
    /// Monotonic context ID counter.
    next_id: u64,
    /// Registered context descriptors.
    contexts: BTreeMap<StackContextId, SimulatedArchContext>,
    /// Recorded `(from, to)` switch trace for deterministic unit assertions.
    switch_log: Vec<(StackContextId, StackContextId)>,
    /// One-shot fault flag failing the next context allocation.
    fail_next_alloc: bool,
    /// One-shot fault flag failing the next stack switch.
    fail_next_switch: bool,
}

/// Deterministic architecture-independent [`FiberArchPort`] fake for unit testing.
#[derive(Debug, Default)]
pub struct SimulatedFiberArchPort {
    /// Synchronized simulated context table.
    state: Mutex<SimulatedFiberArchState>,
}

impl SimulatedFiberArchPort {
    /// Creates an empty [`SimulatedFiberArchPort`].
    ///
    /// # Returns
    /// Fresh [`SimulatedFiberArchPort`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Injects a one-shot failure on the next [`FiberArchPort::create_root_context`] or
    /// [`FiberArchPort::init_stack_context`] call.
    pub fn inject_alloc_failure(&self) {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .fail_next_alloc = true;
    }

    /// Injects a one-shot failure on the next [`FiberArchPort::switch_stacks`] call.
    pub fn inject_switch_failure(&self) {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .fail_next_switch = true;
    }

    /// Returns a snapshot of all recorded `(from, to)` context switches.
    ///
    /// # Returns
    /// Cloned switch history vector.
    #[must_use]
    pub fn switch_history(&self) -> Vec<(StackContextId, StackContextId)> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .switch_log
            .clone()
    }

    /// Queries the `(stack_base_addr, stack_len, enter_count)` metadata recorded for `ctx`.
    ///
    /// # Arguments
    /// * `ctx` - Context identifier to inspect.
    ///
    /// # Returns
    /// Tuple `(stack_base_addr, stack_len, enter_count)`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `ctx` is unknown.
    pub fn inspect_context(&self, ctx: StackContextId) -> OlangResult<(usize, usize, u64)> {
        let rec = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contexts
            .get(&ctx)
            .copied()
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "fiber-arch",
                reason: format!("unknown simulated fiber context {}", ctx.0),
            })?;
        Ok((rec.stack_base_addr, rec.stack_len, rec.enter_count))
    }
}

impl FiberArchPort for SimulatedFiberArchPort {
    fn create_root_context(&self) -> OlangResult<StackContextId> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.fail_next_alloc {
            guard.fail_next_alloc = false;
            return Err(OlangError::RuntimeFault {
                subsystem: "fiber-arch",
                reason: String::from("injected SimulatedFiberArchPort root context fault"),
            });
        }
        guard.next_id = guard.next_id.saturating_add(1);
        let id = StackContextId(guard.next_id);
        guard.contexts.insert(
            id,
            SimulatedArchContext {
                stack_base_addr: 0,
                stack_len: 0,
                enter_count: 1,
            },
        );
        drop(guard);
        Ok(id)
    }

    fn init_stack_context(
        &self,
        stack_base: *mut u8,
        stack_byte_len: usize,
        _entry: FiberEntryFn,
        _arg: usize,
    ) -> OlangResult<StackContextId> {
        if stack_base.is_null() || (stack_base.addr() & 15) != 0 {
            return Err(OlangError::RuntimeFault {
                subsystem: "fiber-arch",
                reason: String::from("fiber stack_base must be non-null and 16-byte aligned"),
            });
        }
        if stack_byte_len < DEFAULT_PAGE_ALIGN || (stack_byte_len & 15) != 0 {
            return Err(OlangError::RuntimeFault {
                subsystem: "fiber-arch",
                reason: format!(
                    "fiber stack_byte_len {stack_byte_len} must be >= {DEFAULT_PAGE_ALIGN} and 16-byte aligned"
                ),
            });
        }
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.fail_next_alloc {
            guard.fail_next_alloc = false;
            return Err(OlangError::RuntimeFault {
                subsystem: "fiber-arch",
                reason: String::from("injected SimulatedFiberArchPort stack context fault"),
            });
        }
        guard.next_id = guard.next_id.saturating_add(1);
        let id = StackContextId(guard.next_id);
        guard.contexts.insert(
            id,
            SimulatedArchContext {
                stack_base_addr: stack_base.addr(),
                stack_len: stack_byte_len,
                enter_count: 0,
            },
        );
        drop(guard);
        Ok(id)
    }

    unsafe fn switch_stacks(&self, from: StackContextId, to: StackContextId) -> OlangResult<()> {
        if from == to {
            return Err(OlangError::RuntimeFault {
                subsystem: "fiber-arch",
                reason: format!("cannot switch fiber stack context {} onto itself", from.0),
            });
        }
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.fail_next_switch {
            guard.fail_next_switch = false;
            return Err(OlangError::RuntimeFault {
                subsystem: "fiber-arch",
                reason: String::from("injected SimulatedFiberArchPort switch fault"),
            });
        }
        if !guard.contexts.contains_key(&from) {
            return Err(OlangError::RuntimeFault {
                subsystem: "fiber-arch",
                reason: format!("unknown source fiber context {}", from.0),
            });
        }
        let dst = guard
            .contexts
            .get_mut(&to)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "fiber-arch",
                reason: format!("unknown target fiber context {}", to.0),
            })?;
        dst.enter_count = dst.enter_count.saturating_add(1);
        guard.switch_log.push((from, to));
        drop(guard);
        Ok(())
    }

    fn destroy_context(&self, ctx: StackContextId) -> OlangResult<()> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contexts
            .remove(&ctx)
            .map(|_| ())
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "fiber-arch",
                reason: format!("unknown simulated fiber context {}", ctx.0),
            })
    }
}
