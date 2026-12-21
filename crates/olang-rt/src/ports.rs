// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Hexagonal OS memory, synchronization, and fiber architecture ports for `olang-rt`.
//!
//! Defines [`OsMemoryPort`](crate::ports::OsMemoryPort), [`OsSyncPort`](crate::ports::OsSyncPort), and [`FiberArchPort`](crate::ports::FiberArchPort) alongside production POSIX/host
//! adapters ([`HostMemoryPort`](crate::ports::HostMemoryPort), [`HostSyncPort`](crate::ports::HostSyncPort)) and deterministic fault-injectable simulated
//! adapters ([`SimulatedMemoryPort`](crate::ports::SimulatedMemoryPort), [`SimulatedSyncPort`](crate::ports::SimulatedSyncPort), [`SimulatedFiberArchPort`](crate::ports::SimulatedFiberArchPort)).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
#[cfg(any(not(target_family = "wasm"), olang_wasm_threads))]
use std::thread::JoinHandle;

use olang_error::{OlangError, OlangResult};

/// Default virtual memory page alignment in bytes (`4096`).
#[cfg(unix)]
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
    /// Win32 `PAGE_GUARD` one-shot guard protection modifier (`0x0100`).
    pub(super) const PAGE_GUARD: u32 = 0x0100;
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

/// Updates Win32 page protection on a 4-page fiber guard zone `[base_ptr .. base_ptr + byte_len)`.
///
/// When `allow_rw == 0`, installs `[PAGE_NOACCESS (1p) | PAGE_READWRITE (2p) | PAGE_READWRITE | PAGE_GUARD (1p)]`
/// so hitting the top guard page clears `PAGE_GUARD` in the NT kernel and leaves `12 KiB` of writable
/// user-mode stack headroom for `KiUserExceptionDispatcher` and `win32_stack_overflow_veh`.
///
/// # Arguments
/// * `base_ptr` - Page-aligned committed virtual address.
/// * `byte_len` - Region length in bytes (`4 * dwPageSize`).
/// * `allow_rw` - `0` to arm the 4-page fiber guard zone, non-zero to restore `PAGE_READWRITE`.
///
/// # Safety
/// Caller must ensure `[base_ptr .. base_ptr + byte_len)` is a committed virtual memory range.
#[cfg(windows)]
pub(crate) unsafe fn win32_protect_pages(base_ptr: *mut u8, byte_len: usize, allow_rw: u8) {
    let mut old_prot: u32 = 0;
    if allow_rw == 0 {
        let page = byte_len >> 2;
        let mid_len = page.saturating_mul(2);
        // SAFETY: Caller guarantees `[base_ptr .. base_ptr + 4 * page)` is committed inside `arena`.
        unsafe {
            let _ = win32_mem::VirtualProtect(
                base_ptr.cast::<core::ffi::c_void>(),
                page,
                win32_mem::PAGE_NOACCESS,
                &raw mut old_prot,
            );
            let _ = win32_mem::VirtualProtect(
                base_ptr.add(page).cast::<core::ffi::c_void>(),
                mid_len,
                win32_mem::PAGE_READWRITE,
                &raw mut old_prot,
            );
            let _ = win32_mem::VirtualProtect(
                base_ptr
                    .add(page.saturating_mul(3))
                    .cast::<core::ffi::c_void>(),
                page,
                win32_mem::PAGE_READWRITE | win32_mem::PAGE_GUARD,
                &raw mut old_prot,
            );
        }
    } else {
        // SAFETY: Caller guarantees `[base_ptr .. base_ptr + byte_len)` is committed.
        let _ = unsafe {
            win32_mem::VirtualProtect(
                base_ptr.cast::<core::ffi::c_void>(),
                byte_len,
                win32_mem::PAGE_READWRITE,
                &raw mut old_prot,
            )
        };
    }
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
        #[cfg(target_family = "wasm")]
        {
            wasm_host_arena_manager().reserve_arena(byte_len, align)
        }
        #[cfg(not(target_family = "wasm"))]
        {
            validate_arena_request(byte_len, align)?;
            #[cfg(unix)]
            {
                let extra = if align > DEFAULT_PAGE_ALIGN { align } else { 0 };
                let raw_len =
                    byte_len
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
                let raw_len =
                    byte_len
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
    }

    fn allocate_arena(&self, byte_len: usize, align: usize) -> OlangResult<ArenaRegion> {
        #[cfg(target_family = "wasm")]
        {
            wasm_host_arena_manager().allocate_arena(byte_len, align)
        }
        #[cfg(not(target_family = "wasm"))]
        {
            self.reserve_arena(byte_len, align)
        }
    }

    unsafe fn release_arena(&self, region: ArenaRegion) -> OlangResult<()> {
        #[cfg(target_family = "wasm")]
        {
            // SAFETY: Forwarding `release_arena` contract to the Wasm linear-memory page manager.
            unsafe { wasm_host_arena_manager().release_arena(region) }
        }
        #[cfg(not(target_family = "wasm"))]
        {
            if region.raw_base().is_null() || region.raw_len() == 0 {
                return Err(OlangError::RuntimeFault {
                    subsystem: "os-memory",
                    reason: String::from("cannot release null or zero-length arena"),
                });
            }
            #[cfg(unix)]
            {
                // SAFETY: Caller upholds `OsMemoryPort::release_arena` contract for `[raw_base, raw_len)`.
                let rc = unsafe {
                    libc::munmap(region.raw_base().cast::<libc::c_void>(), region.raw_len())
                };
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
    }

    unsafe fn reset_arena_pages(&self, region: ArenaRegion) -> OlangResult<()> {
        #[cfg(target_family = "wasm")]
        {
            // SAFETY: Forwarding `reset_arena_pages` contract to the Wasm linear-memory page manager.
            unsafe { wasm_host_arena_manager().reset_arena_pages(region) }
        }
        #[cfg(not(target_family = "wasm"))]
        {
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
    #[cfg(any(not(target_family = "wasm"), olang_wasm_threads))]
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
        #[cfg(all(target_family = "wasm", not(olang_wasm_threads)))]
        {
            let _ = task;
            Err(OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: String::from(SINGLE_THREADED_WASM_SPAWN_ERR),
            })
        }
        #[cfg(any(not(target_family = "wasm"), olang_wasm_threads))]
        {
            if active_domain_threading_support() == DomainThreadingSupport::SingleThreadedWasm {
                return Err(OlangError::RuntimeFault {
                    subsystem: "os-sync",
                    reason: String::from(SINGLE_THREADED_WASM_SPAWN_ERR),
                });
            }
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
    }

    fn join_thread(&self, thread: SyncThreadId) -> OlangResult<u64> {
        #[cfg(all(target_family = "wasm", not(olang_wasm_threads)))]
        {
            let _ = &self.state;
            Err(OlangError::RuntimeFault {
                subsystem: "os-sync",
                reason: format!("unknown or already-joined thread id {}", thread.0),
            })
        }
        #[cfg(any(not(target_family = "wasm"), olang_wasm_threads))]
        {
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
        if stack_byte_len < crate::arch::MIN_FIBER_STACK_BYTES || (stack_byte_len & 15) != 0 {
            return Err(OlangError::RuntimeFault {
                subsystem: "fiber-arch",
                reason: format!(
                    "fiber stack_byte_len {stack_byte_len} must be >= {} and 16-byte aligned",
                    crate::arch::MIN_FIBER_STACK_BYTES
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
fn wasm_host_arena_manager() -> &'static WasmPageArenaManager {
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

/// Raw DWARF `.debug_line` (and optional v5 `.debug_line_str`) byte payload paired with its ASLR `vm_slide`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DwarfLineSectionPayload {
    /// Raw `.debug_line` / `__debug_line` section bytes.
    pub debug_line: Vec<u8>,
    /// Optional DWARF v5 `.debug_line_str` / `__debug_line_str` string-table bytes.
    pub debug_line_str: Vec<u8>,
    /// Signed ASLR virtual-memory slide added to unslid section PCs (`0` when unslid).
    pub vm_slide: i64,
}

/// Hexagonal port reading DWARF `.debug_line` tables for `Printexc` backtrace symbolization fallback.
pub trait DwarfReadPort: Send + Sync {
    /// Reads available DWARF `.debug_line` section payloads for the active executable and loaded plugins.
    ///
    /// # Returns
    /// Vector of [`DwarfLineSectionPayload`] records.
    fn read_debug_line_sections(&self) -> Vec<DwarfLineSectionPayload>;
}

/// Extracts `.debug_line` and optional `.debug_line_str` sections from an ELF64, Mach-O 64, or PE32+ file buffer.
///
/// # Arguments
/// * `image_bytes` - Raw executable, object, dSYM, or shared-library file bytes.
/// * `vm_slide` - Signed ASLR virtual-memory slide associated with the loaded image.
///
/// # Returns
/// `Some(DwarfLineSectionPayload)` when a non-empty `.debug_line` / `__debug_line` section is found, else `None`.
#[must_use]
pub fn extract_debug_line_sections_from_image_bytes(
    image_bytes: &[u8],
    vm_slide: i64,
) -> Option<DwarfLineSectionPayload> {
    if image_bytes.starts_with(b"\x7FELF\x02") {
        return extract_elf64_debug_line_sections(image_bytes, vm_slide);
    }
    if image_bytes
        .first_chunk::<4>()
        .is_some_and(|m| u32::from_le_bytes(*m) == 0xFEED_FACF)
    {
        return extract_macho64_debug_line_sections(image_bytes, vm_slide);
    }
    if image_bytes.starts_with(b"MZ") {
        return extract_pe_debug_line_sections(image_bytes, vm_slide);
    }
    None
}

/// Reads a little-endian `u16` from `buf` at `off` (defaulting to `0` when out of bounds).
///
/// # Arguments
/// * `buf` - Source byte slice.
/// * `off` - Byte offset.
///
/// # Returns
/// Decoded little-endian `u16`.
fn dwarf_le_u16(buf: &[u8], off: usize) -> u16 {
    buf.get(off..off.saturating_add(2))
        .and_then(<[u8]>::first_chunk::<2>)
        .copied()
        .map_or(0, u16::from_le_bytes)
}

/// Reads a little-endian `u32` from `buf` at `off` (defaulting to `0` when out of bounds).
///
/// # Arguments
/// * `buf` - Source byte slice.
/// * `off` - Byte offset.
///
/// # Returns
/// Decoded little-endian `u32`.
fn dwarf_le_u32(buf: &[u8], off: usize) -> u32 {
    buf.get(off..off.saturating_add(4))
        .and_then(<[u8]>::first_chunk::<4>)
        .copied()
        .map_or(0, u32::from_le_bytes)
}

/// Reads a little-endian `u64` from `buf` at `off` (defaulting to `0` when out of bounds).
///
/// # Arguments
/// * `buf` - Source byte slice.
/// * `off` - Byte offset.
///
/// # Returns
/// Decoded little-endian `u64`.
fn dwarf_le_u64(buf: &[u8], off: usize) -> u64 {
    buf.get(off..off.saturating_add(8))
        .and_then(<[u8]>::first_chunk::<8>)
        .copied()
        .map_or(0, u64::from_le_bytes)
}

/// Extracts `.debug_line` and `.debug_line_str` from a 64-bit little-endian ELF image buffer.
///
/// # Arguments
/// * `bytes` - Raw ELF64 file bytes.
/// * `vm_slide` - Signed ASLR VM slide.
///
/// # Returns
/// `Some(DwarfLineSectionPayload)` if `.debug_line` is present and non-empty, else `None`.
fn extract_elf64_debug_line_sections(
    bytes: &[u8],
    vm_slide: i64,
) -> Option<DwarfLineSectionPayload> {
    let hdr = bytes.first_chunk::<64>()?;
    if hdr.get(5) != Some(&1) {
        return None;
    }
    let shoff = usize::try_from(dwarf_le_u64(hdr, 40)).unwrap_or(usize::MAX);
    let shentsize = usize::from(dwarf_le_u16(hdr, 58));
    let shnum = usize::from(dwarf_le_u16(hdr, 60));
    let shstrndx = usize::from(dwarf_le_u16(hdr, 62));
    if shentsize < 64 || shnum == 0 || shstrndx >= shnum {
        return None;
    }
    let str_hdr_off = shoff.saturating_add(shstrndx.saturating_mul(shentsize));
    let str_hdr = bytes.get(str_hdr_off..str_hdr_off.saturating_add(64))?;
    let str_off = usize::try_from(dwarf_le_u64(str_hdr, 24)).unwrap_or(usize::MAX);
    let str_sz = usize::try_from(dwarf_le_u64(str_hdr, 32)).unwrap_or(usize::MAX);
    let shstrtab = bytes.get(str_off..str_off.saturating_add(str_sz))?;
    let mut debug_line = Vec::new();
    let mut debug_line_str = Vec::new();
    for idx in 0..shnum {
        let off = shoff.saturating_add(idx.saturating_mul(shentsize));
        let sh = bytes.get(off..off.saturating_add(64))?;
        let name_off = usize::try_from(dwarf_le_u32(sh, 0)).unwrap_or(usize::MAX);
        let tail = shstrtab.get(name_off..).unwrap_or(&[]);
        let nul = tail.iter().position(|&b| b == 0).unwrap_or(0);
        let name = tail.get(..nul).unwrap_or(&[]);
        let sec_off = usize::try_from(dwarf_le_u64(sh, 24)).unwrap_or(usize::MAX);
        let sec_sz = usize::try_from(dwarf_le_u64(sh, 32)).unwrap_or(0);
        if sec_sz > 0
            && let Some(data) = bytes.get(sec_off..sec_off.saturating_add(sec_sz))
        {
            if name == b".debug_line" {
                debug_line = data.to_vec();
            } else if name == b".debug_line_str" {
                debug_line_str = data.to_vec();
            }
        }
    }
    (!debug_line.is_empty()).then_some(DwarfLineSectionPayload {
        debug_line,
        debug_line_str,
        vm_slide,
    })
}

/// Extracts `__debug_line` and `__debug_line_str` from a 64-bit Mach-O binary or `.dSYM` DWARF file buffer.
///
/// # Arguments
/// * `bytes` - Raw Mach-O 64 file bytes.
/// * `vm_slide` - Signed ASLR VM slide.
///
/// # Returns
/// `Some(DwarfLineSectionPayload)` if `__debug_line` is present and non-empty, else `None`.
fn extract_macho64_debug_line_sections(
    bytes: &[u8],
    vm_slide: i64,
) -> Option<DwarfLineSectionPayload> {
    let hdr = bytes.first_chunk::<32>()?;
    let ncmds = usize::try_from(dwarf_le_u32(hdr, 16)).unwrap_or(0);
    let sizeofcmds = usize::try_from(dwarf_le_u32(hdr, 20)).unwrap_or(0);
    let cmds_end = 32_usize.saturating_add(sizeofcmds).min(bytes.len());
    let mut off = 32_usize;
    let mut debug_line = Vec::new();
    let mut debug_line_str = Vec::new();
    for _ in 0..ncmds {
        let ch = bytes.get(off..cmds_end)?.first_chunk::<8>()?;
        let cmd = dwarf_le_u32(ch, 0);
        let cmdsize = usize::try_from(dwarf_le_u32(ch, 4)).unwrap_or(0);
        if cmdsize < 8 {
            return None;
        }
        let next_off = off.saturating_add(cmdsize);
        if cmd == 0x19
            && let Some(seg) = bytes.get(off..next_off)
        {
            let nsects = usize::try_from(dwarf_le_u32(seg, 64)).unwrap_or(0);
            if let Some(sbytes) = seg.get(72..72_usize.saturating_add(nsects.saturating_mul(80))) {
                for sh in sbytes.as_chunks::<80>().0 {
                    let sname = sh.get(..16).unwrap_or(&[]);
                    let sz = usize::try_from(dwarf_le_u64(sh, 40)).unwrap_or(0);
                    let foff = usize::try_from(dwarf_le_u32(sh, 48)).unwrap_or(0);
                    if sz > 0
                        && let Some(data) = bytes.get(foff..foff.saturating_add(sz))
                    {
                        if sname == b"__debug_line\0\0\0\0" {
                            debug_line = data.to_vec();
                        } else if sname == b"__debug_line_str" {
                            debug_line_str = data.to_vec();
                        }
                    }
                }
            }
        }
        off = next_off;
    }
    (!debug_line.is_empty()).then_some(DwarfLineSectionPayload {
        debug_line,
        debug_line_str,
        vm_slide,
    })
}

/// Resolves an 8-byte COFF section header name (`short_nm`) against the COFF string table when prefixed with `'/'`.
///
/// # Arguments
/// * `bytes` - Full PE/COFF file byte slice.
/// * `short_nm` - Trimmed 0..=8 byte section name field.
/// * `sym_off` - COFF `PointerToSymbolTable` (`0` disables string-table resolution).
/// * `strtab_base` - Byte offset of the COFF string table inside `bytes`.
///
/// # Returns
/// Resolved section name byte slice.
fn resolve_coff_section_name<'a>(
    bytes: &'a [u8],
    short_nm: &'a [u8],
    sym_off: usize,
    strtab_base: usize,
) -> &'a [u8] {
    if sym_off == 0 {
        return short_nm;
    }
    let Some((&b'/', digits)) = short_nm.split_first() else {
        return short_nm;
    };
    let Some(soff) = core::str::from_utf8(digits)
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
    else {
        return short_nm;
    };
    let Some(tail) = bytes.get(strtab_base.saturating_add(soff)..) else {
        return short_nm;
    };
    let nul = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
    tail.get(..nul).unwrap_or(short_nm)
}

/// Extracts `.debug_line` (or `/<off>` COFF long name) and `.debug_line_str` from a PE32+/COFF file buffer.
///
/// # Arguments
/// * `bytes` - Raw PE32+ file bytes.
/// * `vm_slide` - Signed ASLR VM slide.
///
/// # Returns
/// `Some(DwarfLineSectionPayload)` if `.debug_line` is present and non-empty, else `None`.
fn extract_pe_debug_line_sections(bytes: &[u8], vm_slide: i64) -> Option<DwarfLineSectionPayload> {
    if bytes.len() < 64 {
        return None;
    }
    let lfanew = usize::try_from(dwarf_le_u32(bytes, 60)).unwrap_or(usize::MAX);
    if bytes.get(lfanew..lfanew.saturating_add(4)) != Some(b"PE\0\0") {
        return None;
    }
    let coff = bytes.get(lfanew.saturating_add(4)..lfanew.saturating_add(24))?;
    let nsects = usize::from(dwarf_le_u16(coff, 2));
    let sym_off = usize::try_from(dwarf_le_u32(coff, 8)).unwrap_or(0);
    let nsyms = usize::try_from(dwarf_le_u32(coff, 12)).unwrap_or(0);
    let opt_sz = usize::from(dwarf_le_u16(coff, 16));
    let sec_base = lfanew.saturating_add(24).saturating_add(opt_sz);
    let sec_bytes = bytes.get(sec_base..sec_base.saturating_add(nsects.saturating_mul(40)))?;
    let strtab_base = sym_off.saturating_add(nsyms.saturating_mul(18));
    let mut debug_line = Vec::new();
    let mut debug_line_str = Vec::new();
    for sh in sec_bytes.as_chunks::<40>().0 {
        let raw_nm = sh.get(..8).unwrap_or(&[]);
        let nm_end = raw_nm.iter().position(|&b| b == 0).unwrap_or(8);
        let short_nm = raw_nm.get(..nm_end).unwrap_or(&[]);
        let resolved = resolve_coff_section_name(bytes, short_nm, sym_off, strtab_base);
        let vsz = usize::try_from(dwarf_le_u32(sh, 8)).unwrap_or(0);
        let rsz = usize::try_from(dwarf_le_u32(sh, 16)).unwrap_or(0);
        let roff = usize::try_from(dwarf_le_u32(sh, 20)).unwrap_or(0);
        let take_len = if vsz > 0 && vsz < rsz { vsz } else { rsz };
        if take_len > 0
            && let Some(data) = bytes.get(roff..roff.saturating_add(take_len))
        {
            if resolved == b".debug_line" || resolved == b".debug_l" {
                debug_line = data.to_vec();
            } else if resolved == b".debug_line_str" {
                debug_line_str = data.to_vec();
            }
        }
    }
    (!debug_line.is_empty()).then_some(DwarfLineSectionPayload {
        debug_line,
        debug_line_str,
        vm_slide,
    })
}

/// Production [`DwarfReadPort`] reading `.debug_line` from the active executable and registered `Dynlink` plugins.
#[derive(Debug, Default)]
pub struct HostDwarfReadPort {
    /// Additional `(file_path, vm_slide)` shared-plugin images registered on `Dynlink` load.
    extra_images: Mutex<Vec<(std::path::PathBuf, i64)>>,
}

impl HostDwarfReadPort {
    /// Creates a new [`HostDwarfReadPort`].
    ///
    /// # Returns
    /// Fresh [`HostDwarfReadPort`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            extra_images: Mutex::new(Vec::new()),
        }
    }

    /// Registers an additional shared-plugin or companion DWARF file path and ASLR `vm_slide`.
    ///
    /// # Arguments
    /// * `path` - Filesystem path of the plugin or DWARF object.
    /// * `vm_slide` - Signed ASLR virtual-memory slide of the loaded image.
    pub fn register_image_path(&self, path: std::path::PathBuf, vm_slide: i64) {
        self.extra_images
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push((path, vm_slide));
    }
}

/// Derives the macOS `.dSYM/Contents/Resources/DWARF/<name>` companion DWARF path for `exe_path`.
///
/// # Arguments
/// * `exe_path` - Linked executable path.
///
/// # Returns
/// `Some(dsym_dwarf_path)` when `exe_path` has a non-empty filename component, else `None`.
#[must_use]
pub fn macos_dsym_dwarf_path(exe_path: &std::path::Path) -> Option<std::path::PathBuf> {
    let fname = exe_path.file_name()?;
    let mut bundle = exe_path.as_os_str().to_os_string();
    bundle.push(".dSYM");
    Some(
        std::path::PathBuf::from(bundle)
            .join("Contents")
            .join("Resources")
            .join("DWARF")
            .join(fname),
    )
}

/// Appends the current host executable and its companion macOS `.dSYM` DWARF path onto `candidates`.
///
/// # Arguments
/// * `candidates` - Destination `(image_path, vm_slide)` candidate buffer.
/// * `current_exe_opt` - Optional resolved current executable path (`std::env::current_exe().ok()`).
/// * `exe_slide` - Signed ASLR virtual-memory slide of the current executable image.
pub fn push_host_executable_dwarf_candidates(
    candidates: &mut Vec<(std::path::PathBuf, i64)>,
    current_exe_opt: Option<std::path::PathBuf>,
    exe_slide: i64,
) {
    if let Some(exe_path) = current_exe_opt {
        if let Some(dsym_path) = macos_dsym_dwarf_path(&exe_path) {
            candidates.push((dsym_path, exe_slide));
        }
        candidates.push((exe_path, exe_slide));
    }
}

impl DwarfReadPort for HostDwarfReadPort {
    fn read_debug_line_sections(&self) -> Vec<DwarfLineSectionPayload> {
        let mut candidates = Vec::new();
        #[cfg(not(target_family = "wasm"))]
        {
            /// Read-only anchor inside the current executable/shared object for `dladdr` ASLR slide lookup.
            static SELF_IMAGE_ANCHOR: u8 = 0;
            let probe_addr = std::ptr::from_ref(&SELF_IMAGE_ANCHOR).addr();
            let (exe_slide, _) = crate::frametable::query_host_image_slide_for_addr(probe_addr);
            push_host_executable_dwarf_candidates(
                &mut candidates,
                std::env::current_exe().ok(),
                exe_slide,
            );
        }
        candidates.extend(
            self.extra_images
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .iter()
                .cloned(),
        );
        let mut out = Vec::new();
        for (path, slide) in candidates {
            if let Ok(bytes) = std::fs::read(&path)
                && let Some(payload) = extract_debug_line_sections_from_image_bytes(&bytes, slide)
            {
                out.push(payload);
            }
        }
        out
    }
}

/// Deterministic in-memory [`DwarfReadPort`] double for unit testing DWARF v4/v5 `.debug_line` symbolization.
#[derive(Debug, Default)]
pub struct SimulatedDwarfReadPort {
    /// Configured `.debug_line` payloads returned verbatim by [`DwarfReadPort::read_debug_line_sections`].
    payloads: Mutex<Vec<DwarfLineSectionPayload>>,
}

impl SimulatedDwarfReadPort {
    /// Creates an empty [`SimulatedDwarfReadPort`].
    ///
    /// # Returns
    /// Fresh [`SimulatedDwarfReadPort`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            payloads: Mutex::new(Vec::new()),
        }
    }

    /// Appends a [`DwarfLineSectionPayload`] to this test double.
    ///
    /// # Arguments
    /// * `payload` - Synthetic `.debug_line` payload and `vm_slide`.
    pub fn push_payload(&self, payload: DwarfLineSectionPayload) {
        self.payloads
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(payload);
    }
}

impl DwarfReadPort for SimulatedDwarfReadPort {
    fn read_debug_line_sections(&self) -> Vec<DwarfLineSectionPayload> {
        self.payloads
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}
