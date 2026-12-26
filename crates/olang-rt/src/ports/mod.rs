// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Hexagonal OS memory, synchronization, and fiber architecture ports for `olang-rt`.
//!
//! Defines [`OsMemoryPort`](crate::ports::OsMemoryPort), [`OsSyncPort`](crate::ports::OsSyncPort), and [`FiberArchPort`](crate::ports::FiberArchPort) alongside production POSIX/host
//! adapters ([`HostMemoryPort`](crate::ports::HostMemoryPort), [`HostSyncPort`](crate::ports::HostSyncPort)) and deterministic fault-injectable simulated
//! adapters ([`SimulatedMemoryPort`](crate::ports::SimulatedMemoryPort), [`SimulatedSyncPort`](crate::ports::SimulatedSyncPort), [`SimulatedFiberArchPort`](crate::ports::SimulatedFiberArchPort)).

use olang_error::{OlangError, OlangResult};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;
#[cfg(target_family = "wasm")]
use wasm_arena_and_io::wasm_host_arena_manager;

/// ELF, Mach-O 64, and PE/COFF `.debug_line` section readers plus `FiberArchPort`.
mod dwarf_sections;
/// Host and deterministic simulated thread, mutex, condition-variable, and park schedulers.
mod sync_and_threads;
/// WebAssembly linear-memory `64 KiB` page arena manager and freestanding/WASI host I/O ports.
mod wasm_arena_and_io;
pub use dwarf_sections::{
    DwarfLineSectionPayload, DwarfReadPort, FiberArchPort, FiberEntryFn, HostDwarfReadPort,
    MSF7_PDB_MAGIC, SimulatedDwarfReadPort, SimulatedFiberArchPort, StackContextId,
    extract_debug_line_sections_from_image_bytes, extract_pe_codeview_pdb_target,
    macos_dsym_dwarf_path, push_host_executable_dwarf_candidates, resolve_pe_companion_pdb_payload,
    windows_pdb_companion_path,
};
pub use sync_and_threads::{
    HostSyncPort, LockAttemptOutcome, OsSyncPort, SyncCondvarId, SyncMutexId, SyncParkId,
    SyncThreadId, ThreadTask,
};
pub use wasm_arena_and_io::{
    DomainThreadingSupport, SINGLE_THREADED_WASM_SPAWN_ERR, SimulatedWasmHostIo,
    SimulatedWasmHostIoState, SimulatedWasmLinearMemory, WASM_PAGE_BYTES, WasmHostIoPort,
    WasmHostIoVtable, WasmMemoryGrowFn, WasmMulticoreThreadsPolicy, WasmPageArenaManager,
    active_domain_threading_support, active_wasm_host_io_port,
    olang_rt_enable_wasm_multicore_threads, set_domain_threading_override,
    set_wasm_host_io_override, set_wasm_multicore_threads_enabled,
};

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
