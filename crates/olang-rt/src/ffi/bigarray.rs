// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Clean-room `<caml/bigarray.h>` `Bigarray` C ABI (`OSEC-2026-22` checked byte sizing).
//!
//! Implements `CamlBaArray`, `CamlBaProxy`, `BIGARRAY_CUSTOM_OPS`, `caml_ba_byte_size`,
//! `caml_ba_alloc`, and `caml_ba_alloc_dims_slice`.

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use olang_error::{OlangError, OlangResult};
use olang_ports::mmap::{MmapRegionId, SharedMmapPort};
use olang_types::ocaml_abi::{BlockTag, Wosize};

use crate::compare::CustomOperations;
use crate::domain::AbiPtr64;
use crate::value::RuntimeValue;

use super::{CamlSize, CamlValue, alloc_custom_internal, or_raise_invalid_arg};

/// Maximum dimensions supported by `<caml/bigarray.h>` (`16`).
pub const CAML_BA_MAX_NUM_DIMS: usize = 16;

/// SIMD128 byte alignment (`16` bytes) guaranteed for all runtime-managed `Bigarray` backing buffers.
pub const CAML_BA_SIMD_ALIGN: usize = 16;

/// 64-bit IEEE-754 `float64_elt` element kind flag (`0x01`).
pub const CAML_BA_FLOAT64: CamlValue = 0x01;
/// Unsigned 8-bit `int8_unsigned_elt` element kind flag (`0x03`).
pub const CAML_BA_UINT8: CamlValue = 0x03;
/// Zero-based row-major `c_layout` flag (`0x000`).
pub const CAML_BA_C_LAYOUT: CamlValue = 0x000;
/// One-based column-major `fortran_layout` flag (`0x100`).
pub const CAML_BA_FORTRAN_LAYOUT: CamlValue = 0x100;
/// Bitmask isolating `caml_ba_kind` (`0xFF`).
pub const CAML_BA_KIND_MASK: CamlValue = 0xFF;
/// Bitmask isolating `caml_ba_layout` (`0x100`).
pub const CAML_BA_LAYOUT_MASK: CamlValue = 0x100;
/// Bitmask isolating `caml_ba_managed` (`0x600`).
pub const CAML_BA_MANAGED_MASK: CamlValue = 0x600;
/// Externally owned C buffer flag (`0x000`).
pub const CAML_BA_EXTERNAL: CamlValue = 0x000;
/// Runtime-managed heap buffer flag (`0x200`).
pub const CAML_BA_MANAGED: CamlValue = 0x200;
/// `mmap`-backed buffer flag (`0x400`).
pub const CAML_BA_MAPPED_FILE: CamlValue = 0x400;

/// Provenance of a `Bigarray` backing buffer so finalization invokes the matching deallocator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BaBufferOrigin {
    /// Zero-initialized 16-byte-aligned buffer allocated by [`alloc_bigarray_buffer`].
    RustAligned {
        /// Byte capacity passed to [`alloc_bigarray_buffer`].
        alloc_bytes: usize,
    },
    /// Externally allocated C heap buffer (`libc::malloc` / `caml_stat_alloc`) transferred with `CAML_BA_MANAGED`.
    ExternalCMalloc,
    /// Memory-mapped file view (`CAML_BA_MAPPED_FILE`) reclaimed via [`SharedMmapPort::unmap`] or OS `munmap` / `UnmapViewOfFile`.
    MappedFile {
        /// Logical mapped byte length of the `Bigarray` view.
        map_len: usize,
    },
    /// Caller-owned or view-aliased buffer not directly freed (`CAML_BA_EXTERNAL` / view).
    Borrowed,
}

/// Entry tracking a [`SharedMmapPort`]-backed `CAML_BA_MAPPED_FILE` region by its data pointer address.
struct RegisteredMmapRegion {
    /// Port-assigned [`MmapRegionId`] handle.
    region_id: MmapRegionId,
    /// Optional owning [`SharedMmapPort`] invoked automatically during GC finalization.
    port: Option<Arc<dyn SharedMmapPort>>,
}

/// Returns the process-wide thread-safe registry mapping `Bigarray` data addresses to [`MmapRegionId`] handles.
///
/// # Returns
/// Reference to the global mutex-protected mapped-region table.
fn mapped_bigarray_registry() -> &'static Mutex<BTreeMap<usize, RegisteredMmapRegion>> {
    static REGISTRY: OnceLock<Mutex<BTreeMap<usize, RegisteredMmapRegion>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Registers an active `CAML_BA_MAPPED_FILE` `Bigarray` data address with its [`MmapRegionId`].
///
/// # Arguments
/// * `addr` - Non-zero virtual address of `CamlBaArray::data` (`0` is a no-op).
/// * `region_id` - [`MmapRegionId`] assigned by a [`SharedMmapPort`].
pub fn register_mapped_bigarray_region(addr: usize, region_id: MmapRegionId) {
    if addr == 0 {
        return;
    }
    let mut guard = mapped_bigarray_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _ = guard.insert(
        addr,
        RegisteredMmapRegion {
            region_id,
            port: None,
        },
    );
}

/// Registers an active `CAML_BA_MAPPED_FILE` `Bigarray` data address together with its owning [`SharedMmapPort`]
/// so `bigarray_finalize` and `CamlBaProxy` last-drop unmap `region_id` automatically.
///
/// # Arguments
/// * `addr` - Non-zero virtual address of `CamlBaArray::data` (`0` is a no-op).
/// * `region_id` - [`MmapRegionId`] assigned by `port`.
/// * `port` - Shared [`SharedMmapPort`] responsible for unmapping `region_id` on finalization.
pub fn register_mapped_bigarray_region_with_port(
    addr: usize,
    region_id: MmapRegionId,
    port: Arc<dyn SharedMmapPort>,
) {
    if addr == 0 {
        return;
    }
    let mut guard = mapped_bigarray_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _ = guard.insert(
        addr,
        RegisteredMmapRegion {
            region_id,
            port: Some(port),
        },
    );
}

/// Reports whether `addr` is currently tracked in the `CAML_BA_MAPPED_FILE` region registry.
///
/// # Arguments
/// * `addr` - Virtual address of `CamlBaArray::data`.
///
/// # Returns
/// `true` if `addr` is registered and has not yet been unmapped.
#[must_use]
pub fn is_mapped_bigarray_region_registered(addr: usize) -> bool {
    mapped_bigarray_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains_key(&addr)
}

/// Unregisters `addr` and unmaps its [`MmapRegionId`] through an injected [`SharedMmapPort`].
///
/// # Arguments
/// * `addr` - Virtual address previously registered via [`register_mapped_bigarray_region`].
/// * `port` - [`SharedMmapPort`] owning the mapped region.
///
/// # Returns
/// `Ok(true)` if `addr` was registered and unmapped via `port`, or `Ok(false)` if `addr` was not registered.
///
/// # Errors
/// Returns [`OlangError`] if `port.unmap(...)` fails.
pub fn release_mapped_region_with_port(
    addr: usize,
    port: &dyn SharedMmapPort,
) -> OlangResult<bool> {
    let removed = mapped_bigarray_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&addr);
    let Some(entry) = removed else {
        return Ok(false);
    };
    port.unmap(entry.region_id)?;
    Ok(true)
}

/// Aligns a `Unix.map_file` data address downward to its enclosing OS page boundary and adjusts `map_len`.
///
/// # Arguments
/// * `addr` - Logical `CamlBaArray::data` virtual address (possibly offset within its first page).
/// * `map_len` - Logical `Bigarray` byte length.
/// * `page_size` - Kernel page size in bytes (non-power-of-two values fall back to `4096`).
///
/// # Returns
/// Pair `(page_aligned_addr, adjusted_total_map_len)`.
#[must_use]
pub const fn align_down_mmap_span(addr: usize, map_len: usize, page_size: usize) -> (usize, usize) {
    let eff_page = if page_size.is_power_of_two() {
        page_size
    } else {
        4096
    };
    let delta = addr & eff_page.saturating_sub(1);
    (addr.saturating_sub(delta), map_len.saturating_add(delta))
}

/// Reclaims a `CAML_BA_MAPPED_FILE` region either through its registered [`SharedMmapPort`] or via
/// the host kernel (`libc::munmap` on POSIX, `UnmapViewOfFile` on Windows).
///
/// # Arguments
/// * `ptr` - Mapped `CamlBaArray::data` pointer (`NULL` is a safe no-op).
/// * `map_len` - Logical mapped byte length of the `Bigarray`.
///
/// # Safety
/// When `ptr` is non-null and not tracked in `mapped_bigarray_registry`, `ptr` must point into a
/// live OS file/anonymous memory mapping of `map_len` bytes that is no longer accessed afterward.
pub unsafe fn unmap_registered_or_os_region(ptr: *mut c_void, map_len: usize) {
    if ptr.is_null() {
        return;
    }
    let addr = ptr.addr();
    let removed = mapped_bigarray_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&addr);
    if let Some(entry) = removed {
        if let Some(port) = entry.port {
            let _ = port.unmap(entry.region_id);
        }
        return;
    }
    #[cfg(unix)]
    {
        // SAFETY: `sysconf(_SC_PAGESIZE)` is a thread-safe POSIX constant query.
        let raw_ps = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap_or(4096);
        let (aligned_addr, total_len) = align_down_mmap_span(addr, map_len, raw_ps);
        if total_len > 0 {
            let aligned_ptr = ptr::with_exposed_provenance_mut::<c_void>(aligned_addr);
            // SAFETY: Caller guarantees `ptr` points into an active `libc::mmap` mapping covering `total_len` bytes.
            let _ = unsafe { libc::munmap(aligned_ptr, total_len) };
        }
    }
    #[cfg(windows)]
    {
        unsafe extern "system" {
            /// Unmaps a mapped view of a file from the calling process's virtual address space.
            fn UnmapViewOfFile(lp_base_address: *const c_void) -> i32;
        }
        let _ = map_len;
        // SAFETY: Caller guarantees `ptr` is a live `MapViewOfFile` view pointer.
        let _ = unsafe { UnmapViewOfFile(ptr.cast_const()) };
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = map_len;
    }
}

/// Reference-counted sharing proxy matching `struct caml_ba_proxy` in `<caml/bigarray.h>`.
#[repr(C)]
#[derive(Debug)]
pub struct CamlBaProxy {
    /// Atomic reference count across aliasing views across domains.
    pub refcount: AtomicUsize,
    /// Backing allocation pointer.
    pub data: *mut c_void,
    /// Backing allocation byte size.
    pub size: CamlSize,
    /// Allocation provenance of `data` for safe reclamation on last drop.
    pub origin: BaBufferOrigin,
}

/// Inline `Custom_tag` payload matching `struct caml_ba_array` in `<caml/bigarray.h>`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CamlBaArray {
    /// Element 0 data pointer (`NULL` when total element count is `0` and unmanaged).
    pub data: *mut c_void,
    /// Number of dimensions (`0..=CAML_BA_MAX_NUM_DIMS`).
    pub num_dims: CamlValue,
    /// Bitwise OR of kind, layout, and ownership flags.
    pub flags: CamlValue,
    /// Optional sharing proxy pointer (`NULL` when unshared).
    pub proxy: *mut CamlBaProxy,
    /// Extent of each dimension (`dim[0..num_dims]`).
    pub dim: [CamlValue; CAML_BA_MAX_NUM_DIMS],
}

/// Internal custom-block payload storing [`CamlBaArray`] at offset `0` (`Data_custom_val(v)`)
/// followed by [`BaBufferOrigin`] provenance so `RustAligned` and `ExternalCMalloc` buffers never cross-free.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct CamlBaManagedPayload {
    /// Public `<caml/bigarray.h>` descriptor at offset `0` of `Data_custom_val(v)`.
    array: CamlBaArray,
    /// Provenance of `array.data` when unproxied (transferred to [`CamlBaProxy::origin`] on first view).
    origin: BaBufferOrigin,
}

/// Constructs the 16-byte-aligned (`SIMD128`-ready) [`Layout`] for a `Bigarray` buffer of `byte_len` bytes.
///
/// # Arguments
/// * `byte_len` - Logical payload byte length (`0`-byte arrays allocate `1` aligned byte).
///
/// # Returns
/// Validated 16-byte-aligned [`Layout`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `byte_len` overflows [`Layout::from_size_align`].
pub fn bigarray_simd_layout(byte_len: usize) -> OlangResult<Layout> {
    Layout::from_size_align(byte_len.max(1), CAML_BA_SIMD_ALIGN).map_err(|_| {
        OlangError::RuntimeFault {
            subsystem: "bigarray",
            reason: format!("Bigarray layout overflow for {byte_len} bytes (OSEC-2026-22)"),
        }
    })
}

/// Allocates a zero-initialized 16-byte-aligned (`SIMD128`-ready) `CAML_BA_MANAGED` buffer without `libc`.
///
/// # Arguments
/// * `byte_len` - Logical payload byte length (`0`-byte arrays allocate `1` aligned byte).
///
/// # Returns
/// Pair `(buffer_ptr, allocated_byte_capacity)`.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if [`bigarray_simd_layout`] overflows or global allocation returns null.
pub fn alloc_bigarray_buffer(byte_len: usize) -> OlangResult<(*mut c_void, usize)> {
    let layout = bigarray_simd_layout(byte_len)?;
    // SAFETY: `layout.size() >= 1` and `layout.align() == 16`.
    let raw = unsafe { alloc_zeroed(layout) };
    if raw.is_null() {
        return Err(OlangError::RuntimeFault {
            subsystem: "bigarray",
            reason: format!("alloc_zeroed failed for {byte_len}-byte Bigarray"),
        });
    }
    Ok((raw.cast::<c_void>(), layout.size()))
}

/// Releases a 16-byte-aligned `CAML_BA_MANAGED` buffer previously allocated by [`alloc_bigarray_buffer`].
///
/// # Arguments
/// * `ptr` - Backing buffer pointer (`NULL` is a safe no-op).
/// * `alloc_bytes` - Byte capacity originally passed to [`alloc_bigarray_buffer`].
///
/// # Safety
/// When `ptr` is non-null and `bigarray_simd_layout(alloc_bytes)` is `Ok`, `ptr` must have been
/// allocated via [`alloc_bigarray_buffer`] with the matching byte capacity and not yet freed.
pub unsafe fn free_bigarray_buffer(ptr: *mut c_void, alloc_bytes: usize) {
    if !ptr.is_null()
        && let Ok(layout) = bigarray_simd_layout(alloc_bytes)
    {
        // SAFETY: Caller guarantees `ptr` was allocated with `layout` by `alloc_bigarray_buffer`.
        unsafe { dealloc(ptr.cast::<u8>(), layout) };
    }
}

/// Returns the element byte width for `kind` (`flags & 0xFF`).
///
/// # Arguments
/// * `kind` - `caml_ba_kind` code (`0x00..=0x0D`).
///
/// # Returns
/// Element size in bytes (`1`, `2`, `4`, `8`, or `16`).
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on unknown `caml_ba_kind` codes (`OSEC-2026-22`).
pub fn element_byte_width(kind: CamlValue) -> OlangResult<usize> {
    match kind {
        0x02 | 0x03 | 0x0C => Ok(1),
        0x04 | 0x05 | 0x0D => Ok(2),
        0x00 | 0x06 => Ok(4),
        0x01 | 0x07 | 0x08 | 0x09 | 0x0A => Ok(8),
        0x0B => Ok(16),
        other => Err(OlangError::RuntimeFault {
            subsystem: "bigarray",
            reason: format!("unknown caml_ba_kind 0x{other:x} (OSEC-2026-22)"),
        }),
    }
}

/// Computes the checked total byte size of `(flags, dims)`, enforcing **`OSEC-2026-22`**
/// non-negative dimension checks and `checked_mul` overflow protection.
///
/// # Arguments
/// * `flags` - `Bigarray` flags word.
/// * `dims` - Slice of dimension extents (`len <= CAML_BA_MAX_NUM_DIMS`).
///
/// # Returns
/// Checked byte count.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on invalid `num_dims`, negative dimensions, unknown kind,
/// or arithmetic overflow (`OSEC-2026-22`).
pub fn checked_bigarray_bytes(flags: CamlValue, dims: &[CamlValue]) -> OlangResult<usize> {
    if dims.len() > CAML_BA_MAX_NUM_DIMS {
        return Err(OlangError::RuntimeFault {
            subsystem: "bigarray",
            reason: format!(
                "Bigarray num_dims {} exceeds CAML_BA_MAX_NUM_DIMS={CAML_BA_MAX_NUM_DIMS}",
                dims.len()
            ),
        });
    }
    let mut total = element_byte_width(flags & CAML_BA_KIND_MASK)?;
    for &d in dims {
        let extent = usize::try_from(d).map_err(|_| OlangError::RuntimeFault {
            subsystem: "bigarray",
            reason: format!("negative Bigarray dimension {d} (OSEC-2026-22)"),
        })?;
        total = total
            .checked_mul(extent)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "bigarray",
                reason: String::from("Bigarray byte size overflow (OSEC-2026-22)"),
            })?;
    }
    Ok(total)
}

/// Releases a `Bigarray` backing buffer according to its [`BaBufferOrigin`] provenance.
///
/// # Arguments
/// * `ptr` - Backing buffer pointer (`NULL` is a safe no-op).
/// * `origin` - [`BaBufferOrigin`] provenance tag.
///
/// # Safety
/// When `ptr` is non-null, `origin` must accurately reflect how `ptr` was allocated and `ptr`
/// must not have been freed yet.
pub unsafe fn release_ba_buffer_by_origin(ptr: *mut c_void, origin: BaBufferOrigin) {
    if ptr.is_null() {
        return;
    }
    match origin {
        BaBufferOrigin::RustAligned { alloc_bytes } => {
            // SAFETY: Caller guarantees `ptr` was allocated via `alloc_bigarray_buffer` with `alloc_bytes`.
            unsafe { free_bigarray_buffer(ptr, alloc_bytes) };
        }
        BaBufferOrigin::ExternalCMalloc => {
            // SAFETY: Caller transferred a C `malloc` / `caml_stat_alloc` buffer via `CAML_BA_MANAGED`.
            unsafe {
                super::caml_stat_free(ptr);
            }
        }
        BaBufferOrigin::MappedFile { map_len } => {
            // SAFETY: Caller guarantees `ptr` is an active `CAML_BA_MAPPED_FILE` region of `map_len` bytes.
            unsafe { unmap_registered_or_os_region(ptr, map_len) };
        }
        BaBufferOrigin::Borrowed => {}
    }
}

/// Custom finalizer releasing `CAML_BA_MANAGED` and `CAML_BA_MAPPED_FILE` buffers according to [`BaBufferOrigin`] on GC sweep.
///
/// # Arguments
/// * `v` - Raw 64-bit OCaml `value` of finalized `Bigarray` custom block.
///
/// # Safety
/// Caller must pass a live `Custom_tag` `Bigarray` block whose managed or mapped buffer is uniquely owned
/// (or shared via atomic `CamlBaProxy` refcount).
pub unsafe extern "C" fn bigarray_finalize(v: CamlValue) {
    let base = AbiPtr64::<u64>::from_raw_u64(v.cast_unsigned()).as_mut_ptr();
    // SAFETY: `Data_custom_val(v)` starts at `&Field(v, 1)` and holds `CamlBaManagedPayload`.
    let payload_ptr = unsafe { base.add(1).cast::<CamlBaManagedPayload>() };
    // SAFETY: `payload_ptr` is valid inside `v`.
    let payload = unsafe { *payload_ptr };
    let desc = payload.array;
    let managed_bits = desc.flags & CAML_BA_MANAGED_MASK;
    if managed_bits != CAML_BA_MANAGED && managed_bits != CAML_BA_MAPPED_FILE {
        return;
    }
    if desc.proxy.is_null() {
        if !desc.data.is_null() {
            // SAFETY: `desc.data` matches `payload.origin` and is uniquely owned by this unproxied block.
            unsafe { release_ba_buffer_by_origin(desc.data, payload.origin) };
            // SAFETY: Nulling `data` makes finalization idempotent.
            unsafe { (*payload_ptr).array.data = ptr::null_mut() };
        }
    } else {
        // SAFETY: Nulling `proxy` and `data` when `v` drops its share makes finalization idempotent.
        unsafe {
            (*payload_ptr).array.proxy = ptr::null_mut();
            (*payload_ptr).array.data = ptr::null_mut();
        }
        // SAFETY: `desc.proxy` was allocated via `Box::into_raw` with atomic `refcount`.
        let prev_rc = unsafe { (*desc.proxy).refcount.fetch_sub(1, Ordering::AcqRel) };
        if prev_rc == 1 {
            // SAFETY: Reclaiming proxy + backing buffer on last atomic reference drop.
            let proxy_box = unsafe { Box::from_raw(desc.proxy) };
            // SAFETY: `proxy_box.data` matches `proxy_box.origin`.
            unsafe { release_ba_buffer_by_origin(proxy_box.data, proxy_box.origin) };
        }
    }
}

/// Canonical `custom_operations` vtable for `<caml/bigarray.h>` (`"_bigarray"`).
pub static BIGARRAY_CUSTOM_OPS: CustomOperations = CustomOperations {
    identifier: c"_bigarray".as_ptr(),
    finalize: Some(bigarray_finalize),
    compare: None,
    hash: None,
    serialize: None,
    deserialize: None,
    compare_ext: None,
    fixed_length: ptr::null(),
};

/// Allocates a `Bigarray` custom block from validated Rust arguments (`OSEC-2026-22`).
///
/// # Arguments
/// * `flags` - Bitwise OR of kind, layout, and managed flags.
/// * `data` - Caller-supplied buffer pointer, or `null_mut()` to allocate zeroed 16B-aligned `CAML_BA_MANAGED` memory.
/// * `dims` - Dimension extents (`len <= CAML_BA_MAX_NUM_DIMS`).
///
/// # Returns
/// Allocated `Bigarray` [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on dimension/overflow errors or allocation failure.
pub fn alloc_bigarray_checked(
    flags: CamlValue,
    data: *mut c_void,
    dims: &[CamlValue],
) -> OlangResult<RuntimeValue> {
    super::ensure_bigarray_custom_ops_registered();
    let byte_size = checked_bigarray_bytes(flags, dims)?;
    let ops = &raw const BIGARRAY_CUSTOM_OPS;
    let blk = alloc_custom_internal(ops, size_of::<CamlBaManagedPayload>(), byte_size)?;
    let managed_mode = flags & CAML_BA_MANAGED_MASK;
    let (actual_data, final_flags, origin) = if data.is_null() {
        let (buf, cap) = alloc_bigarray_buffer(byte_size)?;
        (
            buf,
            (flags & !CAML_BA_MANAGED_MASK) | CAML_BA_MANAGED,
            BaBufferOrigin::RustAligned { alloc_bytes: cap },
        )
    } else if managed_mode == CAML_BA_MANAGED {
        (data, flags, BaBufferOrigin::ExternalCMalloc)
    } else if managed_mode == CAML_BA_MAPPED_FILE {
        (
            data,
            flags,
            BaBufferOrigin::MappedFile { map_len: byte_size },
        )
    } else {
        (data, flags, BaBufferOrigin::Borrowed)
    };

    let mut dim_arr = [0_i64; CAML_BA_MAX_NUM_DIMS];
    for (dst, &src) in dim_arr.iter_mut().zip(dims.iter()) {
        *dst = src;
    }
    let ndims_i64 = i64::try_from(dims.len()).unwrap_or(0);
    let ptr = blk.as_block_ptr()?;
    // SAFETY: `blk` was allocated with `size_of::<CamlBaManagedPayload>()` inline payload bytes at `Field(blk, 1)`.
    unsafe {
        ptr.add(1)
            .cast::<CamlBaManagedPayload>()
            .write(CamlBaManagedPayload {
                array: CamlBaArray {
                    data: actual_data,
                    num_dims: ndims_i64,
                    flags: final_flags,
                    proxy: ptr::null_mut(),
                    dim: dim_arr,
                },
                origin,
            });
    }
    Ok(blk)
}

/// Convenience Rust helper matching `caml_ba_alloc_dims` over a 64-bit `CamlValue` dimension slice.
///
/// # Arguments
/// * `flags` - `Bigarray` flags.
/// * `data` - Existing buffer or `null_mut()`.
/// * `dims` - Dimension extents.
///
/// # Returns
/// Allocated `Bigarray` [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on invalid dimensions or allocation failure.
pub fn caml_ba_alloc_dims_slice(
    flags: CamlValue,
    data: *mut c_void,
    dims: &[CamlValue],
) -> OlangResult<RuntimeValue> {
    alloc_bigarray_checked(flags, data, dims)
}

/// Computes the checked byte size of `*b` (`<caml/bigarray.h>` `caml_ba_byte_size`, `OSEC-2026-22`).
///
/// # Arguments
/// * `b` - Non-null `*const CamlBaArray`.
///
/// # Returns
/// Total payload byte count (raising `Invalid_argument` on null, negative, or overflowing dimensions).
///
/// # Safety
/// Caller must pass a valid readable `*const CamlBaArray` (or `NULL`, which raises `Invalid_argument`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_ba_byte_size(b: *const CamlBaArray) -> CamlSize {
    let res = if b.is_null() {
        Err(OlangError::RuntimeFault {
            subsystem: "bigarray",
            reason: String::from("caml_ba_byte_size: null descriptor"),
        })
    } else {
        // SAFETY: `b` was checked non-null; caller guarantees valid `CamlBaArray`.
        let desc = unsafe { *b };
        usize::try_from(desc.num_dims)
            .ok()
            .and_then(|n| desc.dim.get(..n))
            .map_or_else(
                || {
                    Err(OlangError::RuntimeFault {
                        subsystem: "bigarray",
                        reason: format!("invalid Bigarray num_dims {}", desc.num_dims),
                    })
                },
                |dims| checked_bigarray_bytes(desc.flags, dims),
            )
    };
    u64::try_from(or_raise_invalid_arg(res)).unwrap_or(0)
}

/// Allocates a `Bigarray` descriptor (`<caml/bigarray.h>` `caml_ba_alloc`, `OSEC-2026-22`).
///
/// # Arguments
/// * `flags` - Bitwise OR of `caml_ba_kind`, `caml_ba_layout`, and `caml_ba_managed`.
/// * `num_dims` - Dimension count (`0..=CAML_BA_MAX_NUM_DIMS`).
/// * `data` - Existing C buffer, or `NULL` to allocate zeroed `CAML_BA_MANAGED` storage.
/// * `dim` - Pointer to `num_dims` 64-bit `intnat` dimension extents (may be `NULL` when `num_dims == 0`).
///
/// # Returns
/// Newly allocated 64-bit `Bigarray` OCaml `value`.
///
/// # Safety
/// Caller must ensure `dim` points to at least `num_dims` readable `CamlValue` elements when `num_dims > 0`,
/// and that `data` (if non-null) outlives externally managed views.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_ba_alloc(
    flags: i32,
    num_dims: i32,
    data: *mut c_void,
    dim: *const CamlValue,
) -> CamlValue {
    let res = match usize::try_from(num_dims) {
        Err(_) => Err(OlangError::RuntimeFault {
            subsystem: "bigarray",
            reason: format!("negative Bigarray num_dims {num_dims} (OSEC-2026-22)"),
        }),
        Ok(0) => alloc_bigarray_checked(i64::from(flags), data, &[]),
        Ok(n) if n > CAML_BA_MAX_NUM_DIMS || dim.is_null() => Err(OlangError::RuntimeFault {
            subsystem: "bigarray",
            reason: format!("invalid Bigarray num_dims={n} or null dim pointer (OSEC-2026-22)"),
        }),
        Ok(n) => {
            // SAFETY: `n` is in `1..=CAML_BA_MAX_NUM_DIMS` and `dim` was checked non-null.
            let slice = unsafe { core::slice::from_raw_parts(dim, n) };
            alloc_bigarray_checked(i64::from(flags), data, slice)
        }
    };
    let blk = or_raise_invalid_arg(res);
    blk.raw().cast_signed()
}

/// Reads the inline [`CamlBaArray`] descriptor from a validated `Bigarray` [`RuntimeValue`].
///
/// # Arguments
/// * `rv` - `Custom_tag` `Bigarray` [`RuntimeValue`].
///
/// # Returns
/// Pair `(descriptor_ptr, descriptor_copy)`.
///
/// # Errors
/// Returns [`OlangError`] if `rv` is not an aligned heap block.
///
/// # Safety
/// `rv` must wrap a valid `Bigarray` `Custom_tag` block.
unsafe fn read_ba_desc(rv: RuntimeValue) -> OlangResult<(*mut CamlBaArray, CamlBaArray)> {
    let base = rv.as_block_ptr()?;
    // SAFETY: `Data_custom_val` starts at `&Field(rv, 1)`.
    let dptr = unsafe { base.add(1).cast::<CamlBaArray>() };
    // SAFETY: `dptr` points to inline `CamlBaArray`.
    Ok((dptr, unsafe { *dptr }))
}

/// Decodes an OCaml `int array` into a `Vec<CamlValue>`.
///
/// # Arguments
/// * `arr` - OCaml `int array` [`RuntimeValue`].
///
/// # Returns
/// Decoded 64-bit dimension/coordinate vector.
///
/// # Errors
/// Returns [`OlangError`] if `arr` is malformed.
///
/// # Safety
/// If non-immediate, `arr` must be a live OCaml array block.
unsafe fn decode_int_array(arr: RuntimeValue) -> OlangResult<Vec<CamlValue>> {
    if arr.is_immediate() {
        return Ok(Vec::new());
    }
    // SAFETY: Reading `wosize` and tagged `int` elements of `arr`.
    let hdr = unsafe { arr.read_header()? };
    let n = usize::try_from(hdr.wosize_words).unwrap_or(0);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let elem = unsafe { arr.read_field(i)? };
        out.push(elem.to_int63()?.raw());
    }
    Ok(out)
}

/// Computes the checked linear element index in C or Fortran layout (`OSEC-2026-22`).
///
/// # Arguments
/// * `desc` - Borrowed [`CamlBaArray`] descriptor.
/// * `coords` - Per-axis indices (`0`-based for C layout, `1`-based for Fortran layout).
///
/// # Returns
/// Linear element index into `desc.data`.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on rank mismatch or out-of-bounds coordinates.
fn compute_ba_linear_offset(desc: &CamlBaArray, coords: &[CamlValue]) -> OlangResult<usize> {
    let nd = usize::try_from(desc.num_dims).map_err(|_| OlangError::RuntimeFault {
        subsystem: "bigarray",
        reason: String::from("negative Bigarray rank"),
    })?;
    if coords.len() != nd {
        return Err(OlangError::RuntimeFault {
            subsystem: "bigarray",
            reason: String::from("Bigarray coordinate rank mismatch"),
        });
    }
    let is_fortran = (desc.flags & CAML_BA_LAYOUT_MASK) != 0;
    let base_idx = i64::from(is_fortran);
    let mut offset = 0_usize;
    if is_fortran {
        for axis in (0..nd).rev() {
            let dim_v = desc.dim.get(axis).copied().unwrap_or(0);
            let ext = usize::try_from(dim_v).unwrap_or(0);
            let c_v = coords.get(axis).copied().unwrap_or(-1);
            let adj = c_v.checked_sub(base_idx).unwrap_or(-1);
            let idx = usize::try_from(adj)
                .ok()
                .filter(|&u| u < ext)
                .ok_or_else(|| OlangError::RuntimeFault {
                    subsystem: "bigarray",
                    reason: String::from("index out of bounds"),
                })?;
            offset = offset.saturating_mul(ext).saturating_add(idx);
        }
    } else {
        for (axis, &c) in coords.iter().enumerate().take(nd) {
            let dim_v = desc.dim.get(axis).copied().unwrap_or(0);
            let ext = usize::try_from(dim_v).unwrap_or(0);
            let idx = usize::try_from(c)
                .ok()
                .filter(|&u| u < ext)
                .ok_or_else(|| OlangError::RuntimeFault {
                    subsystem: "bigarray",
                    reason: String::from("index out of bounds"),
                })?;
            offset = offset.saturating_mul(ext).saturating_add(idx);
        }
    }
    Ok(offset)
}

/// Allocates a 2-word `Double_array_tag` (`Complex.t = { re : float; im : float }`) block in `MajorHeap`.
///
/// # Arguments
/// * `re` - Real part (`f64`).
/// * `im` - Imaginary part (`f64`).
///
/// # Returns
/// Allocated `Complex.t` [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError`] if allocation fails.
fn alloc_complex_pair(re: f64, im: f64) -> OlangResult<RuntimeValue> {
    super::with_global_inner(|inner| {
        let wosize = Wosize::new(2)?;
        let blk = inner
            .major_heap
            .alloc_shr(wosize, BlockTag::DoubleArray, 0, None)?;
        // SAFETY: `blk` was freshly allocated as a 2-word `Double_array_tag` block.
        unsafe {
            blk.write_double_field(0, re)?;
            blk.write_double_field(1, im)?;
        }
        Ok(blk)
    })
}

/// Reads `(re, im)` from an OCaml `Complex.t` (`Double_array_tag` 2-float record).
///
/// # Arguments
/// * `val` - Source `Complex.t` [`RuntimeValue`].
///
/// # Returns
/// Pair `(re, im)`.
///
/// # Errors
/// Returns [`OlangError`] if `val` is not a `Double_array_tag` block with at least 2 float fields.
///
/// # Safety
/// Caller must ensure `val` is a live OCaml `RuntimeValue`.
unsafe fn read_complex_pair(val: RuntimeValue) -> OlangResult<(f64, f64)> {
    // SAFETY: Caller guarantees `val` is a live `RuntimeValue`.
    let re = unsafe { val.read_double_field(0)? };
    // SAFETY: Reading imaginary field 1 of `Complex.t`.
    let im = unsafe { val.read_double_field(1)? };
    Ok((re, im))
}

/// Reads element `elem_idx` of `desc` and boxes/tags it according to `desc.flags & CAML_BA_KIND_MASK`.
///
/// # Arguments
/// * `desc` - Borrowed [`CamlBaArray`] descriptor.
/// * `elem_idx` - Bounds-checked linear element index.
///
/// # Returns
/// Raw boxed/tagged OCaml scalar `i64`.
///
/// # Errors
/// Returns [`OlangError`] on byte offset overflow or boxing allocation failure.
///
/// # Safety
/// `elem_idx` must be within `desc.data`'s allocated element capacity.
unsafe fn read_ba_scalar(desc: &CamlBaArray, elem_idx: usize) -> OlangResult<i64> {
    let kind = desc.flags & CAML_BA_KIND_MASK;
    let width = element_byte_width(kind)?;
    let byte_off = elem_idx
        .checked_mul(width)
        .ok_or_else(|| OlangError::RuntimeFault {
            subsystem: "bigarray",
            reason: String::from("Bigarray element byte offset overflow"),
        })?;
    let p = desc.data.cast::<u8>();
    // SAFETY: `elem_idx` was bounds-checked against `desc.dim`.
    let addr = unsafe { p.add(byte_off) };
    let out_rv = match kind {
        0x00 => {
            let bits = unsafe { addr.cast::<u32>().read_unaligned() };
            let v = super::numeric_prims::f32_bits_to_f64(bits);
            super::with_global_inner(|inner| inner.major_heap.alloc_double(v))?
        }
        0x01 => {
            let v = unsafe { addr.cast::<f64>().read_unaligned() };
            super::with_global_inner(|inner| inner.major_heap.alloc_double(v))?
        }
        0x02 => RuntimeValue::from_i64_wrapping(i64::from(unsafe { addr.cast::<i8>().read() })),
        0x03 | 0x0C => RuntimeValue::from_i64_wrapping(i64::from(unsafe { addr.read() })),
        0x04 => RuntimeValue::from_i64_wrapping(i64::from(unsafe {
            addr.cast::<i16>().read_unaligned()
        })),
        0x05 => RuntimeValue::from_i64_wrapping(i64::from(unsafe {
            addr.cast::<u16>().read_unaligned()
        })),
        0x06 => {
            let v = unsafe { addr.cast::<i32>().read_unaligned() };
            super::with_global_inner(|i| crate::marshal::alloc_boxed_int32(&mut i.major_heap, v))?
        }
        0x07 => {
            let v = unsafe { addr.cast::<i64>().read_unaligned() };
            super::with_global_inner(|i| crate::marshal::alloc_boxed_int64(&mut i.major_heap, v))?
        }
        0x08 => RuntimeValue::from_i64_wrapping(unsafe { addr.cast::<i64>().read_unaligned() }),
        0x09 => {
            use crate::marshal::alloc_boxed_nativeint;
            let v = unsafe { addr.cast::<i64>().read_unaligned() };
            super::with_global_inner(|i| alloc_boxed_nativeint(&mut i.major_heap, v))?
        }
        0x0A => {
            let re = super::numeric_prims::f32_bits_to_f64(unsafe {
                addr.cast::<u32>().read_unaligned()
            });
            let im = super::numeric_prims::f32_bits_to_f64(unsafe {
                addr.add(4).cast::<u32>().read_unaligned()
            });
            alloc_complex_pair(re, im)?
        }
        0x0D => {
            let bits = unsafe { addr.cast::<u16>().read_unaligned() };
            let v = super::numeric_prims::f16_bits_to_f64(bits);
            super::with_global_inner(|inner| inner.major_heap.alloc_double(v))?
        }
        _ => {
            // `element_byte_width(kind)` already rejected all codes outside `0x00..=0x0D`,
            // leaving `0x0B` (`CAML_BA_COMPLEX64`: two IEEE-754 `f64`s).
            let re = unsafe { addr.cast::<f64>().read_unaligned() };
            let im = unsafe { addr.add(8).cast::<f64>().read_unaligned() };
            alloc_complex_pair(re, im)?
        }
    };
    Ok(out_rv.raw().cast_signed())
}

/// Writes boxed/tagged OCaml scalar `val` into element `elem_idx` of `desc`.
///
/// # Arguments
/// * `desc` - Borrowed [`CamlBaArray`] descriptor.
/// * `elem_idx` - Bounds-checked linear element index.
/// * `val` - Source OCaml scalar [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError`] on byte offset overflow or malformed scalar value.
///
/// # Safety
/// `elem_idx` must be within `desc.data`'s allocated element capacity.
unsafe fn write_ba_scalar(
    desc: &CamlBaArray,
    elem_idx: usize,
    val: RuntimeValue,
) -> OlangResult<()> {
    let kind = desc.flags & CAML_BA_KIND_MASK;
    let width = element_byte_width(kind)?;
    let byte_off = elem_idx
        .checked_mul(width)
        .ok_or_else(|| OlangError::RuntimeFault {
            subsystem: "bigarray",
            reason: String::from("Bigarray element byte offset overflow"),
        })?;
    let p = desc.data.cast::<u8>();
    // SAFETY: `elem_idx` was bounds-checked against `desc.dim`.
    let addr = unsafe { p.add(byte_off) };
    match kind {
        0x00 => {
            let f = unsafe { val.read_double()? };
            let bits = super::numeric_prims::f64_to_f32_bits(f);
            unsafe { addr.cast::<u32>().write_unaligned(bits) };
        }
        0x01 => {
            let f = unsafe { val.read_double()? };
            unsafe { addr.cast::<f64>().write_unaligned(f) };
        }
        0x02 | 0x03 | 0x0C => {
            let b = u8::try_from(val.to_int63()?.raw() & 0xFF).unwrap_or(0);
            unsafe { addr.write(b) };
        }
        0x04 | 0x05 => {
            let w = u16::try_from(val.to_int63()?.raw() & 0xFFFF).unwrap_or(0);
            unsafe { addr.cast::<u16>().write_unaligned(w) };
        }
        0x06 => {
            let bp = val.as_block_ptr()?;
            let w =
                i32::try_from(unsafe { bp.add(1).read() }.cast_signed() & 0xFFFF_FFFF).unwrap_or(0);
            unsafe { addr.cast::<i32>().write_unaligned(w) };
        }
        0x07 | 0x09 => {
            let bp = val.as_block_ptr()?;
            let w = unsafe { bp.add(1).read() }.cast_signed();
            unsafe { addr.cast::<i64>().write_unaligned(w) };
        }
        0x08 => {
            let w = val.to_int63()?.raw();
            unsafe { addr.cast::<i64>().write_unaligned(w) };
        }
        0x0A => {
            let (re, im) = unsafe { read_complex_pair(val)? };
            let re_bits = super::numeric_prims::f64_to_f32_bits(re);
            let im_bits = super::numeric_prims::f64_to_f32_bits(im);
            unsafe {
                addr.cast::<u32>().write_unaligned(re_bits);
                addr.add(4).cast::<u32>().write_unaligned(im_bits);
            }
        }
        0x0D => {
            let f = unsafe { val.read_double()? };
            let bits = super::numeric_prims::f64_to_f16_bits(f);
            unsafe { addr.cast::<u16>().write_unaligned(bits) };
        }
        _ => {
            // `0x0B` (`CAML_BA_COMPLEX64`: two IEEE-754 `f64`s).
            let (re, im) = unsafe { read_complex_pair(val)? };
            unsafe {
                addr.cast::<f64>().write_unaligned(re);
                addr.add(8).cast::<f64>().write_unaligned(im);
            }
        }
    }
    Ok(())
}

/// Ensures `dptr` has a heap-allocated [`CamlBaProxy`] so derived views share atomically refcounted backing storage.
///
/// # Arguments
/// * `dptr` - Mutable pointer to the parent [`CamlBaArray`] descriptor.
///
/// # Returns
/// Non-null `*mut CamlBaProxy` with incremented atomic reference count.
///
/// # Safety
/// `dptr` must point to a valid live [`CamlBaArray`].
unsafe fn ensure_ba_proxy(dptr: *mut CamlBaArray) -> *mut CamlBaProxy {
    // SAFETY: `dptr` points to `CamlBaManagedPayload::array`.
    let payload = unsafe { *dptr.cast::<CamlBaManagedPayload>() };
    let cur = payload.array;
    if !cur.proxy.is_null() {
        unsafe {
            (*cur.proxy).refcount.fetch_add(1, Ordering::AcqRel);
        }
        return cur.proxy;
    }
    let alloc_sz = match payload.origin {
        BaBufferOrigin::RustAligned { alloc_bytes } => alloc_bytes,
        BaBufferOrigin::MappedFile { map_len } => map_len,
        BaBufferOrigin::ExternalCMalloc | BaBufferOrigin::Borrowed => 0,
    };
    let proxy = Box::into_raw(Box::new(CamlBaProxy {
        refcount: AtomicUsize::new(2),
        data: cur.data,
        size: u64::try_from(alloc_sz).unwrap_or(0),
        origin: payload.origin,
    }));
    unsafe { (*dptr).proxy = proxy };
    proxy
}

/// Allocates an aliasing `Bigarray` view sharing `parent_dptr`'s buffer at `byte_offset` with `new_dims` and `new_flags`.
///
/// # Arguments
/// * `parent_dptr` - Mutable pointer to the parent [`CamlBaArray`].
/// * `byte_offset` - Validated byte offset from `parent_dptr.data`.
/// * `new_flags` - View kind/layout/management flags.
/// * `new_dims` - View dimension extents.
///
/// # Returns
/// Allocated `Custom_tag` view [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError`] if custom block allocation fails.
///
/// # Safety
/// `parent_dptr` must be valid and `byte_offset` must lie within its backing buffer.
unsafe fn alloc_ba_view(
    parent_dptr: *mut CamlBaArray,
    byte_offset: usize,
    new_flags: CamlValue,
    new_dims: &[CamlValue],
) -> OlangResult<RuntimeValue> {
    let sz = size_of::<CamlBaManagedPayload>();
    let blk = alloc_custom_internal(&raw const BIGARRAY_CUSTOM_OPS, sz, 0)?;
    // SAFETY: Attaching refcounted proxy to `parent_dptr` for both heap-managed and mapped-file buffers.
    let parent_desc = unsafe { *parent_dptr };
    let parent_managed = parent_desc.flags & CAML_BA_MANAGED_MASK;
    let proxy = if parent_managed == CAML_BA_MANAGED || parent_managed == CAML_BA_MAPPED_FILE {
        unsafe { ensure_ba_proxy(parent_dptr) }
    } else {
        ptr::null_mut()
    };
    let view_data = if parent_desc.data.is_null() {
        ptr::null_mut()
    } else {
        // SAFETY: `byte_offset` was bounds-checked by caller.
        unsafe {
            parent_desc
                .data
                .cast::<u8>()
                .add(byte_offset)
                .cast::<c_void>()
        }
    };
    let mut dim_arr = [0_i64; CAML_BA_MAX_NUM_DIMS];
    for (d, &s) in dim_arr.iter_mut().zip(new_dims.iter()) {
        *d = s;
    }
    let ptr = blk.as_block_ptr()?;
    // SAFETY: Writing inline `CamlBaManagedPayload` view descriptor.
    unsafe {
        ptr.add(1)
            .cast::<CamlBaManagedPayload>()
            .write(CamlBaManagedPayload {
                array: CamlBaArray {
                    data: view_data,
                    num_dims: i64::try_from(new_dims.len()).unwrap_or(0),
                    flags: new_flags,
                    proxy,
                    dim: dim_arr,
                },
                origin: BaBufferOrigin::Borrowed,
            });
    }
    Ok(blk)
}

/// Reads `RuntimeValue` parameter `idx` from `params`, defaulting to `UNIT`.
///
/// # Arguments
/// * `params` - Raw signed `i64` primitive parameter slice.
/// * `idx` - Zero-based parameter index.
///
/// # Returns
/// Decoded [`RuntimeValue`].
fn ba_rv_at(params: &[i64], idx: usize) -> RuntimeValue {
    let unit_raw = RuntimeValue::UNIT.raw().cast_signed();
    RuntimeValue::from_raw(params.get(idx).copied().unwrap_or(unit_raw).cast_unsigned())
}

/// Reads an untagged 63-bit integer parameter `idx` from `params`, defaulting to `0`.
///
/// # Arguments
/// * `params` - Raw signed `i64` primitive parameter slice.
/// * `idx` - Zero-based parameter index.
///
/// # Returns
/// Untagged `i64` scalar value.
fn ba_int_at(params: &[i64], idx: usize) -> i64 {
    ba_rv_at(params, idx)
        .to_int63()
        .map_or(0, olang_types::ocaml_abi::OcamlInt63::raw)
}

/// Dispatches `stdlib/bigarray.ml` `caml_ba_*` runtime primitives (`OSEC-2026-22` hardened).
///
/// # Arguments
/// * `prim` - C primitive symbol name.
/// * `params` - Raw `i64` parameter slice.
///
/// # Returns
/// `Some(result_word)` if `prim` is a `caml_ba_*` primitive, else `None`.
pub(crate) fn dispatch_bigarray_stdlib_prim(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_ba_create" => {
            let kind = ba_int_at(params, 0) & CAML_BA_KIND_MASK;
            let lay = ba_int_at(params, 1) & CAML_BA_LAYOUT_MASK;
            // SAFETY: Decoding `dims : int array`.
            let dims = or_raise_invalid_arg(unsafe { decode_int_array(ba_rv_at(params, 2)) });
            let blk = or_raise_invalid_arg(alloc_bigarray_checked(
                kind | lay | CAML_BA_MANAGED,
                ptr::null_mut(),
                &dims,
            ));
            Some(blk.raw().cast_signed())
        }
        "caml_ba_num_dims" => {
            // SAFETY: Reading `CamlBaArray::num_dims`.
            let (_, desc) = or_raise_invalid_arg(unsafe { read_ba_desc(ba_rv_at(params, 0)) });
            Some(
                RuntimeValue::from_i64_wrapping(desc.num_dims)
                    .raw()
                    .cast_signed(),
            )
        }
        "caml_ba_dim" => {
            // SAFETY: Reading `CamlBaArray::dim[axis]`.
            let (_, desc) = or_raise_invalid_arg(unsafe { read_ba_desc(ba_rv_at(params, 0)) });
            let axis = usize::try_from(ba_int_at(params, 1)).unwrap_or(usize::MAX);
            let nd = usize::try_from(desc.num_dims)
                .unwrap_or(0)
                .min(CAML_BA_MAX_NUM_DIMS);
            if axis >= nd {
                super::raise_named_with_rust_str("Invalid_argument", "Bigarray.dim");
            }
            let d = desc.dim.get(axis).copied().unwrap_or(0);
            Some(RuntimeValue::from_i64_wrapping(d).raw().cast_signed())
        }
        "caml_ba_kind" => {
            // SAFETY: Reading `CamlBaArray::flags`.
            let (_, desc) = or_raise_invalid_arg(unsafe { read_ba_desc(ba_rv_at(params, 0)) });
            let k = desc.flags & CAML_BA_KIND_MASK;
            Some(RuntimeValue::from_i64_wrapping(k).raw().cast_signed())
        }
        "caml_ba_layout" => {
            // SAFETY: Reading `CamlBaArray::flags`.
            let (_, desc) = or_raise_invalid_arg(unsafe { read_ba_desc(ba_rv_at(params, 0)) });
            let l = desc.flags & CAML_BA_LAYOUT_MASK;
            Some(RuntimeValue::from_i64_wrapping(l).raw().cast_signed())
        }
        "caml_ba_uint8_size_in_bytes" | "caml_ba_size_in_bytes" => {
            // SAFETY: Computing checked byte size via `caml_ba_byte_size`.
            let (dptr, _) = or_raise_invalid_arg(unsafe { read_ba_desc(ba_rv_at(params, 0)) });
            let sz = unsafe { caml_ba_byte_size(dptr.cast_const()) };
            Some(
                RuntimeValue::from_i64_wrapping(i64::try_from(sz).unwrap_or(0))
                    .raw()
                    .cast_signed(),
            )
        }
        "caml_ba_get_generic"
        | "caml_ba_set_generic"
        | "caml_ba_get_1"
        | "caml_ba_get_2"
        | "caml_ba_get_3"
        | "caml_ba_set_1"
        | "caml_ba_set_2"
        | "caml_ba_set_3" => Some(dispatch_bigarray_access_prim(prim, params)),
        _ => dispatch_bigarray_view_prim(prim, params),
    }
}

/// Dispatches `Bigarray` element `get` and `set` primitives (`generic` and rank `1..=3`).
///
/// # Arguments
/// * `prim` - C primitive symbol name.
/// * `params` - Raw `i64` parameter slice.
///
/// # Returns
/// Raw signed `i64` result word for the element access primitive.
fn dispatch_bigarray_access_prim(prim: &str, params: &[i64]) -> i64 {
    match prim {
        "caml_ba_get_generic" => {
            // SAFETY: Reading Bigarray element at `coords : int array`.
            let (_, desc) = or_raise_invalid_arg(unsafe { read_ba_desc(ba_rv_at(params, 0)) });
            let coords = or_raise_invalid_arg(unsafe { decode_int_array(ba_rv_at(params, 1)) });
            let off = or_raise_invalid_arg(compute_ba_linear_offset(&desc, &coords));
            or_raise_invalid_arg(unsafe { read_ba_scalar(&desc, off) })
        }
        "caml_ba_set_generic" => {
            // SAFETY: Writing Bigarray element at `coords : int array`.
            let (_, desc) = or_raise_invalid_arg(unsafe { read_ba_desc(ba_rv_at(params, 0)) });
            let coords = or_raise_invalid_arg(unsafe { decode_int_array(ba_rv_at(params, 1)) });
            let off = or_raise_invalid_arg(compute_ba_linear_offset(&desc, &coords));
            or_raise_invalid_arg(unsafe { write_ba_scalar(&desc, off, ba_rv_at(params, 2)) });
            RuntimeValue::UNIT.raw().cast_signed()
        }
        "caml_ba_get_1" | "caml_ba_get_2" | "caml_ba_get_3" => {
            let rank = match prim {
                "caml_ba_get_1" => 1,
                "caml_ba_get_2" => 2,
                _ => 3,
            };
            // SAFETY: Reading rank-1/2/3 Bigarray element.
            let (_, desc) = or_raise_invalid_arg(unsafe { read_ba_desc(ba_rv_at(params, 0)) });
            let mut coords = Vec::with_capacity(rank);
            for a in 0..rank {
                coords.push(ba_int_at(params, a.saturating_add(1)));
            }
            let off = or_raise_invalid_arg(compute_ba_linear_offset(&desc, &coords));
            or_raise_invalid_arg(unsafe { read_ba_scalar(&desc, off) })
        }
        _ => {
            let rank = match prim {
                "caml_ba_set_1" => 1,
                "caml_ba_set_2" => 2,
                _ => 3,
            };
            // SAFETY: Writing rank-1/2/3 Bigarray element.
            let (_, desc) = or_raise_invalid_arg(unsafe { read_ba_desc(ba_rv_at(params, 0)) });
            let mut coords = Vec::with_capacity(rank);
            for a in 0..rank {
                coords.push(ba_int_at(params, a.saturating_add(1)));
            }
            let off = or_raise_invalid_arg(compute_ba_linear_offset(&desc, &coords));
            or_raise_invalid_arg(unsafe {
                write_ba_scalar(&desc, off, ba_rv_at(params, rank.saturating_add(1)))
            });
            RuntimeValue::UNIT.raw().cast_signed()
        }
    }
}

/// Dispatches `Bigarray` `sub`/`slice`/`reshape`/`change_layout` view operations.
///
/// # Arguments
/// * `prim` - C primitive symbol name.
/// * `params` - Raw `i64` parameter slice.
///
/// # Returns
/// `Some(result_word)` if `prim` matches a view/bulk primitive, else `None`.
fn dispatch_bigarray_view_prim(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_ba_change_layout" => {
            // SAFETY: Creating reversed-dimension layout view.
            let (dptr, desc) = or_raise_invalid_arg(unsafe { read_ba_desc(ba_rv_at(params, 0)) });
            let new_lay = ba_int_at(params, 1) & CAML_BA_LAYOUT_MASK;
            let nd = usize::try_from(desc.num_dims)
                .unwrap_or(0)
                .min(CAML_BA_MAX_NUM_DIMS);
            let mut new_dims = desc.dim.get(..nd).unwrap_or(&[]).to_vec();
            if (desc.flags & CAML_BA_LAYOUT_MASK) != new_lay {
                new_dims.reverse();
            }
            let new_flags = (desc.flags & !CAML_BA_LAYOUT_MASK) | new_lay;
            let blk = or_raise_invalid_arg(unsafe { alloc_ba_view(dptr, 0, new_flags, &new_dims) });
            Some(blk.raw().cast_signed())
        }
        "caml_ba_sub" => {
            // SAFETY: Creating contiguous sub-array view (`OSEC-2026-22` bounds-checked).
            let (dptr, desc) = or_raise_invalid_arg(unsafe { read_ba_desc(ba_rv_at(params, 0)) });
            let nd = usize::try_from(desc.num_dims)
                .unwrap_or(0)
                .min(CAML_BA_MAX_NUM_DIMS);
            if nd == 0 {
                super::raise_named_with_rust_str("Invalid_argument", "Bigarray.sub");
            }
            let is_f = (desc.flags & CAML_BA_LAYOUT_MASK) != 0;
            let raw_ofs = ba_int_at(params, 1);
            let len = ba_int_at(params, 2);
            let adj_ofs = if is_f {
                raw_ofs.saturating_sub(1)
            } else {
                raw_ofs
            };
            let lead_axis = if is_f { nd.saturating_sub(1) } else { 0 };
            let lead_ext = desc.dim.get(lead_axis).copied().unwrap_or(0);
            if adj_ofs < 0 || len < 0 || adj_ofs.saturating_add(len) > lead_ext {
                super::raise_named_with_rust_str("Invalid_argument", "Bigarray.sub");
            }
            let mut new_dims = desc.dim.get(..nd).unwrap_or(&[]).to_vec();
            let _ = new_dims.get_mut(lead_axis).map(|slot| *slot = len);
            let mut stride_dims = new_dims.clone();
            let _ = stride_dims.get_mut(lead_axis).map(|slot| *slot = adj_ofs);
            let byte_off = or_raise_invalid_arg(checked_bigarray_bytes(desc.flags, &stride_dims));
            let blk = or_raise_invalid_arg(unsafe {
                alloc_ba_view(dptr, byte_off, desc.flags, &new_dims)
            });
            Some(blk.raw().cast_signed())
        }
        _ => dispatch_bigarray_slice_reshape_prim(prim, params),
    }
}

/// Dispatches `Bigarray` `slice` and `reshape` view operations, falling through to `blit`/`fill`.
///
/// # Arguments
/// * `prim` - C primitive symbol name.
/// * `params` - Raw `i64` parameter slice.
///
/// # Returns
/// `Some(result_word)` if `prim` matches `slice`/`reshape`/bulk, else `None`.
fn dispatch_bigarray_slice_reshape_prim(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_ba_slice" => {
            // SAFETY: Slicing leading/trailing axes into lower-rank view.
            let (dptr, desc) = or_raise_invalid_arg(unsafe { read_ba_desc(ba_rv_at(params, 0)) });
            let fixed = or_raise_invalid_arg(unsafe { decode_int_array(ba_rv_at(params, 1)) });
            let nd = usize::try_from(desc.num_dims)
                .unwrap_or(0)
                .min(CAML_BA_MAX_NUM_DIMS);
            if fixed.len() > nd {
                super::raise_named_with_rust_str("Invalid_argument", "Bigarray.slice");
            }
            let is_f = (desc.flags & CAML_BA_LAYOUT_MASK) != 0;
            let mut full_coords = vec![i64::from(is_f); nd];
            let new_dims = if is_f {
                let rem = nd.saturating_sub(fixed.len());
                for (i, &v) in fixed.iter().enumerate() {
                    let _ = full_coords.get_mut(rem.saturating_add(i)).map(|s| *s = v);
                }
                desc.dim.get(..rem).unwrap_or(&[]).to_vec()
            } else {
                for (i, &v) in fixed.iter().enumerate() {
                    let _ = full_coords.get_mut(i).map(|s| *s = v);
                }
                desc.dim.get(fixed.len()..nd).unwrap_or(&[]).to_vec()
            };
            let elem_off = if nd == 0 || desc.dim.get(..nd).unwrap_or(&[]).contains(&0) {
                0
            } else {
                or_raise_invalid_arg(compute_ba_linear_offset(&desc, &full_coords))
            };
            let width = or_raise_invalid_arg(element_byte_width(desc.flags & CAML_BA_KIND_MASK));
            let blk = or_raise_invalid_arg(unsafe {
                alloc_ba_view(dptr, elem_off.saturating_mul(width), desc.flags, &new_dims)
            });
            Some(blk.raw().cast_signed())
        }
        "caml_ba_reshape" => {
            // SAFETY: Reshaping with total-element equality check (`OSEC-2026-22`).
            let (dptr, desc) = or_raise_invalid_arg(unsafe { read_ba_desc(ba_rv_at(params, 0)) });
            let new_dims = or_raise_invalid_arg(unsafe { decode_int_array(ba_rv_at(params, 1)) });
            let old_sz =
                usize::try_from(unsafe { caml_ba_byte_size(dptr.cast_const()) }).unwrap_or(0);
            let new_sz = or_raise_invalid_arg(checked_bigarray_bytes(desc.flags, &new_dims));
            if old_sz != new_sz {
                super::raise_named_with_rust_str("Invalid_argument", "Bigarray.reshape");
            }
            let blk =
                or_raise_invalid_arg(unsafe { alloc_ba_view(dptr, 0, desc.flags, &new_dims) });
            Some(blk.raw().cast_signed())
        }
        _ => dispatch_bigarray_bulk_prim(prim, params),
    }
}

/// Dispatches `Bigarray` `blit` and `fill` bulk operations.
///
/// # Arguments
/// * `prim` - C primitive symbol name.
/// * `params` - Raw `i64` parameter slice.
///
/// # Returns
/// `Some(UNIT)` if `prim` is `"caml_ba_blit"` or `"caml_ba_fill"`, else `None`.
fn dispatch_bigarray_bulk_prim(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_ba_blit" => {
            // SAFETY: Copying matching-shape Bigarray byte payloads.
            let (sp, sdesc) = or_raise_invalid_arg(unsafe { read_ba_desc(ba_rv_at(params, 0)) });
            let (dp, ddesc) = or_raise_invalid_arg(unsafe { read_ba_desc(ba_rv_at(params, 1)) });
            let s_sz = usize::try_from(unsafe { caml_ba_byte_size(sp.cast_const()) }).unwrap_or(0);
            let d_sz = usize::try_from(unsafe { caml_ba_byte_size(dp.cast_const()) }).unwrap_or(0);
            if s_sz != d_sz || sdesc.num_dims != ddesc.num_dims {
                super::raise_named_with_rust_str("Invalid_argument", "Bigarray.blit");
            }
            if s_sz > 0 && !sdesc.data.is_null() && !ddesc.data.is_null() {
                unsafe { ptr::copy(sdesc.data.cast::<u8>(), ddesc.data.cast::<u8>(), s_sz) };
            }
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_ba_fill" => {
            // SAFETY: Filling every element of `desc` with scalar `ba_rv_at(params, 1)`.
            let (dptr, desc) = or_raise_invalid_arg(unsafe { read_ba_desc(ba_rv_at(params, 0)) });
            let total_bytes =
                usize::try_from(unsafe { caml_ba_byte_size(dptr.cast_const()) }).unwrap_or(0);
            let width = or_raise_invalid_arg(element_byte_width(desc.flags & CAML_BA_KIND_MASK));
            let count = total_bytes.checked_div(width.max(1)).unwrap_or(0);
            let fill_v = ba_rv_at(params, 1);
            for i in 0..count {
                or_raise_invalid_arg(unsafe { write_ba_scalar(&desc, i, fill_v) });
            }
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        _ => None,
    }
}
