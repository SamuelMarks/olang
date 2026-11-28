// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Clean-room `<caml/bigarray.h>` `Bigarray` C ABI (`OSEC-2026-22` checked byte sizing).
//!
//! Implements `CamlBaArray`, `CamlBaProxy`, `BIGARRAY_CUSTOM_OPS`, `caml_ba_byte_size`,
//! `caml_ba_alloc`, and `caml_ba_alloc_dims_slice`.

use std::ffi::c_void;
use std::ptr;

use olang_error::{OlangError, OlangResult};

use crate::compare::CustomOperations;
use crate::value::RuntimeValue;

use super::{alloc_custom_internal, or_raise_invalid_arg};

/// Maximum dimensions supported by `<caml/bigarray.h>` (`16`).
pub const CAML_BA_MAX_NUM_DIMS: usize = 16;

/// Bitmask isolating `caml_ba_kind` (`0xFF`).
pub const CAML_BA_KIND_MASK: isize = 0xFF;
/// Bitmask isolating `caml_ba_layout` (`0x100`).
pub const CAML_BA_LAYOUT_MASK: isize = 0x100;
/// Bitmask isolating `caml_ba_managed` (`0x600`).
pub const CAML_BA_MANAGED_MASK: isize = 0x600;
/// Externally owned C buffer flag (`0x000`).
pub const CAML_BA_EXTERNAL: isize = 0x000;
/// Runtime-managed heap buffer flag (`0x200`).
pub const CAML_BA_MANAGED: isize = 0x200;
/// `mmap`-backed buffer flag (`0x400`).
pub const CAML_BA_MAPPED_FILE: isize = 0x400;

/// Reference-counted sharing proxy matching `struct caml_ba_proxy` in `<caml/bigarray.h>`.
#[repr(C)]
#[derive(Debug)]
pub struct CamlBaProxy {
    /// Reference count across aliasing views.
    pub refcount: isize,
    /// Backing allocation pointer.
    pub data: *mut c_void,
    /// Backing allocation byte size.
    pub size: usize,
}

/// Inline `Custom_tag` payload matching `struct caml_ba_array` in `<caml/bigarray.h>`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CamlBaArray {
    /// Element 0 data pointer (`NULL` when total element count is `0` and unmanaged).
    pub data: *mut c_void,
    /// Number of dimensions (`0..=CAML_BA_MAX_NUM_DIMS`).
    pub num_dims: isize,
    /// Bitwise OR of kind, layout, and ownership flags.
    pub flags: isize,
    /// Optional sharing proxy pointer (`NULL` when unshared).
    pub proxy: *mut CamlBaProxy,
    /// Extent of each dimension (`dim[0..num_dims]`).
    pub dim: [isize; CAML_BA_MAX_NUM_DIMS],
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
pub fn element_byte_width(kind: isize) -> OlangResult<usize> {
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
pub fn checked_bigarray_bytes(flags: isize, dims: &[isize]) -> OlangResult<usize> {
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

/// Custom finalizer releasing `CAML_BA_MANAGED` buffers (`libc::free`) on GC sweep.
///
/// # Arguments
/// * `v` - Raw OCaml `value` of finalized `Bigarray` custom block.
///
/// # Safety
/// Caller must pass a live `Custom_tag` `Bigarray` block whose managed buffer is uniquely owned
/// (or shared via `CamlBaProxy` refcount).
unsafe extern "C" fn bigarray_finalize(v: isize) {
    let base = ptr::with_exposed_provenance_mut::<u64>(usize::from_ne_bytes(v.to_ne_bytes()));
    // SAFETY: `Data_custom_val(v)` starts at `&Field(v, 1)`.
    let desc_ptr = unsafe { base.add(1).cast::<CamlBaArray>() };
    // SAFETY: `desc_ptr` is valid inside `v`.
    let desc = unsafe { *desc_ptr };
    if (desc.flags & CAML_BA_MANAGED_MASK) != CAML_BA_MANAGED {
        return;
    }
    if desc.proxy.is_null() {
        if !desc.data.is_null() {
            // SAFETY: `desc.data` was allocated by `libc::calloc` in `alloc_bigarray_checked`.
            unsafe { libc::free(desc.data) };
            // SAFETY: Nulling `data` makes finalization idempotent.
            unsafe { (*desc_ptr).data = ptr::null_mut() };
        }
    } else {
        // SAFETY: `desc.proxy` was allocated via `Box::into_raw`.
        let next_rc = unsafe { (*desc.proxy).refcount.saturating_sub(1) };
        // SAFETY: Updating `refcount` on live `proxy`.
        unsafe { (*desc.proxy).refcount = next_rc };
        if next_rc == 0 {
            // SAFETY: Reclaiming proxy + backing `calloc` buffer on last reference drop.
            let proxy_box = unsafe { Box::from_raw(desc.proxy) };
            if !proxy_box.data.is_null() {
                // SAFETY: `proxy_box.data` was allocated via `libc::calloc`.
                unsafe { libc::free(proxy_box.data) };
            }
            // SAFETY: Nulling `proxy` makes finalization idempotent.
            unsafe { (*desc_ptr).proxy = ptr::null_mut() };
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
/// * `data` - Caller-supplied buffer pointer, or `null_mut()` to allocate zeroed `CAML_BA_MANAGED` memory.
/// * `dims` - Dimension extents (`len <= CAML_BA_MAX_NUM_DIMS`).
///
/// # Returns
/// Allocated `Bigarray` [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on dimension/overflow errors or allocation failure.
pub fn alloc_bigarray_checked(
    flags: isize,
    data: *mut c_void,
    dims: &[isize],
) -> OlangResult<RuntimeValue> {
    let byte_size = checked_bigarray_bytes(flags, dims)?;
    let blk = alloc_custom_internal(
        &raw const BIGARRAY_CUSTOM_OPS,
        size_of::<CamlBaArray>(),
        byte_size,
    )?;
    let (actual_data, final_flags) = if data.is_null() {
        let alloc_len = byte_size.max(1);
        // SAFETY: `alloc_len >= 1`; `calloc` returns zero-initialized heap memory or NULL.
        let buf = unsafe { libc::calloc(alloc_len, 1) };
        if buf.is_null() {
            return Err(OlangError::RuntimeFault {
                subsystem: "bigarray",
                reason: format!("calloc failed for {byte_size}-byte Bigarray"),
            });
        }
        (buf, (flags & !CAML_BA_MANAGED_MASK) | CAML_BA_MANAGED)
    } else {
        (data, flags)
    };

    let mut dim_arr = [0_isize; CAML_BA_MAX_NUM_DIMS];
    for (dst, &src) in dim_arr.iter_mut().zip(dims.iter()) {
        *dst = src;
    }
    let ndims_isize = isize::try_from(dims.len()).unwrap_or(0);
    let ptr = blk.as_block_ptr()?;
    // SAFETY: `blk` was allocated with `size_of::<CamlBaArray>()` inline payload bytes at `Field(blk, 1)`.
    unsafe {
        ptr.add(1).cast::<CamlBaArray>().write(CamlBaArray {
            data: actual_data,
            num_dims: ndims_isize,
            flags: final_flags,
            proxy: ptr::null_mut(),
            dim: dim_arr,
        });
    }
    Ok(blk)
}

/// Convenience Rust helper matching `caml_ba_alloc_dims` over an `isize` dimension slice.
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
    flags: isize,
    data: *mut c_void,
    dims: &[isize],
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
pub unsafe extern "C" fn caml_ba_byte_size(b: *const CamlBaArray) -> usize {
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
    or_raise_invalid_arg(res)
}

/// Allocates a `Bigarray` descriptor (`<caml/bigarray.h>` `caml_ba_alloc`, `OSEC-2026-22`).
///
/// # Arguments
/// * `flags` - Bitwise OR of `caml_ba_kind`, `caml_ba_layout`, and `caml_ba_managed`.
/// * `num_dims` - Dimension count (`0..=CAML_BA_MAX_NUM_DIMS`).
/// * `data` - Existing C buffer, or `NULL` to allocate zeroed `CAML_BA_MANAGED` storage.
/// * `dim` - Pointer to `num_dims` `intnat` dimension extents (may be `NULL` when `num_dims == 0`).
///
/// # Returns
/// Newly allocated `Bigarray` OCaml `value`.
///
/// # Safety
/// Caller must ensure `dim` points to at least `num_dims` readable `isize` elements when `num_dims > 0`,
/// and that `data` (if non-null) outlives externally managed views.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_ba_alloc(
    flags: i32,
    num_dims: i32,
    data: *mut c_void,
    dim: *const isize,
) -> isize {
    let res = match usize::try_from(num_dims) {
        Err(_) => Err(OlangError::RuntimeFault {
            subsystem: "bigarray",
            reason: format!("negative Bigarray num_dims {num_dims} (OSEC-2026-22)"),
        }),
        Ok(0) => alloc_bigarray_checked(isize::try_from(flags).unwrap_or(0), data, &[]),
        Ok(n) if n > CAML_BA_MAX_NUM_DIMS || dim.is_null() => Err(OlangError::RuntimeFault {
            subsystem: "bigarray",
            reason: format!("invalid Bigarray num_dims={n} or null dim pointer (OSEC-2026-22)"),
        }),
        Ok(n) => {
            // SAFETY: `n` is in `1..=CAML_BA_MAX_NUM_DIMS` and `dim` was checked non-null.
            let slice = unsafe { core::slice::from_raw_parts(dim, n) };
            alloc_bigarray_checked(isize::try_from(flags).unwrap_or(0), data, slice)
        }
    };
    let blk = or_raise_invalid_arg(res);
    isize::from_ne_bytes(blk.raw().to_ne_bytes())
}
