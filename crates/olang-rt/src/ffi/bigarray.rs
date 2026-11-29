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

/// Decodes an OCaml `int array` into a `Vec<isize>`.
///
/// # Arguments
/// * `arr` - OCaml `int array` [`RuntimeValue`].
///
/// # Returns
/// Decoded dimension/coordinate vector.
///
/// # Errors
/// Returns [`OlangError`] if `arr` is malformed or an element overflows `isize`.
///
/// # Safety
/// If non-immediate, `arr` must be a live OCaml array block.
unsafe fn decode_int_array(arr: RuntimeValue) -> OlangResult<Vec<isize>> {
    if arr.is_immediate() {
        return Ok(Vec::new());
    }
    // SAFETY: Reading `wosize` and tagged `int` elements of `arr`.
    let hdr = unsafe { arr.read_header()? };
    let n = usize::try_from(hdr.wosize_words).unwrap_or(0);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let elem = unsafe { arr.read_field(i)? };
        let v = elem.to_int63()?.raw();
        let isz = isize::try_from(v).map_err(|_| OlangError::RuntimeFault {
            subsystem: "bigarray",
            reason: format!("dimension {v} out of isize range"),
        })?;
        out.push(isz);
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
fn compute_ba_linear_offset(desc: &CamlBaArray, coords: &[isize]) -> OlangResult<usize> {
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
    let base_idx: isize = isize::from(is_fortran);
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
            let v = f64::from(unsafe { addr.cast::<f32>().read_unaligned() });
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
        0x05 | 0x0D => RuntimeValue::from_i64_wrapping(i64::from(unsafe {
            addr.cast::<u16>().read_unaligned()
        })),
        0x06 => {
            let v = unsafe { addr.cast::<i32>().read_unaligned() };
            super::with_global_inner(|inner| {
                crate::marshal::alloc_boxed_int32(&mut inner.major_heap, v)
            })?
        }
        0x07 => {
            let v = unsafe { addr.cast::<i64>().read_unaligned() };
            super::with_global_inner(|inner| {
                crate::marshal::alloc_boxed_int64(&mut inner.major_heap, v)
            })?
        }
        0x08 => RuntimeValue::from_i64_wrapping(unsafe { addr.cast::<i64>().read_unaligned() }),
        0x09 => {
            let v = unsafe { addr.cast::<i64>().read_unaligned() };
            super::with_global_inner(|inner| {
                crate::marshal::alloc_boxed_nativeint(&mut inner.major_heap, v)
            })?
        }
        _ => RuntimeValue::UNIT,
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
            let f32_v = format!("{f:.9e}").parse::<f32>().unwrap_or(0.0);
            unsafe { addr.cast::<f32>().write_unaligned(f32_v) };
        }
        0x01 => {
            let f = unsafe { val.read_double()? };
            unsafe { addr.cast::<f64>().write_unaligned(f) };
        }
        0x02 | 0x03 | 0x0C => {
            let b = u8::try_from(val.to_int63()?.raw() & 0xFF).unwrap_or(0);
            unsafe { addr.write(b) };
        }
        0x04 | 0x05 | 0x0D => {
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
        _ => {}
    }
    Ok(())
}

/// Ensures `dptr` has a heap-allocated [`CamlBaProxy`] so derived views share refcounted backing storage.
///
/// # Arguments
/// * `dptr` - Mutable pointer to the parent [`CamlBaArray`] descriptor.
///
/// # Returns
/// Non-null `*mut CamlBaProxy` with incremented reference count.
///
/// # Safety
/// `dptr` must point to a valid live [`CamlBaArray`].
unsafe fn ensure_ba_proxy(dptr: *mut CamlBaArray) -> *mut CamlBaProxy {
    // SAFETY: `dptr` points to inline `CamlBaArray`.
    let cur = unsafe { *dptr };
    if !cur.proxy.is_null() {
        unsafe { (*cur.proxy).refcount = (*cur.proxy).refcount.saturating_add(1) };
        return cur.proxy;
    }
    let nd = usize::try_from(cur.num_dims)
        .unwrap_or(0)
        .min(CAML_BA_MAX_NUM_DIMS);
    let sz = checked_bigarray_bytes(cur.flags, cur.dim.get(..nd).unwrap_or(&[])).unwrap_or(0);
    let proxy = Box::into_raw(Box::new(CamlBaProxy {
        refcount: 2,
        data: cur.data,
        size: sz,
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
    new_flags: isize,
    new_dims: &[isize],
) -> OlangResult<RuntimeValue> {
    let blk = alloc_custom_internal(&raw const BIGARRAY_CUSTOM_OPS, size_of::<CamlBaArray>(), 0)?;
    // SAFETY: Attaching refcounted proxy to `parent_dptr`.
    let parent_desc = unsafe { *parent_dptr };
    let proxy = if (parent_desc.flags & CAML_BA_MANAGED_MASK) == CAML_BA_MANAGED {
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
    let mut dim_arr = [0_isize; CAML_BA_MAX_NUM_DIMS];
    for (d, &s) in dim_arr.iter_mut().zip(new_dims.iter()) {
        *d = s;
    }
    let ptr = blk.as_block_ptr()?;
    // SAFETY: Writing inline `CamlBaArray` view descriptor.
    unsafe {
        ptr.add(1).cast::<CamlBaArray>().write(CamlBaArray {
            data: view_data,
            num_dims: isize::try_from(new_dims.len()).unwrap_or(0),
            flags: new_flags,
            proxy,
            dim: dim_arr,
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
            let kind = isize::try_from(ba_int_at(params, 0)).unwrap_or(0) & CAML_BA_KIND_MASK;
            let lay = isize::try_from(ba_int_at(params, 1)).unwrap_or(0) & CAML_BA_LAYOUT_MASK;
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
                RuntimeValue::from_i64_wrapping(i64::try_from(desc.num_dims).unwrap_or(0))
                    .raw()
                    .cast_signed(),
            )
        }
        "caml_ba_dim" => {
            // SAFETY: Reading `CamlBaArray::dim[axis]`.
            let (_, desc) = or_raise_invalid_arg(unsafe { read_ba_desc(ba_rv_at(params, 0)) });
            let axis = usize::try_from(ba_int_at(params, 1)).unwrap_or(usize::MAX);
            let nd = usize::try_from(desc.num_dims).unwrap_or(0);
            if axis >= nd || axis >= CAML_BA_MAX_NUM_DIMS {
                super::raise_named_with_rust_str("Invalid_argument", "Bigarray.dim");
            }
            let d = i64::try_from(desc.dim.get(axis).copied().unwrap_or(0)).unwrap_or(0);
            Some(RuntimeValue::from_i64_wrapping(d).raw().cast_signed())
        }
        "caml_ba_kind" => {
            // SAFETY: Reading `CamlBaArray::flags`.
            let (_, desc) = or_raise_invalid_arg(unsafe { read_ba_desc(ba_rv_at(params, 0)) });
            let k = i64::try_from(desc.flags & CAML_BA_KIND_MASK).unwrap_or(0);
            Some(RuntimeValue::from_i64_wrapping(k).raw().cast_signed())
        }
        "caml_ba_layout" => {
            // SAFETY: Reading `CamlBaArray::flags`.
            let (_, desc) = or_raise_invalid_arg(unsafe { read_ba_desc(ba_rv_at(params, 0)) });
            let l = i64::try_from(desc.flags & CAML_BA_LAYOUT_MASK).unwrap_or(0);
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
        "caml_ba_get_generic" => {
            // SAFETY: Reading Bigarray element at `coords : int array`.
            let (_, desc) = or_raise_invalid_arg(unsafe { read_ba_desc(ba_rv_at(params, 0)) });
            let coords = or_raise_invalid_arg(unsafe { decode_int_array(ba_rv_at(params, 1)) });
            let off = or_raise_invalid_arg(compute_ba_linear_offset(&desc, &coords));
            Some(or_raise_invalid_arg(unsafe { read_ba_scalar(&desc, off) }))
        }
        "caml_ba_set_generic" => {
            // SAFETY: Writing Bigarray element at `coords : int array`.
            let (_, desc) = or_raise_invalid_arg(unsafe { read_ba_desc(ba_rv_at(params, 0)) });
            let coords = or_raise_invalid_arg(unsafe { decode_int_array(ba_rv_at(params, 1)) });
            let off = or_raise_invalid_arg(compute_ba_linear_offset(&desc, &coords));
            or_raise_invalid_arg(unsafe { write_ba_scalar(&desc, off, ba_rv_at(params, 2)) });
            Some(RuntimeValue::UNIT.raw().cast_signed())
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
                coords.push(isize::try_from(ba_int_at(params, a.saturating_add(1))).unwrap_or(-1));
            }
            let off = or_raise_invalid_arg(compute_ba_linear_offset(&desc, &coords));
            Some(or_raise_invalid_arg(unsafe { read_ba_scalar(&desc, off) }))
        }
        "caml_ba_set_1" | "caml_ba_set_2" | "caml_ba_set_3" => {
            let rank = match prim {
                "caml_ba_set_1" => 1,
                "caml_ba_set_2" => 2,
                _ => 3,
            };
            // SAFETY: Writing rank-1/2/3 Bigarray element.
            let (_, desc) = or_raise_invalid_arg(unsafe { read_ba_desc(ba_rv_at(params, 0)) });
            let mut coords = Vec::with_capacity(rank);
            for a in 0..rank {
                coords.push(isize::try_from(ba_int_at(params, a.saturating_add(1))).unwrap_or(-1));
            }
            let off = or_raise_invalid_arg(compute_ba_linear_offset(&desc, &coords));
            or_raise_invalid_arg(unsafe {
                write_ba_scalar(&desc, off, ba_rv_at(params, rank.saturating_add(1)))
            });
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        _ => dispatch_bigarray_view_prim(prim, params),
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
            let new_lay = isize::try_from(ba_int_at(params, 1)).unwrap_or(0) & CAML_BA_LAYOUT_MASK;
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
            let raw_ofs = isize::try_from(ba_int_at(params, 1)).unwrap_or(-1);
            let len = isize::try_from(ba_int_at(params, 2)).unwrap_or(-1);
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
            let mut full_coords = vec![isize::from(is_f); nd];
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
            let old_sz = unsafe { caml_ba_byte_size(dptr.cast_const()) };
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
            let s_sz = unsafe { caml_ba_byte_size(sp.cast_const()) };
            let d_sz = unsafe { caml_ba_byte_size(dp.cast_const()) };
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
            let total_bytes = unsafe { caml_ba_byte_size(dptr.cast_const()) };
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
