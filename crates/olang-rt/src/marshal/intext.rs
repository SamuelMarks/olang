// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Clean-room `<caml/intext.h>` custom serialization cursor, `Oo.id` minting, and code table.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{CStr, c_char, c_void};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{OnceLock, RwLock};

use olang_error::{OlangError, OlangResult};

use crate::compare::CustomOperations;
use crate::value::RuntimeValue;

/// Monotonic process-wide object identifier counter for `CamlinternalOO` and `Marshal` (`Object_tag = 248`).
static NEXT_OO_ID: AtomicI64 = AtomicI64::new(1_000_000);

/// Mints a fresh monotonically increasing OCaml object identifier (`Oo.id`).
///
/// # Returns
/// Fresh positive 63-bit integer `oid`.
#[must_use]
pub fn fresh_oo_id() -> i64 {
    NEXT_OO_ID.fetch_add(1, Ordering::Relaxed)
}

/// Exported OCaml runtime primitive returning a fresh tagged `Oo.id` (`caml_fresh_oo_id`).
///
/// # Arguments
/// * `unit` - Ignored `Val_unit` parameter.
///
/// # Returns
/// Tagged OCaml `int` encoding a fresh monotonic object identifier.
#[unsafe(no_mangle)]
pub extern "C" fn caml_fresh_oo_id(unit: i64) -> i64 {
    let _ = unit;
    RuntimeValue::from_i64_wrapping(fresh_oo_id())
        .raw()
        .cast_signed()
}

/// Assigns a fresh `Oo.id` into `Field(obj, 1)` of an `Object_tag` (`248`) block (`caml_set_oo_id`).
///
/// # Arguments
/// * `obj` - Raw OCaml `Object_tag` `value` (`wosize >= 2`).
///
/// # Returns
/// `obj` unchanged after refreshing `Field(obj, 1)`.
///
/// # Safety
/// Caller must pass a valid live mutable `Object_tag` block with `wosize >= 2` (or an immediate, which is returned unchanged).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_set_oo_id(obj: i64) -> i64 {
    let rv = RuntimeValue::from_raw(obj.cast_unsigned());
    // SAFETY: Caller guarantees `rv` is either immediate or a live `Object_tag` block.
    if unsafe { rv.read_header() }.is_ok_and(|hdr| hdr.wosize_words >= 2) {
        let _ = rv.as_block_ptr().ok().map(|ptr| {
            let fresh = RuntimeValue::from_i64_wrapping(fresh_oo_id()).raw();
            // SAFETY: Verified `hdr.wosize_words >= 2`.
            unsafe { ptr.add(1).write(fresh) };
        });
    }
    obj
}

/// Synchronized registry mapping custom operations `identifier` byte strings to `*const CustomOperations` addresses.
///
/// # Returns
/// Reference to the global custom-operations read-write lock map.
fn custom_ops_registry() -> &'static RwLock<BTreeMap<Vec<u8>, usize>> {
    static REG: OnceLock<RwLock<BTreeMap<Vec<u8>, usize>>> = OnceLock::new();
    REG.get_or_init(|| RwLock::new(BTreeMap::new()))
}

/// Registers a [`CustomOperations`] vtable by its NUL-terminated `identifier` for `Marshal` deserialization.
///
/// # Arguments
/// * `ops` - Static `*const CustomOperations` table (`NULL` or null `identifier` is ignored).
///
/// # Safety
/// When `ops` and `(*ops).identifier` are non-null, `ops` must remain valid for static duration
/// and `(*ops).identifier` must point to a NUL-terminated C string.
pub unsafe fn register_custom_operations_table(ops: *const CustomOperations) {
    if ops.is_null() {
        return;
    }
    // SAFETY: `ops` was checked non-null.
    let id_ptr = unsafe { (*ops).identifier };
    if id_ptr.is_null() {
        return;
    }
    // SAFETY: Caller guarantees `id_ptr` is a valid NUL-terminated C string.
    let id = unsafe { CStr::from_ptr(id_ptr).to_bytes() }.to_vec();
    let mut guard = custom_ops_registry()
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.insert(id, ops.expose_provenance());
}

/// Looks up a previously registered [`CustomOperations`] vtable by `identifier` bytes.
///
/// # Arguments
/// * `id` - Raw custom identifier bytes (without trailing NUL).
///
/// # Returns
/// `Some(ops_ptr)` if registered, or `None`.
#[must_use]
pub fn lookup_custom_operations_by_id(id: &[u8]) -> Option<*const CustomOperations> {
    let guard = custom_ops_registry()
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard
        .get(id)
        .copied()
        .map(std::ptr::with_exposed_provenance::<CustomOperations>)
}

/// Unregisters a custom operations identifier from the `Marshal` deserialization table.
///
/// # Arguments
/// * `id` - Raw custom identifier bytes to remove.
///
/// # Returns
/// `true` if `id` was present and removed.
pub fn unregister_custom_operations_by_id(id: &[u8]) -> bool {
    let mut guard = custom_ops_registry()
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.remove(id).is_some()
}

/// Code-pointer validation table for `Marshal.Closures` deserialization (`OSEC-2026-23`).
#[derive(Default)]
struct CodePointerRegistry {
    /// Registered exact closure function entry addresses.
    exact_addrs: BTreeSet<u64>,
    /// Registered half-open `[start, end)` executable code ranges.
    ranges: Vec<(u64, u64)>,
}

/// Returns the process-wide `Marshal.Closures` [`CodePointerRegistry`].
///
/// # Returns
/// Reference to the global code-pointer read-write lock registry.
fn code_pointer_registry() -> &'static RwLock<CodePointerRegistry> {
    static REG: OnceLock<RwLock<CodePointerRegistry>> = OnceLock::new();
    REG.get_or_init(|| RwLock::new(CodePointerRegistry::default()))
}

/// Registers an exact compiled closure entry address as valid for `Marshal.Closures` deserialization.
///
/// # Arguments
/// * `addr` - Non-zero 64-bit function entry address (`0` is ignored).
pub fn register_code_pointer(addr: u64) {
    if addr == 0 {
        return;
    }
    let mut guard = code_pointer_registry()
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _ = guard.exact_addrs.insert(addr);
}

/// Unregisters an exact closure entry address from the `Marshal.Closures` code table.
///
/// # Arguments
/// * `addr` - 64-bit function entry address to remove.
///
/// # Returns
/// `true` if `addr` was registered and removed.
pub fn unregister_code_pointer(addr: u64) -> bool {
    let mut guard = code_pointer_registry()
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.exact_addrs.remove(&addr)
}

/// Registers a half-open `[start_addr, end_addr)` executable text segment range for `Marshal.Closures`.
///
/// # Arguments
/// * `start_addr` - Non-zero inclusive start address.
/// * `end_addr` - Exclusive end address (`> start_addr`).
pub fn register_code_range(start_addr: u64, end_addr: u64) {
    if start_addr == 0 || start_addr >= end_addr {
        return;
    }
    let mut guard = code_pointer_registry()
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.ranges.push((start_addr, end_addr));
}

/// Clears all registered `[start, end)` code ranges while preserving exact registered pointers.
pub fn clear_code_ranges() {
    let mut guard = code_pointer_registry()
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.ranges.clear();
}

/// Checks whether `addr` is a registered valid closure code entry in the `Marshal` code table.
///
/// # Arguments
/// * `addr` - Candidate 64-bit closure entry address from a `Marshal` wire frame.
///
/// # Returns
/// `true` iff `addr != 0` and `addr` matches a registered code pointer or code range.
#[must_use]
pub fn is_registered_code_pointer(addr: u64) -> bool {
    if addr == 0 {
        return false;
    }
    let guard = code_pointer_registry()
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.exact_addrs.contains(&addr)
        || guard.ranges.iter().any(|&(lo, hi)| addr >= lo && addr < hi)
}

/// Thread-local active reader state during `CustomOperations::deserialize`.
struct CustomDeserCursor {
    /// Wire byte slice for the active custom block.
    data: Vec<u8>,
    /// Current read offset inside `data`.
    pos: usize,
    /// First error recorded by [`caml_deserialize_error`] or truncated reads.
    error: Option<String>,
    /// Whether a `CustomOperations::deserialize` callback is currently executing on this thread.
    active: bool,
}

thread_local! {
    /// Thread-local byte accumulator populated by `caml_serialize_*` during `CustomOperations::serialize`.
    static TLS_CUSTOM_SER: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    /// Thread-local bounded byte reader consumed by `caml_deserialize_*` during `CustomOperations::deserialize`.
    static TLS_CUSTOM_DESER: RefCell<CustomDeserCursor> = const {
        RefCell::new(CustomDeserCursor {
            data: Vec::new(),
            pos: 0,
            error: None,
            active: false,
        })
    };
}

/// Runs `ser_fn(raw_val, &mut bsize_32, &mut bsize_64)` against the thread-local `<caml/intext.h>` buffer.
///
/// # Arguments
/// * `ser_fn` - C `CustomOperations::serialize` callback.
/// * `raw_val` - Raw OCaml `Custom_tag` `value`.
///
/// # Returns
/// Tuple `(serialized_bytes, bsize_32, bsize_64)`.
///
/// # Safety
/// Caller must ensure `raw_val` is a valid live `Custom_tag` block matching `ser_fn`.
pub(super) unsafe fn run_custom_serialize_hook(
    ser_fn: unsafe extern "C" fn(i64, *mut u64, *mut u64),
    raw_val: i64,
) -> (Vec<u8>, u64, u64) {
    TLS_CUSTOM_SER.with(|cell| cell.borrow_mut().clear());
    let mut bsize_32: u64 = 0;
    let mut bsize_64: u64 = 0;
    // SAFETY: Invoking registered `CustomOperations::serialize` hook on `raw_val`.
    unsafe { ser_fn(raw_val, &raw mut bsize_32, &raw mut bsize_64) };
    let bytes = TLS_CUSTOM_SER.with(|cell| core::mem::take(&mut *cell.borrow_mut()));
    (bytes, bsize_32, bsize_64)
}

/// Runs `deser_fn(dst_ptr)` against `payload` installed in the thread-local `<caml/intext.h>` cursor.
///
/// # Arguments
/// * `deser_fn` - C `CustomOperations::deserialize` callback.
/// * `payload` - Bounds-checked wire byte slice for this custom block.
/// * `dst_ptr` - Destination `Data_custom_val(blk)` payload pointer.
///
/// # Returns
/// In-memory byte size returned by `deser_fn`.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `caml_deserialize_error` was called, a read truncated,
/// or `deser_fn` did not consume all `payload.len()` wire bytes.
///
/// # Safety
/// Caller must ensure `dst_ptr` has sufficient capacity for the custom block's `bsize_64` bytes.
pub(super) unsafe fn run_custom_deserialize_hook(
    deser_fn: unsafe extern "C" fn(*mut c_void) -> u64,
    payload: &[u8],
    dst_ptr: *mut c_void,
) -> OlangResult<u64> {
    TLS_CUSTOM_DESER.with(|cell| {
        let mut cur = cell.borrow_mut();
        cur.data.clear();
        cur.data.extend_from_slice(payload);
        cur.pos = 0;
        cur.error = None;
        cur.active = true;
    });
    // SAFETY: Caller pre-allocated `dst_ptr` with `bsize_64` writable payload bytes.
    let reported_size = unsafe { deser_fn(dst_ptr) };
    let (final_pos, err_opt) = TLS_CUSTOM_DESER.with(|cell| {
        let mut cur = cell.borrow_mut();
        let pos = cur.pos;
        let err = cur.error.take();
        cur.data.clear();
        cur.pos = 0;
        cur.active = false;
        (pos, err)
    });
    if let Some(reason) = err_opt {
        return Err(OlangError::RuntimeFault {
            subsystem: "marshal",
            reason,
        });
    }
    if final_pos != payload.len() {
        return Err(OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: format!(
                "custom deserialize consumed {final_pos} of {} wire bytes (OSEC-2026-23)",
                payload.len()
            ),
        });
    }
    Ok(reported_size)
}

/// Appends `bytes` to the active thread-local custom serialization stream.
///
/// # Arguments
/// * `bytes` - Big-endian wire bytes to append.
fn ser_push_bytes(bytes: &[u8]) {
    TLS_CUSTOM_SER.with(|cell| cell.borrow_mut().extend_from_slice(bytes));
}

/// Reads `K` bytes from the active thread-local custom deserialization cursor (recording an error on EOF).
///
/// # Returns
/// Big-endian `[u8; K]` array (zero-filled if truncated).
fn deser_take_array<const K: usize>() -> [u8; K] {
    let mut out = [0_u8; K];
    TLS_CUSTOM_DESER.with(|cell| {
        let mut cur = cell.borrow_mut();
        let end = cur.pos.saturating_add(K);
        if let Some(slice) = cur.data.get(cur.pos..end) {
            out.copy_from_slice(slice);
            cur.pos = end;
        } else if cur.error.is_none() {
            cur.error = Some(String::from(
                "unexpected EOF in custom deserialize stream (OSEC-2026-23)",
            ));
        }
    });
    out
}

/// Copies `len` raw bytes from the active custom deserialization cursor into `dst`.
///
/// # Arguments
/// * `dst` - Destination buffer of `len` bytes.
///
/// # Returns
/// `true` if `len` bytes were available and copied into `dst`.
fn deser_take_slice(dst: &mut [u8]) -> bool {
    TLS_CUSTOM_DESER.with(|cell| {
        let mut cur = cell.borrow_mut();
        let end = cur.pos.saturating_add(dst.len());
        if let Some(slice) = cur.data.get(cur.pos..end) {
            dst.copy_from_slice(slice);
            cur.pos = end;
            true
        } else {
            if cur.error.is_none() {
                cur.error = Some(String::from(
                    "unexpected EOF in custom block deserialize stream (OSEC-2026-23)",
                ));
            }
            false
        }
    })
}

/// Appends a 1-byte integer to the active custom serialization stream (`<caml/intext.h>`).
///
/// # Arguments
/// * `v` - Integer whose low 8 bits are serialized.
#[unsafe(no_mangle)]
pub extern "C" fn caml_serialize_int_1(v: i32) {
    let [_, _, _, b0] = v.to_be_bytes();
    ser_push_bytes(&[b0]);
}

/// Appends a big-endian 2-byte integer to the active custom serialization stream (`<caml/intext.h>`).
///
/// # Arguments
/// * `v` - Integer whose low 16 bits are serialized in big-endian order.
#[unsafe(no_mangle)]
pub extern "C" fn caml_serialize_int_2(v: i32) {
    let [_, _, b1, b0] = v.to_be_bytes();
    ser_push_bytes(&[b1, b0]);
}

/// Appends a big-endian 4-byte integer to the active custom serialization stream (`<caml/intext.h>`).
///
/// # Arguments
/// * `v` - 32-bit signed integer to serialize.
#[unsafe(no_mangle)]
pub extern "C" fn caml_serialize_int_4(v: i32) {
    ser_push_bytes(&v.to_be_bytes());
}

/// Appends a big-endian 8-byte integer to the active custom serialization stream (`<caml/intext.h>`).
///
/// # Arguments
/// * `v` - 64-bit signed integer to serialize.
#[unsafe(no_mangle)]
pub extern "C" fn caml_serialize_int_8(v: i64) {
    ser_push_bytes(&v.to_be_bytes());
}

/// Appends an IEEE-754 32-bit `float` in big-endian order (`<caml/intext.h>`).
///
/// # Arguments
/// * `v` - 32-bit `f32` value.
#[unsafe(no_mangle)]
pub extern "C" fn caml_serialize_float_4(v: f32) {
    ser_push_bytes(&v.to_bits().to_be_bytes());
}

/// Appends an IEEE-754 64-bit `double` in big-endian order (`<caml/intext.h>`).
///
/// # Arguments
/// * `v` - 64-bit `f64` value.
#[unsafe(no_mangle)]
pub extern "C" fn caml_serialize_float_8(v: f64) {
    ser_push_bytes(&v.to_bits().to_be_bytes());
}

/// Appends `len` raw 1-byte elements from `data` (`<caml/intext.h>`).
///
/// # Arguments
/// * `data` - Source byte buffer pointer.
/// * `len` - Number of 1-byte elements (`<= 0` or null `data` is a no-op).
///
/// # Safety
/// When `data` is non-null and `len > 0`, `data` must point to `len` readable bytes.
/// Validates `(non_null, len)` for `caml_{serialize,deserialize}_block_*` helpers, returning `0`
/// when `non_null` is `false` or `len <= 0`.
///
/// # Arguments
/// * `non_null` - Whether the caller buffer pointer is non-null.
/// * `len` - Signed element count.
///
/// # Returns
/// Non-negative element count (`0` when null or non-positive).
#[inline]
fn valid_block_count(non_null: bool, len: i64) -> usize {
    if non_null {
        usize::try_from(len).unwrap_or(0)
    } else {
        0
    }
}

/// Appends `len` raw bytes from `data` to the custom serialization stream (`<caml/intext.h>`).
///
/// # Arguments
/// * `data` - Source byte buffer pointer.
/// * `len` - Byte count to serialize.
///
/// # Safety
/// When `data` is non-null and `len > 0`, `data` must point to `len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_serialize_block_1(data: *const c_void, len: i64) {
    let n = valid_block_count(!data.is_null(), len);
    if n > 0 {
        // SAFETY: Caller guarantees `data` points to `n` readable bytes.
        let slice = unsafe { core::slice::from_raw_parts(data.cast::<u8>(), n) };
        ser_push_bytes(slice);
    }
}

/// Appends `len` 16-bit elements from `data` in big-endian byte order (`<caml/intext.h>`).
///
/// # Arguments
/// * `data` - Source 16-bit element array pointer.
/// * `len` - Number of 2-byte elements.
///
/// # Safety
/// When `data` is non-null and `len > 0`, `data` must point to `len` readable 2-byte elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_serialize_block_2(data: *const c_void, len: i64) {
    let n = valid_block_count(!data.is_null(), len);
    let base = data.cast::<u16>();
    for idx in 0..n {
        // SAFETY: `idx < n` within caller-supplied non-null `u16` buffer.
        let w = unsafe { base.add(idx).read_unaligned() };
        ser_push_bytes(&w.to_be_bytes());
    }
}

/// Appends `len` 32-bit elements from `data` in big-endian byte order (`<caml/intext.h>`).
///
/// # Arguments
/// * `data` - Source 32-bit element array pointer.
/// * `len` - Number of 4-byte elements.
///
/// # Safety
/// When `data` is non-null and `len > 0`, `data` must point to `len` readable 4-byte elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_serialize_block_4(data: *const c_void, len: i64) {
    let n = valid_block_count(!data.is_null(), len);
    let base = data.cast::<u32>();
    for idx in 0..n {
        // SAFETY: `idx < n` within caller-supplied non-null `u32` buffer.
        let w = unsafe { base.add(idx).read_unaligned() };
        ser_push_bytes(&w.to_be_bytes());
    }
}

/// Appends `len` 64-bit elements from `data` in big-endian byte order (`<caml/intext.h>`).
///
/// # Arguments
/// * `data` - Source 64-bit element array pointer.
/// * `len` - Number of 8-byte elements.
///
/// # Safety
/// When `data` is non-null and `len > 0`, `data` must point to `len` readable 8-byte elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_serialize_block_8(data: *const c_void, len: i64) {
    let n = valid_block_count(!data.is_null(), len);
    let base = data.cast::<u64>();
    for idx in 0..n {
        // SAFETY: `idx < n` within caller-supplied non-null `u64` buffer.
        let w = unsafe { base.add(idx).read_unaligned() };
        ser_push_bytes(&w.to_be_bytes());
    }
}

/// Appends `len` IEEE-754 64-bit `double` elements from `data` in big-endian order (`<caml/intext.h>`).
///
/// # Arguments
/// * `data` - Source `f64` array pointer.
/// * `len` - Number of 8-byte `double` elements.
///
/// # Safety
/// When `data` is non-null and `len > 0`, `data` must point to `len` readable 8-byte `double`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_serialize_block_float_8(data: *const c_void, len: i64) {
    // SAFETY: IEEE-754 `f64` elements serialize identically to 64-bit big-endian words.
    unsafe { caml_serialize_block_8(data, len) };
}

/// Reads an unsigned 1-byte integer (`0..=255`) from the custom deserialization cursor (`<caml/intext.h>`).
///
/// # Returns
/// Unsigned byte widened to `i32`.
#[unsafe(no_mangle)]
pub extern "C" fn caml_deserialize_uint_1() -> i32 {
    let [b0] = deser_take_array::<1>();
    i32::from(b0)
}

/// Reads a signed 1-byte integer (`-128..=127`) from the custom deserialization cursor (`<caml/intext.h>`).
///
/// # Returns
/// Sign-extended byte as `i32`.
#[unsafe(no_mangle)]
pub extern "C" fn caml_deserialize_sint_1() -> i32 {
    let [b0] = deser_take_array::<1>();
    i32::from(b0.cast_signed())
}

/// Reads a big-endian unsigned 2-byte integer (`0..=65535`) from the custom deserialization cursor (`<caml/intext.h>`).
///
/// # Returns
/// Unsigned 16-bit integer widened to `i32`.
#[unsafe(no_mangle)]
pub extern "C" fn caml_deserialize_uint_2() -> i32 {
    i32::from(u16::from_be_bytes(deser_take_array::<2>()))
}

/// Reads a big-endian signed 2-byte integer (`-32768..=32767`) from the custom deserialization cursor (`<caml/intext.h>`).
///
/// # Returns
/// Signed 16-bit integer widened to `i32`.
#[unsafe(no_mangle)]
pub extern "C" fn caml_deserialize_sint_2() -> i32 {
    i32::from(i16::from_be_bytes(deser_take_array::<2>()))
}

/// Reads a big-endian unsigned 4-byte integer from the custom deserialization cursor (`<caml/intext.h>`).
///
/// # Returns
/// 32-bit unsigned integer.
#[unsafe(no_mangle)]
pub extern "C" fn caml_deserialize_uint_4() -> u32 {
    u32::from_be_bytes(deser_take_array::<4>())
}

/// Reads a big-endian signed 4-byte integer from the custom deserialization cursor (`<caml/intext.h>`).
///
/// # Returns
/// 32-bit signed integer.
#[unsafe(no_mangle)]
pub extern "C" fn caml_deserialize_sint_4() -> i32 {
    caml_deserialize_uint_4().cast_signed()
}

/// Reads a big-endian unsigned 8-byte integer from the custom deserialization cursor (`<caml/intext.h>`).
///
/// # Returns
/// 64-bit unsigned integer.
#[unsafe(no_mangle)]
pub extern "C" fn caml_deserialize_uint_8() -> u64 {
    u64::from_be_bytes(deser_take_array::<8>())
}

/// Reads a big-endian signed 8-byte integer from the custom deserialization cursor (`<caml/intext.h>`).
///
/// # Returns
/// 64-bit signed integer.
#[unsafe(no_mangle)]
pub extern "C" fn caml_deserialize_sint_8() -> i64 {
    caml_deserialize_uint_8().cast_signed()
}

/// Reads a big-endian IEEE-754 32-bit `float` from the custom deserialization cursor (`<caml/intext.h>`).
///
/// # Returns
/// Decoded `f32`.
#[unsafe(no_mangle)]
pub extern "C" fn caml_deserialize_float_4() -> f32 {
    f32::from_bits(caml_deserialize_uint_4())
}

/// Reads a big-endian IEEE-754 64-bit `double` from the custom deserialization cursor (`<caml/intext.h>`).
///
/// # Returns
/// Decoded `f64`.
#[unsafe(no_mangle)]
pub extern "C" fn caml_deserialize_float_8() -> f64 {
    f64::from_bits(caml_deserialize_uint_8())
}

/// Reads `len` 1-byte elements from the custom deserialization cursor into `data` (`<caml/intext.h>`).
///
/// # Arguments
/// * `data` - Destination byte buffer pointer.
/// * `len` - Number of 1-byte elements to read.
///
/// # Safety
/// When `data` is non-null and `len > 0`, `data` must point to `len` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_deserialize_block_1(data: *mut c_void, len: i64) {
    let n = valid_block_count(!data.is_null(), len);
    if n > 0 {
        // SAFETY: Caller guarantees `data` points to `n` writable bytes.
        let dst = unsafe { core::slice::from_raw_parts_mut(data.cast::<u8>(), n) };
        let _ = deser_take_slice(dst);
    }
}

/// Reads `len` big-endian 16-bit elements from the custom deserialization cursor into `data` (`<caml/intext.h>`).
///
/// # Arguments
/// * `data` - Destination 16-bit element buffer pointer.
/// * `len` - Number of 2-byte elements to read.
///
/// # Safety
/// When `data` is non-null and `len > 0`, `data` must point to `len` writable 2-byte elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_deserialize_block_2(data: *mut c_void, len: i64) {
    let n = valid_block_count(!data.is_null(), len);
    let dst = data.cast::<u16>();
    for idx in 0..n {
        let w = u16::from_be_bytes(deser_take_array::<2>());
        // SAFETY: `idx < n` within caller-supplied non-null `u16` buffer.
        unsafe { dst.add(idx).write_unaligned(w) };
    }
}

/// Reads `len` big-endian 32-bit elements from the custom deserialization cursor into `data` (`<caml/intext.h>`).
///
/// # Arguments
/// * `data` - Destination 32-bit element buffer pointer.
/// * `len` - Number of 4-byte elements to read.
///
/// # Safety
/// When `data` is non-null and `len > 0`, `data` must point to `len` writable 4-byte elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_deserialize_block_4(data: *mut c_void, len: i64) {
    let n = valid_block_count(!data.is_null(), len);
    let dst = data.cast::<u32>();
    for idx in 0..n {
        let w = caml_deserialize_uint_4();
        // SAFETY: `idx < n` within caller-supplied non-null `u32` buffer.
        unsafe { dst.add(idx).write_unaligned(w) };
    }
}

/// Reads `len` big-endian 64-bit elements from the custom deserialization cursor into `data` (`<caml/intext.h>`).
///
/// # Arguments
/// * `data` - Destination 64-bit element buffer pointer.
/// * `len` - Number of 8-byte elements to read.
///
/// # Safety
/// When `data` is non-null and `len > 0`, `data` must point to `len` writable 8-byte elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_deserialize_block_8(data: *mut c_void, len: i64) {
    let n = valid_block_count(!data.is_null(), len);
    let dst = data.cast::<u64>();
    for idx in 0..n {
        let w = caml_deserialize_uint_8();
        // SAFETY: `idx < n` within caller-supplied non-null `u64` buffer.
        unsafe { dst.add(idx).write_unaligned(w) };
    }
}

/// Reads `len` big-endian IEEE-754 64-bit `double` elements into `data` (`<caml/intext.h>`).
///
/// # Arguments
/// * `data` - Destination `f64` buffer pointer.
/// * `len` - Number of 8-byte `double` elements to read.
///
/// # Safety
/// When `data` is non-null and `len > 0`, `data` must point to `len` writable 8-byte `double`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_deserialize_block_float_8(data: *mut c_void, len: i64) {
    // SAFETY: 64-bit IEEE-754 `f64` elements deserialize identically to 64-bit words.
    unsafe { caml_deserialize_block_8(data, len) };
}

/// Signals a custom deserialization failure from inside `CustomOperations::deserialize` (`<caml/intext.h>`).
///
/// If called during an active `unmarshal_from_slice` custom deserialization hook, records `msg` on
/// the thread-local cursor so `unmarshal_from_slice` aborts cleanly with `Failure(msg)`; if called
/// outside a custom deserialization hook, raises `Failure(msg)` directly across the active OCaml trap.
///
/// # Arguments
/// * `msg` - NUL-terminated error message C string (`NULL` uses `"Marshal: custom deserialize error"`).
///
/// # Safety
/// When `msg` is non-null, `msg` must point to a valid NUL-terminated C string; if called outside
/// `CustomOperations::deserialize`, an OCaml exception trap must be active on the calling domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_deserialize_error(msg: *const c_char) {
    let text = if msg.is_null() {
        String::from("Marshal: custom deserialize error")
    } else {
        // SAFETY: Caller guarantees non-null `msg` is NUL-terminated.
        unsafe { CStr::from_ptr(msg) }
            .to_string_lossy()
            .into_owned()
    };
    let handled = TLS_CUSTOM_DESER.with(|cell| {
        let mut cur = cell.borrow_mut();
        if cur.active {
            if cur.error.is_none() {
                cur.error = Some(text.clone());
            }
            true
        } else {
            false
        }
    });
    if !handled {
        crate::ffi::raise_named_with_rust_str("Failure", &text);
    }
}
