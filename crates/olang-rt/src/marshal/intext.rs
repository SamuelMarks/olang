// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Clean-room `<caml/intext.h>` custom serialization cursor, `Oo.id` minting, and ASLR-safe code table.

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

/// ASLR-invariant 128-bit digest identifying a linked compilation unit or `Dynlink` code table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MarshalCodeDigest([u8; Self::BYTE_LEN]);

impl MarshalCodeDigest {
    /// Fixed byte width of an OCaml `Marshal` code-table digest (`16` bytes / 128 bits).
    pub const BYTE_LEN: usize = 16;

    /// Deterministic default table digest used for dynamically registered in-process code pointers.
    pub const DEFAULT_DYNAMIC_TABLE: Self = Self(*b"OLANG_DYN_CODE01");

    /// Wraps a 16-byte digest array into a validated [`MarshalCodeDigest`].
    ///
    /// # Arguments
    /// * `bytes` - Raw 16-byte code-table digest.
    ///
    /// # Returns
    /// Constructed [`MarshalCodeDigest`].
    #[must_use]
    pub const fn new(bytes: [u8; Self::BYTE_LEN]) -> Self {
        Self(bytes)
    }

    /// Borrows the underlying 16-byte digest representation.
    ///
    /// # Returns
    /// Reference to the 16-byte digest array.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; Self::BYTE_LEN] {
        &self.0
    }
}

/// Computes a deterministic 128-bit [`MarshalCodeDigest`] for a named compilation unit or `Dynlink` plugin.
///
/// Mixes `unit_name` and `entry_count` through two independent 64-bit `FNV-1a` / `SplitMix64` avalanche lanes,
/// producing an ASLR-invariant 16-byte identifier identical across PIE process restarts and platforms.
///
/// # Arguments
/// * `unit_name` - Canonical compilation unit or plugin identifier string.
/// * `entry_count` - Number of ordered closure entry points in the unit's code table.
///
/// # Returns
/// Deterministic 16-byte [`MarshalCodeDigest`].
#[must_use]
pub fn compute_code_table_digest(unit_name: &str, entry_count: usize) -> MarshalCodeDigest {
    let count_u64 = u64::try_from(entry_count).unwrap_or(u64::MAX);
    let mut h0: u64 = 0xCBF2_9CE4_8422_2325_u64 ^ count_u64.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut h1: u64 = 0x8422_2325_CBF2_9CE4_u64 ^ count_u64.rotate_left(17);
    for &byte in unit_name.as_bytes() {
        let w = u64::from(byte);
        h0 = (h0 ^ w).wrapping_mul(0x0000_0100_0000_01B3);
        h1 = (h1 ^ w.wrapping_add(0x9E))
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .rotate_left(13);
    }
    h0 = (h0 ^ (h0 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h0 = (h0 ^ (h0 >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    h0 ^= h0 >> 31;
    h1 = (h1 ^ (h1 >> 30)).wrapping_mul(0x94D0_49BB_1331_11EB);
    h1 = (h1 ^ (h1 >> 27)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h1 ^= h1 >> 31;
    let [a0, a1, a2, a3, a4, a5, a6, a7] = h0.to_be_bytes();
    let [b0, b1, b2, b3, b4, b5, b6, b7] = h1.to_be_bytes();
    MarshalCodeDigest::new([
        a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7,
    ])
}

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
#[cfg_attr(
    not(all(target_arch = "wasm32", target_os = "unknown")),
    unsafe(no_mangle)
)]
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
#[cfg_attr(
    not(all(target_arch = "wasm32", target_os = "unknown")),
    unsafe(no_mangle)
)]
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

/// Registered half-open `[start_addr, end_addr)` executable text segment range and its deterministic digest.
struct RegisteredCodeRange {
    /// Non-zero inclusive start virtual address.
    start_addr: u64,
    /// Exclusive end virtual address (`> start_addr`).
    end_addr: u64,
    /// Deterministic digest derived from the byte length `end_addr - start_addr`.
    digest: MarshalCodeDigest,
}

/// ASLR-safe code-table and code-pointer registry for `Marshal.Closures` (`OSEC-2026-23`).
#[derive(Default)]
struct CodePointerRegistry {
    /// Ordered function entry tables keyed by unit/plugin [`MarshalCodeDigest`].
    tables: BTreeMap<MarshalCodeDigest, Vec<u64>>,
    /// Append-only slot table for [`MarshalCodeDigest::DEFAULT_DYNAMIC_TABLE`].
    dynamic_slots: Vec<u64>,
    /// Map from runtime function address to its deterministic slot index in `dynamic_slots`.
    dynamic_addr_to_slot: BTreeMap<u64, u64>,
    /// Currently authorized exact closure function entry addresses (`register_code_pointer`).
    exact_addrs: BTreeSet<u64>,
    /// Currently authorized half-open `[start, end)` executable text ranges (`register_code_range`).
    ranges: Vec<RegisteredCodeRange>,
}

/// Returns the process-wide `Marshal.Closures` [`CodePointerRegistry`].
///
/// # Returns
/// Reference to the global code-pointer read-write lock registry.
fn code_pointer_registry() -> &'static RwLock<CodePointerRegistry> {
    static REG: OnceLock<RwLock<CodePointerRegistry>> = OnceLock::new();
    REG.get_or_init(|| RwLock::new(CodePointerRegistry::default()))
}

/// Registers an ordered table of compiled closure entry addresses under an ASLR-safe [`MarshalCodeDigest`].
///
/// Used by linked units and `Dynlink` plugins so closure entry `fn_addrs[i]` serializes on the wire
/// as `(i, digest)` with zero raw virtual addresses, resolving cleanly at any PIE ASLR base address.
///
/// # Arguments
/// * `digest` - Deterministic 16-byte [`MarshalCodeDigest`] identifying the compilation unit or plugin.
/// * `fn_addrs` - Ordered slice of runtime function entry addresses (`0` entries are skipped on decode).
pub fn register_code_table(digest: MarshalCodeDigest, fn_addrs: &[u64]) {
    let mut guard = code_pointer_registry()
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.tables.insert(digest, fn_addrs.to_vec());
}

/// Unregisters a previously registered compilation unit or `Dynlink` plugin code table by `digest`.
///
/// # Arguments
/// * `digest` - [`MarshalCodeDigest`] of the table to remove.
///
/// # Returns
/// `true` if `digest` was present and removed.
pub fn unregister_code_table(digest: MarshalCodeDigest) -> bool {
    let mut guard = code_pointer_registry()
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.tables.remove(&digest).is_some()
}

/// Registers an exact compiled closure entry address under [`MarshalCodeDigest::DEFAULT_DYNAMIC_TABLE`].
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
    if !guard.dynamic_addr_to_slot.contains_key(&addr) {
        let slot = u64::try_from(guard.dynamic_slots.len()).unwrap_or(0);
        guard.dynamic_slots.push(addr);
        guard.dynamic_addr_to_slot.insert(addr, slot);
    }
}

/// Unregisters an exact closure entry address from the active `Marshal.Closures` code table.
///
/// # Arguments
/// * `addr` - 64-bit function entry address to remove.
///
/// # Returns
/// `true` if `addr` was actively registered via [`register_code_pointer`] and removed.
pub fn unregister_code_pointer(addr: u64) -> bool {
    let mut guard = code_pointer_registry()
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.exact_addrs.remove(&addr)
}

/// Registers a half-open `[start_addr, end_addr)` executable text segment range for `Marshal.Closures`.
///
/// Assigns a deterministic span-derived [`MarshalCodeDigest`] so offsets `addr - start_addr` inside
/// identically sized text segments remain ASLR-relocatable across process bases.
///
/// # Arguments
/// * `start_addr` - Non-zero inclusive start address.
/// * `end_addr` - Exclusive end address (`> start_addr`).
pub fn register_code_range(start_addr: u64, end_addr: u64) {
    if start_addr == 0 || start_addr >= end_addr {
        return;
    }
    let span = usize::try_from(end_addr.saturating_sub(start_addr)).unwrap_or(usize::MAX);
    let digest = compute_code_table_digest("__olang_code_range__", span);
    let mut guard = code_pointer_registry()
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.ranges.push(RegisteredCodeRange {
        start_addr,
        end_addr,
        digest,
    });
}

/// Clears all registered `[start, end)` code ranges while preserving code tables and exact pointers.
pub fn clear_code_ranges() {
    let mut guard = code_pointer_registry()
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.ranges.clear();
}

/// Resolves a runtime closure entry `addr` into an ASLR-safe `(MarshalCodeDigest, index_or_offset)` pair.
///
/// Searches explicit [`register_code_table`] units first, then active [`register_code_pointer`] slots
/// under [`MarshalCodeDigest::DEFAULT_DYNAMIC_TABLE`], and finally active [`register_code_range`] segments.
///
/// # Arguments
/// * `addr` - Non-zero 64-bit runtime closure entry address.
///
/// # Returns
/// `Some((digest, index_or_offset))` if `addr` is registered, or `None`.
#[must_use]
pub fn resolve_code_pointer_to_digest_offset(addr: u64) -> Option<(MarshalCodeDigest, u64)> {
    if addr == 0 {
        return None;
    }
    let guard = code_pointer_registry()
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for (&digest, entries) in &guard.tables {
        if let Some(pos) = entries.iter().position(|&entry| entry == addr) {
            return Some((digest, u64::try_from(pos).unwrap_or(0)));
        }
    }
    if guard.exact_addrs.contains(&addr) {
        return guard
            .dynamic_addr_to_slot
            .get(&addr)
            .copied()
            .map(|slot| (MarshalCodeDigest::DEFAULT_DYNAMIC_TABLE, slot));
    }
    for range in &guard.ranges {
        if addr >= range.start_addr && addr < range.end_addr {
            return Some((range.digest, addr.saturating_sub(range.start_addr)));
        }
    }
    drop(guard);
    None
}

/// Resolves an ASLR-safe wire `(digest, offset_or_index)` pair back into a validated runtime code address.
///
/// # Arguments
/// * `digest` - 16-byte [`MarshalCodeDigest`] read from `CODE_CODEPOINTER`.
/// * `offset_or_index` - Deterministic function table index or segment byte offset.
///
/// # Returns
/// `Some(runtime_addr)` if `digest` and `offset_or_index` denote a currently authorized non-zero code entry.
#[must_use]
pub fn resolve_digest_offset_to_code_pointer(
    digest: MarshalCodeDigest,
    offset_or_index: u64,
) -> Option<u64> {
    let guard = code_pointer_registry()
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if digest == MarshalCodeDigest::DEFAULT_DYNAMIC_TABLE {
        let idx = usize::try_from(offset_or_index).unwrap_or(usize::MAX);
        let addr = guard.dynamic_slots.get(idx).copied()?;
        let authorized = guard.exact_addrs.contains(&addr)
            || guard
                .ranges
                .iter()
                .any(|r| addr >= r.start_addr && addr < r.end_addr);
        return authorized.then_some(addr);
    }
    if let Some(entries) = guard.tables.get(&digest) {
        let idx = usize::try_from(offset_or_index).unwrap_or(usize::MAX);
        return entries.get(idx).copied().filter(|&addr| addr != 0);
    }
    for range in &guard.ranges {
        if range.digest == digest {
            let span = range.end_addr.saturating_sub(range.start_addr);
            if offset_or_index < span {
                return Some(range.start_addr.saturating_add(offset_or_index));
            }
        }
    }
    drop(guard);
    None
}

/// Checks whether `addr` is a registered valid closure code entry in the `Marshal` code table.
///
/// # Arguments
/// * `addr` - Candidate 64-bit closure entry address.
///
/// # Returns
/// `true` iff `addr != 0` and `addr` resolves in a registered code table, exact pointer set, or code range.
#[must_use]
pub fn is_registered_code_pointer(addr: u64) -> bool {
    resolve_code_pointer_to_digest_offset(addr).is_some()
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

#[cfg(any(not(target_family = "wasm"), olang_wasm_threads))]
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

#[cfg(all(target_family = "wasm", not(olang_wasm_threads)))]
thread_local! {
    /// Single-threaded Wasm byte accumulator wrapped in `ManuallyDrop` to avoid dummy `pthread_key_create` registration.
    static TLS_CUSTOM_SER: core::mem::ManuallyDrop<RefCell<Vec<u8>>> =
        const { core::mem::ManuallyDrop::new(RefCell::new(Vec::new())) };
    /// Single-threaded Wasm byte reader wrapped in `ManuallyDrop` to avoid dummy `pthread_key_create` registration.
    static TLS_CUSTOM_DESER: core::mem::ManuallyDrop<RefCell<CustomDeserCursor>> = const {
        core::mem::ManuallyDrop::new(RefCell::new(CustomDeserCursor {
            data: Vec::new(),
            pos: 0,
            error: None,
            active: false,
        }))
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

/// Installs `payload` in `TLS_CUSTOM_DESER`, runs `deser_fn(dst_ptr)`, and returns `(reported_bsize, consumed_bytes)`.
///
/// # Arguments
/// * `deser_fn` - C `CustomOperations::deserialize` callback.
/// * `payload` - Available wire byte slice starting at the custom payload.
/// * `dst_ptr` - Writable scratch/payload buffer pointer.
///
/// # Returns
/// Tuple `(reported_in_memory_bytes, consumed_wire_bytes)`.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `caml_deserialize_error` was called or a read hit EOF.
///
/// # Safety
/// Caller must ensure `dst_ptr` points to sufficient writable capacity for `deser_fn`.
pub(super) unsafe fn run_custom_deserialize_streaming(
    deser_fn: unsafe extern "C" fn(*mut c_void) -> u64,
    payload: &[u8],
    dst_ptr: *mut c_void,
) -> OlangResult<(u64, usize)> {
    TLS_CUSTOM_DESER.with(|cell| {
        let mut cur = cell.borrow_mut();
        cur.data.clear();
        cur.data.extend_from_slice(payload);
        cur.pos = 0;
        cur.error = None;
        cur.active = true;
    });
    // SAFETY: Caller pre-allocated writable destination capacity at `dst_ptr`.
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
    Ok((reported_size, final_pos))
}

/// Runs `deser_fn(dst_ptr)` against exact-length `payload`, verifying all `payload.len()` bytes were consumed.
///
/// # Arguments
/// * `deser_fn` - C `CustomOperations::deserialize` callback.
/// * `payload` - Bounds-checked wire byte slice for this custom block (`CODE_CUSTOM_LEN` / `CODE_CUSTOM_FIXED`).
/// * `dst_ptr` - Destination writable payload pointer.
///
/// # Returns
/// In-memory byte size returned by `deser_fn`.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `caml_deserialize_error` was called, a read truncated,
/// or `deser_fn` did not consume all `payload.len()` wire bytes.
///
/// # Safety
/// Caller must ensure `dst_ptr` has sufficient writable capacity for `deser_fn`.
pub(super) unsafe fn run_custom_deserialize_hook(
    deser_fn: unsafe extern "C" fn(*mut c_void) -> u64,
    payload: &[u8],
    dst_ptr: *mut c_void,
) -> OlangResult<u64> {
    // SAFETY: Caller upholds `dst_ptr` capacity contract.
    let (reported_size, final_pos) =
        unsafe { run_custom_deserialize_streaming(deser_fn, payload, dst_ptr)? };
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

/// Copies `dst.len()` raw bytes from the active custom deserialization cursor into `dst`.
///
/// # Arguments
/// * `dst` - Destination buffer of bytes to populate.
///
/// # Returns
/// `true` if `dst.len()` bytes were available and copied into `dst`.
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
#[cfg_attr(
    not(all(target_arch = "wasm32", target_os = "unknown")),
    unsafe(no_mangle)
)]
pub extern "C" fn caml_serialize_int_1(v: i32) {
    let [_, _, _, b0] = v.to_be_bytes();
    ser_push_bytes(&[b0]);
}

/// Appends a big-endian 2-byte integer to the active custom serialization stream (`<caml/intext.h>`).
///
/// # Arguments
/// * `v` - Integer whose low 16 bits are serialized in big-endian order.
#[cfg_attr(
    not(all(target_arch = "wasm32", target_os = "unknown")),
    unsafe(no_mangle)
)]
pub extern "C" fn caml_serialize_int_2(v: i32) {
    let [_, _, b1, b0] = v.to_be_bytes();
    ser_push_bytes(&[b1, b0]);
}

/// Appends a big-endian 4-byte integer to the active custom serialization stream (`<caml/intext.h>`).
///
/// # Arguments
/// * `v` - 32-bit signed integer to serialize.
#[cfg_attr(
    not(all(target_arch = "wasm32", target_os = "unknown")),
    unsafe(no_mangle)
)]
pub extern "C" fn caml_serialize_int_4(v: i32) {
    ser_push_bytes(&v.to_be_bytes());
}

/// Appends a big-endian 8-byte integer to the active custom serialization stream (`<caml/intext.h>`).
///
/// # Arguments
/// * `v` - 64-bit signed integer to serialize.
#[cfg_attr(
    not(all(target_arch = "wasm32", target_os = "unknown")),
    unsafe(no_mangle)
)]
pub extern "C" fn caml_serialize_int_8(v: i64) {
    ser_push_bytes(&v.to_be_bytes());
}

/// Appends an IEEE-754 32-bit `float` in big-endian order (`<caml/intext.h>`).
///
/// # Arguments
/// * `v` - 32-bit `f32` value.
#[cfg_attr(
    not(all(target_arch = "wasm32", target_os = "unknown")),
    unsafe(no_mangle)
)]
pub extern "C" fn caml_serialize_float_4(v: f32) {
    ser_push_bytes(&v.to_bits().to_be_bytes());
}

/// Appends an IEEE-754 64-bit `double` in big-endian order (`<caml/intext.h>`).
///
/// # Arguments
/// * `v` - 64-bit `f64` value.
#[cfg_attr(
    not(all(target_arch = "wasm32", target_os = "unknown")),
    unsafe(no_mangle)
)]
pub extern "C" fn caml_serialize_float_8(v: f64) {
    ser_push_bytes(&v.to_bits().to_be_bytes());
}

/// Validates `(ptr, len)` for `caml_{serialize,deserialize}_block_*` helpers, returning `0`
/// when `ptr` is null or `len <= 0`.
///
/// # Arguments
/// * `ptr` - Caller buffer pointer (`*const c_void` or cast `*mut c_void`).
/// * `len` - Signed element count.
///
/// # Returns
/// Non-negative element count (`0` when `ptr` is null or `len <= 0`).
#[inline]
fn valid_block_count(ptr: *const c_void, len: i64) -> usize {
    if ptr.is_null() {
        0
    } else {
        usize::try_from(len).unwrap_or(0)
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
#[cfg_attr(
    not(all(target_arch = "wasm32", target_os = "unknown")),
    unsafe(no_mangle)
)]
pub unsafe extern "C" fn caml_serialize_block_1(data: *const c_void, len: i64) {
    let n = valid_block_count(data, len);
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
#[cfg_attr(
    not(all(target_arch = "wasm32", target_os = "unknown")),
    unsafe(no_mangle)
)]
pub unsafe extern "C" fn caml_serialize_block_2(data: *const c_void, len: i64) {
    let n = valid_block_count(data, len);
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
#[cfg_attr(
    not(all(target_arch = "wasm32", target_os = "unknown")),
    unsafe(no_mangle)
)]
pub unsafe extern "C" fn caml_serialize_block_4(data: *const c_void, len: i64) {
    let n = valid_block_count(data, len);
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
#[cfg_attr(
    not(all(target_arch = "wasm32", target_os = "unknown")),
    unsafe(no_mangle)
)]
pub unsafe extern "C" fn caml_serialize_block_8(data: *const c_void, len: i64) {
    let n = valid_block_count(data, len);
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
#[cfg_attr(
    not(all(target_arch = "wasm32", target_os = "unknown")),
    unsafe(no_mangle)
)]
pub unsafe extern "C" fn caml_serialize_block_float_8(data: *const c_void, len: i64) {
    // SAFETY: IEEE-754 `f64` elements serialize identically to 64-bit big-endian words.
    unsafe { caml_serialize_block_8(data, len) };
}

/// Reads an unsigned 1-byte integer (`0..=255`) from the custom deserialization cursor (`<caml/intext.h>`).
///
/// # Returns
/// Unsigned byte widened to `i32`.
#[cfg_attr(
    not(all(target_arch = "wasm32", target_os = "unknown")),
    unsafe(no_mangle)
)]
pub extern "C" fn caml_deserialize_uint_1() -> i32 {
    let [b0] = deser_take_array::<1>();
    i32::from(b0)
}

/// Reads a signed 1-byte integer (`-128..=127`) from the custom deserialization cursor (`<caml/intext.h>`).
///
/// # Returns
/// Sign-extended byte as `i32`.
#[cfg_attr(
    not(all(target_arch = "wasm32", target_os = "unknown")),
    unsafe(no_mangle)
)]
pub extern "C" fn caml_deserialize_sint_1() -> i32 {
    let [b0] = deser_take_array::<1>();
    i32::from(b0.cast_signed())
}

/// Reads a big-endian unsigned 2-byte integer (`0..=65535`) from the custom deserialization cursor (`<caml/intext.h>`).
///
/// # Returns
/// Unsigned 16-bit integer widened to `i32`.
#[cfg_attr(
    not(all(target_arch = "wasm32", target_os = "unknown")),
    unsafe(no_mangle)
)]
pub extern "C" fn caml_deserialize_uint_2() -> i32 {
    i32::from(u16::from_be_bytes(deser_take_array::<2>()))
}

/// Reads a big-endian signed 2-byte integer (`-32768..=32767`) from the custom deserialization cursor (`<caml/intext.h>`).
///
/// # Returns
/// Signed 16-bit integer widened to `i32`.
#[cfg_attr(
    not(all(target_arch = "wasm32", target_os = "unknown")),
    unsafe(no_mangle)
)]
pub extern "C" fn caml_deserialize_sint_2() -> i32 {
    i32::from(i16::from_be_bytes(deser_take_array::<2>()))
}

/// Reads a big-endian unsigned 4-byte integer from the custom deserialization cursor (`<caml/intext.h>`).
///
/// # Returns
/// 32-bit unsigned integer.
#[cfg_attr(
    not(all(target_arch = "wasm32", target_os = "unknown")),
    unsafe(no_mangle)
)]
pub extern "C" fn caml_deserialize_uint_4() -> u32 {
    u32::from_be_bytes(deser_take_array::<4>())
}

/// Reads a big-endian signed 4-byte integer from the custom deserialization cursor (`<caml/intext.h>`).
///
/// # Returns
/// 32-bit signed integer.
#[cfg_attr(
    not(all(target_arch = "wasm32", target_os = "unknown")),
    unsafe(no_mangle)
)]
pub extern "C" fn caml_deserialize_sint_4() -> i32 {
    caml_deserialize_uint_4().cast_signed()
}

/// Reads a big-endian unsigned 8-byte integer from the custom deserialization cursor (`<caml/intext.h>`).
///
/// # Returns
/// 64-bit unsigned integer.
#[cfg_attr(
    not(all(target_arch = "wasm32", target_os = "unknown")),
    unsafe(no_mangle)
)]
pub extern "C" fn caml_deserialize_uint_8() -> u64 {
    u64::from_be_bytes(deser_take_array::<8>())
}

/// Reads a big-endian signed 8-byte integer from the custom deserialization cursor (`<caml/intext.h>`).
///
/// # Returns
/// 64-bit signed integer.
#[cfg_attr(
    not(all(target_arch = "wasm32", target_os = "unknown")),
    unsafe(no_mangle)
)]
pub extern "C" fn caml_deserialize_sint_8() -> i64 {
    caml_deserialize_uint_8().cast_signed()
}

/// Reads a big-endian IEEE-754 32-bit `float` from the custom deserialization cursor (`<caml/intext.h>`).
///
/// # Returns
/// Decoded `f32`.
#[cfg_attr(
    not(all(target_arch = "wasm32", target_os = "unknown")),
    unsafe(no_mangle)
)]
pub extern "C" fn caml_deserialize_float_4() -> f32 {
    f32::from_bits(caml_deserialize_uint_4())
}

/// Reads a big-endian IEEE-754 64-bit `double` from the custom deserialization cursor (`<caml/intext.h>`).
///
/// # Returns
/// Decoded `f64`.
#[cfg_attr(
    not(all(target_arch = "wasm32", target_os = "unknown")),
    unsafe(no_mangle)
)]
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
#[cfg_attr(
    not(all(target_arch = "wasm32", target_os = "unknown")),
    unsafe(no_mangle)
)]
pub unsafe extern "C" fn caml_deserialize_block_1(data: *mut c_void, len: i64) {
    let n = valid_block_count(data.cast_const(), len);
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
#[cfg_attr(
    not(all(target_arch = "wasm32", target_os = "unknown")),
    unsafe(no_mangle)
)]
pub unsafe extern "C" fn caml_deserialize_block_2(data: *mut c_void, len: i64) {
    let n = valid_block_count(data.cast_const(), len);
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
#[cfg_attr(
    not(all(target_arch = "wasm32", target_os = "unknown")),
    unsafe(no_mangle)
)]
pub unsafe extern "C" fn caml_deserialize_block_4(data: *mut c_void, len: i64) {
    let n = valid_block_count(data.cast_const(), len);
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
#[cfg_attr(
    not(all(target_arch = "wasm32", target_os = "unknown")),
    unsafe(no_mangle)
)]
pub unsafe extern "C" fn caml_deserialize_block_8(data: *mut c_void, len: i64) {
    let n = valid_block_count(data.cast_const(), len);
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
#[cfg_attr(
    not(all(target_arch = "wasm32", target_os = "unknown")),
    unsafe(no_mangle)
)]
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
#[cfg_attr(
    not(all(target_arch = "wasm32", target_os = "unknown")),
    unsafe(no_mangle)
)]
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
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    if !handled {
        crate::ffi::raise_named_with_rust_str("Failure", &text);
    }
    #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
    let _ = handled;
}
