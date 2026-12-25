// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Bounds-checked `extern "C"` linear-memory ABI for `wasm32-unknown-unknown` and host testing.
//!
//! Exports `olang_fe_alloc`, `olang_fe_free`, `olang_fe_run_json_ptr`, `olang_fe_response_ptr`,
//! `olang_fe_response_len`, `olang_fe_version_ptr`, and `olang_fe_version_len` using a provenance-
//! preserving allocation table so malformed pointers or lengths never trigger undefined behavior.

use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard};

use crate::{
    engine::execute_frontend_json_bytes,
    protocol::{FrontendWasmResponse, WasmDiagnostic, WasmDiagnosticSeverity, WasmFrontendPhase},
    showcase::{
        execute_passglass_compile_json_bytes, execute_passglass_debug_json_bytes,
        execute_passglass_run_json_bytes,
    },
};

/// Monotonic Passglass WebAssembly C-ABI protocol version (`1`).
pub const PASSGLASS_ABI_VERSION: u32 = 1;

/// Static UTF-8 version banner exported via [`olang_fe_version_ptr`] and [`olang_fe_version_len`].
pub const FRONTEND_WASM_VERSION: &str = concat!("olang-frontend-wasm ", env!("CARGO_PKG_VERSION"));

/// Upper bound (`64 MiB`) on single linear-memory request buffers allocated via [`olang_fe_alloc`].
pub const MAX_FFI_ALLOC_BYTES: usize = 67_108_864;

/// Provenance-preserving heap allocation record owned by [`FfiBufferArena`].
#[derive(Clone, Copy, Debug)]
struct TrackedAllocation {
    /// Original heap base pointer created via `Box::into_raw`.
    base_ptr: *mut u8,
    /// Exact allocated capacity in bytes.
    byte_len: usize,
}

// SAFETY: Every `TrackedAllocation` owns an unshared `Box<[u8]>` heap buffer accessed and freed
// exclusively while holding the `FFI_BUFFER_ARENA` mutex.
unsafe impl Send for TrackedAllocation {}

/// Tracked guest-allocated buffers and most recent UTF-8 JSON response buffer.
#[derive(Debug)]
struct FfiBufferArena {
    /// Active `(address -> TrackedAllocation)` records owned by the FFI boundary.
    allocations: BTreeMap<usize, TrackedAllocation>,
    /// Most recent UTF-8 JSON response bytes read via [`olang_fe_response_ptr`].
    last_response: Vec<u8>,
}

/// Global mutex-protected linear-memory FFI state.
static FFI_BUFFER_ARENA: Mutex<FfiBufferArena> = Mutex::new(FfiBufferArena {
    allocations: BTreeMap::new(),
    last_response: Vec::new(),
});

/// Acquires the [`FFI_BUFFER_ARENA`] mutex guard without panicking on poison.
///
/// # Returns
/// Guard over [`FfiBufferArena`].
fn lock_arena() -> MutexGuard<'static, FfiBufferArena> {
    FFI_BUFFER_ARENA
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Returns the static UTF-8 pointer to [`FRONTEND_WASM_VERSION`].
///
/// # Returns
/// Read-only UTF-8 byte pointer (`i32` offset on `wasm32`, 64-bit address on host).
#[cfg_attr(target_family = "wasm", unsafe(no_mangle))]
#[must_use]
pub const extern "C" fn olang_fe_version_ptr() -> *const u8 {
    FRONTEND_WASM_VERSION.as_ptr()
}

/// Returns the byte length of [`FRONTEND_WASM_VERSION`].
///
/// # Returns
/// UTF-8 byte count of [`FRONTEND_WASM_VERSION`].
#[cfg_attr(target_family = "wasm", unsafe(no_mangle))]
#[must_use]
pub const extern "C" fn olang_fe_version_len() -> usize {
    FRONTEND_WASM_VERSION.len()
}

/// Allocates a zero-initialized buffer of `byte_len` bytes in linear memory for a JSON request.
///
/// Returns a null pointer (`0` in `wasm32`) if `byte_len == 0` or `byte_len > MAX_FFI_ALLOC_BYTES`.
///
/// # Arguments
/// * `byte_len` - Number of bytes to allocate (`1..=MAX_FFI_ALLOC_BYTES`).
///
/// # Returns
/// Mutable pointer to the allocated byte slice, or null on out-of-range `byte_len`.
#[cfg_attr(target_family = "wasm", unsafe(no_mangle))]
#[must_use]
pub extern "C" fn olang_fe_alloc(byte_len: usize) -> *mut u8 {
    if byte_len == 0 || byte_len > MAX_FFI_ALLOC_BYTES {
        return std::ptr::null_mut();
    }
    let raw_slice: *mut [u8] = Box::into_raw(vec![0_u8; byte_len].into_boxed_slice());
    let base_ptr: *mut u8 = raw_slice.cast::<u8>();
    lock_arena()
        .allocations
        .insert(base_ptr.addr(), TrackedAllocation { base_ptr, byte_len });
    base_ptr
}

/// Releases a buffer previously allocated by [`olang_fe_alloc`].
///
/// Safely ignores null pointers, untracked pointers, double frees, or mismatched lengths.
///
/// # Arguments
/// * `ptr` - Base pointer returned by [`olang_fe_alloc`].
/// * `byte_len` - Exact `byte_len` originally passed to [`olang_fe_alloc`].
#[cfg_attr(target_family = "wasm", unsafe(no_mangle))]
pub extern "C" fn olang_fe_free(ptr: *mut u8, byte_len: usize) {
    if ptr.is_null() {
        return;
    }
    let addr = ptr.addr();
    let mut guard = lock_arena();
    if let Some(&alloc) = guard.allocations.get(&addr)
        && alloc.byte_len == byte_len
    {
        let _ = guard.allocations.remove(&addr);
        drop(guard);
        let raw_slice = std::ptr::slice_from_raw_parts_mut(alloc.base_ptr, alloc.byte_len);
        // SAFETY: `alloc.base_ptr` was created via `Box::into_raw` on a `Box<[u8]>` of length
        // `alloc.byte_len` in `olang_fe_alloc`, and removing `addr` under `FFI_BUFFER_ARENA` guarantees single free.
        drop(unsafe { Box::from_raw(raw_slice) });
    }
}

/// Executes a UTF-8 JSON [`crate::protocol::FrontendWasmRequest`] stored at `(ptr, byte_len)`.
///
/// Validates `(ptr, byte_len)` against the tracked [`olang_fe_alloc`] table before reading memory,
/// stores the serialized UTF-8 [`FrontendWasmResponse`] in the response slot, and returns its byte length.
///
/// # Arguments
/// * `ptr` - Base pointer returned by [`olang_fe_alloc`].
/// * `byte_len` - Number of UTF-8 JSON request bytes written at `ptr`.
///
/// # Returns
/// Byte length of the serialized JSON response accessible at [`olang_fe_response_ptr`].
#[cfg_attr(target_family = "wasm", unsafe(no_mangle))]
#[must_use]
pub extern "C" fn olang_fe_run_json_ptr(ptr: *const u8, byte_len: usize) -> usize {
    let response_json = copy_validated_ffi_slice(ptr, byte_len).map_or_else(
        || {
            let err_resp = FrontendWasmResponse::from_error_diagnostic(
                WasmFrontendPhase::TypeAndEffectCheck,
                WasmDiagnostic {
                    file: String::from("<ffi>"),
                    line: 0,
                    column: 0,
                    severity: WasmDiagnosticSeverity::Error,
                    message: String::from(
                        "invalid or out-of-bounds linear-memory slice passed to olang_fe_run_json_ptr",
                    ),
                },
            );
            serde_json::to_string(&err_resp).unwrap_or_default()
        },
        |req_bytes| execute_frontend_json_bytes(&req_bytes),
    );
    store_ffi_response(response_json)
}

/// Validates `(ptr, byte_len)` against [`FFI_BUFFER_ARENA`] and copies its bytes out while locked.
///
/// # Arguments
/// * `ptr` - Base pointer allocated via [`olang_fe_alloc`] / [`passglass_alloc`].
/// * `byte_len` - Number of readable bytes requested from `ptr`.
///
/// # Returns
/// `Some(copied_bytes)` if `ptr` matches a live allocation of capacity `>= byte_len`, else `None`.
fn copy_validated_ffi_slice(ptr: *const u8, byte_len: usize) -> Option<Vec<u8>> {
    if ptr.is_null() {
        return None;
    }
    let guard = lock_arena();
    match guard.allocations.get(&ptr.addr()) {
        Some(&alloc) if byte_len <= alloc.byte_len => {
            // SAFETY: `alloc.base_ptr` belongs to a live `Box<[u8]>` of `alloc.byte_len >= byte_len`
            // initialized bytes tracked in `allocations`, and `guard` prevents concurrent deallocation.
            let slice =
                unsafe { std::slice::from_raw_parts(alloc.base_ptr.cast_const(), byte_len) };
            Some(slice.to_vec())
        }
        Some(_) | None => None,
    }
}

/// Stores `response_json` in `FFI_BUFFER_ARENA.last_response` and returns its UTF-8 byte length.
///
/// # Arguments
/// * `response_json` - Serialized JSON response text.
///
/// # Returns
/// Byte length of `response_json`.
fn store_ffi_response(response_json: String) -> usize {
    let response_bytes = response_json.into_bytes();
    let len = response_bytes.len();
    lock_arena().last_response = response_bytes;
    len
}

/// Returns the Passglass C-ABI protocol version (`1`).
///
/// # Returns
/// Constant ABI version [`PASSGLASS_ABI_VERSION`].
#[cfg_attr(target_family = "wasm", unsafe(no_mangle))]
#[must_use]
pub const extern "C" fn passglass_abi_version() -> u32 {
    PASSGLASS_ABI_VERSION
}

/// Allocates a zero-initialized request buffer of `byte_len` bytes for Passglass JSON FFI calls.
///
/// # Arguments
/// * `byte_len` - Requested capacity in bytes (`1..=MAX_FFI_ALLOC_BYTES`).
///
/// # Returns
/// Mutable pointer to the allocated linear-memory slice, or null on invalid `byte_len`.
#[cfg_attr(target_family = "wasm", unsafe(no_mangle))]
#[must_use]
pub extern "C" fn passglass_alloc(byte_len: usize) -> *mut u8 {
    olang_fe_alloc(byte_len)
}

/// Frees a request buffer previously allocated by [`passglass_alloc`] or [`olang_fe_alloc`].
///
/// # Arguments
/// * `ptr` - Base pointer returned by [`passglass_alloc`].
/// * `byte_len` - Exact `byte_len` originally passed to [`passglass_alloc`].
#[cfg_attr(target_family = "wasm", unsafe(no_mangle))]
pub extern "C" fn passglass_free(ptr: *mut u8, byte_len: usize) {
    olang_fe_free(ptr, byte_len);
}

/// Compiles a UTF-8 JSON [`crate::showcase::PassglassCompileRequest`] at `(ptr, byte_len)` to
/// `hloml`, `oml`, LLVM IR (`.ll`), `.wat`/`.wasm`, `x86_64` `.s`, and `AArch64` `.s`.
///
/// # Arguments
/// * `ptr` - Base pointer returned by [`passglass_alloc`].
/// * `byte_len` - UTF-8 JSON request length in bytes.
///
/// # Returns
/// Byte length of the serialized JSON response accessible via [`passglass_result_ptr`].
#[cfg_attr(target_family = "wasm", unsafe(no_mangle))]
#[must_use]
pub extern "C" fn passglass_compile_json(ptr: *const u8, byte_len: usize) -> usize {
    let payload = copy_validated_ffi_slice(ptr, byte_len).unwrap_or_default();
    store_ffi_response(execute_passglass_compile_json_bytes(&payload))
}

/// Compiles and executes a UTF-8 JSON [`crate::showcase::PassglassRunRequest`] at `(ptr, byte_len)`
/// on `olang_bc::Vm`.
///
/// # Arguments
/// * `ptr` - Base pointer returned by [`passglass_alloc`].
/// * `byte_len` - UTF-8 JSON request length in bytes.
///
/// # Returns
/// Byte length of the serialized JSON response accessible via [`passglass_result_ptr`].
#[cfg_attr(target_family = "wasm", unsafe(no_mangle))]
#[must_use]
pub extern "C" fn passglass_run_json(ptr: *const u8, byte_len: usize) -> usize {
    let payload = copy_validated_ffi_slice(ptr, byte_len).unwrap_or_default();
    store_ffi_response(execute_passglass_run_json_bytes(&payload))
}

/// Dispatches a UTF-8 JSON [`crate::showcase::PassglassDebugRequest`] (`start`, `continue`,
/// `step_into`, `step_over`, `step_out`, `step_back`, `sync_breakpoints`) at `(ptr, byte_len)`.
///
/// # Arguments
/// * `ptr` - Base pointer returned by [`passglass_alloc`].
/// * `byte_len` - UTF-8 JSON request length in bytes.
///
/// # Returns
/// Byte length of the serialized JSON response accessible via [`passglass_result_ptr`].
#[cfg_attr(target_family = "wasm", unsafe(no_mangle))]
#[must_use]
pub extern "C" fn passglass_debug_json(ptr: *const u8, byte_len: usize) -> usize {
    let payload = copy_validated_ffi_slice(ptr, byte_len).unwrap_or_default();
    store_ffi_response(execute_passglass_debug_json_bytes(&payload))
}

/// Returns the linear-memory pointer to the most recent Passglass UTF-8 JSON result buffer.
///
/// # Returns
/// Read-only pointer valid until the next `passglass_*_json` or `olang_fe_run_json_ptr` call.
#[cfg_attr(target_family = "wasm", unsafe(no_mangle))]
#[must_use]
pub extern "C" fn passglass_result_ptr() -> *const u8 {
    olang_fe_response_ptr()
}

/// Returns the UTF-8 byte length of the most recent Passglass JSON result buffer.
///
/// # Returns
/// Byte length of the current result buffer.
#[cfg_attr(target_family = "wasm", unsafe(no_mangle))]
#[must_use]
pub extern "C" fn passglass_result_len() -> usize {
    olang_fe_response_len()
}

/// Returns the pointer to the most recent UTF-8 JSON response produced by [`olang_fe_run_json_ptr`].
///
/// # Returns
/// Read-only byte pointer into linear memory valid until the next [`olang_fe_run_json_ptr`] call.
#[cfg_attr(target_family = "wasm", unsafe(no_mangle))]
#[must_use]
pub extern "C" fn olang_fe_response_ptr() -> *const u8 {
    lock_arena().last_response.as_ptr()
}

/// Returns the byte length of the most recent UTF-8 JSON response produced by [`olang_fe_run_json_ptr`].
///
/// # Returns
/// Byte length of the current response buffer.
#[cfg_attr(target_family = "wasm", unsafe(no_mangle))]
#[must_use]
pub extern "C" fn olang_fe_response_len() -> usize {
    lock_arena().last_response.len()
}

/// Safely copies `src` into a tracked [`olang_fe_alloc`] buffer for host-side Rust unit tests.
///
/// # Arguments
/// * `ptr` - Base pointer returned by [`olang_fe_alloc`].
/// * `src` - Payload bytes to copy into the beginning of `ptr`.
///
/// # Returns
/// `true` if `ptr` is a live allocation with capacity `>= src.len()`, `false` otherwise.
#[must_use]
pub fn olang_fe_write_allocated_slice(ptr: *mut u8, src: &[u8]) -> bool {
    if ptr.is_null() {
        return false;
    }
    let guard = lock_arena();
    let Some(&alloc) = guard.allocations.get(&ptr.addr()) else {
        return false;
    };
    if src.len() > alloc.byte_len {
        return false;
    }
    // SAFETY: `alloc.base_ptr` is a live allocation of `alloc.byte_len >= src.len()` bytes and `guard`
    // prevents concurrent access or deallocation while copying `src`.
    let dst = unsafe { std::slice::from_raw_parts_mut(alloc.base_ptr, src.len()) };
    dst.copy_from_slice(src);
    drop(guard);
    true
}

/// Clones the most recent UTF-8 JSON response buffer from the FFI arena.
///
/// # Returns
/// Owned copy of the current response byte vector.
#[must_use]
pub fn olang_fe_snapshot_last_response() -> Vec<u8> {
    lock_arena().last_response.clone()
}
