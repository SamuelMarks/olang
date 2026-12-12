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
};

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
#[unsafe(no_mangle)]
#[must_use]
pub const extern "C" fn olang_fe_version_ptr() -> *const u8 {
    FRONTEND_WASM_VERSION.as_ptr()
}

/// Returns the byte length of [`FRONTEND_WASM_VERSION`].
///
/// # Returns
/// UTF-8 byte count of [`FRONTEND_WASM_VERSION`].
#[unsafe(no_mangle)]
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
#[unsafe(no_mangle)]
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
#[unsafe(no_mangle)]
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
#[unsafe(no_mangle)]
pub extern "C" fn olang_fe_run_json_ptr(ptr: *const u8, byte_len: usize) -> usize {
    let copied_request = if ptr.is_null() {
        None
    } else {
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
    };

    let response_json = copied_request.map_or_else(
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

    let response_bytes = response_json.into_bytes();
    let len = response_bytes.len();
    lock_arena().last_response = response_bytes;
    len
}

/// Returns the pointer to the most recent UTF-8 JSON response produced by [`olang_fe_run_json_ptr`].
///
/// # Returns
/// Read-only byte pointer into linear memory valid until the next [`olang_fe_run_json_ptr`] call.
#[unsafe(no_mangle)]
#[must_use]
pub extern "C" fn olang_fe_response_ptr() -> *const u8 {
    lock_arena().last_response.as_ptr()
}

/// Returns the byte length of the most recent UTF-8 JSON response produced by [`olang_fe_run_json_ptr`].
///
/// # Returns
/// Byte length of the current response buffer.
#[unsafe(no_mangle)]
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
