// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Clean-room `<caml/*.h>` and `@olang_rt_*` C FFI ABI surface for `olang-rt`.
//!
//! Exports every `CAMLextern` entrypoint declared across `<caml/domain_state.h>`,
//! `<caml/mlvalues.h>`, `<caml/memory.h>`, `<caml/alloc.h>`, `<caml/fail.h>`,
//! `<caml/callback.h>`, `<caml/custom.h>`, `<caml/threads.h>`, and `<caml/bigarray.h>`.

use crate::compare::CustomOperations;
use crate::domain::{AbiPtr64, CamlDomainState, CamlRootsBlock, DomainExecMode};
use crate::value::RuntimeValue;
use olang_types::ocaml_abi::OcamlInt63;
use std::ffi::{CStr, c_char, c_void};
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Dense domain bitmask, `RetiredMinorArenaPool`, `ThreadDomainContext`, `TlsDomainExitGuard`, and OS TLS/FLS lifecycle.
mod tls_domain;
pub use tls_domain::{
    ArenaPoolCapacity, RetiredMinorArenaPool, alloc_dense_domain_index_from_mask,
    free_dense_domain_index_in_mask,
};
use tls_domain::{
    ThreadDomainContext, active_thread_domain_count, is_any_domain_young_block, tls_get_domain_ctx,
};
#[cfg(any(not(target_family = "wasm"), olang_wasm_threads))]
use tls_domain::{allocate_fresh_domain_id, detach_current_thread_domain};
/// `GlobalFfiInner`, `GlobalFfiRuntime`, bootstrap global roots, OS stack geometry, `ScopedMutatorEntry`, and `with_thread_domain`.
mod global_runtime;
#[cfg(any(not(target_family = "wasm"), olang_wasm_threads))]
use global_runtime::attach_thread_domain_with_id;
#[cfg(not(target_family = "wasm"))]
use global_runtime::with_gc_roots_frametables_and_inner;
use global_runtime::{
    GlobalFfiInner, ScopedMutatorEntry, clear_all_domains_signal_interrupt,
    emit_live_domain_lifecycle_if_active, emit_live_major_heap_counters_if_active,
    emit_live_runtime_counter_if_active, emit_live_runtime_phase_if_active,
    ensure_bigarray_custom_ops_registered, ensure_runtime_events_mmap_configured,
    ensure_thread_domain_ctx_ptr, ensure_thread_domain_ptr, global_runtime,
    interrupt_single_eligible_domain_for_signal, poll_current_domain_stw_if_attached,
    query_os_thread_stack_geometry, with_all_thread_domains, with_channel_mut, with_channels_read,
    with_channels_write, with_frametables_write, with_gc_roots_and_frametables,
    with_gc_roots_frametables_and_inner_no_poll, with_global_inner, with_global_inner_no_poll,
    with_global_roots_write, with_live_stw_thread_domains, with_thread_domain,
};
pub use global_runtime::{
    caml_callback, caml_callback2, caml_callback3, caml_callbackN, has_dirty_direct_shr_flag,
    has_inline_method_caches_flag,
};
/// `ActiveExnTrap`, `PooledExnTrap`, exception slot normalization, `install_exn_trap_leaf`, named registry, and `caml_raise*`.
mod exn_traps;
#[cfg(not(target_family = "wasm"))]
use exn_traps::try_pop_active_exn_trap_for_fault;
use exn_traps::{
    ActiveExnTrap, PooledExnTrap, acquire_pooled_exn_trap_raw, alloc_exn_packet_with_slot,
    catch_caml_exception_in_trap, catch_caml_exception_raw, normalize_exn_slot,
    or_raise_invalid_arg, raise_caml_value, raise_caml_value_preserving_backtrace,
    raise_invalid_arg_err, raise_raw_bucket_noreturn, recycle_pooled_exn_trap_raw,
    register_named_value_rust,
};
pub use exn_traps::{
    alloc_exn_packet_named, caml_array_bound_error, caml_callback_exn, caml_callback2_exn,
    caml_callback3_exn, caml_callbackN_exn, caml_failwith, caml_invalid_argument, caml_named_value,
    caml_raise, caml_raise_constant, caml_raise_end_of_file, caml_raise_not_found,
    caml_raise_out_of_memory, caml_raise_stack_overflow, caml_raise_sys_error, caml_raise_with_arg,
    caml_raise_with_string, caml_raise_zero_divide, caml_register_named_value,
    catch_caml_exception, raise_named_with_rust_str,
};
/// `AllocTarget`, `caml_alloc_small`, `alloc_block_with_fill`, generational/SATB write barriers, and GC trigger entrypoints.
mod alloc_and_barriers;
use alloc_and_barriers::{
    AllocTarget, alloc_block_internal, alloc_block_with_fill_or_raise, alloc_custom_internal,
    maybe_trigger_auto_major_at_safepoint,
};
pub use alloc_and_barriers::{
    caml_alloc, caml_alloc_float_array, caml_alloc_initialized_string, caml_alloc_shr,
    caml_alloc_small, caml_alloc_some, caml_alloc_string, caml_alloc_tuple, caml_copy_double,
    caml_copy_int32, caml_copy_int64, caml_copy_nativeint, caml_copy_string, caml_initialize,
    caml_modify, caml_modify_generational_global_root, caml_register_generational_global_root,
    caml_register_global_root, caml_remove_generational_global_root, caml_remove_global_root,
    olang_rt_shade_old_if_marking, promote_current_domain_minor, shade_old_value_if_marking,
};

use tls_domain::{
    DomainExitToken, active_nursery_spans, detach_domain_by_token, tls_clear_domain_ctx,
    tls_set_domain_ctx,
};

/// Native frame-pointer callstack walker, raw backtrace storage, and `Printexc` slot resolution.
///
pub mod backtrace;

/// `<caml/bigarray.h>` descriptors, `OSEC-2026-22` checked byte sizing, and `caml_ba_*` exports.
///
pub mod bigarray;

/// Extended `<caml/*.h>` C FFI ABI symbols (`caml_alloc_1..9`, `boxroot` domain hooks, `caml_callback*_res`, `uerror`, etc.).
///
pub mod c_abi_ext;
pub use c_abi_ext::*;

/// Multicore `Domain`/`DLS`/`Mutex`/`Condition`, `Lazy`/`Weak`/`Ephemeron`/`Gc`, and native stack root scanning.
pub(super) mod concurrency_and_gc;

/// Native hardware-coroutine fiber engine and reusable [`fiber_engine::FiberStackPool`] for `Effect` handlers.
///
pub mod fiber_engine;

/// Statistical memory profiler (`Gc.Memprof`), `Gc.control` state, and retired domain counters.
///
pub mod memprof;

/// IEEE-754 `Float` (`erf`, `erfc`, `frexp`, `nextafter`, `f16`/`f32`) and boxed `Int*` primitives.
///
pub mod numeric_prims;

/// Program entry (`@olang_rt_run_main`), `Sys.argv`, frametables, uncaught exceptions, and `Stdlib` primitives.
///
pub mod program_entry;

/// Compiler-lowered `@olang_rt_*` entrypoints and `Compare`/`Marshal`/`Runtime_events` C primitives.
///
pub mod runtime_ops;

/// Asynchronous POSIX signals (`caml_install_signal_handler`), pending bitmask, and safepoint delivery.
///
pub mod signals;

/// OCaml 5 domain-multiplexed system threads (`Thread` / `systhreads`).
///
pub mod systhreads;

/// POSIX/cross-platform `Unix` syscalls, `CamlinternalOO`, `CamlinternalMod`, and `Dynlink` primitives.
///
pub mod unix_ops;

/// Uniform 64-bit signed OCaml `value` / `intnat` ABI word across native 64-bit and WebAssembly targets.
pub type CamlValue = i64;

/// Uniform 64-bit unsigned OCaml `mlsize_t` / `uintnat` ABI word across native 64-bit and WebAssembly targets.
pub type CamlSize = u64;

/// Exception result tag bit (`0b10`) matching `<caml/callback.h>` `Make_exception_result`.
pub const EXCEPTION_RESULT_TAG: CamlValue = 2;

/// Stack-first buffer storing up to `N` `Copy` elements inline on the stack with zero heap
/// allocation and spilling into a `Vec<T>` only when capacity exceeds `N`.
#[derive(Debug)]
pub struct StackFirstBuf<T: Copy, const N: usize> {
    /// Inline stack storage used while `spill.is_empty()`.
    inline: [T; N],
    /// Number of valid elements in `inline` when `spill.is_empty()`.
    inline_len: usize,
    /// Heap overflow storage (`capacity == 0` while `<= N` elements have been pushed).
    spill: Vec<T>,
}

impl<T: Copy, const N: usize> StackFirstBuf<T, N> {
    /// Creates an empty [`StackFirstBuf`] seeded with `init` for unused inline slots (`0` heap allocations).
    ///
    /// # Arguments
    /// * `init` - Placeholder value filling uninitialized inline stack slots.
    ///
    /// # Returns
    /// Empty [`StackFirstBuf`].
    #[must_use]
    pub const fn new(init: T) -> Self {
        Self {
            inline: [init; N],
            inline_len: 0,
            spill: Vec::new(),
        }
    }

    /// Appends `value` inline when below `N` or spills onto the heap when capacity `N` is exceeded.
    ///
    /// # Arguments
    /// * `value` - Element to append.
    pub fn push(&mut self, value: T) {
        if !self.spill.is_empty() {
            self.spill.push(value);
            return;
        }
        if let Some(slot) = self.inline.get_mut(self.inline_len) {
            *slot = value;
            self.inline_len = self.inline_len.saturating_add(1);
            return;
        }
        self.spill.reserve(N.saturating_add(4));
        self.spill.extend_from_slice(&self.inline);
        self.spill.push(value);
    }

    /// Appends all elements from `values`.
    ///
    /// # Arguments
    /// * `values` - Slice of elements to append in order.
    pub fn extend_slice(&mut self, values: &[T]) {
        for &v in values {
            self.push(v);
        }
    }

    /// Returns `true` if elements have spilled from the inline stack array onto `Vec<T>`.
    ///
    /// # Returns
    /// `true` when heap-spilled.
    #[must_use]
    pub const fn is_spilled(&self) -> bool {
        !self.spill.is_empty()
    }

    /// Returns the number of stored elements.
    ///
    /// # Returns
    /// Element count.
    #[must_use]
    pub const fn len(&self) -> usize {
        if self.spill.is_empty() {
            self.inline_len
        } else {
            self.spill.len()
        }
    }

    /// Returns `true` when zero elements are stored.
    ///
    /// # Returns
    /// `true` when `len() == 0`.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Borrows all stored elements as a contiguous immutable slice.
    ///
    /// # Returns
    /// Immutable slice `&[T]`.
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        if self.spill.is_empty() {
            self.inline.get(..self.inline_len).unwrap_or(&[])
        } else {
            &self.spill
        }
    }

    /// Borrows all stored elements as a contiguous mutable slice.
    ///
    /// # Returns
    /// Mutable slice `&mut [T]`.
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.spill.is_empty() {
            let len = self.inline_len;
            self.inline.get_mut(..len).unwrap_or(&mut [])
        } else {
            &mut self.spill
        }
    }
}

/// Writes `words` sequentially into the payload words of a freshly allocated `blk`.
///
/// # Arguments
/// * `blk` - Freshly allocated heap block [`RuntimeValue`].
/// * `words` - Payload words (`len <= wosize`).
///
/// # Safety
/// Caller must ensure `blk` is a valid writable heap block with at least `words.len()` payload words.
pub unsafe fn write_block_words_unchecked(blk: RuntimeValue, words: &[u64]) {
    let ptr = ptr::with_exposed_provenance_mut::<u64>(usize::try_from(blk.raw()).unwrap_or(0));
    for (idx, &w) in words.iter().enumerate() {
        // SAFETY: Caller guarantees `idx < wosize` on `blk`.
        unsafe { ptr.add(idx).write(w) };
    }
}

/// Converts a [`RuntimeValue`] to a 64-bit C `value` ([`CamlValue`]).
///
/// # Arguments
/// * `v` - Source [`RuntimeValue`].
///
/// # Returns
/// Equivalent 64-bit C `value` ([`CamlValue`]).
#[must_use]
pub const fn to_c_val(v: RuntimeValue) -> CamlValue {
    v.raw().cast_signed()
}

/// Converts a 64-bit C `value` ([`CamlValue`]) to a [`RuntimeValue`].
///
/// # Arguments
/// * `v` - Raw 64-bit C `value` ([`CamlValue`]).
///
/// # Returns
/// Equivalent [`RuntimeValue`].
#[must_use]
pub const fn from_c_val(v: CamlValue) -> RuntimeValue {
    RuntimeValue::from_raw(v.cast_unsigned())
}

/// Reads a NUL-terminated C string (`NULL` treated as `""`).
///
/// # Arguments
/// * `ptr` - Nullable C string pointer.
///
/// # Returns
/// Borrowed byte slice excluding trailing NUL.
///
/// # Safety
/// Caller must pass `NULL` or a valid NUL-terminated C string.
pub(super) const unsafe fn c_str_bytes<'a>(ptr: *const c_char) -> &'a [u8] {
    if ptr.is_null() {
        b""
    } else {
        // SAFETY: Caller guarantees `ptr` is a NUL-terminated C string.
        unsafe { CStr::from_ptr(ptr).to_bytes() }
    }
}

/// Returns the calling thread's `struct caml_domain_state *` (`<caml/domain_state.h>`).
///
/// # Returns
/// Non-null `*mut CamlDomainState` for the executing thread.
///
/// # Safety
/// Safe to invoke from any OCaml mutator or C FFI thread; returned pointer remains valid
/// until thread exit.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_domain_state_ptr() -> *mut CamlDomainState {
    ensure_thread_domain_ptr()
}

/// Returns the calling thread's `struct caml_domain_state *`, or `NULL` on unattached foreign C
/// threads without lazily attaching a domain (`<caml/domain_state.h>` `Caml_state_opt`).
///
/// # Returns
/// Attached `*mut CamlDomainState`, or `NULL` if the calling OS thread is not attached.
///
/// # Safety
/// Safe to invoke from any attached or unattached OS thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_domain_state_opt_ptr() -> *mut CamlDomainState {
    let raw = tls_get_domain_ctx();
    if raw.is_null() {
        ptr::null_mut()
    } else {
        // SAFETY: `raw` points to the calling thread's live `ThreadDomainContext`.
        unsafe { &raw mut *(*raw).state }
    }
}

/// Returns `&Caml_state->local_roots` (`<caml/memory.h>` `CAMLparam*` / `CAMLlocal*`).
///
/// # Returns
/// Non-null `*mut AbiPtr64<CamlRootsBlock>`.
///
/// # Safety
/// Returned pointer addresses the calling thread's TLS `CamlDomainState::local_roots` field.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_local_roots_ptr() -> *mut AbiPtr64<CamlRootsBlock> {
    let ds = ensure_thread_domain_ptr();
    // SAFETY: `ds` is non-null and valid on the current thread.
    unsafe { &raw mut (*ds).local_roots }
}

/// Computes the exact byte length of `String_tag` block `s` (`<caml/mlvalues.h>`).
///
/// # Arguments
/// * `s` - OCaml `String_tag` `value`.
///
/// # Returns
/// Byte length excluding padding and trailing NUL byte.
///
/// # Safety
/// Caller must pass a live `String_tag` heap block `s`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_string_length(s: CamlValue) -> CamlSize {
    let v = from_c_val(s);
    // SAFETY: Caller guarantees `s` is a live `String_tag` block.
    u64::try_from(or_raise_invalid_arg(unsafe { v.string_len() })).unwrap_or(0)
}

/// Initializes the `olang-rt` domain state, populates `Sys.argv` from `argv` (when non-null), and
/// invokes any registered `@__olang_linked_units_init` hook (`<caml/callback.h>`).
///
/// # Arguments
/// * `argv` - Optional NUL-pointer-terminated C argument vector (`NULL` preserves existing `Sys.argv`).
///
/// # Safety
/// Caller must pass `NULL` or a NUL-pointer-terminated array of NUL-terminated C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_startup(argv: *mut *mut c_char) {
    program_entry::olang_rt_enable_all_subsystems();
    // SAFETY: Caller upholds the `argv` NUL-terminated vector contract.
    unsafe { startup_with_argv_and_hooks(argv) };
}

/// Legacy alias for [`caml_startup`] (`<caml/callback.h>`).
///
/// # Arguments
/// * `argv` - Optional NUL-pointer-terminated C argument vector.
///
/// # Safety
/// Same contract as [`caml_startup`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_main(argv: *mut *mut c_char) {
    // SAFETY: Direct alias for `caml_startup`.
    unsafe { caml_startup(argv) };
}

/// Allocates a `Custom_tag` block with `size` payload bytes and GC pacing `mem`/`max` (`<caml/custom.h>`).
///
/// # Arguments
/// * `ops` - Non-null `*const CustomOperations`.
/// * `size` - Inline payload byte size.
/// * `mem` - Dependent off-heap memory bytes.
/// * `max` - Off-heap threshold (unused beyond proportional pacing).
///
/// # Returns
/// Newly allocated `Custom_tag` `value`.
///
/// # Safety
/// Caller must pass a valid static/long-lived `*const CustomOperations`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_alloc_custom(
    ops: *const CustomOperations,
    size: CamlSize,
    mem: CamlSize,
    max: CamlSize,
) -> CamlValue {
    let _ = max;
    let sz_usize = usize::try_from(size).unwrap_or(usize::MAX);
    let mem_usize = usize::try_from(mem).unwrap_or(usize::MAX);
    let rv = fiber_engine::run_on_domain_c_stack(|| {
        or_raise_invalid_arg(alloc_custom_internal(ops, sz_usize, mem_usize))
    });
    to_c_val(rv)
}

/// Allocates a `Custom_tag` block tracking `mem` off-heap bytes (`<caml/custom.h>`).
///
/// # Arguments
/// * `ops` - Non-null `*const CustomOperations`.
/// * `size` - Inline payload byte size.
/// * `mem` - Dependent off-heap memory bytes.
///
/// # Returns
/// Newly allocated `Custom_tag` `value`.
///
/// # Safety
/// Caller must pass a valid static/long-lived `*const CustomOperations`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_alloc_custom_mem(
    ops: *const CustomOperations,
    size: CamlSize,
    mem: CamlSize,
) -> CamlValue {
    let sz_usize = usize::try_from(size).unwrap_or(usize::MAX);
    let mem_usize = usize::try_from(mem).unwrap_or(usize::MAX);
    let rv = fiber_engine::run_on_domain_c_stack(|| {
        or_raise_invalid_arg(alloc_custom_internal(ops, sz_usize, mem_usize))
    });
    to_c_val(rv)
}

/// Registers a `custom_operations` table for `Marshal` lookup by `ops->identifier` (`<caml/custom.h>`).
///
/// # Arguments
/// * `ops` - Custom operations descriptor with non-null `identifier`.
///
/// # Safety
/// Caller must pass `NULL` or a static `*const CustomOperations` with valid NUL-terminated `identifier`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_register_custom_operations(ops: *const CustomOperations) {
    if ops.is_null() {
        return;
    }
    // SAFETY: `ops` was checked non-null.
    let id_ptr = unsafe { (*ops).identifier };
    if id_ptr.is_null() {
        return;
    }
    // SAFETY: `ops` is a valid static `CustomOperations` table with NUL-terminated `identifier`.
    unsafe { crate::marshal::register_custom_operations_table(ops) };
    // SAFETY: `id_ptr` is a valid NUL-terminated C string.
    let id = unsafe { c_str_bytes(id_ptr) }.to_vec();
    with_global_inner(|guard| {
        guard.custom_ops.insert(id, ops.addr());
    });
}

/// Releases the current domain's mutator participation for blocking C calls (`<caml/threads.h>`).
///
/// # Safety
/// Caller must not dereference or allocate OCaml heap blocks until `caml_acquire_runtime_system`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_release_runtime_system() {
    invoke_domain_external_unlock_hook();
    let sp_anchor: u64 = 0;
    let sp = (&raw const sp_anchor).addr();
    if systhreads::try_systhread_release_domain(sp) {
        return;
    }
    let bounds =
        with_thread_domain(|tctx| tctx.hw_fibers.active_fiber_stack_bounds().unwrap_or((0, 0)));
    let (eff_sp, mc_opt) = crate::arch::capture_blocking_caller_paused_context(sp, bounds);
    let dom = with_thread_domain(|tctx| {
        let prev_blk_sp = tctx.blocking_paused_sp.swap(0, Ordering::AcqRel);
        crate::arch::remove_paused_context_for_sp(prev_blk_sp);
        let rec_sp = crate::arch::record_optional_paused_context_for_sp(eff_sp, mc_opt);
        tctx.blocking_paused_sp.store(rec_sp, Ordering::Release);
        tctx.last_safepoint_sp.store(eff_sp, Ordering::Release);
        tctx.state.domain_id_typed()
    });
    let _ = global_runtime().stw.enter_blocking_section(dom);
}

/// Re-acquires the current domain's mutator participation after a blocking C call (`<caml/threads.h>`).
///
/// # Safety
/// Must pair with a prior `caml_release_runtime_system` / `caml_enter_blocking_section` on this thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_acquire_runtime_system() {
    if systhreads::try_systhread_acquire_domain() {
        invoke_domain_external_lock_hook();
        signals::poll_and_deliver_pending_signals();
        return;
    }
    let ds = ensure_thread_domain_ptr();
    // SAFETY: `ds` is valid on the calling thread.
    let dom = unsafe { (*ds).domain_id_typed() };
    let _ = global_runtime().stw.leave_blocking_section(dom);
    with_thread_domain(|tctx| {
        let prev_blk_sp = tctx.blocking_paused_sp.swap(0, Ordering::AcqRel);
        crate::arch::remove_paused_context_for_sp(prev_blk_sp);
    });
    invoke_domain_external_lock_hook();
    signals::poll_and_deliver_pending_signals();
}

/// Legacy alias for [`caml_release_runtime_system`] (`<caml/threads.h>`).
///
/// # Safety
/// Same contract as [`caml_release_runtime_system`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_enter_blocking_section() {
    // SAFETY: Direct alias.
    unsafe { caml_release_runtime_system() };
}

/// Legacy alias for [`caml_acquire_runtime_system`] (`<caml/threads.h>`).
///
/// # Safety
/// Same contract as [`caml_acquire_runtime_system`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_leave_blocking_section() {
    // SAFETY: Direct alias.
    unsafe { caml_acquire_runtime_system() };
}

/// Attaches a foreign C thread to an OCaml domain slot (`<caml/threads.h>`).
///
/// Newly registered foreign C threads begin in `BlockingSection` mode (matching OCaml 5
/// `<caml/threads.h>`) so foreign C threads do not block Major GC until `caml_acquire_runtime_system`.
///
/// # Returns
/// `1` on success, `0` on allocation failure.
///
/// # Safety
/// Safe to invoke from any foreign POSIX thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_c_thread_register() -> i32 {
    let was_unattached = tls_get_domain_ctx().is_null();
    let _ = ensure_thread_domain_ptr();
    if was_unattached {
        let sp_anchor: u64 = 0;
        let fallback_sp = (&raw const sp_anchor).addr();
        let dom = with_thread_domain(|tctx| {
            let (_, top_sp) = tctx
                .hw_fibers
                .active_fiber_stack_bounds()
                .unwrap_or((0, fallback_sp));
            tctx.last_safepoint_sp.store(top_sp, Ordering::Release);
            tctx.state.domain_id_typed()
        });
        let _ = global_runtime().stw.enter_blocking_section(dom);
    }
    1
}

/// Detaches a foreign C thread previously registered via [`caml_c_thread_register`] (`<caml/threads.h>`).
///
/// # Returns
/// `1` if a domain context was detached, `0` if none was attached.
///
/// # Safety
/// Caller must hold no unrooted OCaml pointers into the thread's minor arena.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_c_thread_unregister() -> i32 {
    let raw = tls_get_domain_ctx();
    if raw.is_null() {
        return 0;
    }
    // SAFETY: `raw` is the calling thread's live `ThreadDomainContext`.
    let dom = unsafe { (*raw).state.domain_id_typed() };
    let stw = &global_runtime().stw;
    if stw.domain_mode(dom).ok() == Some(DomainExecMode::BlockingSection) {
        let _ = stw.leave_blocking_section(dom);
    }
    let sp_anchor: u64 = 0;
    let caller_sp = (&raw const sp_anchor).addr();
    let actions = with_thread_domain(|tctx| {
        let res = if tctx.state.young_ptr.raw() < tctx.state.young_end.raw()
            || !tctx.remembered.is_empty()
        {
            concurrency_and_gc::promote_domain_minor_auto(tctx, caller_sp)
        } else {
            Ok(Vec::new())
        };
        tctx.state.local_roots = AbiPtr64::null();
        let (_, top_sp) = tctx
            .hw_fibers
            .active_fiber_stack_bounds()
            .unwrap_or((0, caller_sp));
        tctx.last_safepoint_sp.store(top_sp, Ordering::Release);
        res
    });
    let acts = actions.unwrap_or_default();
    if !acts.is_empty() {
        memprof::run_post_minor_memprof_actions(acts);
    }
    systhreads::clear_thread_systhread_binding();
    let token = tls_clear_domain_ctx();
    i32::from(detach_domain_by_token(token))
}

/// Callback action signature invoked by [`caml_scan_roots_hook`] (`<caml/roots.h>` `scanning_action`).
pub type CamlScanningAction =
    unsafe extern "C" fn(opq: *mut c_void, val: CamlValue, slot_ptr: *mut CamlValue);

/// Function pointer type of [`caml_scan_roots_hook`] (`<caml/roots.h>` `scan_roots_hook`).
pub type CamlScanRootsHookFn = unsafe extern "C" fn(
    action: CamlScanningAction,
    fflags: i32,
    fdata: *mut c_void,
    dom_st: *mut CamlDomainState,
);

/// `<caml/roots.h>` flag indicating only young nursery values need scanning during Minor GC (`1`).
pub const CAML_SCANNING_ONLY_YOUNG_VALUES: i32 = 1;

/// `<caml/roots.h>` flag indicating only stack frames modified since the last scan need scanning (`2`).
pub const CAML_SCANNING_ONLY_RECENT_FRAMES: i32 = 2;

/// C-ABI-transparent atomic function-pointer cell backing [`caml_scan_roots_hook`] (`<caml/roots.h>`).
#[repr(transparent)]
pub struct ScanRootsHookCell(
    /// Raw function address (`0` when `NULL`).
    AtomicUsize,
);

impl ScanRootsHookCell {
    /// Creates a `NULL`-initialized [`ScanRootsHookCell`].
    ///
    /// # Returns
    /// Zeroed hook cell.
    #[must_use]
    pub const fn new() -> Self {
        Self(AtomicUsize::new(0))
    }

    /// Atomically installs `hook` (`None` clears to `NULL`) and returns the previous hook address.
    ///
    /// # Arguments
    /// * `hook` - Optional [`CamlScanRootsHookFn`] callback.
    ///
    /// # Returns
    /// Previous raw hook address (`0` if previously `NULL`).
    pub fn store_hook(&self, hook: Option<CamlScanRootsHookFn>) -> usize {
        let addr = hook.map_or(0_usize, |f| {
            const { assert!(size_of::<CamlScanRootsHookFn>() == size_of::<usize>()) };
            // SAFETY: Thin `extern "C" fn` pointer has `usize` representation.
            unsafe { ptr::from_ref(&f).cast::<usize>().read() }
        });
        self.0.swap(addr, Ordering::AcqRel)
    }

    /// Loads the currently installed hook function address (`0` if `NULL`).
    ///
    /// # Returns
    /// Raw hook function address.
    #[must_use]
    pub fn load_addr(&self) -> usize {
        self.0.load(Ordering::Acquire)
    }
}

impl Default for ScanRootsHookCell {
    fn default() -> Self {
        Self::new()
    }
}

/// Global custom root-scanning hook chain exported for `<caml/roots.h>` C extensions.
#[unsafe(no_mangle)]
pub static caml_scan_roots_hook: ScanRootsHookCell = ScanRootsHookCell::new();

/// Trampoline `scanning_action` appending C-reported `value *` root slots into a `Vec<*mut u64>`.
///
/// # Arguments
/// * `opq` - Non-null `*mut Vec<*mut u64>` accumulator passed as `fdata`.
/// * `_val` - Current `value` stored at `*slot_ptr`.
/// * `slot_ptr` - Non-null writable `value *` root slot.
///
/// # Safety
/// `opq` must point to a valid `Vec<*mut u64>` for the duration of [`collect_scan_roots_hook_slots`].
unsafe extern "C" fn push_scanned_root_slot(
    opq: *mut c_void,
    _val: CamlValue,
    slot_ptr: *mut CamlValue,
) {
    if !opq.is_null() && !slot_ptr.is_null() {
        let vec_ptr = opq.cast::<Vec<*mut u64>>();
        // SAFETY: `opq` was created from `&raw mut *out` inside `collect_scan_roots_hook_slots`.
        unsafe { (*vec_ptr).push(slot_ptr.cast::<u64>()) };
    }
}

/// Invokes [`caml_scan_roots_hook`] (when non-null) for `dom_st`, appending reported `*mut u64` slots to `out`.
///
/// # Arguments
/// * `fflags` - `CAML_SCANNING_ONLY_YOUNG_VALUES` (`1`) for minor GC or `0` for major GC.
/// * `dom_st` - Domain state pointer passed to the C hook.
/// * `out` - Destination root-slot buffer.
pub(crate) fn collect_scan_roots_hook_slots(
    fflags: i32,
    dom_st: *mut CamlDomainState,
    out: &mut Vec<*mut u64>,
) {
    let addr = caml_scan_roots_hook.load_addr();
    if addr == 0 {
        return;
    }
    const { assert!(size_of::<CamlScanRootsHookFn>() == size_of::<usize>()) };
    // SAFETY: Non-zero `addr` was written by C or `ScanRootsHookCell::store_hook` as a `CamlScanRootsHookFn`.
    let hook_fn: CamlScanRootsHookFn =
        unsafe { ptr::from_ref(&addr).cast::<CamlScanRootsHookFn>().read() };
    let opq = ptr::from_mut::<Vec<*mut u64>>(out).cast::<c_void>();
    // SAFETY: Invoking installed `<caml/roots.h>` hook with valid accumulator `opq` and `dom_st`.
    unsafe { hook_fn(push_scanned_root_slot, fflags, opq, dom_st) };
}

/// Allocates `sz` off-heap C heap bytes without raising (`<caml/memory.h>` `caml_stat_alloc_noexc`).
///
/// # Arguments
/// * `sz` - Requested byte size (`0` allocates a minimal 1-byte block matching `malloc(1)`).
///
/// # Returns
/// Non-null `*mut c_void` on success, or `NULL` on OOM.
///
/// # Safety
/// Returned pointer must be released via [`caml_stat_free`] or resized via [`caml_stat_resize_noexc`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_stat_alloc_noexc(sz: CamlSize) -> *mut c_void {
    let Ok(signed_len) = isize::try_from(sz) else {
        return ptr::null_mut();
    };
    let bytes = signed_len.cast_unsigned();
    #[cfg(unix)]
    {
        // SAFETY: `libc::malloc` is thread-safe for any positive allocation size.
        unsafe { libc::malloc(bytes.max(1)) }
    }
    #[cfg(windows)]
    {
        unsafe extern "C" {
            fn malloc(size: usize) -> *mut c_void;
        }
        // SAFETY: CRT `malloc` is thread-safe for any positive allocation size.
        unsafe { malloc(bytes.max(1)) }
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = bytes;
        ptr::null_mut()
    }
}

/// Allocates `sz` off-heap bytes or raises OCaml `Out_of_memory` on failure (`<caml/memory.h>`).
///
/// # Arguments
/// * `sz` - Requested byte count.
///
/// # Returns
/// Non-null `*mut c_void`.
///
/// # Safety
/// Must be called on an attached domain inside an active exception trap if OOM can occur.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_stat_alloc(sz: CamlSize) -> *mut c_void {
    // SAFETY: Delegating to `caml_stat_alloc_noexc`.
    let p = unsafe { caml_stat_alloc_noexc(sz) };
    if p.is_null() {
        // SAFETY: Raising `Out_of_memory` across active trap.
        unsafe { caml_raise_out_of_memory() };
    }
    p
}

/// Releases an off-heap block previously allocated by `caml_stat_alloc*` (`<caml/memory.h>`).
///
/// # Arguments
/// * `block` - Pointer returned by `caml_stat_alloc*` / `caml_stat_resize*` (or `NULL`).
///
/// # Safety
/// Caller must guarantee `block` is `NULL` or an unfreed `caml_stat_*` allocation.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_stat_free(block: *mut c_void) {
    if !block.is_null() {
        #[cfg(unix)]
        // SAFETY: Caller guarantees `block` came from `caml_stat_alloc*` (`libc::malloc`/`realloc`).
        unsafe {
            libc::free(block);
        }
        #[cfg(windows)]
        {
            unsafe extern "C" {
                fn free(p: *mut c_void);
            }
            // SAFETY: Caller guarantees `block` came from CRT `malloc`/`realloc`.
            unsafe {
                free(block);
            }
        }
        #[cfg(not(any(unix, windows)))]
        core::sync::atomic::compiler_fence(Ordering::SeqCst);
    }
}

/// Resizes an off-heap `caml_stat_alloc*` block without raising (`<caml/memory.h>`).
///
/// # Arguments
/// * `block` - Existing `caml_stat_*` pointer (or `NULL`).
/// * `sz` - New byte size.
///
/// # Returns
/// Resized `*mut c_void`, or `NULL` on OOM (leaving `block` intact).
///
/// # Safety
/// Caller must pass `NULL` or a live `caml_stat_*` pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_stat_resize_noexc(block: *mut c_void, sz: CamlSize) -> *mut c_void {
    let Ok(signed_len) = isize::try_from(sz) else {
        return ptr::null_mut();
    };
    let bytes = signed_len.cast_unsigned();
    #[cfg(unix)]
    {
        // SAFETY: `block` is `NULL` or a live `libc::malloc` pointer.
        unsafe { libc::realloc(block, bytes.max(1)) }
    }
    #[cfg(windows)]
    {
        unsafe extern "C" {
            fn realloc(p: *mut c_void, size: usize) -> *mut c_void;
        }
        // SAFETY: `block` is `NULL` or a live CRT `malloc` pointer.
        unsafe { realloc(block, bytes.max(1)) }
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (block, bytes);
        ptr::null_mut()
    }
}

/// Resizes an off-heap `caml_stat_alloc*` block or raises `Out_of_memory` (`<caml/memory.h>`).
///
/// # Arguments
/// * `block` - Existing `caml_stat_*` pointer (or `NULL`).
/// * `sz` - New byte size.
///
/// # Returns
/// Non-null resized `*mut c_void`.
///
/// # Safety
/// Caller must pass `NULL` or a live `caml_stat_*` pointer inside an active exception trap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_stat_resize(block: *mut c_void, sz: CamlSize) -> *mut c_void {
    // SAFETY: Delegating to `caml_stat_resize_noexc`.
    let p = unsafe { caml_stat_resize_noexc(block, sz) };
    if p.is_null() {
        // SAFETY: Raising `Out_of_memory` across active trap.
        unsafe { caml_raise_out_of_memory() };
    }
    p
}

/// Duplicates NUL-terminated C string `s` into a `caml_stat_alloc` buffer (`<caml/memory.h>`).
///
/// # Arguments
/// * `s` - NUL-terminated C string (`NULL` duplicates `""`).
///
/// # Returns
/// Newly allocated NUL-terminated `*mut c_char` (freeable with [`caml_stat_free`]).
///
/// # Safety
/// Caller must pass `NULL` or a valid NUL-terminated C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_stat_strdup(s: *const c_char) -> *mut c_char {
    // SAFETY: `s` is `NULL` or NUL-terminated per contract.
    let bytes = unsafe { c_str_bytes(s) };
    let total = u64::try_from(bytes.len().saturating_add(1)).unwrap_or(1);
    // SAFETY: Allocating `bytes.len() + 1` bytes via `caml_stat_alloc`.
    let dst = unsafe { caml_stat_alloc(total) }.cast::<u8>();
    // SAFETY: `dst` has `bytes.len() + 1` writable bytes.
    unsafe {
        if !bytes.is_empty() {
            ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
        }
        dst.add(bytes.len()).write(0);
    }
    dst.cast::<c_char>()
}

/// Extracts an `OcamlInt63` raw `i64` from C `value` `v` (raising `Invalid_argument` if `v` is a block).
///
/// # Arguments
/// * `v` - 64-bit C `value` ([`CamlValue`]).
///
/// # Returns
/// Untagged signed 63-bit integer.
pub(crate) fn untag_c_int(v: CamlValue) -> i64 {
    or_raise_invalid_arg(from_c_val(v).to_int63().map(OcamlInt63::raw))
}
