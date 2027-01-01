// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `ActiveExnTrap`, `PooledExnTrap`, exception slot normalization, `install_exn_trap_leaf`, named registry, and `<caml/fail.h>`.

use crate::arch::{ArchCatchOutcome, MachineContext, arch_restore_context, arch_try_call};
use crate::domain::{AbiPtr64, CamlRootsBlock};
use crate::gc_major::MajorHeap;
use crate::ports::HostMemoryPort;
use crate::value::RuntimeValue;
use olang_error::{OlangError, OlangResult};
use olang_types::ocaml_abi::{BlockTag, PolyVariantTagHash, Wosize};
use olang_types::paths::NonEmptyText;
use std::ffi::c_char;
use std::ptr;
use std::sync::OnceLock;

#[cfg(not(target_family = "wasm"))]
use super::ThreadDomainContext;
use super::global_runtime::BUILTIN_EXN_NAMES;
#[cfg(windows)]
use super::signals;
use super::{
    CamlValue, EXCEPTION_RESULT_TAG, backtrace, c_str_bytes, caml_callback, caml_callback2,
    caml_callback3, caml_callbackN, caml_copy_string, ensure_thread_domain_ptr, fiber_engine,
    from_c_val, global_runtime, program_entry, to_c_val, with_global_inner,
    with_global_roots_write, with_thread_domain, write_block_words_unchecked,
};

/// Stack- or heap-pinned exception trap record linked through `CamlDomainState::exn_handler`.
#[repr(C)]
pub(super) struct ActiveExnTrap {
    /// Saved machine context (`field 0`, passed directly to `arch_try_call` / `olang_rt_arch_setjmp` / `arch_restore_context`).
    pub(super) ctx: MachineContext,
    /// Previous `CamlDomainState::exn_handler` pointer.
    pub(super) prev_exn_handler: AbiPtr64<u8>,
    /// Saved `CamlDomainState::local_roots` head restored on unwind.
    pub(super) saved_local_roots: AbiPtr64<CamlRootsBlock>,
    /// Saved `CamlDomainState::fiber_tail_elig` restored when popping or unwinding across this trap.
    pub(super) saved_fiber_tail_elig: u64,
    /// Optional domain-rooted `*mut u64` slot receiving `bucket_bits` before `olang_rt_arch_setjmp` unwinds.
    pub(super) caught_exn_out: *mut u64,
    /// Non-zero (`1`) iff `raise_raw_bucket_without_backtrace` must recycle this trap box into `trap_pool`.
    pub(super) recycle_on_raise: u8,
}

/// Individually heap-pinned [`ActiveExnTrap`] node cached in [`ThreadDomainContext::trap_pool`].
///
/// Each node owns its own 16-byte-aligned allocation so popped trap frames retain stable addresses
/// while installed on `ds->exn_handler` across nested `try ... with` pushes and pops.
pub(super) struct PooledExnTrap(pub(super) Box<ActiveExnTrap>);

impl ActiveExnTrap {
    /// Returns a zero-initialized [`ActiveExnTrap`] ready for stack or heap pinning.
    ///
    /// # Returns
    /// Zeroed [`ActiveExnTrap`].
    #[must_use]
    pub(super) const fn zeroed() -> Self {
        Self {
            ctx: MachineContext::zeroed(),
            prev_exn_handler: AbiPtr64::null(),
            saved_local_roots: AbiPtr64::null(),
            saved_fiber_tail_elig: 0,
            caught_exn_out: ptr::null_mut(),
            recycle_on_raise: 0,
        }
    }

    /// Allocates a 16-byte-aligned heap-pinned [`ActiveExnTrap`] so `2 KiB` effect fiber frames
    /// avoid placing `304` bytes of trap storage on the coroutine stack.
    ///
    /// # Returns
    /// Heap-pinned `Box<ActiveExnTrap>`.
    #[must_use]
    pub(super) fn zeroed_boxed() -> Box<Self> {
        Box::new(Self::zeroed())
    }
}

// SAFETY: `ActiveExnTrap` pointers belong exclusively to the owning thread's `ThreadDomainContext`.

unsafe impl Send for ActiveExnTrap {}

/// Computes the 31-bit OCaml constructor stamp hash for an exception name (stripping any module prefix).
///
/// # Arguments
/// * `name` - Exception identifier (e.g., `"Not_found"` or `"Unix.Unix_error"`).
///
/// # Returns
/// 31-bit hash widened to `i64`.
fn compute_exn_tag_hash_i64(name: &str) -> i64 {
    let unqualified = name.rsplit('.').next().unwrap_or(name);
    NonEmptyText::new(unqualified).map_or(0, |ne| {
        i64::from(PolyVariantTagHash::from_tag_name(&ne).raw_u31())
    })
}

/// Lazily populates [`BUILTIN_EXN_NAMES`] into [`GlobalFfiRuntime::named_values`](super::global_runtime::GlobalFfiRuntime::named_values) on first lookup.
fn ensure_builtin_exns_registered() {
    static REGISTERED: OnceLock<()> = OnceLock::new();
    let () = *REGISTERED.get_or_init(|| {
        let mut allocated: Vec<(&'static str, CamlValue)> =
            Vec::with_capacity(BUILTIN_EXN_NAMES.len());
        with_global_inner(|inner| {
            let prev_dirty_len = inner.major_heap.dirty_direct_shr_len();
            for name in BUILTIN_EXN_NAMES {
                let oid = compute_exn_tag_hash_i64(name);
                let tag_blk = alloc_exn_constructor(&mut inner.major_heap, name, oid);
                allocated.push((name, to_c_val(tag_blk)));
            }
            inner
                .major_heap
                .truncate_dirty_direct_shr_blocks(prev_dirty_len);
        });
        let rt = global_runtime();
        let mut nv_guard = rt
            .named_values
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (name, raw_val) in allocated {
            nv_guard.entry(String::from(name)).or_insert_with(|| {
                let mut slot = Box::new(raw_val);
                let slot_u64 = (&raw mut *slot).cast::<u64>();
                with_global_roots_write(|roots| {
                    let _ = roots.register_global(slot_u64);
                });
                slot
            });
        }
    });
}

/// Allocates an `Object_tag` (`248`) 2-word extensible exception constructor `[name_str, oid]`.
///
/// # Arguments
/// * `heap` - Target [`MajorHeap`].
/// * `name` - Exception constructor name.
/// * `oid` - Unique generative object ID.
///
/// # Returns
/// Allocated exception constructor [`RuntimeValue`].
fn alloc_exn_constructor(
    heap: &mut MajorHeap<HostMemoryPort>,
    name: &str,
    oid: i64,
) -> RuntimeValue {
    let name_val = heap
        .alloc_string(name.as_bytes())
        .unwrap_or(RuntimeValue::UNIT);
    let blk = Wosize::new(2)
        .and_then(|two| heap.alloc_shr(two, BlockTag::Object, RuntimeValue::UNIT.raw(), None))
        .unwrap_or(RuntimeValue::UNIT);
    let oid_val = RuntimeValue::from_i64_wrapping(oid);
    // SAFETY: `blk` is a freshly allocated 2-word `Object_tag` block.
    unsafe { write_block_words_unchecked(blk, &[name_val.raw(), oid_val.raw()]) };
    blk
}

/// Inserts or updates `(name, raw_val)` in `GlobalFfiRuntime::named_values` and roots new slots in `global_roots`.
///
/// # Arguments
/// * `name` - Registered C callback / exception lookup key.
/// * `raw_val` - 64-bit C `value` ([`CamlValue`]) to store.
fn upsert_named_value_slot(name: &str, raw_val: CamlValue) {
    if name == "__olang_do_at_exit" {
        program_entry::register_at_exit_apply_hook();
    }
    fiber_engine::run_on_domain_c_stack(|| {
        let mut guard = global_runtime()
            .named_values
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(existing) = guard.get_mut(name) {
            **existing = raw_val;
        } else {
            let mut slot = Box::new(raw_val);
            let slot_u64 = (&raw mut *slot).cast::<u64>();
            with_global_roots_write(|roots| {
                let _ = roots.register_global(slot_u64);
            });
            guard.insert(name.to_owned(), slot);
        }
    });
}

/// Registers or updates a named OCaml value in `GlobalFfiRuntime::named_values` (`Callback.register`).
///
/// # Arguments
/// * `name` - Registered C callback lookup key.
/// * `val` - OCaml [`RuntimeValue`] to root and associate with `name`.
pub(super) fn register_named_value_rust(name: &str, val: RuntimeValue) {
    upsert_named_value_slot(name, to_c_val(val));
}

/// Lock-free async-signal-safe helper popping the innermost [`ActiveExnTrap`] from `raw_tctx`
/// and returning its [`MachineContext`] landing pad pointer (`None` when `raw_tctx` or `exn_handler` is null).
///
/// # Arguments
/// * `raw_tctx` - Calling thread's `*mut ThreadDomainContext` from [`tls_get_domain_ctx`](super::tls_get_domain_ctx).
///
/// # Returns
/// `Some(*const MachineContext)` when an active OCaml exception trap was popped, else `None`.
///
/// # Safety
/// Must only be invoked on the OS thread owning `raw_tctx` inside a fault handler or unwind path.
#[cfg(not(target_family = "wasm"))]
pub(super) unsafe fn try_pop_active_exn_trap_for_fault(
    raw_tctx: *mut ThreadDomainContext,
) -> Option<*const MachineContext> {
    if raw_tctx.is_null() {
        return None;
    }
    // SAFETY: `raw_tctx` belongs exclusively to the faulting OS thread.
    unsafe {
        let ds = &raw mut *(*raw_tctx).state;
        let trap_raw = (*ds).exn_handler.raw();
        if trap_raw == 0 {
            return None;
        }
        let trap_addr = usize::try_from(trap_raw).unwrap_or(0);
        let trap_ptr = ptr::with_exposed_provenance::<ActiveExnTrap>(trap_addr);
        (*ds).exn_handler = (*trap_ptr).prev_exn_handler;
        (*ds).local_roots = (*trap_ptr).saved_local_roots;
        (*ds).fiber_tail_elig = (*trap_ptr).saved_fiber_tail_elig;
        Some(&raw const (*trap_ptr).ctx)
    }
}

/// Unwraps `res` or raises OCaml `Invalid_argument(err.to_string())` across the active exception trap.
///
/// Diverging error handler raising `Invalid_argument` from an [`OlangError`].
///
/// # Arguments
/// * `err` - Runtime failure converted into OCaml `Invalid_argument`.
pub(super) fn raise_invalid_arg_err(err: &OlangError) -> ! {
    #[cfg(target_family = "wasm")]
    {
        if let OlangError::RuntimeFault { reason, .. } = err {
            raise_named_with_rust_str("Invalid_argument", reason);
        }
        if let OlangError::InvalidDomainValue { constraint, .. } = err {
            raise_named_with_rust_str("Invalid_argument", constraint);
        }
        if let OlangError::IntegerOutOfRange { bounds, .. } = err {
            raise_named_with_rust_str("Invalid_argument", bounds);
        }
        raise_named_with_rust_str("Invalid_argument", "olang_rt fault")
    }
    #[cfg(not(target_family = "wasm"))]
    {
        raise_named_with_rust_str("Invalid_argument", &err.to_string())
    }
}

/// Unwraps `res` or raises OCaml `Invalid_argument` across the active exception trap.
///
/// # Arguments
/// * `res` - Fallible runtime result.
///
/// # Returns
/// Unwrapped `T` when `Ok`.
pub(super) fn or_raise_invalid_arg<T>(res: OlangResult<T>) -> T {
    match res {
        Ok(val) => val,
        Err(err) => raise_invalid_arg_err(&err),
    }
}

/// Looks up a built-in or user-registered named value in `GlobalFfiRuntime::named_values`.
///
/// # Arguments
/// * `name` - Registered slot key.
///
/// # Returns
/// `Some(val)` if registered, or `None`.
pub(super) fn lookup_named_slot_val(name: &str) -> Option<RuntimeValue> {
    ensure_builtin_exns_registered();
    let guard = global_runtime()
        .named_values
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.get(name).map(|b| from_c_val(**b))
}

/// Looks up or lazily creates and registers the GC-rooted `Object_tag` (`248`) `[name_str, oid]`
/// exception constructor slot for `exn_name` in [`GlobalFfiRuntime::named_values`](super::global_runtime::GlobalFfiRuntime::named_values).
///
/// # Arguments
/// * `exn_name` - Exception constructor identifier (e.g., `"Failure"` or `"Unix.Unix_error"`).
///
/// # Returns
/// 2-word `Object_tag` (`248`) exception constructor [`RuntimeValue`] matching `*caml_named_value(exn_name)`.
pub(super) fn lookup_or_create_named_exn_slot(exn_name: &str) -> RuntimeValue {
    fiber_engine::run_on_domain_c_stack(|| {
        if let Some(existing) = lookup_named_slot_val(exn_name)
            && unsafe { existing.read_header() }.map(|h| h.tag).ok() == Some(BlockTag::Object)
        {
            return existing;
        }
        let oid = compute_exn_tag_hash_i64(exn_name);
        let slot =
            with_global_inner(|inner| alloc_exn_constructor(&mut inner.major_heap, exn_name, oid));
        upsert_named_value_slot(exn_name, to_c_val(slot));
        slot
    })
}

/// Preserves `tag_rv` verbatim when it is an `Object_tag` (`248`) exception constructor slot, or
/// falls back to the canonical `"Exn"` `Object_tag` constructor slot.
///
/// # Arguments
/// * `tag_rv` - Candidate exception constructor [`RuntimeValue`].
///
/// # Returns
/// Valid `Object_tag` (`248`) exception constructor [`RuntimeValue`].
pub(super) fn normalize_exn_slot(tag_rv: RuntimeValue) -> RuntimeValue {
    if unsafe { tag_rv.read_header() }.map(|h| h.tag).ok() == Some(BlockTag::Object) {
        tag_rv
    } else {
        lookup_or_create_named_exn_slot("Exn")
    }
}

/// Allocates a standard upstream OCaml exception value from `slot_rv` and `payload`.
///
/// - When `payload` is empty, returns `slot_rv` directly (`Object_tag = 248`, `[name_str, oo_id]`).
/// - When `payload` is non-empty, allocates a `(1 + payload.len())`-word tag-`0` block
///   `[slot_rv, arg_1, ..., arg_k]`.
///
/// # Arguments
/// * `slot_rv` - `Object_tag` (`248`) exception extension constructor [`RuntimeValue`].
/// * `payload` - Ordered payload `RuntimeValue` words.
///
/// # Returns
/// Standard OCaml exception packet [`RuntimeValue`].
pub(super) fn alloc_exn_packet_with_slot(slot_rv: RuntimeValue, payload: &[u64]) -> RuntimeValue {
    if payload.is_empty() {
        return slot_rv;
    }
    fiber_engine::run_on_domain_c_stack(|| {
        with_global_inner(|inner| {
            let mut words = Vec::with_capacity(payload.len().saturating_add(1));
            words.push(slot_rv.raw());
            words.extend_from_slice(payload);
            let wo = u64::try_from(words.len()).unwrap_or(2);
            let b = Wosize::new(wo)
                .and_then(|w| {
                    inner.major_heap.alloc_shr(
                        w,
                        BlockTag::Structured(0),
                        RuntimeValue::UNIT.raw(),
                        None,
                    )
                })
                .unwrap_or(RuntimeValue::UNIT);
            // SAFETY: `b` is freshly allocated with `words.len()` payload slots.
            unsafe { write_block_words_unchecked(b, &words) };
            b
        })
    })
}

/// Allocates a standard upstream OCaml exception packet for `exn_name`.
///
/// Produces nullary `Object_tag` (`248`) `[name_str, oo_id]` when `payload` is empty, or tag-`0`
/// `[exn_slot, arg_1, ..., arg_k]` when `payload` is non-empty.
///
/// # Arguments
/// * `exn_name` - Exception constructor name.
/// * `payload` - Ordered payload `RuntimeValue` words.
///
/// # Returns
/// Allocated exception packet [`RuntimeValue`].
#[must_use]
pub fn alloc_exn_packet_named(exn_name: &str, payload: &[u64]) -> RuntimeValue {
    let slot = lookup_or_create_named_exn_slot(exn_name);
    alloc_exn_packet_with_slot(slot, payload)
}

/// Allocates a unary `[msg, tagged_hash, name_str]` exception packet and raises it non-locally.
///
/// # Arguments
/// * `exn_name` - Registered exception constructor name.
/// * `msg` - Diagnostic message string.
pub fn raise_named_with_rust_str(exn_name: &str, msg: &str) -> ! {
    let bucket = fiber_engine::run_on_domain_c_stack(|| {
        let msg_val = with_global_inner(|inner| {
            inner
                .major_heap
                .alloc_string(msg.as_bytes())
                .unwrap_or(RuntimeValue::UNIT)
        });
        alloc_exn_packet_named(exn_name, &[msg_val.raw()])
    });
    // SAFETY: Jumping to active `CamlDomainState::exn_handler` with zero live MutexGuards.
    unsafe { raise_raw_bucket_noreturn(bucket.raw()) }
}

/// Restores `local_roots` and `exn_handler` from `CamlDomainState::exn_handler` and unwinds via
/// [`arch_restore_context`].
///
/// Unwinds across `CamlDomainState::exn_handler` without overwriting `last_raw_backtrace`.
///
/// # Arguments
/// * `bucket_bits` - Raw 64-bit OCaml exception packet word.
///
/// # Safety
/// Caller must ensure an active [`ActiveExnTrap`] frame is installed on the current domain.
unsafe fn raise_raw_bucket_without_backtrace(bucket_bits: u64) -> ! {
    let ds = ensure_thread_domain_ptr();
    // SAFETY: `ds` is valid for the current thread; `exn_handler` was set from a 16B-aligned `ActiveExnTrap`.
    unsafe {
        let trap_raw = (*ds).exn_handler.raw();
        #[cfg(target_pointer_width = "64")]
        let trap_addr = usize::from_ne_bytes(trap_raw.to_ne_bytes());
        #[cfg(target_pointer_width = "32")]
        let trap_addr = usize::try_from(trap_raw).unwrap_or(0);
        let trap_ptr = ptr::with_exposed_provenance_mut::<ActiveExnTrap>(trap_addr);
        (*ds).exn_handler = (*trap_ptr).prev_exn_handler;
        (*ds).local_roots = (*trap_ptr).saved_local_roots;
        (*ds).fiber_tail_elig = (*trap_ptr).saved_fiber_tail_elig;
        let out_slot = (*trap_ptr).caught_exn_out;
        if !out_slot.is_null() {
            out_slot.write(bucket_bits);
        }
        if (*trap_ptr).recycle_on_raise != 0 {
            let mc_copy = (*trap_ptr).ctx;
            (*trap_ptr).caught_exn_out = ptr::null_mut();
            (*trap_ptr).recycle_on_raise = 0;
            recycle_pooled_exn_trap_raw(trap_ptr);
            arch_restore_context(&raw const mc_copy, bucket_bits)
        }
        arch_restore_context(trap_ptr.cast::<MachineContext>(), bucket_bits)
    }
}

/// Pops a reusable [`ActiveExnTrap`] from the calling domain's `trap_pool` (allocating only on pool miss).
///
/// # Returns
/// Raw `*mut ActiveExnTrap` exclusively owned by the caller.
pub(super) fn acquire_pooled_exn_trap_raw() -> *mut ActiveExnTrap {
    let mut boxed = with_thread_domain(|tctx| {
        tctx.trap_pool
            .pop()
            .map_or_else(ActiveExnTrap::zeroed_boxed, |p| p.0)
    });
    boxed.saved_fiber_tail_elig = 0;
    boxed.caught_exn_out = ptr::null_mut();
    boxed.recycle_on_raise = 0;
    Box::into_raw(boxed)
}

/// Returns a raw `*mut ActiveExnTrap` back to the calling domain's `trap_pool` (up to `32` cached traps).
///
/// # Arguments
/// * `trap_ptr` - Raw pointer previously obtained from [`acquire_pooled_exn_trap_raw`].
///
/// # Safety
/// Caller must surrender exclusive ownership of `trap_ptr` (`Box::from_raw` sound).
pub(super) unsafe fn recycle_pooled_exn_trap_raw(trap_ptr: *mut ActiveExnTrap) {
    // SAFETY: Caller surrenders exclusive ownership of `trap_ptr`.
    let mut boxed = unsafe { Box::from_raw(trap_ptr) };
    boxed.saved_fiber_tail_elig = 0;
    boxed.caught_exn_out = ptr::null_mut();
    boxed.recycle_on_raise = 0;
    with_thread_domain(|tctx| {
        if tctx.trap_pool.len() < 32 {
            tctx.trap_pool.push(PooledExnTrap(boxed));
        }
    });
}

/// Restores `local_roots` and `exn_handler` from `CamlDomainState::exn_handler` and unwinds via
/// [`arch_restore_context`], recording a raw PC backtrace when `backtrace_enabled` is active.
///
/// # Arguments
/// * `bucket_bits` - Raw 64-bit OCaml exception packet word.
///
/// # Safety
/// Caller must ensure an active [`ActiveExnTrap`] frame is installed on the current domain's
/// `exn_handler` (via [`catch_caml_exception`] or [`caml_callback_exn`]) and no Rust `Drop` guards
/// are live between this call and the trap frame.
pub(super) unsafe fn raise_raw_bucket_noreturn(bucket_bits: u64) -> ! {
    backtrace::maybe_record_backtrace_on_raise();
    // SAFETY: Caller upholds `raise_raw_bucket_without_backtrace` trap contract.
    unsafe { raise_raw_bucket_without_backtrace(bucket_bits) }
}

/// Raises an OCaml exception [`RuntimeValue`] while recording a fresh callstack backtrace.
///
/// # Arguments
/// * `exn_rv` - Exception packet [`RuntimeValue`].
pub(super) fn raise_caml_value(exn_rv: RuntimeValue) -> ! {
    // SAFETY: Invoked inside an active OCaml exception trap context.
    unsafe { raise_raw_bucket_noreturn(exn_rv.raw()) }
}

/// Raises an OCaml exception [`RuntimeValue`] while preserving `last_raw_backtrace` (`%raise_with_backtrace`).
///
/// # Arguments
/// * `exn_rv` - Exception packet [`RuntimeValue`].
pub(super) fn raise_caml_value_preserving_backtrace(exn_rv: RuntimeValue) -> ! {
    // SAFETY: Invoked inside an active OCaml exception trap context.
    unsafe { raise_raw_bucket_without_backtrace(exn_rv.raw()) }
}

/// Generic `extern "C"` trampoline invoked by [`arch_try_call`] without `dyn` trait objects.
///
/// # Arguments
/// * `closure_ptr_addr` - Exposed provenance address of caller-pinned `*mut F`.
///
/// # Returns
/// Raw 64-bit [`RuntimeValue`] bits.
extern "C" fn catch_generic_trampoline<F: FnMut() -> RuntimeValue>(closure_ptr_addr: usize) -> u64 {
    let fn_ptr = ptr::with_exposed_provenance_mut::<F>(closure_ptr_addr);
    // SAFETY: `fn_ptr` points to the live `F` local in `catch_caml_exception_in_trap`.
    unsafe { (*fn_ptr)() }.raw()
}

/// Installs `trap_ptr` on the calling domain's `CamlDomainState::exn_handler` in an isolated leaf frame
/// so its locals pop before [`arch_try_call`] enters `2 KiB` (`Dynamic2KiB`) fiber user code.
///
/// # Arguments
/// * `trap_ptr` - Non-null 16-byte-aligned `*mut ActiveExnTrap`.
///
/// # Returns
/// Previous `exn_handler` [`AbiPtr64`].
///
/// # Safety
/// Caller must ensure `trap_ptr` points to exclusively owned writable [`ActiveExnTrap`] storage.
#[inline(never)]
unsafe fn install_exn_trap_leaf(trap_ptr: *mut ActiveExnTrap) -> AbiPtr64<u8> {
    let ds = ensure_thread_domain_ptr();
    // SAFETY: `ds` is the current thread's `CamlDomainState`, and `trap_ptr` is exclusively owned.
    unsafe {
        let pe = (*ds).exn_handler;
        let sr = (*ds).local_roots;
        let se = core::mem::replace(&mut (*ds).fiber_tail_elig, 0);
        (*trap_ptr).prev_exn_handler = pe;
        (*trap_ptr).saved_local_roots = sr;
        (*trap_ptr).saved_fiber_tail_elig = se;
        (*ds).exn_handler = AbiPtr64::from_mut_ptr(trap_ptr.cast::<u8>());
        pe
    }
}

/// Restores `prev_exn` and `saved_elig` on the currently executing domain's `CamlDomainState` in an isolated leaf frame.
///
/// # Arguments
/// * `prev_exn` - Previous `exn_handler` [`AbiPtr64`] returned by [`install_exn_trap_leaf`].
/// * `saved_elig` - Saved `fiber_tail_elig` word stored in the popped [`ActiveExnTrap`].
///
/// # Safety
/// Must be called on an attached domain thread upon normal return from [`arch_try_call`].
#[inline(never)]
unsafe fn restore_exn_trap_leaf(prev_exn: AbiPtr64<u8>, saved_elig: u64) {
    let exit_ds = ensure_thread_domain_ptr();
    // SAFETY: Reloading `exit_ds` ensures cross-domain migrated fibers restore `prev_exn` and `saved_elig` on the active domain.
    unsafe {
        (*exit_ds).exn_handler = prev_exn;
        (*exit_ds).fiber_tail_elig = saved_elig;
    };
}

/// Monomorphic implementation of [`catch_caml_exception_in_trap`] keeping its live stack frame `< 48` bytes
/// across [`arch_try_call`] and reloading TLS `*mut CamlDomainState` on normal exit across cross-domain migration.
///
/// # Arguments
/// * `trap_ptr` - Non-null 16-byte-aligned `*mut ActiveExnTrap` valid until `entry_fn` returns or unwinds.
/// * `entry_fn` - `extern "C"` trampoline entry point.
/// * `closure_addr` - Opaque closure pointer address forwarded to `entry_fn`.
///
/// # Returns
/// [`ArchCatchOutcome::Returned`] or [`ArchCatchOutcome::Raised`].
///
/// # Safety
/// Caller must ensure `trap_ptr` points to exclusively owned writable [`ActiveExnTrap`] storage
/// outliving this call and `entry_fn(closure_addr)` is sound.
pub(super) unsafe fn catch_caml_exception_raw(
    trap_ptr: *mut ActiveExnTrap,
    entry_fn: extern "C" fn(usize) -> u64,
    closure_addr: usize,
) -> ArchCatchOutcome {
    // SAFETY: `trap_ptr` is exclusively owned for the duration of `catch_caml_exception_raw`.
    let prev_exn = unsafe { install_exn_trap_leaf(trap_ptr) };
    // SAFETY: `&raw mut (*trap_ptr).ctx` is field 0 of `*trap_ptr` and outlives `entry_fn`.
    let outcome = unsafe { arch_try_call(&raw mut (*trap_ptr).ctx, entry_fn, closure_addr) };
    if let ArchCatchOutcome::Returned(_) = outcome {
        // SAFETY: Reading `saved_fiber_tail_elig` from owned `trap_ptr` and restoring `prev_exn` on the active domain.
        unsafe { restore_exn_trap_leaf(prev_exn, (*trap_ptr).saved_fiber_tail_elig) };
    }
    #[cfg(windows)]
    signals::maybe_reset_win32_stack_overflow_after_unwind();
    outcome
}

/// Executes `body` using a caller-provided pinned `*mut ActiveExnTrap` (avoiding a `304`-byte stack
/// allocation on `2 KiB` effect fiber frames) and reloads TLS `*mut CamlDomainState` on exit so
/// cross-domain continuation migration restores `exn_handler` on the resuming domain.
///
/// # Arguments
/// * `trap_ptr` - Non-null 16-byte-aligned `*mut ActiveExnTrap` valid until `body` returns or unwinds.
/// * `body` - Closure returning a [`RuntimeValue`] when no OCaml exception is raised.
///
/// # Returns
/// [`ArchCatchOutcome::Returned`] or [`ArchCatchOutcome::Raised`].
///
/// # Safety
/// Caller must ensure `trap_ptr` points to exclusively owned writable [`ActiveExnTrap`] storage
/// outliving this call.
pub(super) unsafe fn catch_caml_exception_in_trap<F: FnMut() -> RuntimeValue>(
    trap_ptr: *mut ActiveExnTrap,
    mut body: F,
) -> ArchCatchOutcome {
    let closure_addr = (&raw mut body).expose_provenance();
    // SAFETY: `trap_ptr` and `body` remain valid across `catch_caml_exception_raw`.
    unsafe { catch_caml_exception_raw(trap_ptr, catch_generic_trampoline::<F>, closure_addr) }
}

/// Heap-allocates and installs an [`ActiveExnTrap`] in an isolated leaf frame (`0` `Box` locals on `2 KiB` fibers).
///
/// # Arguments
/// * `out_prev` - Output slot receiving the previous `CamlDomainState::exn_handler`.
///
/// # Returns
/// Raw heap pointer `*mut ActiveExnTrap` whose `.ctx` field is ready for [`arch_try_call`].
///
/// # Safety
/// Caller must pass a valid writable `out_prev` and pair with [`free_and_restore_exn_trap_leaf`].
#[inline(never)]
unsafe fn alloc_and_install_exn_trap_leaf(out_prev: *mut AbiPtr64<u8>) -> *mut ActiveExnTrap {
    let trap_ptr = acquire_pooled_exn_trap_raw();
    // SAFETY: `trap_ptr` is uniquely owned and `out_prev` is writable.
    unsafe {
        let prev = install_exn_trap_leaf(trap_ptr);
        out_prev.write(prev);
    }
    trap_ptr
}

/// Restores `prev_exn` on normal return and frees a heap-allocated `*mut ActiveExnTrap` in an isolated leaf frame.
///
/// # Arguments
/// * `trap_ptr` - Heap pointer returned by [`alloc_and_install_exn_trap_leaf`].
/// * `prev_exn` - Saved `exn_handler` value.
/// * `outcome` - Captured [`ArchCatchOutcome`].
///
/// # Safety
/// Caller must pass `trap_ptr` from [`alloc_and_install_exn_trap_leaf`] exactly once.
#[inline(never)]
unsafe fn free_and_restore_exn_trap_leaf(
    trap_ptr: *mut ActiveExnTrap,
    prev_exn: AbiPtr64<u8>,
    outcome: ArchCatchOutcome,
) {
    if let ArchCatchOutcome::Returned(_) = outcome {
        // SAFETY: Reading `saved_fiber_tail_elig` from owned `trap_ptr` and restoring `prev_exn` upon normal return.
        unsafe { restore_exn_trap_leaf(prev_exn, (*trap_ptr).saved_fiber_tail_elig) };
    }
    #[cfg(windows)]
    signals::maybe_reset_win32_stack_overflow_after_unwind();
    // SAFETY: Returning `trap_ptr` to the calling domain's `trap_pool`.
    unsafe { recycle_pooled_exn_trap_raw(trap_ptr) };
}

/// Executes `body` inside an installed hardware `ActiveExnTrap` frame, catching any `caml_raise*`
/// or `olang_rt_raise` unwind cleanly as `ArchCatchOutcome::Raised(bucket_bits)`.
///
/// # Arguments
/// * `body` - Closure returning a [`RuntimeValue`] when no OCaml exception is raised.
///
/// # Returns
/// [`ArchCatchOutcome::Returned`] or [`ArchCatchOutcome::Raised`].
pub fn catch_caml_exception<F: FnMut() -> RuntimeValue>(mut body: F) -> ArchCatchOutcome {
    let mut prev_exn = AbiPtr64::null();
    let closure_addr = (&raw mut body).expose_provenance();
    // SAFETY: Heap-allocating and installing `trap_ptr` directly without intermediate wrapper frames.
    unsafe {
        let trap_ptr = alloc_and_install_exn_trap_leaf(&raw mut prev_exn);
        let outcome = arch_try_call(
            trap_ptr.cast::<MachineContext>(),
            catch_generic_trampoline::<F>,
            closure_addr,
        );
        free_and_restore_exn_trap_leaf(trap_ptr, prev_exn, outcome);
        outcome
    }
}

/// Raises pre-built exception packet `bucket` (`<caml/fail.h>`).
///
/// # Arguments
/// * `bucket` - Allocated OCaml exception packet `value`.
///
/// # Safety
/// Must be called inside an active OCaml exception trap (`catch_caml_exception` / `caml_callback_exn`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_raise(bucket: CamlValue) -> ! {
    // SAFETY: Caller guarantees an active `exn_handler` trap frame.
    unsafe { raise_raw_bucket_noreturn(from_c_val(bucket).raw()) }
}

/// Raises a nullary exception constructor `tag` (`<caml/fail.h>`).
///
/// # Arguments
/// * `tag` - Registered `Object_tag` (`248`) exception constructor `value`.
///
/// # Safety
/// Must be called inside an active OCaml exception trap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_raise_constant(tag: CamlValue) -> ! {
    let slot = normalize_exn_slot(from_c_val(tag));
    let bucket = alloc_exn_packet_with_slot(slot, &[]);
    // SAFETY: Unwinding to active exception trap.
    unsafe { raise_raw_bucket_noreturn(bucket.raw()) }
}

/// Raises unary exception constructor `(tag, arg)` as a standard tag-`0` `[tag, arg]` block (`<caml/fail.h>`).
///
/// # Arguments
/// * `tag` - Registered `Object_tag` (`248`) exception constructor `value`.
/// * `arg` - Exception payload `value`.
///
/// # Safety
/// Must be called inside an active OCaml exception trap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_raise_with_arg(tag: CamlValue, arg: CamlValue) -> ! {
    let slot = normalize_exn_slot(from_c_val(tag));
    let bucket = alloc_exn_packet_with_slot(slot, &[from_c_val(arg).raw()]);
    // SAFETY: Unwinding to active exception trap.
    unsafe { raise_raw_bucket_noreturn(bucket.raw()) }
}

/// Raises `(tag, caml_copy_string(msg))` (`<caml/fail.h>`).
///
/// # Arguments
/// * `tag` - Registered exception constructor `value`.
/// * `msg` - NUL-terminated C message string.
///
/// # Safety
/// Must be called inside an active OCaml exception trap with valid `msg`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_raise_with_string(tag: CamlValue, msg: *const c_char) -> ! {
    // SAFETY: `msg` is `NULL` or a NUL-terminated C string.
    let s = unsafe { caml_copy_string(msg) };
    // SAFETY: Unwinding to active exception trap.
    unsafe { caml_raise_with_arg(tag, s) }
}

/// Raises `Failure(msg)` (`<caml/fail.h>`).
///
/// # Arguments
/// * `msg` - NUL-terminated C failure string.
///
/// # Safety
/// Must be called inside an active OCaml exception trap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_failwith(msg: *const c_char) -> ! {
    // SAFETY: `msg` is `NULL` or NUL-terminated.
    let text = String::from_utf8_lossy(unsafe { c_str_bytes(msg) }).into_owned();
    raise_named_with_rust_str("Failure", &text)
}

/// Raises `Invalid_argument(msg)` (`<caml/fail.h>`).
///
/// # Arguments
/// * `msg` - NUL-terminated C message string.
///
/// # Safety
/// Must be called inside an active OCaml exception trap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_invalid_argument(msg: *const c_char) -> ! {
    // SAFETY: `msg` is `NULL` or NUL-terminated.
    let text = String::from_utf8_lossy(unsafe { c_str_bytes(msg) }).into_owned();
    raise_named_with_rust_str("Invalid_argument", &text)
}

/// Raises constant `Out_of_memory` (`<caml/fail.h>`).
///
/// # Safety
/// Must be called inside an active OCaml exception trap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_raise_out_of_memory() -> ! {
    let tag = lookup_named_slot_val("Out_of_memory").unwrap_or(RuntimeValue::UNIT);
    // SAFETY: Unwinding to active exception trap.
    unsafe { caml_raise_constant(to_c_val(tag)) }
}

/// Raises constant `Stack_overflow` (`<caml/fail.h>`).
///
/// # Safety
/// Must be called inside an active OCaml exception trap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_raise_stack_overflow() -> ! {
    let tag = lookup_named_slot_val("Stack_overflow").unwrap_or(RuntimeValue::UNIT);
    // SAFETY: Unwinding to active exception trap.
    unsafe { caml_raise_constant(to_c_val(tag)) }
}

/// Raises `Sys_error(msg)` (`<caml/fail.h>`).
///
/// # Arguments
/// * `msg` - OCaml `string` `value`.
///
/// # Safety
/// Must be called inside an active OCaml exception trap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_raise_sys_error(msg: CamlValue) -> ! {
    let tag = lookup_named_slot_val("Sys_error").unwrap_or(RuntimeValue::UNIT);
    // SAFETY: Unwinding to active exception trap.
    unsafe { caml_raise_with_arg(to_c_val(tag), msg) }
}

/// Raises constant `End_of_file` (`<caml/fail.h>`).
///
/// # Safety
/// Must be called inside an active OCaml exception trap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_raise_end_of_file() -> ! {
    let tag = lookup_named_slot_val("End_of_file").unwrap_or(RuntimeValue::UNIT);
    // SAFETY: Unwinding to active exception trap.
    unsafe { caml_raise_constant(to_c_val(tag)) }
}

/// Raises constant `Division_by_zero` (`<caml/fail.h>`).
///
/// # Safety
/// Must be called inside an active OCaml exception trap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_raise_zero_divide() -> ! {
    let tag = lookup_named_slot_val("Division_by_zero").unwrap_or(RuntimeValue::UNIT);
    // SAFETY: Unwinding to active exception trap.
    unsafe { caml_raise_constant(to_c_val(tag)) }
}

/// Raises constant `Not_found` (`<caml/fail.h>`).
///
/// # Safety
/// Must be called inside an active OCaml exception trap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_raise_not_found() -> ! {
    let tag = lookup_named_slot_val("Not_found").unwrap_or(RuntimeValue::UNIT);
    // SAFETY: Unwinding to active exception trap.
    unsafe { caml_raise_constant(to_c_val(tag)) }
}

/// Raises `Invalid_argument "index out of bounds"` (`<caml/fail.h>`).
///
/// # Safety
/// Must be called inside an active OCaml exception trap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_array_bound_error() -> ! {
    raise_named_with_rust_str("Invalid_argument", "index out of bounds")
}

/// Encodes an [`ArchCatchOutcome`] into `<caml/callback.h>` `caml_callback*_exn` return format.
///
/// # Arguments
/// * `outcome` - [`ArchCatchOutcome`].
///
/// # Returns
/// Normal 64-bit `value` or `(bucket | 2)`.
const fn encode_exn_outcome(outcome: ArchCatchOutcome) -> CamlValue {
    match outcome {
        ArchCatchOutcome::Returned(bits) => bits.cast_signed(),
        ArchCatchOutcome::Raised(bucket_bits) => bucket_bits.cast_signed() | EXCEPTION_RESULT_TAG,
    }
}

/// Applies `closure` to `arg`, catching uncaught OCaml exceptions as `Is_exception_result` (`<caml/callback.h>`).
///
/// # Arguments
/// * `closure` - OCaml `Closure_tag` `value`.
/// * `arg` - Argument `value`.
///
/// # Returns
/// Normal return `value` or `(bucket | 2)` (`Is_exception_result`).
///
/// # Safety
/// Caller must pass a valid live closure `value`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_callback_exn(closure: CamlValue, arg: CamlValue) -> CamlValue {
    encode_exn_outcome(catch_caml_exception(|| {
        // SAFETY: Inside `catch_caml_exception` trap.
        from_c_val(unsafe { caml_callback(closure, arg) })
    }))
}

/// Applies `closure` to 2 arguments, catching uncaught exceptions (`<caml/callback.h>`).
///
/// # Arguments
/// * `closure` - Closure `value`.
/// * `arg1` - First argument.
/// * `arg2` - Second argument.
///
/// # Returns
/// Normal return `value` or `Make_exception_result(bucket)`.
///
/// # Safety
/// Caller must pass a valid live closure `value`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_callback2_exn(
    closure: CamlValue,
    arg1: CamlValue,
    arg2: CamlValue,
) -> CamlValue {
    encode_exn_outcome(catch_caml_exception(|| {
        // SAFETY: Inside `catch_caml_exception` trap.
        from_c_val(unsafe { caml_callback2(closure, arg1, arg2) })
    }))
}

/// Applies `closure` to 3 arguments, catching uncaught exceptions (`<caml/callback.h>`).
///
/// # Arguments
/// * `closure` - Closure `value`.
/// * `arg1` - First argument.
/// * `arg2` - Second argument.
/// * `arg3` - Third argument.
///
/// # Returns
/// Normal return `value` or `Make_exception_result(bucket)`.
///
/// # Safety
/// Caller must pass a valid live closure `value`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_callback3_exn(
    closure: CamlValue,
    arg1: CamlValue,
    arg2: CamlValue,
    arg3: CamlValue,
) -> CamlValue {
    encode_exn_outcome(catch_caml_exception(|| {
        // SAFETY: Inside `catch_caml_exception` trap.
        from_c_val(unsafe { caml_callback3(closure, arg1, arg2, arg3) })
    }))
}

/// Applies `closure` to `narg` arguments, catching uncaught exceptions (`<caml/callback.h>`).
///
/// # Arguments
/// * `closure` - Closure `value`.
/// * `narg` - Argument count.
/// * `args` - Argument array pointer.
///
/// # Returns
/// Normal return `value` or `Make_exception_result(bucket)`.
///
/// # Safety
/// Caller must pass `narg` readable `value`s at `args`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_callbackN_exn(
    closure: CamlValue,
    narg: i32,
    args: *mut CamlValue,
) -> CamlValue {
    encode_exn_outcome(catch_caml_exception(|| {
        // SAFETY: Inside `catch_caml_exception` trap.
        from_c_val(unsafe { caml_callbackN(closure, narg, args) })
    }))
}

/// Looks up a GC-rooted named `value` slot registered via `Callback.register` (`<caml/callback.h>`).
///
/// # Arguments
/// * `name` - NUL-terminated registration key.
///
/// # Returns
/// Stable `*const CamlValue` slot pointer, or `NULL` if unregistered.
///
/// # Safety
/// Caller must pass `NULL` or a valid NUL-terminated C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_named_value(name: *const c_char) -> *const CamlValue {
    if name.is_null() {
        return ptr::null();
    }
    // SAFETY: `name` was checked non-null.
    let key = String::from_utf8_lossy(unsafe { c_str_bytes(name) });
    if BUILTIN_EXN_NAMES.contains(&key.as_ref()) {
        ensure_builtin_exns_registered();
    }
    let guard = global_runtime()
        .named_values
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard
        .get(key.as_ref())
        .map_or(ptr::null(), |boxed_slot| &raw const **boxed_slot)
}

/// Registers `(name_val, val)` in the global GC-rooted `Callback.register` table (`stdlib/callback.ml`).
///
/// # Arguments
/// * `name_val` - OCaml `String_tag` key `value`.
/// * `val` - OCaml `value` or exception constructor to bind.
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Caller must pass a live `String_tag` `name_val` and valid `val`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_register_named_value(
    name_val: CamlValue,
    val: CamlValue,
) -> CamlValue {
    let key_rv = from_c_val(name_val);
    // SAFETY: Caller guarantees `name_val` is a `String_tag` block.
    let bytes = or_raise_invalid_arg(unsafe { key_rv.string_bytes() }).to_vec();
    let key = String::from_utf8_lossy(&bytes);
    upsert_named_value_slot(&key, val);
    to_c_val(RuntimeValue::UNIT)
}
