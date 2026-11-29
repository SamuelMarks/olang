// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Clean-room `<caml/*.h>` and `@olang_rt_*` C FFI ABI surface for `olang-rt`.
//!
//! Exports every `CAMLextern` entrypoint declared across `<caml/domain_state.h>`,
//! `<caml/mlvalues.h>`, `<caml/memory.h>`, `<caml/alloc.h>`, `<caml/fail.h>`,
//! `<caml/callback.h>`, `<caml/custom.h>`, `<caml/threads.h>`, and `<caml/bigarray.h>`.

/// `<caml/bigarray.h>` descriptors, `OSEC-2026-22` checked byte sizing, and `caml_ba_*` exports.
pub mod bigarray;
/// Multicore `Domain`/`DLS`/`Mutex`/`Condition`, `Lazy`/`Weak`/`Ephemeron`/`Gc`, and native stack root scanning.
mod concurrency_and_gc;
/// Native hardware-coroutine fiber engine for `Effect.Deep`, `Effect.Shallow`, and OCaml 5.3 `effect` arms.
mod fiber_engine;
/// Program entry (`@olang_rt_run_main`), `Sys.argv`, frametables, uncaught exceptions, and `Stdlib` primitives.
pub mod program_entry;
/// Compiler-lowered `@olang_rt_*` entrypoints and `Compare`/`Marshal`/`Runtime_events` C primitives.
pub mod runtime_ops;

use std::collections::{BTreeMap, HashMap};
use std::ffi::{CStr, c_char};
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::thread::ThreadId;

use olang_error::{OlangError, OlangResult};
use olang_types::ocaml_abi::{BlockTag, OcamlInt63, Wosize};

use crate::arch::{ArchCatchOutcome, MachineContext, arch_restore_context, arch_try_call};
use crate::compare::CustomOperations;
use crate::domain::{CamlDomainState, CamlRootsBlock, DomainId, StwCoordinator};
use crate::gc_major::{MajorHeap, MajorSliceMode};
use crate::gc_minor::{
    FrametableRegistry, GlobalRootSet, MAX_YOUNG_WOSIZE, MinorGcStats, RememberedSet,
    caml_modify_barrier, try_alloc_young,
};
use crate::marshal::{
    INT32_CUSTOM_OPS, INT64_CUSTOM_OPS, NATIVEINT_CUSTOM_OPS, alloc_boxed_int32, alloc_boxed_int64,
    alloc_boxed_nativeint,
};
use crate::ports::{ArenaRegion, HostMemoryPort, OsMemoryPort};
use crate::runtime_events::RuntimeEventsHub;
use crate::value::{EXN_PACKET_TAG_BYTE, RuntimeValue};

/// Default per-thread minor bump arena size in bytes (`256 KiB`).
const DEFAULT_FFI_MINOR_ARENA_BYTES: usize = 256 * 1024;

/// Exception result tag bit (`0b10`) matching `<caml/callback.h>` `Make_exception_result`.
pub const EXCEPTION_RESULT_TAG: isize = 2;

/// Monotonic domain ID counter for lazily attached OS / C threads.
static NEXT_THREAD_DOMAIN_ID: AtomicUsize = AtomicUsize::new(0);

/// Lock-free count of currently attached OS thread domains.
static ACTIVE_THREAD_DOMAIN_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Generation target for [`alloc_block_internal`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AllocTarget {
    /// Allocate small blocks (`<= MAX_YOUNG_WOSIZE`) in the young bump arena when possible.
    YoungPreferred,
    /// Allocate directly in the shared non-moving major heap.
    MajorOnly,
}

/// Stack-allocated exception trap record linked through `CamlDomainState::exn_handler`.
#[repr(C)]
pub(crate) struct ActiveExnTrap {
    /// Saved machine context (`field 0`, passed directly to `arch_try_call` / `arch_restore_context`).
    pub(crate) ctx: MachineContext,
    /// Previous `CamlDomainState::exn_handler` pointer.
    pub(crate) prev_exn_handler: *mut u8,
    /// Saved `CamlDomainState::local_roots` head restored on unwind.
    pub(crate) saved_local_roots: *mut CamlRootsBlock,
}

// SAFETY: `ActiveExnTrap` pointers belong exclusively to the owning thread's `ThreadDomainContext`.
unsafe impl Send for ActiveExnTrap {}

/// Per-thread `CamlDomainState` + minor bump arena + remembered set owned in TLS.
pub(crate) struct ThreadDomainContext {
    /// Stable heap-allocated `CamlDomainState` exposed to C via `caml_domain_state_ptr`.
    pub(crate) state: Box<CamlDomainState>,
    /// Underlying `mmap` minor arena region.
    pub(crate) minor_arena: ArenaRegion,
    /// Domain-local remembered set of major->young field slots.
    pub(crate) remembered: Box<RememberedSet>,
    /// Cumulative minor GC statistics for this domain.
    pub(crate) minor_stats: MinorGcStats,
    /// Hardware-coroutine fiber engine for native `Effect` / `5.3` effect handlers.
    hw_fibers: fiber_engine::DomainFiberEngine,
    /// Per-domain DLS `Obj.t array` slot (`caml_domain_dls_get` / `caml_domain_dls_set`), GC-rooted.
    pub(crate) dls_state: Box<u64>,
    /// Whether `minor_arena` was moved into `retired_minor_arenas` on domain thread exit.
    pub(crate) arena_retired: bool,
    /// Heap-allocated trap frames pushed by `olang_rt_push_exn_trap`.
    pub(crate) dynamic_traps: BTreeMap<i64, Box<ActiveExnTrap>>,
    /// Monotonic token generator for `olang_rt_push_exn_trap`.
    pub(crate) next_trap_tok: i64,
}

// SAFETY: Each `ThreadDomainContext` is accessed exclusively by its owning `ThreadId` (or under `THREAD_DOMAINS` lock).
unsafe impl Send for ThreadDomainContext {}

impl Drop for ThreadDomainContext {
    fn drop(&mut self) {
        let _ = ACTIVE_THREAD_DOMAIN_COUNT.fetch_sub(1, Ordering::SeqCst);
        let dom = DomainId(self.state.domain_id);
        let _ = global_runtime().stw.unregister_domain(dom);
        if !self.arena_retired {
            // SAFETY: `self.minor_arena` is uniquely owned by this domain context.
            let _ = unsafe { HostMemoryPort.release_arena(self.minor_arena) };
        }
    }
}

/// Returns the process-wide `ThreadId -> Box<ThreadDomainContext>` registry.
///
/// # Returns
/// Static mutex-guarded domain context map.
fn thread_domain_table() -> &'static Mutex<HashMap<ThreadId, Box<ThreadDomainContext>>> {
    static TABLE: OnceLock<Mutex<HashMap<ThreadId, Box<ThreadDomainContext>>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Process-wide GC, named-value, custom-ops, and `Runtime_events` state shared across C FFI calls.
pub(crate) struct GlobalFfiInner {
    /// Shared non-moving major heap.
    pub(crate) major_heap: MajorHeap<HostMemoryPort>,
    /// Registered C global and generational roots (including `Callback.register` slots).
    pub(crate) global_roots: GlobalRootSet,
    /// Empty frametable registry used when promoting C FFI `local_roots`.
    pub(crate) frametables: FrametableRegistry,
    /// `Callback.register` table mapping C names to pinned heap `value` slots.
    pub(crate) named_values: BTreeMap<String, Box<isize>>,
    /// Registered `custom_operations` vtable addresses keyed by C identifier bytes.
    pub(crate) custom_ops: BTreeMap<Vec<u8>, usize>,
    /// Multi-domain `Runtime_events` coordinator.
    pub(crate) events: RuntimeEventsHub,
    /// Inline method-dispatch cache `((cache_slot, tag_hash) -> (vtable_raw, closure_raw))`.
    pub(crate) method_cache: BTreeMap<(i64, i64), (u64, i64)>,
    /// Command-line `Sys.argv` strings initialized by `olang_rt_init_argv`.
    pub(crate) argv_strings: Vec<String>,
    /// Open `Stdlib` buffered input/output channels keyed by descriptor handle.
    pub(crate) open_channels: BTreeMap<i64, program_entry::RuntimeChannel>,
    /// Exited child domains' minor arenas retained for lock-free cross-domain reads.
    pub(crate) retired_minor_arenas: Vec<ArenaRegion>,
    /// Optional `Stdlib` `Domain` hooks `[spawn, join, dls_get, dls_set]` pinned in `global_roots`.
    pub(crate) domain_hooks: Option<[u64; 4]>,
}

/// Process-wide FFI coordinator pairing `StwCoordinator` with mutex-guarded `GlobalFfiInner`.
pub(crate) struct GlobalFfiRuntime {
    /// Lock-free / condvar STW safepoint coordinator.
    pub(crate) stw: StwCoordinator,
    /// Shared heap, roots, callbacks, fibers, and events state.
    pub(crate) inner: Mutex<GlobalFfiInner>,
}

/// Built-in standard OCaml exception names pre-registered in `named_values`.
const BUILTIN_EXN_NAMES: [&str; 12] = [
    "Out_of_memory",
    "Sys_error",
    "Failure",
    "Invalid_argument",
    "End_of_file",
    "Division_by_zero",
    "Not_found",
    "Match_failure",
    "Assert_failure",
    "Stack_overflow",
    "Effect.Unhandled",
    "Effect.Continuation_already_resumed",
];

/// Returns the singleton [`GlobalFfiRuntime`], initializing standard exception tags on first use.
///
/// # Returns
/// Static reference to [`GlobalFfiRuntime`].
pub(crate) fn global_runtime() -> &'static GlobalFfiRuntime {
    static INSTANCE: OnceLock<GlobalFfiRuntime> = OnceLock::new();
    INSTANCE.get_or_init(|| {
        let mut major_heap = MajorHeap::new(HostMemoryPort);
        let mut global_roots = GlobalRootSet::new();
        let mut named_values: BTreeMap<String, Box<isize>> = BTreeMap::new();
        let mut next_oid = 1_i64;
        for name in BUILTIN_EXN_NAMES {
            let tag_blk = alloc_exn_constructor(&mut major_heap, name, next_oid);
            next_oid = next_oid.saturating_add(1);
            let mut slot = Box::new(to_c_val(tag_blk));
            let slot_u64 = (&raw mut *slot).cast::<u64>();
            let _ = global_roots.register_global(slot_u64);
            named_values.insert(String::from(name), slot);
        }
        let mut custom_ops = BTreeMap::new();
        custom_ops.insert(b"_i".to_vec(), (&raw const INT32_CUSTOM_OPS).addr());
        custom_ops.insert(b"_j".to_vec(), (&raw const INT64_CUSTOM_OPS).addr());
        custom_ops.insert(b"_n".to_vec(), (&raw const NATIVEINT_CUSTOM_OPS).addr());
        custom_ops.insert(
            b"_bigarray".to_vec(),
            (&raw const bigarray::BIGARRAY_CUSTOM_OPS).addr(),
        );
        GlobalFfiRuntime {
            stw: StwCoordinator::new(),
            inner: Mutex::new(GlobalFfiInner {
                major_heap,
                global_roots,
                frametables: FrametableRegistry::new(),
                named_values,
                custom_ops,
                events: RuntimeEventsHub::with_default_capacity(),
                method_cache: BTreeMap::new(),
                argv_strings: vec![String::from("olang")],
                open_channels: BTreeMap::new(),
                retired_minor_arenas: Vec::new(),
                domain_hooks: None,
            }),
        }
    })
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

/// Converts a [`RuntimeValue`] to a C `value` (`isize`).
///
/// # Arguments
/// * `v` - Source [`RuntimeValue`].
///
/// # Returns
/// Equivalent C `value` (`isize`).
#[must_use]
pub const fn to_c_val(v: RuntimeValue) -> isize {
    isize::from_ne_bytes(v.raw().to_ne_bytes())
}

/// Converts a C `value` (`isize`) to a [`RuntimeValue`].
///
/// # Arguments
/// * `v` - Raw C `value` (`isize`).
///
/// # Returns
/// Equivalent [`RuntimeValue`].
#[must_use]
pub const fn from_c_val(v: isize) -> RuntimeValue {
    RuntimeValue::from_raw(u64::from_ne_bytes(v.to_ne_bytes()))
}

/// Initializes a fresh [`ThreadDomainContext`] for a newly attached OS thread.
///
/// # Returns
/// Initialized [`ThreadDomainContext`].
fn init_thread_domain_context() -> Box<ThreadDomainContext> {
    let stack_anchor: u64 = 0;
    let init_sp = (&raw const stack_anchor).addr();
    let empty_arena = ArenaRegion::from_parts(ptr::null_mut(), 0, 8, ptr::null_mut(), 0, 0);
    let arena = HostMemoryPort
        .allocate_arena(DEFAULT_FFI_MINOR_ARENA_BYTES, 4096)
        .unwrap_or(empty_arena);
    let dom_id = DomainId(NEXT_THREAD_DOMAIN_ID.fetch_add(1, Ordering::SeqCst));
    let mut remembered = Box::new(RememberedSet::new());
    let mut state = Box::new(CamlDomainState::from_minor_arena(dom_id, arena));
    state.remembered_set = (&raw mut *remembered).cast::<u8>();
    let _ = ACTIVE_THREAD_DOMAIN_COUNT.fetch_add(1, Ordering::SeqCst);
    global_runtime().stw.register_domain(dom_id, &state);
    let empty_arr = RuntimeValue::atom(BlockTag::Structured(0)).raw();
    Box::new(ThreadDomainContext {
        state,
        minor_arena: arena,
        remembered,
        minor_stats: MinorGcStats::default(),
        hw_fibers: fiber_engine::DomainFiberEngine::new(init_sp),
        dls_state: Box::new(empty_arr),
        arena_retired: false,
        dynamic_traps: BTreeMap::new(),
        next_trap_tok: 1,
    })
}

/// Returns the number of currently attached OS thread domains without acquiring any mutex.
#[must_use]
pub(crate) fn active_thread_domain_count() -> usize {
    ACTIVE_THREAD_DOMAIN_COUNT.load(Ordering::SeqCst)
}

/// Detaches a spawned OS thread domain upon exit, retaining its minor arena for cross-domain safety.
pub(crate) fn detach_current_thread_domain() {
    let tid = std::thread::current().id();
    let removed = thread_domain_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&tid);
    if let Some(mut ctx) = removed {
        let arena = ctx.minor_arena;
        ctx.arena_retired = true;
        with_global_inner(|inner| inner.retired_minor_arenas.push(arena));
        drop(ctx);
    }
}

/// Registers or updates a named OCaml value in `GlobalFfiInner::named_values` (`Callback.register`).
///
/// # Arguments
/// * `name` - Registered C callback lookup key.
/// * `val` - OCaml [`RuntimeValue`] to root and associate with `name`.
pub(crate) fn register_named_value_rust(name: &str, val: RuntimeValue) {
    with_global_inner(|inner| {
        if let Some(existing) = inner.named_values.get_mut(name) {
            **existing = to_c_val(val);
        } else {
            let mut slot = Box::new(to_c_val(val));
            let slot_u64 = (&raw mut *slot).cast::<u64>();
            let _ = inner.global_roots.register_global(slot_u64);
            inner.named_values.insert(name.to_owned(), slot);
        }
    });
}

/// Returns the non-null `*mut ThreadDomainContext` for the calling OS thread, creating it once on first call.
///
/// # Returns
/// Non-null `*mut ThreadDomainContext`.
fn ensure_thread_domain_ctx_ptr() -> *mut ThreadDomainContext {
    let tid = std::thread::current().id();
    let mut guard = thread_domain_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let ptr = {
        let entry = guard.entry(tid).or_insert_with(init_thread_domain_context);
        &raw mut **entry
    };
    drop(guard);
    ptr
}

/// Runs `f` with mutable access to the current thread's [`ThreadDomainContext`].
///
/// # Arguments
/// * `f` - Closure operating on `&mut ThreadDomainContext`.
///
/// # Returns
/// Result of `f`.
pub(crate) fn with_thread_domain<R, F: FnOnce(&mut ThreadDomainContext) -> R>(f: F) -> R {
    let ctx_ptr = ensure_thread_domain_ctx_ptr();
    // SAFETY: `ctx_ptr` points to a heap-pinned `Box<ThreadDomainContext>` owned exclusively by this thread.
    unsafe { f(&mut *ctx_ptr) }
}

/// Ensures the calling thread has an attached [`ThreadDomainContext`], returning its `*mut CamlDomainState`.
///
/// # Returns
/// Non-null `*mut CamlDomainState`.
pub(crate) fn ensure_thread_domain_ptr() -> *mut CamlDomainState {
    with_thread_domain(|ctx| &raw mut *ctx.state)
}

/// Executes `f` under the process-wide [`GlobalFfiInner`] mutex, dropping the lock immediately on return.
///
/// # Arguments
/// * `f` - Closure operating on `&mut GlobalFfiInner`.
///
/// # Returns
/// Result of `f`.
pub(crate) fn with_global_inner<R, F: FnOnce(&mut GlobalFfiInner) -> R>(f: F) -> R {
    let mut guard = global_runtime()
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    f(&mut guard)
}

/// Promotes all live young blocks on the current thread (`%gc_frame` stack + `local_roots` + globals + remembered set)
/// into `GlobalFfiInner::major_heap` and resets the young bump pointer.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if a `CAMLparam` root frame is corrupted.
pub fn promote_current_domain_minor() -> OlangResult<()> {
    let sp_anchor: u64 = 0;
    let caller_sp = (&raw const sp_anchor).addr();
    with_thread_domain(|tctx| {
        with_global_inner(|inner| {
            concurrency_and_gc::promote_domain_minor_with_sp(tctx, inner, caller_sp)
        })
    })
}

/// Unwraps `res` or raises OCaml `Invalid_argument(err.to_string())` across the active exception trap.
///
/// # Arguments
/// * `res` - Fallible runtime result.
///
/// # Returns
/// Unwrapped `T` when `Ok`.
pub(crate) fn or_raise_invalid_arg<T>(res: OlangResult<T>) -> T {
    match res {
        Ok(val) => val,
        Err(err) => raise_named_with_rust_str("Invalid_argument", &err.to_string()),
    }
}

/// Looks up a built-in or user-registered named value in `GlobalFfiRuntime`.
///
/// # Arguments
/// * `name` - Registered slot key.
///
/// # Returns
/// `Some(val)` if registered, or `None`.
pub(crate) fn lookup_named_slot_val(name: &str) -> Option<RuntimeValue> {
    with_global_inner(|inner| inner.named_values.get(name).map(|b| from_c_val(**b)))
}

/// Allocates a unified `EXN_PACKET_TAG_BYTE` (`244`) exception packet `[payload..., tagged_hash, name_str]`.
///
/// # Arguments
/// * `exn_name` - Exception constructor name.
/// * `payload` - Ordered payload `RuntimeValue` words.
///
/// # Returns
/// Allocated exception packet [`RuntimeValue`].
pub(crate) fn alloc_exn_packet_named(exn_name: &str, payload: &[u64]) -> RuntimeValue {
    let mut acc: u32 = 0;
    for &byte in exn_name.as_bytes() {
        acc = acc.wrapping_mul(223).wrapping_add(u32::from(byte));
    }
    let hash_i64 = i64::from(acc & 0x7FFF_FFFF);
    let tagged_hash = RuntimeValue::from_i64_wrapping(hash_i64).raw();
    with_global_inner(|inner| {
        let name_val = inner
            .major_heap
            .alloc_string(exn_name.as_bytes())
            .unwrap_or(RuntimeValue::UNIT);
        let mut words = Vec::with_capacity(payload.len().saturating_add(2));
        words.extend_from_slice(payload);
        words.push(tagged_hash);
        words.push(name_val.raw());
        let wo = u64::try_from(words.len()).unwrap_or(2);
        let b = Wosize::new(wo)
            .and_then(|w| {
                inner.major_heap.alloc_shr(
                    w,
                    BlockTag::Structured(EXN_PACKET_TAG_BYTE),
                    RuntimeValue::UNIT.raw(),
                    None,
                )
            })
            .unwrap_or(RuntimeValue::UNIT);
        // SAFETY: `b` is freshly allocated with `words.len()` payload slots.
        unsafe { write_block_words_unchecked(b, &words) };
        b
    })
}

/// Extracts the constructor name from an `Object_tag` exception tag `value` (`"Exn"` fallback).
///
/// # Arguments
/// * `tag_rv` - Registered exception constructor [`RuntimeValue`].
///
/// # Returns
/// Constructor name string.
fn extract_exn_ctor_name(tag_rv: RuntimeValue) -> String {
    // SAFETY: `read_field(0)` checks `tag_rv` is a block with `wosize >= 1`; `string_bytes` checks `String_tag`.
    unsafe { tag_rv.read_field(0) }
        .ok()
        .and_then(|name_rv| unsafe { name_rv.string_bytes().ok() })
        .map_or_else(
            || String::from("Exn"),
            |bytes| String::from_utf8_lossy(bytes).into_owned(),
        )
}

/// Allocates a unary `[msg, tagged_hash, name_str]` exception packet and raises it non-locally.
///
/// # Arguments
/// * `exn_name` - Registered exception constructor name.
/// * `msg` - Diagnostic message string.
pub(crate) fn raise_named_with_rust_str(exn_name: &str, msg: &str) -> ! {
    let msg_val = with_global_inner(|inner| {
        inner
            .major_heap
            .alloc_string(msg.as_bytes())
            .unwrap_or(RuntimeValue::UNIT)
    });
    let bucket = alloc_exn_packet_named(exn_name, &[msg_val.raw()]);
    // SAFETY: Jumping to active `CamlDomainState::exn_handler` with zero live MutexGuards.
    unsafe { raise_raw_bucket_noreturn(bucket.raw()) }
}

/// Restores `local_roots` and `exn_handler` from `CamlDomainState::exn_handler` and unwinds via
/// [`arch_restore_context`].
///
/// # Arguments
/// * `bucket_bits` - Raw 64-bit OCaml exception packet word.
///
/// # Safety
/// Caller must ensure an active [`ActiveExnTrap`] frame is installed on the current domain's
/// `exn_handler` (via [`catch_caml_exception`] or [`caml_callback_exn`]) and no Rust `Drop` guards
/// are live between this call and the trap frame.
pub(crate) unsafe fn raise_raw_bucket_noreturn(bucket_bits: u64) -> ! {
    let ds = ensure_thread_domain_ptr();
    // SAFETY: `ds` is valid for the current thread; `exn_handler` was set from a 16B-aligned `ActiveExnTrap`.
    let trap_addr = unsafe { (*ds).exn_handler }.expose_provenance();
    let trap_ptr = ptr::with_exposed_provenance::<ActiveExnTrap>(trap_addr);
    // SAFETY: `trap_ptr` points to the live `ActiveExnTrap` on an ancestor stack frame.
    unsafe {
        (*ds).exn_handler = (*trap_ptr).prev_exn_handler;
        (*ds).local_roots = (*trap_ptr).saved_local_roots;
        arch_restore_context(&raw const (*trap_ptr).ctx, bucket_bits)
    }
}

/// Body trampoline invoked by [`arch_try_call`] inside [`catch_caml_exception`].
///
/// # Arguments
/// * `closure_ptr_addr` - Exposed provenance address of stack-pinned `&mut dyn FnMut() -> RuntimeValue`.
///
/// # Returns
/// Raw 64-bit `RuntimeValue` bits.
extern "C" fn catch_trampoline_entry(closure_ptr_addr: usize) -> u64 {
    let fn_ptr =
        ptr::with_exposed_provenance_mut::<&mut dyn FnMut() -> RuntimeValue>(closure_ptr_addr);
    // SAFETY: `fn_ptr` points to the stack-pinned `dyn FnMut` in `catch_caml_exception`.
    let f = unsafe { &mut *fn_ptr };
    f().raw()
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
    let ds = ensure_thread_domain_ptr();
    // SAFETY: `ds` is the current thread's `CamlDomainState`.
    let prev_exn = unsafe { (*ds).exn_handler };
    // SAFETY: `ds` is the current thread's `CamlDomainState`.
    let saved_roots = unsafe { (*ds).local_roots };
    let mut trap = ActiveExnTrap {
        ctx: MachineContext::zeroed(),
        prev_exn_handler: prev_exn,
        saved_local_roots: saved_roots,
    };
    // SAFETY: `trap` is 16B-aligned on the stack for the duration of `arch_try_call`.
    let _ = (&raw mut trap).expose_provenance();
    unsafe { (*ds).exn_handler = (&raw mut trap).cast::<u8>() };

    let mut dyn_ref: &mut dyn FnMut() -> RuntimeValue = &mut body;
    let dyn_addr = (&raw mut dyn_ref).expose_provenance();
    // SAFETY: `&raw mut trap.ctx` is field 0 of `trap` and outlives `catch_trampoline_entry`.
    let outcome = unsafe { arch_try_call(&raw mut trap.ctx, catch_trampoline_entry, dyn_addr) };
    if let ArchCatchOutcome::Returned(_) = outcome {
        // SAFETY: Normal return path restores `prev_exn`.
        unsafe { (*ds).exn_handler = prev_exn };
    }
    outcome
}

/// Allocates a `Custom_tag` (`255`) block with `payload_bytes` inline payload bytes.
///
/// # Arguments
/// * `ops` - Non-null `*const CustomOperations`.
/// * `payload_bytes` - Inline payload byte size.
/// * `dependent_bytes` - Dependent off-heap memory bytes for GC pacing.
///
/// # Returns
/// Allocated `Custom_tag` [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `ops` is null or allocation fails.
pub(crate) fn alloc_custom_internal(
    ops: *const CustomOperations,
    payload_bytes: usize,
    dependent_bytes: usize,
) -> OlangResult<RuntimeValue> {
    if ops.is_null() {
        return Err(OlangError::RuntimeFault {
            subsystem: "custom",
            reason: String::from("caml_alloc_custom: null custom_operations pointer"),
        });
    }
    let payload_words = payload_bytes.div_ceil(8);
    let total_words = payload_words.saturating_add(1);
    let wosize = Wosize::new(u64::try_from(total_words).unwrap_or(0))?;
    let ops_word = u64::try_from(ops.addr()).unwrap_or(0);
    // SAFETY: `ops` was checked non-null.
    let fin_hook = unsafe { (*ops).finalize };
    let mut guard = global_runtime()
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let blk = guard
        .major_heap
        .alloc_shr(wosize, BlockTag::Custom, 0, fin_hook)?;
    let ptr = blk.as_block_ptr()?;
    // SAFETY: Word 0 of `Custom_tag` block stores `ops`.
    unsafe { ptr.write(ops_word) };
    if dependent_bytes >= 65_536 {
        let mut blk_root = blk.raw();
        let root_slots: [*mut u64; 1] = [&raw mut blk_root];
        // SAFETY: `blk_root` is a valid root slot during opportunistic idle pacing slice.
        let _ = unsafe {
            guard
                .major_heap
                .major_slice(MajorSliceMode::Idle { work_budget: 32 }, &root_slots)
        };
    }
    Ok(blk)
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
const unsafe fn c_str_bytes<'a>(ptr: *const c_char) -> &'a [u8] {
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

/// Returns `&Caml_state->local_roots` (`<caml/memory.h>` `CAMLparam*` / `CAMLlocal*`).
///
/// # Returns
/// Non-null `*mut *mut CamlRootsBlock`.
///
/// # Safety
/// Returned pointer addresses the calling thread's TLS `CamlDomainState::local_roots` field.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_local_roots_ptr() -> *mut *mut CamlRootsBlock {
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
pub unsafe extern "C" fn caml_string_length(s: isize) -> usize {
    let v = from_c_val(s);
    // SAFETY: Caller guarantees `s` is a live `String_tag` block.
    or_raise_invalid_arg(unsafe { v.string_len() })
}

/// Generational GC write barrier storing `val` into `*fp` (`<caml/memory.h>` `Store_field`).
///
/// # Arguments
/// * `fp` - Destination field pointer `&Field(block, offset)`.
/// * `val` - Uniform OCaml `value` to write.
///
/// # Safety
/// Caller must ensure `fp` points to a valid mutable heap-block field word.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_modify(fp: *mut isize, val: isize) {
    if fp.is_null() {
        return;
    }
    let sp_anchor: u64 = 0;
    let caller_sp = (&raw const sp_anchor).addr();
    let field_u64 = fp.cast::<u64>();
    let mut new_rv = from_c_val(val);
    if NEXT_THREAD_DOMAIN_ID.load(Ordering::Relaxed) > 1 {
        let should_promote = with_thread_domain(|tctx| {
            let ystart = tctx.state.young_start.addr();
            let yend = tctx.state.young_end.addr();
            let val_addr = usize::try_from(new_rv.raw()).unwrap_or(0);
            let dst_addr = fp.addr();
            new_rv.is_block()
                && val_addr >= ystart
                && val_addr <= yend
                && !(dst_addr >= ystart && dst_addr <= yend)
        });
        if should_promote {
            let [promoted] = concurrency_and_gc::ensure_promoted_to_major([new_rv], caller_sp);
            new_rv = promoted;
        }
    }
    with_thread_domain(|tctx| {
        let mut guard = global_runtime()
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // SAFETY: `field_u64` is a valid heap block slot supplied by the caller.
        let _ = unsafe {
            caml_modify_barrier(
                &tctx.state,
                &mut tctx.remembered,
                &mut guard.major_heap,
                field_u64,
                new_rv,
            )
        };
    });
}

/// Initializing store into an uninitialized heap block slot (`<caml/memory.h>`).
///
/// # Arguments
/// * `fp` - Destination slot `&Field(block, offset)`.
/// * `val` - Initial OCaml `value`.
///
/// # Safety
/// Caller must ensure `fp` is a valid writable slot inside a freshly allocated block.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_initialize(fp: *mut isize, val: isize) {
    // SAFETY: Delegating to `caml_modify` preserves major->young remembered-set invariants safely.
    unsafe { caml_modify(fp, val) };
}

/// Registers a C global `value` root (`<caml/memory.h>`).
///
/// # Arguments
/// * `root_addr` - Address of static/global `value` variable.
///
/// # Safety
/// Caller must keep `root_addr` valid and word-aligned until `caml_remove_global_root`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_register_global_root(root_addr: *mut isize) {
    let mut guard = global_runtime()
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _ = guard.global_roots.register_global(root_addr.cast::<u64>());
}

/// Unregisters a C global `value` root (`<caml/memory.h>`).
///
/// # Arguments
/// * `root_addr` - Previously registered `value *` address.
///
/// # Safety
/// Safe for any pointer previously passed to `caml_register_global_root`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_remove_global_root(root_addr: *mut isize) {
    let mut guard = global_runtime()
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.global_roots.remove_global(root_addr.cast::<u64>());
}

/// Registers a generational C global `value` root (`<caml/memory.h>`).
///
/// # Arguments
/// * `root_addr` - Address of generational global `value` variable.
///
/// # Safety
/// Caller must keep `root_addr` valid until `caml_remove_generational_global_root`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_register_generational_global_root(root_addr: *mut isize) {
    let mut guard = global_runtime()
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _ = guard
        .global_roots
        .register_generational(root_addr.cast::<u64>());
}

/// Unregisters a generational C global `value` root (`<caml/memory.h>`).
///
/// # Arguments
/// * `root_addr` - Previously registered generational `value *` address.
///
/// # Safety
/// Safe for any pointer previously passed to `caml_register_generational_global_root`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_remove_generational_global_root(root_addr: *mut isize) {
    let mut guard = global_runtime()
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard
        .global_roots
        .remove_generational(root_addr.cast::<u64>());
}

/// Updates a generational global root slot to `newval` (`<caml/memory.h>`).
///
/// # Arguments
/// * `root_addr` - Registered generational global root slot.
/// * `newval` - Replacement OCaml `value`.
///
/// # Safety
/// Caller must pass a valid writable `value *` slot.
#[unsafe(no_mangle)]
pub const unsafe extern "C" fn caml_modify_generational_global_root(
    root_addr: *mut isize,
    newval: isize,
) {
    if !root_addr.is_null() {
        // SAFETY: `root_addr` was checked non-null; generational roots are scanned by minor/major GC.
        unsafe { root_addr.write(newval) };
    }
}

/// Internal heap allocation helper routing `<= MAX_YOUNG_WOSIZE` to the young bump arena
/// (triggering minor promotion on overflow) and larger blocks directly to `MajorHeap`.
///
/// # Arguments
/// * `wosize` - Payload word count (`0` returns canonical atom).
/// * `tag_byte` - Raw header tag byte.
/// * `target` - [`AllocTarget::YoungPreferred`] or [`AllocTarget::MajorOnly`].
///
/// # Returns
/// Allocated [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on invalid `wosize` or allocation failure.
pub(crate) fn alloc_block_internal(
    wosize: usize,
    tag_byte: u8,
    target: AllocTarget,
) -> OlangResult<RuntimeValue> {
    let tag = BlockTag::from_byte(tag_byte);
    if wosize == 0 {
        return Ok(RuntimeValue::atom(tag));
    }
    let wo = Wosize::new(u64::try_from(wosize).unwrap_or(u64::MAX))?;
    if target == AllocTarget::YoungPreferred && wo.words() <= MAX_YOUNG_WOSIZE {
        let first_try_res = with_thread_domain(|tctx| {
            // SAFETY: `tctx.state` owns the thread's valid minor bump arena.
            unsafe {
                try_alloc_young(
                    &mut tctx.state,
                    wo,
                    tag,
                    RuntimeValue::UNIT.raw(),
                    &mut tctx.minor_stats,
                )
            }
        });
        if let Some(young_blk) = first_try_res? {
            return Ok(young_blk);
        }
        promote_current_domain_minor()?;
        let second_try_res = with_thread_domain(|tctx| {
            // SAFETY: Minor arena was just reset by `promote_current_domain_minor`.
            unsafe {
                try_alloc_young(
                    &mut tctx.state,
                    wo,
                    tag,
                    RuntimeValue::UNIT.raw(),
                    &mut tctx.minor_stats,
                )
            }
        });
        if let Some(young_blk) = second_try_res? {
            return Ok(young_blk);
        }
    }
    let mut guard = global_runtime()
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard
        .major_heap
        .alloc_shr(wo, tag, RuntimeValue::UNIT.raw(), None)
}

/// Allocates a block of `wosize` words with `tag` (`<caml/alloc.h>`).
///
/// # Arguments
/// * `wosize` - Payload word count (`0` returns canonical atom).
/// * `tag` - Block tag byte.
///
/// # Returns
/// Newly allocated `value`.
///
/// # Safety
/// Caller must ensure live `value` locals are rooted via `CAMLparam*` / `CAMLlocal*`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_alloc(wosize: usize, tag: u8) -> isize {
    to_c_val(or_raise_invalid_arg(alloc_block_internal(
        wosize,
        tag,
        AllocTarget::YoungPreferred,
    )))
}

/// Allocates a small young block (`1 <= wosize <= Max_young_wosize`, `<caml/alloc.h>`).
///
/// # Arguments
/// * `wosize` - Payload word count (`1..=256`).
/// * `tag` - Block tag byte.
///
/// # Returns
/// Newly allocated young `value`.
///
/// # Safety
/// Caller must initialize all `wosize` fields before the next GC safepoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_alloc_small(wosize: usize, tag: u8) -> isize {
    let res = if wosize == 0 || u64::try_from(wosize).unwrap_or(u64::MAX) > MAX_YOUNG_WOSIZE {
        Err(OlangError::RuntimeFault {
            subsystem: "alloc",
            reason: format!("caml_alloc_small: wosize {wosize} outside 1..={MAX_YOUNG_WOSIZE}"),
        })
    } else {
        alloc_block_internal(wosize, tag, AllocTarget::YoungPreferred)
    };
    to_c_val(or_raise_invalid_arg(res))
}

/// Allocates a block directly in the shared non-moving major heap (`<caml/alloc.h>`).
///
/// # Arguments
/// * `wosize` - Payload word count.
/// * `tag` - Block tag byte.
///
/// # Returns
/// Newly allocated major-heap `value`.
///
/// # Safety
/// Safe when called from an attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_alloc_shr(wosize: usize, tag: u8) -> isize {
    to_c_val(or_raise_invalid_arg(alloc_block_internal(
        wosize,
        tag,
        AllocTarget::MajorOnly,
    )))
}

/// Allocates a `tag = 0` tuple of `wosize` words (`<caml/alloc.h>`).
///
/// # Arguments
/// * `wosize` - Tuple arity.
///
/// # Returns
/// Newly allocated tuple `value`.
///
/// # Safety
/// Caller must root live locals across potential GC.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_alloc_tuple(wosize: usize) -> isize {
    // SAFETY: Same invariants as `caml_alloc(wosize, 0)`.
    unsafe { caml_alloc(wosize, 0) }
}

/// Allocates an uninitialized/zero-padded `String_tag` block of `len_bytes` (`<caml/alloc.h>`).
///
/// # Arguments
/// * `len_bytes` - String byte length.
///
/// # Returns
/// Newly allocated `String_tag` `value`.
///
/// # Safety
/// Caller must root live locals across potential GC.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_alloc_string(len_bytes: usize) -> isize {
    let res = {
        let mut guard = global_runtime()
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.major_heap.alloc_string(&vec![0_u8; len_bytes])
    };
    to_c_val(or_raise_invalid_arg(res))
}

/// Allocates an OCaml `string` initialized from `bytes[0..len_bytes]` (`<caml/alloc.h>`).
///
/// # Arguments
/// * `len_bytes` - Number of bytes to copy.
/// * `bytes` - Source byte pointer (may be `NULL` when `len_bytes == 0`).
///
/// # Returns
/// Newly allocated `String_tag` `value`.
///
/// # Safety
/// Caller must ensure `bytes` points to at least `len_bytes` readable bytes when `len_bytes > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_alloc_initialized_string(
    len_bytes: usize,
    bytes: *const c_char,
) -> isize {
    let res = if len_bytes > 0 && bytes.is_null() {
        Err(OlangError::RuntimeFault {
            subsystem: "alloc",
            reason: String::from("caml_alloc_initialized_string: null source with len_bytes > 0"),
        })
    } else {
        let slice = if len_bytes == 0 {
            &[][..]
        } else {
            // SAFETY: `bytes` was checked non-null and `len_bytes > 0`.
            unsafe { core::slice::from_raw_parts(bytes.cast::<u8>(), len_bytes) }
        };
        let mut guard = global_runtime()
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.major_heap.alloc_string(slice)
    };
    to_c_val(or_raise_invalid_arg(res))
}

/// Allocates an OCaml `string` copied from NUL-terminated `c_str` (`<caml/alloc.h>`).
///
/// # Arguments
/// * `c_str` - NUL-terminated C string (`NULL` produces `""`).
///
/// # Returns
/// Newly allocated `String_tag` `value`.
///
/// # Safety
/// Caller must pass `NULL` or a valid NUL-terminated C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_copy_string(c_str: *const c_char) -> isize {
    // SAFETY: `c_str` is `NULL` or NUL-terminated per contract.
    let bytes = unsafe { c_str_bytes(c_str) };
    // SAFETY: `bytes` is a valid slice.
    unsafe { caml_alloc_initialized_string(bytes.len(), bytes.as_ptr().cast::<c_char>()) }
}

/// Boxes an IEEE-754 `double` into a `Double_tag` (`253`) block (`<caml/alloc.h>`).
///
/// # Arguments
/// * `d` - Unboxed `f64`.
///
/// # Returns
/// Boxed `Double_tag` `value`.
///
/// # Safety
/// Safe on any attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_copy_double(d: f64) -> isize {
    let res = {
        let mut guard = global_runtime()
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.major_heap.alloc_double(d)
    };
    to_c_val(or_raise_invalid_arg(res))
}

/// Boxes a signed `int32_t` into a `Custom_tag` (`"_i"`) block (`<caml/alloc.h>`).
///
/// # Arguments
/// * `i` - Signed 32-bit integer.
///
/// # Returns
/// Boxed `int32` `value`.
///
/// # Safety
/// Safe on any attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_copy_int32(i: i32) -> isize {
    let res = {
        let mut guard = global_runtime()
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        alloc_boxed_int32(&mut guard.major_heap, i)
    };
    to_c_val(or_raise_invalid_arg(res))
}

/// Boxes a signed `int64_t` into a `Custom_tag` (`"_j"`) block (`<caml/alloc.h>`).
///
/// # Arguments
/// * `i` - Signed 64-bit integer.
///
/// # Returns
/// Boxed `int64` `value`.
///
/// # Safety
/// Safe on any attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_copy_int64(i: i64) -> isize {
    let res = {
        let mut guard = global_runtime()
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        alloc_boxed_int64(&mut guard.major_heap, i)
    };
    to_c_val(or_raise_invalid_arg(res))
}

/// Boxes a signed `intnat` into a `Custom_tag` (`"_n"`) block (`<caml/alloc.h>`).
///
/// # Arguments
/// * `i` - Signed native word integer.
///
/// # Returns
/// Boxed `nativeint` `value`.
///
/// # Safety
/// Safe on any attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_copy_nativeint(i: isize) -> isize {
    let res = {
        let mut guard = global_runtime()
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        alloc_boxed_nativeint(&mut guard.major_heap, i64::try_from(i).unwrap_or(0))
    };
    to_c_val(or_raise_invalid_arg(res))
}

/// Allocates a flat `Double_array_tag` (`254`) float array of `len` elements (`<caml/alloc.h>`).
///
/// # Arguments
/// * `len` - Number of `double` elements (`0` returns `Atom(0)`).
///
/// # Returns
/// Allocated float array `value`.
///
/// # Safety
/// Safe on any attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_alloc_float_array(len: usize) -> isize {
    if len == 0 {
        return to_c_val(RuntimeValue::atom(BlockTag::Structured(0)));
    }
    let res = Wosize::new(u64::try_from(len).unwrap_or(u64::MAX)).and_then(|wo| {
        let mut guard = global_runtime()
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .major_heap
            .alloc_shr(wo, BlockTag::DoubleArray, 0, None)
    });
    to_c_val(or_raise_invalid_arg(res))
}

/// Wraps `v` in `Some v` (1-word tag-0 block, `<caml/alloc.h>`).
///
/// # Arguments
/// * `v` - Inner `value`.
///
/// # Returns
/// Newly allocated `Some v` block.
///
/// # Safety
/// Caller must ensure `v` is a valid OCaml `value`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_alloc_some(v: isize) -> isize {
    let blk = or_raise_invalid_arg(alloc_block_internal(1, 0, AllocTarget::YoungPreferred));
    // SAFETY: `blk` is a freshly allocated 1-word block.
    unsafe { write_block_words_unchecked(blk, &[from_c_val(v).raw()]) };
    to_c_val(blk)
}

/// Raises pre-built exception packet `bucket` (`<caml/fail.h>`).
///
/// # Arguments
/// * `bucket` - Allocated OCaml exception packet `value`.
///
/// # Safety
/// Must be called inside an active OCaml exception trap (`catch_caml_exception` / `caml_callback_exn`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_raise(bucket: isize) -> ! {
    // SAFETY: Caller guarantees an active `exn_handler` trap frame.
    unsafe { raise_raw_bucket_noreturn(from_c_val(bucket).raw()) }
}

/// Raises a nullary exception constructor `tag` (`<caml/fail.h>`).
///
/// # Arguments
/// * `tag` - Registered exception constructor `value`.
///
/// # Safety
/// Must be called inside an active OCaml exception trap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_raise_constant(tag: isize) -> ! {
    let name = extract_exn_ctor_name(from_c_val(tag));
    let bucket = alloc_exn_packet_named(&name, &[]);
    // SAFETY: Unwinding to active exception trap.
    unsafe { raise_raw_bucket_noreturn(bucket.raw()) }
}

/// Raises unary exception constructor `(tag, arg)` (`<caml/fail.h>`).
///
/// # Arguments
/// * `tag` - Registered exception constructor `value`.
/// * `arg` - Exception payload `value`.
///
/// # Safety
/// Must be called inside an active OCaml exception trap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_raise_with_arg(tag: isize, arg: isize) -> ! {
    let name = extract_exn_ctor_name(from_c_val(tag));
    let bucket = alloc_exn_packet_named(&name, &[from_c_val(arg).raw()]);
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
pub unsafe extern "C" fn caml_raise_with_string(tag: isize, msg: *const c_char) -> ! {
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
pub unsafe extern "C" fn caml_raise_sys_error(msg: isize) -> ! {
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

/// Applies `closure` to `arg` (`<caml/callback.h>`).
///
/// # Arguments
/// * `closure` - OCaml `Closure_tag` `value`.
/// * `arg` - Argument `value`.
///
/// # Returns
/// Closure return `value`.
///
/// # Safety
/// Caller must pass a valid live closure `value`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_callback(closure: isize, arg: isize) -> isize {
    let ds = ensure_thread_domain_ptr();
    // SAFETY: Delegating to `olang_rt_apply1`.
    let res = unsafe {
        runtime_ops::olang_rt_apply1(
            ds,
            i64::from_ne_bytes(closure.to_ne_bytes()),
            i64::from_ne_bytes(arg.to_ne_bytes()),
        )
    };
    isize::from_ne_bytes(res.to_ne_bytes())
}

/// Applies `closure` to `arg1`, `arg2` (`<caml/callback.h>`).
///
/// # Arguments
/// * `closure` - OCaml `Closure_tag` `value`.
/// * `arg1` - First argument.
/// * `arg2` - Second argument.
///
/// # Returns
/// Closure return `value`.
///
/// # Safety
/// Caller must pass a valid live closure `value`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_callback2(closure: isize, arg1: isize, arg2: isize) -> isize {
    let mut pair = [arg1, arg2];
    // SAFETY: `pair` has 2 elements.
    unsafe { caml_callbackN(closure, 2, pair.as_mut_ptr()) }
}

/// Applies `closure` to `arg1`, `arg2`, `arg3` (`<caml/callback.h>`).
///
/// # Arguments
/// * `closure` - OCaml `Closure_tag` `value`.
/// * `arg1` - First argument.
/// * `arg2` - Second argument.
/// * `arg3` - Third argument.
///
/// # Returns
/// Closure return `value`.
///
/// # Safety
/// Caller must pass a valid live closure `value`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_callback3(
    closure: isize,
    arg1: isize,
    arg2: isize,
    arg3: isize,
) -> isize {
    let mut triple = [arg1, arg2, arg3];
    // SAFETY: `triple` has 3 elements.
    unsafe { caml_callbackN(closure, 3, triple.as_mut_ptr()) }
}

/// Applies `closure` to `narg` arguments in `args` (`<caml/callback.h>`).
///
/// # Arguments
/// * `closure` - OCaml `Closure_tag` `value`.
/// * `narg` - Argument count (`>= 1`).
/// * `args` - Pointer to `narg` `value`s.
///
/// # Returns
/// Closure return `value`.
///
/// # Safety
/// Caller must ensure `args` points to `narg` valid `value`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_callbackN(closure: isize, narg: i32, args: *mut isize) -> isize {
    let ds = ensure_thread_domain_ptr();
    // SAFETY: Delegating to `olang_rt_apply_n`.
    let res = unsafe {
        runtime_ops::olang_rt_apply_n(
            ds,
            i64::from_ne_bytes(closure.to_ne_bytes()),
            i64::from(narg),
            args.cast_const().cast::<i64>(),
        )
    };
    isize::from_ne_bytes(res.to_ne_bytes())
}

/// Encodes an [`ArchCatchOutcome`] into `<caml/callback.h>` `caml_callback*_exn` return format.
///
/// # Arguments
/// * `outcome` - [`ArchCatchOutcome`].
///
/// # Returns
/// Normal `value` or `(bucket | 2)`.
const fn encode_exn_outcome(outcome: ArchCatchOutcome) -> isize {
    match outcome {
        ArchCatchOutcome::Returned(bits) => isize::from_ne_bytes(bits.to_ne_bytes()),
        ArchCatchOutcome::Raised(bucket_bits) => {
            isize::from_ne_bytes(bucket_bits.to_ne_bytes()) | EXCEPTION_RESULT_TAG
        }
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
pub unsafe extern "C" fn caml_callback_exn(closure: isize, arg: isize) -> isize {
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
pub unsafe extern "C" fn caml_callback2_exn(closure: isize, arg1: isize, arg2: isize) -> isize {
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
    closure: isize,
    arg1: isize,
    arg2: isize,
    arg3: isize,
) -> isize {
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
pub unsafe extern "C" fn caml_callbackN_exn(closure: isize, narg: i32, args: *mut isize) -> isize {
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
/// Stable `*const isize` slot pointer, or `NULL` if unregistered.
///
/// # Safety
/// Caller must pass `NULL` or a valid NUL-terminated C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_named_value(name: *const c_char) -> *const isize {
    if name.is_null() {
        return ptr::null();
    }
    // SAFETY: `name` was checked non-null.
    let key = String::from_utf8_lossy(unsafe { c_str_bytes(name) });
    let guard = global_runtime()
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard
        .named_values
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
pub unsafe extern "C" fn caml_register_named_value(name_val: isize, val: isize) -> isize {
    let key_rv = from_c_val(name_val);
    // SAFETY: Caller guarantees `name_val` is a `String_tag` block.
    let bytes = or_raise_invalid_arg(unsafe { key_rv.string_bytes() }).to_vec();
    let key = String::from_utf8_lossy(&bytes).into_owned();
    with_global_inner(|inner| {
        if let Some(existing) = inner.named_values.get_mut(&key) {
            **existing = val;
        } else {
            let mut slot = Box::new(val);
            let slot_u64 = (&raw mut *slot).cast::<u64>();
            let _ = inner.global_roots.register_global(slot_u64);
            inner.named_values.insert(key, slot);
        }
    });
    to_c_val(RuntimeValue::UNIT)
}

/// Initializes the `olang-rt` domain state for the calling C `main` thread (`<caml/callback.h>`).
///
/// # Arguments
/// * `argv` - Optional C argument vector (unused when embedded as a library).
///
/// # Safety
/// Safe to invoke once or idempotently on the host process main thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_startup(argv: *mut *mut c_char) {
    let _ = argv;
    let _ = ensure_thread_domain_ptr();
}

/// Legacy alias for [`caml_startup`] (`<caml/callback.h>`).
///
/// # Arguments
/// * `argv` - Optional C argument vector.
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
    size: usize,
    mem: usize,
    max: usize,
) -> isize {
    let _ = max;
    to_c_val(or_raise_invalid_arg(alloc_custom_internal(ops, size, mem)))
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
    size: usize,
    mem: usize,
) -> isize {
    to_c_val(or_raise_invalid_arg(alloc_custom_internal(ops, size, mem)))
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
    // SAFETY: `id_ptr` is a valid NUL-terminated C string.
    let id = unsafe { c_str_bytes(id_ptr) }.to_vec();
    let mut guard = global_runtime()
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.custom_ops.insert(id, ops.addr());
}

/// Releases the current domain's mutator participation for blocking C calls (`<caml/threads.h>`).
///
/// # Safety
/// Caller must not dereference or allocate OCaml heap blocks until `caml_acquire_runtime_system`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_release_runtime_system() {
    let ds = ensure_thread_domain_ptr();
    // SAFETY: `ds` is valid on the calling thread.
    let dom = DomainId(unsafe { (*ds).domain_id });
    let _ = global_runtime().stw.enter_blocking_section(dom);
}

/// Re-acquires the current domain's mutator participation after a blocking C call (`<caml/threads.h>`).
///
/// # Safety
/// Must pair with a prior `caml_release_runtime_system` / `caml_enter_blocking_section` on this thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_acquire_runtime_system() {
    let ds = ensure_thread_domain_ptr();
    // SAFETY: `ds` is valid on the calling thread.
    let dom = DomainId(unsafe { (*ds).domain_id });
    let _ = global_runtime().stw.leave_blocking_section(dom);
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
/// # Returns
/// `1` on success, `0` on allocation failure.
///
/// # Safety
/// Safe to invoke from any foreign POSIX thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_c_thread_register() -> i32 {
    i32::from(!ensure_thread_domain_ptr().is_null())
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
    let tid = std::thread::current().id();
    let was_attached = thread_domain_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains_key(&tid);
    if was_attached {
        let _ = promote_current_domain_minor();
    }
    let removed = thread_domain_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&tid);
    i32::from(removed.is_some())
}

/// Extracts an `OcamlInt63` raw `i64` from C `value` `v` (raising `Invalid_argument` if `v` is a block).
///
/// # Arguments
/// * `v` - C `value`.
///
/// # Returns
/// Untagged signed 63-bit integer.
pub(crate) fn untag_c_int(v: isize) -> i64 {
    or_raise_invalid_arg(from_c_val(v).to_int63().map(OcamlInt63::raw))
}
