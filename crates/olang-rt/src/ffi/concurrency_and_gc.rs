// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Multicore `Domain`/`DLS`/`Mutex`/`Condition`, `Lazy`/`Weak`/`Ephemeron`/`Gc`/`finalise`,
//! `Array`/`Obj`/`Sys`, and exact `%gc_frame` native stack root scanning for `olang-rt`.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{JoinHandle, ThreadId};
use std::time::{SystemTime, UNIX_EPOCH};

use olang_error::OlangResult;
use olang_types::ocaml_abi::{BlockTag, OcamlInt63, Wosize};

use crate::arch::ArchCatchOutcome;
use crate::domain::{CamlRootsBlock, DomainId, DomainOutcome};
use crate::gc_major::{
    EphemeronId, FinalizerCallbackId, LazyEvalOutcome, LazyForceMode, MajorHeap, MajorSliceMode,
    RunnableFinalizer, WeakArrayId,
};
use crate::gc_minor::{MinorRootBundle, collect_minor};
use crate::marshal::alloc_boxed_nativeint;
use crate::ports::HostMemoryPort;
use crate::value::{
    CONT_TAG_BYTE, DOUBLE_ARRAY_TAG_BYTE, DecodedHeader, FORWARD_TAG_BYTE, LAZY_TAG_BYTE,
    RuntimeValue,
};

use super::{
    AllocTarget, GlobalFfiInner, ThreadDomainContext, active_thread_domain_count,
    alloc_block_internal, caml_acquire_runtime_system, caml_release_runtime_system,
    catch_caml_exception, detach_current_thread_domain, ensure_thread_domain_ptr,
    fiber_engine::dispatch_effect_stdlib_prim, or_raise_invalid_arg, raise_named_with_rust_str,
    raise_raw_bucket_noreturn, register_named_value_rust, runtime_ops::olang_rt_apply1,
    with_global_inner, with_thread_domain, write_block_words_unchecked,
};

/// Monotonic identifier generator for OS mutexes, condition variables, and spawned domains.
static NEXT_SYNC_HANDLE_ID: AtomicI64 = AtomicI64::new(1);

/// Safe error-checking OS mutex (`PTHREAD_MUTEX_ERRORCHECK` semantics) backing `Mutex.t`.
struct ManagedMutex {
    /// Current lock holder (`None` when unlocked, `Some(tid)` when held by `tid`).
    owner: Mutex<Option<ThreadId>>,
    /// Queue of threads waiting for `owner` to become `None`.
    ready_cv: Condvar,
}

impl ManagedMutex {
    /// Creates an unlocked [`ManagedMutex`].
    const fn new() -> Self {
        Self {
            owner: Mutex::new(None),
            ready_cv: Condvar::new(),
        }
    }

    /// Acquires this mutex on the calling thread, raising `Sys_error` on recursive self-deadlock.
    fn lock_current(&self) {
        let me = std::thread::current().id();
        let mut guard = self
            .owner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if *guard == Some(me) {
            drop(guard);
            raise_named_with_rust_str("Sys_error", "Mutex.lock: Resource deadlock avoided");
        }
        while guard.is_some() {
            guard = self
                .ready_cv
                .wait(guard)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        *guard = Some(me);
    }

    /// Attempts non-blocking acquisition on the calling thread.
    fn try_lock_current(&self) -> bool {
        let me = std::thread::current().id();
        let mut guard = self
            .owner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.is_none() {
            *guard = Some(me);
            true
        } else {
            false
        }
    }

    /// Releases this mutex, raising `Sys_error` if not currently held by the calling thread.
    fn unlock_current(&self) {
        let me = std::thread::current().id();
        let mut guard = self
            .owner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if *guard != Some(me) {
            drop(guard);
            raise_named_with_rust_str("Sys_error", "Mutex.unlock: Operation not permitted");
        }
        *guard = None;
        drop(guard);
        self.ready_cv.notify_one();
    }
}

/// Safe condition variable backing `Condition.t` (`caml_ml_condition_*`).
struct ManagedCondvar {
    /// Monotonic signal generation counter guarding wait/notify pairing.
    epoch: Mutex<u64>,
    /// Underlying OS condition variable.
    cv: Condvar,
}

/// Global registry of live `Mutex.t` handles.
fn mutex_table() -> &'static Mutex<BTreeMap<i64, Arc<ManagedMutex>>> {
    static TABLE: OnceLock<Mutex<BTreeMap<i64, Arc<ManagedMutex>>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Global registry of live `Condition.t` handles.
fn condvar_table() -> &'static Mutex<BTreeMap<i64, Arc<ManagedCondvar>>> {
    static TABLE: OnceLock<Mutex<BTreeMap<i64, Arc<ManagedCondvar>>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Global registry of unjoined `Domain.raw_domain` OS thread handles.
fn spawned_domain_table() -> &'static Mutex<BTreeMap<i64, JoinHandle<()>>> {
    static TABLE: OnceLock<Mutex<BTreeMap<i64, JoinHandle<()>>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Walks `[young_ptr .. young_end)` header-by-header to build the exact set of allocated young
/// block `RuntimeValue` addresses on `tctx`.
fn build_exact_young_block_set(tctx: &ThreadDomainContext) -> HashSet<u64> {
    let mut set = HashSet::new();
    let yp = tctx.state.young_ptr.addr();
    let yend = tctx.state.young_end.addr();
    let ystart = tctx.state.young_start.addr();
    if yp < ystart || yp >= yend || yp.trailing_zeros() < 3 {
        return set;
    }
    let mut cur = yp;
    while cur.saturating_add(8) <= yend {
        let hdr_ptr = core::ptr::with_exposed_provenance::<u64>(cur);
        // SAFETY: `cur` lies within the mapped 8-byte-aligned `[young_ptr .. young_end)` region.
        let raw_hdr = unsafe { hdr_ptr.read() };
        let hdr = DecodedHeader::from_raw(raw_hdr);
        let step_words = usize::try_from(hdr.wosize_words.saturating_add(1)).unwrap_or(0);
        if step_words == 0 {
            break;
        }
        let next = cur.saturating_add(step_words.saturating_mul(8));
        if next > yend {
            break;
        }
        let val_addr = u64::try_from(cur.saturating_add(8)).unwrap_or(0);
        set.insert(val_addr);
        cur = next;
    }
    set
}

/// Scans 8-byte-aligned native stack words in `ranges`, returning mutable slot pointers whose
/// contents satisfy `pred`.
fn scan_native_stack_ranges<F: Fn(u64) -> bool>(
    ranges: &[(usize, usize)],
    pred: F,
) -> Vec<*mut u64> {
    let mut out = Vec::new();
    for &(low, high) in ranges {
        let mut aligned = (low.saturating_add(7)) & !7_usize;
        while aligned.saturating_add(8) <= high {
            let slot_ptr = core::ptr::with_exposed_provenance_mut::<u64>(aligned);
            // SAFETY: `[low .. high)` is an active or suspended fiber/thread stack on this thread.
            let word = unsafe { slot_ptr.read() };
            if pred(word) {
                out.push(slot_ptr);
            }
            aligned = aligned.saturating_add(8);
        }
    }
    out
}

/// Appends every slot pointer from a `CAMLparam` / `CAMLlocal` [`CamlRootsBlock`] chain to `out`.
unsafe fn collect_caml_roots_chain_slots(mut head: *mut CamlRootsBlock, out: &mut Vec<*mut u64>) {
    while !head.is_null() {
        // SAFETY: `head` points to a valid `CAMLparam` frame on an active or suspended stack.
        let frame = unsafe { &*head };
        let tables = usize::try_from(frame.ntables.max(0)).unwrap_or(0).min(5);
        let items = usize::try_from(frame.nitems.max(0)).unwrap_or(0);
        for &tbl in frame.tables.iter().take(tables) {
            if !tbl.is_null() {
                for i in 0..items {
                    // SAFETY: Each registered table has `nitems` contiguous `u64` value slots.
                    out.push(unsafe { tbl.add(i) });
                }
            }
        }
        head = frame.next;
    }
}

/// Appends scannable field pointers of `MajorHeap` blocks that currently hold young values in
/// `young_set` (covering lock-free `Atomic.compare_and_set` / `Atomic.exchange` writes).
fn collect_major_to_young_atomic_slots(
    major_heap: &MajorHeap<HostMemoryPort>,
    young_set: &HashSet<u64>,
    out: &mut Vec<*mut u64>,
) {
    if young_set.is_empty() {
        return;
    }
    for addr in major_heap.live_block_addresses() {
        let rv = RuntimeValue::from_raw(addr);
        // SAFETY: `addr` is a registered live block in `major_heap`.
        let Ok(hdr) = (unsafe { rv.read_header() }) else {
            continue;
        };
        if !hdr.is_scannable() {
            continue;
        }
        let Ok(base) = rv.as_block_ptr() else {
            continue;
        };
        let n = usize::try_from(hdr.wosize_words).unwrap_or(0);
        let start = usize::from(hdr.tag == BlockTag::Closure);
        for idx in start..n {
            // SAFETY: `idx < wosize_words` on live block `rv`.
            let fptr = unsafe { base.add(idx) };
            let word = unsafe { fptr.read() };
            if young_set.contains(&word) {
                out.push(fptr);
            }
        }
    }
}

/// Promotes all live young blocks on `tctx` (scanning `%gc_frame` native stack slots, suspended
/// fibers, `dls_state`, `local_roots`, `globals`, and `MajorHeap` fields) into `inner.major_heap`.
pub(super) fn promote_domain_minor_with_sp(
    tctx: &mut ThreadDomainContext,
    inner: &mut GlobalFfiInner,
    caller_sp: usize,
) -> OlangResult<()> {
    let young_set = build_exact_young_block_set(tctx);
    let (mut ranges, mut extra_slots, mut saved_chains) =
        tctx.hw_fibers.active_and_parent_gc_scan_data(caller_sp);
    let (cont_ranges, cont_slots, cont_chains) = tctx.hw_fibers.all_continuations_minor_scan_data();
    ranges.extend(cont_ranges);
    extra_slots.extend(cont_slots);
    saved_chains.extend(cont_chains);

    extra_slots.push(&raw mut *tctx.dls_state);
    for chain in saved_chains {
        // SAFETY: `chain` was saved from a valid fiber's `CamlDomainState::local_roots`.
        unsafe { collect_caml_roots_chain_slots(chain, &mut extra_slots) };
    }
    if !young_set.is_empty() {
        let stack_slots = scan_native_stack_ranges(&ranges, |w| young_set.contains(&w));
        extra_slots.extend(stack_slots);
        collect_major_to_young_atomic_slots(&inner.major_heap, &young_set, &mut extra_slots);
    }

    let GlobalFfiInner {
        major_heap,
        global_roots,
        frametables,
        ..
    } = inner;
    let mut bundle = MinorRootBundle {
        frametables,
        fiber_stacks: &[],
        globals: global_roots,
        remembered_set: &mut tctx.remembered,
        extra_root_slots: &extra_slots,
    };
    // SAFETY: All root slots in `bundle` address valid live 64-bit value locations.
    unsafe {
        collect_minor(
            &mut tctx.state,
            major_heap,
            &mut bundle,
            &mut tctx.minor_stats,
        )
    }
}

/// Discovers all `Cont_tag` continuation IDs transitively reachable from `seed_slots` in
/// `major_heap`, appending each newly reached continuation's suspended fiber stack & handler slots
/// to `seed_slots` until fixed-point convergence.
///
/// # Arguments
/// * `tctx` - Active [`ThreadDomainContext`].
/// * `major_heap` - Shared [`MajorHeap`].
/// * `seed_slots` - Root slot worklist extended with reachable continuation roots.
/// * `use_conservative_stack` - Whether to scan raw stack memory (standalone tests without frametables).
///
/// # Returns
/// Set of transitively reachable continuation IDs.
fn expand_reachable_continuations_fixed_point(
    tctx: &mut ThreadDomainContext,
    major_heap: &MajorHeap<HostMemoryPort>,
    seed_slots: &mut Vec<*mut u64>,
    use_conservative_stack: bool,
) -> BTreeSet<i64> {
    let mut visited_blocks = HashSet::new();
    let mut reached_conts = BTreeSet::new();
    let mut cursor = 0_usize;
    let mut worklist = Vec::new();

    loop {
        while let Some(&s_ptr) = seed_slots.get(cursor) {
            cursor = cursor.saturating_add(1);
            if !s_ptr.is_null() {
                // SAFETY: `s_ptr` is a validated root slot.
                let w = unsafe { s_ptr.read() };
                if major_heap.has_block_raw(w) && visited_blocks.insert(w) {
                    worklist.push(w);
                }
            }
        }
        let Some(blk_raw) = worklist.pop() else {
            if cursor >= seed_slots.len() {
                break;
            }
            continue;
        };
        let rv = RuntimeValue::from_raw(blk_raw);
        // SAFETY: `blk_raw` is a live block in `major_heap`.
        let Ok(hdr) = (unsafe { rv.read_header() }) else {
            continue;
        };
        if hdr.tag.to_byte() == CONT_TAG_BYTE && hdr.wosize_words >= 1 {
            // SAFETY: `Cont_tag` block has at least 1 payload word (`cont_id`).
            let cid = unsafe { rv.read_field(0) }
                .ok()
                .and_then(|v| v.to_int63().ok())
                .map_or(-1, OcamlInt63::raw);
            if cid > 0
                && reached_conts.insert(cid)
                && let Some((range_opt, h_slots, l_chain)) =
                    tctx.hw_fibers.continuation_gc_scan_data(cid)
            {
                seed_slots.extend(h_slots);
                if !l_chain.is_null() {
                    // SAFETY: `l_chain` is the suspended fiber's saved `CAMLparam` chain.
                    unsafe { collect_caml_roots_chain_slots(l_chain, seed_slots) };
                }
                if use_conservative_stack && let Some(r) = range_opt {
                    let s = scan_native_stack_ranges(&[r], |w| major_heap.has_block_raw(w));
                    seed_slots.extend(s);
                }
            }
        }
        enqueue_block_children(rv, hdr, major_heap, &mut visited_blocks, &mut worklist);
    }
    reached_conts
}

/// Pushes scannable child pointers of `rv` onto `worklist` during continuation reachability BFS.
fn enqueue_block_children(
    rv: RuntimeValue,
    hdr: DecodedHeader,
    major_heap: &MajorHeap<HostMemoryPort>,
    visited: &mut HashSet<u64>,
    worklist: &mut Vec<u64>,
) {
    if hdr.is_scannable()
        && hdr.tag.to_byte() != LAZY_TAG_BYTE
        && let Ok(base) = rv.as_block_ptr()
    {
        let n = usize::try_from(hdr.wosize_words).unwrap_or(0);
        let start = usize::from(hdr.tag == BlockTag::Closure);
        for i in start..n {
            // SAFETY: `i < wosize_words`.
            let child = unsafe { base.add(i).read() };
            if major_heap.has_block_raw(child) && visited.insert(child) {
                worklist.push(child);
            }
        }
    } else if (hdr.tag.to_byte() == LAZY_TAG_BYTE || hdr.tag.to_byte() == FORWARD_TAG_BYTE)
        && hdr.wosize_words >= 1
    {
        // SAFETY: `Lazy_tag` / `Forward_tag` block has field 0.
        if let Ok(f0) = unsafe { rv.read_field(0) }
            && major_heap.has_block_raw(f0.raw())
            && visited.insert(f0.raw())
        {
            worklist.push(f0.raw());
        }
    }
}

/// Runs a complete major GC cycle (`Gc.full_major` / `Gc.major` / `Gc.compact`), sweeping dead
/// blocks, clearing dead `Weak`/`Ephemeron` entries, releasing unreachable fibers, and invoking
/// queued `Gc.finalise` and `Gc.finalise_last` callbacks.
pub(super) fn run_full_major_gc_cycle(caller_sp: usize) {
    let runnable = with_thread_domain(|tctx| {
        with_global_inner(|inner| {
            or_raise_invalid_arg(promote_domain_minor_with_sp(tctx, inner, caller_sp));
            if active_thread_domain_count() > 1 {
                return Vec::new();
            }

            let (ranges, mut root_slots, mut saved_chains) =
                tctx.hw_fibers.active_and_parent_gc_scan_data(caller_sp);
            root_slots.push(&raw mut *tctx.dls_state);
            inner.global_roots.collect_slots(&mut root_slots);
            saved_chains.push(tctx.state.local_roots);
            for chain in saved_chains {
                // SAFETY: Valid `CAMLparam` / `%gc_frame` root chains on active/parent stacks.
                unsafe { collect_caml_roots_chain_slots(chain, &mut root_slots) };
            }
            let use_conservative_stack = inner.frametables.is_empty();
            if use_conservative_stack {
                let stack_slots =
                    scan_native_stack_ranges(&ranges, |w| inner.major_heap.has_block_raw(w));
                root_slots.extend(stack_slots);
            }

            let live_conts = expand_reachable_continuations_fixed_point(
                tctx,
                &inner.major_heap,
                &mut root_slots,
                use_conservative_stack,
            );

            // SAFETY: `root_slots` contains only validated `*mut u64` slots.
            or_raise_invalid_arg(unsafe { inner.major_heap.collect_full_major(&root_slots) });
            tctx.hw_fibers.sweep_unreachable_continuations(&live_conts);
            tctx.remembered.clear();

            let mut ready = Vec::new();
            while let Some(fin) = inner.major_heap.pop_runnable_finalizer() {
                ready.push(fin);
            }
            ready
        })
    });

    if !runnable.is_empty() {
        let ds = ensure_thread_domain_ptr();
        for fin in runnable {
            match fin {
                RunnableFinalizer::FirstPass { callback, target } => {
                    // SAFETY: Invoking `Gc.finalise` callback with resurrected `target`.
                    let _ = unsafe {
                        olang_rt_apply1(ds, callback.0.cast_signed(), target.raw().cast_signed())
                    };
                }
                RunnableFinalizer::LastPass { callback } => {
                    // SAFETY: Invoking `Gc.finalise_last` callback with `()`.
                    let _ = unsafe {
                        olang_rt_apply1(
                            ds,
                            callback.0.cast_signed(),
                            RuntimeValue::UNIT.raw().cast_signed(),
                        )
                    };
                }
            }
        }
    }
}

/// Promotes `vals` to `MajorHeap` if any value currently resides in the calling thread's young
/// minor arena, returning the updated post-promotion [`RuntimeValue`] array.
///
/// # Arguments
/// * `vals` - Candidate [`RuntimeValue`] array.
/// * `caller_sp` - Approximate caller stack pointer for root scanning.
///
/// # Returns
/// Post-promotion [`RuntimeValue`] array.
pub(super) fn ensure_promoted_to_major<const N: usize>(
    vals: [RuntimeValue; N],
    caller_sp: usize,
) -> [RuntimeValue; N] {
    let mut raw_words: [u64; N] = vals.map(RuntimeValue::raw);
    let needs_minor = with_thread_domain(|tctx| {
        let ystart = tctx.state.young_start.addr();
        let yend = tctx.state.young_end.addr();
        vals.iter().any(|v| {
            v.is_block() && {
                let a = usize::try_from(v.raw()).unwrap_or(0);
                a >= ystart && a <= yend
            }
        })
    });
    if needs_minor {
        let ds = ensure_thread_domain_ptr();
        // SAFETY: `ds` is valid on the calling thread; `frame` is popped before returning.
        unsafe {
            let tbl_ptr: *mut u64 = raw_words.as_mut_ptr();
            let mut frame = CamlRootsBlock {
                next: (*ds).local_roots,
                ntables: 1,
                nitems: isize::try_from(N).unwrap_or(0),
                tables: [
                    tbl_ptr,
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                ],
            };
            (*ds).local_roots = &raw mut frame;
            with_thread_domain(|tctx| {
                with_global_inner(|inner| {
                    or_raise_invalid_arg(promote_domain_minor_with_sp(tctx, inner, caller_sp));
                });
            });
            (*ds).local_roots = frame.next;
        }
    }
    raw_words.map(RuntimeValue::from_raw)
}

/// Constructs an OCaml `Option` (`None = Val_int(0)`, `Some x = Block(0, [x])`).
fn encode_ocaml_option(opt: Option<RuntimeValue>) -> i64 {
    opt.map_or_else(
        || RuntimeValue::from_i64_wrapping(0).raw().cast_signed(),
        |v| {
            let [promoted] = ensure_promoted_to_major([v], (&raw const v).addr());
            let blk = or_raise_invalid_arg(alloc_block_internal(1, 0, AllocTarget::MajorOnly));
            // SAFETY: `blk` has 1 payload word.
            unsafe { write_block_words_unchecked(blk, &[promoted.raw()]) };
            blk.raw().cast_signed()
        },
    )
}

/// Decodes an OCaml `'a option` (`None` -> `None`, `Some x` -> `Some(x)`).
fn decode_ocaml_option(val: RuntimeValue) -> Option<RuntimeValue> {
    if val.is_immediate() {
        None
    } else {
        // SAFETY: Non-immediate `'a option` is `Some(x)` with field 0 = `x`.
        Some(or_raise_invalid_arg(unsafe { val.read_field(0) }))
    }
}

/// Shallowly clones a heap block into `MajorHeap` (used by `Weak.get_copy` / `Ephemeron.get_*_copy`).
fn shallow_clone_value(val: RuntimeValue) -> RuntimeValue {
    if val.is_immediate() {
        return val;
    }
    // SAFETY: `val` is a live managed block.
    let hdr = or_raise_invalid_arg(unsafe { val.read_header() });
    let n = usize::try_from(hdr.wosize_words).unwrap_or(0);
    if n == 0 {
        return RuntimeValue::atom(hdr.tag);
    }
    let wo = or_raise_invalid_arg(Wosize::new(hdr.wosize_words));
    let dst = or_raise_invalid_arg(with_global_inner(|inner| {
        inner
            .major_heap
            .alloc_shr(wo, hdr.tag, RuntimeValue::UNIT.raw(), None)
    }));
    let s_ptr = or_raise_invalid_arg(val.as_block_ptr());
    let d_ptr = or_raise_invalid_arg(dst.as_block_ptr());
    // SAFETY: Copying `n` payload words from `val` to `dst`.
    unsafe { core::ptr::copy_nonoverlapping(s_ptr, d_ptr, n) };
    dst
}

/// Top-level dispatcher for concurrency, GC, weak/ephemeron, lazy, array, `Obj`, and `Sys` primitives.
pub(super) fn dispatch_concurrency_gc_sys_prim(
    prim: &str,
    params: &[i64],
    caller_sp: usize,
) -> Option<i64> {
    dispatch_effect_stdlib_prim(prim, params)
        .or_else(|| super::bigarray::dispatch_bigarray_stdlib_prim(prim, params))
        .or_else(|| dispatch_array_prim(prim, params, caller_sp))
        .or_else(|| dispatch_obj_prim(prim, params, caller_sp))
        .or_else(|| dispatch_domain_prim(prim, params, caller_sp))
        .or_else(|| dispatch_mutex_cond_prim(prim, params))
        .or_else(|| dispatch_lazy_prim(prim, params, caller_sp))
        .or_else(|| dispatch_weak_prim(prim, params, caller_sp))
        .or_else(|| dispatch_ephemeron_prim(prim, params, caller_sp))
        .or_else(|| dispatch_gc_cycle_and_finaliser_prim(prim, params, caller_sp))
        .or_else(|| dispatch_gc_stats_prim(prim))
        .or_else(|| dispatch_sys_env_prim(prim, params))
        .or_else(|| dispatch_sys_misc_prim(prim, params))
}

/// Extracts `params[idx]` as [`RuntimeValue`] (defaulting to `Val_unit`).
#[inline]
fn param_rv(params: &[i64], idx: usize) -> RuntimeValue {
    RuntimeValue::from_raw(
        params
            .get(idx)
            .copied()
            .unwrap_or(RuntimeValue::UNIT.raw().cast_signed())
            .cast_unsigned(),
    )
}

/// Extracts `params[idx]` as untagged `i64`.
#[inline]
fn param_int(params: &[i64], idx: usize) -> i64 {
    param_rv(params, idx).to_int63().map_or(0, OcamlInt63::raw)
}

/// Dispatches `Array`, `Float.Array`, and `Atomic.make_contended` primitives.
fn dispatch_array_prim(prim: &str, params: &[i64], caller_sp: usize) -> Option<i64> {
    match prim {
        "%floatarray_length" => {
            // SAFETY: Reading `wosize` of `Double_array_tag` block.
            let hdr = or_raise_invalid_arg(unsafe { param_rv(params, 0).read_header() });
            Some(
                RuntimeValue::from_i64_wrapping(i64::try_from(hdr.wosize_words).unwrap_or(0))
                    .raw()
                    .cast_signed(),
            )
        }
        "%floatarray_unsafe_get" | "caml_floatarray_get" => {
            let blk = param_rv(params, 0);
            let idx = usize::try_from(param_int(params, 1)).unwrap_or_else(|_| {
                raise_named_with_rust_str("Invalid_argument", "index out of bounds")
            });
            // SAFETY: `read_double_field` bounds-checks `idx` against `wosize`.
            let f = or_raise_invalid_arg(unsafe { blk.read_double_field(idx) });
            let boxed =
                or_raise_invalid_arg(with_global_inner(|inner| inner.major_heap.alloc_double(f)));
            Some(boxed.raw().cast_signed())
        }
        "%floatarray_unsafe_set" | "caml_floatarray_set" => {
            let blk = param_rv(params, 0);
            let idx = usize::try_from(param_int(params, 1)).unwrap_or_else(|_| {
                raise_named_with_rust_str("Invalid_argument", "index out of bounds")
            });
            // SAFETY: `read_double` and `write_double_field` bounds-check `idx` against `wosize`.
            let f = or_raise_invalid_arg(unsafe { param_rv(params, 2).read_double() });
            or_raise_invalid_arg(unsafe { blk.write_double_field(idx, f) });
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_make_vect" => {
            let Ok(len) = usize::try_from(param_int(params, 0)) else {
                raise_named_with_rust_str("Invalid_argument", "Array.make");
            };
            if len == 0 {
                return Some(
                    RuntimeValue::atom(BlockTag::Structured(0))
                        .raw()
                        .cast_signed(),
                );
            }
            let init_arg = param_rv(params, 1);
            let wo = or_raise_invalid_arg(Wosize::new(u64::try_from(len).unwrap_or(0)));
            // SAFETY: `init_arg` is a valid OCaml value; `read_double` succeeds iff `init_arg` is a `Double_tag` block.
            let (tag, fill_word) = unsafe { init_arg.read_double() }.map_or_else(
                |_| {
                    let [init] = ensure_promoted_to_major([init_arg], caller_sp);
                    (BlockTag::Structured(0), init.raw())
                },
                |f| (BlockTag::DoubleArray, f.to_bits()),
            );
            let arr = or_raise_invalid_arg(with_global_inner(|inner| {
                inner.major_heap.alloc_shr(wo, tag, fill_word, None)
            }));
            Some(arr.raw().cast_signed())
        }
        "caml_floatarray_create" | "caml_make_float_vect" => {
            let Ok(len) = usize::try_from(param_int(params, 0)) else {
                raise_named_with_rust_str("Invalid_argument", "Float.Array.create");
            };
            if len == 0 {
                return Some(
                    RuntimeValue::atom(BlockTag::Structured(0))
                        .raw()
                        .cast_signed(),
                );
            }
            let wo = or_raise_invalid_arg(Wosize::new(u64::try_from(len).unwrap_or(0)));
            let arr = or_raise_invalid_arg(with_global_inner(|inner| {
                inner
                    .major_heap
                    .alloc_shr(wo, BlockTag::DoubleArray, 0, None)
            }));
            Some(arr.raw().cast_signed())
        }
        "caml_atomic_make_contended" => {
            let [init] = ensure_promoted_to_major([param_rv(params, 0)], caller_sp);
            let wo = or_raise_invalid_arg(Wosize::new(16));
            let cell = or_raise_invalid_arg(with_global_inner(|inner| {
                inner
                    .major_heap
                    .alloc_shr(wo, BlockTag::Structured(0), init.raw(), None)
            }));
            Some(cell.raw().cast_signed())
        }
        _ => None,
    }
}

/// Dispatches `Obj` (`%obj_*`, `caml_obj_*`) primitives.
fn dispatch_obj_prim(prim: &str, params: &[i64], caller_sp: usize) -> Option<i64> {
    match prim {
        "%obj_is_int" => Some(
            RuntimeValue::from_bool(param_rv(params, 0).is_immediate())
                .raw()
                .cast_signed(),
        ),
        "%obj_field" | "%field0" => {
            let idx = if prim == "%field0" {
                0
            } else {
                usize::try_from(param_int(params, 1).max(0)).unwrap_or(0)
            };
            let blk = param_rv(params, 0);
            // SAFETY: Reading field `idx` (uniform or `Double_array_tag` block).
            let hdr = or_raise_invalid_arg(unsafe { blk.read_header() });
            if hdr.tag.to_byte() == DOUBLE_ARRAY_TAG_BYTE {
                let f = or_raise_invalid_arg(unsafe { blk.read_double_field(idx) });
                let b = or_raise_invalid_arg(with_global_inner(|inner| {
                    inner.major_heap.alloc_double(f)
                }));
                Some(b.raw().cast_signed())
            } else {
                Some(
                    or_raise_invalid_arg(unsafe { blk.read_field(idx) })
                        .raw()
                        .cast_signed(),
                )
            }
        }
        "%obj_set_field" => Some(obj_set_field_impl(params)),
        "caml_obj_tag" => {
            let rv = param_rv(params, 0);
            let tag_i64 = if rv.is_immediate() {
                1000_i64
            } else {
                // SAFETY: Reading tag byte of live block `rv`.
                i64::from(
                    or_raise_invalid_arg(unsafe { rv.read_header() })
                        .tag
                        .to_byte(),
                )
            };
            Some(RuntimeValue::from_i64_wrapping(tag_i64).raw().cast_signed())
        }
        "caml_obj_block" => {
            let tag_u8 = u8::try_from(param_int(params, 0).clamp(0, 255)).unwrap_or(0);
            let sz = usize::try_from(param_int(params, 1).max(0)).unwrap_or(0);
            Some(
                or_raise_invalid_arg(alloc_block_internal(sz, tag_u8, AllocTarget::MajorOnly))
                    .raw()
                    .cast_signed(),
            )
        }
        "caml_obj_dup" | "caml_obj_with_tag" => Some(obj_dup_or_retag(prim, params, caller_sp)),
        "caml_obj_raw_field" => {
            let ptr = or_raise_invalid_arg(param_rv(params, 0).as_block_ptr());
            let idx = usize::try_from(param_int(params, 1).max(0)).unwrap_or(0);
            // SAFETY: Reading raw 64-bit word at `idx` and boxing as `nativeint`.
            let word = unsafe { ptr.add(idx).read() }.cast_signed();
            let boxed = or_raise_invalid_arg(with_global_inner(|inner| {
                alloc_boxed_nativeint(&mut inner.major_heap, word)
            }));
            Some(boxed.raw().cast_signed())
        }
        "caml_obj_set_raw_field" => {
            let ptr = or_raise_invalid_arg(param_rv(params, 0).as_block_ptr());
            let idx = usize::try_from(param_int(params, 1).max(0)).unwrap_or(0);
            let cptr = or_raise_invalid_arg(param_rv(params, 2).as_block_ptr());
            // SAFETY: Reading `nativeint` payload at word 1 and writing raw slot `idx`.
            unsafe { ptr.add(idx).write(cptr.add(1).read()) };
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_obj_reachable_words" => {
            let rv = param_rv(params, 0);
            let count = if rv.is_immediate() {
                0_i64
            } else {
                // SAFETY: Reading header of root block.
                let hdr = or_raise_invalid_arg(unsafe { rv.read_header() });
                i64::try_from(hdr.wosize_words.saturating_add(1)).unwrap_or(1)
            };
            Some(RuntimeValue::from_i64_wrapping(count).raw().cast_signed())
        }
        _ => None,
    }
}

/// Implements `%obj_set_field` with generational write barrier.
fn obj_set_field_impl(params: &[i64]) -> i64 {
    let blk = param_rv(params, 0);
    let idx = usize::try_from(param_int(params, 1).max(0)).unwrap_or(0);
    let val = param_rv(params, 2);
    // SAFETY: Writing field `idx` with write barrier on `blk`.
    let hdr = or_raise_invalid_arg(unsafe { blk.read_header() });
    if hdr.tag.to_byte() == DOUBLE_ARRAY_TAG_BYTE {
        let f = or_raise_invalid_arg(unsafe { val.read_double() });
        or_raise_invalid_arg(unsafe { blk.write_double_field(idx, f) });
    } else {
        let ptr = or_raise_invalid_arg(blk.as_block_ptr());
        if idx >= usize::try_from(hdr.wosize_words).unwrap_or(0) {
            raise_named_with_rust_str("Invalid_argument", "index out of bounds");
        }
        // SAFETY: `ptr.add(idx)` is in-bounds.
        unsafe {
            super::caml_modify(
                ptr.add(idx).cast::<isize>(),
                isize::from_ne_bytes(val.raw().to_ne_bytes()),
            );
        }
    }
    RuntimeValue::UNIT.raw().cast_signed()
}

/// Implements `caml_obj_dup` and `caml_obj_with_tag`.
fn obj_dup_or_retag(prim: &str, params: &[i64], caller_sp: usize) -> i64 {
    let (new_tag_opt, raw_src) = if prim == "caml_obj_with_tag" {
        let t = BlockTag::from_byte(u8::try_from(param_int(params, 0).clamp(0, 255)).unwrap_or(0));
        (Some(t), param_rv(params, 1))
    } else {
        (None, param_rv(params, 0))
    };
    if raw_src.is_immediate() {
        return raw_src.raw().cast_signed();
    }
    let [actual_src] = ensure_promoted_to_major([raw_src], caller_sp);
    // SAFETY: Reading payload words of `actual_src`.
    let src_hdr = or_raise_invalid_arg(unsafe { actual_src.read_header() });
    let new_tag = new_tag_opt.unwrap_or(src_hdr.tag);
    let n = usize::try_from(src_hdr.wosize_words).unwrap_or(0);
    if n == 0 {
        return RuntimeValue::atom(new_tag).raw().cast_signed();
    }
    let wo = or_raise_invalid_arg(Wosize::new(src_hdr.wosize_words));
    let dst = or_raise_invalid_arg(with_global_inner(|inner| {
        inner
            .major_heap
            .alloc_shr(wo, new_tag, RuntimeValue::UNIT.raw(), None)
    }));
    let s_ptr = or_raise_invalid_arg(actual_src.as_block_ptr());
    let d_ptr = or_raise_invalid_arg(dst.as_block_ptr());
    // SAFETY: Copying `n` words from `actual_src` to `dst`.
    unsafe { core::ptr::copy_nonoverlapping(s_ptr, d_ptr, n) };
    dst.raw().cast_signed()
}

/// Spawns a child OS domain thread and returns `(raw_handle, domain_id)`.
fn spawn_child_domain(entry_fn: RuntimeValue) -> i64 {
    let entry_raw = entry_fn.raw();
    let mut pin_slot = Box::new(entry_raw);
    let pin_addr = (&raw mut *pin_slot).expose_provenance();
    with_global_inner(|inner| {
        let _ = inner
            .global_roots
            .register_global(core::ptr::with_exposed_provenance_mut::<u64>(pin_addr));
    });

    let (id_tx, id_rx) = std::sync::mpsc::channel::<usize>();
    let join_handle = std::thread::spawn(move || {
        let anchor: u64 = 0;
        let top_sp = (&raw const anchor).addr();
        let dom_id = with_thread_domain(|tctx| {
            tctx.hw_fibers.update_root_stack_top(top_sp);
            tctx.state.domain_id
        });
        let _ = id_tx.send(dom_id);

        let ds = ensure_thread_domain_ptr();
        let _ = catch_caml_exception(|| {
            // SAFETY: Executing child domain entry thunk `entry ()` under exception trap.
            let r = unsafe {
                olang_rt_apply1(
                    ds,
                    entry_raw.cast_signed(),
                    RuntimeValue::UNIT.raw().cast_signed(),
                )
            };
            RuntimeValue::from_raw(r.cast_unsigned())
        });

        let exit_anchor: u64 = 0;
        let exit_sp = (&raw const exit_anchor).addr();
        with_thread_domain(|tctx| {
            with_global_inner(|inner| {
                let _ = promote_domain_minor_with_sp(tctx, inner, exit_sp);
                inner
                    .global_roots
                    .remove_global(core::ptr::with_exposed_provenance_mut::<u64>(pin_addr));
            });
        });
        drop(pin_slot);
        detach_current_thread_domain();
    });

    let child_dom_id = id_rx.recv().unwrap_or(1);
    let raw_id = NEXT_SYNC_HANDLE_ID.fetch_add(1, Ordering::SeqCst);
    spawned_domain_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(raw_id, join_handle);

    let pair = or_raise_invalid_arg(alloc_block_internal(2, 0, AllocTarget::MajorOnly));
    let w0 = RuntimeValue::from_i64_wrapping(raw_id).raw();
    let w1 = RuntimeValue::from_i64_wrapping(i64::try_from(child_dom_id).unwrap_or(1)).raw();
    // SAFETY: Writing `(raw_handle, dom_id)` into 2-tuple.
    unsafe { write_block_words_unchecked(pair, &[w0, w1]) };
    pair.raw().cast_signed()
}

/// Dispatches `Domain` and `Domain.DLS` primitives.
fn dispatch_domain_prim(prim: &str, params: &[i64], caller_sp: usize) -> Option<i64> {
    match prim {
        "caml_domain_self" => {
            let id = with_thread_domain(|tctx| i64::try_from(tctx.state.domain_id).unwrap_or(0));
            Some(RuntimeValue::from_i64_wrapping(id).raw().cast_signed())
        }
        "caml_ml_domain_cpu_relax" => {
            std::hint::spin_loop();
            std::thread::yield_now();
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_recommended_domain_count" => {
            let n = std::thread::available_parallelism()
                .map_or(4_i64, |nz| i64::try_from(nz.get()).unwrap_or(4));
            Some(
                RuntimeValue::from_i64_wrapping(n.max(1))
                    .raw()
                    .cast_signed(),
            )
        }
        "caml_domain_dls_get" => Some(with_thread_domain(|tctx| *tctx.dls_state).cast_signed()),
        "caml_domain_dls_set" => {
            let [arr] = ensure_promoted_to_major([param_rv(params, 0)], caller_sp);
            with_thread_domain(|tctx| *tctx.dls_state = arr.raw());
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_domain_spawn" => {
            let [entry_fn] = ensure_promoted_to_major([param_rv(params, 0)], caller_sp);
            Some(spawn_child_domain(entry_fn))
        }
        "caml_domain_join" => {
            let handle_opt = spawned_domain_table()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&param_int(params, 0));
            if let Some(handle) = handle_opt {
                // SAFETY: Release STW mutator participation while blocked in OS thread join.
                unsafe { caml_release_runtime_system() };
                let _ = handle.join();
                unsafe { caml_acquire_runtime_system() };
            }
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_domain_register_hooks" => {
            let [sp_cl, jn_cl, get_cl, set_cl] = ensure_promoted_to_major(
                [
                    param_rv(params, 0),
                    param_rv(params, 1),
                    param_rv(params, 2),
                    param_rv(params, 3),
                ],
                caller_sp,
            );
            let hooks = [sp_cl.raw(), jn_cl.raw(), get_cl.raw(), set_cl.raw()];
            let mut boxed = Box::new(hooks);
            with_global_inner(|inner| {
                for slot in &mut *boxed {
                    let _ = inner
                        .global_roots
                        .register_global(core::ptr::from_mut(slot));
                }
                inner.domain_hooks = Some(*boxed);
            });
            std::mem::forget(boxed);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        _ => None,
    }
}

/// Dispatches `Mutex` and `Condition` primitives.
fn dispatch_mutex_cond_prim(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_ml_mutex_new" => {
            let id = NEXT_SYNC_HANDLE_ID.fetch_add(1, Ordering::SeqCst);
            mutex_table()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(id, Arc::new(ManagedMutex::new()));
            Some(RuntimeValue::from_i64_wrapping(id).raw().cast_signed())
        }
        "caml_ml_mutex_lock" => {
            let mtx = mutex_table()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&param_int(params, 0))
                .cloned()
                .unwrap_or_else(|| raise_named_with_rust_str("Invalid_argument", "Mutex.lock"));
            // SAFETY: Release STW participation across blocking OS mutex wait.
            unsafe { caml_release_runtime_system() };
            mtx.lock_current();
            unsafe { caml_acquire_runtime_system() };
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_ml_mutex_try_lock" => {
            let mtx = mutex_table()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&param_int(params, 0))
                .cloned()
                .unwrap_or_else(|| raise_named_with_rust_str("Invalid_argument", "Mutex.try_lock"));
            Some(
                RuntimeValue::from_bool(mtx.try_lock_current())
                    .raw()
                    .cast_signed(),
            )
        }
        "caml_ml_mutex_unlock" => {
            let mtx = mutex_table()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&param_int(params, 0))
                .cloned()
                .unwrap_or_else(|| raise_named_with_rust_str("Invalid_argument", "Mutex.unlock"));
            mtx.unlock_current();
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_ml_condition_new" => {
            let id = NEXT_SYNC_HANDLE_ID.fetch_add(1, Ordering::SeqCst);
            condvar_table()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(
                    id,
                    Arc::new(ManagedCondvar {
                        epoch: Mutex::new(0),
                        cv: Condvar::new(),
                    }),
                );
            Some(RuntimeValue::from_i64_wrapping(id).raw().cast_signed())
        }
        "caml_ml_condition_wait" => {
            condition_wait_impl(param_int(params, 0), param_int(params, 1));
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_ml_condition_signal" | "caml_ml_condition_broadcast" => {
            let cond_opt = condvar_table()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&param_int(params, 0))
                .cloned();
            if let Some(cond) = cond_opt {
                let mut ep = cond
                    .epoch
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                *ep = ep.wrapping_add(1);
                drop(ep);
                if prim == "caml_ml_condition_signal" {
                    cond.cv.notify_one();
                } else {
                    cond.cv.notify_all();
                }
            }
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        _ => None,
    }
}

/// Atomically releases `mtx_id`, sleeps on `cond_id`, and re-locks `mtx_id`.
fn condition_wait_impl(cond_id: i64, mtx_id: i64) {
    let cond = condvar_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&cond_id)
        .cloned()
        .unwrap_or_else(|| raise_named_with_rust_str("Invalid_argument", "Condition.wait"));
    let mtx = mutex_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&mtx_id)
        .cloned()
        .unwrap_or_else(|| raise_named_with_rust_str("Invalid_argument", "Condition.wait"));
    let mut ep_guard = cond
        .epoch
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let start_ep = *ep_guard;
    mtx.unlock_current();
    // SAFETY: Release STW participation while sleeping on `Condvar`.
    unsafe { caml_release_runtime_system() };
    while *ep_guard == start_ep {
        ep_guard = cond
            .cv
            .wait(ep_guard)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
    }
    drop(ep_guard);
    mtx.lock_current();
    unsafe { caml_acquire_runtime_system() };
}

/// Evaluates a newly claimed `Lazy` `thunk` and transitions `target_lazy` in `MajorHeap`.
fn eval_claimed_lazy_thunk(
    thunk: RuntimeValue,
    target_lazy: RuntimeValue,
    mode: LazyForceMode,
    caller_sp: usize,
) -> i64 {
    let ds = ensure_thread_domain_ptr();
    let eval_res = catch_caml_exception(|| {
        // SAFETY: Evaluating `thunk ()` under exception trap.
        let r = unsafe {
            olang_rt_apply1(
                ds,
                thunk.raw().cast_signed(),
                RuntimeValue::UNIT.raw().cast_signed(),
            )
        };
        RuntimeValue::from_raw(r.cast_unsigned())
    });
    match eval_res {
        ArchCatchOutcome::Returned(res_raw) => {
            let [res_p] = ensure_promoted_to_major([RuntimeValue::from_raw(res_raw)], caller_sp);
            let comp_res = with_global_inner(|inner| {
                // SAFETY: Transitioning `target_lazy` to `Forward_tag` (`res_p`).
                unsafe {
                    inner.major_heap.complete_lazy(
                        target_lazy,
                        DomainOutcome::Returned(res_p),
                        mode,
                    )
                }
            });
            or_raise_invalid_arg(comp_res);
            res_p.raw().cast_signed()
        }
        ArchCatchOutcome::Raised(exn_raw) => {
            let [exn_p] = ensure_promoted_to_major([RuntimeValue::from_raw(exn_raw)], caller_sp);
            with_global_inner(|inner| {
                // SAFETY: Recording failed lazy evaluation according to `mode`.
                let _ = unsafe {
                    inner
                        .major_heap
                        .complete_lazy(target_lazy, DomainOutcome::Raised(exn_p), mode)
                };
            });
            // SAFETY: Re-raising `exn_p`.
            unsafe { raise_raw_bucket_noreturn(exn_p.raw()) }
        }
    }
}

/// Dispatches `Lazy` and `CamlinternalLazy` runtime primitives (`Lazy_tag`, `Forward_tag`, `Undefined`).
fn dispatch_lazy_prim(prim: &str, params: &[i64], caller_sp: usize) -> Option<i64> {
    match prim {
        "caml_lazy_make_block" => {
            let [thunk] = ensure_promoted_to_major([param_rv(params, 0)], caller_sp);
            let blk = or_raise_invalid_arg(with_global_inner(|inner| {
                inner.major_heap.alloc_lazy(thunk)
            }));
            Some(blk.raw().cast_signed())
        }
        "caml_lazy_from_val" => {
            let v = param_rv(params, 0);
            if v.is_immediate() {
                return Some(v.raw().cast_signed());
            }
            let [vp] = ensure_promoted_to_major([v], caller_sp);
            // SAFETY: Checking if `vp` needs `Forward_tag` wrapping (`Lazy_tag` / `Forward_tag`).
            let tag_b = or_raise_invalid_arg(unsafe { vp.read_header() })
                .tag
                .to_byte();
            if matches!(tag_b, LAZY_TAG_BYTE | FORWARD_TAG_BYTE) {
                let one = or_raise_invalid_arg(Wosize::new(1));
                let fwd = or_raise_invalid_arg(with_global_inner(|inner| {
                    inner
                        .major_heap
                        .alloc_shr(one, BlockTag::Forward, vp.raw(), None)
                }));
                Some(fwd.raw().cast_signed())
            } else {
                Some(vp.raw().cast_signed())
            }
        }
        "caml_lazy_is_val" => {
            let lv = param_rv(params, 0);
            let is_val = lv.is_immediate() || {
                // SAFETY: Reading header tag of `lv`.
                or_raise_invalid_arg(unsafe { lv.read_header() }).tag != BlockTag::Lazy
            };
            Some(RuntimeValue::from_bool(is_val).raw().cast_signed())
        }
        "caml_lazy_force_block" | "caml_lazy_force_val_block" => {
            let mode = if prim == "caml_lazy_force_block" {
                LazyForceMode::CacheExceptions
            } else {
                LazyForceMode::UncachedExceptions
            };
            let [undef_exn, _racy_exn, lazy_blk] = ensure_promoted_to_major(
                [
                    param_rv(params, 0),
                    param_rv(params, 1),
                    param_rv(params, 2),
                ],
                caller_sp,
            );
            // SAFETY: `lazy_blk` is a live block or immediate.
            let target_lazy = or_raise_invalid_arg(unsafe { lazy_blk.shortcut_forward() });
            let dom_id = with_thread_domain(|tctx| DomainId(tctx.state.domain_id));
            let claim_res = with_global_inner(|inner| {
                // SAFETY: `target_lazy` is a promoted live block in `inner.major_heap`.
                unsafe {
                    inner.major_heap.ensure_lazy_registered(target_lazy)?;
                    inner.major_heap.claim_lazy(dom_id, target_lazy)
                }
            });
            let claim = or_raise_invalid_arg(claim_res);
            match claim {
                Ok(LazyEvalOutcome::Value(val)) => Some(val.raw().cast_signed()),
                Ok(LazyEvalOutcome::RaisedExn(exn)) => {
                    // SAFETY: Re-raising cached lazy exception.
                    unsafe { raise_raw_bucket_noreturn(exn.raw()) }
                }
                Ok(LazyEvalOutcome::UndefinedFault | LazyEvalOutcome::RacyLazyFault) => {
                    // SAFETY: Raising `CamlinternalLazy.Undefined`.
                    unsafe { raise_raw_bucket_noreturn(undef_exn.raw()) }
                }
                Err(thunk) => Some(eval_claimed_lazy_thunk(thunk, target_lazy, mode, caller_sp)),
            }
        }
        _ => None,
    }
}

/// Allocates a `MajorHeap`-registered `Lazy_tag` suspension block around `thunk_bits`.
///
/// # Arguments
/// * `thunk_bits` - Closure `RuntimeValue` bits.
/// * `caller_sp` - Native stack pointer for GC scanning.
///
/// # Returns
/// Newly allocated `Lazy_tag` `RuntimeValue` bits.
pub(super) fn make_lazy_block_rt(thunk_bits: i64, caller_sp: usize) -> i64 {
    dispatch_lazy_prim("caml_lazy_make_block", &[thunk_bits], caller_sp)
        .unwrap_or(RuntimeValue::UNIT.raw().cast_signed())
}

/// Forces `lazy_bits` with full `Lazy_tag` / `Forward_tag` / `Undefined` / `RacyLazy` semantics.
///
/// # Arguments
/// * `lazy_bits` - Candidate `Lazy.t` suspension or evaluated `RuntimeValue` bits.
/// * `caller_sp` - Native stack pointer for GC scanning.
///
/// # Returns
/// Evaluated `RuntimeValue` bits.
pub(super) fn force_lazy_block_rt(lazy_bits: i64, caller_sp: usize) -> i64 {
    let rv = RuntimeValue::from_raw(lazy_bits.cast_unsigned());
    if rv.is_immediate() {
        return lazy_bits;
    }
    // SAFETY: `rv` is a live heap block.
    let target = or_raise_invalid_arg(unsafe { rv.shortcut_forward() });
    if target.is_immediate() {
        return target.raw().cast_signed();
    }
    // SAFETY: `target` is a live heap block.
    let hdr = or_raise_invalid_arg(unsafe { target.read_header() });
    if hdr.tag != BlockTag::Lazy
        && !with_global_inner(|inner| inner.major_heap.is_registered_lazy(target))
    {
        return target.raw().cast_signed();
    }
    let undef = super::alloc_exn_packet_named("Undefined", &[])
        .raw()
        .cast_signed();
    let default_ret = target.raw().cast_signed();
    let args = [undef, undef, default_ret];
    dispatch_lazy_prim("caml_lazy_force_block", &args, caller_sp).unwrap_or(default_ret)
}

/// Extracts `WeakArrayId` stored in `Field(owner, 0)`.
fn extract_weak_id(owner: RuntimeValue) -> WeakArrayId {
    // SAFETY: `owner` is a `caml_weak_create` block with `WeakArrayId` in slot 0.
    let raw = or_raise_invalid_arg(unsafe { owner.read_field(0) })
        .to_int63()
        .map_or(0, OcamlInt63::raw);
    WeakArrayId(u64::try_from(raw.max(0)).unwrap_or(0))
}

/// Extracts `EphemeronId` stored in `Field(owner, 0)`.
fn extract_ephem_id(owner: RuntimeValue) -> EphemeronId {
    // SAFETY: `owner` is a `caml_ephemeron_create` block with `EphemeronId` in slot 0.
    let raw = or_raise_invalid_arg(unsafe { owner.read_field(0) })
        .to_int63()
        .map_or(0, OcamlInt63::raw);
    EphemeronId(u64::try_from(raw.max(0)).unwrap_or(0))
}

/// Dispatches `Weak` (`caml_weak_*`) primitives.
fn dispatch_weak_prim(prim: &str, params: &[i64], caller_sp: usize) -> Option<i64> {
    match prim {
        "caml_weak_create" => {
            let Ok(len) = usize::try_from(param_int(params, 0)) else {
                raise_named_with_rust_str("Invalid_argument", "Weak.create");
            };
            let (_, owner) =
                or_raise_invalid_arg(with_global_inner(|inner| inner.major_heap.weak_create(len)));
            Some(owner.raw().cast_signed())
        }
        "caml_weak_set" => {
            let wid = extract_weak_id(param_rv(params, 0));
            let idx = usize::try_from(param_int(params, 1).max(0)).unwrap_or(0);
            let target = decode_ocaml_option(param_rv(params, 2))
                .map(|v| ensure_promoted_to_major([v], caller_sp)[0]);
            with_global_inner(|inner| {
                or_raise_invalid_arg(inner.major_heap.weak_set(wid, idx, target));
            });
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_weak_get" | "caml_weak_get_copy" => {
            let wid = extract_weak_id(param_rv(params, 0));
            let idx = usize::try_from(param_int(params, 1).max(0)).unwrap_or(0);
            let got = with_global_inner(|inner| {
                // SAFETY: Reading weak slot `idx`.
                or_raise_invalid_arg(unsafe { inner.major_heap.weak_get(wid, idx) })
            });
            let out = if prim == "caml_weak_get_copy" {
                got.map(shallow_clone_value)
            } else {
                got
            };
            Some(encode_ocaml_option(out))
        }
        "caml_weak_check" => {
            let wid = extract_weak_id(param_rv(params, 0));
            let idx = usize::try_from(param_int(params, 1).max(0)).unwrap_or(0);
            let live = with_global_inner(|inner| {
                or_raise_invalid_arg(inner.major_heap.weak_check(wid, idx))
            });
            Some(RuntimeValue::from_bool(live).raw().cast_signed())
        }
        "caml_weak_blit" => {
            let src = extract_weak_id(param_rv(params, 0));
            let sofs = usize::try_from(param_int(params, 1).max(0)).unwrap_or(0);
            let dst = extract_weak_id(param_rv(params, 2));
            let dofs = usize::try_from(param_int(params, 3).max(0)).unwrap_or(0);
            let len = usize::try_from(param_int(params, 4).max(0)).unwrap_or(0);
            with_global_inner(|inner| {
                let mut tmp = Vec::with_capacity(len);
                for i in 0..len {
                    // SAFETY: Validated weak handle `src`.
                    tmp.push(or_raise_invalid_arg(unsafe {
                        inner.major_heap.weak_get(src, sofs.saturating_add(i))
                    }));
                }
                for (i, val) in tmp.into_iter().enumerate() {
                    or_raise_invalid_arg(inner.major_heap.weak_set(
                        dst,
                        dofs.saturating_add(i),
                        val,
                    ));
                }
            });
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        _ => None,
    }
}

/// Dispatches `Ephemeron` (`caml_ephemeron_*`) primitives.
fn dispatch_ephemeron_prim(prim: &str, params: &[i64], caller_sp: usize) -> Option<i64> {
    match prim {
        "caml_ephemeron_create" => {
            let Ok(nkeys) = usize::try_from(param_int(params, 0)) else {
                raise_named_with_rust_str("Invalid_argument", "Ephemeron.create");
            };
            let (_, owner) = or_raise_invalid_arg(with_global_inner(|inner| {
                inner.major_heap.ephemeron_create(nkeys)
            }));
            Some(owner.raw().cast_signed())
        }
        "caml_ephemeron_set_key" | "caml_ephemeron_unset_key" => {
            let eid = extract_ephem_id(param_rv(params, 0));
            let idx = usize::try_from(param_int(params, 1).max(0)).unwrap_or(0);
            let kv = (prim == "caml_ephemeron_set_key")
                .then(|| ensure_promoted_to_major([param_rv(params, 2)], caller_sp)[0]);
            with_global_inner(|inner| {
                or_raise_invalid_arg(inner.major_heap.ephemeron_set_key(eid, idx, kv));
            });
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_ephemeron_get_key" | "caml_ephemeron_get_key_copy" => {
            let eid = extract_ephem_id(param_rv(params, 0));
            let idx = usize::try_from(param_int(params, 1).max(0)).unwrap_or(0);
            let got = with_global_inner(|inner| {
                // SAFETY: Reading ephemeron key `idx`.
                or_raise_invalid_arg(unsafe { inner.major_heap.ephemeron_get_key(eid, idx) })
            });
            let out = if prim == "caml_ephemeron_get_key_copy" {
                got.map(shallow_clone_value)
            } else {
                got
            };
            Some(encode_ocaml_option(out))
        }
        "caml_ephemeron_check_key" => {
            let eid = extract_ephem_id(param_rv(params, 0));
            let idx = usize::try_from(param_int(params, 1).max(0)).unwrap_or(0);
            let ok = with_global_inner(|inner| {
                // SAFETY: Checking ephemeron key `idx`.
                or_raise_invalid_arg(unsafe { inner.major_heap.ephemeron_get_key(eid, idx) })
                    .is_some()
            });
            Some(RuntimeValue::from_bool(ok).raw().cast_signed())
        }
        "caml_ephemeron_blit_key" => Some(ephemeron_blit_key_impl(params)),
        "caml_ephemeron_set_data" | "caml_ephemeron_unset_data" => {
            let eid = extract_ephem_id(param_rv(params, 0));
            let dv = (prim == "caml_ephemeron_set_data")
                .then(|| ensure_promoted_to_major([param_rv(params, 1)], caller_sp)[0]);
            with_global_inner(|inner| {
                or_raise_invalid_arg(inner.major_heap.ephemeron_set_data(eid, dv));
            });
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_ephemeron_get_data" | "caml_ephemeron_get_data_copy" => {
            let eid = extract_ephem_id(param_rv(params, 0));
            let got = with_global_inner(|inner| {
                // SAFETY: Reading ephemeron data.
                or_raise_invalid_arg(unsafe { inner.major_heap.ephemeron_get_data(eid) })
            });
            let out = if prim == "caml_ephemeron_get_data_copy" {
                got.map(shallow_clone_value)
            } else {
                got
            };
            Some(encode_ocaml_option(out))
        }
        "caml_ephemeron_check_data" => {
            let eid = extract_ephem_id(param_rv(params, 0));
            let ok = with_global_inner(|inner| {
                // SAFETY: Checking ephemeron data.
                or_raise_invalid_arg(unsafe { inner.major_heap.ephemeron_get_data(eid) }).is_some()
            });
            Some(RuntimeValue::from_bool(ok).raw().cast_signed())
        }
        "caml_ephemeron_blit_data" => {
            let s = extract_ephem_id(param_rv(params, 0));
            let d = extract_ephem_id(param_rv(params, 1));
            with_global_inner(|inner| {
                // SAFETY: Copying ephemeron data slot.
                let dv = or_raise_invalid_arg(unsafe { inner.major_heap.ephemeron_get_data(s) });
                or_raise_invalid_arg(inner.major_heap.ephemeron_set_data(d, dv));
            });
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        _ => None,
    }
}

/// Implements `caml_ephemeron_blit_key`.
fn ephemeron_blit_key_impl(params: &[i64]) -> i64 {
    let s = extract_ephem_id(param_rv(params, 0));
    let sofs = usize::try_from(param_int(params, 1).max(0)).unwrap_or(0);
    let d = extract_ephem_id(param_rv(params, 2));
    let dofs = usize::try_from(param_int(params, 3).max(0)).unwrap_or(0);
    let len = usize::try_from(param_int(params, 4).max(0)).unwrap_or(0);
    with_global_inner(|inner| {
        let mut tmp = Vec::with_capacity(len);
        for i in 0..len {
            // SAFETY: Reading source ephemeron key.
            tmp.push(or_raise_invalid_arg(unsafe {
                inner
                    .major_heap
                    .ephemeron_get_key(s, sofs.saturating_add(i))
            }));
        }
        for (i, k) in tmp.into_iter().enumerate() {
            or_raise_invalid_arg(
                inner
                    .major_heap
                    .ephemeron_set_key(d, dofs.saturating_add(i), k),
            );
        }
    });
    RuntimeValue::UNIT.raw().cast_signed()
}

/// Dispatches `Gc` collection, finaliser, and `Memprof` primitives.
fn dispatch_gc_cycle_and_finaliser_prim(
    prim: &str,
    params: &[i64],
    caller_sp: usize,
) -> Option<i64> {
    match prim {
        "caml_gc_minor" => {
            with_thread_domain(|tctx| {
                with_global_inner(|inner| {
                    or_raise_invalid_arg(promote_domain_minor_with_sp(tctx, inner, caller_sp));
                });
            });
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_gc_major" | "caml_gc_full_major" | "caml_gc_compaction" => {
            run_full_major_gc_cycle(caller_sp);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_gc_major_slice" => {
            let budget = usize::try_from(param_int(params, 0).max(0)).unwrap_or(0);
            with_global_inner(|inner| {
                // SAFETY: `Idle` slice only advances an already-started cycle.
                let _ = unsafe {
                    inner.major_heap.major_slice(
                        MajorSliceMode::Idle {
                            work_budget: budget,
                        },
                        &[],
                    )
                };
            });
            Some(RuntimeValue::from_i64_wrapping(0).raw().cast_signed())
        }
        "caml_final_register" | "caml_final_register_called_without_value" => {
            let raw_cb = param_rv(params, 0);
            let raw_tgt = param_rv(params, 1);
            if raw_tgt.is_immediate() {
                raise_named_with_rust_str("Invalid_argument", "Gc.finalise");
            }
            let [cb, tgt] = ensure_promoted_to_major([raw_cb, raw_tgt], caller_sp);
            let mut cb_pin = Box::new(cb.raw());
            let cb_pin_ptr = &raw mut *cb_pin;
            with_global_inner(|inner| {
                let _ = inner.global_roots.register_global(cb_pin_ptr);
                let cb_id = FinalizerCallbackId(cb.raw());
                let res = if prim == "caml_final_register" {
                    inner.major_heap.register_finalise(cb_id, tgt)
                } else {
                    inner.major_heap.register_finalise_last(cb_id, tgt)
                };
                or_raise_invalid_arg(res);
            });
            core::mem::forget(cb_pin);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_pin_immortal_const" => {
            let raw = param_rv(params, 0);
            let [promoted] = ensure_promoted_to_major([raw], caller_sp);
            let mut pin = Box::new(promoted.raw());
            let pin_ptr = &raw mut *pin;
            with_global_inner(|inner| {
                let _ = inner.global_roots.register_global(pin_ptr);
            });
            core::mem::forget(pin);
            Some(promoted.raw().cast_signed())
        }
        "caml_final_release"
        | "caml_eventlog_pause"
        | "caml_eventlog_resume"
        | "caml_gc_set"
        | "caml_memprof_stop"
        | "caml_memprof_discard" => Some(RuntimeValue::UNIT.raw().cast_signed()),
        "caml_memprof_start" => Some(RuntimeValue::from_i64_wrapping(1).raw().cast_signed()),
        _ => None,
    }
}

/// Dispatches `Gc` statistics and control-record primitives.
fn dispatch_gc_stats_prim(prim: &str) -> Option<i64> {
    match prim {
        "caml_get_minor_free" => {
            let free = with_thread_domain(|tctx| {
                let yp = tctx.state.young_ptr.addr();
                let ys = tctx.state.young_start.addr();
                i64::try_from(yp.saturating_sub(ys) / 8).unwrap_or(0)
            });
            Some(RuntimeValue::from_i64_wrapping(free).raw().cast_signed())
        }
        "caml_gc_minor_words" => {
            let mw = with_thread_domain(|tctx| {
                f64::from(u32::try_from(tctx.minor_stats.promoted_words).unwrap_or(u32::MAX))
            });
            let b =
                or_raise_invalid_arg(with_global_inner(|inner| inner.major_heap.alloc_double(mw)));
            Some(b.raw().cast_signed())
        }
        "caml_gc_counters" => {
            let promoted_cnt = with_thread_domain(|tctx| {
                f64::from(u32::try_from(tctx.minor_stats.promoted_words).unwrap_or(u32::MAX))
            });
            let tup = with_global_inner(|inner| -> OlangResult<RuntimeValue> {
                let maj = f64::from(
                    u32::try_from(inner.major_heap.stats().live_words).unwrap_or(u32::MAX),
                );
                let f0 = inner.major_heap.alloc_double(promoted_cnt)?;
                let f1 = inner.major_heap.alloc_double(promoted_cnt)?;
                let f2 = inner.major_heap.alloc_double(maj)?;
                let blk = inner.major_heap.alloc_shr(
                    Wosize::new(3)?,
                    BlockTag::Structured(0),
                    RuntimeValue::UNIT.raw(),
                    None,
                )?;
                // SAFETY: `blk` has 3 words.
                unsafe { write_block_words_unchecked(blk, &[f0.raw(), f1.raw(), f2.raw()]) };
                Ok(blk)
            });
            Some(or_raise_invalid_arg(tup).raw().cast_signed())
        }
        "caml_gc_stat" | "caml_gc_quick_stat" => Some(build_gc_stat_record()),
        "caml_gc_get" => {
            let ctrl = with_global_inner(|inner| -> OlangResult<RuntimeValue> {
                let ti = |n: i64| RuntimeValue::from_i64_wrapping(n).raw();
                let words = [
                    ti(262_144),
                    ti(15),
                    ti(120),
                    ti(0),
                    ti(500),
                    ti(1_048_576),
                    ti(2),
                    ti(1),
                    ti(44),
                    ti(100),
                    ti(70_000),
                ];
                let blk = inner.major_heap.alloc_shr(
                    Wosize::new(11)?,
                    BlockTag::Structured(0),
                    RuntimeValue::UNIT.raw(),
                    None,
                )?;
                // SAFETY: `blk` has 11 words matching `Gc.control`.
                unsafe { write_block_words_unchecked(blk, &words) };
                Ok(blk)
            });
            Some(or_raise_invalid_arg(ctrl).raw().cast_signed())
        }
        _ => None,
    }
}

/// Allocates the 17-field `Gc.stat` record in `MajorHeap`.
fn build_gc_stat_record() -> i64 {
    let mstats = with_thread_domain(|tctx| tctx.minor_stats);
    let rec = with_global_inner(|inner| -> OlangResult<RuntimeValue> {
        let st = inner.major_heap.stats();
        let prom_f = f64::from(u32::try_from(mstats.promoted_words).unwrap_or(u32::MAX));
        let maj_f = f64::from(u32::try_from(st.live_words).unwrap_or(u32::MAX));
        let f_min = inner.major_heap.alloc_double(prom_f)?;
        let f_prom = inner.major_heap.alloc_double(prom_f)?;
        let f_maj = inner.major_heap.alloc_double(maj_f)?;
        let tag_int = |u: u64| RuntimeValue::from_i64_wrapping(i64::try_from(u).unwrap_or(0)).raw();
        let tag_us =
            |u: usize| RuntimeValue::from_i64_wrapping(i64::try_from(u).unwrap_or(0)).raw();
        let words = [
            f_min.raw(),
            f_prom.raw(),
            f_maj.raw(),
            tag_int(mstats.minor_collections),
            tag_int(st.major_collections),
            tag_us(st.live_words),
            tag_int(1),
            tag_us(st.live_words),
            tag_us(st.live_blocks),
            tag_int(0),
            tag_int(0),
            tag_int(0),
            tag_int(0),
            tag_int(0),
            tag_us(st.live_words),
            tag_int(0),
            tag_int(st.major_collections),
        ];
        let blk = inner.major_heap.alloc_shr(
            Wosize::new(17)?,
            BlockTag::Structured(0),
            RuntimeValue::UNIT.raw(),
            None,
        )?;
        // SAFETY: `blk` has 17 words matching `Gc.stat`.
        unsafe { write_block_words_unchecked(blk, &words) };
        Ok(blk)
    });
    or_raise_invalid_arg(rec).raw().cast_signed()
}

/// Dispatches `Sys` argv, config, and environment query primitives.
fn dispatch_sys_env_prim(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_sys_get_argv" => {
            let tup = with_global_inner(|inner| -> OlangResult<RuntimeValue> {
                let argv = inner.argv_strings.clone();
                let exe = argv.first().map_or("olang", String::as_str);
                let exe_s = inner.major_heap.alloc_string(exe.as_bytes())?;
                let arr = if argv.is_empty() {
                    RuntimeValue::atom(BlockTag::Structured(0))
                } else {
                    let mut elems = Vec::with_capacity(argv.len());
                    for a in &argv {
                        elems.push(inner.major_heap.alloc_string(a.as_bytes())?.raw());
                    }
                    let b = inner.major_heap.alloc_shr(
                        Wosize::new(u64::try_from(elems.len()).unwrap_or(1))?,
                        BlockTag::Structured(0),
                        RuntimeValue::UNIT.raw(),
                        None,
                    )?;
                    // SAFETY: `b` has `elems.len()` words.
                    unsafe { write_block_words_unchecked(b, &elems) };
                    b
                };
                let pair = inner.major_heap.alloc_shr(
                    Wosize::new(2)?,
                    BlockTag::Structured(0),
                    RuntimeValue::UNIT.raw(),
                    None,
                )?;
                // SAFETY: `pair` has 2 words.
                unsafe { write_block_words_unchecked(pair, &[exe_s.raw(), arr.raw()]) };
                Ok(pair)
            });
            Some(or_raise_invalid_arg(tup).raw().cast_signed())
        }
        "caml_sys_get_config" => {
            let cfg = with_global_inner(|inner| -> OlangResult<RuntimeValue> {
                let os = inner.major_heap.alloc_string(b"Unix")?;
                let ws = RuntimeValue::from_i64_wrapping(64).raw();
                let be = RuntimeValue::from_bool(cfg!(target_endian = "big")).raw();
                let blk = inner.major_heap.alloc_shr(
                    Wosize::new(3)?,
                    BlockTag::Structured(0),
                    RuntimeValue::UNIT.raw(),
                    None,
                )?;
                // SAFETY: `blk` has 3 words `(os_type, word_size, big_endian)`.
                unsafe { write_block_words_unchecked(blk, &[os.raw(), ws, be]) };
                Ok(blk)
            });
            Some(or_raise_invalid_arg(cfg).raw().cast_signed())
        }
        "caml_sys_getenv" => {
            // SAFETY: Reading env var name from `String_tag`.
            let key_b =
                or_raise_invalid_arg(unsafe { param_rv(params, 0).string_bytes() }).to_vec();
            let key = String::from_utf8_lossy(&key_b);
            let Ok(val) = std::env::var(key.as_ref()) else {
                let nf = super::alloc_exn_packet_named("Not_found", &[]);
                // SAFETY: Raising `Not_found`.
                unsafe { raise_raw_bucket_noreturn(nf.raw()) };
            };
            let s = or_raise_invalid_arg(with_global_inner(|inner| {
                inner.major_heap.alloc_string(val.as_bytes())
            }));
            Some(s.raw().cast_signed())
        }
        "caml_sys_unsafe_getenv_opt" => {
            // SAFETY: Reading env var name from `String_tag`.
            let key_b =
                or_raise_invalid_arg(unsafe { param_rv(params, 0).string_bytes() }).to_vec();
            let key = String::from_utf8_lossy(&key_b);
            let opt = std::env::var(key.as_ref()).ok().map(|v| {
                or_raise_invalid_arg(with_global_inner(|inner| {
                    inner.major_heap.alloc_string(v.as_bytes())
                }))
            });
            Some(encode_ocaml_option(opt))
        }
        _ => None,
    }
}

/// Dispatches `Callback`, filesystem-query `Sys`, and `Printexc` primitives.
fn dispatch_sys_misc_prim(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_register_named_value" => {
            let name_rv = param_rv(params, 0);
            let val_rv = param_rv(params, 1);
            // SAFETY: `name_rv` is a live `String_tag` block.
            let bytes = or_raise_invalid_arg(unsafe { name_rv.string_bytes() }).to_vec();
            let name = String::from_utf8_lossy(&bytes).into_owned();
            let [vp] = ensure_promoted_to_major([val_rv], (&raw const val_rv).addr());
            register_named_value_rust(&name, vp);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_sys_const_big_endian" => Some(
            RuntimeValue::from_bool(cfg!(target_endian = "big"))
                .raw()
                .cast_signed(),
        ),
        "caml_sys_random_seed" => {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0x5A5A_5A5A_i64, |d| {
                    i64::try_from(d.as_nanos() & 0x3FFF_FFFF_FFFF_FFFF).unwrap_or(1)
                });
            let arr = or_raise_invalid_arg(with_global_inner(|inner| {
                inner.major_heap.alloc_shr(
                    Wosize::new(1)?,
                    BlockTag::Structured(0),
                    RuntimeValue::from_i64_wrapping(nanos).raw(),
                    None,
                )
            }));
            Some(arr.raw().cast_signed())
        }
        "caml_sys_file_exists" | "caml_sys_is_directory" | "caml_sys_is_regular_file" => {
            // SAFETY: Reading path string.
            let pb = or_raise_invalid_arg(unsafe { param_rv(params, 0).string_bytes() }).to_vec();
            let path = std::path::Path::new(std::str::from_utf8(&pb).unwrap_or(""));
            let res = match prim {
                "caml_sys_file_exists" => path.exists(),
                "caml_sys_is_directory" => path.is_dir(),
                _ => path.is_file(),
            };
            Some(RuntimeValue::from_bool(res).raw().cast_signed())
        }
        "caml_sys_getcwd" => {
            let cwd = std::env::current_dir()
                .ok()
                .and_then(|p| p.into_os_string().into_string().ok())
                .unwrap_or_else(|| String::from("."));
            let s = or_raise_invalid_arg(with_global_inner(|inner| {
                inner.major_heap.alloc_string(cwd.as_bytes())
            }));
            Some(s.raw().cast_signed())
        }
        "caml_sys_time" => {
            let secs = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0.0, |d| d.as_secs_f64());
            let b = or_raise_invalid_arg(with_global_inner(|inner| {
                inner.major_heap.alloc_double(secs)
            }));
            Some(b.raw().cast_signed())
        }
        "caml_runtime_variant" | "caml_runtime_parameters" => {
            let s = or_raise_invalid_arg(with_global_inner(|inner| {
                inner.major_heap.alloc_string(b"")
            }));
            Some(s.raw().cast_signed())
        }
        "caml_record_backtrace" => Some(RuntimeValue::UNIT.raw().cast_signed()),
        "caml_backtrace_status" => Some(RuntimeValue::from_bool(false).raw().cast_signed()),
        "caml_get_exception_raw_backtrace" | "caml_get_current_callstack" => Some(
            RuntimeValue::atom(BlockTag::Structured(0))
                .raw()
                .cast_signed(),
        ),
        "caml_resolve_raw_backtrace_slot" => Some(encode_ocaml_option(None)),
        _ => None,
    }
}
