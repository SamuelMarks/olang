// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `AllocTarget`, `caml_alloc_small`, `alloc_block_with_fill`, `<caml/memory.h>` write barriers, and `<caml/alloc.h>` helpers.

use crate::compare::CustomOperations;
use crate::domain::AbiPtr64;
use crate::gc_major::MajorSliceMode;
use crate::gc_minor::{MAX_YOUNG_WOSIZE, try_alloc_young};
use crate::marshal::{INT32_CUSTOM_OPS, INT64_CUSTOM_OPS, NATIVEINT_CUSTOM_OPS};
use crate::runtime_events::RuntimeCounter;
use crate::value::{RuntimeValue, compute_string_layout};
use olang_error::{OlangError, OlangResult};
use olang_types::CAbiBlockTag;
use olang_types::ocaml_abi::{BlockTag, Wosize};
use std::ffi::{c_char, c_uint};
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use super::global_runtime::{
    BOOTSTRAP_GLOBAL_ROOT_COUNT, BOOTSTRAP_GLOBAL_ROOTS, HOOK_REGISTER_GLOBAL_ROOT,
    RegisterGlobalRootHookFn,
};
use super::{
    CamlSize, CamlValue, ScopedMutatorEntry, c_str_bytes, concurrency_and_gc,
    emit_live_runtime_counter_if_active, ensure_thread_domain_ctx_ptr, fiber_engine, from_c_val,
    global_runtime, is_any_domain_young_block, memprof, or_raise_invalid_arg,
    poll_current_domain_stw_if_attached, raise_named_with_rust_str, signals, tls_get_domain_ctx,
    to_c_val, with_global_inner, with_global_roots_write, with_thread_domain,
};

/// Generation target for [`alloc_block_internal`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AllocTarget {
    /// Allocate small blocks (`<= MAX_YOUNG_WOSIZE`) in the young bump arena when possible.
    YoungPreferred,
    /// Allocate directly in the shared non-moving major heap.
    MajorOnly,
}

/// Promotes all live young blocks on the current thread into the major heap and resets `young_ptr`.
///
/// Scans `.llvm_stackmaps` / `%gc_frame` slots, `local_roots`, globals, and remembered sets, using
/// lock-free thread-local `BiBOP` slabs whenever `MajorHeap` is idle.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if a `CAMLparam` root frame is corrupted.
pub fn promote_current_domain_minor() -> OlangResult<()> {
    let sp_anchor: u64 = 0;
    let caller_sp = (&raw const sp_anchor).addr();
    let _mutator = ScopedMutatorEntry::enter(caller_sp);
    concurrency_and_gc::run_minor_gc_coordinated(caller_sp)
}

/// Runs an automatic major GC cycle after `@olang_rt_call_gc` across single- or multi-domain
/// workloads when live words exceed the configured `OCAMLRUNPARAM` `o=<space_overhead>` threshold.
///
/// # Arguments
/// * `caller_sp` - Native stack pointer anchored at or below `@olang_rt_call_gc`.
pub(super) fn maybe_trigger_auto_major_at_safepoint(caller_sp: usize) {
    let space_ovh = with_thread_domain(|tctx| {
        usize::try_from(tctx.runparam.space_overhead.percent()).unwrap_or(120)
    });
    let should_run = with_thread_domain(|tctx| {
        with_global_inner(|inner| {
            inner
                .major_heap
                .flush_domain_cache_stats(&mut tctx.state.major_slab_cache);
            inner.major_heap.should_trigger_auto_major(space_ovh)
        })
    });
    if should_run {
        concurrency_and_gc::run_full_major_gc_cycle(caller_sp);
    }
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
pub(super) fn alloc_custom_internal(
    ops: *const CustomOperations,
    payload_bytes: usize,
    dependent_bytes: usize,
) -> OlangResult<RuntimeValue> {
    fiber_engine::run_on_domain_c_stack(|| {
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
        let _ = ensure_thread_domain_ctx_ptr();
        let blk_res = with_global_inner(|guard| -> OlangResult<RuntimeValue> {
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
        });
        let blk = blk_res?;
        memprof::maybe_sample_allocation(
            blk,
            wosize.words(),
            memprof::MemprofAllocGeneration::SharedMajor,
            memprof::MemprofAllocSource::Custom,
        );
        Ok(blk)
    })
}

/// Shades `old_rv` onto the calling domain's [`DomainMarkStack`](crate::gc_major::DomainMarkStack) when a concurrent major marking
/// cycle (`SatbBarrierMode::ActiveSnapshotAtTheBeginning`) is active (Yuasa deletion write barrier).
///
/// # Arguments
/// * `old_rv` - Overwritten [`RuntimeValue`] read from a major-heap or global slot prior to mutation.
#[inline]
pub fn shade_old_value_if_marking(old_rv: RuntimeValue) {
    if !old_rv.is_block() || !global_runtime().satb_marking_active.load(Ordering::Acquire) {
        return;
    }
    let should_flush = with_thread_domain(|tctx| {
        if is_any_domain_young_block(&tctx.state, old_rv) {
            false
        } else {
            tctx.mark_stack.push_local(old_rv);
            tctx.mark_stack.len() >= memprof::tweak_satb_flush_threshold()
        }
    });
    if should_flush {
        let stack = with_thread_domain(|tctx| Arc::clone(&tctx.mark_stack));
        with_global_inner(|inner| {
            for item in stack.drain_all() {
                // SAFETY: `item` was captured on `stack` while `Marking` is active (STW termination drains `stack`).
                let _ = unsafe { inner.major_heap.reenqueue_domain_mark_entry(item) };
            }
        });
    }
}

/// Compiler-emitted C-ABI Yuasa SATB deletion write-barrier entrypoint (`@olang_rt_shade_old_if_marking`)
/// invoked when overwriting a major-heap field with a provable immediate (`None` / `0` / `[]`).
///
/// # Arguments
/// * `old_val` - Previous OCaml `value` read from `*fp` before storing the replacement immediate.
///
/// # Safety
/// Caller must pass a valid live OCaml `value` read from an initialized heap slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_shade_old_if_marking(old_val: CamlValue) {
    shade_old_value_if_marking(from_c_val(old_val));
}

/// Generational + Yuasa SATB GC write barrier storing `val` into `*fp` (`<caml/memory.h>` `Store_field`).
///
/// Executes in $O(1)$ time across both single-domain and multi-domain workloads without ever
/// triggering synchronous minor GC:
/// 1. Shades the overwritten `*fp` value if concurrent major marking is active (Yuasa deletion barrier).
/// 2. Publishes `val` into `*fp` via `Release` atomic store.
/// 3. Appends `fp` to the calling domain's flat [`DomainRefTable`](crate::gc_minor::DomainRefTable) if `fp` lies outside the domain's
///    minor nursery and `val` points into any active domain's minor nursery.
///
/// # Arguments
/// * `fp` - Destination field pointer `&Field(block, offset)`.
/// * `val` - Uniform OCaml `value` to write.
///
/// # Safety
/// Caller must ensure `fp` points to a valid mutable 8-byte-aligned heap-block field word.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_modify(fp: *mut CamlValue, val: CamlValue) {
    if fp.is_null() {
        return;
    }
    let field_u64 = fp.cast::<u64>();
    let new_rv = from_c_val(val);
    let marking = global_runtime().satb_marking_active.load(Ordering::Acquire);
    let mut flush_satb = false;
    with_thread_domain(|tctx| {
        let start = tctx.state.young_start.addr();
        let end = tctx.state.young_end.addr();
        let dst_in_young = (start..end).contains(&field_u64.addr());
        if !dst_in_young && marking {
            // SAFETY: Caller guarantees `field_u64` is a readable 8-byte-aligned initialized heap field.
            let old_raw = unsafe {
                std::sync::atomic::AtomicU64::from_ptr(field_u64).load(Ordering::Acquire)
            };
            let old_rv = RuntimeValue::from_raw(old_raw);
            if old_rv.is_block() && !is_any_domain_young_block(&tctx.state, old_rv) {
                tctx.mark_stack.push_local(old_rv);
                flush_satb = tctx.mark_stack.len() >= memprof::tweak_satb_flush_threshold();
            }
        }
        // SAFETY: Caller guarantees `field_u64` is a writable 8-byte-aligned heap field slot.
        unsafe {
            std::sync::atomic::AtomicU64::from_ptr(field_u64)
                .store(new_rv.raw(), Ordering::Release);
        }
        if !dst_in_young && is_any_domain_young_block(&tctx.state, new_rv) {
            tctx.remembered.insert(field_u64);
        }
    });
    if flush_satb {
        shade_old_value_if_marking(RuntimeValue::UNIT);
    }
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
pub unsafe extern "C" fn caml_initialize(fp: *mut CamlValue, val: CamlValue) {
    // SAFETY: Delegating to `caml_modify` preserves major->young `DomainRefTable` and SATB invariants safely.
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
pub unsafe extern "C" fn caml_register_global_root(root_addr: *mut CamlValue) {
    let hook_ptr = core::hint::black_box(&HOOK_REGISTER_GLOBAL_ROOT).load(Ordering::Acquire);
    if !hook_ptr.is_null() {
        // SAFETY: Non-null `hook_ptr` was stored exclusively from `register_global_root_into_runtime`.
        let hook: RegisterGlobalRootHookFn = unsafe {
            ptr::from_ref(&hook_ptr)
                .cast::<RegisterGlobalRootHookFn>()
                .read()
        };
        hook(root_addr.cast::<u64>());
        return;
    }
    let addr = root_addr.addr();
    if addr != 0 {
        let idx = BOOTSTRAP_GLOBAL_ROOT_COUNT.fetch_add(1, Ordering::AcqRel);
        if let Some(slot) = BOOTSTRAP_GLOBAL_ROOTS.get(idx) {
            slot.store(addr, Ordering::Release);
        }
    }
}

/// Unregisters a C global `value` root (`<caml/memory.h>`).
///
/// # Arguments
/// * `root_addr` - Previously registered `value *` address.
///
/// # Safety
/// Safe for any pointer previously passed to `caml_register_global_root`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_remove_global_root(root_addr: *mut CamlValue) {
    with_global_roots_write(|roots| {
        roots.remove_global(root_addr.cast::<u64>());
    });
}

/// Registers a generational C global `value` root (`<caml/memory.h>`), marking it dirty for minor GC
/// **only** if its initial contents currently point into a minor nursery.
///
/// # Arguments
/// * `root_addr` - Address of generational global `value` variable.
///
/// # Safety
/// Caller must keep `root_addr` valid and initialized until `caml_remove_generational_global_root`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_register_generational_global_root(root_addr: *mut CamlValue) {
    let ptr_u64 = root_addr.cast::<u64>();
    let addr = ptr_u64.addr();
    let initially_young = if addr != 0 && addr.trailing_zeros() >= 3 {
        // SAFETY: Caller guarantees `root_addr` is an initialized 8-byte-aligned `value` slot.
        let init_rv = from_c_val(unsafe { root_addr.read() });
        with_thread_domain(|tctx| is_any_domain_young_block(&tctx.state, init_rv))
    } else {
        false
    };
    with_global_roots_write(|roots| {
        if roots.register_generational_clean(ptr_u64).is_ok() && initially_young {
            roots.mark_generational_dirty(ptr_u64);
        }
    });
}

/// Unregisters a generational C global `value` root (`<caml/memory.h>`).
///
/// # Arguments
/// * `root_addr` - Previously registered generational `value *` address.
///
/// # Safety
/// Safe for any pointer previously passed to `caml_register_generational_global_root`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_remove_generational_global_root(root_addr: *mut CamlValue) {
    with_global_roots_write(|roots| {
        roots.remove_generational(root_addr.cast::<u64>());
    });
}

/// Updates a generational global root slot to `newval` (`<caml/memory.h>`), shading the overwritten
/// value under Yuasa SATB and dirtying `root_addr` for minor GC **only** when `newval` is young.
///
/// # Arguments
/// * `root_addr` - Registered generational global root slot.
/// * `newval` - Replacement OCaml `value`.
///
/// # Safety
/// Caller must pass a valid writable 8-byte-aligned `value *` slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_modify_generational_global_root(
    root_addr: *mut CamlValue,
    newval: CamlValue,
) {
    if root_addr.is_null() {
        return;
    }
    // SAFETY: `root_addr` was checked non-null and holds the previous OCaml `value`.
    let old_rv = from_c_val(unsafe { root_addr.read() });
    shade_old_value_if_marking(old_rv);
    // SAFETY: Writing replacement `newval` into `root_addr`.
    unsafe { root_addr.write(newval) };
    let new_rv = from_c_val(newval);
    let is_young = with_thread_domain(|tctx| is_any_domain_young_block(&tctx.state, new_rv));
    if is_young {
        let roots_guard = global_runtime()
            .global_roots
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        roots_guard.mark_generational_dirty(root_addr.cast::<u64>());
    }
}

/// Internal heap allocation helper routing `<= MAX_YOUNG_WOSIZE` to the lock-free minor bump arena.
///
/// Advances `memprof_young_trigger` or runs coordinated STW minor GC on overflow, and routes larger
/// blocks directly to `MajorHeap` via `with_global_inner` (`lock_inner_stw_aware`).
///
/// # Arguments
/// * `wosize` - Payload word count (`0` returns canonical atom).
/// * `tag_byte` - Raw header tag byte.
/// * `fill_word` - Initial 64-bit word written to payload slots.
/// * `target` - [`AllocTarget::YoungPreferred`] or [`AllocTarget::MajorOnly`].
/// * `source` - [`memprof::MemprofAllocSource`] origin classification.
///
/// # Returns
/// Allocated [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on invalid `wosize` or allocation failure.
pub(super) fn alloc_block_with_fill(
    wosize: usize,
    tag_byte: u8,
    fill_word: u64,
    target: AllocTarget,
    source: memprof::MemprofAllocSource,
) -> OlangResult<RuntimeValue> {
    let tag = BlockTag::from_byte(tag_byte);
    if wosize == 0 {
        return Ok(RuntimeValue::atom(tag));
    }
    let wo = Wosize::new(u64::try_from(wosize).unwrap_or(u64::MAX))?;
    if target == AllocTarget::YoungPreferred
        && wo.words() <= MAX_YOUNG_WOSIZE
        && !tls_get_domain_ctx().is_null()
    {
        let young_res = with_thread_domain(|tctx| unsafe {
            // SAFETY: `tctx.state` owns the calling thread's valid minor bump arena.
            try_alloc_young(&mut tctx.state, wo, tag, fill_word, &mut tctx.minor_stats)
        });
        if let Some(young_blk) = young_res? {
            memprof::maybe_sample_allocation(
                young_blk,
                wo.words(),
                memprof::MemprofAllocGeneration::MinorNursery,
                source,
            );
            return Ok(young_blk);
        }
    }
    fiber_engine::run_on_domain_c_stack(|| {
        alloc_block_with_fill_slow(wo, tag, fill_word, target, source)
    })
}

/// Slow-path minor GC / `Memprof` rearm / `MajorHeap` allocation executed on `CamlDomainState::c_stack`
/// when invoked from a `2 KiB` effect fiber.
///
/// # Arguments
/// * `wo` - Non-zero payload [`Wosize`].
/// * `tag` - Decoded [`BlockTag`].
/// * `fill_word` - Initial 64-bit word written to payload slots.
/// * `target` - [`AllocTarget::YoungPreferred`] or [`AllocTarget::MajorOnly`].
/// * `source` - [`memprof::MemprofAllocSource`] origin classification.
///
/// # Returns
/// Allocated [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError`] on minor promotion or major allocation failure.
fn alloc_block_with_fill_slow(
    wo: Wosize,
    tag: BlockTag,
    fill_word: u64,
    target: AllocTarget,
    source: memprof::MemprofAllocSource,
) -> OlangResult<RuntimeValue> {
    if target == AllocTarget::YoungPreferred && wo.words() <= MAX_YOUNG_WOSIZE {
        for _ in 0..8 {
            let try_res = with_thread_domain(|tctx| -> OlangResult<(Option<RuntimeValue>, bool)> {
                // SAFETY: `tctx.state` owns the thread's valid minor bump arena.
                if let Some(blk) = unsafe {
                    try_alloc_young(&mut tctx.state, wo, tag, fill_word, &mut tctx.minor_stats)?
                } {
                    return Ok((Some(blk), false));
                }
                let lim = tctx.state.young_limit.load(Ordering::Acquire);
                if lim == crate::domain::STW_INTERRUPT_LIMIT {
                    return Ok((None, true));
                }
                if tctx.memprof_trigger.young_trigger_addr != 0 {
                    let req_bytes = wo.words().saturating_add(1).saturating_mul(8);
                    tctx.memprof_trigger
                        .rearm_past_allocation(&tctx.state, req_bytes);
                    // SAFETY: Retrying bump allocation against updated `young_limit`.
                    let retry = unsafe {
                        try_alloc_young(&mut tctx.state, wo, tag, fill_word, &mut tctx.minor_stats)?
                    };
                    if retry.is_some() {
                        return Ok((retry, false));
                    }
                }
                Ok((None, false))
            });
            let (opt_blk, was_stw_interrupt) = try_res?;
            if let Some(young_blk) = opt_blk {
                memprof::maybe_sample_allocation(
                    young_blk,
                    wo.words(),
                    memprof::MemprofAllocGeneration::MinorNursery,
                    source,
                );
                return Ok(young_blk);
            }
            poll_current_domain_stw_if_attached();
            signals::poll_and_deliver_pending_signals();
            if !was_stw_interrupt {
                promote_current_domain_minor()?;
                with_thread_domain(|tctx| {
                    tctx.memprof_trigger.rearm_for_domain_state(&tctx.state);
                });
            }
        }
    }
    let dom_id = with_thread_domain(|tctx| tctx.state.domain_id_typed().0);
    let maj_blk = with_global_inner(|g| g.major_heap.alloc_shr(wo, tag, fill_word, None))?;
    emit_live_runtime_counter_if_active(
        dom_id,
        RuntimeCounter::RequestMajorAllocShrWords,
        wo.words(),
    );
    memprof::maybe_sample_allocation(
        maj_blk,
        wo.words(),
        memprof::MemprofAllocGeneration::SharedMajor,
        source,
    );
    Ok(maj_blk)
}

/// Internal heap allocation helper initializing scannable payload slots to `Val_unit`.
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
pub(super) fn alloc_block_internal(
    wosize: usize,
    tag_byte: u8,
    target: AllocTarget,
) -> OlangResult<RuntimeValue> {
    alloc_block_with_fill(
        wosize,
        tag_byte,
        RuntimeValue::UNIT.raw(),
        target,
        memprof::MemprofAllocSource::Normal,
    )
}

/// Converts `usize` to `u64` without `as` casts or `Result`/`Option` debug stack temporaries.
///
/// # Arguments
/// * `v` - Input `usize`.
///
/// # Returns
/// Widened `u64`.
#[inline]
const fn usize_to_u64_fast(v: usize) -> u64 {
    #[cfg(target_pointer_width = "64")]
    {
        u64::from_ne_bytes(v.to_ne_bytes())
    }
    #[cfg(target_pointer_width = "32")]
    {
        let [b0, b1, b2, b3] = v.to_le_bytes();
        u64::from_le_bytes([b0, b1, b2, b3, 0, 0, 0, 0])
    }
}

/// Lock-free minor nursery bump leaf returning `0` on slow-path miss and raw payload bits on hit
/// (`< 64`-byte debug frame with zero `usize`/`Option`/`Result` temporaries on `2 KiB` fibers).
///
/// # Arguments
/// * `wosize` - Payload word count (`1..=256`).
/// * `tag_byte` - Raw header tag byte.
/// * `fill_word` - Initial 64-bit word written to payload slots.
///
/// # Returns
/// Non-zero raw block [`RuntimeValue`] bits on nursery hit, or `0` when slow-path allocation is needed.
#[inline(never)]
fn try_fast_young_bump_raw(wosize: usize, tag_byte: u8, fill_word: u64) -> u64 {
    if wosize > 256 {
        return 0;
    }
    let raw_tctx = tls_get_domain_ctx();
    if raw_tctx.is_null() {
        return 0;
    }
    // SAFETY: `raw_tctx` is uniquely owned by the calling OS thread.
    unsafe {
        let tctx = &mut *raw_tctx;
        if tctx.memprof_trigger.active_rate > 0.0 {
            return 0;
        }
        let wo_u64 = usize_to_u64_fast(wosize);
        let total_bytes_u64 = wo_u64.wrapping_add(1) << 3;
        let cur_u64 = tctx.state.young_ptr.raw();
        let new_u64 = cur_u64.saturating_sub(total_bytes_u64);
        if new_u64 < tctx.state.young_start.raw().max(1)
            || new_u64 < *tctx.state.young_limit.as_ptr()
        {
            return 0;
        }
        tctx.state.young_ptr = AbiPtr64::from_raw_u64(new_u64);
        #[cfg(target_pointer_width = "64")]
        let hdr_addr = usize::from_ne_bytes(new_u64.to_ne_bytes());
        #[cfg(target_pointer_width = "32")]
        let hdr_addr = usize::try_from(new_u64).unwrap_or(0);
        let hdr_ptr = ptr::with_exposed_provenance_mut::<u64>(hdr_addr);
        hdr_ptr.write((wo_u64 << 10) | u64::from(tag_byte));
        let mut idx = 1_usize;
        while idx <= wosize {
            hdr_ptr.add(idx).write(fill_word);
            idx = idx.wrapping_add(1);
        }
        tctx.minor_stats.minor_allocated_words = tctx
            .minor_stats
            .minor_allocated_words
            .saturating_add(wo_u64);
        new_u64.wrapping_add(8)
    }
}

/// Cold slow-path block allocator executed on `CamlDomainState::c_stack` (`64 KiB`).
///
/// # Arguments
/// * `wosize` - Non-zero payload word count.
/// * `tag` -Decoded [`BlockTag`].
/// * `fill_word` - Initial 64-bit payload fill word.
/// * `target` - [`AllocTarget::YoungPreferred`] or [`AllocTarget::MajorOnly`].
/// * `source` - [`memprof::MemprofAllocSource`] classification.
///
/// # Returns
/// Allocated [`RuntimeValue`].
#[cold]
#[inline(never)]
fn alloc_block_slow_on_c_stack(
    wosize: usize,
    tag: BlockTag,
    fill_word: u64,
    target: AllocTarget,
    source: memprof::MemprofAllocSource,
) -> RuntimeValue {
    fiber_engine::run_on_domain_c_stack(|| {
        let wo = or_raise_invalid_arg(Wosize::new(u64::try_from(wosize).unwrap_or(u64::MAX)));
        or_raise_invalid_arg(alloc_block_with_fill_slow(
            wo, tag, fill_word, target, source,
        ))
    })
}

/// Allocates a heap block with zero `OlangResult` stack temporaries on `2 KiB` (`Dynamic2KiB`) fiber frames,
/// attempting a lock-free minor bump in-place and routing slow-path GC / `Invalid_argument` raising onto `c_stack`.
///
/// # Arguments
/// * `wosize` - Payload word count (`0` returns canonical atom).
/// * `tag_byte` - Raw header tag byte.
/// * `fill_word` - Initial 64-bit word written to payload slots.
/// * `target` - [`AllocTarget::YoungPreferred`] or [`AllocTarget::MajorOnly`].
/// * `source` - [`memprof::MemprofAllocSource`] origin classification.
///
/// # Returns
/// Allocated [`RuntimeValue`].
pub(super) fn alloc_block_with_fill_or_raise(
    wosize: usize,
    tag_byte: u8,
    fill_word: u64,
    target: AllocTarget,
    source: memprof::MemprofAllocSource,
) -> RuntimeValue {
    let tag = BlockTag::from_byte(tag_byte);
    if wosize == 0 {
        return RuntimeValue::atom(tag);
    }
    if target == AllocTarget::YoungPreferred {
        let raw_young = try_fast_young_bump_raw(wosize, tag_byte, fill_word);
        if raw_young != 0 {
            return RuntimeValue::from_raw(raw_young);
        }
    }
    alloc_block_slow_on_c_stack(wosize, tag, fill_word, target, source)
}

/// Allocates a block of `wosize` words with C `tag_t` (`<caml/alloc.h>`).
///
/// # Arguments
/// * `wosize` - Payload word count (`0` returns canonical atom).
/// * `tag` - C `tag_t` (`unsigned int`, valid range `0..=255`).
///
/// # Returns
/// Newly allocated `value`.
///
/// # Safety
/// Caller must ensure live `value` locals are rooted via `CAMLparam*` / `CAMLlocal*`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_alloc(wosize: CamlSize, tag: c_uint) -> CamlValue {
    let tag_byte = or_raise_invalid_arg(CAbiBlockTag::new(tag)).to_byte();
    let wo_usize = usize::try_from(wosize).unwrap_or(usize::MAX);
    to_c_val(alloc_block_with_fill_or_raise(
        wo_usize,
        tag_byte,
        RuntimeValue::UNIT.raw(),
        AllocTarget::YoungPreferred,
        memprof::MemprofAllocSource::Normal,
    ))
}

/// Allocates a small young block (`1 <= wosize <= Max_young_wosize`, `<caml/alloc.h>`).
///
/// # Arguments
/// * `wosize` - Payload word count (`1..=256`).
/// * `tag` - C `tag_t` (`unsigned int`, valid range `0..=255`).
///
/// # Returns
/// Newly allocated young `value`.
///
/// # Safety
/// Caller must initialize all `wosize` fields before the next GC safepoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_alloc_small(wosize: CamlSize, tag: c_uint) -> CamlValue {
    let tag_byte = or_raise_invalid_arg(CAbiBlockTag::new(tag)).to_byte();
    if wosize == 0 || wosize > MAX_YOUNG_WOSIZE {
        return fiber_engine::run_on_domain_c_stack(|| {
            raise_named_with_rust_str(
                "Invalid_argument",
                &format!("caml_alloc_small: wosize {wosize} outside 1..={MAX_YOUNG_WOSIZE}"),
            )
        });
    }
    let wo_usize = usize::try_from(wosize).unwrap_or(usize::MAX);
    to_c_val(alloc_block_with_fill_or_raise(
        wo_usize,
        tag_byte,
        RuntimeValue::UNIT.raw(),
        AllocTarget::YoungPreferred,
        memprof::MemprofAllocSource::Normal,
    ))
}

/// Allocates a block directly in the shared non-moving major heap (`<caml/alloc.h>`).
///
/// # Arguments
/// * `wosize` - Payload word count.
/// * `tag` - C `tag_t` (`unsigned int`, valid range `0..=255`).
///
/// # Returns
/// Newly allocated major-heap `value`.
///
/// # Safety
/// Safe when called from an attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_alloc_shr(wosize: CamlSize, tag: c_uint) -> CamlValue {
    let tag_byte = or_raise_invalid_arg(CAbiBlockTag::new(tag)).to_byte();
    let wo_usize = usize::try_from(wosize).unwrap_or(usize::MAX);
    to_c_val(alloc_block_with_fill_or_raise(
        wo_usize,
        tag_byte,
        RuntimeValue::UNIT.raw(),
        AllocTarget::MajorOnly,
        memprof::MemprofAllocSource::Normal,
    ))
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
pub unsafe extern "C" fn caml_alloc_tuple(wosize: CamlSize) -> CamlValue {
    // SAFETY: Same invariants as `caml_alloc(wosize, 0)`.
    unsafe { caml_alloc(wosize, 0) }
}

/// Allocates an uninitialized/zero-padded `String_tag` block of `len_bytes` (`<caml/alloc.h>`),
/// routing `wosize <= MAX_YOUNG_WOSIZE` through lock-free minor-heap bump allocation.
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
pub unsafe extern "C" fn caml_alloc_string(len_bytes: CamlSize) -> CamlValue {
    let rv = fiber_engine::run_on_domain_c_stack(|| {
        let len_usize = usize::try_from(len_bytes).unwrap_or(usize::MAX);
        let res = compute_string_layout(len_usize).and_then(|(wo, pad_byte)| {
            let wo_usize = usize::try_from(wo.words()).unwrap_or(usize::MAX);
            let blk = alloc_block_with_fill(
                wo_usize,
                BlockTag::String.to_byte(),
                0,
                AllocTarget::YoungPreferred,
                memprof::MemprofAllocSource::Normal,
            )?;
            let total_bytes = wo_usize.saturating_mul(8);
            let u8_ptr = blk.as_block_ptr()?.cast::<u8>();
            // SAFETY: `blk` was zero-filled with `total_bytes >= 8` bytes; writing trailing OCaml pad byte.
            unsafe { u8_ptr.add(total_bytes.saturating_sub(1)).write(pad_byte) };
            Ok(blk)
        });
        or_raise_invalid_arg(res)
    });
    to_c_val(rv)
}

/// Allocates an OCaml `string` initialized from `bytes[0..len_bytes]` (`<caml/alloc.h>`),
/// routing `wosize <= MAX_YOUNG_WOSIZE` through lock-free minor-heap bump allocation.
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
    len_bytes: CamlSize,
    bytes: *const c_char,
) -> CamlValue {
    let rv = fiber_engine::run_on_domain_c_stack(|| {
        let len_usize = usize::try_from(len_bytes).unwrap_or(usize::MAX);
        let res = if len_usize > 0 && bytes.is_null() {
            Err(OlangError::RuntimeFault {
                subsystem: "alloc",
                reason: String::from(
                    "caml_alloc_initialized_string: null source with len_bytes > 0",
                ),
            })
        } else {
            compute_string_layout(len_usize).and_then(|(wo, _)| {
                // Snapshot source bytes before allocation in case `bytes` aliases a movable OCaml string across minor GC!
                let owned_copy: Vec<u8> = if len_usize == 0 {
                    Vec::new()
                } else {
                    // SAFETY: `bytes` was checked non-null and has `len_usize` readable bytes.
                    unsafe { core::slice::from_raw_parts(bytes.cast::<u8>(), len_usize) }.to_vec()
                };
                let wo_usize = usize::try_from(wo.words()).unwrap_or(usize::MAX);
                let blk = alloc_block_with_fill(
                    wo_usize,
                    BlockTag::String.to_byte(),
                    0,
                    AllocTarget::YoungPreferred,
                    memprof::MemprofAllocSource::Normal,
                )?;
                // SAFETY: `blk` was allocated with `compute_string_layout(len_usize)` words and `BlockTag::String`.
                unsafe { blk.init_string_bytes(&owned_copy)? };
                Ok(blk)
            })
        };
        or_raise_invalid_arg(res)
    });
    to_c_val(rv)
}

/// Allocates an OCaml `string` copied from NUL-terminated `c_str` (`<caml/alloc.h>`),
/// routing `wosize <= MAX_YOUNG_WOSIZE` through lock-free minor-heap bump allocation.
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
pub unsafe extern "C" fn caml_copy_string(c_str: *const c_char) -> CamlValue {
    let (ptr, len_u64) = fiber_engine::run_on_domain_c_stack(|| {
        // SAFETY: `c_str` is `NULL` or NUL-terminated per contract.
        let bytes = unsafe { c_str_bytes(c_str) };
        (
            bytes.as_ptr().cast::<c_char>(),
            u64::try_from(bytes.len()).unwrap_or(0),
        )
    });
    // SAFETY: `(ptr, len_u64)` points to `c_str` bytes.
    unsafe { caml_alloc_initialized_string(len_u64, ptr) }
}

/// Boxes an IEEE-754 `double` into a `Double_tag` (`253`) block via lock-free minor-heap bump allocation (`<caml/alloc.h>`).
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
pub unsafe extern "C" fn caml_copy_double(d: f64) -> CamlValue {
    to_c_val(alloc_block_with_fill_or_raise(
        1,
        BlockTag::Double.to_byte(),
        d.to_bits(),
        AllocTarget::YoungPreferred,
        memprof::MemprofAllocSource::Normal,
    ))
}

/// Boxes a signed `int32_t` into a 2-word `Custom_tag` (`"_i"`) block via lock-free minor-heap bump allocation (`<caml/alloc.h>`).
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
pub unsafe extern "C" fn caml_copy_int32(i: i32) -> CamlValue {
    let ops_word = u64::try_from((&raw const INT32_CUSTOM_OPS).addr()).unwrap_or(0);
    let blk = alloc_block_with_fill_or_raise(
        2,
        BlockTag::Custom.to_byte(),
        ops_word,
        AllocTarget::YoungPreferred,
        memprof::MemprofAllocSource::Custom,
    );
    let ptr = ptr::with_exposed_provenance_mut::<u64>(usize::try_from(blk.raw()).unwrap_or(0));
    // SAFETY: `blk` has 2 words; word 0 holds `&INT32_CUSTOM_OPS` and word 1 holds the `i32` payload.
    unsafe {
        ptr.add(1).write(0);
        ptr.add(1).cast::<i32>().write_unaligned(i);
    }
    to_c_val(blk)
}

/// Boxes a signed `int64_t` into a 2-word `Custom_tag` (`"_j"`) block via lock-free minor-heap bump allocation (`<caml/alloc.h>`).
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
pub unsafe extern "C" fn caml_copy_int64(i: i64) -> CamlValue {
    let ops_word = u64::try_from((&raw const INT64_CUSTOM_OPS).addr()).unwrap_or(0);
    let blk = alloc_block_with_fill_or_raise(
        2,
        BlockTag::Custom.to_byte(),
        ops_word,
        AllocTarget::YoungPreferred,
        memprof::MemprofAllocSource::Custom,
    );
    let ptr = ptr::with_exposed_provenance_mut::<u64>(usize::try_from(blk.raw()).unwrap_or(0));
    // SAFETY: `blk` has 2 words; word 0 holds `&INT64_CUSTOM_OPS` and word 1 holds the `i64` payload.
    unsafe { ptr.add(1).write(i.cast_unsigned()) };
    to_c_val(blk)
}

/// Boxes a signed `intnat` into a 2-word `Custom_tag` (`"_n"`) block via lock-free minor-heap bump allocation (`<caml/alloc.h>`).
///
/// # Arguments
/// * `i` - Signed 64-bit native word integer.
///
/// # Returns
/// Boxed `nativeint` `value`.
///
/// # Safety
/// Safe on any attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_copy_nativeint(i: CamlValue) -> CamlValue {
    let ops_word = u64::try_from((&raw const NATIVEINT_CUSTOM_OPS).addr()).unwrap_or(0);
    let blk = alloc_block_with_fill_or_raise(
        2,
        BlockTag::Custom.to_byte(),
        ops_word,
        AllocTarget::YoungPreferred,
        memprof::MemprofAllocSource::Custom,
    );
    let ptr = ptr::with_exposed_provenance_mut::<u64>(usize::try_from(blk.raw()).unwrap_or(0));
    // SAFETY: `blk` has 2 words; word 0 holds `&NATIVEINT_CUSTOM_OPS` and word 1 holds `i`.
    unsafe { ptr.add(1).write(i.cast_unsigned()) };
    to_c_val(blk)
}

/// Allocates a flat `Double_array_tag` (`254`) float array of `len` elements (`<caml/alloc.h>`),
/// routing `len <= MAX_YOUNG_WOSIZE` through lock-free minor-heap bump allocation.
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
pub unsafe extern "C" fn caml_alloc_float_array(len: CamlSize) -> CamlValue {
    if len == 0 {
        return to_c_val(RuntimeValue::atom(BlockTag::Structured(0)));
    }
    let len_usize = usize::try_from(len).unwrap_or(usize::MAX);
    to_c_val(alloc_block_with_fill_or_raise(
        len_usize,
        BlockTag::DoubleArray.to_byte(),
        0,
        AllocTarget::YoungPreferred,
        memprof::MemprofAllocSource::Normal,
    ))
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
pub unsafe extern "C" fn caml_alloc_some(v: CamlValue) -> CamlValue {
    let blk = alloc_block_with_fill_or_raise(
        1,
        0,
        from_c_val(v).raw(),
        AllocTarget::YoungPreferred,
        memprof::MemprofAllocSource::Normal,
    );
    to_c_val(blk)
}
