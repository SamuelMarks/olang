// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `ConcurrentSlabPromotionSink`, `ParallelDomainMinorPlan`, STW rendezvous, and `execute_parallel_minor_workers`.

use crate::domain::{CamlRootsBlock, DomainId};
use crate::ffi::{
    CAML_SCANNING_ONLY_YOUNG_VALUES, StackFirstBuf, ThreadDomainContext,
    collect_scan_roots_hook_slots, global_runtime, with_gc_roots_and_frametables,
    with_global_inner, with_global_inner_no_poll, with_live_stw_thread_domains, with_thread_domain,
};
#[cfg(not(target_family = "wasm"))]
use crate::ffi::{GlobalFfiInner, with_gc_roots_frametables_and_inner};
use crate::frametable::{DerivedPointerFixup, StackMapArch, apply_post_promotion_fixups};
use crate::gc_major::{DomainMarkStack, MajorHeap, SatbBarrierMode};
use crate::gc_minor::{
    FrametableRegistry, GlobalRootSet, MinorPromotionSink, MinorRootBundle, YoungNurseryBounds,
    collect_c_local_roots, collect_minor_with_sink, evacuate_minor_roots_parallel_worker,
    is_young_in_nurseries,
};
#[cfg(not(target_family = "wasm"))]
use crate::gc_minor::{collect_minor_with_stackmaps, collect_minor_with_stackmaps_and_sink};
use crate::gc_slab::DomainMajorSlabCache;
use crate::ports::HostMemoryPort;
use crate::value::{CONT_TAG_BYTE, DecodedHeader, RuntimeValue};
use olang_error::OlangResult;
use olang_types::ocaml_abi::{BlockTag, OcamlInt63, Wosize};
use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::Ordering;

/// Walks `[young_ptr .. young_end)` header-by-header to build the exact set of allocated young
/// block `RuntimeValue` addresses on `tctx`.
///
/// # Arguments
/// * `tctx` - Thread-local [`ThreadDomainContext`] owning the minor arena.
///
/// # Returns
/// Exact set of live young block first-field addresses (`u64`).
#[cfg(not(target_family = "wasm"))]
fn build_exact_young_block_set(tctx: &ThreadDomainContext) -> BTreeSet<u64> {
    let mut set = BTreeSet::new();
    let mut cur = tctx.state.young_ptr.addr();
    let yend = tctx.state.young_end.addr();
    while cur.saturating_add(8) <= yend {
        let hdr_ptr = core::ptr::with_exposed_provenance::<u64>(cur);
        // SAFETY: `cur` lies within the mapped 8-byte-aligned `[young_ptr .. young_end)` region.
        let raw_hdr = unsafe { hdr_ptr.read() };
        let hdr = DecodedHeader::from_raw(raw_hdr);
        let step_bytes = usize::try_from(hdr.wosize_words.saturating_add(1))
            .unwrap_or(1)
            .saturating_mul(8);
        let val_addr = u64::try_from(cur.saturating_add(8)).unwrap_or(0);
        set.insert(val_addr);
        cur = cur.saturating_add(step_bytes);
    }
    set
}

/// Scans 8-byte-aligned native stack words in `ranges`, returning mutable slot pointers whose
/// contents satisfy `pred`.
///
/// # Arguments
/// * `ranges` - `(low_sp, high_top)` native stack address ranges to inspect.
/// * `pred` - Word predicate selecting candidate GC root slots.
///
/// # Returns
/// Mutable pointers to stack words matching `pred`.
#[cfg(not(target_family = "wasm"))]
pub(super) fn scan_native_stack_ranges<F: Fn(u64) -> bool>(
    ranges: &[(usize, usize)],
    pred: F,
) -> Vec<*mut u64> {
    let mut out = Vec::new();
    let csr_words = StackMapArch::current_host().machine_context_gpr_csr_words();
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
        if let Some(mc_addr) = crate::arch::lookup_paused_context_mut_addr_by_sp(low) {
            for &(_, word_idx) in csr_words {
                let csr_ptr = core::ptr::with_exposed_provenance_mut::<u64>(
                    mc_addr.saturating_add(word_idx.saturating_mul(8)),
                );
                // SAFETY: `mc_addr` points to a live heap-pinned `MachineContext` registered for `low`.
                let word = unsafe { csr_ptr.read() };
                if pred(word) {
                    out.push(csr_ptr);
                }
            }
        }
    }
    out
}

/// Visits every slot pointer from a `CAMLparam` / `CAMLlocal` [`CamlRootsBlock`] chain via `on_slot`.
///
/// # Arguments
/// * `head` - Head pointer of the [`CamlRootsBlock`] linked list.
/// * `on_slot` - Callback receiving each `*mut u64` root slot pointer.
///
/// # Safety
/// Every node reachable from `head` must be a live [`CamlRootsBlock`] with valid `tables` pointers.
unsafe fn collect_caml_roots_chain_slots_with<F: FnMut(*mut u64)>(
    mut head: *mut CamlRootsBlock,
    mut on_slot: F,
) {
    while !head.is_null() {
        // SAFETY: `head` points to a valid `CAMLparam` frame on an active or suspended stack.
        let frame = unsafe { &*head };
        let tables = usize::try_from(frame.ntables.max(0)).unwrap_or(0).min(5);
        let items = usize::try_from(frame.nitems.max(0)).unwrap_or(0);
        for &tbl_abi in frame.tables.iter().take(tables) {
            let tbl = tbl_abi.as_mut_ptr();
            if !tbl.is_null() {
                for i in 0..items {
                    // SAFETY: Each registered table has `nitems` contiguous `u64` value slots.
                    on_slot(unsafe { tbl.add(i) });
                }
            }
        }
        head = frame.next.as_mut_ptr();
    }
}

/// Appends every slot pointer from a `CAMLparam` / `CAMLlocal` [`CamlRootsBlock`] chain to `out`.
///
/// # Arguments
/// * `head` - Head pointer of the [`CamlRootsBlock`] linked list.
/// * `out` - Destination root-slot pointer accumulator.
///
/// # Safety
/// Every node reachable from `head` must be a live [`CamlRootsBlock`] with valid `tables` pointers.
pub(super) unsafe fn collect_caml_roots_chain_slots(
    head: *mut CamlRootsBlock,
    out: &mut Vec<*mut u64>,
) {
    // SAFETY: Caller upholds all `collect_caml_roots_chain_slots_with` invariants.
    unsafe { collect_caml_roots_chain_slots_with(head, |slot| out.push(slot)) };
}

/// Appends scannable field pointers of `MajorHeap` blocks that currently hold young values in
/// `young_set` (covering lock-free `Atomic.compare_and_set` / `Atomic.exchange` writes).
///
/// # Arguments
/// * `major_heap` - Shared [`MajorHeap`] inspected for major-to-young references.
/// * `young_set` - Exact set of young block addresses on the promoting domain.
/// * `out` - Destination root-slot pointer accumulator.
#[cfg(not(target_family = "wasm"))]
fn collect_major_to_young_atomic_slots(
    major_heap: &MajorHeap<HostMemoryPort>,
    young_set: &BTreeSet<u64>,
    out: &mut Vec<*mut u64>,
) {
    for addr in major_heap.live_block_addresses() {
        let base =
            core::ptr::with_exposed_provenance_mut::<u64>(usize::try_from(addr).unwrap_or(0));
        // SAFETY: `addr` is a registered live 8-byte-aligned block in `major_heap` with header at `base[-1]`.
        let hdr = DecodedHeader::from_raw(unsafe { base.sub(1).read() });
        if !hdr.is_scannable() {
            continue;
        }
        let n = usize::try_from(hdr.wosize_words).unwrap_or(0);
        // SAFETY: `base` points to `n` payload words of live major block `addr`.
        let infix_limit = unsafe { hdr.closure_infix_scan_limit(base) };
        let mut idx = usize::from(hdr.tag == BlockTag::Closure);
        while idx < n {
            // SAFETY: `idx < wosize_words` on live block at `base`.
            let fptr = unsafe { base.add(idx) };
            let word = unsafe { fptr.read() };
            if DecodedHeader::is_embedded_infix_header_at(word, idx, n, infix_limit) {
                idx = idx.saturating_add(2);
                continue;
            }
            if young_set.contains(&word) {
                out.push(fptr);
            }
            idx = idx.saturating_add(1);
        }
    }
}

/// Lock-free [`MinorPromotionSink`] allocating Cheney-promoted blocks directly from the calling
/// domain's thread-local [`DomainMajorSlabCache`] across all major GC phases (`BornBlack` during
/// concurrent Yuasa SATB marking) and pushing promoted major children onto [`DomainMarkStack`].
struct ConcurrentSlabPromotionSink {
    /// Promoting domain's concurrent mark stack receiving shaded major children when SATB is active.
    mark_stack: Arc<DomainMarkStack>,
    /// Active [`SatbBarrierMode`] observed at minor-GC start.
    barrier_mode: SatbBarrierMode,
}

impl ConcurrentSlabPromotionSink {
    /// Creates a [`ConcurrentSlabPromotionSink`] bound to `mark_stack` and the current SATB phase.
    ///
    /// # Arguments
    /// * `mark_stack` - Promoting domain's [`DomainMarkStack`].
    ///
    /// # Returns
    /// Configured [`ConcurrentSlabPromotionSink`].
    pub(super) fn new(mark_stack: Arc<DomainMarkStack>) -> Self {
        let barrier_mode = if global_runtime().satb_marking_active.load(Ordering::Acquire) {
            SatbBarrierMode::ActiveSnapshotAtTheBeginning
        } else {
            SatbBarrierMode::Inactive
        };
        Self {
            mark_stack,
            barrier_mode,
        }
    }
}

impl MinorPromotionSink for ConcurrentSlabPromotionSink {
    fn alloc_promoted_block(
        &mut self,
        cache: &mut DomainMajorSlabCache,
        wosize: Wosize,
        tag: BlockTag,
    ) -> OlangResult<RuntimeValue> {
        // SAFETY: Claimed domain slabs (`claimed_flag == 1`) are disjoint from concurrent sweep cursors
        // and use atomic `SlabMarkBitmap` CAS + `BornBlack` coloring during `ActiveSnapshotAtTheBeginning`.
        if let Some(fast_val) =
            unsafe { cache.try_alloc_local_with_barrier(wosize, tag, 0, self.barrier_mode)? }
        {
            return Ok(fast_val);
        }
        with_global_inner_no_poll(|inner| {
            inner
                .major_heap
                .alloc_shr_with_domain_cache(cache, wosize, tag, 0)
        })
    }

    unsafe fn shade_if_marking(&mut self, child: RuntimeValue) -> OlangResult<()> {
        if self.barrier_mode == SatbBarrierMode::ActiveSnapshotAtTheBeginning && child.is_block() {
            self.mark_stack.push_local(child);
        }
        Ok(())
    }
}

/// Scans scannable `MajorHeap` blocks allocated directly via `alloc_shr` since the last GC for
/// unbarriered young fields residing in any nursery in `nurseries`.
///
/// # Arguments
/// * `nurseries` - Active domain [`YoungNurseryBounds`] intervals.
/// * `dirty_blocks` - Drained raw addresses from [`MajorHeap::take_dirty_direct_shr_blocks`].
/// * `out` - Stack-first destination root-slot pointer accumulator.
fn collect_dirty_direct_shr_young_slots_in_nurseries<const S: usize>(
    nurseries: &[YoungNurseryBounds],
    dirty_blocks: &[u64],
    out: &mut StackFirstBuf<*mut u64, S>,
) {
    for &addr in dirty_blocks {
        let base =
            core::ptr::with_exposed_provenance_mut::<u64>(usize::try_from(addr).unwrap_or(0));
        // SAFETY: `addr` is a live scannable block in `MajorHeap` with header at `base[-1]`.
        let hdr = DecodedHeader::from_raw(unsafe { base.sub(1).read() });
        let n = usize::try_from(hdr.wosize_words).unwrap_or(0);
        // SAFETY: `base` points to `n` payload words of live `MajorHeap` block `addr`.
        let infix_limit = unsafe { hdr.closure_infix_scan_limit(base) };
        let mut idx = usize::from(hdr.tag == BlockTag::Closure);
        while idx < n {
            // SAFETY: `idx < wosize_words` on live block at `base`.
            let fptr = unsafe { base.add(idx) };
            let word = unsafe { fptr.read() };
            if DecodedHeader::is_embedded_infix_header_at(word, idx, n, infix_limit) {
                idx = idx.saturating_add(2);
                continue;
            }
            if is_young_in_nurseries(nurseries, RuntimeValue::from_raw(word)) {
                out.push(fptr);
            }
            idx = idx.saturating_add(1);
        }
    }
}

/// Reads the caller's active hardware frame pointer (`x29` on `aarch64`, `rbp` on `x86_64`) on Apple Darwin.
///
/// # Returns
/// Current frame pointer address as `usize`.
#[cfg(target_vendor = "apple")]
#[inline]
fn current_frame_pointer() -> usize {
    let fp: usize;
    #[cfg(target_arch = "aarch64")]
    // SAFETY: Reading `x29` has no memory or stack side effects.
    unsafe {
        core::arch::asm!("mov {}, x29", out(reg) fp, options(nomem, nostack, preserves_flags));
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: Reading `rbp` has no memory or stack side effects.
    unsafe {
        core::arch::asm!("mov {}, rbp", out(reg) fp, options(nomem, nostack, preserves_flags));
    }
    fp
}

/// Narrows `ranges[0]` via the ABI-mandated active frame-pointer chain on Apple Darwin targets.
///
/// # Arguments
/// * `frametables` - Active [`FrametableRegistry`].
/// * `ranges` - Mutable `(low_sp, stack_top)` scan intervals.
///
/// # Safety
/// Caller must ensure `ranges[0]`, if present, spans a readable pinned stack segment.
#[cfg(target_vendor = "apple")]
pub(super) unsafe fn maybe_narrow_active_range(
    frametables: &FrametableRegistry,
    ranges: &mut [(usize, usize)],
) {
    // SAFETY: Caller upholds pinned stack readability for `ranges[0]`.
    unsafe {
        frametables.narrow_active_range_via_fp(current_frame_pointer(), ranges);
    }
}

/// Leaves `ranges` intact on `.pdata` (Windows) and `.eh_frame` (all ELF Unix architectures)
/// virtual-unwind targets where Rust/C frames may omit frame pointers (`frame_pointer: MayOmit`).
///
/// # Arguments
/// * `frametables` - Active [`FrametableRegistry`].
/// * `ranges` - Mutable `(low_sp, stack_top)` scan intervals.
///
/// # Safety
/// Safe no-op preserving caller signature parity across target OSes.
#[cfg(all(not(target_family = "wasm"), not(target_vendor = "apple")))]
pub(super) const unsafe fn maybe_narrow_active_range(
    frametables: &FrametableRegistry,
    ranges: &mut [(usize, usize)],
) {
    let _ = (frametables, ranges);
}

/// Drains dirty direct-`alloc_shr` block addresses and invalidates OO method caches when flagged.
///
/// # Returns
/// Drained scannable major-block addresses allocated since the previous minor collection.
fn take_dirty_shr_if_needed() -> Vec<u64> {
    let rt = global_runtime();
    let need_dirty = rt.has_dirty_direct_shr.load(Ordering::Acquire);
    let need_icache = rt.has_inline_method_caches.load(Ordering::Acquire);
    if need_dirty || need_icache {
        with_global_inner(|inner| {
            inner.invalidate_inline_method_caches();
            inner.major_heap.take_dirty_direct_shr_blocks()
        })
    } else {
        Vec::new()
    }
}

/// Promotes all live young blocks on `tctx`, dispatching to the lock-free stackmap or exact
/// shadow-stack + thread-local `BiBOP` slab fast path when `.llvm_stackmaps` or
/// `ExactShadowStackActive` is enabled, or falling back to conservative scanning in C FFI tests.
///
/// # Arguments
/// * `tctx` - Promoting domain's [`ThreadDomainContext`].
/// * `caller_sp` - Approximate native stack pointer of the mutator triggering minor GC.
///
/// Runs minor GC on `tctx` using exact `.llvm_stackmaps` or `ExactShadowStackActive` root buffers.
///
/// # Arguments
/// * `tctx` - Calling domain's [`ThreadDomainContext`].
/// * `caller_sp` - Active native stack pointer at the safepoint.
/// * `has_stackmaps` - Whether at least one `.llvm_stackmaps` section is registered.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on minor promotion failure.
fn promote_domain_minor_exact_or_stackmap(
    tctx: &mut ThreadDomainContext,
    caller_sp: usize,
    has_stackmaps: bool,
) -> OlangResult<()> {
    let dirty = take_dirty_shr_if_needed();
    with_gc_roots_and_frametables(|global_roots, frametables| {
        let mut ranges = StackFirstBuf::<(usize, usize), 4>::new((0, 0));
        let mut extra_slots = StackFirstBuf::<*mut u64, 32>::new(core::ptr::null_mut());
        let mut saved_chains = StackFirstBuf::<*mut CamlRootsBlock, 4>::new(core::ptr::null_mut());
        tctx.hw_fibers.collect_active_and_parent_gc_scan_into(
            caller_sp,
            &mut ranges,
            &mut extra_slots,
            &mut saved_chains,
        );
        tctx.hw_fibers.collect_all_continuations_minor_scan_into(
            &mut ranges,
            &mut extra_slots,
            &mut saved_chains,
        );
        crate::ffi::systhreads::collect_suspended_systhread_scan_into(
            tctx,
            &mut ranges,
            &mut extra_slots,
            &mut saved_chains,
        );
        extra_slots.push(&raw mut *tctx.dls_state);
        extra_slots.push(&raw mut *tctx.caught_exn_slot);
        let mut hook_slots = Vec::new();
        collect_scan_roots_hook_slots(
            CAML_SCANNING_ONLY_YOUNG_VALUES,
            &raw mut *tctx.state,
            &mut hook_slots,
        );
        extra_slots.extend_slice(&hook_slots);
        for &chain in saved_chains.as_slice() {
            // SAFETY: `chain` was saved from a valid fiber's `CamlDomainState::local_roots`.
            unsafe {
                collect_caml_roots_chain_slots_with(chain, |slot| extra_slots.push(slot));
            };
        }
        if !dirty.is_empty() {
            let single = [YoungNurseryBounds::from_domain_state(&tctx.state)];
            collect_dirty_direct_shr_young_slots_in_nurseries(&single, &dirty, &mut extra_slots);
        }
        let mut bundle = MinorRootBundle {
            frametables,
            fiber_stacks: &[],
            globals: global_roots,
            remembered_set: &mut tctx.remembered,
            extra_root_slots: extra_slots.as_slice(),
        };
        let mut sink = ConcurrentSlabPromotionSink::new(Arc::clone(&tctx.mark_stack));
        #[cfg(target_family = "wasm")]
        {
            let _ = (has_stackmaps, &mut ranges);
            // SAFETY: WebAssembly always uses `WasmLinearShadowStack` (`local_roots` chains).
            unsafe {
                collect_minor_with_sink(
                    &mut tctx.state,
                    &mut sink,
                    &mut bundle,
                    &mut tctx.minor_stats,
                )
            }
        }
        #[cfg(not(target_family = "wasm"))]
        if has_stackmaps {
            // SAFETY: `ranges` spans the active pinned thread/fiber stack on this domain.
            unsafe {
                maybe_narrow_active_range(frametables, ranges.as_mut_slice());
            }
            // SAFETY: All root slots in `bundle` and stack intervals in `ranges` are valid.
            unsafe {
                collect_minor_with_stackmaps_and_sink(
                    &mut tctx.state,
                    &mut sink,
                    &mut bundle,
                    ranges.as_slice(),
                    StackMapArch::current_host(),
                    &mut tctx.minor_stats,
                )
            }
        } else {
            // SAFETY: Under `ExactShadowStackActive`, all live mutator roots are registered.
            unsafe {
                collect_minor_with_sink(
                    &mut tctx.state,
                    &mut sink,
                    &mut bundle,
                    &mut tctx.minor_stats,
                )
            }
        }
    })
}

/// Promotes the calling domain's minor heap automatically using `StackMap`, exact shadow stack, or conservative scan,
/// returning any post-minor `Gc.Memprof` actions to execute once `&mut ThreadDomainContext` is released.
///
/// # Arguments
/// * `tctx` - Calling domain's [`ThreadDomainContext`].
/// * `caller_sp` - Active native stack pointer at the safepoint.
///
/// # Returns
/// Vector of post-minor [`crate::ffi::memprof::PendingMinorMemprofAction`]s to deliver outside `with_thread_domain`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if minor-to-major promotion fails.
pub(in crate::ffi) fn promote_domain_minor_auto(
    tctx: &mut ThreadDomainContext,
    caller_sp: usize,
) -> OlangResult<Vec<crate::ffi::memprof::PendingMinorMemprofAction>> {
    tctx.last_safepoint_sp.store(caller_sp, Ordering::Release);
    if tctx.state.young_ptr == tctx.state.young_end {
        tctx.remembered.clear();
        tctx.minor_stats.minor_collections = tctx.minor_stats.minor_collections.saturating_add(1);
        return Ok(Vec::new());
    }
    let dom_id = tctx.state.domain_id_typed().0;
    let (has_stackmaps, exact_shadow) = with_gc_roots_and_frametables(|_, ft| {
        (ft.has_llvm_stackmaps(), ft.is_exact_shadow_stack_mode())
    });
    let res = if has_stackmaps || exact_shadow {
        promote_domain_minor_exact_or_stackmap(tctx, caller_sp, has_stackmaps)
    } else {
        #[cfg(target_family = "wasm")]
        {
            let _ = caller_sp;
            Ok(())
        }
        #[cfg(not(target_family = "wasm"))]
        with_gc_roots_frametables_and_inner(|roots, frametables, inner| {
            promote_domain_minor_with_sp(tctx, roots, frametables, inner, caller_sp)
        })
    };
    res?;
    let actions = crate::ffi::memprof::collect_post_minor_memprof_actions(dom_id);
    tctx.memprof_trigger.rearm_for_domain_state(&tctx.state);
    Ok(actions)
}

/// Prepared per-domain root slots and stackmap derived-pointer fixups for parallel STW minor GC.
struct ParallelDomainMinorPlan {
    /// Disjoint `*mut u64` root and `DomainRefTable` slot pointers assigned to this domain worker.
    slots: Vec<*mut u64>,
    /// Post-promotion `.llvm_stackmaps` derived interior-pointer fixups for this domain's stacks.
    derived_fixups: Vec<DerivedPointerFixup>,
}

/// Wrapper sending `*mut u64` slot slices across scoped parallel STW minor-GC threads.
struct SendSlotVec(Vec<*mut u64>);

// SAFETY: All mutator domains are paused inside `StwCoordinator::run_stw_handshake` and `slots` are
// partitioned disjointly across workers before entering `std::thread::scope`.

unsafe impl Send for SendSlotVec {}

/// Shared read-only environment passed across per-domain minor root preparation at STW.
struct ParallelMinorScanEnv<'a> {
    /// Snapshot of all active [`YoungNurseryBounds`].
    nurseries: &'a [YoungNurseryBounds],
    /// Exact young block set populated only when running in conservative C/Rust test mode.
    all_young_conservative: &'a BTreeSet<u64>,
    /// Drained direct-`alloc_shr` scannable major block addresses.
    dirty_shr: &'a [u64],
    /// Shared [`GlobalRootSet`].
    global_roots: &'a GlobalRootSet,
    /// Shared [`FrametableRegistry`].
    frametables: &'a FrametableRegistry,
}

/// Collects root and `DomainRefTable` slots for `dom_ctx` during a coordinated multi-domain STW minor GC.
///
/// # Arguments
/// * `dom_ctx` - Paused or leader [`ThreadDomainContext`].
/// * `is_worker_zero` - Whether this worker also scans shared global minor roots, process-wide native continuations, and `dirty_shr`.
/// * `sp` - Domain safepoint stack pointer.
/// * `env` - Shared [`ParallelMinorScanEnv`].
///
/// # Returns
/// [`ParallelDomainMinorPlan`] for `dom_ctx`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if a `CAMLparam` `local_roots` frame is corrupted.
fn prepare_single_domain_parallel_minor_plan(
    dom_ctx: &mut ThreadDomainContext,
    is_worker_zero: bool,
    sp: usize,
    env: &ParallelMinorScanEnv<'_>,
) -> OlangResult<ParallelDomainMinorPlan> {
    let mut ranges = StackFirstBuf::<(usize, usize), 4>::new((0, 0));
    let mut extra = StackFirstBuf::<*mut u64, 32>::new(core::ptr::null_mut());
    let mut chains = StackFirstBuf::<*mut CamlRootsBlock, 4>::new(core::ptr::null_mut());
    dom_ctx.hw_fibers.collect_active_and_parent_gc_scan_into(
        sp,
        &mut ranges,
        &mut extra,
        &mut chains,
    );
    #[cfg(target_family = "wasm")]
    dom_ctx.hw_fibers.collect_all_continuations_minor_scan_into(
        &mut ranges,
        &mut extra,
        &mut chains,
    );
    crate::ffi::systhreads::collect_suspended_systhread_scan_into(
        dom_ctx,
        &mut ranges,
        &mut extra,
        &mut chains,
    );
    if is_worker_zero {
        #[cfg(not(target_family = "wasm"))]
        dom_ctx.hw_fibers.collect_all_continuations_minor_scan_into(
            &mut ranges,
            &mut extra,
            &mut chains,
        );
        if !env.dirty_shr.is_empty() {
            collect_dirty_direct_shr_young_slots_in_nurseries(
                env.nurseries,
                env.dirty_shr,
                &mut extra,
            );
        }
    }
    let mut raw_slots: Vec<*mut u64> =
        Vec::with_capacity(dom_ctx.remembered.len().saturating_add(32));
    // SAFETY: `local_roots` is a valid `CamlRootsBlock` chain on a paused/leader domain at STW.
    unsafe { collect_c_local_roots(dom_ctx.state.local_roots.as_mut_ptr(), &mut raw_slots)? };
    for &chain in chains.as_slice() {
        // SAFETY: `chain` was saved from a valid suspended fiber's `local_roots`.
        unsafe { collect_caml_roots_chain_slots(chain, &mut raw_slots) };
    }
    if is_worker_zero {
        env.global_roots.collect_minor_slots(&mut raw_slots);
    }
    dom_ctx.remembered.collect_slots(&mut raw_slots);
    raw_slots.extend_from_slice(extra.as_slice());
    raw_slots.push(&raw mut *dom_ctx.dls_state);
    raw_slots.push(&raw mut *dom_ctx.caught_exn_slot);
    raw_slots.push(&raw mut dom_ctx.state.dls_root);
    collect_scan_roots_hook_slots(
        CAML_SCANNING_ONLY_YOUNG_VALUES,
        &raw mut *dom_ctx.state,
        &mut raw_slots,
    );

    #[cfg(not(target_family = "wasm"))]
    let mut derived_fixups = Vec::new();
    #[cfg(target_family = "wasm")]
    let derived_fixups: Vec<DerivedPointerFixup> = Vec::new();
    #[cfg(target_family = "wasm")]
    let _ = (env.all_young_conservative, env.frametables, &mut ranges);
    #[cfg(not(target_family = "wasm"))]
    if env.frametables.has_llvm_stackmaps() {
        // SAFETY: `ranges` belong to paused/leader stacks at STW.
        unsafe {
            env.frametables.walk_native_stack_ranges(
                ranges.as_slice(),
                StackMapArch::current_host(),
                &mut raw_slots,
                &mut derived_fixups,
            );
        }
    } else if !env.frametables.is_exact_shadow_stack_mode() {
        let conservative = scan_native_stack_ranges(ranges.as_slice(), |w| {
            env.all_young_conservative.contains(&w)
        });
        raw_slots.extend(conservative);
    }
    if !derived_fixups.is_empty() {
        raw_slots.retain(|s| {
            let addr = s.expose_provenance();
            !derived_fixups
                .iter()
                .any(|f: &DerivedPointerFixup| f.derived_slot.expose_provenance() == addr)
        });
    }
    Ok(ParallelDomainMinorPlan {
        slots: raw_slots,
        derived_fixups,
    })
}

/// Runs parallel Cheney minor evacuation across all stopped `domains` inside an active STW handshake.
///
/// # Arguments
/// * `domains` - Mutable slice of all attached [`ThreadDomainContext`]s.
/// * `leader_dom` - [`DomainId`] initiating the minor GC.
/// * `caller_sp` - Native stack pointer of `leader_dom`.
/// * `global_roots` - Shared [`GlobalRootSet`].
/// * `frametables` - Shared [`FrametableRegistry`].
///
/// # Returns
/// Collected post-minor [`crate::ffi::memprof::PendingMinorMemprofAction`]s across all domains.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on corrupted root metadata or major-heap OOM.
fn run_parallel_stw_minor_on_domains(
    domains: &mut [&mut ThreadDomainContext],
    leader_dom: DomainId,
    caller_sp: usize,
    global_roots: &GlobalRootSet,
    frametables: &FrametableRegistry,
) -> OlangResult<Vec<crate::ffi::memprof::PendingMinorMemprofAction>> {
    let nurseries: Vec<YoungNurseryBounds> = domains
        .iter()
        .map(|d| YoungNurseryBounds::from_domain_state(&d.state))
        .collect();
    if !nurseries.iter().any(|b| b.floor_addr < b.end_addr) {
        for dom in domains.iter_mut() {
            dom.remembered.clear();
            dom.minor_stats.minor_collections = dom.minor_stats.minor_collections.saturating_add(1);
            dom.memprof_trigger.rearm_for_domain_state(&dom.state);
        }
        global_roots.clear_dirty_generational();
        return Ok(Vec::new());
    }
    let dirty_shr = with_global_inner_no_poll(|inner| {
        inner.invalidate_inline_method_caches();
        inner.major_heap.take_dirty_direct_shr_blocks()
    });
    let conservative_mode =
        !frametables.has_llvm_stackmaps() && !frametables.is_exact_shadow_stack_mode();
    #[cfg(not(target_family = "wasm"))]
    let all_young_conservative = {
        let mut set = BTreeSet::new();
        if conservative_mode {
            for dom in domains.iter() {
                set.extend(build_exact_young_block_set(dom));
            }
        }
        set
    };
    #[cfg(target_family = "wasm")]
    let all_young_conservative = {
        let _ = conservative_mode;
        BTreeSet::new()
    };

    let env = ParallelMinorScanEnv {
        nurseries: &nurseries,
        all_young_conservative: &all_young_conservative,
        dirty_shr: &dirty_shr,
        global_roots,
        frametables,
    };
    let mut plans = Vec::with_capacity(domains.len());
    let mut seen_slot_addrs = BTreeSet::new();
    for (idx, dom_ctx) in domains.iter_mut().enumerate() {
        let dom_id = dom_ctx.state.domain_id_typed();
        let sp = if dom_id == leader_dom {
            caller_sp
        } else {
            global_runtime()
                .stw
                .paused_safepoint_sp(dom_id)
                .unwrap_or_else(|| dom_ctx.last_safepoint_sp.load(Ordering::Acquire))
        };
        let mut plan = prepare_single_domain_parallel_minor_plan(dom_ctx, idx == 0, sp, &env)?;
        #[cfg(not(target_family = "wasm"))]
        if idx == 0 && conservative_mode {
            with_global_inner_no_poll(|inner| {
                collect_major_to_young_atomic_slots(
                    &inner.major_heap,
                    &all_young_conservative,
                    &mut plan.slots,
                );
            });
        }
        plan.slots
            .retain(|ptr| seen_slot_addrs.insert(ptr.expose_provenance()));
        plans.push(plan);
    }

    execute_parallel_minor_workers(domains, &nurseries, plans)?;
    let mut memprof_actions = Vec::new();
    for dom in domains.iter_mut() {
        let did = dom.state.domain_id_typed().0;
        memprof_actions.extend(crate::ffi::memprof::collect_post_minor_memprof_actions(did));
        dom.remembered.clear();
        dom.minor_stats.minor_allocated_words = dom.minor_stats.effective_minor_words(&dom.state);
        dom.minor_stats.accounted_arena_words = 0;
        dom.state.young_ptr = dom.state.young_end;
        dom.minor_stats.minor_collections = dom.minor_stats.minor_collections.saturating_add(1);
        dom.memprof_trigger.rearm_for_domain_state(&dom.state);
    }
    global_roots.clear_dirty_generational();
    Ok(memprof_actions)
}

/// Spawns parallel scoped OS worker threads evacuating each domain's disjoint `ParallelDomainMinorPlan`
/// into its own [`DomainMajorSlabCache`] and applies `.llvm_stackmaps` derived-pointer fixups.
///
/// # Arguments
/// * `domains` - Mutable slice of paused [`ThreadDomainContext`]s.
/// * `nurseries` - Slice of all active [`YoungNurseryBounds`].
/// * `plans` - Disjoint per-domain [`ParallelDomainMinorPlan`]s matching `domains`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if any parallel worker encounters a promotion fault.
fn execute_parallel_minor_workers(
    domains: &mut [&mut ThreadDomainContext],
    nurseries: &[YoungNurseryBounds],
    plans: Vec<ParallelDomainMinorPlan>,
) -> OlangResult<()> {
    let mut fixup_lists: Vec<Vec<DerivedPointerFixup>> = Vec::with_capacity(plans.len());
    let mut slot_batches: Vec<SendSlotVec> = Vec::with_capacity(plans.len());
    for plan in plans {
        fixup_lists.push(plan.derived_fixups);
        slot_batches.push(SendSlotVec(plan.slots));
    }
    #[cfg(target_family = "wasm")]
    {
        for (dom, batch) in domains.iter_mut().zip(slot_batches) {
            let mut sink = ConcurrentSlabPromotionSink::new(Arc::clone(&dom.mark_stack));
            // SAFETY: Single-threaded Wasm STW evacuation over disjoint `batch.0` root slots.
            unsafe {
                evacuate_minor_roots_parallel_worker(
                    nurseries,
                    &mut dom.state.major_slab_cache,
                    &mut sink,
                    &batch.0,
                    &mut dom.minor_stats,
                )?;
            }
        }
    }
    #[cfg(not(target_family = "wasm"))]
    {
        let mut worker_results: Vec<OlangResult<()>> = (0..domains.len()).map(|_| Ok(())).collect();
        std::thread::scope(|scope| {
            for ((dom, batch), out_slot) in domains
                .iter_mut()
                .zip(slot_batches)
                .zip(worker_results.iter_mut())
            {
                let _ = scope.spawn(move || {
                    let send_batch = batch;
                    let mut sink = ConcurrentSlabPromotionSink::new(Arc::clone(&dom.mark_stack));
                    // SAFETY: All mutator domains are stopped at STW; `send_batch.0` is disjoint across
                    // workers and `evacuate_minor_roots_parallel_worker` synchronizes shared young blocks
                    // via 3-state `AtomicU64` forwarding-header CAS.
                    *out_slot = unsafe {
                        evacuate_minor_roots_parallel_worker(
                            nurseries,
                            &mut dom.state.major_slab_cache,
                            &mut sink,
                            &send_batch.0,
                            &mut dom.minor_stats,
                        )
                    };
                });
            }
        });
        for r in worker_results {
            r?;
        }
    }
    for fixups in &fixup_lists {
        if !fixups.is_empty() {
            // SAFETY: All base roots have finished promotion; updating derived interior stack slots.
            unsafe { apply_post_promotion_fixups(fixups) };
        }
    }
    Ok(())
}

/// Runs OCaml 5-style coordinated minor GC: single-domain fast path when `active_thread_domain_count() <= 1`,
/// or a coordinated parallel STW handshake evacuating all domains' nurseries and `DomainRefTable`s in parallel.
/// Executes the single-domain or STW-coordinated minor promotion step and dispatches any queued
/// `Gc.Memprof` tracker actions.
///
/// # Arguments
/// * `caller_sp` - Approximate native stack pointer of the mutator triggering minor GC.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if STW coordination or minor-to-major promotion fails.
fn run_minor_gc_coordinated_inner(caller_sp: usize) -> OlangResult<()> {
    let actions = if crate::ffi::active_thread_domain_count() <= 1 {
        with_thread_domain(|tctx| promote_domain_minor_auto(tctx, caller_sp))?
    } else {
        let leader_dom = with_thread_domain(|tctx| {
            tctx.last_safepoint_sp.store(caller_sp, Ordering::Release);
            tctx.state.domain_id_typed()
        });
        let stw_out = global_runtime().stw.run_stw_handshake(leader_dom, |live| {
            with_live_stw_thread_domains(live, |domains| {
                with_gc_roots_and_frametables(|global_roots, frametables| {
                    run_parallel_stw_minor_on_domains(
                        domains,
                        leader_dom,
                        caller_sp,
                        global_roots,
                        frametables,
                    )
                })
            })
        });
        stw_out.and_then(core::convert::identity)?
    };
    if !actions.is_empty() {
        crate::ffi::memprof::run_post_minor_memprof_actions(actions);
    }
    Ok(())
}

/// Coordinates a minor GC across active domains (fast direct promotion when `active_domains <= 1`,
/// or full STW barrier draining every active domain's nursery and [`crate::gc_minor::DomainRefTable`] in parallel).
///
/// # Arguments
/// * `caller_sp` - Approximate native stack pointer of the mutator triggering minor GC.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if STW coordination or minor-to-major promotion fails.
pub(in crate::ffi) fn run_minor_gc_coordinated(caller_sp: usize) -> OlangResult<()> {
    let ev_active = crate::runtime_events::is_runtime_events_active_fast();
    let (cur_dom, before_alloc, before_prom) = if ev_active {
        with_thread_domain(|tctx| {
            (
                tctx.state.domain_id_typed().0,
                tctx.minor_stats.effective_minor_words(&tctx.state),
                tctx.minor_stats.promoted_words,
            )
        })
    } else {
        (0, 0, 0)
    };
    if ev_active {
        crate::ffi::emit_live_runtime_phase_if_active(
            cur_dom,
            crate::runtime_events::PhaseEdge::Begin,
            crate::runtime_events::RuntimePhase::Minor,
        );
    }
    let res = run_minor_gc_coordinated_inner(caller_sp);
    if ev_active {
        let (after_alloc, after_prom) = with_thread_domain(|tctx| {
            (
                tctx.minor_stats.effective_minor_words(&tctx.state),
                tctx.minor_stats.promoted_words,
            )
        });
        crate::ffi::emit_live_runtime_counter_if_active(
            cur_dom,
            crate::runtime_events::RuntimeCounter::MinorAllocatedWords,
            after_alloc.saturating_sub(before_alloc),
        );
        crate::ffi::emit_live_runtime_counter_if_active(
            cur_dom,
            crate::runtime_events::RuntimeCounter::MinorPromotedWords,
            after_prom.saturating_sub(before_prom),
        );
        crate::ffi::emit_live_runtime_phase_if_active(
            cur_dom,
            crate::runtime_events::PhaseEdge::End,
            crate::runtime_events::RuntimePhase::Minor,
        );
    }
    res
}

/// Promotes all live young blocks on `tctx` (scanning `%gc_frame` native stack slots, suspended
/// fibers, `dls_state`, `local_roots`, `globals`, and `MajorHeap` fields) into `inner.major_heap`.
///
/// # Arguments
/// * `tctx` - Promoting domain's [`ThreadDomainContext`].
/// * `global_roots` - Shared read view of [`GlobalRootSet`].
/// * `frametables` - Shared read view of [`FrametableRegistry`].
/// * `inner` - Locked [`GlobalFfiInner`] state owning `MajorHeap`.
/// * `caller_sp` - Approximate native stack pointer of the mutator triggering minor GC.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if minor-to-major promotion fails.
#[cfg(not(target_family = "wasm"))]
pub(in crate::ffi) fn promote_domain_minor_with_sp(
    tctx: &mut ThreadDomainContext,
    global_roots: &GlobalRootSet,
    frametables: &FrametableRegistry,
    inner: &mut GlobalFfiInner,
    caller_sp: usize,
) -> OlangResult<()> {
    inner.invalidate_inline_method_caches();
    let young_set = build_exact_young_block_set(tctx);
    let (mut ranges, mut extra_slots, mut saved_chains) =
        tctx.hw_fibers.active_and_parent_gc_scan_data(caller_sp);
    let (cont_ranges, cont_slots, cont_chains) = tctx.hw_fibers.all_continuations_minor_scan_data();
    ranges.extend(cont_ranges);
    extra_slots.extend(cont_slots);
    saved_chains.extend(cont_chains);
    crate::ffi::systhreads::collect_suspended_systhread_vec_into(
        tctx,
        &mut ranges,
        &mut extra_slots,
        &mut saved_chains,
    );

    extra_slots.push(&raw mut *tctx.dls_state);
    extra_slots.push(&raw mut *tctx.caught_exn_slot);
    collect_scan_roots_hook_slots(
        CAML_SCANNING_ONLY_YOUNG_VALUES,
        &raw mut *tctx.state,
        &mut extra_slots,
    );
    for chain in saved_chains {
        // SAFETY: `chain` was saved from a valid fiber's `CamlDomainState::local_roots`.
        unsafe { collect_caml_roots_chain_slots(chain, &mut extra_slots) };
    }
    let stack_slots = scan_native_stack_ranges(&ranges, |w| young_set.contains(&w));
    extra_slots.extend(stack_slots);
    collect_major_to_young_atomic_slots(&inner.major_heap, &young_set, &mut extra_slots);

    let mut bundle = MinorRootBundle {
        frametables,
        fiber_stacks: &[],
        globals: global_roots,
        remembered_set: &mut tctx.remembered,
        extra_root_slots: &extra_slots,
    };
    // SAFETY: All root slots in `bundle` and stack intervals in `ranges` address valid live 64-bit value locations.
    unsafe {
        collect_minor_with_stackmaps(
            &mut tctx.state,
            &mut inner.major_heap,
            &mut bundle,
            &ranges,
            StackMapArch::current_host(),
            &mut tctx.minor_stats,
        )
    }
}

/// Discovers all `Cont_tag` continuation IDs transitively reachable from `seed_slots` across `domains`.
///
/// Appends each newly reached continuation's suspended fiber stack and handler slots to `seed_slots`
/// until fixed-point convergence.
///
/// # Arguments
/// * `domains` - Slice of all attached [`ThreadDomainContext`]s.
/// * `major_heap` - Shared [`MajorHeap`].
/// * `frametables` - [`FrametableRegistry`] indexing `.llvm_stackmaps` return PCs.
/// * `seed_slots` - Root slot worklist extended with reachable continuation roots.
///
/// # Returns
/// Set of transitively reachable continuation IDs across all domains.
#[cfg(target_family = "wasm")]
pub(super) fn expand_reachable_continuations_all_domains<
    D: AsRef<ThreadDomainContext> + AsMut<ThreadDomainContext>,
>(
    domains: &mut [D],
    major_heap: &MajorHeap<HostMemoryPort>,
    frametables: &FrametableRegistry,
    seed_slots: &mut Vec<*mut u64>,
) -> BTreeSet<i64> {
    expand_reachable_continuations_with(major_heap, frametables, seed_slots, |cid| {
        domains
            .iter_mut()
            .find_map(|dom| dom.as_mut().hw_fibers.continuation_gc_scan_data(cid))
    })
}

/// Expands all `Cont_tag` continuations transitively reachable from `seed_slots` across `domains`.
///
/// # Arguments
/// * `domains` - Slice of active [`ThreadDomainContext`] handles participating in the STW pause.
/// * `major_heap` - Shared [`MajorHeap`].
/// * `frametables` - [`FrametableRegistry`] indexing `.llvm_stackmaps` return PCs.
/// * `seed_slots` - Root slot worklist extended with reachable continuation roots.
///
/// # Returns
/// Set of transitively reachable continuation IDs across all domains.
#[cfg(not(target_family = "wasm"))]
pub(super) fn expand_reachable_continuations_all_domains<D: AsRef<ThreadDomainContext>>(
    domains: &[D],
    major_heap: &MajorHeap<HostMemoryPort>,
    frametables: &FrametableRegistry,
    seed_slots: &mut Vec<*mut u64>,
) -> BTreeSet<i64> {
    expand_reachable_continuations_with(major_heap, frametables, seed_slots, |cid| {
        domains
            .first()
            .and_then(|dom| dom.as_ref().hw_fibers.continuation_gc_scan_data(cid))
    })
}

/// Fixed-point graph expander collecting reachable `Cont_tag` continuations using `lookup_cont`.
///
/// # Arguments
/// * `major_heap` - Shared [`MajorHeap`].
/// * `frametables` - [`FrametableRegistry`] indexing `.llvm_stackmaps` return PCs.
/// * `seed_slots` - Root slot worklist extended with reachable continuation roots.
/// * `lookup_cont` - Closure resolving a continuation ID into its [`crate::ffi::fiber_engine::ContinuationGcScan`].
///
/// # Returns
/// Set of transitively reachable continuation IDs.
fn expand_reachable_continuations_with<
    F: FnMut(i64) -> Option<crate::ffi::fiber_engine::ContinuationGcScan>,
>(
    major_heap: &MajorHeap<HostMemoryPort>,
    frametables: &FrametableRegistry,
    seed_slots: &mut Vec<*mut u64>,
    mut lookup_cont: F,
) -> BTreeSet<i64> {
    let mut visited_blocks = BTreeSet::new();
    let mut reached_conts = BTreeSet::new();
    let mut cursor = 0_usize;
    let mut worklist = Vec::new();
    let arch = StackMapArch::current_host();

    loop {
        while let Some(&s_ptr) = seed_slots.get(cursor) {
            cursor = cursor.saturating_add(1);
            // SAFETY: `s_ptr` is a validated non-null root slot.
            let w = unsafe { s_ptr.read() };
            if major_heap.has_block_raw(w) && visited_blocks.insert(w) {
                worklist.push(w);
            }
        }
        let Some(blk_raw) = worklist.pop() else {
            break;
        };
        let base =
            core::ptr::with_exposed_provenance_mut::<u64>(usize::try_from(blk_raw).unwrap_or(0));
        // SAFETY: `blk_raw` is a live 8-byte-aligned block in `major_heap` with header at `base[-1]`.
        let hdr = DecodedHeader::from_raw(unsafe { base.sub(1).read() });
        if hdr.tag.to_byte() == CONT_TAG_BYTE {
            // SAFETY: Every `MajorHeap` block has `wosize_words >= 1`; `Cont_tag` slot 0 holds `cont_id`.
            let cid = RuntimeValue::from_raw(unsafe { base.read() })
                .to_int63()
                .map_or(-1, OcamlInt63::raw);
            if let Some((ranges, h_slots, l_chains)) = lookup_cont(cid) {
                let _ = reached_conts.insert(cid);
                seed_slots.extend(h_slots);
                for l_chain in l_chains {
                    // SAFETY: Every `l_chain` in `l_chains` is a non-null saved `CAMLparam` chain.
                    unsafe { collect_caml_roots_chain_slots(l_chain, seed_slots) };
                }
                #[cfg(target_family = "wasm")]
                let _ = (ranges, frametables, arch);
                #[cfg(not(target_family = "wasm"))]
                if !ranges.is_empty() {
                    if frametables.has_llvm_stackmaps() {
                        let mut unused_derived = Vec::new();
                        // SAFETY: `ranges` holds the pinned stack segments of unconsumed continuation `cid`.
                        unsafe {
                            frametables.walk_native_stack_ranges(
                                &ranges,
                                arch,
                                seed_slots,
                                &mut unused_derived,
                            );
                        }
                    } else if !frametables.is_exact_shadow_stack_mode() {
                        let s = scan_native_stack_ranges(&ranges, |w| major_heap.has_block_raw(w));
                        seed_slots.extend(s);
                    }
                }
            }
        }
        enqueue_block_children(base, hdr, major_heap, &mut visited_blocks, &mut worklist);
    }
    reached_conts
}

/// Pushes scannable child pointers of `base` onto `worklist` during continuation reachability BFS.
///
/// # Arguments
/// * `base` - Field-0 pointer of the inspected `MajorHeap` block.
/// * `hdr` - Decoded header of the block at `base`.
/// * `major_heap` - Shared [`MajorHeap`] membership oracle.
/// * `visited` - Visited block address set.
/// * `worklist` - Pending block address BFS queue.
fn enqueue_block_children(
    base: *const u64,
    hdr: DecodedHeader,
    major_heap: &MajorHeap<HostMemoryPort>,
    visited: &mut BTreeSet<u64>,
    worklist: &mut Vec<u64>,
) {
    if !hdr.is_scannable() {
        return;
    }
    let n = usize::try_from(hdr.wosize_words).unwrap_or(0);
    // SAFETY: `base` points to `n` payload words of live `MajorHeap` block.
    let infix_limit = unsafe { hdr.closure_infix_scan_limit(base) };
    let mut i = usize::from(hdr.tag == BlockTag::Closure);
    while i < n {
        // SAFETY: `i < wosize_words` on live `MajorHeap` block at `base`.
        let child = unsafe { base.add(i).read() };
        if DecodedHeader::is_embedded_infix_header_at(child, i, n, infix_limit) {
            i = i.saturating_add(2);
            continue;
        }
        if major_heap.has_block_raw(child) && visited.insert(child) {
            worklist.push(child);
        }
        i = i.saturating_add(1);
    }
}
