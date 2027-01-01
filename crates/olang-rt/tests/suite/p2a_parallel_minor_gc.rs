// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Phase 2A parallel STW minor GC, promotion OOM rollback, and lock-free `Lazy` typestate coverage.
//!
//! SPEC: specs/07-domains-atomics-and-memory-model.md, specs/08-runtime-representation-and-ffi.md

use olang_error::{OlangError, OlangResult};
use olang_rt::domain::{CamlDomainState, DomainId};
use olang_rt::ffi::backtrace::walk_fp_chain_within_ranges;
use olang_rt::ffi::program_entry::olang_rt_stdlib_prim;
use olang_rt::ffi::runtime_ops::olang_rt_perform;
use olang_rt::ffi::{
    CamlValue, caml_alloc_shr, caml_alloc_small, caml_copy_string, from_c_val,
    write_block_words_unchecked,
};
use olang_rt::gc_major::{
    DomainMarkStack, DomainSweepCursor, Idle, LazyEvalOutcome, MajorGcCycle, MajorHeap,
    claim_lazy_inline_atomic, decode_forcing_domain_raw, encode_forcing_domain_raw,
};
use olang_rt::gc_minor::{
    DomainRefTable, FrametableRegistry, GlobalRootSet, MinorGcStats, MinorPromotionSink,
    MinorRootBundle, RememberedSet, YoungNurseryBounds, collect_minor_with_sink,
    evacuate_minor_roots_parallel_worker, evacuate_value_in_nurseries, try_alloc_young,
};
use olang_rt::gc_slab::{DomainMajorSlabCache, PoolSizeClass, SlabMarkBitmap, SlabSlotState};
use olang_rt::ports::OsMemoryPort;
use olang_rt::ports::SimulatedMemoryPort;
use olang_rt::value::{DecodedHeader, FORCING_TAG_BYTE, RuntimeValue};
use olang_types::ocaml_abi::{BlockTag, GcColor, GcHeaderWord, Wosize};
use std::ffi::{CString, c_void};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};
use std::time::Duration;

/// Counter incremented by custom-block finalizers during compaction tests.
pub(super) static COMPACT_CUSTOM_FIN_HITS: AtomicUsize = AtomicUsize::new(0);

/// Counter tracking `Memprof` callback deliveries across Phase 2A tests.
pub(super) static PHASE2A_MEMPROF_HITS: AtomicUsize = AtomicUsize::new(0);

/// Flag toggling re-entrant `caml_alloc_small` and `caml_gc_major_slice` inside `phase2a_memprof_cb`.
pub(super) static REENTRANT_MEMPROF_PROBE: AtomicBool = AtomicBool::new(false);

/// Flag instructing `phase2a_memprof_cb` to return `None` (`Val_int 0`) instead of `Some 7`.
pub(super) static MEMPROF_RETURN_NONE: AtomicBool = AtomicBool::new(false);

/// Shared raw lazy block word forced concurrently across two domains to trigger `RacyLazy`.
pub(super) static RACY_LAZY_TARGET: AtomicI64 = AtomicI64::new(1);

/// Gate keeping Domain A inside its lazy thunk until Domain B observes `Forcing_tag`.
pub(super) static RACY_LAZY_RELEASE: AtomicBool = AtomicBool::new(false);

/// Flag set by Domain A upon entering `racy_lazy_slow_thunk`.
pub(super) static RACY_LAZY_ENTERED: AtomicBool = AtomicBool::new(false);

/// Flag set when `caml_gc_stat` runs inside an active child effect fiber.
pub(super) static FIBER_STAT_RAN: AtomicBool = AtomicBool::new(false);

/// Non-panicking assertion helper returning [`OlangError::RuntimeFault`] on failure.
///
/// # Arguments
/// * `cond` - Expected `true` condition.
/// * `msg` - Diagnostic message on failure.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] when `!cond`.
pub(super) fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::RuntimeFault {
            subsystem: "phase2a_gc_test",
            reason: msg.to_owned(),
        })
    }
}

/// Encodes `n` as a tagged 63-bit OCaml integer (`Val_int(n)`).
///
/// # Arguments
/// * `n` - Signed integer value.
///
/// # Returns
/// Tagged OCaml integer word.
pub(super) const fn tag_int(n: i64) -> i64 {
    RuntimeValue::from_i64_wrapping(n).raw().cast_signed()
}

/// Allocates an OCaml `String_tag` value from `text`.
///
/// # Arguments
/// * `text` - UTF-8 string slice.
///
/// # Returns
/// Raw `i64` `String_tag` value.
pub(super) fn mk_str(text: &str) -> i64 {
    let cs = CString::new(text).unwrap_or_default();
    // SAFETY: `cs` is a valid NUL-terminated C string.
    unsafe { caml_copy_string(cs.as_ptr()) }
}

/// Dispatches a runtime primitive `prim` through `olang_rt_stdlib_prim`.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// Raw `i64` primitive return value.
pub(super) fn call_prim(prim: &str, params: &[i64]) -> i64 {
    olang_rt::ffi::program_entry::olang_rt_enable_all_subsystems();
    let name = mk_str(prim);
    let len = i64::try_from(params.len()).unwrap_or(0);
    let ptr_args = if params.is_empty() {
        ptr::null()
    } else {
        params.as_ptr()
    };
    // SAFETY: `name` is a live `String_tag` block and `params` has `len` elements.
    unsafe { olang_rt_stdlib_prim(name, len, ptr_args) }
}

/// Converts a unary C closure function pointer to `u64` without `as` casts.
///
/// # Arguments
/// * `func` - Unary closure function pointer.
///
/// # Returns
/// 64-bit code pointer word.
pub(super) fn fn_u64_1(func: extern "C" fn(*mut CamlDomainState, i64) -> i64) -> u64 {
    // SAFETY: Thin `extern "C" fn` pointer has pointer-width representation.
    let raw = unsafe { ptr::from_ref(&func).cast::<usize>().read() };
    u64::try_from(raw).unwrap_or(0)
}

/// Converts a binary effect-handler C closure function pointer to `u64`.
///
/// # Arguments
/// * `func` - Binary closure function pointer.
///
/// # Returns
/// 64-bit code pointer word.
pub(super) fn fn_u64_2(func: extern "C" fn(*mut CamlDomainState, i64, i64) -> i64) -> u64 {
    // SAFETY: Thin `extern "C" fn` pointer has pointer-width representation.
    let raw = unsafe { ptr::from_ref(&func).cast::<usize>().read() };
    u64::try_from(raw).unwrap_or(0)
}

/// Allocates an `arity`-argument 2-word `Closure_tag` block in `MajorHeap`.
///
/// # Arguments
/// * `code_u64` - Function entry address.
/// * `arity` - Positive arity (`1..=8`).
///
/// # Returns
/// Raw `i64` closure word.
pub(super) fn mk_closure(code_u64: u64, arity: u64) -> i64 {
    // SAFETY: Allocating 2-word `Closure_tag` block in `MajorHeap`.
    let blk = from_c_val(unsafe { caml_alloc_shr(2, u32::from(BlockTag::Closure.to_byte())) });
    let info = (arity << 1) | 1;
    // SAFETY: `blk` has 2 payload slots.
    unsafe { write_block_words_unchecked(blk, &[code_u64, info]) };
    blk.raw().cast_signed()
}

/// Custom finalizer hook bumping [`COMPACT_CUSTOM_FIN_HITS`].
///
/// # Arguments
/// * `_val` - Finalized custom block `value`.
///
/// # Safety
/// Any raw pointer parameters must satisfy the runtime C-ABI callback contract when non-null.
pub(super) unsafe extern "C" fn compact_custom_fin(_val: CamlValue) {
    let _ = COMPACT_CUSTOM_FIN_HITS.fetch_add(1, Ordering::Relaxed);
}

/// `Memprof` callback returning `Some (Val_int 7)` and optionally probing re-entrancy guards.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `_arg` - Allocation record or user payload.
///
/// # Returns
/// `Some 7` (`1`-word tag-0 block).
pub(super) extern "C" fn phase2a_memprof_cb(_ds: *mut CamlDomainState, _arg: i64) -> i64 {
    let _ = PHASE2A_MEMPROF_HITS.fetch_add(1, Ordering::Relaxed);
    if REENTRANT_MEMPROF_PROBE.swap(false, Ordering::Relaxed) {
        // SAFETY: Exercising `IN_MEMPROF_CALLBACK` early returns on allocation & safepoint drain.
        unsafe {
            let _ = caml_alloc_small(1, 0);
        }
        let _ = call_prim("caml_gc_major_slice", &[tag_int(1)]);
    }
    if MEMPROF_RETURN_NONE.load(Ordering::Relaxed) {
        return tag_int(0);
    }
    // SAFETY: Allocating 1-word `Some(7)` block.
    let some = from_c_val(unsafe { caml_alloc_shr(1, 0) });
    // SAFETY: Initializing field 0 of `some`.
    unsafe { write_block_words_unchecked(some, &[tag_int(7).cast_unsigned()]) };
    some.raw().cast_signed()
}

/// Child domain entry thunk allocating young & major blocks under inherited `Gc.Memprof`.
///
/// # Arguments
/// * `_ds` - Child domain state pointer.
/// * `_unit` - `Val_unit`.
///
/// # Returns
/// `Val_unit`.
pub(super) extern "C" fn inherited_memprof_child_entry(
    _ds: *mut CamlDomainState,
    _unit: i64,
) -> i64 {
    // SAFETY: Allocating young and major blocks on child domain without stopping Memprof before exit.
    unsafe {
        let _ = caml_alloc_small(4, 0);
        let _ = caml_alloc_shr(4, 0);
    }
    tag_int(0)
}

/// Slow lazy thunk holding `Forcing_tag` on Domain A until [`RACY_LAZY_RELEASE`] becomes `true`.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `_unit` - `Val_unit`.
///
/// # Returns
/// Tagged `42`.
pub(super) extern "C" fn racy_lazy_slow_thunk(_ds: *mut CamlDomainState, _unit: i64) -> i64 {
    RACY_LAZY_ENTERED.store(true, Ordering::SeqCst);
    while !RACY_LAZY_RELEASE.load(Ordering::SeqCst) {
        std::thread::yield_now();
    }
    tag_int(42)
}

/// Child effect-fiber body calling `caml_gc_stat` while a parent handler fiber is suspended, then performing an effect.
///
/// # Arguments
/// * `ds` - Executing domain state pointer.
/// * `_arg` - Resume argument.
///
/// # Returns
/// Tagged `99`.
pub(super) extern "C" fn fiber_body_calling_gc_stat(ds: *mut CamlDomainState, _arg: i64) -> i64 {
    let _ = call_prim("caml_gc_stat", &[]);
    FIBER_STAT_RAN.store(true, Ordering::SeqCst);
    // SAFETY: Performing an effect to yield back to the parent handler with a started continuation.
    let _ = unsafe { olang_rt_perform(ds.cast::<c_void>(), tag_int(55)) };
    tag_int(99)
}

/// Value-return handler closure for `olang_rt_alloc_stack`.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `v` - Returned value.
///
/// # Returns
/// `v`.
pub(super) const extern "C" fn fiber_hv_passthrough(_ds: *mut CamlDomainState, v: i64) -> i64 {
    v
}

/// Effect handler closure returning the suspended continuation `k` directly to the parent fiber.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `_eff` - Performed effect word.
/// * `k` - Continuation block word.
///
/// # Returns
/// `k` so the parent fiber holds an unconsumed started continuation for `Gc.stat` inspection.
pub(super) const extern "C" fn fiber_heff_return_cont(
    _ds: *mut CamlDomainState,
    _eff: i64,
    k: i64,
) -> i64 {
    k
}

/// Builds a 5-field `Gc.Memprof.tracker` record bound to [`phase2a_memprof_cb`].
///
/// # Returns
/// Raw `i64` tracker block word.
pub(super) fn build_active_tracker() -> i64 {
    let cb = mk_closure(fn_u64_1(phase2a_memprof_cb), 1).cast_unsigned();
    // SAFETY: Allocating 5-word `Structured(0)` tracker record in `MajorHeap`.
    let trk = from_c_val(unsafe { caml_alloc_shr(5, 0) });
    // SAFETY: Writing all 5 callback slots.
    unsafe { write_block_words_unchecked(trk, &[cb, cb, cb, cb, cb]) };
    trk.raw().cast_signed()
}

/// Mock [`MinorPromotionSink`] injecting OOM failure or barrier synchronization during parallel promotion tests.
pub(super) struct FaultAndBarrierPromotionSink {
    /// Backing `MajorHeap` allocating real promoted blocks when `!fail_next`.
    pub(super) heap: MajorHeap<SimulatedMemoryPort>,
    /// When `true`, the next `alloc_promoted_block` call returns an `OlangError::RuntimeFault`.
    pub(super) fail_next: bool,
    /// Optional countdown failing when it reaches `0` (covering transitive Cheney child promotion OOM).
    pub(super) fail_after: Option<usize>,
    /// Optional barrier synchronizing 2 worker threads inside `alloc_promoted_block`.
    pub(super) barrier: Option<Arc<Barrier>>,
}

impl MinorPromotionSink for FaultAndBarrierPromotionSink {
    fn alloc_promoted_block(
        &mut self,
        cache: &mut DomainMajorSlabCache,
        wosize: Wosize,
        tag: BlockTag,
    ) -> OlangResult<RuntimeValue> {
        if let Some(rem) = self.fail_after {
            if rem == 0 {
                self.fail_after = None;
                return Err(OlangError::RuntimeFault {
                    subsystem: "mock_sink",
                    reason: String::from("injected delayed promotion OOM"),
                });
            }
            self.fail_after = Some(rem.saturating_sub(1));
        }
        if self.fail_next {
            self.fail_next = false;
            return Err(OlangError::RuntimeFault {
                subsystem: "mock_sink",
                reason: String::from("injected promotion OOM"),
            });
        }
        if let Some(b) = &self.barrier {
            let _ = b.wait();
        }
        self.heap
            .alloc_shr_with_domain_cache(cache, wosize, tag, RuntimeValue::UNIT.raw())
    }

    unsafe fn shade_if_marking(&mut self, child: RuntimeValue) -> OlangResult<()> {
        // SAFETY: Forwarding to `self.heap`.
        unsafe { self.heap.shade_if_marking(child) }
    }
}

/// Exercises `backtrace::walk_fp_chain_within_ranges` (`next_fp >= seg_hi`), `SlabMarkBitmap` OOB &
/// 2-thread CAS contention, `GlobalRootSet`, `DomainRefTable`, `YoungNurseryBounds`, and parallel worker CAS/faults.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn cover_backtrace_slab_and_parallel_minor_unit_edges() -> OlangResult<()> {
    // 1. `backtrace.rs:156` (`next_fp >= seg_hi` while `next_fp > cur_fp`):
    let frame: [usize; 2] = [0, 0x1234];
    let fp_addr = (&raw const frame).addr();
    let seg_hi = fp_addr.saturating_add(16);
    let frame_hi: [usize; 2] = [seg_hi, 0x5678];
    let fp2 = (&raw const frame_hi).addr();
    let pcs = walk_fp_chain_within_ranges(fp2, &[(fp2, fp2.saturating_add(16))], 4);
    check(pcs == vec![0x5678], "walk_fp_chain next_fp >= seg_hi")?;
    let _ = frame;

    // 2. `SlabMarkBitmap`: OOB `set_atomic`/`shade_white_to_gray_atomic` + all 4 states + 2-thread CAS contention:
    let bm = SlabMarkBitmap::zeroed();
    bm.set_atomic(2048, SlabSlotState::Black);
    check(
        !bm.shade_white_to_gray_atomic(2048),
        "OOB shade_white_to_gray_atomic",
    )?;
    for st in [
        SlabSlotState::White,
        SlabSlotState::Gray,
        SlabSlotState::Black,
        SlabSlotState::Free,
    ] {
        bm.set_atomic(5, st);
        check(bm.get(5) == st, "set_atomic state roundtrip")?;
    }
    let spin_epoch = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let bm_ref = &bm;
        let ep_ref = &spin_epoch;
        let h = scope.spawn(move || {
            for round in 1..=256_usize {
                let go = round.saturating_mul(2).saturating_sub(1);
                while ep_ref.load(Ordering::Acquire) < go {
                    core::hint::spin_loop();
                }
                for s in (1..512_u16).step_by(2) {
                    let _ = bm_ref.shade_white_to_gray_atomic(s);
                }
                ep_ref.store(round.saturating_mul(2), Ordering::Release);
            }
        });
        for round in 1..=256_usize {
            for s in 0..512_u16 {
                bm.set_atomic(s, SlabSlotState::White);
            }
            spin_epoch.store(round.saturating_mul(2).saturating_sub(1), Ordering::Release);
            for s in (0..512_u16).step_by(2) {
                let _ = bm.shade_white_to_gray_atomic(s);
            }
            while spin_epoch.load(Ordering::Acquire) < round.saturating_mul(2) {
                core::hint::spin_loop();
            }
        }
        let _ = h.join();
    });

    // 3. `GlobalRootSet`, `DomainRefTable::default`/`capacity`, and `YoungNurseryBounds::contains_value`:
    let mut groots = GlobalRootSet::new();
    let mut unregistered_slot = 1_u64;
    let mut gen_slot = 1_u64;
    groots.mark_generational_dirty(&raw mut unregistered_slot);
    check(
        groots.dirty_generational_count() == 0,
        "unregistered not dirtied",
    )?;
    groots.register_generational_clean(&raw mut gen_slot)?;
    groots.mark_generational_dirty(&raw mut gen_slot);
    let mut maj_slots = Vec::new();
    groots.collect_slots(&mut maj_slots);
    check(
        groots.dirty_generational_count() == 1 && maj_slots.len() == 1,
        "generational collect_slots and dirty count",
    )?;
    let dref = DomainRefTable::default();
    check(
        dref.is_empty() && dref.capacity() >= 1024,
        "DomainRefTable default capacity",
    )?;
    let bounds = YoungNurseryBounds {
        floor_addr: 0x2000,
        end_addr: 0x3000,
    };
    check(
        !bounds.contains_value(RuntimeValue::TRUE)
            && !bounds.contains_value(RuntimeValue::from_raw(0x1000))
            && bounds.contains_value(RuntimeValue::from_raw(0x2008))
            && !bounds.contains_value(RuntimeValue::from_raw(0x3000)),
        "YoungNurseryBounds::contains_value boundaries",
    )?;

    cover_parallel_minor_worker_cas_and_oom_rollback()
}

/// Covers `atomic_claim_or_follow_young_block` OOM rollback, `GcColor::One` spin-wait -> `GcColor::Three`
/// follow, and 2-thread `compare_exchange` contention.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn cover_parallel_minor_worker_cas_and_oom_rollback() -> OlangResult<()> {
    let mut young_words = [
        GcHeaderWord::encode(Wosize::new(1)?, GcColor::Zero, BlockTag::String).raw(),
        0xABCD_u64,
    ];
    let f0_ptr = (&raw mut young_words).cast::<u64>();
    // SAFETY: `f0_ptr.add(1)` points to field 0 of `young_words`.
    let y_rv = unsafe { RuntimeValue::from_block_ptr(f0_ptr.add(1))? };
    let base_addr = f0_ptr.expose_provenance();
    let nurseries = [YoungNurseryBounds {
        floor_addr: base_addr,
        end_addr: base_addr.saturating_add(64),
    }];
    let mut cache = DomainMajorSlabCache::new();
    let mut stats = MinorGcStats::default();
    let mut sink = FaultAndBarrierPromotionSink {
        heap: MajorHeap::new(SimulatedMemoryPort::new()),
        fail_next: true,
        fail_after: None,
        barrier: None,
    };
    let mut root = y_rv.raw();
    // SAFETY: Testing OOM rollback restores `GcColor::Zero` on `young_words[0]`.
    let oom_res = unsafe {
        evacuate_minor_roots_parallel_worker(
            &nurseries,
            &mut cache,
            &mut sink,
            &[&raw mut root],
            &mut stats,
        )
    };
    let hdr0 = young_words.first().copied().unwrap_or(0);
    check(
        oom_res.is_err() && DecodedHeader::from_raw(hdr0).color == GcColor::Zero,
        "OOM rollback restored GcColor::Zero",
    )?;

    // Also test OOM on `Infix_tag` parent closure promotion (`gc_minor.rs:2855`) and transitive child
    // promotion inside `collect_minor_with_sink` (`gc_minor.rs:2934` & `3009`):
    cover_minor_infix_and_transitive_child_oom()?;

    // Pre-set `GcColor::One` (`claiming`) and have a scoped thread publish `GcColor::Three` after 2ms so worker spins then follows:
    let target_promoted = sink
        .heap
        .alloc_shr(Wosize::new(1)?, BlockTag::String, 0x77, None)?;
    if let Some(slot0) = young_words.first_mut() {
        *slot0 = GcHeaderWord::encode(Wosize::new(1)?, GcColor::One, BlockTag::String).raw();
    }
    let done_hdr = GcHeaderWord::encode(Wosize::new(1)?, GcColor::Three, BlockTag::String).raw();
    let hdr_addr = f0_ptr.expose_provenance();
    std::thread::scope(|scope| -> OlangResult<()> {
        let publisher = scope.spawn(move || {
            std::thread::sleep(Duration::from_millis(2));
            let hp = ptr::with_exposed_provenance_mut::<u64>(hdr_addr);
            // SAFETY: Publishing forwarded `MajorHeap` address and `GcColor::Three` header to spinning worker.
            unsafe {
                AtomicU64::from_ptr(hp.add(1)).store(target_promoted.raw(), Ordering::Release);
                AtomicU64::from_ptr(hp).store(done_hdr, Ordering::Release);
            }
        });
        // SAFETY: Worker spins on `GcColor::One` then follows `GcColor::Three`.
        unsafe {
            evacuate_minor_roots_parallel_worker(
                &nurseries,
                &mut cache,
                &mut sink,
                &[&raw mut root],
                &mut stats,
            )?;
        }
        let _ = publisher.join();
        Ok(())
    })?;
    check(
        root == target_promoted.raw(),
        "spin-then-follow resolved target",
    )?;
    sink.heap.release_domain_slabs(&mut cache);
    cover_parallel_minor_two_thread_cas_race()
}

/// Synchronizes 2 racing promotion threads at `target_step`, spinning briefly in hardware so
/// co-scheduled cores release on the same cache-coherence transition and yielding if preempted.
///
/// # Arguments
/// * `step` - Shared monotonic step counter incremented twice per contested block.
/// * `target_step` - Even step threshold (`2 * idx + 2`) releasing both threads onto block `idx`.
#[inline]
fn wait_two_thread_cas_step(step: &AtomicUsize, target_step: usize) {
    let _ = step.fetch_add(1, Ordering::AcqRel);
    let mut spins = 0_u32;
    while step.load(Ordering::Acquire) < target_step {
        if spins < 2_048 {
            spins = spins.saturating_add(1);
            core::hint::spin_loop();
        } else {
            std::thread::yield_now();
        }
    }
}

/// Races 2 per-block lockstep-synchronized worker threads with pre-warmed slab caches across
/// `4,096` shared 1-word young blocks without oversubscribing 2- or 3-vCPU CI runners (`macos-15`),
/// deterministically exercising `compare_exchange.is_err() -> continue` in `evacuate.rs`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn cover_parallel_minor_two_thread_cas_race() -> OlangResult<()> {
    const NBLOCKS: usize = 4_096;
    let mut batch_arena = vec![0_u64; NBLOCKS * 2];
    let mut shared_young_vals = Vec::with_capacity(NBLOCKS);
    let arena_base = batch_arena.as_mut_ptr().expose_provenance();
    let one_word = Wosize::new(1)?;
    let init_hdr = GcHeaderWord::encode(one_word, GcColor::Zero, BlockTag::String).raw();
    for i in 0..NBLOCKS {
        // SAFETY: `2 * i + 1 < NBLOCKS * 2` inside `batch_arena`.
        unsafe {
            let hp = batch_arena.as_mut_ptr().add(i.saturating_mul(2));
            hp.write(init_hdr);
            hp.add(1).write(0x55);
            let rv = RuntimeValue::from_block_ptr(hp.add(1))?;
            shared_young_vals.push(rv.raw());
        }
    }
    let race_nursery = [YoungNurseryBounds {
        floor_addr: arena_base,
        end_addr: arena_base.saturating_add(NBLOCKS * 16),
    }];
    let step_sync = AtomicUsize::new(0);
    std::thread::scope(|scope| -> OlangResult<()> {
        let step_ref = &step_sync;
        let nursery_ref = &race_nursery;
        let vals_ref = &shared_young_vals;
        let worker = scope.spawn(move || -> OlangResult<()> {
            let mut cache = DomainMajorSlabCache::new();
            let mut stats = MinorGcStats::default();
            let mut promo_q = Vec::new();
            let mut sink = FaultAndBarrierPromotionSink {
                heap: MajorHeap::new(SimulatedMemoryPort::new()),
                fail_next: false,
                fail_after: None,
                barrier: None,
            };
            let _ = sink.alloc_promoted_block(&mut cache, one_word, BlockTag::String)?;
            for (idx, &raw) in vals_ref.iter().enumerate() {
                let target = idx.saturating_mul(2).saturating_add(2);
                wait_two_thread_cas_step(step_ref, target);
                // SAFETY: Racing parallel promotion over shared `batch_arena` block `idx`.
                let out = unsafe {
                    evacuate_value_in_nurseries(
                        nursery_ref,
                        &mut cache,
                        &mut sink,
                        &mut promo_q,
                        &mut stats,
                        RuntimeValue::from_raw(raw),
                    )?
                };
                check(out.is_block(), "worker promoted shared young block")?;
            }
            sink.heap.release_domain_slabs(&mut cache);
            Ok(())
        });

        let mut cache0 = DomainMajorSlabCache::new();
        let mut stats0 = MinorGcStats::default();
        let mut promo_q0 = Vec::new();
        let mut sink0 = FaultAndBarrierPromotionSink {
            heap: MajorHeap::new(SimulatedMemoryPort::new()),
            fail_next: false,
            fail_after: None,
            barrier: None,
        };
        let _ = sink0.alloc_promoted_block(&mut cache0, one_word, BlockTag::String)?;
        for (idx, &raw) in shared_young_vals.iter().enumerate() {
            let target = idx.saturating_mul(2).saturating_add(2);
            wait_two_thread_cas_step(&step_sync, target);
            // SAFETY: Racing parallel promotion over shared `batch_arena` block `idx`.
            let out = unsafe {
                evacuate_value_in_nurseries(
                    &race_nursery,
                    &mut cache0,
                    &mut sink0,
                    &mut promo_q0,
                    &mut stats0,
                    RuntimeValue::from_raw(raw),
                )?
            };
            check(out.is_block(), "leader promoted shared young block")?;
        }
        sink0.heap.release_domain_slabs(&mut cache0);
        worker.join().map_err(|_| OlangError::RuntimeFault {
            subsystem: "phase2a_gc_test",
            reason: String::from("parallel CAS race worker panicked"),
        })?
    })
}

/// Covers `Infix_tag` parent closure OOM (`gc_minor.rs:2855`) and transitive Cheney child OOM inside
/// `collect_minor_with_sink` (`gc_minor.rs:2934` & `3009`).
///
/// # Errors
/// Returns [`OlangError`] if unexpected success occurs.
pub(super) fn cover_minor_infix_and_transitive_child_oom() -> OlangResult<()> {
    let mem = SimulatedMemoryPort::new();
    let arena = mem.allocate_arena(4096, 16)?;
    let mut ds = CamlDomainState::from_minor_arena(DomainId(99), arena);
    let mut stats = MinorGcStats::default();

    // 1. Allocate a 5-word young `Closure_tag` with an `Infix_tag` at `offset = 3` and fail promotion of its parent:
    let Some(y_cl) =
        (unsafe { try_alloc_young(&mut ds, Wosize::new(5)?, BlockTag::Closure, 1, &mut stats)? })
    else {
        return Err(OlangError::RuntimeFault {
            subsystem: "test",
            reason: String::from("try_alloc_young closure"),
        });
    };
    let infix_hdr = GcHeaderWord::encode(Wosize::new(3)?, GcColor::Zero, BlockTag::Infix).raw();
    // SAFETY: Writing valid `Infix_tag` subheader at word 2 of `y_cl` (`offset_words = 3`).
    let mut infix_root = unsafe {
        write_block_words_unchecked(y_cl, &[0x1000, 3, infix_hdr, 0x2000, 3]);
        RuntimeValue::from_block_ptr(y_cl.as_block_ptr()?.add(3))?.raw()
    };
    let nurseries = [YoungNurseryBounds::from_domain_state(&ds)];
    let mut cache = DomainMajorSlabCache::new();
    let mut sink1 = FaultAndBarrierPromotionSink {
        heap: MajorHeap::new(SimulatedMemoryPort::new()),
        fail_next: true,
        fail_after: None,
        barrier: None,
    };
    // SAFETY: `infix_root` resolves to `y_cl` which fails `alloc_promoted_block`.
    let r_infix = unsafe {
        evacuate_minor_roots_parallel_worker(
            &nurseries,
            &mut cache,
            &mut sink1,
            &[&raw mut infix_root],
            &mut stats,
        )
    };
    check(r_infix.is_err(), "Infix_tag parent OOM propagated")?;

    // 2. Allocate young `child` and young `parent -> child`, then fail on `fail_after: Some(1)` inside `collect_minor_with_sink`:
    let (Some(y_child), Some(y_parent)) = (unsafe {
        (
            try_alloc_young(&mut ds, Wosize::new(1)?, BlockTag::String, 0x42, &mut stats)?,
            try_alloc_young(
                &mut ds,
                Wosize::new(1)?,
                BlockTag::Structured(0),
                1,
                &mut stats,
            )?,
        )
    }) else {
        return Err(OlangError::RuntimeFault {
            subsystem: "test",
            reason: String::from("try_alloc_young parent+child"),
        });
    };
    // SAFETY: Storing `y_child` in `y_parent[0]` and testing `collect_minor_with_sink` error propagation.
    unsafe {
        write_block_words_unchecked(y_parent, &[y_child.raw()]);
    }
    let mut p_root = y_parent.raw();
    let ft = FrametableRegistry::new();
    let globals = GlobalRootSet::new();
    let mut rem = RememberedSet::new();
    let extra = [&raw mut p_root];
    let mut bundle = MinorRootBundle {
        frametables: &ft,
        fiber_stacks: &[],
        globals: &globals,
        remembered_set: &mut rem,
        extra_root_slots: &extra,
    };
    let mut sink2 = FaultAndBarrierPromotionSink {
        heap: MajorHeap::new(SimulatedMemoryPort::new()),
        fail_next: false,
        fail_after: Some(1),
        barrier: None,
    };
    // SAFETY: `bundle` holds valid `p_root` slot.
    let r_child = unsafe { collect_minor_with_sink(&mut ds, &mut sink2, &mut bundle, &mut stats) };
    check(r_child.is_err(), "transitive child OOM propagated")?;
    evacuate_multiword_young_blocks_with_fault_sink(&mem, arena, &mut ds, &mut cache, &mut stats)
}

/// Evacuates `wosize = 2, 3, 4` young blocks through [`FaultAndBarrierPromotionSink`] and releases `arena`.
///
/// # Arguments
/// * `mem` - Simulated memory port owning `arena`.
/// * `arena` - Minor nursery arena.
/// * `ds` - Simulated domain state.
/// * `cache` - Domain slab cache.
/// * `stats` - Minor GC statistics.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn evacuate_multiword_young_blocks_with_fault_sink(
    mem: &SimulatedMemoryPort,
    arena: olang_rt::ports::ArenaRegion,
    ds: &mut CamlDomainState,
    cache: &mut DomainMajorSlabCache,
    stats: &mut MinorGcStats,
) -> OlangResult<()> {
    let mut mw_roots = Vec::with_capacity(3);
    for wo_n in [2_u64, 3, 4] {
        // SAFETY: Allocating `2, 3, 4`-word young blocks inside `ds`.
        if let Some(yb) =
            unsafe { try_alloc_young(ds, Wosize::new(wo_n)?, BlockTag::String, 0x11, stats)? }
        {
            mw_roots.push(yb.raw());
        }
    }
    let mw_nurseries = [YoungNurseryBounds::from_domain_state(ds)];
    let mw_ptrs: Vec<*mut u64> = mw_roots.iter_mut().map(ptr::from_mut).collect();
    let mut sink3 = FaultAndBarrierPromotionSink {
        heap: MajorHeap::new(SimulatedMemoryPort::new()),
        fail_next: false,
        fail_after: None,
        barrier: None,
    };
    // SAFETY: Evacuating `mw_ptrs` via `FaultAndBarrierPromotionSink` against post-allocation `mw_nurseries`.
    unsafe {
        evacuate_minor_roots_parallel_worker(&mw_nurseries, cache, &mut sink3, &mw_ptrs, stats)?;
        mem.release_arena(arena)
    }
}

/// Covers `MajorGcCycle::metrics`, `DomainMarkStack` stealing edges, `DomainSweepCursor` stealing edges,
/// inline `Lazy` header/forcing edge cases, and corrupted `Weak`/`Ephemeron` rejections.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn cover_major_typestates_queues_lazy_and_corruption_guards() -> OlangResult<()> {
    let idle = MajorGcCycle::<Idle>::new(0);
    let stw = idle.begin_root_snapshot_stw(3);
    let mark = stw.enter_concurrent_mark_satb();
    let rem = mark.enter_ephemeron_remark_stw(10);
    let swp = rem.enter_concurrent_sweep(2);
    let back_idle = swp.finish_into_idle(7);
    let cmp = back_idle.enter_evacuating_compaction();
    let post_cmp = cmp.finish_compaction_into_idle(4);
    check(
        back_idle.metrics() == (3, 10, 2, 7)
            && post_cmp.metrics() == (3, 10, 2, 4)
            && post_cmp.epoch() >= 1,
        "MajorGcCycle phantom typestate metrics",
    )?;

    let ms_a = DomainMarkStack::new();
    let ms_b = DomainMarkStack::new();
    ms_a.push_local(RuntimeValue::TRUE);
    check(ms_a.is_empty(), "immediate ignored by DomainMarkStack")?;
    check(
        ms_a.steal_from(&ms_a, 4) == 0
            && ms_a.steal_from(&ms_b, 0) == 0
            && ms_a.steal_from(&ms_b, 4) == 0,
        "DomainMarkStack self/zero/empty steal guards",
    )?;

    let mut sc_a = DomainSweepCursor::new();
    let mut sc_b = DomainSweepCursor::new();
    sc_a.assign_slabs(vec![0x1000]);
    sc_b.assign_slabs(vec![0x2000]);
    check(
        sc_a.steal_untouched_from(&mut sc_b) == 0,
        "non-finished cursor cannot steal",
    )?;
    let mut sc_done = DomainSweepCursor::new();
    check(
        sc_done.steal_untouched_from(&mut sc_b) == 0,
        "single-slab victim steals 0",
    )?;
    sc_b.assign_slabs(vec![0x1000, 0x2000, 0x3000, 0x4000]);
    check(
        sc_done.steal_untouched_from(&mut sc_b) == 2 && sc_done.remaining_slabs() == 2,
        "multi-slab victim steals half",
    )?;

    // Inline `Lazy` edge cases: non-prefix tagged int, spin-timeout on `Forcing_tag`, non-cached block payloads,
    // concurrent `Lazy_tag -> Forward_tag` transition, and 2-word `Lazy_tag` registration rejection:
    check(
        decode_forcing_domain_raw(tag_int(7).cast_unsigned()).is_none()
            && decode_forcing_domain_raw(encode_forcing_domain_raw(DomainId(3)))
                == Some(DomainId(3)),
        "decode_forcing_domain_raw prefix check",
    )?;
    let mut heap = MajorHeap::new(SimulatedMemoryPort::new());
    let str_payload = heap.alloc_string(b"not_exn")?;
    let one_w = heap.alloc_shr(Wosize::new(1)?, BlockTag::Structured(0), 1, None)?;
    let two_w_bad = heap.alloc_shr(Wosize::new(2)?, BlockTag::Structured(0), 1, None)?;
    let two_w_lazy = heap.alloc_shr(Wosize::new(2)?, BlockTag::Lazy, 1, None)?;
    let one_w_lazy = heap.alloc_shr(Wosize::new(1)?, BlockTag::Lazy, 1, None)?;
    check(
        !heap.is_registered_lazy(two_w_lazy) && heap.is_registered_lazy(one_w_lazy),
        "2-word Lazy rejected and 1-word Lazy accepted",
    )?;
    let two_w_forcing = heap.alloc_shr(
        Wosize::new(2)?,
        BlockTag::Structured(FORCING_TAG_BYTE),
        1,
        None,
    )?;
    // SAFETY: 2-word `Forcing_tag` block falls through `if hdr.wosize_words == 1` guard as already-evaluated value.
    let two_f_out = unsafe { claim_lazy_inline_atomic(DomainId(0), two_w_forcing)? };
    check(
        two_f_out == Ok(LazyEvalOutcome::Value(two_w_forcing)),
        "2-word Forcing_tag treated as regular structured block",
    )?;
    super::p2a_major_slice_and_ephemerons::exercise_lazy_cas_contention_and_spin_flip(
        &mut heap,
        [
            tag_int(7).cast_unsigned(),
            str_payload.raw(),
            one_w.raw(),
            two_w_bad.raw(),
        ],
    )?;
    super::p2a_major_slice_and_ephemerons::cover_corrupted_weak_ephem_and_marking_edges(&mut heap)?;
    cover_dirty_direct_shr_survival_across_major_gc_and_compaction()
}

/// Verifies that direct-`alloc_shr` scannable blocks in `dirty_direct_shr_blocks` survive
/// synchronous `collect_full_major` and `compact_with_pinned_slabs` (relocating evacuated slab
/// slots while pruning swept or non-scannable blocks).
///
/// # Errors
/// Returns [`OlangError`] if any dirty-block tracking or compaction relocation invariant fails.
fn cover_dirty_direct_shr_survival_across_major_gc_and_compaction() -> OlangResult<()> {
    let mut heap = MajorHeap::new(SimulatedMemoryPort::new());
    let wo2 = Wosize::new(2)?;
    let wo128 = Wosize::new(128)?;
    let wo140 = Wosize::new(140)?;
    let cls128 = PoolSizeClass::from_wosize(128).ok_or_else(|| OlangError::RuntimeFault {
        subsystem: "phase2a_gc_test",
        reason: String::from("missing 128-word PoolSizeClass"),
    })?;

    let mut roots: Vec<u64> = Vec::new();
    let str_blk = heap.alloc_string(b"non_scannable_string")?;
    roots.push(str_blk.raw());
    let _dead_dirty =
        heap.alloc_shr(wo2, BlockTag::Structured(0), RuntimeValue::UNIT.raw(), None)?;
    let stationary_dirty = heap.alloc_shr(
        wo140,
        BlockTag::Structured(0),
        tag_int(111).cast_unsigned(),
        None,
    )?;
    let stationary_addr = stationary_dirty.raw();
    roots.push(stationary_addr);

    check(
        !heap.has_scannable_block_raw(RuntimeValue::UNIT.raw())
            && !heap.has_scannable_block_raw(str_blk.raw())
            && heap.has_scannable_block_raw(stationary_addr),
        "has_scannable_block_raw distinguishes immediate, String_tag, and scannable blocks",
    )?;

    let cap128 = usize::from(cls128.slots_per_slab());
    for _ in 0..cap128.saturating_sub(1) {
        roots.push(heap.alloc_shr(wo128, BlockTag::String, 0, None)?.raw());
    }
    let _unrooted_slot_in_slab1 = heap.alloc_shr(wo128, BlockTag::String, 0, None)?;

    let movable_dirty = heap.alloc_shr(
        wo128,
        BlockTag::Structured(0),
        tag_int(222).cast_unsigned(),
        None,
    )?;
    let movable_old_addr = movable_dirty.raw();
    let movable_root_idx = roots.len();
    roots.push(movable_old_addr);

    let saved_dirty_len = heap.dirty_direct_shr_len();
    let _transient =
        heap.alloc_shr(wo2, BlockTag::Structured(0), RuntimeValue::UNIT.raw(), None)?;
    check(
        heap.dirty_direct_shr_len() == saved_dirty_len.saturating_add(1),
        "dirty_direct_shr_len tracks direct scannable alloc_shr",
    )?;
    heap.truncate_dirty_direct_shr_blocks(saved_dirty_len);
    check(
        heap.dirty_direct_shr_len() == saved_dirty_len,
        "truncate_dirty_direct_shr_blocks restores prior prefix length",
    )?;

    let root_ptrs: Vec<*mut u64> = roots.iter_mut().map(ptr::from_mut).collect();
    let empty_pins = std::collections::BTreeSet::new();
    // SAFETY: `root_ptrs` point to valid live stack-owned `roots` entries at STW.
    let (_stats, relocs) = unsafe { heap.compact_with_pinned_slabs(&root_ptrs, &empty_pins)? };
    let movable_new_addr = roots.get(movable_root_idx).copied().unwrap_or(0);
    check(
        movable_new_addr != movable_old_addr
            && relocs.get(&movable_old_addr) == Some(&movable_new_addr)
            && !relocs.contains_key(&stationary_addr)
            && heap.has_dirty_direct_shr_blocks(),
        "compact_with_pinned_slabs evacuated sparse slab block while retaining dirty_direct_shr_blocks",
    )?;

    let drained = heap.take_dirty_direct_shr_blocks();
    // SAFETY: Both `stationary_addr` and `movable_new_addr` are live scannable major blocks.
    let (stat_f0, mov_f0) = unsafe {
        (
            RuntimeValue::from_raw(stationary_addr).read_field(0)?.raw(),
            RuntimeValue::from_raw(movable_new_addr)
                .read_field(0)?
                .raw(),
        )
    };
    check(
        drained.len() == 2
            && drained.contains(&stationary_addr)
            && drained.contains(&movable_new_addr)
            && !drained.contains(&movable_old_addr)
            && stat_f0 == tag_int(111).cast_unsigned()
            && mov_f0 == tag_int(222).cast_unsigned()
            && !heap.has_dirty_direct_shr_blocks(),
        "take_dirty_direct_shr_blocks returned pruned and relocated live scannable blocks",
    )
}

/// Runs Phase 2A parallel STW minor-GC and lock-free `Lazy` typestate stages.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn run_p2a_parallel_minor_gc_suite() -> OlangResult<()> {
    cover_backtrace_slab_and_parallel_minor_unit_edges()?;
    cover_major_typestates_queues_lazy_and_corruption_guards()
}
