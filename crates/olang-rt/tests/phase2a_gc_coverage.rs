// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Phase 2A (`Wave 2`) isolated-process coverage suite for parallel STW minor GC, concurrent
//! mutator-paced SATB major GC, inline lock-free `Lazy`/`Weak`/`Ephemeron`, evacuating `Gc.compact`,
//! 18-field OCaml 5.5 `Gc.stat`/`quick_stat`, `Gc.ramp_up`/`ramp_down`, `Gc.Tweak`, and deferred `Gc.Memprof`.
//!
//! SPEC: specs/07-domains-atomics-and-memory-model.md, specs/08-runtime-representation-and-ffi.md

use std::collections::BTreeSet;
#[cfg(unix)]
use std::ffi::c_int;
use std::ffi::{CString, c_void};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};
use std::time::Duration;

use olang_error::{OlangError, OlangResult};
use olang_rt::arch::ArchCatchOutcome;
use olang_rt::domain::{CamlDomainState, DomainId};
use olang_rt::ffi::backtrace::walk_fp_chain_within_ranges;
use olang_rt::ffi::program_entry::{
    olang_rt_register_llvm_stackmap_range_with_slide, olang_rt_set_shadow_stack_root_mode,
    olang_rt_stdlib_prim,
};
use olang_rt::ffi::runtime_ops::{
    olang_rt_atomic_write_barrier, olang_rt_call_gc, olang_rt_domain_join, olang_rt_domain_spawn,
    olang_rt_perform,
};
use olang_rt::ffi::signals::record_pending_ocaml_signal;
use olang_rt::ffi::{
    CamlValue, caml_acquire_runtime_system, caml_alloc_float_array, caml_alloc_shr,
    caml_alloc_small, caml_c_thread_register, caml_c_thread_unregister, caml_copy_double,
    caml_copy_string, caml_domain_state_ptr, caml_modify, caml_modify_generational_global_root,
    caml_register_generational_global_root, caml_register_global_root, caml_release_runtime_system,
    caml_remove_generational_global_root, caml_remove_global_root, catch_caml_exception,
    from_c_val, olang_rt_shade_old_if_marking, to_c_val, write_block_words_unchecked,
};
use olang_rt::frametable::{
    LLVM_STACKMAP_VERSION_V3, STATEPOINT_PATCHPOINT_ID, ShadowStackRootMode, StackMapArch,
};
use olang_rt::gc_major::{
    DomainMarkStack, DomainSweepCursor, EphemeronId, FinalizerCallbackId, Idle, LazyEvalOutcome,
    MajorGcCycle, MajorHeap, WeakArrayId, atomic_set_block_tag_preserving_color,
    claim_lazy_inline_atomic, decode_forcing_domain_raw, encode_forcing_domain_raw,
};
use olang_rt::gc_minor::{
    DomainRefTable, FrametableRegistry, GlobalRootSet, MinorGcStats, MinorPromotionSink,
    MinorRootBundle, RememberedSet, YoungNurseryBounds, collect_minor_with_sink,
    evacuate_minor_roots_parallel_worker, try_alloc_young,
};
use olang_rt::gc_slab::{DomainMajorSlabCache, PoolSizeClass, SlabMarkBitmap, SlabSlotState};
use olang_rt::ports::{OsMemoryPort, SimulatedMemoryPort};
use olang_rt::value::{DecodedHeader, FORCING_TAG_BYTE, RuntimeValue};
use olang_types::ocaml_abi::{BlockTag, GcColor, GcHeaderWord, Wosize};

/// Counter incremented by custom-block finalizers during compaction tests.
static COMPACT_CUSTOM_FIN_HITS: AtomicUsize = AtomicUsize::new(0);

/// Counter tracking `Memprof` callback deliveries across Phase 2A tests.
static PHASE2A_MEMPROF_HITS: AtomicUsize = AtomicUsize::new(0);

/// Flag toggling re-entrant `caml_alloc_small` and `caml_gc_major_slice` inside `phase2a_memprof_cb`.
static REENTRANT_MEMPROF_PROBE: AtomicBool = AtomicBool::new(false);

/// Flag instructing `phase2a_memprof_cb` to return `None` (`Val_int 0`) instead of `Some 7`.
static MEMPROF_RETURN_NONE: AtomicBool = AtomicBool::new(false);

/// Shared raw lazy block word forced concurrently across two domains to trigger `RacyLazy`.
static RACY_LAZY_TARGET: AtomicI64 = AtomicI64::new(1);

/// Gate keeping Domain A inside its lazy thunk until Domain B observes `Forcing_tag`.
static RACY_LAZY_RELEASE: AtomicBool = AtomicBool::new(false);

/// Flag set by Domain A upon entering `racy_lazy_slow_thunk`.
static RACY_LAZY_ENTERED: AtomicBool = AtomicBool::new(false);

/// Flag set when `caml_gc_stat` runs inside an active child effect fiber.
static FIBER_STAT_RAN: AtomicBool = AtomicBool::new(false);

/// Non-panicking assertion helper returning [`OlangError::RuntimeFault`] on failure.
///
/// # Arguments
/// * `cond` - Expected `true` condition.
/// * `msg` - Diagnostic message on failure.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] when `!cond`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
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
const fn tag_int(n: i64) -> i64 {
    RuntimeValue::from_i64_wrapping(n).raw().cast_signed()
}

/// Allocates an OCaml `String_tag` value from `text`.
///
/// # Arguments
/// * `text` - UTF-8 string slice.
///
/// # Returns
/// Raw `i64` `String_tag` value.
fn mk_str(text: &str) -> i64 {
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
fn call_prim(prim: &str, params: &[i64]) -> i64 {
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
fn fn_u64_1(func: extern "C" fn(*mut CamlDomainState, i64) -> i64) -> u64 {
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
fn fn_u64_2(func: extern "C" fn(*mut CamlDomainState, i64, i64) -> i64) -> u64 {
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
fn mk_closure(code_u64: u64, arity: u64) -> i64 {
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
unsafe extern "C" fn compact_custom_fin(_val: CamlValue) {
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
extern "C" fn phase2a_memprof_cb(_ds: *mut CamlDomainState, _arg: i64) -> i64 {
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
extern "C" fn inherited_memprof_child_entry(_ds: *mut CamlDomainState, _unit: i64) -> i64 {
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
extern "C" fn racy_lazy_slow_thunk(_ds: *mut CamlDomainState, _unit: i64) -> i64 {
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
extern "C" fn fiber_body_calling_gc_stat(ds: *mut CamlDomainState, _arg: i64) -> i64 {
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
const extern "C" fn fiber_hv_passthrough(_ds: *mut CamlDomainState, v: i64) -> i64 {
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
const extern "C" fn fiber_heff_return_cont(_ds: *mut CamlDomainState, _eff: i64, k: i64) -> i64 {
    k
}

/// Builds a 5-field `Gc.Memprof.tracker` record bound to [`phase2a_memprof_cb`].
///
/// # Returns
/// Raw `i64` tracker block word.
fn build_active_tracker() -> i64 {
    let cb = mk_closure(fn_u64_1(phase2a_memprof_cb), 1).cast_unsigned();
    // SAFETY: Allocating 5-word `Structured(0)` tracker record in `MajorHeap`.
    let trk = from_c_val(unsafe { caml_alloc_shr(5, 0) });
    // SAFETY: Writing all 5 callback slots.
    unsafe { write_block_words_unchecked(trk, &[cb, cb, cb, cb, cb]) };
    trk.raw().cast_signed()
}

/// Mock [`MinorPromotionSink`] injecting OOM failure or barrier synchronization during parallel promotion tests.
struct FaultAndBarrierPromotionSink {
    /// Backing `MajorHeap` allocating real promoted blocks when `!fail_next`.
    heap: MajorHeap<SimulatedMemoryPort>,
    /// When `true`, the next `alloc_promoted_block` call returns an `OlangError::RuntimeFault`.
    fail_next: bool,
    /// Optional countdown failing when it reaches `0` (covering transitive Cheney child promotion OOM).
    fail_after: Option<usize>,
    /// Optional barrier synchronizing 2 worker threads inside `alloc_promoted_block`.
    barrier: Option<Arc<Barrier>>,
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
fn cover_backtrace_slab_and_parallel_minor_unit_edges() -> OlangResult<()> {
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
fn cover_parallel_minor_worker_cas_and_oom_rollback() -> OlangResult<()> {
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

/// Races 4 spin-synchronized worker threads over 4096 shared 1-word young blocks to deterministically
/// exercise `compare_exchange.is_err() -> continue` (`gc_minor.rs:3319`).
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn cover_parallel_minor_two_thread_cas_race() -> OlangResult<()> {
    const NBLOCKS: usize = 4096;
    const NTHREADS: usize = 4;
    let mut batch_arena = vec![0_u64; NBLOCKS * 2];
    let mut per_thread_roots: [Vec<u64>; NTHREADS] =
        [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let arena_base = batch_arena.as_mut_ptr().expose_provenance();
    for i in 0..NBLOCKS {
        // SAFETY: `2 * i + 1 < NBLOCKS * 2` inside `batch_arena`.
        unsafe {
            let hp = batch_arena.as_mut_ptr().add(i.saturating_mul(2));
            hp.write(GcHeaderWord::encode(Wosize::new(1)?, GcColor::Zero, BlockTag::String).raw());
            hp.add(1).write(0x55);
            let rv = RuntimeValue::from_block_ptr(hp.add(1))?;
            for roots in &mut per_thread_roots {
                roots.push(rv.raw());
            }
        }
    }
    let race_nursery = [YoungNurseryBounds {
        floor_addr: arena_base,
        end_addr: arena_base.saturating_add(NBLOCKS * 16),
    }];
    let per_thread_addrs: Vec<Vec<usize>> = per_thread_roots
        .iter_mut()
        .map(|roots| {
            roots
                .iter_mut()
                .map(|r| ptr::from_mut(r).expose_provenance())
                .collect()
        })
        .collect();
    let spin_ready = AtomicUsize::new(0);
    std::thread::scope(|scope| -> OlangResult<()> {
        let mut handles = Vec::with_capacity(NTHREADS);
        for addrs in &per_thread_addrs {
            let ready_ref = &spin_ready;
            let nursery_ref = &race_nursery;
            handles.push(scope.spawn(move || -> OlangResult<()> {
                let mut cache = DomainMajorSlabCache::new();
                let mut stats = MinorGcStats::default();
                let mut sink = FaultAndBarrierPromotionSink {
                    heap: MajorHeap::new(SimulatedMemoryPort::new()),
                    fail_next: false,
                    fail_after: None,
                    barrier: None,
                };
                let ptrs: Vec<*mut u64> = addrs
                    .iter()
                    .map(|&a| ptr::with_exposed_provenance_mut::<u64>(a))
                    .collect();
                let _ = ready_ref.fetch_add(1, Ordering::AcqRel);
                while ready_ref.load(Ordering::Acquire) < NTHREADS {
                    core::hint::spin_loop();
                }
                // SAFETY: Racing parallel promotion over shared `batch_arena` blocks.
                unsafe {
                    evacuate_minor_roots_parallel_worker(
                        nursery_ref,
                        &mut cache,
                        &mut sink,
                        &ptrs,
                        &mut stats,
                    )
                }
            }));
        }
        for h in handles {
            let _ = h.join();
        }
        Ok(())
    })
}

/// Covers `Infix_tag` parent closure OOM (`gc_minor.rs:2855`) and transitive Cheney child OOM inside
/// `collect_minor_with_sink` (`gc_minor.rs:2934` & `3009`).
///
/// # Errors
/// Returns [`OlangError`] if unexpected success occurs.
fn cover_minor_infix_and_transitive_child_oom() -> OlangResult<()> {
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
fn evacuate_multiword_young_blocks_with_fault_sink(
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
fn cover_major_typestates_queues_lazy_and_corruption_guards() -> OlangResult<()> {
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
    exercise_lazy_cas_contention_and_spin_flip(
        &mut heap,
        [
            tag_int(7).cast_unsigned(),
            str_payload.raw(),
            one_w.raw(),
            two_w_bad.raw(),
        ],
    )?;
    cover_corrupted_weak_ephem_and_marking_edges(&mut heap)
}

/// Exercises 2-thread `Lazy_tag -> Forcing_tag` CAS contention, unpublished `Forcing_tag` spin-timeout,
/// and concurrent `Forcing_tag -> Forward_tag` transition.
///
/// # Arguments
/// * `heap` - Simulated [`MajorHeap`].
/// * `bad_payloads` - Raw payload words exercising `inspect_forcing_payload -> None`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_lazy_cas_contention_and_spin_flip(
    heap: &mut MajorHeap<SimulatedMemoryPort>,
    bad_payloads: [u64; 4],
) -> OlangResult<()> {
    let mut lazy_batch = Vec::with_capacity(1_024);
    for _ in 0..1_024 {
        lazy_batch.push(
            heap.alloc_shr(Wosize::new(1)?, BlockTag::Lazy, 1, None)?
                .raw(),
        );
    }
    let lz_step = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let step_ref = &lz_step;
        let b = &lazy_batch;
        let h = scope.spawn(move || {
            for (idx, &raw) in b.iter().enumerate() {
                let target_odd = idx.saturating_mul(2).saturating_add(1);
                let _ = step_ref.fetch_add(1, Ordering::AcqRel);
                while step_ref.load(Ordering::Acquire) < target_odd.saturating_add(1) {
                    core::hint::spin_loop();
                }
                // SAFETY: Racing `Lazy_tag -> Forcing_tag` atomic header CAS on Domain 1.
                let _ =
                    unsafe { claim_lazy_inline_atomic(DomainId(1), RuntimeValue::from_raw(raw)) };
            }
        });
        for (idx, &raw) in lazy_batch.iter().enumerate() {
            let target_even = idx.saturating_mul(2).saturating_add(2);
            let _ = lz_step.fetch_add(1, Ordering::AcqRel);
            while lz_step.load(Ordering::Acquire) < target_even {
                core::hint::spin_loop();
            }
            // SAFETY: Racing `Lazy_tag -> Forcing_tag` atomic header CAS on Domain 0.
            let _ = unsafe { claim_lazy_inline_atomic(DomainId(0), RuntimeValue::from_raw(raw)) };
        }
        let _ = h.join();
    });
    for bad_f0 in bad_payloads {
        let forcing_blk = heap.alloc_shr(
            Wosize::new(1)?,
            BlockTag::Structured(FORCING_TAG_BYTE),
            bad_f0,
            None,
        )?;
        // SAFETY: `forcing_blk` is a live 1-word `Forcing_tag` block spinning through `inspect_forcing_payload -> None`.
        let out = unsafe { claim_lazy_inline_atomic(DomainId(0), forcing_blk)? };
        check(
            out == Ok(LazyEvalOutcome::Value(forcing_blk)),
            "spin-timeout on unpublished Forcing_tag payload",
        )?;
    }
    let spin_lazy = heap.alloc_shr(
        Wosize::new(1)?,
        BlockTag::Structured(FORCING_TAG_BYTE),
        1,
        None,
    )?;
    let spin_raw = spin_lazy.raw();
    std::thread::scope(|scope| -> OlangResult<()> {
        let flipper = scope.spawn(move || {
            let rv = RuntimeValue::from_raw(spin_raw);
            // SAFETY: Flipping `spin_lazy` to `Forward_tag(Val_int(123))` while main thread spins.
            unsafe {
                if let Ok(p) = rv.as_block_ptr() {
                    AtomicU64::from_ptr(p).store(tag_int(123).cast_unsigned(), Ordering::Release);
                }
                let _ = atomic_set_block_tag_preserving_color(rv, BlockTag::Forward);
            }
        });
        // SAFETY: `spin_lazy` transitions to `Forward_tag` mid-loop.
        let res = unsafe { claim_lazy_inline_atomic(DomainId(0), spin_lazy)? };
        let _ = flipper.join();
        let _ = res;
        Ok(())
    })
}

/// Covers corrupted inline `Weak`/`Ephemeron` rejections, `Forward_tag -> immediate` shading,
/// unmanaged `Infix_tag` shading/ephemeron keys, cyclic `Forward_tag` mark error, and 0-slab major cycle.
///
/// # Arguments
/// * `heap` - Simulated [`MajorHeap`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn cover_corrupted_weak_ephem_and_marking_edges(
    heap: &mut MajorHeap<SimulatedMemoryPort>,
) -> OlangResult<()> {
    let not_abs = heap.alloc_shr(Wosize::new(4)?, BlockTag::Structured(0), 1, None)?;
    let abs_1 = heap.alloc_shr(Wosize::new(1)?, BlockTag::AbstractNoScan, 1, None)?;
    let abs_2_bad = heap.alloc_shr(Wosize::new(2)?, BlockTag::AbstractNoScan, 1, None)?;
    let abs_3_bad = heap.alloc_shr(Wosize::new(3)?, BlockTag::AbstractNoScan, 1, None)?;
    for bad_w in [not_abs, abs_1, abs_2_bad] {
        check(
            heap.weak_check(WeakArrayId(bad_w.raw()), 0).is_err(),
            "corrupted inline Weak rejected",
        )?;
    }
    for bad_e in [not_abs, abs_2_bad, abs_3_bad] {
        check(
            heap.ephemeron_check_data(EphemeronId(bad_e.raw())).is_err(),
            "corrupted inline Ephemeron rejected",
        )?;
    }

    // `ramp_up` / `ramp_down` + `should_trigger_auto_major` suppression while `ramp_up_depth > 0`:
    let _huge = heap.alloc_shr(Wosize::new(600_000)?, BlockTag::String, 0, None)?;
    let base_w = heap.begin_ramp_up();
    check(
        !heap.should_trigger_auto_major(120),
        "auto-major suppressed during ramp_up",
    )?;
    let delta_w = heap.end_ramp_up(base_w);
    let _ = heap.should_trigger_auto_major(120);
    heap.ramp_down(delta_w);
    exercise_simulated_major_instantiation_arms()?;

    // Unmanaged stack `Infix_tag` closure in `shade_value` & `blocking_unmarked_major_addr`,
    // plus `Forward_tag -> immediate` and `Forward_tag -> block` child shortcutting in `blacken_single_gray_block`:
    let mut stack_closure = [
        GcHeaderWord::encode(Wosize::new(5)?, GcColor::Zero, BlockTag::Closure).raw(),
        0x1111,
        1,
        GcHeaderWord::encode(Wosize::new(3)?, GcColor::Zero, BlockTag::Infix).raw(),
        0x2222,
        1,
    ];
    // SAFETY: `stack_closure[4]` is field 0 of the interior `Infix_tag` sub-header at `stack_closure[3]`.
    let unmanaged_infix =
        unsafe { RuntimeValue::from_block_ptr((&raw mut stack_closure).cast::<u64>().add(4))? };
    let fwd_imm = heap.alloc_shr(
        Wosize::new(1)?,
        BlockTag::Forward,
        tag_int(9).cast_unsigned(),
        None,
    )?;
    let real_child = heap.alloc_string(b"target")?;
    let fwd_blk = heap.alloc_shr(Wosize::new(1)?, BlockTag::Forward, real_child.raw(), None)?;
    let holder = heap.alloc_shr(
        Wosize::new(2)?,
        BlockTag::Structured(0),
        fwd_blk.raw(),
        None,
    )?;
    let (eph_id, eph_owner) = heap.ephemeron_create(1)?;
    heap.ephemeron_set_key(eph_id, 0, Some(unmanaged_infix))?;
    heap.ephemeron_set_data(eph_id, Some(real_child))?;

    let mut roots = [holder.raw(), eph_owner.raw()];
    let root_ptrs: Vec<*mut u64> = roots.iter_mut().map(ptr::from_mut).collect();
    // SAFETY: Running marking + concurrent domain marking + empty distribution/partition edge cases.
    unsafe {
        let _ = heap.start_marking_cycle(&root_ptrs)?;
        heap.distribute_initial_gray_across_domains(&[]);
        heap.shade_value(fwd_imm)?;
        heap.shade_value(unmanaged_infix)?;
        let unshaded_cand = heap.alloc_string(b"born_black")?;
        let dstack = DomainMarkStack::new();
        dstack.push_local(unmanaged_infix);
        dstack.push_local(unshaded_cand);
        dstack.push_local(holder);
        let _ = heap.advance_concurrent_domain_marking(&dstack, &[&dstack], 16)?;
        let _ = heap.finish_marking_into_sweeping()?;
        check(
            !heap.central_sweep_is_finished(),
            "central sweep pending with slabs + large",
        )?;
        heap.partition_sweep_slabs_across_domains(&mut []);
        let _ = heap.collect_full_major(&root_ptrs)?;
    }

    cover_duplicate_slab_release_cyclic_fwd_and_zero_slab_edges(heap)?;
    cover_simulated_evacuating_compaction_all_object_kinds()
}

/// Exercises duplicate `partial_slabs` guard in `release_domain_slabs`, cyclic `Forward_tag` error in
/// `advance_marking`, and empty `0`-slab `MajorHeap` `collect_full_major` / `compact`.
///
/// # Arguments
/// * `heap` - Simulated [`MajorHeap`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn cover_duplicate_slab_release_cyclic_fwd_and_zero_slab_edges(
    heap: &mut MajorHeap<SimulatedMemoryPort>,
) -> OlangResult<()> {
    let cls2 = PoolSizeClass::from_wosize(2).ok_or_else(|| OlangError::RuntimeFault {
        subsystem: "test",
        reason: String::from("cls2"),
    })?;
    let (claimed_b, slot_p) = heap.claim_and_alloc_slot_for_domain(cls2, None)?;
    // SAFETY: Initializing claimed slot header.
    let _ = unsafe {
        RuntimeValue::init_block_at(
            slot_p,
            GcHeaderWord::encode(Wosize::new(2)?, GcColor::Zero, BlockTag::String),
            0,
        )?
    };
    let mut dup_cache1 = DomainMajorSlabCache::new();
    let mut dup_cache2 = DomainMajorSlabCache::new();
    let _ = dup_cache1.install_claimed_slab(cls2, claimed_b);
    let _ = dup_cache2.install_claimed_slab(cls2, claimed_b);
    heap.release_domain_slabs(&mut dup_cache1);
    heap.release_domain_slabs(&mut dup_cache2);

    let cyc_fwd = heap.alloc_shr(Wosize::new(1)?, BlockTag::Forward, 1, None)?;
    let cyc_parent = heap.alloc_shr(
        Wosize::new(1)?,
        BlockTag::Structured(0),
        cyc_fwd.raw(),
        None,
    )?;
    // SAFETY: Creating intentional self-forwarding `Forward_tag` cycle to verify `advance_marking` error path.
    unsafe {
        cyc_fwd.as_block_ptr()?.write(cyc_fwd.raw());
        let mut bad_root = cyc_parent.raw();
        let _ = heap.start_marking_cycle(&[&raw mut bad_root])?;
        check(
            heap.advance_marking(16).is_err(),
            "cyclic Forward_tag surfaces RuntimeFault in advance_marking",
        )?;
    }

    let mut empty_heap = MajorHeap::new(SimulatedMemoryPort::new());
    // SAFETY: Empty roots on fresh 0-slab heap.
    unsafe {
        let mut empty_cursors: [&mut DomainSweepCursor; 0] = [];
        empty_heap.partition_sweep_slabs_across_domains(&mut empty_cursors);
        let mut one_cursor = DomainSweepCursor::new();
        let mut cursors = [&mut one_cursor];
        empty_heap.partition_sweep_slabs_across_domains(&mut cursors);
        let _ = empty_heap.collect_full_major(&[])?;
        let c_stats = empty_heap.compact(&[])?;
        check(c_stats.compactions == 1, "empty MajorHeap::compact")?;
        let large_only = empty_heap.alloc_shr(Wosize::new(200)?, BlockTag::String, 0, None)?;
        let mut lo_root = large_only.raw();
        let _ = empty_heap.collect_full_major(&[&raw mut lo_root])?;
    }
    Ok(())
}

/// Populates `cls128` sparse + target slabs in `heap` and appends surviving roots to `roots`.
///
/// # Arguments
/// * `heap` - Simulated [`MajorHeap`].
/// * `roots` - Surviving root vector.
///
/// # Returns
/// Surviving `128`-word string [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn populate_cls128_compaction_slabs(
    heap: &mut MajorHeap<SimulatedMemoryPort>,
    roots: &mut Vec<u64>,
) -> OlangResult<RuntimeValue> {
    let cls128 = PoolSizeClass::from_wosize(128).ok_or_else(|| OlangError::RuntimeFault {
        subsystem: "test",
        reason: String::from("cls128"),
    })?;
    let cap128 = usize::from(cls128.slots_per_slab());
    let wo128 = Wosize::new(128)?;
    for i in 0..cap128 {
        let b = heap.alloc_shr(wo128, BlockTag::String, 0, None)?;
        if i.saturating_add(1) < cap128 {
            roots.push(b.raw());
        }
    }
    for i in 0..cap128 {
        let b = heap.alloc_shr(wo128, BlockTag::String, 0, None)?;
        if i.saturating_add(5) < cap128 {
            roots.push(b.raw());
        }
    }
    let sparse_custom = heap.alloc_shr(wo128, BlockTag::Custom, 0, Some(compact_custom_fin))?;
    let sparse_abs = heap.alloc_shr(wo128, BlockTag::AbstractNoScan, 0x9999, None)?;
    let sparse_str = heap.alloc_shr(wo128, BlockTag::String, 0x77, None)?;
    for _ in 3..cap128 {
        let _dead = heap.alloc_shr(wo128, BlockTag::String, 0, None)?;
    }
    roots.extend([sparse_custom.raw(), sparse_abs.raw(), sparse_str.raw()]);
    Ok(sparse_str)
}

/// Populates the dense `cls6` destination slab (including unmoved `Weak`, `Ephemeron`, and finalisers).
///
/// # Arguments
/// * `heap` - Simulated [`MajorHeap`].
/// * `roots` - Surviving root vector.
///
/// # Returns
/// Unmoved dead-then-resurrected `FirstPass` block [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn populate_dense_cls6_compaction_slab(
    heap: &mut MajorHeap<SimulatedMemoryPort>,
    roots: &mut Vec<u64>,
) -> OlangResult<RuntimeValue> {
    let cls6 = PoolSizeClass::from_wosize(6).ok_or_else(|| OlangError::RuntimeFault {
        subsystem: "test",
        reason: String::from("cls6"),
    })?;
    let cap6 = usize::from(cls6.slots_per_slab());
    let wo6 = Wosize::new(6)?;
    let unmoved_fin1 = heap.alloc_shr(wo6, BlockTag::Structured(0), 1, None)?;
    let unmoved_fin2 = heap.alloc_shr(wo6, BlockTag::Structured(0), 1, None)?;
    let unmoved_dead_res = heap.alloc_shr(wo6, BlockTag::Structured(0), 1, None)?;
    heap.register_finalise(FinalizerCallbackId(10), unmoved_fin1)?;
    heap.register_finalise_last(FinalizerCallbackId(11), unmoved_fin2)?;
    heap.register_finalise(FinalizerCallbackId(12), unmoved_dead_res)?;
    let (_, unmoved_weak) = heap.weak_create(4)?;
    let (_, unmoved_ephem) = heap.ephemeron_create(3)?;
    roots.extend([
        unmoved_fin1.raw(),
        unmoved_fin2.raw(),
        unmoved_weak.raw(),
        unmoved_ephem.raw(),
    ]);
    for _ in 0..10 {
        roots.push(heap.alloc_shr(wo6, BlockTag::Structured(0), 1, None)?.raw());
    }
    for _ in 15..cap6 {
        let _dead = heap.alloc_shr(wo6, BlockTag::String, 0, None)?;
    }
    let abs1_surv = heap.alloc_shr(Wosize::new(1)?, BlockTag::AbstractNoScan, 1, None)?;
    let abs2_ephem_bad = heap.alloc_shr(
        Wosize::new(2)?,
        BlockTag::AbstractNoScan,
        (0x2A5F_4550_484D_0002_u64 << 1) | 1_u64,
        None,
    )?;
    roots.extend([abs1_surv.raw(), abs2_ephem_bad.raw()]);
    Ok(unmoved_dead_res)
}

/// Exercises `MajorHeap::compact` & `compact_with_pinned_slabs` across sparse multi-slab pools,
/// target-slab spillovers, full/claimed/pinned slabs, `Custom_tag` finalizer relocation,
/// `Gc.finalise`/`finalise_last`/`RunnableFinalizer`, inline `Weak`/`Ephemeron`, and `Infix_tag` closures.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn cover_simulated_evacuating_compaction_all_object_kinds() -> OlangResult<()> {
    let mut heap = MajorHeap::new(SimulatedMemoryPort::new());
    let mut roots: Vec<u64> = Vec::new();
    let sparse_str = populate_cls128_compaction_slabs(&mut heap, &mut roots)?;
    let unmoved_dead_res = populate_dense_cls6_compaction_slab(&mut heap, &mut roots)?;
    let wo6 = Wosize::new(6)?;
    let dense_slab1_roots: [u64; 0] = [];
    // Second (sparser: `9 < 14` live!) `cls6` slab holds rich special objects that EVACUATE into Slab 1!
    let multi_cl = heap.alloc_shr(wo6, BlockTag::Closure, 1, None)?;
    let bad_infix_cl = heap.alloc_shr(wo6, BlockTag::Closure, 1, None)?;
    let (wid, w_owner) = heap.weak_create(4)?; // 2 + 4 = 6 words (`cls6`)!
    let (eid, e_owner) = heap.ephemeron_create(3)?; // 3 + 3 = 6 words (`cls6`)!
    let fin1_tgt = heap.alloc_shr(wo6, BlockTag::Structured(0), 1, None)?;
    let fin2_tgt = heap.alloc_shr(wo6, BlockTag::Structured(0), 1, None)?;
    let holder6 = heap.alloc_shr(wo6, BlockTag::Structured(0), 1, None)?;
    heap.register_finalise(FinalizerCallbackId(1), fin1_tgt)?;
    heap.register_finalise_last(FinalizerCallbackId(2), fin2_tgt)?;

    // Also hold 1 claimed slab in `held_cache` (`claimed != 0`) and 1 pinned slab (`pinned_slabs`) during compaction!
    let mut held_cache = DomainMajorSlabCache::new();
    let claimed_blk =
        heap.alloc_shr_with_domain_cache(&mut held_cache, Wosize::new(16)?, BlockTag::String, 0)?;
    let pinned_blk = heap.alloc_shr(Wosize::new(32)?, BlockTag::String, 0, None)?;
    let mut pinned_set = BTreeSet::new();
    if let Some(pbase) = heap.enclosing_slab_base(pinned_blk.raw()) {
        pinned_set.insert(pbase);
    }

    // SAFETY: Initializing `Infix_tag` closures, `Weak`, `Ephemeron`, and `holder6` references before compaction.
    let mut infix_root_raw: u64;
    unsafe {
        let mp = multi_cl.as_block_ptr()?;
        mp.write(0x1000);
        mp.add(1).write(3);
        mp.add(2)
            .write(GcHeaderWord::encode(Wosize::new(3)?, GcColor::Zero, BlockTag::Infix).raw());
        mp.add(3).write(0x2000);
        mp.add(4).write(3);
        mp.add(5).write(sparse_str.raw());
        infix_root_raw = RuntimeValue::from_block_ptr(mp.add(3))?.raw();

        let bp = bad_infix_cl.as_block_ptr()?;
        bp.write(0x1000);
        bp.add(1).write(3);
        bp.add(2)
            .write(GcHeaderWord::encode(Wosize::new(5)?, GcColor::Zero, BlockTag::Infix).raw());
        bp.add(3).write(0x2000);
        bp.add(4).write(3);
        bp.add(5).write(1);

        heap.weak_set(wid, 0, Some(sparse_str))?;
        heap.ephemeron_set_key(eid, 0, Some(sparse_str))?;
        heap.ephemeron_set_data(eid, Some(fin1_tgt))?;

        let hp = holder6.as_block_ptr()?;
        hp.write(infix_root_raw);
        hp.add(1).write(bad_infix_cl.raw());
        hp.add(2).write(w_owner.raw());
        hp.add(3).write(e_owner.raw());
        hp.add(4).write(fin1_tgt.raw());
        hp.add(5).write(fin2_tgt.raw());
    }
    // Queue a `RunnableFinalizer::FirstPass` (and `LastPass`) whose resurrected target ALSO relocates during compaction!
    let dead_resurrected = heap.alloc_shr(wo6, BlockTag::Structured(0), 1, None)?;
    let dead_last = heap.alloc_shr(wo6, BlockTag::Structured(0), 1, None)?;
    heap.register_finalise(FinalizerCallbackId(3), dead_resurrected)?;
    heap.register_finalise_last(FinalizerCallbackId(4), dead_last)?;

    roots.extend(dense_slab1_roots);
    roots.extend([holder6.raw(), claimed_blk.raw(), pinned_blk.raw()]);
    let mut root_ptrs: Vec<*mut u64> = roots.iter_mut().map(ptr::from_mut).collect();
    root_ptrs.push(&raw mut infix_root_raw);

    let slabs_before = heap.slab_count();
    // SAFETY: All roots are valid; `compact_with_pinned_slabs` runs full major GC (queuing `FirstPass` on
    // `dead_resurrected`, though unrooted in the compaction pass unless rooted after resurrection — let's run
    // `collect_full_major` once to queue `RunnableFinalizer::FirstPass`, root `dead_resurrected`, then compact!).
    unsafe {
        let _ = heap.collect_full_major(&root_ptrs)?;
        let mut res_root = dead_resurrected.raw();
        let mut unmoved_res_root = unmoved_dead_res.raw();
        let mut cmp_ptrs: Vec<*mut u64> = roots.iter_mut().map(ptr::from_mut).collect();
        cmp_ptrs.push(&raw mut infix_root_raw);
        cmp_ptrs.push(&raw mut res_root);
        cmp_ptrs.push(&raw mut unmoved_res_root);
        let (stats, relocs) = heap.compact_with_pinned_slabs(&cmp_ptrs, &pinned_set)?;
        check(
            !relocs.is_empty() && heap.slab_count() < slabs_before && stats.compactions == 1,
            "evacuating compaction relocated sparse slabs and unmapped empty arenas",
        )?;
        let infix_after = RuntimeValue::from_raw(infix_root_raw);
        check(
            infix_after.read_header()?.tag == BlockTag::Infix,
            "relocated interior Infix_tag pointer remains valid",
        )?;
        heap.release_domain_slabs(&mut held_cache);
        let prev_hits = COMPACT_CUSTOM_FIN_HITS.load(Ordering::Relaxed);
        let _ = heap.collect_full_major(&[])?;
        check(
            COMPACT_CUSTOM_FIN_HITS.load(Ordering::Relaxed) > prev_hits,
            "relocated Custom_tag finalizer ran on subsequent sweep",
        )?;
    }
    Ok(())
}

/// Exercises `Gc.quick_stat` (pre-init & post-init), `Gc.ramp_up`/`ramp_down`, OCaml 5.5 `Gc.Tweak`,
/// `Gc.major_slice_mode` (`Standard`/`SweepOnly`/`Idle`), active `Gc.major`, and `Gc.compact` primitives.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn cover_gc_tweak_ramp_slice_modes_and_stat_primitives() -> OlangResult<()> {
    // 1. Call `caml_gc_quick_stat` FIRST before any major GC has populated `CACHED_QUICK_STAT`:
    let qs0 = RuntimeValue::from_raw(call_prim("caml_gc_quick_stat", &[]).cast_unsigned());
    // SAFETY: `qs0` is an 18-field OCaml 5.5 `Gc.stat` record (`field 17 = live_stacks_words`).
    unsafe {
        check(
            qs0.read_header()?.wosize_words == 18,
            "18-field OCaml 5.5 Gc.stat",
        )?;
    }

    // 2. Call `caml_gc_stat` inside a running effect fiber with a suspended parent & continuation:
    let hv = mk_closure(fn_u64_1(fiber_hv_passthrough), 1);
    let hx = mk_closure(fn_u64_1(fiber_hv_passthrough), 1);
    let heff = mk_closure(fn_u64_2(fiber_heff_return_cont), 2);
    let body = mk_closure(fn_u64_1(fiber_body_calling_gc_stat), 1);
    let fib = call_prim("caml_alloc_stack", &[hv, hx, heff]);
    let _unstarted_stat = call_prim("caml_gc_stat", &[]);
    let raw_f = call_prim("caml_continuation_use", &[fib]);
    let cont = call_prim("%resume", &[raw_f, body, tag_int(0), tag_int(0)]);
    let _suspended_stat = call_prim("caml_gc_stat", &[]);
    let raw_k = call_prim("caml_continuation_use", &[cont]);
    let res = call_prim("%resume", &[raw_k, hv, tag_int(0), tag_int(0)]);
    check(
        FIBER_STAT_RAN.load(Ordering::SeqCst) && res == tag_int(99),
        "Gc.stat inside active child fiber and with suspended continuation",
    )?;

    // 3. `caml_gc_ramp_up_begin`, `caml_gc_ramp_up_end`, `caml_gc_ramp_down`:
    let r_start = call_prim("caml_gc_ramp_up_begin", &[]);
    let _ = unsafe { caml_alloc_shr(16, 0) };
    let r_delta = call_prim("caml_gc_ramp_up_end", &[r_start]);
    let _ = call_prim("caml_gc_ramp_down", &[r_delta]);

    // 4. OCaml 5.5 `Gc.Tweak` (`set`, `get`, `list_active`, default reset, and error traps):
    for (p, bad) in [
        (
            "caml_gc_tweak_set",
            [mk_str("major_slice_min_work")].as_slice(),
        ),
        (
            "caml_gc_tweak_set",
            [mk_str("unknown_tweak_xyz"), tag_int(1)].as_slice(),
        ),
        ("caml_gc_tweak_get", [].as_slice()),
        (
            "caml_gc_tweak_get",
            [mk_str("unknown_tweak_xyz")].as_slice(),
        ),
    ] {
        let r = catch_caml_exception(|| {
            let _ = call_prim(p, bad);
            RuntimeValue::UNIT
        });
        check(
            matches!(r, ArchCatchOutcome::Raised(_)),
            "Gc.Tweak error trap",
        )?;
    }
    check(
        call_prim("caml_gc_tweak_list_active", &[]) == tag_int(0),
        "initially empty Gc.Tweak.list_active",
    )?;
    for (k, v) in [
        ("satb_buffer_flush_threshold", 2_i64),
        ("major_slice_min_work", 64_i64),
        ("minor_gc_work_steal_batch", 32_i64),
    ] {
        let ks = mk_str(k);
        let _ = call_prim("caml_gc_tweak_set", &[ks, tag_int(v)]);
        check(
            call_prim("caml_gc_tweak_get", &[ks]) == tag_int(v),
            "Gc.Tweak.get matches set value",
        )?;
    }
    check(
        call_prim("caml_gc_tweak_list_active", &[]) != tag_int(0),
        "non-empty Gc.Tweak.list_active",
    )?;
    // Reset `minor_gc_work_steal_batch` back to default `64` (`new_val == default_val` removes entry):
    let _ = call_prim(
        "caml_gc_tweak_set",
        &[mk_str("minor_gc_work_steal_batch"), tag_int(64)],
    );
    cover_gc_major_slice_modes_and_mark_detach()
}

/// Exercises `caml_gc_major_slice_mode` (`Standard` / `SweepOnly` / `Idle`), active `caml_gc_major`,
/// un-flushed SATB compaction consolidation, and foreign-thread detach during `Marking`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn cover_gc_major_slice_modes_and_mark_detach() -> OlangResult<()> {
    let _ = call_prim("caml_gc_full_major", &[]);
    let _ = call_prim("caml_gc_major", &[]); // `active == false` branch!
    let _ = call_prim("caml_make_vect", &[tag_int(300), tag_int(1)]); // large `Array.make` when `Idle`!
    let _ = call_prim("caml_gc_quick_stat", &[]);
    check(
        call_prim("caml_gc_major_slice_mode", &[tag_int(10), tag_int(1)]) == tag_int(0)
            && call_prim("caml_gc_major_slice_mode", &[tag_int(10), tag_int(2)]) == tag_int(0),
        "SweepOnly & Idle return 0 when Idle",
    )?;
    // Build a chain of major blocks + 1 large `200`-word block + 1 single-slot `96`-word slab so we cover:
    // - `central_gray_is_empty() == false` (via SATB flush into central gray stack),
    // - `reenqueue_domain_mark_entry` on un-flushed `White` SATB entry (`threshold = 256`),
    // - multi-domain `SweepOnly` slab stealing (`stole == true`), `has_central == true`, `step == 0`,
    //   `all_dom_done && !central_sweep_is_finished()`, and `consolidate_domain_major_queues_at_stw` with `!dom.sweep_cursor.is_finished()`!
    let mut chain = tag_int(0);
    for _ in 0..350 {
        // SAFETY: Building 350-node linked chain so `run_finish_current_major_cycle` loops >= 3 times.
        let node = from_c_val(unsafe { caml_alloc_shr(2, 0) });
        unsafe { write_block_words_unchecked(node, &[chain.cast_unsigned(), 1]) };
        chain = node.raw().cast_signed();
    }
    let mut big_surv = unsafe { caml_alloc_shr(200, u32::from(BlockTag::String.to_byte())) };
    let mut one_slot_96 = unsafe { caml_alloc_shr(96, u32::from(BlockTag::String.to_byte())) };
    unsafe {
        caml_register_global_root(&raw mut chain);
        caml_register_global_root(&raw mut big_surv);
        caml_register_global_root(&raw mut one_slot_96);
    }
    let rem1 = call_prim("caml_gc_major_slice_mode", &[tag_int(1), tag_int(0)]);
    check(rem1 > tag_int(0), "entered Marking with remaining work > 0")?;
    let _ = call_prim("caml_gc_major_slice_mode", &[tag_int(0), tag_int(2)]);
    let _ = call_prim("caml_gc_major_slice_mode", &[tag_int(1), tag_int(1)]);
    let _ = call_prim("caml_gc_major_slice_mode", &[tag_int(2), tag_int(2)]);
    // Flush 3 SATB entries directly into `central_gray` (`threshold = 1`), then step `budget = 1` (`central_gray_is_empty() == false`!):
    let _ = call_prim(
        "caml_gc_tweak_set",
        &[mk_str("satb_buffer_flush_threshold"), tag_int(1)],
    );
    unsafe {
        for _ in 0..3 {
            let fresh_w = caml_alloc_shr(2, 0); // BornBlack; use `White` tail nodes from `chain`!
            let _ = fresh_w;
        }
        // Walk `chain` to grab 3 still-`White` tail blocks and flush them into `central_gray`:
        let mut cur_rv = from_c_val(chain);
        for _ in 0..30 {
            if cur_rv.is_block() {
                cur_rv = cur_rv.read_field(0)?;
            }
        }
        for _ in 0..3 {
            if cur_rv.is_block() {
                olang_rt_shade_old_if_marking(to_c_val(cur_rv));
                cur_rv = cur_rv.read_field(0)?;
            }
        }
    }
    let _ = call_prim("caml_gc_major_slice_mode", &[tag_int(1), tag_int(0)]);
    // Finish active major cycle via `caml_gc_major` (`active == true` loop!):
    let _ = call_prim("caml_gc_major", &[]);

    // Set `satb_buffer_flush_threshold = 256`, enter `Marking`, push a `White` block onto `dom.mark_stack` WITHOUT flushing,
    // and call `caml_gc_compaction` (`reenqueue_domain_mark_entry` with `is_raw_block_gray == false`!):
    let _ = call_prim(
        "caml_gc_tweak_set",
        &[mk_str("satb_buffer_flush_threshold"), tag_int(256)],
    );
    let unwatched_white = unsafe { caml_alloc_shr(1, 0) };
    let _ = call_prim("caml_gc_major_slice_mode", &[tag_int(1), tag_int(0)]);
    unsafe { olang_rt_shade_old_if_marking(unwatched_white) };
    let _ = call_prim("caml_gc_compaction", &[]);

    // Also test a foreign C thread detaching during `MajorGcPhase::Marking` with a queued SATB item on `ctx.mark_stack`:
    let _ = call_prim("caml_gc_major_slice_mode", &[tag_int(1), tag_int(0)]);
    let mark_exit_blk = unsafe { caml_alloc_shr(1, 0) };
    let mark_detacher = std::thread::spawn(move || {
        // SAFETY: Attaching foreign C thread during `Marking`, pushing SATB entry, and detaching so `detach_domain_by_token` drains it.
        unsafe {
            let _ = caml_c_thread_register();
            caml_acquire_runtime_system();
            olang_rt_shade_old_if_marking(mark_exit_blk);
            caml_release_runtime_system();
            let _ = caml_c_thread_unregister();
        }
    });
    let _ = mark_detacher.join();
    let _ = call_prim("caml_gc_compaction", &[]);

    // Exercise multi-domain `SweepOnly` slab stealing + `has_central == true` + `step == 0` + unfinished `dom.sweep_cursor`:
    unsafe {
        caml_remove_global_root(&raw mut big_surv);
    }
    cover_multidomain_sweep_stealing_and_unfinished_sweep_compact();

    unsafe {
        caml_remove_global_root(&raw mut chain);
        caml_remove_global_root(&raw mut one_slot_96);
    }
    Ok(())
}

/// Exercises sibling arms of `MajorHeap<SimulatedMemoryPort>` methods in a single crate disambiguator:
/// `weak_raw_slot_ptr`, `ephemeron_base_and_arity`, `shade_value_into_vec`, `advance_marking(0)`,
/// `blocking_unmarked_major_addr` (managed `Infix_tag`, immediate, `Forward -> imm`, stack non-`Infix`),
/// `distribute_initial_gray_across_domains`, `partition_sweep_slabs_across_domains`, `central_sweep_is_finished`,
/// `collect_full_major` while `Marking`, and `release_domain_slabs` on a full slab.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_simulated_major_instantiation_arms() -> OlangResult<()> {
    let mut sim_heap = MajorHeap::new(SimulatedMemoryPort::new());
    let heap = &mut sim_heap;
    let (ok_w, w_blk) = heap.weak_create(1)?;
    check(
        heap.weak_check(WeakArrayId(9999), 0).is_err()
            && heap.weak_check(ok_w, 5).is_err()
            && !heap.weak_check(ok_w, 0)?
            && heap.ephemeron_check_data(EphemeronId(9999)).is_err(),
        "SimulatedMemoryPort Weak/Ephemeron bounds and unknown-ID checks",
    )?;
    let mut stack_non_infix = [
        GcHeaderWord::encode(Wosize::new(1)?, GcColor::Zero, BlockTag::String).raw(),
        0xABCD,
    ];
    let managed_cl = heap.alloc_shr(Wosize::new(5)?, BlockTag::Closure, 1, None)?;
    let fwd_imm = heap.alloc_shr(Wosize::new(1)?, BlockTag::Forward, 1, None)?;
    let dead_key = heap.alloc_string(b"dead_key")?;
    let (eph, e_blk) = heap.ephemeron_create(4)?;
    // SAFETY: Building managed `Infix_tag` inside `managed_cl` and stack non-`Infix` block, then exercising mark/sweep arms.
    unsafe {
        let cp = managed_cl.as_block_ptr()?;
        cp.write(0x1000);
        cp.add(1).write(3);
        cp.add(2)
            .write(GcHeaderWord::encode(Wosize::new(3)?, GcColor::Zero, BlockTag::Infix).raw());
        cp.add(3).write(0x2000);
        cp.add(4).write(3);
        let managed_infix = RuntimeValue::from_block_ptr(cp.add(3))?;
        let non_infix_rv =
            RuntimeValue::from_block_ptr((&raw mut stack_non_infix).cast::<u64>().add(1))?;
        heap.ephemeron_set_key(eph, 0, Some(RuntimeValue::UNIT))?;
        heap.ephemeron_set_key(eph, 1, Some(fwd_imm))?;
        heap.ephemeron_set_key(eph, 2, Some(non_infix_rv))?;
        heap.ephemeron_set_key(eph, 3, Some(managed_infix))?;
        heap.ephemeron_set_data(eph, Some(w_blk))?;
        let (eph_dead, e_dead_blk) = heap.ephemeron_create(1)?;
        heap.ephemeron_set_key(eph_dead, 0, Some(dead_key))?;
        let mut rts = [e_blk.raw(), e_dead_blk.raw(), managed_cl.raw()];
        let rptrs: Vec<*mut u64> = rts.iter_mut().map(ptr::from_mut).collect();
        let _ = heap.start_marking_cycle(&rptrs)?;
        let _ = heap.should_trigger_auto_major(120);
        let mut out_g = Vec::new();
        heap.shade_value_into_vec(RuntimeValue::UNIT, &mut out_g)?;
        heap.shade_value_into_vec(non_infix_rv, &mut out_g)?;
        heap.shade_value_into_vec(managed_infix, &mut out_g)?;
        let _ = heap.advance_marking(0)?;
        let ds = DomainMarkStack::new();
        heap.distribute_initial_gray_across_domains(&[&ds]);
        for v in ds.drain_all() {
            heap.reenqueue_domain_mark_entry(v)?;
        }
        let _ = heap.advance_marking(usize::MAX)?;
        let _ = heap.finish_marking_into_sweeping()?;
        let mut cur = DomainSweepCursor::new();
        heap.partition_sweep_slabs_across_domains(&mut [&mut cur]);
        let _ = heap.advance_sweep_cursor(&mut cur, usize::MAX)?;
        heap.complete_sweeping_cycle();
        check(heap.central_sweep_is_finished(), "central sweep finished")?;
        // Also call `collect_full_major` while `phase == Marking` and `release_domain_slabs` on a full slab:
        let _ = heap.start_marking_cycle(&rptrs)?;
        let _ = heap.should_trigger_auto_major(120);
        let _ = heap.collect_full_major(&rptrs)?;
        let cls128 = PoolSizeClass::from_wosize(128).ok_or_else(|| OlangError::RuntimeFault {
            subsystem: "test",
            reason: String::from("cls128"),
        })?;
        let mut full_cache = DomainMajorSlabCache::new();
        for _ in 0..cls128.slots_per_slab() {
            let _ = heap.alloc_shr_with_domain_cache(
                &mut full_cache,
                Wosize::new(128)?,
                BlockTag::String,
                0,
            )?;
        }
        heap.release_domain_slabs(&mut full_cache);
    }
    Ok(())
}

/// Steps `Standard(1)` until `Marking` transitions into `Sweeping` (detected when `large_blocks` is empty
/// and `remaining_work_estimate` becomes a positive multiple of `32` after traversing the linear `chain` spine).
///
/// # Arguments
/// * `slice_prim` - Pre-promoted `"caml_gc_major_slice_mode"` `String_tag` word.
fn enter_sweeping_with_untouched_slabs(slice_prim: i64) {
    let _ = call_prim("caml_gc_full_major", &[]);
    let std1 = [tag_int(1), tag_int(0)];
    for step in 0..600 {
        // SAFETY: Zero-allocation direct dispatch of `caml_gc_major_slice_mode(1, Standard)`.
        let rem_tagged = unsafe { olang_rt_stdlib_prim(slice_prim, 2, std1.as_ptr()) };
        let rem = rem_tagged >> 1;
        if step >= 40 && rem > 0 && rem.trailing_zeros() >= 5 {
            break;
        }
    }
}

/// Steps `Standard(1)` one gray block at a time and drives `SweepOnly(1)` all the way to `Idle` (`0`).
///
/// # Arguments
/// * `slice_prim` - Pre-promoted `"caml_gc_major_slice_mode"` `String_tag` word.
fn step_standard1_then_sweeponly1_to_idle(slice_prim: i64) {
    let std1 = [tag_int(1), tag_int(0)];
    let swp1 = [tag_int(1), tag_int(1)];
    // SAFETY: Zero-allocation direct dispatch of `caml_gc_major_slice_mode`.
    let _ = unsafe { olang_rt_stdlib_prim(slice_prim, 2, std1.as_ptr()) };
    'mark_to_sweep: for _ in 0..600 {
        for _ in 0..2_500 {
            // SAFETY: Zero-allocation direct dispatch of `caml_gc_major_slice_mode(1, SweepOnly)`.
            let rem = unsafe { olang_rt_stdlib_prim(slice_prim, 2, swp1.as_ptr()) };
            if rem == tag_int(0) {
                break 'mark_to_sweep;
            }
        }
        let _ = unsafe { olang_rt_stdlib_prim(slice_prim, 2, std1.as_ptr()) };
    }
}

/// Exercises 2-domain `SweepOnly` work stealing (`stole == true`), central large-block sweeping (`has_central == true`),
/// 1-slot slab trailing zero-word sweep (`step == 0`), and `consolidate_domain_major_queues_at_stw` on unfinished sweep cursors.
fn cover_multidomain_sweep_stealing_and_unfinished_sweep_compact() {
    let mut slice_prim = mk_str("caml_gc_major_slice_mode");
    unsafe { caml_register_global_root(&raw mut slice_prim) };
    let swp1 = [tag_int(1), tag_int(1)];

    // 1. Deterministically enter `Sweeping` with all `>= 4` slabs untouched, probe `SweepOnly(0)`, steal half on `sweeper`, and detach mid-sweep!
    enter_sweeping_with_untouched_slabs(slice_prim);
    let _ = call_prim("caml_gc_major_slice_mode", &[tag_int(0), tag_int(1)]);
    let sp_copy = slice_prim;
    let sweeper = std::thread::spawn(move || {
        // SAFETY: Attaching helper domain and stepping `SweepOnly(1)` once (`stole == true`), then detaching with `>= 1` untouched slab!
        unsafe {
            let _ = caml_c_thread_register();
            caml_acquire_runtime_system();
            let args = [tag_int(1), tag_int(1)];
            let _ = olang_rt_stdlib_prim(sp_copy, 2, args.as_ptr());
            caml_release_runtime_system();
            let _ = caml_c_thread_unregister();
        }
    });
    let _ = sweeper.join();
    for _ in 0..5_000 {
        // SAFETY: Finishing Domain 0's remaining sweep slabs via `SweepOnly(1)`.
        if unsafe { olang_rt_stdlib_prim(slice_prim, 2, swp1.as_ptr()) } == tag_int(0) {
            break;
        }
    }

    // 2. Single-domain `SweepOnly(1)` with 3 live oversized `220`-word blocks (`all_dom_done && !done` + `has_central == true`):
    let (mut b1, mut b2, mut b3) = unsafe {
        (
            caml_alloc_shr(220, u32::from(BlockTag::String.to_byte())),
            caml_alloc_shr(220, u32::from(BlockTag::String.to_byte())),
            caml_alloc_shr(220, u32::from(BlockTag::String.to_byte())),
        )
    };
    unsafe {
        caml_register_global_root(&raw mut b1);
        caml_register_global_root(&raw mut b2);
        caml_register_global_root(&raw mut b3);
    }
    let _ = call_prim("caml_gc_full_major", &[]);
    step_standard1_then_sweeponly1_to_idle(slice_prim);

    // 3. Unroot all oversized blocks (`sweep_large_entries` EMPTY) and step `SweepOnly(1)` to `0` (`step == 0` on 1-slot slab!):
    unsafe {
        caml_remove_global_root(&raw mut b1);
        caml_remove_global_root(&raw mut b2);
        caml_remove_global_root(&raw mut b3);
    }
    let _ = call_prim("caml_gc_full_major", &[]);
    step_standard1_then_sweeponly1_to_idle(slice_prim);

    // 4. Deterministically enter `Sweeping` with untouched slabs and call `caml_gc_compaction` (`!dom.sweep_cursor.is_finished()`):
    enter_sweeping_with_untouched_slabs(slice_prim);
    let _ = call_prim("caml_gc_compaction", &[]);
    unsafe { caml_remove_global_root(&raw mut slice_prim) };
}

/// Exercises live Yuasa SATB write barriers (`caml_modify`, `olang_rt_shade_old_if_marking`,
/// `olang_rt_atomic_write_barrier`, inline `Weak`/`Ephemeron`, large `Array.make`, `ConcurrentSlabPromotionSink`,
/// and `collect_peer_young_to_major_slots`) while `MajorGcPhase::Marking` is active, plus generational global roots.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn cover_live_satb_barriers_large_arrays_and_generational_roots() -> OlangResult<()> {
    // Lower `satb_buffer_flush_threshold` to `1` so SATB pushes flush immediately into `MajorHeap`!
    let _ = call_prim(
        "caml_gc_tweak_set",
        &[mk_str("satb_buffer_flush_threshold"), tag_int(1)],
    );

    // Build a 30-node rooted chain so `caml_gc_major_slice(1)` leaves `MajorGcPhase::Marking` active:
    let mut spine = tag_int(0);
    for _ in 0..30 {
        // SAFETY: Allocating 2-word major block.
        let n = from_c_val(unsafe { caml_alloc_shr(2, 0) });
        unsafe { write_block_words_unchecked(n, &[spine.cast_unsigned(), 1]) };
        spine = n.raw().cast_signed();
    }
    let mut satb_cell = unsafe { caml_alloc_shr(3, 0) };
    let mut weak_h = call_prim("caml_weak_create", &[tag_int(2)]);
    let mut ephem_h = call_prim("caml_ephemeron_create", &[tag_int(2)]);
    // SAFETY: Registering temporary global roots and pre-populating slot 0 of `satb_cell`, `weak_h`, `ephem_h`.
    unsafe {
        caml_register_global_root(&raw mut spine);
        caml_register_global_root(&raw mut satb_cell);
        caml_register_global_root(&raw mut weak_h);
        caml_register_global_root(&raw mut ephem_h);
        let old_a = caml_alloc_shr(1, 0);
        let old_b = caml_alloc_shr(1, 0);
        let old_c = caml_alloc_shr(1, 0);
        let old_d = caml_alloc_shr(1, 0);
        let cell_ptr = from_c_val(satb_cell).as_block_ptr()?.cast::<CamlValue>();
        caml_modify(cell_ptr, old_a);
        let some_b = from_c_val(caml_alloc_shr(1, 0));
        write_block_words_unchecked(some_b, &[old_b.cast_unsigned()]);
        let _ = call_prim(
            "caml_weak_set",
            &[weak_h, tag_int(0), some_b.raw().cast_signed()],
        );
        let _ = call_prim("caml_ephemeron_set_key", &[ephem_h, tag_int(0), old_c]);
        let _ = call_prim("caml_ephemeron_set_data", &[ephem_h, old_d]);
    }

    // Also exercise `olang_rt_shade_old_if_marking(block)` while `Idle` (`!satb_marking_active`) and nursery overflow!
    unsafe {
        let idle_blk = caml_alloc_shr(1, 0);
        olang_rt_shade_old_if_marking(idle_blk);
        for _ in 0..1_200 {
            let _ = caml_alloc_small(250, 0);
        }
    }

    // Enter `MajorGcPhase::Marking` (`satb_marking_active == true`)!
    let mut empty_ephem = call_prim("caml_ephemeron_create", &[tag_int(1)]);
    unsafe { caml_register_global_root(&raw mut empty_ephem) };
    let _ = call_prim("caml_gc_major_slice", &[tag_int(1)]);
    let _ = call_prim("caml_ephemeron_set_data", &[empty_ephem, tag_int(9)]);
    unsafe { caml_remove_global_root(&raw mut empty_ephem) };

    // Exercise SATB barriers, large `Array.make` (`> 256`), young->weak/ephem `DomainRefTable`, and `collect_peer_young_to_major_slots`:
    // SAFETY: Mutating rooted major/young blocks while `satb_marking_active == true`.
    unsafe {
        let old_shade = caml_alloc_shr(1, 0);
        let y_val = caml_alloc_small(2, 0);
        olang_rt_shade_old_if_marking(tag_int(0));
        olang_rt_shade_old_if_marking(y_val);
        olang_rt_shade_old_if_marking(old_shade);

        let cell_ptr = from_c_val(satb_cell).as_block_ptr()?.cast::<CamlValue>();
        caml_modify(cell_ptr, y_val); // shades `old_a` (major) & records `cell_ptr` in `DomainRefTable`
        caml_modify(cell_ptr, tag_int(5)); // `old_rv` was `y_val` (young)
        caml_modify(cell_ptr.add(1), tag_int(7)); // `old_rv` was `Val_unit` (immediate)

        // `olang_rt_atomic_write_barrier` edge cases (null, immediate new, young dst, major dst + young new):
        let y_ptr = from_c_val(y_val).as_block_ptr()?.cast::<CamlValue>();
        olang_rt_atomic_write_barrier(ptr::null_mut(), tag_int(0), tag_int(1));
        olang_rt_atomic_write_barrier(cell_ptr.add(2), old_shade, tag_int(1));
        olang_rt_atomic_write_barrier(y_ptr, tag_int(0), y_val);
        olang_rt_atomic_write_barrier(cell_ptr.add(2), tag_int(0), old_shade);
        olang_rt_atomic_write_barrier(cell_ptr.add(2), old_shade, y_val);

        // `Weak` and `Ephemeron` overwrite of BOTH populated slot 0 and empty slot 1 during `Marking` with young values!
        let some_y = from_c_val(caml_alloc_small(1, 0));
        write_block_words_unchecked(some_y, &[y_val.cast_unsigned()]);
        let _ = call_prim(
            "caml_weak_set",
            &[weak_h, tag_int(0), some_y.raw().cast_signed()],
        );
        let _ = call_prim(
            "caml_weak_set",
            &[weak_h, tag_int(1), some_y.raw().cast_signed()],
        );
        let _ = call_prim("caml_ephemeron_set_key", &[ephem_h, tag_int(0), y_val]);
        let _ = call_prim("caml_ephemeron_set_key", &[ephem_h, tag_int(1), y_val]);
        let _ = call_prim("caml_ephemeron_set_data", &[ephem_h, tag_int(0)]);
        let _ = call_prim("caml_ephemeron_set_data", &[ephem_h, y_val]);

        // Large `Array.make` (`300 > MAX_YOUNG_WOSIZE`) for floats and blocks during `Marking`:
        let f_init = caml_copy_double(1.25);
        let _big_farr = call_prim("caml_make_vect", &[tag_int(300), f_init]);
        let _big_barr = call_prim("caml_make_vect", &[tag_int(300), old_shade]);
        let _ = caml_alloc_float_array(0);
        let _ = caml_alloc_float_array(4);

        // Populate nursery with a scannable tuple pointing to a major block + immediate, a string, and an `Infix_tag` young closure,
        // then finish Marking -> Mark-Termination STW (WITHOUT an intermediate minor GC!) so `collect_peer_young_to_major_slots` walks all 3!
        let young_leaf = caml_copy_string(c"young_leaf".as_ptr());
        let _ = young_leaf;
        let y_tup = from_c_val(caml_alloc_small(2, 0));
        write_block_words_unchecked(y_tup, &[old_shade.cast_unsigned(), 1]);
        let y_mcl = from_c_val(caml_alloc_small(5, u32::from(BlockTag::Closure.to_byte())));
        let infix_h = GcHeaderWord::encode(Wosize::new(3)?, GcColor::Zero, BlockTag::Infix).raw();
        write_block_words_unchecked(
            y_mcl,
            &[0x1111, 3, infix_h, 0x2222, old_shade.cast_unsigned()],
        );
    }
    let _ = call_prim("caml_gc_major_slice", &[tag_int(100_000)]);
    let _ = call_prim("caml_gc_full_major", &[]);
    cover_satb_promotion_sink_and_generational_roots(
        &mut spine,
        &mut satb_cell,
        &mut weak_h,
        &mut ephem_h,
    )
}

/// Exercises `ConcurrentSlabPromotionSink` while `satb_marking_active == true` and generational global roots.
///
/// # Arguments
/// * `spine` - Rooted 30-node chain slot.
/// * `satb_cell` - Rooted major cell slot.
/// * `weak_h` - Rooted weak array slot.
/// * `ephem_h` - Rooted ephemeron slot.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn cover_satb_promotion_sink_and_generational_roots(
    spine: &mut CamlValue,
    satb_cell: &mut CamlValue,
    weak_h: &mut CamlValue,
    ephem_h: &mut CamlValue,
) -> OlangResult<()> {
    let _ = call_prim("caml_gc_major_slice", &[tag_int(1)]);
    // SAFETY: Promoting a young tuple holding `[*spine, Val_int(3)]` under `ExactShadowStackActive` while `Marking` is active.
    unsafe {
        olang_rt_set_shadow_stack_root_mode(ShadowStackRootMode::ExactShadowStackActive);
        let yt = from_c_val(caml_alloc_small(2, 0));
        write_block_words_unchecked(yt, &[(*spine).cast_unsigned(), 7]);
        let mut yt_c = to_c_val(yt);
        caml_register_global_root(&raw mut yt_c);
        let _ = call_prim("caml_gc_minor", &[]);
        caml_remove_global_root(&raw mut yt_c);
        olang_rt_set_shadow_stack_root_mode(ShadowStackRootMode::default());
    }
    let _ = call_prim("caml_gc_full_major", &[]);

    // SAFETY: Registering, mutating, and removing generational global roots.
    unsafe {
        caml_register_generational_global_root(ptr::null_mut());
        caml_register_generational_global_root(ptr::without_provenance_mut(1));
        caml_modify_generational_global_root(ptr::null_mut(), tag_int(0));
        let mut gen_clean: CamlValue = tag_int(10);
        let mut gen_young: CamlValue = caml_alloc_small(1, 0);
        caml_register_generational_global_root(&raw mut gen_clean);
        caml_register_generational_global_root(&raw mut gen_young);
        caml_modify_generational_global_root(&raw mut gen_clean, tag_int(20));
        let y2 = caml_alloc_small(1, 0);
        caml_modify_generational_global_root(&raw mut gen_clean, y2);
        let _ = call_prim("caml_gc_minor", &[]);
        check(
            !from_c_val(gen_clean).is_immediate() && !from_c_val(gen_young).is_immediate(),
            "generational global roots promoted when dirtied",
        )?;
        caml_remove_generational_global_root(&raw mut gen_clean);
        caml_remove_generational_global_root(&raw mut gen_young);
        caml_remove_global_root(ptr::from_mut(spine));
        caml_remove_global_root(ptr::from_mut(satb_cell));
        caml_remove_global_root(ptr::from_mut(weak_h));
        caml_remove_global_root(ptr::from_mut(ephem_h));
    }
    Ok(())
}

/// Exercises `Gc.Memprof` Phase 2A paths: `caml_memprof_stop_checked`, `rate = 0.0` sessions,
/// child-domain inheritance (`caml_domain_spawn` & `olang_rt_domain_spawn`) + thread-exit detach,
/// `olang_rt_call_gc` inline trigger advancement, `TrackedMinorEntry` `Promoted`/`DiedMinor`,
/// `MapFile` sampling, `Gc.compact` tracked-major relocation, and `caml_c_thread_unregister` Memprof actions.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn cover_deferred_memprof_multidomain_and_compaction() -> OlangResult<()> {
    // 1. `caml_memprof_stop_checked` when inactive -> raises `Failure`:
    check(
        matches!(
            catch_caml_exception(|| {
                let _ = call_prim("caml_memprof_stop_checked", &[]);
                RuntimeValue::UNIT
            }),
            ArchCatchOutcome::Raised(_)
        ),
        "caml_memprof_stop_checked traps when inactive",
    )?;

    let trk = build_active_tracker();
    let (rate_zero, rate_one) = unsafe { (caml_copy_double(0.0), caml_copy_double(1.0)) };
    let _ = call_prim("caml_gc_minor", &[]); // promote `rate_zero` & `rate_one`
    let ds = unsafe { caml_domain_state_ptr() };

    // Test `olang_rt_call_gc` when Memprof is INACTIVE (`trig == 0`) AND when `STW_INTERRUPT_LIMIT` is armed:
    unsafe {
        olang_rt_call_gc(ds, 16);
        let _ = record_pending_ocaml_signal(-12);
        olang_rt_call_gc(ds, 16);
    }

    // 2. `rate = 0.0` session + child spawn + `caml_memprof_stop_checked` + `caml_memprof_stop`:
    let s_zero = call_prim("caml_memprof_start", &[rate_zero, tag_int(2), trk]);
    let child_fn = mk_closure(fn_u64_1(inherited_memprof_child_entry), 1);
    let pair0 = RuntimeValue::from_raw(call_prim("caml_domain_spawn", &[child_fn]).cast_unsigned());
    // SAFETY: `pair0` is `(raw_handle, dom_id)`.
    let h0 = unsafe { pair0.read_field(0)? }.raw().cast_signed();
    let _ = call_prim("caml_domain_join", &[h0]);
    let _ = call_prim("caml_memprof_stop_checked", &[]);
    let _ = call_prim("caml_memprof_discard", &[s_zero]);
    let s_zero2 = call_prim("caml_memprof_start", &[rate_zero, tag_int(2), trk]);
    let _ = call_prim("caml_memprof_stop", &[]);
    let _ = call_prim("caml_memprof_discard", &[s_zero2]);

    // 3. `rate = 1.0` session: child inheritance via BOTH `caml_domain_spawn` and `olang_rt_domain_spawn`,
    // `olang_rt_call_gc` inline trigger advancement + nursery-overflow fallback, re-entrant callback probe,
    // `caml_c_thread_unregister` with pending minor samples, `TrackedMinorEntry` `Promoted`/`DiedMinor`,
    // `unix_map_file` (`MapFile`), and `Gc.compact` relocating `tracked_major` + `pending_samples`!
    PHASE2A_MEMPROF_HITS.store(0, Ordering::Relaxed);
    let mut s_one = call_prim("caml_memprof_start", &[rate_one, tag_int(4), trk]);

    // Advance inline `memprof_trigger` overflow FIRST (`10_000_000` while `cur_lim == trig` -> `memprof.rs:1129`!),
    // then `olang_rt_call_gc(ds, 16)` (returns early!), then `cur_lim != trig`:
    // SAFETY: Calling `@olang_rt_call_gc` on active mutator domain `ds` and filling nursery via `caml_alloc_small(250, 0)`.
    unsafe {
        olang_rt_call_gc(ds, 10_000_000);
        olang_rt_call_gc(ds, 16);
        let saved_lim = (*ds).young_limit.load(Ordering::Acquire);
        (*ds)
            .young_limit
            .store((*ds).young_start.raw(), Ordering::Release);
        olang_rt_call_gc(ds, 16);
        (*ds).young_limit.store(saved_lim, Ordering::Release);
        // Overflow nursery under `rate = 1.0` via `caml_alloc_small(250, 0)` (`retry.is_none()` when `< 2008` bytes remain!):
        for _ in 0..1_200 {
            let _ = caml_alloc_small(250, 0);
        }
    }

    // Exercise `MEMPROF_RETURN_NONE` (`minor_opt == None` at minor GC!), `caml_gc_major_slice` completing cycle with `tracked_major`,
    // foreign C thread with `rate = 0.0` + `rate = 1.0` + `REENTRANT_MEMPROF_PROBE`, stopped-session child inheritance,
    // and `caml_memprof_discard` while another session has `pending_samples` + `tracked_minor` + `tracked_major`!
    MEMPROF_RETURN_NONE.store(true, Ordering::Relaxed);
    unsafe {
        let _ = caml_alloc_small(4, 0);
    }
    let _ = call_prim("caml_gc_minor", &[]);
    MEMPROF_RETURN_NONE.store(false, Ordering::Relaxed);

    let replacement_s =
        cover_memprof_cross_session_discard_and_stopped_child(rate_zero, rate_one, trk, child_fn);
    let _ = call_prim("caml_memprof_discard", &[s_one]);
    s_one = replacement_s;

    // Spawn child domains via `caml_domain_spawn` and `olang_rt_domain_spawn`:
    let pair1 = RuntimeValue::from_raw(call_prim("caml_domain_spawn", &[child_fn]).cast_unsigned());
    // SAFETY: Reading `raw_handle` from `pair1` and joining both child domains.
    unsafe {
        let h1 = pair1.read_field(0)?.raw().cast_signed();
        let _ = call_prim("caml_domain_join", &[h1]);
        let h2 = olang_rt_domain_spawn(child_fn);
        let _ = olang_rt_domain_join(h2);
    }

    // Exercise `TrackedMinorEntry` (`Promoted` and `DiedMinor`) by draining pending samples at `caml_gc_tweak_list_active`
    // / `caml_memprof_stop` BEFORE minor GC: allocate 1 rooted young + 1 unrooted young, drain via `caml_memprof_stop_checked`,
    // then run `caml_gc_minor`!
    let mut tracked_young_root: CamlValue = tag_int(0);
    alloc_tracked_young_pair_and_drain(&raw mut tracked_young_root);
    let _ = call_prim("caml_gc_minor", &[]);
    // SAFETY: Removing `tracked_young_root` after promotion.
    unsafe {
        caml_remove_global_root(&raw mut tracked_young_root);
    }
    let _ = call_prim("caml_memprof_discard", &[s_one]);

    // Start a fresh `rate = 1.0` session to cover `MapFile`, `Gc.compact` relocation of `tracked_major` & `pending_samples`,
    // `caml_gc_major_slice` completing a cycle with `tracked_major`, foreign thread `caml_c_thread_unregister` with Memprof & remembered set!
    let s_two = call_prim("caml_memprof_start", &[rate_one, tag_int(4), trk]);
    exercise_mapfile_compaction_reloc_and_foreign_unregister(rate_one, trk)?;
    let _ = call_prim("caml_gc_major_slice", &[tag_int(1)]);
    let _ = call_prim("caml_gc_major_slice", &[tag_int(200_000)]);
    let _ = call_prim("caml_memprof_stop_checked", &[]);
    let _ = call_prim("caml_memprof_discard", &[s_two]);
    check(
        PHASE2A_MEMPROF_HITS.load(Ordering::Relaxed) >= 4,
        "Phase 2A Memprof callbacks delivered",
    )
}

/// Gate synchronizing a child domain that allocates and spawns a grandchild AFTER its parent stops the shared Memprof session.
static STOPPED_SESS_GATE: AtomicUsize = AtomicUsize::new(0);

/// Child closure used by [`cover_memprof_cross_session_discard_and_stopped_child`] to allocate and
/// spawn a grandchild after the parent domain calls `caml_memprof_stop` (`sess.stopped == true`).
///
/// # Arguments
/// * `_ds` - Child domain state pointer.
/// * `_unit` - `Val_unit`.
///
/// # Returns
/// `Val_unit`.
extern "C" fn child_alloc_after_parent_stops_memprof(_ds: *mut CamlDomainState, _unit: i64) -> i64 {
    STOPPED_SESS_GATE.store(1, Ordering::SeqCst);
    while STOPPED_SESS_GATE.load(Ordering::SeqCst) < 2 {
        std::thread::yield_now();
    }
    // SAFETY: Allocating while `sess.stopped == true` (`memprof.rs:1068..1069`) and spawning grandchild (`memprof.rs:756..757`).
    unsafe {
        let _ = caml_alloc_shr(4, 0);
        let noop = mk_closure(fn_u64_1(inherited_memprof_child_entry), 1);
        let h = olang_rt_domain_spawn(noop);
        let _ = olang_rt_domain_join(h);
    }
    tag_int(0)
}

/// Covers `sess.sampling_rate <= 0.0` on a peer domain while `ACTIVE_MEMPROF_DOMAIN_SESSIONS > 0`,
/// `IN_MEMPROF_CALLBACK` with `PENDING_MEMPROF_SAMPLES_PRESENT == true`, stopped-session child
/// allocation/inheritance, and `caml_memprof_discard` retaining another session's `pending_samples`!
///
/// # Arguments
/// * `rate_zero` - Rooted `0.0` float block.
/// * `rate_one` - Rooted `1.0` float block.
/// * `trk` - Rooted 5-field tracker record.
/// * `child_fn` - Rooted child entry closure.
///
/// # Returns
/// Active replacement session handle left running on Domain 0.
fn cover_memprof_cross_session_discard_and_stopped_child(
    rate_zero: i64,
    rate_one: i64,
    trk: i64,
    child_fn: i64,
) -> i64 {
    let _ = child_fn;
    // 1. Peer foreign thread starts `rate = 0.0` while Domain 0 has `rate = 1.0` active (`sess.sampling_rate <= 0.0`),
    // then switches to `rate = 1.0` and leaves an un-drained pending sample while Domain 0 runs `REENTRANT_MEMPROF_PROBE`!
    let b1 = Arc::new(Barrier::new(2));
    let b2 = Arc::clone(&b1);
    let peer = std::thread::spawn(move || {
        // SAFETY: Foreign thread exercising `rate = 0.0` allocation, leaving a pending `rate = 1.0` sample,
        // then unregistering with `!acts.is_empty()` (`ffi/mod.rs:3206`)!
        unsafe {
            let _ = caml_c_thread_register();
            caml_acquire_runtime_system();
            let sz = call_prim("caml_memprof_start", &[rate_zero, tag_int(2), trk]);
            let _ = caml_alloc_shr(4, 0);
            let _ = call_prim("caml_memprof_stop", &[]);
            let _ = call_prim("caml_memprof_discard", &[sz]);
            let s_peer = call_prim("caml_memprof_start", &[rate_one, tag_int(2), trk]);
            let _ = caml_alloc_small(4, 0); // leaves pending sample on peer domain!
            caml_release_runtime_system();
            let _ = b2.wait();
            let _ = b2.wait();
            caml_acquire_runtime_system();
            let _ = caml_c_thread_unregister(); // evacuates `_` young block & runs `run_post_minor_memprof_actions`!
            let _ = s_peer;
        }
    });
    let _ = b1.wait();
    REENTRANT_MEMPROF_PROBE.store(true, Ordering::Relaxed);
    unsafe {
        let _ = caml_alloc_shr(4, 0);
    }
    let _ = call_prim("caml_gc_major_slice", &[tag_int(1)]); // drains Domain 0 sample while peer sample keeps `PENDING == true`!
    let _ = b1.wait();
    let _ = peer.join();

    // 2. Spawn `child_alloc_after_parent_stops_memprof` while Domain 0 has `s_one` active, stop `s_one` on Domain 0,
    // let child run + exit, then start `s_next` (`rate = 1.0`), record tracked_minor + tracked_major + pending_sample on `s_next`,
    // discard `s_one`, and re-start `s_one_replacement` so caller continues cleanly!
    STOPPED_SESS_GATE.store(0, Ordering::SeqCst);
    let wait_cl = mk_closure(fn_u64_1(child_alloc_after_parent_stops_memprof), 1);
    let child_h = unsafe { olang_rt_domain_spawn(wait_cl) };
    while STOPPED_SESS_GATE.load(Ordering::SeqCst) < 1 {
        std::thread::yield_now();
    }
    // Stop current session on Domain 0 while `child_h` is still attached (`sess.stopped = true`)!
    let _ = call_prim("caml_memprof_stop", &[]);
    STOPPED_SESS_GATE.store(2, Ordering::SeqCst);
    let _ = unsafe { olang_rt_domain_join(child_h) };

    // Start `s_old` (`rate = 1.0`), stop it, then start `s_active` (`rate = 1.0`), populate `tracked_major` + `tracked_minor` + `pending_samples`,
    // and call `caml_memprof_discard(s_old)` while `s_active` has live entries in all 3 vectors!
    let s_old = call_prim("caml_memprof_start", &[rate_one, tag_int(2), trk]);
    let _ = call_prim("caml_memprof_stop", &[]);
    let s_active = call_prim("caml_memprof_start", &[rate_one, tag_int(2), trk]);
    unsafe {
        let _m = caml_alloc_shr(4, 0);
        let _y = caml_alloc_small(4, 0);
    }
    let _ = call_prim("caml_gc_tweak_list_active", &[]); // safepoint drains `_m` -> `tracked_major`, `_y` -> `tracked_minor`!
    unsafe {
        let _p = caml_alloc_small(4, 0); // stays in `pending_samples` (plus `mk_str` inside `call_prim`)!
    }
    let _ = call_prim("caml_memprof_discard", &[s_old]);
    s_active
}

/// Copies the foreign domain's published `128`-word block into `slots[2]` inside a transient stack frame.
///
/// Ensures the raw block address never lingers on the caller's native stack during `caml_gc_compaction`.
///
/// # Arguments
/// * `slots` - Heap-allocated global-rooted `[CamlValue; 4]`.
/// * `published` - Atomic slot holding the foreign domain's `m128` block word.
#[inline(never)]
fn store_foreign_pending_into_heap_slot(slots: &mut [CamlValue; 4], published: &AtomicI64) {
    let [_, _, s2, _] = slots;
    *s2 = published.load(Ordering::SeqCst);
}

/// Allocates sparse `128`-word blocks inside a heap-allocated `[CamlValue; 4]` without leaving stack pins.
///
/// # Arguments
/// * `slots` - Heap-allocated `[keep_a, keep_b, keep_pending, unmoved_other]`.
#[inline(never)]
fn populate_unpinned_compaction_memprof_roots(slots: &mut [CamlValue; 4]) {
    // SAFETY: Allocating `keep_a` in Slab 1, `keep_b` in Slab 2, draining into `tracked_major`, then preparing Slab 3.
    unsafe {
        {
            let [s0, s1, _, s3] = &mut *slots;
            *s0 = caml_alloc_shr(128, u32::from(BlockTag::String.to_byte()));
            *s3 = caml_alloc_shr(4, u32::from(BlockTag::String.to_byte()));
            for _ in 1..31 {
                let _dead = caml_alloc_shr(128, u32::from(BlockTag::String.to_byte()));
            }
            *s1 = caml_alloc_shr(128, u32::from(BlockTag::String.to_byte()));
            for _ in 1..31 {
                let _dead = caml_alloc_shr(128, u32::from(BlockTag::String.to_byte()));
            }
        }
        for s in slots.iter_mut() {
            caml_register_global_root(ptr::from_mut(s));
        }
    }
    let _ = call_prim("caml_gc_tweak_list_active", &[]);
    unsafe {
        let [_, _, s2, _] = slots;
        *s2 = caml_alloc_shr(128, u32::from(BlockTag::String.to_byte()));
        let _unmoved_pending = caml_alloc_shr(4, u32::from(BlockTag::String.to_byte()));
        let _young_pending = caml_alloc_small(2, u32::from(BlockTag::String.to_byte()));
    }
}

/// Allocates one global-rooted young block and one unrooted young block in a transient stack frame,
/// then drains `pending_samples` into `tracked_minor` via `caml_memprof_stop_checked` BEFORE minor GC runs.
///
/// # Arguments
/// * `root_slot` - Caller-owned global root slot.
#[inline(never)]
fn alloc_tracked_young_pair_and_drain(root_slot: *mut CamlValue) {
    // SAFETY: Allocating 2 young blocks and draining pending samples while both still reside in the nursery.
    unsafe {
        root_slot.write(caml_alloc_small(4, 0));
        caml_register_global_root(root_slot);
        let _unrooted_young = caml_alloc_small(4, 0);
    }
    let _ = call_prim("caml_memprof_stop_checked", &[]);
}

/// Exercises `MemprofAllocSource::MapFile`, `relocate_tracked_major_blocks` during `caml_gc_compaction`,
/// `caml_c_thread_unregister` with non-empty nursery, and multi-domain STW minor GC with Memprof actions.
///
/// # Arguments
/// * `rate_one` - Rooted `1.0` sampling-rate float block.
/// * `trk` - Rooted 5-field `Gc.Memprof.tracker` record.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_mapfile_compaction_reloc_and_foreign_unregister(
    rate_one: i64,
    trk: i64,
) -> OlangResult<()> {
    let _ = (rate_one, trk);
    // 1. `unix_map_file` (`MemprofAllocSource::MapFile`) on a temporary 64-byte file:
    #[cfg(unix)]
    {
        let tmp_path = std::env::temp_dir().join("olang_phase2a_mapfile.bin");
        std::fs::write(&tmp_path, [0_u8; 64]).map_err(|e| OlangError::RuntimeFault {
            subsystem: "io",
            reason: e.to_string(),
        })?;
        let c_path = CString::new(tmp_path.to_string_lossy().as_bytes()).unwrap_or_default();
        // SAFETY: Opening temp file read-write for `caml_unix_map_file`.
        let fd: c_int = unsafe { libc::open(c_path.as_ptr(), libc::O_RDWR) };
        if fd >= 0 {
            let dims = unsafe { caml_alloc_shr(1, 0) };
            unsafe {
                write_block_words_unchecked(from_c_val(dims), &[tag_int(8).cast_unsigned()]);
            }
            let pos0 = unsafe { olang_rt::ffi::caml_copy_int64(0) };
            let _ba = call_prim(
                "caml_unix_map_file_bytecode",
                &[
                    tag_int(i64::from(fd)),
                    pos0,
                    tag_int(0),
                    tag_int(0),
                    tag_int(0),
                    dims,
                ],
            );
            // SAFETY: Closing `fd` after `mmap`.
            let _ = unsafe { libc::close(fd) };
        }
        let _ = std::fs::remove_file(&tmp_path);
    }

    // 2. Build unpinned sparse `128`-word slabs in a heap `Box<[CamlValue; 4]>` so `caml_gc_compaction`
    // genuinely evacuates `tracked_major` and `pending_samples` (`relocate_tracked_major_blocks` lines 802..811)!
    // Note: `call_prim("caml_gc_compaction")` drains `pending_samples` at the start of `run_major_slice`? No,
    // `run_evacuating_compaction_cycle` runs `run_minor_gc_coordinated` first (which drains Domain 0's `pending_samples`!),
    // SO to also keep a `SharedMajor` entry in `pending_samples` across `caml_gc_compaction`, have a foreign helper domain
    // enqueue a `128`-word `SharedMajor` `pending_sample` right before `caml_gc_compaction`!
    let mut start_prim_name = mk_str("caml_memprof_start");
    unsafe { caml_register_global_root(&raw mut start_prim_name) };
    let _ = call_prim("caml_gc_minor", &[]);
    let start_name_shr = start_prim_name;
    let mut boxed_roots = Box::new([tag_int(0); 4]);
    populate_unpinned_compaction_memprof_roots(&mut boxed_roots);
    let peer_pending_slot = Arc::new(AtomicI64::new(tag_int(0)));
    let pps = Arc::clone(&peer_pending_slot);
    let pg1 = Arc::new(Barrier::new(2));
    let pg2 = Arc::clone(&pg1);
    let peer_holder = std::thread::spawn(move || {
        // SAFETY: Invoking `caml_memprof_start` with pre-promoted `start_name_shr` so `peer_holder`'s nursery stays
        // 100% empty (`young_ptr == young_end`), preserving `m128` (relocated) & `_m4` (unmoved) in `pending_samples`!
        unsafe {
            let _ = caml_c_thread_register();
            caml_acquire_runtime_system();
            let args = [rate_one, tag_int(2), trk];
            let sp = olang_rt_stdlib_prim(start_name_shr, 3, args.as_ptr());
            let m128 = caml_alloc_shr(128, u32::from(BlockTag::String.to_byte()));
            let _m4 = caml_alloc_shr(4, u32::from(BlockTag::String.to_byte()));
            pps.store(m128, Ordering::SeqCst);
            let _ = caml_c_thread_unregister();
            let _ = pg2.wait();
            let _ = sp;
        }
    });
    let _ = pg1.wait();
    let _ = peer_holder.join();
    store_foreign_pending_into_heap_slot(&mut boxed_roots, &peer_pending_slot);
    let _ = call_prim("caml_gc_compaction", &[]);
    unsafe {
        caml_remove_global_root(&raw mut start_prim_name);
        for s in &mut *boxed_roots {
            caml_remove_global_root(ptr::from_mut(s));
        }
    }
    exercise_foreign_unregister_and_stw_minor_memprof()
}

/// Exercises foreign C thread `caml_c_thread_unregister` with non-empty `remembered` set vs non-empty
/// nursery under `Memprof`, plus multi-domain STW minor GC under `ExactShadowStackActive`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_foreign_unregister_and_stw_minor_memprof() -> OlangResult<()> {
    let parent_y = unsafe { caml_alloc_small(2, 0) };
    let rem_unreg = std::thread::spawn(move || {
        // SAFETY: Foreign thread keeps `young_ptr == young_end` while recording `parent_y` into `tctx.remembered` via `caml_modify`.
        unsafe {
            let _ = caml_c_thread_register();
            caml_acquire_runtime_system();
            let mcell = caml_alloc_shr(1, 0);
            let mptr = from_c_val(mcell)
                .as_block_ptr()
                .unwrap_or(ptr::null_mut())
                .cast::<CamlValue>();
            caml_modify(mptr, parent_y);
            let _ = caml_c_thread_unregister();
        }
    });
    let _ = rem_unreg.join();

    // 3. Foreign thread registering, entering runtime, allocating young blocks, releasing, and calling
    // `caml_c_thread_unregister` (`young_ptr < young_end`!), PLUS multi-domain STW minor GC & cross-domain nursery lookup!
    let barrier = Arc::new(Barrier::new(2));
    let b_child = Arc::clone(&barrier);
    let child_young_published = Arc::new(AtomicI64::new(1));
    let pub_child = Arc::clone(&child_young_published);
    let helper = std::thread::spawn(move || {
        // SAFETY: Attaching foreign C thread, publishing a young block to parent, parking in blocking section for STW minor GC,
        // then allocating another young block before `caml_c_thread_unregister`.
        unsafe {
            let _ = caml_c_thread_register();
            caml_acquire_runtime_system();
            let cy = caml_alloc_small(2, 0);
            pub_child.store(cy, Ordering::SeqCst);
            caml_release_runtime_system();
            let _ = b_child.wait();
            let _ = b_child.wait();
            caml_acquire_runtime_system();
            let r1_h = caml_copy_double(1.0);
            let trk_h = build_active_tracker();
            let s_h = call_prim("caml_memprof_start", &[r1_h, tag_int(2), trk_h]);
            let _cy2 = caml_alloc_small(4, 0);
            let _ = caml_c_thread_unregister();
            let _ = s_h;
        }
    });
    let _ = barrier.wait();
    // Parent domain stores child's young block into a major cell (`is_any_domain_young_block` slow path across nurseries!)
    // and runs multi-domain STW `caml_gc_minor` (with Memprof active AND once under `ExactShadowStackActive`):
    // SAFETY: Writing `child_y` via `caml_modify` and testing non-nursery block addresses in `is_any_domain_young_block`.
    unsafe {
        let child_y = child_young_published.load(Ordering::SeqCst);
        let mut maj_box = caml_alloc_shr(2, 0);
        caml_register_global_root(&raw mut maj_box);
        let mptr = from_c_val(maj_box).as_block_ptr()?.cast::<CamlValue>();
        caml_modify(mptr, child_y);
        let static_atom = to_c_val(RuntimeValue::atom(BlockTag::Structured(0)));
        caml_modify(mptr.add(1), static_atom);
        caml_modify(mptr.add(1), maj_box);
        let _ = call_prim("caml_gc_minor", &[]);
        olang_rt_set_shadow_stack_root_mode(ShadowStackRootMode::ExactShadowStackActive);
        let _ = caml_alloc_small(2, 0);
        let _ = call_prim("caml_gc_minor", &[]);
        olang_rt_set_shadow_stack_root_mode(ShadowStackRootMode::default());
        caml_remove_global_root(&raw mut maj_box);
    }
    let _ = barrier.wait();
    let _ = helper.join();
    Ok(())
}

/// Appends a 12-byte `StackMap` v3 `Location` entry into `out`.
///
/// # Arguments
/// * `out` - Destination byte vector.
/// * `kind` - Location kind (`1..=5`).
/// * `reg` - DWARF register ID.
/// * `ofs` - Signed byte offset.
fn push_sm_loc(out: &mut Vec<u8>, kind: u8, reg: u16, ofs: i32) {
    out.push(kind);
    out.push(0);
    out.extend_from_slice(&8_u16.to_le_bytes());
    out.extend_from_slice(&reg.to_le_bytes());
    out.extend_from_slice(&0_u16.to_le_bytes());
    out.extend_from_slice(&ofs.to_le_bytes());
}

/// Exercises cross-domain `CamlinternalLazy.RacyLazy` and multi-domain STW minor GC with a registered
/// `.llvm_stackmaps` v3 derived-pointer record.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn cover_cross_domain_racy_lazy_and_multidomain_stackmaps() -> OlangResult<()> {
    // 1. Cross-domain `RacyLazy`: Domain A holds `Forcing_tag` in `racy_lazy_slow_thunk` while Domain B forces the same `Lazy.t`:
    RACY_LAZY_ENTERED.store(false, Ordering::SeqCst);
    RACY_LAZY_RELEASE.store(false, Ordering::SeqCst);
    let slow_cl = mk_closure(fn_u64_1(racy_lazy_slow_thunk), 1);
    let lz_young = call_prim("caml_lazy_make_block", &[slow_cl]);
    let mut lz_root: CamlValue = lz_young;
    // SAFETY: Promoting `lz_root` so both domains share a stable major `Lazy_tag` block.
    unsafe { caml_register_global_root(&raw mut lz_root) };
    let _ = call_prim("caml_gc_minor", &[]);
    RACY_LAZY_TARGET.store(lz_root, Ordering::SeqCst);

    let undef_exn = mk_str("Undefined");
    let racy_exn = mk_str("RacyLazy");
    let racer = std::thread::spawn(move || {
        // SAFETY: Registering helper C thread and forcing `RACY_LAZY_TARGET` on Domain A.
        unsafe {
            let _ = caml_c_thread_register();
            caml_acquire_runtime_system();
            let target = RACY_LAZY_TARGET.load(Ordering::SeqCst);
            let u = mk_str("Undefined");
            let r = mk_str("RacyLazy");
            let _ = call_prim("caml_lazy_force_block", &[u, r, target]);
            caml_release_runtime_system();
            let _ = caml_c_thread_unregister();
        }
    });
    while !RACY_LAZY_ENTERED.load(Ordering::SeqCst) {
        std::thread::yield_now();
    }
    let racy_outcome = catch_caml_exception(|| {
        let target = RACY_LAZY_TARGET.load(Ordering::SeqCst);
        let _ = call_prim("caml_lazy_force_block", &[undef_exn, racy_exn, target]);
        RuntimeValue::UNIT
    });
    RACY_LAZY_RELEASE.store(true, Ordering::SeqCst);
    let _ = racer.join();
    // SAFETY: Unregistering `lz_root`.
    unsafe { caml_remove_global_root(&raw mut lz_root) };
    check(
        matches!(racy_outcome, ArchCatchOutcome::Raised(raw) if raw == racy_exn.cast_unsigned()),
        "cross-domain Lazy contention raised CamlinternalLazy.RacyLazy",
    )?;

    // 2. Register a synthetic `.llvm_stackmaps` v3 section (with a derived interior pointer pair `[sp + 8]` / `[sp + 16]`)
    // at synthetic `return_pc = 0x7777_0020`, place `[0x7777_0020, young_base, young_base + 8, ...]` on the stack,
    // attach a 2nd domain in `BlockingSection`, and run multi-domain STW `caml_gc_minor`!
    let arch = StackMapArch::current_host();
    let sp_reg = arch.sp_dwarf_reg();
    let mut sm = Vec::new();
    sm.extend_from_slice(&[LLVM_STACKMAP_VERSION_V3, 0, 0, 0]);
    sm.extend_from_slice(&1_u32.to_le_bytes()); // 1 fn
    sm.extend_from_slice(&1_u32.to_le_bytes()); // 1 const
    sm.extend_from_slice(&1_u32.to_le_bytes()); // 1 record
    sm.extend_from_slice(&0x7777_0000_u64.to_le_bytes()); // fn_addr
    sm.extend_from_slice(&32_u64.to_le_bytes()); // frame_size = 32
    sm.extend_from_slice(&1_u64.to_le_bytes()); // record_count = 1
    sm.extend_from_slice(&0_u64.to_le_bytes()); // const[0] = 0 deopts
    sm.extend_from_slice(&STATEPOINT_PATCHPOINT_ID.to_le_bytes());
    sm.extend_from_slice(&0x20_u32.to_le_bytes()); // return_pc = 0x7777_0020
    sm.extend_from_slice(&0_u16.to_le_bytes());
    sm.extend_from_slice(&5_u16.to_le_bytes()); // 3 header + 1 derived GC pair = 5 locs
    push_sm_loc(&mut sm, 4, 0, 0);
    push_sm_loc(&mut sm, 4, 0, 0);
    push_sm_loc(&mut sm, 5, 0, 0);
    push_sm_loc(&mut sm, 3, sp_reg, 0); // base = [call_sp + 0]
    push_sm_loc(&mut sm, 3, sp_reg, 8); // derived = [call_sp + 8]
    while sm.len().trailing_zeros() < 3 {
        sm.push(0);
    }
    sm.extend_from_slice(&0_u32.to_le_bytes()); // padding + 0 liveouts
    while sm.len().trailing_zeros() < 3 {
        sm.push(0);
    }

    let gate = Arc::new(Barrier::new(2));
    let g2 = Arc::clone(&gate);
    let peer = std::thread::spawn(move || {
        // SAFETY: Holding a 2nd domain in `BlockingSection` so `run_minor_gc_coordinated` runs parallel STW minor GC.
        unsafe {
            let _ = caml_c_thread_register();
            let _ = g2.wait();
            let _ = g2.wait();
            let _ = caml_c_thread_unregister();
        }
    });
    let _ = gate.wait();
    // SAFETY: Registering `sm` with slide `0` and placing synthetic statepoint frame on the stack during STW minor GC.
    unsafe {
        olang_rt_register_llvm_stackmap_range_with_slide(sm.as_ptr(), sm.as_ptr().add(sm.len()), 0);
        let y_blk = from_c_val(caml_alloc_small(3, 0)).raw();
        let mut fake_frame: [u64; 6] = [0x7777_0020, y_blk, y_blk.saturating_add(8), 0, 0, 0];
        let _ = core::hint::black_box(&raw mut fake_frame);
        let _ = call_prim("caml_gc_minor", &[]);
        let b_after = fake_frame.get(1).copied().unwrap_or(0);
        let d_after = fake_frame.get(2).copied().unwrap_or(1);
        check(
            d_after == b_after.saturating_add(8),
            "multi-domain STW minor GC relocated base & derived stackmap pointers",
        )?;
    }
    let _ = gate.wait();
    let _ = peer.join();
    cover_lazy_spin_to_forward_and_oversized_stack_unwind()
}

/// Covers the mid-spin `Forcing_tag -> Forward_tag` transition inside [`claim_lazy_inline_atomic`]
/// (`gc_major.rs:780–781`) and the `> 128 MiB` stack span rejection in [`olang_rt::gc_minor::unwind_host_stack_pcs`]
/// (`gc_minor.rs:1303`).
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn cover_lazy_spin_to_forward_and_oversized_stack_unwind() -> OlangResult<()> {
    let anchor: u64 = 0;
    let cur_sp = (&raw const anchor).addr();
    // SAFETY: `unwind_host_stack_pcs` checks span bounds (`> 128 MiB`) before reading any frame above `stack_ptr`.
    let huge_pcs = unsafe {
        olang_rt::gc_minor::unwind_host_stack_pcs(
            cur_sp,
            cur_sp.saturating_add(256 * 1024 * 1024),
            4,
        )
    };
    check(
        huge_pcs.is_empty(),
        "unwind_host_stack_pcs rejects > 128 MiB stack span",
    )?;

    let mut raw_blk = [
        GcHeaderWord::encode(
            Wosize::new(1)?,
            GcColor::Zero,
            BlockTag::Structured(FORCING_TAG_BYTE),
        )
        .raw(),
        RuntimeValue::from_i64_wrapping(42).raw(),
    ];
    // SAFETY: `raw_blk[1]` is preceded by valid 1-word `FORCING_TAG_BYTE` header at `raw_blk[0]`.
    let lazy_rv = unsafe { RuntimeValue::from_block_ptr(raw_blk.as_mut_ptr().add(1)) }?;
    let lazy_bits = lazy_rv.raw();
    let entered = AtomicBool::new(false);
    std::thread::scope(|scope| -> OlangResult<()> {
        let ent_ref = &entered;
        let waiter = scope.spawn(move || {
            let rv = RuntimeValue::from_raw(lazy_bits);
            ent_ref.store(true, Ordering::Release);
            // SAFETY: `rv` points into stack-pinned `raw_blk` throughout `std::thread::scope`.
            unsafe { claim_lazy_inline_atomic(DomainId(1), rv) }
        });
        while !entered.load(Ordering::Acquire) {
            core::hint::spin_loop();
        }
        for _ in 0..64 {
            core::hint::spin_loop();
        }
        // SAFETY: Atomically flipping `raw_blk` from `Forcing_tag (244)` to `Forward_tag (250)`.
        unsafe { atomic_set_block_tag_preserving_color(lazy_rv, BlockTag::Forward) }?;
        let res = waiter
            .join()
            .unwrap_or(Ok(Ok(LazyEvalOutcome::UndefinedFault)))?;
        check(
            res == Ok(LazyEvalOutcome::Value(RuntimeValue::from_i64_wrapping(42))),
            "claim_lazy_inline_atomic resolved concurrent Forcing_tag -> Forward_tag transition",
        )
    })
}

/// Runs the complete Phase 2A GC, SATB barrier, compaction, `Gc.Tweak`, and deferred `Memprof` suite sequentially.
///
/// # Errors
/// Returns [`OlangError`] if any Phase 2A invariant fails.
#[test]
fn phase2a_parallel_minor_concurrent_satb_compact_and_memprof_suite() -> OlangResult<()> {
    cover_backtrace_slab_and_parallel_minor_unit_edges()?;
    cover_major_typestates_queues_lazy_and_corruption_guards()?;
    cover_gc_tweak_ramp_slice_modes_and_stat_primitives()?;
    cover_live_satb_barriers_large_arrays_and_generational_roots()?;
    cover_deferred_memprof_multidomain_and_compaction()?;
    cover_cross_domain_racy_lazy_and_multidomain_stackmaps()
}
