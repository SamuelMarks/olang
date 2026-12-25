// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Statistical `Gc.Memprof` session lifecycle, deferred allocation sampling, and tracker callbacks.

use std::cell::Cell;
use std::sync::atomic::Ordering;

use olang_error::OlangResult;
use olang_types::ocaml_abi::{BlockTag, GcColor, OcamlInt63, Wosize};

use crate::domain::STW_INTERRUPT_LIMIT;
use crate::ffi::runtime_ops::olang_rt_apply1;
use crate::ffi::{
    catch_caml_exception, ensure_thread_domain_ptr, or_raise_invalid_arg,
    raise_named_with_rust_str, with_global_inner, with_thread_domain, write_block_words_unchecked,
};
use crate::value::{DecodedHeader, RuntimeValue};

use super::{
    ACTIVE_MEMPROF_DOMAIN_SESSIONS, DeferredMemprofSample, IN_MEMPROF_CALLBACK,
    MemprofAllocGeneration, MemprofAllocSource, MemprofSession, NEXT_MEMPROF_SESSION_ID,
    PENDING_MEMPROF_SAMPLES_PRESENT, PinnedGcRoot, TrackedMajorEntry, TrackedMinorEntry,
    decrement_active_memprof_domain_sessions, f64_nonneg_trunc_to_u64, memprof_registry,
    u64_to_f64,
};

/// Starts a statistical `Gc.Memprof` profiling session on the calling domain (`caml_memprof_start`).
///
/// # Arguments
/// * `params` - `[rate_float, callstack_size_int, tracker_record]` (or empty for 0-arg smoke call).
///
/// # Returns
/// Tagged raw session handle (`Val_int(session_id)`).
pub(in crate::ffi) fn handle_caml_memprof_start(params: &[i64]) -> i64 {
    if params.is_empty() {
        return RuntimeValue::from_i64_wrapping(0).raw().cast_signed();
    }
    drain_pending_memprof_samples_at_safepoint();
    let (Some(&rate_raw), Some(&depth_raw), Some(&tracker_raw)) =
        (params.first(), params.get(1), params.get(2))
    else {
        raise_named_with_rust_str("Invalid_argument", "Gc.Memprof.start: expected 3 arguments");
    };
    let rate_rv = RuntimeValue::from_raw(rate_raw.cast_unsigned());
    // SAFETY: Caller passes a boxed `Double_tag` float for `sampling_rate`.
    let rate = or_raise_invalid_arg(unsafe { rate_rv.read_double() });
    if rate.is_nan() || !(0.0..=1.0).contains(&rate) {
        raise_named_with_rust_str(
            "Invalid_argument",
            "Gc.Memprof.start: sampling_rate out of [0.0, 1.0] range",
        );
    }
    let depth_i64 = or_raise_invalid_arg(
        RuntimeValue::from_raw(depth_raw.cast_unsigned())
            .to_int63()
            .map(OcamlInt63::raw),
    );
    if depth_i64 < 0 {
        raise_named_with_rust_str(
            "Invalid_argument",
            "Gc.Memprof.start: negative callstack_size",
        );
    }
    let tracker_rv = RuntimeValue::from_raw(tracker_raw.cast_unsigned());
    if tracker_rv.is_immediate() {
        raise_named_with_rust_str("Invalid_argument", "Gc.Memprof.start: invalid tracker");
    }
    // SAFETY: `tracker_rv` is a non-immediate heap block.
    let thdr = or_raise_invalid_arg(unsafe { tracker_rv.read_header() });
    if thdr.wosize_words < 5 {
        raise_named_with_rust_str(
            "Invalid_argument",
            "Gc.Memprof.start: tracker requires 5 fields",
        );
    }
    let dom_id = with_thread_domain(|tctx| tctx.state.domain_id_typed().0);
    let pinned_tracker = PinnedGcRoot::register(tracker_rv);
    let sid = NEXT_MEMPROF_SESSION_ID.fetch_add(1, Ordering::Relaxed);
    let mut guard = memprof_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if guard.domain_active_sessions.contains_key(&dom_id) {
        drop(guard);
        let _ = pinned_tracker.unregister_and_free();
        raise_named_with_rust_str("Failure", "Gc.Memprof.start: already started");
    }
    let depth_usize = usize::try_from(depth_i64).unwrap_or(0).min(1024);
    guard.sessions.insert(
        sid,
        MemprofSession {
            sampling_rate: rate,
            callstack_size: depth_usize,
            word_accumulator: 0.0,
            tracker_root: pinned_tracker,
            attached_domains: 1,
            stopped: false,
        },
    );
    guard.domain_active_sessions.insert(dom_id, sid);
    if rate > 0.0 {
        let _ = ACTIVE_MEMPROF_DOMAIN_SESSIONS.fetch_add(1, Ordering::Release);
    }
    drop(guard);
    with_thread_domain(|tctx| {
        tctx.memprof_trigger.active_rate = rate;
        tctx.memprof_trigger.rearm_for_domain_state(&tctx.state);
    });
    RuntimeValue::from_i64_wrapping(sid).raw().cast_signed()
}

/// Stops the calling domain's active `Gc.Memprof` session (`caml_memprof_stop`).
///
/// # Returns
/// `Val_unit` encoded as `i64`.
pub fn handle_caml_memprof_stop() -> i64 {
    drain_pending_memprof_samples_at_safepoint();
    let dom_id = with_thread_domain(|tctx| {
        tctx.memprof_trigger.active_rate = 0.0;
        tctx.memprof_trigger.rearm_for_domain_state(&tctx.state);
        tctx.state.domain_id_typed().0
    });
    let mut guard = memprof_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(sid) = guard.domain_active_sessions.remove(&dom_id) {
        guard.sessions.entry(sid).and_modify(|sess| {
            sess.attached_domains = sess.attached_domains.saturating_sub(1);
            sess.stopped = true;
            if sess.sampling_rate > 0.0 {
                decrement_active_memprof_domain_sessions();
            }
        });
    }
    drop(guard);
    RuntimeValue::UNIT.raw().cast_signed()
}

/// Stops the calling domain's active `Gc.Memprof` session, raising `Failure` when none is active
/// (`caml_memprof_stop_checked` used by per-domain `Stdlib.Gc.Memprof.stop`).
///
/// # Returns
/// `Val_unit` encoded as `i64`.
pub(in crate::ffi) fn handle_caml_memprof_stop_checked() -> i64 {
    drain_pending_memprof_samples_at_safepoint();
    let dom_id = with_thread_domain(|tctx| tctx.state.domain_id_typed().0);
    let was_active = {
        let mut guard = memprof_registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let removed_sid = guard.domain_active_sessions.remove(&dom_id);
        if let Some(sid) = removed_sid {
            guard.sessions.entry(sid).and_modify(|sess| {
                sess.attached_domains = sess.attached_domains.saturating_sub(1);
                sess.stopped = true;
                if sess.sampling_rate > 0.0 {
                    decrement_active_memprof_domain_sessions();
                }
            });
        }
        let active = removed_sid.is_some();
        drop(guard);
        active
    };
    if !was_active {
        raise_named_with_rust_str("Failure", "Gc.Memprof.stop: no active profile");
    }
    with_thread_domain(|tctx| {
        tctx.memprof_trigger.active_rate = 0.0;
        tctx.memprof_trigger.rearm_for_domain_state(&tctx.state);
    });
    RuntimeValue::UNIT.raw().cast_signed()
}

/// Discards all remaining tracked entries and tracker roots for a stopped `Gc.Memprof` session (`caml_memprof_discard`).
///
/// # Arguments
/// * `params` - `[raw_session_int]` (or empty for 0-arg smoke call).
///
/// # Returns
/// `Val_unit` encoded as `i64`.
pub(in crate::ffi) fn handle_caml_memprof_discard(params: &[i64]) -> i64 {
    let Some(&raw_sid) = params.first() else {
        return RuntimeValue::UNIT.raw().cast_signed();
    };
    let sid = or_raise_invalid_arg(
        RuntimeValue::from_raw(raw_sid.cast_unsigned())
            .to_int63()
            .map(OcamlInt63::raw),
    );
    let roots_to_free = {
        let mut guard = memprof_registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let still_running = guard.domain_active_sessions.values().any(|&s| s == sid)
            || guard.sessions.get(&sid).is_some_and(|s| !s.stopped);
        if still_running {
            drop(guard);
            raise_named_with_rust_str("Failure", "Gc.Memprof.discard: profile is still running");
        }
        let mut roots = Vec::new();
        if let Some(sess) = guard.sessions.remove(&sid) {
            roots.push(sess.tracker_root);
        }
        guard.pending_samples.retain(|p| p.session_id != sid);
        PENDING_MEMPROF_SAMPLES_PRESENT.store(!guard.pending_samples.is_empty(), Ordering::Release);
        let old_min = core::mem::take(&mut guard.tracked_minor);
        for entry in old_min {
            if entry.session_id == sid {
                roots.push(entry.user_payload);
            } else {
                guard.tracked_minor.push(entry);
            }
        }
        let old_maj = core::mem::take(&mut guard.tracked_major);
        for entry in old_maj {
            if entry.session_id == sid {
                roots.push(entry.user_payload);
            } else {
                guard.tracked_major.push(entry);
            }
        }
        drop(guard);
        roots
    };
    for root in roots_to_free {
        let _ = root.unregister_and_free();
    }
    RuntimeValue::UNIT.raw().cast_signed()
}

/// Fast-path inline check before calling [`enqueue_deferred_allocation_sample`].
///
/// **Never invokes OCaml callbacks or triggers GC** — safe to call inside `caml_alloc_small`,
/// `caml_alloc`, `caml_alloc_shr`, and `caml_alloc_custom`!
///
/// # Arguments
/// * `allocated_blk` - Newly allocated minor or major block [`RuntimeValue`].
/// * `size_words` - Payload `wosize` in 64-bit words.
/// * `generation` - [`MemprofAllocGeneration`] (`MinorNursery` or `SharedMajor`).
/// * `source` - [`MemprofAllocSource`] origin classification.
#[inline]
pub(in crate::ffi) fn maybe_sample_allocation(
    allocated_blk: RuntimeValue,
    size_words: u64,
    generation: MemprofAllocGeneration,
    source: MemprofAllocSource,
) {
    if ACTIVE_MEMPROF_DOMAIN_SESSIONS.load(Ordering::Relaxed) == 0 || size_words == 0 {
        return;
    }
    enqueue_deferred_allocation_sample(allocated_blk, size_words, generation, source);
}

/// Cold-path statistical sampler that records a [`DeferredMemprofSample`] into `pending_samples`
/// without executing any OCaml callback or allocating on the OCaml heap.
///
/// # Arguments
/// * `allocated_blk` - Newly allocated minor or major block [`RuntimeValue`].
/// * `size_words` - Payload `wosize` in 64-bit words.
/// * `generation` - [`MemprofAllocGeneration`].
/// * `source` - [`MemprofAllocSource`].
#[cold]
fn enqueue_deferred_allocation_sample(
    allocated_blk: RuntimeValue,
    size_words: u64,
    generation: MemprofAllocGeneration,
    source: MemprofAllocSource,
) {
    if IN_MEMPROF_CALLBACK.with(Cell::get) {
        return;
    }
    let dom_id = with_thread_domain(|tctx| tctx.state.domain_id_typed().0);
    let sample_meta = {
        let mut guard = memprof_registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let sid_opt = guard.domain_active_sessions.get(&dom_id).copied();
        let res = sid_opt.and_then(|sid| {
            let sess = guard.sessions.get_mut(&sid)?;
            if sess.stopped || sess.sampling_rate <= 0.0 {
                return None;
            }
            let total_words = size_words.saturating_add(1);
            let expected = sess
                .sampling_rate
                .mul_add(u64_to_f64(total_words), sess.word_accumulator);
            if expected < 1.0 {
                sess.word_accumulator = expected;
                None
            } else {
                let n_u64 = f64_nonneg_trunc_to_u64(expected).max(1);
                sess.word_accumulator = (expected - u64_to_f64(n_u64)).max(0.0);
                Some((sid, n_u64, sess.callstack_size))
            }
        });
        drop(guard);
        res
    };
    let Some((sid, n_samples, stack_depth)) = sample_meta else {
        return;
    };
    let pcs = crate::ffi::backtrace::capture_current_callstack_pcs(stack_depth);
    let mut guard = memprof_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.pending_samples.push(DeferredMemprofSample {
        session_id: sid,
        domain_id: dom_id,
        block_raw: allocated_blk.raw(),
        generation,
        size_words,
        n_samples,
        source,
        callstack_pcs: pcs,
    });
    drop(guard);
    PENDING_MEMPROF_SAMPLES_PRESENT.store(true, Ordering::Release);
}

/// Handles an inline minor-bump `young_limit` crossing caused by [`DomainMemprofTrigger::young_trigger_addr`](super::DomainMemprofTrigger::young_trigger_addr)
/// when sufficient nursery capacity still remains above `young_start` (avoiding premature minor GC).
///
/// # Arguments
/// * `byte_size` - Requested allocation size in bytes from `@olang_rt_call_gc`.
///
/// # Returns
/// `true` if the `young_limit` miss was purely a `Memprof` trigger (and `young_limit` has been advanced),
/// or `false` if a real minor GC or STW interrupt is required.
pub(in crate::ffi) fn try_advance_inline_memprof_trigger_at_safepoint(byte_size: i64) -> bool {
    let req_bytes = u64::try_from(byte_size.max(8)).unwrap_or(8);
    let handled = with_thread_domain(|tctx| {
        let cur_lim = tctx.state.young_limit.load(Ordering::Acquire);
        let trig = tctx.memprof_trigger.young_trigger_addr;
        if cur_lim == STW_INTERRUPT_LIMIT || trig == 0 || cur_lim != trig {
            return false;
        }
        let yp = tctx.state.young_ptr.raw();
        let ys = tctx.state.young_start.raw();
        if yp.saturating_sub(req_bytes) < ys {
            return false;
        }
        tctx.memprof_trigger
            .rearm_past_allocation(&tctx.state, req_bytes);
        true
    });
    if handled {
        drain_pending_memprof_samples_at_safepoint();
    }
    handled
}

/// Executes a `Memprof` tracker callback inside `IN_MEMPROF_CALLBACK` and `catch_caml_exception`.
///
/// # Arguments
/// * `callback_fn` - Closure `RuntimeValue` from the 5-field `tracker` record.
/// * `arg_rv` - Single argument passed to `callback_fn`.
///
/// # Returns
/// `Some(ret_rv)` on normal return, or `None` if `callback_fn` raised an OCaml exception.
fn invoke_memprof_callback(
    callback_fn: RuntimeValue,
    arg_rv: RuntimeValue,
) -> Option<RuntimeValue> {
    let ds = ensure_thread_domain_ptr();
    IN_MEMPROF_CALLBACK.with(|flag| flag.set(true));
    let outcome = catch_caml_exception(|| {
        // SAFETY: Both `callback_fn` and `arg_rv` are valid live OCaml values on this domain.
        RuntimeValue::from_raw(
            unsafe {
                olang_rt_apply1(
                    ds,
                    callback_fn.raw().cast_signed(),
                    arg_rv.raw().cast_signed(),
                )
            }
            .cast_unsigned(),
        )
    });
    IN_MEMPROF_CALLBACK.with(|flag| flag.set(false));
    match outcome {
        crate::arch::ArchCatchOutcome::Returned(rv_raw) => Some(RuntimeValue::from_raw(rv_raw)),
        crate::arch::ArchCatchOutcome::Raised(_) => None,
    }
}

/// Extracts `Some payload` from an OCaml `'a option` return value (`None = Val_int(0)`, `Some x = Block(0, [x])`).
///
/// # Arguments
/// * `opt_rv` - OCaml `'a option` [`RuntimeValue`].
///
/// # Returns
/// `Some(payload)` when `opt_rv` is `Some payload`, or `None` for `None`.
fn decode_ocaml_option(opt_rv: RuntimeValue) -> Option<RuntimeValue> {
    if opt_rv.is_immediate() {
        return None;
    }
    // SAFETY: `opt_rv` is a non-immediate OCaml option block (`Some x`).
    unsafe { opt_rv.read_field(0).ok() }
}

/// Builds the 4-field OCaml `Gc.Memprof.allocation` record `{ n_samples; size; source; callstack }`.
///
/// # Arguments
/// * `sample` - [`DeferredMemprofSample`] metadata.
///
/// # Returns
/// Allocated 4-field `Gc.Memprof.allocation` [`RuntimeValue`].
fn build_memprof_allocation_record(sample: &DeferredMemprofSample) -> Option<RuntimeValue> {
    let callstack_rv = crate::ffi::backtrace::alloc_raw_backtrace_array(&sample.callstack_pcs);
    with_global_inner(|inner| -> OlangResult<RuntimeValue> {
        let wo4 = Wosize::new(4)?;
        let rec = inner.major_heap.alloc_shr(
            wo4,
            BlockTag::Structured(0),
            RuntimeValue::UNIT.raw(),
            None,
        )?;
        let words = [
            RuntimeValue::from_i64_wrapping(i64::try_from(sample.n_samples).unwrap_or(1)).raw(),
            RuntimeValue::from_i64_wrapping(i64::try_from(sample.size_words).unwrap_or(1)).raw(),
            sample.source.to_tagged_raw(),
            callstack_rv.raw(),
        ];
        // SAFETY: `rec` has 4 words matching `Gc.Memprof.allocation`.
        unsafe { write_block_words_unchecked(rec, &words) };
        Ok(rec)
    })
    .ok()
}

/// Drains and delivers any pending `alloc_minor` / `alloc_major` tracker callbacks queued on the
/// calling domain at a safe mutator/GC/primitive poll point (never inside `<caml/alloc.h>`).
pub(in crate::ffi) fn drain_pending_memprof_samples_at_safepoint() {
    if !PENDING_MEMPROF_SAMPLES_PRESENT.load(Ordering::Acquire)
        || IN_MEMPROF_CALLBACK.with(Cell::get)
    {
        return;
    }
    let dom_id = with_thread_domain(|tctx| tctx.state.domain_id_typed().0);
    let ready: Vec<(DeferredMemprofSample, RuntimeValue)> = {
        let mut guard = memprof_registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut mine = Vec::new();
        let old = core::mem::take(&mut guard.pending_samples);
        for item in old {
            if item.domain_id == dom_id {
                let trk = guard
                    .sessions
                    .get(&item.session_id)
                    .map_or(RuntimeValue::UNIT, |s| s.tracker_root.read());
                mine.push((item, trk));
            } else {
                guard.pending_samples.push(item);
            }
        }
        PENDING_MEMPROF_SAMPLES_PRESENT.store(!guard.pending_samples.is_empty(), Ordering::Release);
        mine
    };

    for (sample, tracker_rv) in ready {
        deliver_single_deferred_sample(&sample, tracker_rv);
    }
}

/// Delivers one [`DeferredMemprofSample`] at a safe mutator poll point without pinning unrooted
/// dead blocks across future GCs.
///
/// # Arguments
/// * `sample` - Drained [`DeferredMemprofSample`].
/// * `tracker_rv` - Pinned 5-field `Gc.Memprof.tracker` block.
fn deliver_single_deferred_sample(sample: &DeferredMemprofSample, tracker_rv: RuntimeValue) {
    let field_idx = usize::from(sample.generation == MemprofAllocGeneration::SharedMajor);
    // SAFETY: `tracker_rv` was validated with `>= 5` fields on `caml_memprof_start`.
    let user_opt = (unsafe { tracker_rv.read_field(field_idx) })
        .ok()
        .zip(build_memprof_allocation_record(sample))
        .and_then(|(cb_fn, alloc_rec)| invoke_memprof_callback(cb_fn, alloc_rec))
        .and_then(decode_ocaml_option);
    if let Some(user_val) = user_opt {
        record_sampled_block(
            sample.session_id,
            RuntimeValue::from_raw(sample.block_raw),
            sample.generation,
            user_val,
        );
    }
}

/// Stores a newly sampled minor or major block and its pinned user payload in [`MemprofRegistry`](super::MemprofRegistry).
///
/// # Arguments
/// * `sid` - Active `Memprof` session ID.
/// * `current_blk` - Sampled block [`RuntimeValue`].
/// * `generation` - Initial [`MemprofAllocGeneration`] of `current_blk`.
/// * `user_val` - User tracker payload `'minor` or `'major`.
fn record_sampled_block(
    sid: i64,
    current_blk: RuntimeValue,
    generation: MemprofAllocGeneration,
    user_val: RuntimeValue,
) {
    let (dom_id, still_young) = with_thread_domain(|tctx| {
        let ys = tctx.state.young_start.addr();
        let ye = tctx.state.young_end.addr();
        let addr = usize::try_from(current_blk.raw()).unwrap_or(0);
        (
            tctx.state.domain_id_typed().0,
            generation == MemprofAllocGeneration::MinorNursery && (ys..ye).contains(&addr),
        )
    });
    let pinned_payload = PinnedGcRoot::register(user_val);
    let mut guard = memprof_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !guard.sessions.contains_key(&sid) {
        drop(guard);
        let _ = pinned_payload.unregister_and_free();
        return;
    }
    if still_young {
        guard.tracked_minor.push(TrackedMinorEntry {
            session_id: sid,
            domain_id: dom_id,
            young_raw: current_blk.raw(),
            user_payload: pinned_payload,
        });
    } else {
        guard.tracked_major.push(TrackedMajorEntry {
            session_id: sid,
            major_raw: current_blk.raw(),
            user_payload: pinned_payload,
        });
    }
}

/// Pending minor-GC promotion or minor-death callback action collected before nursery reset.
pub(in crate::ffi) enum PendingMinorMemprofAction {
    /// Deferred minor sample whose block was promoted or died before `alloc_minor` ran.
    DeferredMinorThenFate {
        /// Deferred minor allocation sample.
        sample: Box<DeferredMemprofSample>,
        /// Tracker record value.
        tracker: RuntimeValue,
        /// `Some(major_raw)` if promoted, `None` if died in minor GC.
        promoted_major_raw: Option<u64>,
    },
    /// Deferred major sample queued before this minor GC safepoint.
    DeferredMajor {
        /// Deferred major allocation sample.
        sample: Box<DeferredMemprofSample>,
        /// Tracker record value.
        tracker: RuntimeValue,
    },
    /// Block was promoted to `major_raw`; invoke `tracker.promote` (`field 2`).
    Promoted {
        /// Session identifier.
        session_id: i64,
        /// Destination `MajorHeap` block word.
        major_raw: u64,
        /// Tracker record value.
        tracker: RuntimeValue,
        /// Pinned `'minor` user payload.
        payload: PinnedGcRoot,
    },
    /// Block died in the minor nursery; invoke `tracker.dealloc_minor` (`field 3`).
    DiedMinor {
        /// Tracker record value.
        tracker: RuntimeValue,
        /// Pinned `'minor` user payload.
        payload: PinnedGcRoot,
    },
}

/// Inspects any deferred or already-sampled minor blocks on `domain_id` right after Cheney evacuation
/// (while nursery forwarding headers are intact before new allocations overwrite them) and extracts
/// [`PendingMinorMemprofAction`]s to run outside GC/STW locks.
///
/// # Arguments
/// * `domain_id` - Promoting domain identifier.
///
/// # Returns
/// Vector of deferred `alloc_*`, `promote`, and `dealloc_minor` actions to execute outside GC locks.
#[must_use]
pub(in crate::ffi) fn collect_post_minor_memprof_actions(
    domain_id: usize,
) -> Vec<PendingMinorMemprofAction> {
    let mut guard = memprof_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if guard.pending_samples.is_empty() && guard.tracked_minor.is_empty() {
        return Vec::new();
    }
    let mut actions = Vec::new();

    let old_pending = core::mem::take(&mut guard.pending_samples);
    for pending in old_pending {
        if pending.domain_id != domain_id {
            guard.pending_samples.push(pending);
            continue;
        }
        let tracker = guard
            .sessions
            .get(&pending.session_id)
            .map_or(RuntimeValue::UNIT, |s| s.tracker_root.read());
        if pending.generation == MemprofAllocGeneration::MinorNursery {
            let promoted_major_raw = inspect_post_cheney_forwarding(pending.block_raw);
            actions.push(PendingMinorMemprofAction::DeferredMinorThenFate {
                sample: Box::new(pending),
                tracker,
                promoted_major_raw,
            });
        } else {
            actions.push(PendingMinorMemprofAction::DeferredMajor {
                sample: Box::new(pending),
                tracker,
            });
        }
    }
    PENDING_MEMPROF_SAMPLES_PRESENT.store(!guard.pending_samples.is_empty(), Ordering::Release);

    let old_tracked = core::mem::take(&mut guard.tracked_minor);
    for entry in old_tracked {
        if entry.domain_id != domain_id {
            guard.tracked_minor.push(entry);
            continue;
        }
        let tracker = guard
            .sessions
            .get(&entry.session_id)
            .map_or(RuntimeValue::UNIT, |s| s.tracker_root.read());
        if let Some(forwarded_major) = inspect_post_cheney_forwarding(entry.young_raw) {
            actions.push(PendingMinorMemprofAction::Promoted {
                session_id: entry.session_id,
                major_raw: forwarded_major,
                tracker,
                payload: entry.user_payload,
            });
        } else {
            actions.push(PendingMinorMemprofAction::DiedMinor {
                tracker,
                payload: entry.user_payload,
            });
        }
    }
    drop(guard);
    actions
}

/// Checks whether a young nursery block `young_raw` was promoted (`GcColor::Three`) during Cheney GC,
/// returning `Some(forwarded_major_raw)` if promoted or `None` if it died in the nursery.
///
/// # Arguments
/// * `young_raw` - First-field address inside the just-evacuated minor nursery.
///
/// # Returns
/// `Some(major_raw)` when promoted, `None` when dead.
fn inspect_post_cheney_forwarding(young_raw: u64) -> Option<u64> {
    let ptr = core::ptr::with_exposed_provenance::<u64>(usize::try_from(young_raw).unwrap_or(0));
    // SAFETY: `young_raw` lies inside the mapped minor nursery just evacuated by Cheney GC.
    let hdr = DecodedHeader::from_raw(unsafe { ptr.sub(1).read() });
    if hdr.color == GcColor::Three {
        // SAFETY: Cheney evacuation stored the forwarded `MajorHeap` address in `ptr[0]`.
        Some(unsafe { ptr.read() })
    } else {
        None
    }
}

/// Executes [`PendingMinorMemprofAction`]s (`alloc_minor`, `alloc_major`, `promote`, and `dealloc_minor`) outside GC locks.
///
/// # Arguments
/// * `actions` - Drained actions from [`collect_post_minor_memprof_actions`].
pub(in crate::ffi) fn run_post_minor_memprof_actions(actions: Vec<PendingMinorMemprofAction>) {
    for act in actions {
        match act {
            PendingMinorMemprofAction::DeferredMinorThenFate {
                sample,
                tracker,
                promoted_major_raw,
            } => {
                // SAFETY: `tracker` has 5 fields (`field 0 = alloc_minor`, `field 2 = promote`, `field 3 = dealloc_minor`).
                let minor_opt = unsafe { tracker.read_field(0) }
                    .ok()
                    .zip(build_memprof_allocation_record(&sample))
                    .and_then(|(cb, rec)| invoke_memprof_callback(cb, rec))
                    .and_then(decode_ocaml_option);
                if let Some(minor_val) = minor_opt {
                    if let Some(major_raw) = promoted_major_raw {
                        run_promote_and_record(sample.session_id, major_raw, tracker, minor_val);
                    } else {
                        let _ = unsafe { tracker.read_field(3) }
                            .ok()
                            .and_then(|dealloc_fn| invoke_memprof_callback(dealloc_fn, minor_val));
                    }
                }
            }
            PendingMinorMemprofAction::DeferredMajor { sample, tracker } => {
                deliver_single_deferred_sample(&sample, tracker);
            }
            PendingMinorMemprofAction::Promoted {
                session_id,
                major_raw,
                tracker,
                payload,
            } => {
                let minor_val = payload.unregister_and_free();
                run_promote_and_record(session_id, major_raw, tracker, minor_val);
            }
            PendingMinorMemprofAction::DiedMinor { tracker, payload } => {
                let minor_val = payload.unregister_and_free();
                // SAFETY: `tracker` is either `UNIT` or a 5-field `Gc.Memprof.tracker` block (`field 3 = dealloc_minor`).
                let _ = unsafe { tracker.read_field(3) }
                    .ok()
                    .and_then(|dealloc_fn| invoke_memprof_callback(dealloc_fn, minor_val));
            }
        }
    }
}

/// Invokes `tracker.promote` (`field 2`) with `minor_val` and records any returned `Some 'major` on `major_raw`.
///
/// # Arguments
/// * `session_id` - Owning `Memprof` session ID.
/// * `major_raw` - Promoted `MajorHeap` block address.
/// * `tracker` - 5-field tracker block.
/// * `minor_val` - `'minor` user payload.
fn run_promote_and_record(
    session_id: i64,
    major_raw: u64,
    tracker: RuntimeValue,
    minor_val: RuntimeValue,
) {
    // SAFETY: `tracker` is a 5-field `Gc.Memprof.tracker` block (`field 2 = promote`).
    let maj_opt = unsafe { tracker.read_field(2) }
        .ok()
        .and_then(|promote_fn| invoke_memprof_callback(promote_fn, minor_val))
        .and_then(decode_ocaml_option);
    if let Some(maj_user) = maj_opt {
        record_sampled_block(
            session_id,
            RuntimeValue::from_raw(major_raw),
            MemprofAllocGeneration::SharedMajor,
            maj_user,
        );
    }
}

/// Drains and invokes `tracker.dealloc_major` (`field 4`) for any sampled major blocks swept dead.
///
/// # Arguments
/// * `is_live_major` - Predicate testing whether a raw `MajorHeap` block address survived sweep.
pub fn run_post_major_memprof_deallocs<F: Fn(u64) -> bool>(is_live_major: F) {
    let dead_callbacks = {
        let mut guard = memprof_registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.tracked_major.is_empty() {
            return;
        }
        let mut dead = Vec::new();
        let old = core::mem::take(&mut guard.tracked_major);
        for entry in old {
            if is_live_major(entry.major_raw) {
                guard.tracked_major.push(entry);
            } else {
                let tracker_opt = guard
                    .sessions
                    .get(&entry.session_id)
                    .map(|s| s.tracker_root.read());
                dead.push((tracker_opt, entry.user_payload));
            }
        }
        drop(guard);
        dead
    };
    for (tracker_opt, payload) in dead_callbacks {
        let major_val = payload.unregister_and_free();
        // SAFETY: `tracker_opt` contains a 5-field `Gc.Memprof.tracker` block (`field 4 = dealloc_major`).
        let _ = tracker_opt
            .and_then(|tracker| unsafe { tracker.read_field(4) }.ok())
            .and_then(|dealloc_fn| invoke_memprof_callback(dealloc_fn, major_val));
    }
}
