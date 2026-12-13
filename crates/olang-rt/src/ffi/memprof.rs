// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Statistical memory profiler (`Gc.Memprof`) and `Gc.control` state for `olang-rt`.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use olang_error::OlangResult;
use olang_types::ocaml_abi::{BlockTag, GcColor, OcamlInt63, Wosize};

use crate::config::{MajorSliceIncrement, MinorHeapWords, OcamlRunparamConfig, SpaceOverheadPct};
use crate::value::{DecodedHeader, RuntimeValue};

use super::runtime_ops::olang_rt_apply1;
use super::{
    catch_caml_exception, ensure_thread_domain_ptr, or_raise_invalid_arg,
    raise_named_with_rust_str, with_global_inner, with_global_roots_write, with_thread_domain,
    write_block_words_unchecked,
};

/// Fast relaxed indicator showing whether an active `Gc.Memprof` session has `sampling_rate > 0.0`.
static MEMPROF_SAMPLING_ACTIVE: AtomicBool = AtomicBool::new(false);

/// Monotonic generator for `Gc.Memprof` raw session identifiers (`>= 1`).
static NEXT_MEMPROF_SESSION_ID: AtomicI64 = AtomicI64::new(1);

/// Cumulative minor-allocated words retired from terminated secondary domains.
static RETIRED_MINOR_WORDS: AtomicU64 = AtomicU64::new(0);

/// Cumulative promoted words retired from terminated secondary domains.
static RETIRED_PROMOTED_WORDS: AtomicU64 = AtomicU64::new(0);

/// Cumulative minor GC cycle count retired from terminated secondary domains.
static RETIRED_MINOR_COLLECTIONS: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// Per-thread re-entrancy guard suppressing recursive sampling while executing `Memprof` callbacks.
    static IN_MEMPROF_CALLBACK: Cell<bool> = const { Cell::new(false) };
}

/// Origin tag for a sampled allocation matching `Gc.Memprof.allocation_source` in `stdlib/gc.ml`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MemprofAllocSource {
    /// Standard heap allocation (`Normal = 0`).
    Normal,
    /// Allocation produced during unmarshaling (`Marshal = 1`).
    Marshal,
    /// Custom or `Bigarray` block allocation (`Custom = 2`).
    Custom,
}

impl MemprofAllocSource {
    /// Encodes this source into its tagged OCaml constructor ordinal (`Val_int(0..2)`).
    ///
    /// # Returns
    /// Raw `u64` tagged integer word.
    #[must_use]
    const fn to_tagged_raw(self) -> u64 {
        let ord = match self {
            Self::Normal => 0,
            Self::Marshal => 1,
            Self::Custom => 2,
        };
        RuntimeValue::from_i64_wrapping(ord).raw()
    }
}

/// Mutable 11-field `Gc.control` configuration updated by `caml_gc_set` and read by `caml_gc_get`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GcControlParams {
    /// Minor nursery size in 64-bit words (`s=`).
    pub(crate) minor_heap_size: i64,
    /// Major GC slice work increment (`i=`).
    pub(crate) major_heap_increment: i64,
    /// Target major GC space-overhead percentage (`o=`).
    pub(crate) space_overhead: i64,
    /// Runtime GC verbosity bitmask (`v=`).
    pub(crate) verbose: i64,
    /// Compaction overhead threshold (`O=`).
    pub(crate) max_overhead: i64,
    /// Fiber/callstack word limit (`l=`).
    pub(crate) stack_limit: i64,
    /// Major-heap allocation policy ordinal (`a=`).
    pub(crate) allocation_policy: i64,
    /// Major-GC smoothing window size (`w=`).
    pub(crate) window_size: i64,
    /// Off-heap custom major pacing ratio (`M=`).
    pub(crate) custom_major_ratio: i64,
    /// Off-heap custom minor pacing ratio (`m=`).
    pub(crate) custom_minor_ratio: i64,
    /// Maximum minor-paced off-heap byte count (`n=`).
    pub(crate) custom_minor_max_size: i64,
}

impl GcControlParams {
    /// Builds initial [`GcControlParams`] from parsed `OCAMLRUNPARAM` defaults.
    ///
    /// # Arguments
    /// * `cfg` - Parsed [`OcamlRunparamConfig`].
    ///
    /// # Returns
    /// Populated [`GcControlParams`].
    #[must_use]
    pub(crate) fn from_runparam(cfg: OcamlRunparamConfig) -> Self {
        Self {
            minor_heap_size: i64::try_from(cfg.minor_heap.words()).unwrap_or(262_144),
            major_heap_increment: i64::try_from(cfg.major_slice.value()).unwrap_or(15),
            space_overhead: i64::from(cfg.space_overhead.percent()),
            verbose: 0,
            max_overhead: 500,
            stack_limit: 1_048_576,
            allocation_policy: 2,
            window_size: 1,
            custom_major_ratio: 44,
            custom_minor_ratio: 100,
            custom_minor_max_size: 70_000,
        }
    }
}

/// Converts a `u64` counter losslessly (up to IEEE-754 53-bit precision) into `f64` without `as` casts.
///
/// # Arguments
/// * `words` - Unsigned 64-bit word counter.
///
/// # Returns
/// Floating-point word count.
#[must_use]
pub fn u64_to_f64(words: u64) -> f64 {
    let hi = u32::try_from(words >> 32).unwrap_or(0);
    let lo = u32::try_from(words & 0xFFFF_FFFF).unwrap_or(0);
    f64::from(hi).mul_add(4_294_967_296.0, f64::from(lo))
}

/// Truncates a finite non-negative `f64` (`>= 0.0`) to `u64` via IEEE-754 bit extraction without `as` casts.
///
/// # Arguments
/// * `val` - Input `f64`.
///
/// # Returns
/// Truncated integer part (`0` for negative/NaN inputs, `u64::MAX` on overflow).
#[must_use]
pub const fn f64_nonneg_trunc_to_u64(val: f64) -> u64 {
    let bits = val.to_bits();
    let sign = bits >> 63;
    let exp_raw = (bits >> 52) & 0x7FF;
    if sign != 0 || exp_raw < 1023 {
        return 0;
    }
    if exp_raw == 0x7FF {
        return if (bits & 0x000F_FFFF_FFFF_FFFF) != 0 {
            0
        } else {
            u64::MAX
        };
    }
    let exp = exp_raw.saturating_sub(1023);
    if exp >= 64 {
        return u64::MAX;
    }
    let significand = (bits & 0x000F_FFFF_FFFF_FFFF) | (1_u64 << 52);
    if exp >= 52 {
        significand << exp.saturating_sub(52)
    } else {
        significand >> (52_u64.saturating_sub(exp))
    }
}

/// Accumulates a terminating domain's minor allocation counters into process-wide retired totals.
///
/// # Arguments
/// * `minor_words` - Domain's final cumulative minor-allocated words.
/// * `promoted_words` - Domain's final cumulative promoted words.
/// * `minor_collections` - Domain's final completed minor GC count.
pub fn record_retired_domain_minor_stats(
    minor_words: u64,
    promoted_words: u64,
    minor_collections: u64,
) {
    let _ = RETIRED_MINOR_WORDS.fetch_add(minor_words, Ordering::Relaxed);
    let _ = RETIRED_PROMOTED_WORDS.fetch_add(promoted_words, Ordering::Relaxed);
    let _ = RETIRED_MINOR_COLLECTIONS.fetch_add(minor_collections, Ordering::Relaxed);
}

/// Returns the retired minor statistics tuple `(minor_words, promoted_words, minor_collections)`.
///
/// # Returns
/// Cumulative counters from previously detached secondary domains.
#[must_use]
pub fn retired_domain_minor_totals() -> (u64, u64, u64) {
    (
        RETIRED_MINOR_WORDS.load(Ordering::Relaxed),
        RETIRED_PROMOTED_WORDS.load(Ordering::Relaxed),
        RETIRED_MINOR_COLLECTIONS.load(Ordering::Relaxed),
    )
}

/// Parses and applies an 11-field `Gc.control` record (`caml_gc_set`).
///
/// # Arguments
/// * `params` - Slice of raw OCaml arguments (`[ctrl_record]`, or empty for no-op smoke calls).
///
/// # Returns
/// `Val_unit` encoded as `i64`.
pub(crate) fn handle_caml_gc_set(params: &[i64]) -> i64 {
    let Some(&raw_ctrl) = params.first() else {
        return RuntimeValue::UNIT.raw().cast_signed();
    };
    let ctrl_rv = RuntimeValue::from_raw(raw_ctrl.cast_unsigned());
    if ctrl_rv.is_immediate() {
        raise_named_with_rust_str("Invalid_argument", "Gc.set: expected control record");
    }
    // SAFETY: `ctrl_rv` is a non-immediate heap block passed to `Gc.set`.
    let hdr = or_raise_invalid_arg(unsafe { ctrl_rv.read_header() });
    if hdr.wosize_words < 11 {
        raise_named_with_rust_str(
            "Invalid_argument",
            "Gc.set: control record requires 11 fields",
        );
    }
    let mut fields = [0_i64; 11];
    for (idx, dst) in fields.iter_mut().enumerate() {
        // SAFETY: `hdr.wosize_words >= 11` was checked above.
        let fv = or_raise_invalid_arg(unsafe { ctrl_rv.read_field(idx) });
        *dst = or_raise_invalid_arg(fv.to_int63()).raw();
    }
    let [
        minor_sz,
        major_inc,
        space_ovh,
        verbose,
        max_ovh,
        stack_lim,
        alloc_pol,
        win_sz,
        major_custom_ratio,
        minor_custom_ratio,
        minor_custom_limit,
    ] = fields;
    let clamped_minor = MinorHeapWords::clamped(usize::try_from(minor_sz.max(1)).unwrap_or(4096));
    let clamped_inc = MajorSliceIncrement::new(usize::try_from(major_inc.max(0)).unwrap_or(15));
    let clamped_ovh = SpaceOverheadPct::clamped(u32::try_from(space_ovh.max(1)).unwrap_or(120));
    let updated = GcControlParams {
        minor_heap_size: i64::try_from(clamped_minor.words()).unwrap_or(262_144),
        major_heap_increment: i64::try_from(clamped_inc.value()).unwrap_or(15),
        space_overhead: i64::from(clamped_ovh.percent()),
        verbose: verbose.max(0),
        max_overhead: max_ovh.max(0),
        stack_limit: stack_lim.max(1024),
        allocation_policy: alloc_pol.clamp(0, 2),
        window_size: win_sz.clamp(1, 50),
        custom_major_ratio: major_custom_ratio.max(1),
        custom_minor_ratio: minor_custom_ratio.max(1),
        custom_minor_max_size: minor_custom_limit.max(0),
    };
    with_thread_domain(|tctx| {
        tctx.runparam.minor_heap = clamped_minor;
        tctx.runparam.major_slice = clamped_inc;
        tctx.runparam.space_overhead = clamped_ovh;
    });
    with_global_inner(|inner| {
        inner.gc_control = Some(updated);
    });
    RuntimeValue::UNIT.raw().cast_signed()
}

/// Builds the 11-field `Gc.control` record for `caml_gc_get`.
///
/// # Returns
/// Tagged heap pointer to the allocated `Gc.control` block.
pub(crate) fn handle_caml_gc_get() -> i64 {
    let fallback_cfg = with_thread_domain(|tctx| tctx.runparam);
    let res = with_global_inner(|inner| -> OlangResult<RuntimeValue> {
        let ctrl = inner
            .gc_control
            .unwrap_or_else(|| GcControlParams::from_runparam(fallback_cfg));
        let ti = |n: i64| RuntimeValue::from_i64_wrapping(n).raw();
        let words = [
            ti(ctrl.minor_heap_size),
            ti(ctrl.major_heap_increment),
            ti(ctrl.space_overhead),
            ti(ctrl.verbose),
            ti(ctrl.max_overhead),
            ti(ctrl.stack_limit),
            ti(ctrl.allocation_policy),
            ti(ctrl.window_size),
            ti(ctrl.custom_major_ratio),
            ti(ctrl.custom_minor_ratio),
            ti(ctrl.custom_minor_max_size),
        ];
        let wo11 = Wosize::new(11)?;
        let blk = inner.major_heap.alloc_shr(
            wo11,
            BlockTag::Structured(0),
            RuntimeValue::UNIT.raw(),
            None,
        )?;
        // SAFETY: `blk` was freshly allocated with 11 words.
        unsafe { write_block_words_unchecked(blk, &words) };
        Ok(blk)
    });
    or_raise_invalid_arg(res).raw().cast_signed()
}

/// GC-rooted wrapper holding a `Box<u64>` registered in `GlobalRootSet`.
pub struct PinnedGcRoot {
    /// Heap-pinned 64-bit OCaml `RuntimeValue` slot registered with `GlobalRootSet`.
    slot: Box<u64>,
}

impl PinnedGcRoot {
    /// Allocates and registers a pinned GC root holding `val`.
    ///
    /// # Arguments
    /// * `val` - Initial [`RuntimeValue`] to pin.
    ///
    /// # Returns
    /// Registered [`PinnedGcRoot`].
    fn register(val: RuntimeValue) -> Self {
        let mut slot = Box::new(val.raw());
        let ptr = &raw mut *slot;
        with_global_roots_write(|roots| {
            let _ = roots.register_global(ptr);
        });
        Self { slot }
    }

    /// Reads the current (possibly GC-forwarded) [`RuntimeValue`] stored in this pinned slot.
    ///
    /// # Returns
    /// Current [`RuntimeValue`].
    fn read(&self) -> RuntimeValue {
        RuntimeValue::from_raw(*self.slot)
    }

    /// Unregisters this slot from `GlobalRootSet` and frees its heap box, returning the final value.
    ///
    /// # Returns
    /// Final [`RuntimeValue`] before unregistration.
    fn unregister_and_free(mut self) -> RuntimeValue {
        let val = RuntimeValue::from_raw(*self.slot);
        let ptr = &raw mut *self.slot;
        with_global_roots_write(|roots| {
            roots.remove_global(ptr);
        });
        val
    }
}

/// Metadata for an active or stopped (not-yet-discarded) `Gc.Memprof` session.
struct MemprofSession {
    /// Per-word sampling probability in `[0.0, 1.0]`.
    sampling_rate: f64,
    /// Maximum callstack frames captured per sample.
    callstack_size: usize,
    /// Fractional sample accumulator (`+= sampling_rate * alloc_words`).
    word_accumulator: f64,
    /// Pinned 5-field `Gc.Memprof.tracker` record `{ alloc_minor; alloc_major; promote; dealloc_minor; dealloc_major }`.
    tracker_root: PinnedGcRoot,
    /// Whether `caml_memprof_stop` has been called on this session.
    stopped: bool,
}

/// Tracked minor-heap block awaiting promotion or minor-GC death.
struct TrackedMinorEntry {
    /// Owning `Memprof` session identifier.
    session_id: i64,
    /// Owning domain identifier whose nursery holds `young_raw`.
    domain_id: usize,
    /// Raw 64-bit `RuntimeValue` address inside `[young_start, young_end)`.
    young_raw: u64,
    /// Pinned user payload `'minor` returned by `tracker.alloc_minor`.
    user_payload: PinnedGcRoot,
}

/// Tracked major-heap block awaiting major-GC sweep deallocation.
struct TrackedMajorEntry {
    /// Owning `Memprof` session identifier.
    session_id: i64,
    /// Raw 64-bit `RuntimeValue` address in `MajorHeap`.
    major_raw: u64,
    /// Pinned user payload `'major` returned by `tracker.alloc_major` or `tracker.promote`.
    user_payload: PinnedGcRoot,
}

/// Global synchronized `Gc.Memprof` registry.
#[derive(Default)]
struct MemprofRegistry {
    /// Currently active (running) session ID, if any.
    active_session: Option<i64>,
    /// Live (running or stopped, not yet discarded) sessions keyed by `session_id`.
    sessions: BTreeMap<i64, MemprofSession>,
    /// Sampled minor blocks with `Some 'minor` payloads.
    tracked_minor: Vec<TrackedMinorEntry>,
    /// Sampled major blocks with `Some 'major` payloads.
    tracked_major: Vec<TrackedMajorEntry>,
}

/// Returns the global [`MemprofRegistry`] mutex.
///
/// # Returns
/// Static mutex-guarded [`MemprofRegistry`].
fn memprof_registry() -> &'static Mutex<MemprofRegistry> {
    static REG: OnceLock<Mutex<MemprofRegistry>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(MemprofRegistry::default()))
}

/// Starts a statistical `Gc.Memprof` profiling session (`caml_memprof_start`).
///
/// # Arguments
/// * `params` - `[rate_float, callstack_size_int, tracker_record]` (or empty for 0-arg smoke call).
///
/// # Returns
/// Tagged raw session handle (`Val_int(session_id)`).
pub(crate) fn handle_caml_memprof_start(params: &[i64]) -> i64 {
    if params.is_empty() {
        return RuntimeValue::from_i64_wrapping(0).raw().cast_signed();
    }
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
    let sp_anchor: u64 = 0;
    let [promoted_tracker] = super::concurrency_and_gc::ensure_promoted_to_major(
        [tracker_rv],
        (&raw const sp_anchor).addr(),
    );
    let pinned_tracker = PinnedGcRoot::register(promoted_tracker);
    let sid = NEXT_MEMPROF_SESSION_ID.fetch_add(1, Ordering::Relaxed);
    let mut guard = memprof_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if guard.active_session.is_some() {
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
            stopped: false,
        },
    );
    guard.active_session = Some(sid);
    MEMPROF_SAMPLING_ACTIVE.store(rate > 0.0, Ordering::Release);
    drop(guard);
    RuntimeValue::from_i64_wrapping(sid).raw().cast_signed()
}

/// Stops the currently running `Gc.Memprof` session (`caml_memprof_stop`).
///
/// # Returns
/// `Val_unit` encoded as `i64`.
pub fn handle_caml_memprof_stop() -> i64 {
    MEMPROF_SAMPLING_ACTIVE.store(false, Ordering::Release);
    {
        let mut guard = memprof_registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(sid) = guard.active_session.take() {
            let _ = guard.sessions.get_mut(&sid).map(|sess| sess.stopped = true);
        }
    }
    RuntimeValue::UNIT.raw().cast_signed()
}

/// Discards all remaining tracked entries and tracker roots for a stopped `Gc.Memprof` session (`caml_memprof_discard`).
///
/// # Arguments
/// * `params` - `[raw_session_int]` (or empty for 0-arg smoke call).
///
/// # Returns
/// `Val_unit` encoded as `i64`.
pub(crate) fn handle_caml_memprof_discard(params: &[i64]) -> i64 {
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
        if guard.active_session == Some(sid) {
            drop(guard);
            raise_named_with_rust_str("Failure", "Gc.Memprof.discard: profile is still running");
        }
        let mut roots = Vec::new();
        if let Some(sess) = guard.sessions.remove(&sid) {
            roots.push(sess.tracker_root);
        }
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

/// Fast-path inline check before calling [`maybe_sample_allocation_slow`].
///
/// # Arguments
/// * `allocated_blk` - Newly allocated minor or major block [`RuntimeValue`].
/// * `size_words` - Payload `wosize` in 64-bit words.
/// * `is_minor` - `true` if `allocated_blk` resides in the calling domain's minor nursery.
/// * `source` - [`MemprofAllocSource`] origin classification.
#[inline]
pub(crate) fn maybe_sample_allocation(
    allocated_blk: RuntimeValue,
    size_words: u64,
    is_minor: bool,
    source: MemprofAllocSource,
) {
    if !MEMPROF_SAMPLING_ACTIVE.load(Ordering::Relaxed) || size_words == 0 {
        return;
    }
    maybe_sample_allocation_slow(allocated_blk, size_words, is_minor, source);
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

/// Slow-path statistical sampler invoked only when `MEMPROF_SAMPLING_ACTIVE` is `true`.
///
/// # Arguments
/// * `allocated_blk` - Newly allocated minor or major block [`RuntimeValue`].
/// * `size_words` - Payload `wosize` in 64-bit words.
/// * `is_minor` - `true` if `allocated_blk` resides in the calling domain's minor nursery.
/// * `source` - [`MemprofAllocSource`] origin classification.
#[cold]
fn maybe_sample_allocation_slow(
    allocated_blk: RuntimeValue,
    size_words: u64,
    is_minor: bool,
    source: MemprofAllocSource,
) {
    if IN_MEMPROF_CALLBACK.with(Cell::get) {
        return;
    }
    let sample_plan = {
        let mut guard = memprof_registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let plan = guard
            .active_session
            .and_then(|sid| guard.sessions.get_mut(&sid).map(|s| (sid, s)))
            .and_then(|(sid, sess)| {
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
                    Some((sid, n_u64, sess.callstack_size, sess.tracker_root.read()))
                }
            });
        drop(guard);
        plan
    };
    let Some((sid, n_samples, stack_depth, tracker_rv)) = sample_plan else {
        return;
    };
    let blk_pin = PinnedGcRoot::register(allocated_blk);
    let callstack_rv = super::backtrace::capture_current_callstack_value(stack_depth);
    let alloc_rec_res = with_global_inner(|inner| -> OlangResult<RuntimeValue> {
        let wo4 = Wosize::new(4)?;
        let rec = inner.major_heap.alloc_shr(
            wo4,
            BlockTag::Structured(0),
            RuntimeValue::UNIT.raw(),
            None,
        )?;
        let words = [
            RuntimeValue::from_i64_wrapping(i64::try_from(n_samples).unwrap_or(1)).raw(),
            RuntimeValue::from_i64_wrapping(i64::try_from(size_words).unwrap_or(1)).raw(),
            source.to_tagged_raw(),
            callstack_rv.raw(),
        ];
        // SAFETY: `rec` has 4 words matching `Gc.Memprof.allocation`.
        unsafe { write_block_words_unchecked(rec, &words) };
        Ok(rec)
    });
    // SAFETY: `tracker_rv` was validated to have `>= 5` fields on `caml_memprof_start`.
    let opt_ret = alloc_rec_res
        .ok()
        .zip(unsafe { tracker_rv.read_field(usize::from(!is_minor)) }.ok())
        .and_then(|(alloc_rec, cb_fn)| invoke_memprof_callback(cb_fn, alloc_rec));
    let current_blk = blk_pin.unregister_and_free();
    let Some(user_val) = opt_ret.and_then(decode_ocaml_option) else {
        return;
    };
    record_sampled_block(sid, current_blk, is_minor, user_val);
}

/// Stores a newly sampled minor or major block and its pinned user payload in [`MemprofRegistry`].
///
/// # Arguments
/// * `sid` - Active `Memprof` session ID.
/// * `current_blk` - Current (possibly promoted during callback) sampled block [`RuntimeValue`].
/// * `was_minor` - Whether `current_blk` started in the minor nursery before callback invocation.
/// * `user_val` - User tracker payload `'minor` or `'major`.
fn record_sampled_block(
    sid: i64,
    current_blk: RuntimeValue,
    was_minor: bool,
    user_val: RuntimeValue,
) {
    let (dom_id, still_young) = with_thread_domain(|tctx| {
        let ys = tctx.state.young_start.addr();
        let ye = tctx.state.young_end.addr();
        let addr = usize::try_from(current_blk.raw()).unwrap_or(0);
        (
            tctx.state.domain_id_typed().0,
            was_minor && (ys..ye).contains(&addr),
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
pub enum PendingMinorMemprofAction {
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

/// Inspects any sampled minor blocks on `domain_id` right after Cheney evacuation (before `young_ptr`
/// arena memory is overwritten) and extracts [`PendingMinorMemprofAction`]s to run outside GC locks.
///
/// # Arguments
/// * `domain_id` - Promoting domain identifier.
///
/// # Returns
/// Vector of promotion / minor-deallocation actions to execute after dropping GC locks.
#[must_use]
pub fn collect_post_minor_memprof_actions(domain_id: usize) -> Vec<PendingMinorMemprofAction> {
    let mut guard = memprof_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if guard.tracked_minor.is_empty() {
        return Vec::new();
    }
    let mut actions = Vec::new();
    let old = core::mem::take(&mut guard.tracked_minor);
    for entry in old {
        if entry.domain_id != domain_id {
            guard.tracked_minor.push(entry);
            continue;
        }
        let tracker = guard
            .sessions
            .get(&entry.session_id)
            .map_or(RuntimeValue::UNIT, |s| s.tracker_root.read());
        let ptr = core::ptr::with_exposed_provenance::<u64>(
            usize::try_from(entry.young_raw).unwrap_or(0),
        );
        // SAFETY: `entry.young_raw` lies inside `domain_id`'s mapped minor nursery just evacuated by Cheney GC.
        let hdr = DecodedHeader::from_raw(unsafe { ptr.sub(1).read() });
        if hdr.color == GcColor::Three {
            // SAFETY: Cheney evacuation stored the forwarded `MajorHeap` address in `ptr[0]`.
            let forwarded_major = unsafe { ptr.read() };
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

/// Executes [`PendingMinorMemprofAction`]s (`promote` and `dealloc_minor`) outside GC locks.
///
/// # Arguments
/// * `actions` - Drained actions from [`collect_post_minor_memprof_actions`].
pub(crate) fn run_post_minor_memprof_actions(actions: Vec<PendingMinorMemprofAction>) {
    for act in actions {
        match act {
            PendingMinorMemprofAction::Promoted {
                session_id,
                major_raw,
                tracker,
                payload,
            } => {
                let minor_val = payload.unregister_and_free();
                // SAFETY: `tracker` is a 5-field `Gc.Memprof.tracker` block (`field 2 = promote`).
                let maj_opt = unsafe { tracker.read_field(2) }
                    .ok()
                    .and_then(|promote_fn| invoke_memprof_callback(promote_fn, minor_val))
                    .and_then(decode_ocaml_option);
                if let Some(maj_user) = maj_opt {
                    record_sampled_block(
                        session_id,
                        RuntimeValue::from_raw(major_raw),
                        false,
                        maj_user,
                    );
                }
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
