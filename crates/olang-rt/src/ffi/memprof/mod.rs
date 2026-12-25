// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Deferred safe statistical memory profiler (`Gc.Memprof`) and `Gc.control` runtime tunables.
//!
//! Implements per-domain geometric `young_limit` triggers, deferred safepoint callback queues,
//! retired domain counters, and OCaml 5.5 `Gc.Tweak` parameters.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use olang_error::OlangResult;
use olang_types::ocaml_abi::{BlockTag, OcamlInt63, Wosize};

use crate::config::{MajorSliceIncrement, MinorHeapWords, OcamlRunparamConfig, SpaceOverheadPct};
use crate::domain::{CamlDomainState, STW_INTERRUPT_LIMIT};
use crate::value::RuntimeValue;

use super::{
    or_raise_invalid_arg, raise_named_with_rust_str, with_global_inner, with_global_roots_write,
    with_thread_domain, write_block_words_unchecked,
};

/// `Gc.Memprof` session lifecycle, deferred allocation sampling, and tracker callback delivery.
mod sampling_and_callbacks;
pub(in crate::ffi) use sampling_and_callbacks::{
    PendingMinorMemprofAction, collect_post_minor_memprof_actions,
    drain_pending_memprof_samples_at_safepoint, handle_caml_memprof_discard,
    handle_caml_memprof_start, handle_caml_memprof_stop_checked, maybe_sample_allocation,
    run_post_minor_memprof_actions, try_advance_inline_memprof_trigger_at_safepoint,
};
pub use sampling_and_callbacks::{handle_caml_memprof_stop, run_post_major_memprof_deallocs};

/// Fast-path decrement of [`ACTIVE_MEMPROF_DOMAIN_SESSIONS`] paired 1-to-1 with active session registration.
pub(super) fn decrement_active_memprof_domain_sessions() {
    let _ = ACTIVE_MEMPROF_DOMAIN_SESSIONS.fetch_sub(1, Ordering::AcqRel);
}

/// Fast relaxed count of domains with an active `Gc.Memprof` session (`sampling_rate > 0.0`).
pub(super) static ACTIVE_MEMPROF_DOMAIN_SESSIONS: AtomicUsize = AtomicUsize::new(0);

/// Fast relaxed indicator showing whether any domain has deferred `Gc.Memprof` samples awaiting callback execution.
pub(super) static PENDING_MEMPROF_SAMPLES_PRESENT: AtomicBool = AtomicBool::new(false);

/// Monotonic generator for `Gc.Memprof` raw session identifiers (`>= 1`).
pub(super) static NEXT_MEMPROF_SESSION_ID: AtomicI64 = AtomicI64::new(1);

/// Cumulative minor-allocated words retired from terminated secondary domains.
static RETIRED_MINOR_WORDS: AtomicU64 = AtomicU64::new(0);

/// Cumulative promoted words retired from terminated secondary domains.
static RETIRED_PROMOTED_WORDS: AtomicU64 = AtomicU64::new(0);

/// Cumulative minor GC cycle count retired from terminated secondary domains.
static RETIRED_MINOR_COLLECTIONS: AtomicU64 = AtomicU64::new(0);

/// Cached atomic value for `Gc.Tweak` `"satb_buffer_flush_threshold"` (default `256`).
static TWEAK_SATB_FLUSH_THRESHOLD: AtomicUsize = AtomicUsize::new(256);

/// Cached atomic value for `Gc.Tweak` `"major_slice_min_work"` (default `512`).
static TWEAK_MAJOR_SLICE_MIN_WORK: AtomicUsize = AtomicUsize::new(512);

/// Lock-free cached `Gc.control.stack_limit` in 64-bit words (default `1,048,576` words = `8 MiB`).
static ACTIVE_GC_STACK_LIMIT_WORDS: AtomicUsize = AtomicUsize::new(1_048_576);

/// Reads the currently configured `Gc.control.stack_limit` in 64-bit words without locking `GlobalFfiInner`.
///
/// # Returns
/// Maximum per-fiber chained stack capacity in 64-bit words (`>= 256`).
#[must_use]
pub(crate) fn active_gc_stack_limit_words() -> usize {
    ACTIVE_GC_STACK_LIMIT_WORDS.load(Ordering::Relaxed)
}

thread_local! {
    /// Per-thread re-entrancy guard suppressing recursive sampling while executing `Memprof` callbacks.
    pub(super) static IN_MEMPROF_CALLBACK: Cell<bool> = const { Cell::new(false) };
}

/// Heap generation where a sampled allocation originated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MemprofAllocGeneration {
    /// Allocated inside the calling domain's minor bump nursery.
    MinorNursery,
    /// Allocated directly inside the shared `MajorHeap`.
    SharedMajor,
}

/// Origin tag for a sampled allocation matching `Gc.Memprof.allocation_source` in `stdlib/gc.mli`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MemprofAllocSource {
    /// Standard heap allocation (`Normal = 0`).
    Normal,
    /// Allocation produced during unmarshaling (`Marshal = 1`).
    Marshal,
    /// Custom or `Bigarray` block allocation (`Custom = 2`).
    Custom,
    /// Memory-mapped `Bigarray` file allocation (`Map_file = 3`).
    #[cfg(unix)]
    MapFile,
}

impl MemprofAllocSource {
    /// Encodes this source into its tagged OCaml constructor ordinal (`Val_int(0..3)`).
    ///
    /// # Returns
    /// Raw `u64` tagged integer word.
    #[must_use]
    pub(super) const fn to_tagged_raw(self) -> u64 {
        let ord = match self {
            Self::Normal => 0,
            Self::Marshal => 1,
            Self::Custom => 2,
            #[cfg(unix)]
            Self::MapFile => 3,
        };
        RuntimeValue::from_i64_wrapping(ord).raw()
    }
}

/// Per-domain statistical minor-nursery trigger state integrated into [`CamlDomainState::young_limit`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct DomainMemprofTrigger {
    /// `SplitMix64` PRNG state for geometric/exponential inter-sample word draws.
    prng_state: u64,
    /// Target `young_ptr` byte address triggering the next minor sample (`0` when inactive).
    pub(crate) young_trigger_addr: u64,
    /// Active sampling probability in `(0.0, 1.0]` on this domain (`0.0` when inactive).
    pub(crate) active_rate: f64,
}

impl DomainMemprofTrigger {
    /// Creates an inactive [`DomainMemprofTrigger`] seeded from `domain_id`.
    ///
    /// # Arguments
    /// * `domain_id` - Owning zero-based domain index.
    ///
    /// # Returns
    /// Seeded [`DomainMemprofTrigger`].
    #[must_use]
    pub(crate) fn new(domain_id: usize) -> Self {
        let seed_mix = u64::try_from(domain_id)
            .unwrap_or(0)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ 0xBF58_476D_1CE4_E5B9;
        Self {
            prng_state: seed_mix.max(1),
            young_trigger_addr: 0,
            active_rate: 0.0,
        }
    }

    /// Draws the next positive word distance (`>= 1`) from an exponential/geometric distribution at `rate`.
    ///
    /// # Arguments
    /// * `rate` - Per-word sampling probability in `(0.0, 1.0]`.
    ///
    /// # Returns
    /// Positive word skip distance (`1` when `rate >= 1.0`).
    fn next_word_skip(&mut self, rate: f64) -> u64 {
        if rate >= 1.0 {
            return 1;
        }
        // SplitMix64 step producing uniform `u` in `(0.0, 1.0)`.
        self.prng_state = self.prng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.prng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let mantissa = (z >> 11) | 1_u64;
        let u = u64_to_f64(mantissa) * (1.0 / 9_007_199_254_740_992.0);
        let draw = (-u.ln() / rate).ceil();
        f64_nonneg_trunc_to_u64(draw).max(1)
    }

    /// Re-arms `young_trigger_addr` below `state.young_ptr` and atomically publishes it into
    /// `state.young_limit` without overwriting an active [`STW_INTERRUPT_LIMIT`].
    ///
    /// # Arguments
    /// * `state` - Owning [`CamlDomainState`].
    pub(crate) fn rearm_for_domain_state(&mut self, state: &CamlDomainState) {
        self.rearm_past_allocation(state, 0);
    }

    /// Re-arms `young_trigger_addr` below `state.young_ptr - pending_alloc_bytes` for a retrying bump allocation.
    ///
    /// Guarantees that `pending_alloc_bytes` succeeds when `young_ptr - pending_alloc_bytes >= young_start`
    /// while arming the next statistical trigger below the post-allocation `young_ptr`.
    ///
    /// # Arguments
    /// * `state` - Owning [`CamlDomainState`].
    /// * `pending_alloc_bytes` - Byte size (`(wosize + 1) * 8`) of the retrying bump allocation (`0` if none).
    pub(crate) fn rearm_past_allocation(
        &mut self,
        state: &CamlDomainState,
        pending_alloc_bytes: u64,
    ) {
        let target_limit = if self.active_rate <= 0.0 {
            self.young_trigger_addr = 0;
            state.normal_young_limit()
        } else {
            let skip_bytes = self.next_word_skip(self.active_rate).saturating_mul(8);
            let post_yp = state.young_ptr.raw().saturating_sub(pending_alloc_bytes);
            let trig = post_yp
                .saturating_sub(skip_bytes)
                .max(state.young_start.raw());
            self.young_trigger_addr = trig;
            trig
        };
        let cur = state.young_limit.load(Ordering::Acquire);
        if cur != STW_INTERRUPT_LIMIT {
            let _ = state.young_limit.compare_exchange(
                cur,
                target_limit,
                Ordering::AcqRel,
                Ordering::Relaxed,
            );
        }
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
        stack_limit: stack_lim.max(256),
        allocation_policy: alloc_pol.clamp(0, 2),
        window_size: win_sz.clamp(1, 50),
        custom_major_ratio: major_custom_ratio.max(1),
        custom_minor_ratio: minor_custom_ratio.max(1),
        custom_minor_max_size: minor_custom_limit.max(0),
    };
    ACTIVE_GC_STACK_LIMIT_WORDS.store(
        usize::try_from(updated.stack_limit).unwrap_or(1_048_576),
        Ordering::Relaxed,
    );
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

/// Named OCaml 5.5 `Gc.Tweak` parameter descriptor `(name, default_value)`.
const KNOWN_GC_TWEAKS: [(&str, i64); 6] = [
    ("compaction_sparse_threshold_pct", 50),
    ("major_slice_min_work", 512),
    ("mark_stack_prune_factor", 32),
    ("minor_gc_work_steal_batch", 64),
    ("satb_buffer_flush_threshold", 256),
    ("small_heap_limit", 65_536),
];

/// Returns the synchronized OCaml 5.5 `Gc.Tweak` override map (`name -> current_nondefault_value`).
///
/// # Returns
/// Static mutex-guarded tweak map.
fn gc_tweak_table() -> &'static Mutex<BTreeMap<&'static str, i64>> {
    static TWEAKS: OnceLock<Mutex<BTreeMap<&'static str, i64>>> = OnceLock::new();
    TWEAKS.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Looks up a canonical `Gc.Tweak` parameter entry by `query`.
///
/// # Arguments
/// * `query` - User-supplied parameter name.
///
/// # Returns
/// `Some((canonical_name, default_val))` if known.
fn lookup_known_tweak(query: &str) -> Option<(&'static str, i64)> {
    KNOWN_GC_TWEAKS
        .iter()
        .copied()
        .find(|&(name, _)| name == query)
}

/// Returns the active `satb_buffer_flush_threshold` tunable (`Gc.Tweak`).
///
/// # Returns
/// Current SATB flush threshold (`>= 1`).
#[must_use]
pub(crate) fn tweak_satb_flush_threshold() -> usize {
    TWEAK_SATB_FLUSH_THRESHOLD.load(Ordering::Relaxed).max(1)
}

/// Returns the active `major_slice_min_work` tunable (`Gc.Tweak`).
///
/// # Returns
/// Current minimum major slice work units (`>= 1`).
#[must_use]
pub(crate) fn tweak_major_slice_min_work() -> usize {
    TWEAK_MAJOR_SLICE_MIN_WORK.load(Ordering::Relaxed).max(1)
}

/// Implements OCaml 5.5 `caml_gc_tweak_set : string -> int -> unit`.
///
/// # Arguments
/// * `params` - `[name_string, value_int]`.
///
/// # Returns
/// `Val_unit`.
pub(crate) fn handle_caml_gc_tweak_set(params: &[i64]) -> i64 {
    let (Some(&name_raw), Some(&val_raw)) = (params.first(), params.get(1)) else {
        raise_named_with_rust_str("Invalid_argument", "Gc.Tweak.set: expected 2 arguments");
    };
    let name_rv = RuntimeValue::from_raw(name_raw.cast_unsigned());
    // SAFETY: Caller passes an OCaml `String_tag` block for `name`.
    let name_bytes = or_raise_invalid_arg(unsafe { name_rv.string_bytes() }).to_vec();
    let name_str = std::str::from_utf8(&name_bytes).unwrap_or("");
    let Some((canon_name, default_val)) = lookup_known_tweak(name_str) else {
        raise_named_with_rust_str(
            "Invalid_argument",
            &format!("Gc.Tweak.set: unknown parameter '{name_str}'"),
        );
    };
    let new_val = or_raise_invalid_arg(
        RuntimeValue::from_raw(val_raw.cast_unsigned())
            .to_int63()
            .map(OcamlInt63::raw),
    );
    if canon_name == "satb_buffer_flush_threshold" {
        TWEAK_SATB_FLUSH_THRESHOLD.store(
            usize::try_from(new_val.max(1)).unwrap_or(256),
            Ordering::Relaxed,
        );
    } else if canon_name == "major_slice_min_work" {
        TWEAK_MAJOR_SLICE_MIN_WORK.store(
            usize::try_from(new_val.max(1)).unwrap_or(512),
            Ordering::Relaxed,
        );
    }
    let mut guard = gc_tweak_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if new_val == default_val {
        guard.remove(canon_name);
    } else {
        guard.insert(canon_name, new_val);
    }
    drop(guard);
    RuntimeValue::UNIT.raw().cast_signed()
}

/// Implements OCaml 5.5 `caml_gc_tweak_get : string -> int`.
///
/// # Arguments
/// * `params` - `[name_string]`.
///
/// # Returns
/// Tagged integer value of the requested tweak parameter.
pub(crate) fn handle_caml_gc_tweak_get(params: &[i64]) -> i64 {
    let Some(&name_raw) = params.first() else {
        raise_named_with_rust_str("Invalid_argument", "Gc.Tweak.get: expected 1 argument");
    };
    let name_rv = RuntimeValue::from_raw(name_raw.cast_unsigned());
    // SAFETY: Caller passes an OCaml `String_tag` block for `name`.
    let name_bytes = or_raise_invalid_arg(unsafe { name_rv.string_bytes() }).to_vec();
    let name_str = std::str::from_utf8(&name_bytes).unwrap_or("");
    let Some((canon_name, default_val)) = lookup_known_tweak(name_str) else {
        raise_named_with_rust_str(
            "Invalid_argument",
            &format!("Gc.Tweak.get: unknown parameter '{name_str}'"),
        );
    };
    let cur = gc_tweak_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(canon_name)
        .copied()
        .unwrap_or(default_val);
    RuntimeValue::from_i64_wrapping(cur).raw().cast_signed()
}

/// Implements OCaml 5.5 `caml_gc_tweak_list_active : unit -> (string * int) list`.
///
/// # Returns
/// Tagged OCaml `(string * int) list` of currently modified tweak parameters.
pub(crate) fn handle_caml_gc_tweak_list_active() -> i64 {
    let active: Vec<(&'static str, i64)> = gc_tweak_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
        .map(|(&k, &v)| (k, v))
        .collect();
    if active.is_empty() {
        return RuntimeValue::EMPTY_LIST.raw().cast_signed();
    }
    let list_res = with_global_inner(|inner| -> OlangResult<RuntimeValue> {
        let mut head = RuntimeValue::EMPTY_LIST;
        let two = Wosize::new(2)?;
        for &(name, val) in active.iter().rev() {
            let s_blk = inner.major_heap.alloc_string(name.as_bytes())?;
            let pair = inner.major_heap.alloc_shr(
                two,
                BlockTag::Structured(0),
                RuntimeValue::UNIT.raw(),
                None,
            )?;
            let v_word = RuntimeValue::from_i64_wrapping(val).raw();
            // SAFETY: `pair` has 2 words.
            unsafe { write_block_words_unchecked(pair, &[s_blk.raw(), v_word]) };
            let cons = inner.major_heap.alloc_shr(
                two,
                BlockTag::Structured(0),
                RuntimeValue::UNIT.raw(),
                None,
            )?;
            // SAFETY: `cons` has 2 words `[pair, head]`.
            unsafe { write_block_words_unchecked(cons, &[pair.raw(), head.raw()]) };
            head = cons;
        }
        Ok(head)
    });
    or_raise_invalid_arg(list_res).raw().cast_signed()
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
    pub(super) fn register(val: RuntimeValue) -> Self {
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
    pub(super) fn read(&self) -> RuntimeValue {
        RuntimeValue::from_raw(*self.slot)
    }

    /// Unregisters this slot from `GlobalRootSet` and frees its heap box, returning the final value.
    ///
    /// # Returns
    /// Final [`RuntimeValue`] before unregistration.
    pub(super) fn unregister_and_free(mut self) -> RuntimeValue {
        let val = RuntimeValue::from_raw(*self.slot);
        let ptr = &raw mut *self.slot;
        with_global_roots_write(|roots| {
            roots.remove_global(ptr);
        });
        val
    }
}

/// Metadata for an active or stopped (not-yet-discarded) `Gc.Memprof` session.
pub(super) struct MemprofSession {
    /// Per-word sampling probability in `[0.0, 1.0]`.
    pub(super) sampling_rate: f64,
    /// Maximum callstack frames captured per sample.
    pub(super) callstack_size: usize,
    /// Fractional sample accumulator (`+= sampling_rate * alloc_words`).
    pub(super) word_accumulator: f64,
    /// Pinned 5-field `Gc.Memprof.tracker` record `{ alloc_minor; alloc_major; promote; dealloc_minor; dealloc_major }`.
    pub(super) tracker_root: PinnedGcRoot,
    /// Number of domains currently sampling under this session (`0` once stopped across all participating domains).
    pub(super) attached_domains: usize,
    /// Whether `caml_memprof_stop` has been called on this session.
    pub(super) stopped: bool,
}

/// Deferred allocation sample queued without running OCaml code inside `<caml/alloc.h>` C entrypoints.
pub(crate) struct DeferredMemprofSample {
    /// Owning `Memprof` session identifier.
    pub(super) session_id: i64,
    /// Allocating domain identifier.
    pub(super) domain_id: usize,
    /// Raw 64-bit `RuntimeValue` block address at allocation time.
    pub(super) block_raw: u64,
    /// Generation where `block_raw` was allocated (`MinorNursery` vs `SharedMajor`).
    pub(super) generation: MemprofAllocGeneration,
    /// Payload `wosize` in words.
    pub(super) size_words: u64,
    /// Sample multiplicity (`>= 1`).
    pub(super) n_samples: u64,
    /// Origin tag (`Normal`, `Marshal`, `Custom`, `MapFile`).
    pub(super) source: MemprofAllocSource,
    /// Raw return-PC callstack captured without OCaml heap allocation.
    pub(super) callstack_pcs: Vec<u64>,
}

/// Tracked minor-heap block awaiting promotion or minor-GC death.
pub(super) struct TrackedMinorEntry {
    /// Owning `Memprof` session identifier.
    pub(super) session_id: i64,
    /// Owning domain identifier whose nursery holds `young_raw`.
    pub(super) domain_id: usize,
    /// Raw 64-bit `RuntimeValue` address inside `[young_start, young_end)`.
    pub(super) young_raw: u64,
    /// Pinned user payload `'minor` returned by `tracker.alloc_minor`.
    pub(super) user_payload: PinnedGcRoot,
}

/// Tracked major-heap block awaiting major-GC sweep deallocation.
pub(super) struct TrackedMajorEntry {
    /// Owning `Memprof` session identifier.
    pub(super) session_id: i64,
    /// Raw 64-bit `RuntimeValue` address in `MajorHeap`.
    pub(super) major_raw: u64,
    /// Pinned user payload `'major` returned by `tracker.alloc_major` or `tracker.promote`.
    pub(super) user_payload: PinnedGcRoot,
}

/// Synchronized `Gc.Memprof` registry supporting per-domain inherited sessions and deferred callbacks.
#[derive(Default)]
pub(super) struct MemprofRegistry {
    /// Active running session ID per `domain_id` (supporting independent and child-inherited domain sessions).
    pub(super) domain_active_sessions: BTreeMap<usize, i64>,
    /// Live (running or stopped, not yet discarded) sessions keyed by `session_id`.
    pub(super) sessions: BTreeMap<i64, MemprofSession>,
    /// Deferred allocation samples awaiting callback delivery at the next safe poll/GC point.
    pub(super) pending_samples: Vec<DeferredMemprofSample>,
    /// Sampled minor blocks with `Some 'minor` payloads.
    pub(super) tracked_minor: Vec<TrackedMinorEntry>,
    /// Sampled major blocks with `Some 'major` payloads.
    pub(super) tracked_major: Vec<TrackedMajorEntry>,
}

/// Returns the global [`MemprofRegistry`] mutex.
///
/// # Returns
/// Static mutex-guarded [`MemprofRegistry`].
pub(super) fn memprof_registry() -> &'static Mutex<MemprofRegistry> {
    static REG: OnceLock<Mutex<MemprofRegistry>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(MemprofRegistry::default()))
}

/// Inherits `parent_domain_id`'s active `Gc.Memprof` session (if any) onto a newly spawned `child_domain_id`.
///
/// # Arguments
/// * `parent_domain_id` - Spawning parent domain ID.
/// * `child_domain_id` - Newly spawned child domain ID.
///
/// # Returns
/// Active `sampling_rate` inherited by `child_domain_id` (`0.0` if parent had no active session).
#[cfg(any(not(target_family = "wasm"), olang_wasm_threads))]
pub(crate) fn inherit_memprof_for_child_domain(
    parent_domain_id: usize,
    child_domain_id: usize,
) -> f64 {
    let mut guard = memprof_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(&sid) = guard.domain_active_sessions.get(&parent_domain_id) else {
        return 0.0;
    };
    let mut inherited_rate = None;
    guard.sessions.entry(sid).and_modify(|sess| {
        if !sess.stopped {
            sess.attached_domains = sess.attached_domains.saturating_add(1);
            inherited_rate = Some(sess.sampling_rate);
        }
    });
    let Some(rate) = inherited_rate else {
        return 0.0;
    };
    guard.domain_active_sessions.insert(child_domain_id, sid);
    drop(guard);
    if rate > 0.0 {
        let _ = ACTIVE_MEMPROF_DOMAIN_SESSIONS.fetch_add(1, Ordering::Release);
    }
    rate
}

/// Detaches `domain_id` from any active `Gc.Memprof` session upon domain thread exit.
///
/// # Arguments
/// * `domain_id` - Exiting domain identifier.
pub(crate) fn detach_memprof_for_exiting_domain(domain_id: usize) {
    let mut guard = memprof_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(sid) = guard.domain_active_sessions.remove(&domain_id) {
        guard.sessions.entry(sid).and_modify(|sess| {
            sess.attached_domains = sess.attached_domains.saturating_sub(1);
            if sess.sampling_rate > 0.0 {
                decrement_active_memprof_domain_sessions();
            }
        });
    }
}

/// Updates `major_raw` addresses of tracked `Memprof` blocks after evacuating `Gc.compact`.
///
/// # Arguments
/// * `relocations` - Map from pre-compaction `old_addr` to post-compaction `new_addr`.
pub(crate) fn relocate_tracked_major_blocks(relocations: &BTreeMap<u64, u64>) {
    if relocations.is_empty() {
        return;
    }
    let mut guard = memprof_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for entry in &mut guard.tracked_major {
        if let Some(&new_raw) = relocations.get(&entry.major_raw) {
            entry.major_raw = new_raw;
        }
    }
    for pending in &mut guard.pending_samples {
        if let Some(&new_raw) = relocations.get(&pending.block_raw) {
            pending.block_raw = new_raw;
        }
    }
}
