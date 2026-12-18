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
use olang_types::ocaml_abi::{BlockTag, GcColor, OcamlInt63, Wosize};

use crate::config::{MajorSliceIncrement, MinorHeapWords, OcamlRunparamConfig, SpaceOverheadPct};
use crate::domain::{CamlDomainState, STW_INTERRUPT_LIMIT};
use crate::value::{DecodedHeader, RuntimeValue};

use super::runtime_ops::olang_rt_apply1;
use super::{
    catch_caml_exception, ensure_thread_domain_ptr, or_raise_invalid_arg,
    raise_named_with_rust_str, with_global_inner, with_global_roots_write, with_thread_domain,
    write_block_words_unchecked,
};

/// Fast-path decrement of [`ACTIVE_MEMPROF_DOMAIN_SESSIONS`] paired 1-to-1 with active session registration.
fn decrement_active_memprof_domain_sessions() {
    let _ = ACTIVE_MEMPROF_DOMAIN_SESSIONS.fetch_sub(1, Ordering::AcqRel);
}

/// Fast relaxed count of domains with an active `Gc.Memprof` session (`sampling_rate > 0.0`).
static ACTIVE_MEMPROF_DOMAIN_SESSIONS: AtomicUsize = AtomicUsize::new(0);

/// Fast relaxed indicator showing whether any domain has deferred `Gc.Memprof` samples awaiting callback execution.
static PENDING_MEMPROF_SAMPLES_PRESENT: AtomicBool = AtomicBool::new(false);

/// Monotonic generator for `Gc.Memprof` raw session identifiers (`>= 1`).
static NEXT_MEMPROF_SESSION_ID: AtomicI64 = AtomicI64::new(1);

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
    static IN_MEMPROF_CALLBACK: Cell<bool> = const { Cell::new(false) };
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
    #[cfg(not(target_family = "wasm"))]
    MapFile,
}

impl MemprofAllocSource {
    /// Encodes this source into its tagged OCaml constructor ordinal (`Val_int(0..3)`).
    ///
    /// # Returns
    /// Raw `u64` tagged integer word.
    #[must_use]
    const fn to_tagged_raw(self) -> u64 {
        let ord = match self {
            Self::Normal => 0,
            Self::Marshal => 1,
            Self::Custom => 2,
            #[cfg(not(target_family = "wasm"))]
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
    /// Number of domains currently sampling under this session (`0` once stopped across all participating domains).
    attached_domains: usize,
    /// Whether `caml_memprof_stop` has been called on this session.
    stopped: bool,
}

/// Deferred allocation sample queued without running OCaml code inside `<caml/alloc.h>` C entrypoints.
pub(crate) struct DeferredMemprofSample {
    /// Owning `Memprof` session identifier.
    session_id: i64,
    /// Allocating domain identifier.
    domain_id: usize,
    /// Raw 64-bit `RuntimeValue` block address at allocation time.
    block_raw: u64,
    /// Generation where `block_raw` was allocated (`MinorNursery` vs `SharedMajor`).
    generation: MemprofAllocGeneration,
    /// Payload `wosize` in words.
    size_words: u64,
    /// Sample multiplicity (`>= 1`).
    n_samples: u64,
    /// Origin tag (`Normal`, `Marshal`, `Custom`, `MapFile`).
    source: MemprofAllocSource,
    /// Raw return-PC callstack captured without OCaml heap allocation.
    callstack_pcs: Vec<u64>,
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

/// Synchronized `Gc.Memprof` registry supporting per-domain inherited sessions and deferred callbacks.
#[derive(Default)]
struct MemprofRegistry {
    /// Active running session ID per `domain_id` (supporting independent and child-inherited domain sessions).
    domain_active_sessions: BTreeMap<usize, i64>,
    /// Live (running or stopped, not yet discarded) sessions keyed by `session_id`.
    sessions: BTreeMap<i64, MemprofSession>,
    /// Deferred allocation samples awaiting callback delivery at the next safe poll/GC point.
    pending_samples: Vec<DeferredMemprofSample>,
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

/// Starts a statistical `Gc.Memprof` profiling session on the calling domain (`caml_memprof_start`).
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
pub(crate) fn handle_caml_memprof_stop_checked() -> i64 {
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
pub(crate) fn maybe_sample_allocation(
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
    let pcs = super::backtrace::capture_current_callstack_pcs(stack_depth);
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

/// Handles an inline minor-bump `young_limit` crossing caused by [`DomainMemprofTrigger::young_trigger_addr`]
/// when sufficient nursery capacity still remains above `young_start` (avoiding premature minor GC).
///
/// # Arguments
/// * `byte_size` - Requested allocation size in bytes from `@olang_rt_call_gc`.
///
/// # Returns
/// `true` if the `young_limit` miss was purely a `Memprof` trigger (and `young_limit` has been advanced),
/// or `false` if a real minor GC or STW interrupt is required.
pub(crate) fn try_advance_inline_memprof_trigger_at_safepoint(byte_size: i64) -> bool {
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
    let callstack_rv = super::backtrace::alloc_raw_backtrace_array(&sample.callstack_pcs);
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
pub(crate) fn drain_pending_memprof_samples_at_safepoint() {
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

/// Stores a newly sampled minor or major block and its pinned user payload in [`MemprofRegistry`].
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
pub(crate) enum PendingMinorMemprofAction {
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
pub(crate) fn collect_post_minor_memprof_actions(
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
pub(crate) fn run_post_minor_memprof_actions(actions: Vec<PendingMinorMemprofAction>) {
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
