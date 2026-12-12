// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Strongly typed runtime configuration and `OCAMLRUNPARAM` / `CAMLRUNPARAM` parser.
//!
//! Encodes validated domain types for per-domain minor nursery sizing (`2 MiB` / `262,144` words
//! by default, matching official OCaml 5.5.2), major-GC slice increments, space-overhead pacing
//! percentages, and exception backtrace recording modes.

use olang_error::{OlangError, OlangResult};

/// Default per-domain minor heap size in 64-bit words (`262,144` words = `2 MiB`).
pub const DEFAULT_MINOR_HEAP_WORDS: usize = 262_144;

/// Compact default WebAssembly per-domain minor heap size in 64-bit words (`65,536` words = `512 KiB`).
pub const DEFAULT_WASM_MINOR_HEAP_WORDS: usize = 65_536;

/// Minimum supported per-domain minor heap size in 64-bit words (`4,096` words = `32 KiB`).
pub const MIN_MINOR_HEAP_WORDS: usize = 4_096;

/// Maximum supported per-domain minor heap size in 64-bit words (`134,217,728` words = `1 GiB`).
pub const MAX_MINOR_HEAP_WORDS: usize = 134_217_728;

/// Default major-heap slice increment (`15` = proportional 15% minor-cycle slice).
pub const DEFAULT_MAJOR_SLICE_INCREMENT: usize = 15;

/// Default major-GC space overhead target percentage (`120%` matching OCaml 5.5).
pub const DEFAULT_SPACE_OVERHEAD_PCT: u32 = 120;

/// Minimum clamped `space_overhead` percentage (`10%`).
pub const MIN_SPACE_OVERHEAD_PCT: u32 = 10;

/// Maximum clamped `space_overhead` percentage (`10,000%`).
pub const MAX_SPACE_OVERHEAD_PCT: u32 = 10_000;

/// Validated per-domain minor nursery capacity measured in 64-bit machine words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MinorHeapWords(usize);

impl MinorHeapWords {
    /// Default `2 MiB` (`262,144`-word) minor nursery capacity matching `ocamlopt 5.5.2`.
    pub const DEFAULT: Self = Self(DEFAULT_MINOR_HEAP_WORDS);

    /// Compact `512 KiB` (`65,536`-word) default minor nursery capacity for WebAssembly linear memory.
    pub const DEFAULT_WASM: Self = Self(DEFAULT_WASM_MINOR_HEAP_WORDS);

    /// Validates that `words` lies within `[MIN_MINOR_HEAP_WORDS, MAX_MINOR_HEAP_WORDS]`.
    ///
    /// # Arguments
    /// * `words` - Requested minor heap size in 64-bit words.
    ///
    /// # Returns
    /// Validated [`MinorHeapWords`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `words` falls outside `[4_096, 134_217_728]`.
    pub fn try_new(words: usize) -> OlangResult<Self> {
        if !(MIN_MINOR_HEAP_WORDS..=MAX_MINOR_HEAP_WORDS).contains(&words) {
            return Err(OlangError::InvalidDomainValue {
                type_name: "MinorHeapWords",
                rejected_value: words.to_string(),
                constraint: "must lie within [4096, 134217728] words (32 KiB ..= 1 GiB)",
            });
        }
        Ok(Self(words))
    }

    /// Clamps `words` into `[MIN_MINOR_HEAP_WORDS, MAX_MINOR_HEAP_WORDS]`.
    ///
    /// # Arguments
    /// * `words` - Raw word count parsed from `OCAMLRUNPARAM=s=...`.
    ///
    /// # Returns
    /// Clamped [`MinorHeapWords`].
    #[must_use]
    pub fn clamped(words: usize) -> Self {
        Self(words.clamp(MIN_MINOR_HEAP_WORDS, MAX_MINOR_HEAP_WORDS))
    }

    /// Returns the minor nursery size in 64-bit words.
    ///
    /// # Returns
    /// Word count in `[MIN_MINOR_HEAP_WORDS, MAX_MINOR_HEAP_WORDS]`.
    #[must_use]
    pub const fn words(self) -> usize {
        self.0
    }

    /// Returns the minor nursery size in bytes (`words * 8`).
    ///
    /// # Returns
    /// Byte size in `[32 KiB, 1 GiB]`.
    #[must_use]
    pub const fn byte_len(self) -> usize {
        self.0.saturating_mul(8)
    }
}

/// Major-GC slice increment (`OCAMLRUNPARAM=i=...` or `Gc.control.major_heap_increment`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MajorSliceIncrement(usize);

impl MajorSliceIncrement {
    /// Default major-heap increment (`15`).
    pub const DEFAULT: Self = Self(DEFAULT_MAJOR_SLICE_INCREMENT);

    /// Wraps a raw major-heap increment word/percentage setting.
    ///
    /// # Arguments
    /// * `value` - Raw `major_heap_increment` setting.
    ///
    /// # Returns
    /// [`MajorSliceIncrement`] wrapper.
    #[must_use]
    pub const fn new(value: usize) -> Self {
        Self(value)
    }

    /// Returns the underlying `major_heap_increment` setting.
    ///
    /// # Returns
    /// Configured `usize` increment value.
    #[must_use]
    pub const fn value(self) -> usize {
        self.0
    }
}

/// Proportional major-GC pacing target (`OCAMLRUNPARAM=o=...` or `Gc.control.space_overhead`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpaceOverheadPct(u32);

impl SpaceOverheadPct {
    /// Default `120%` space overhead target.
    pub const DEFAULT: Self = Self(DEFAULT_SPACE_OVERHEAD_PCT);

    /// Clamps `pct` into `[MIN_SPACE_OVERHEAD_PCT, MAX_SPACE_OVERHEAD_PCT]`.
    ///
    /// # Arguments
    /// * `pct` - Requested `space_overhead` percentage.
    ///
    /// # Returns
    /// Clamped [`SpaceOverheadPct`].
    #[must_use]
    pub fn clamped(pct: u32) -> Self {
        Self(pct.clamp(MIN_SPACE_OVERHEAD_PCT, MAX_SPACE_OVERHEAD_PCT))
    }

    /// Returns the configured percentage value.
    ///
    /// # Returns
    /// Percentage in `[10, 10_000]`.
    #[must_use]
    pub const fn percent(self) -> u32 {
        self.0
    }
}

/// Exception backtrace recording status (`OCAMLRUNPARAM=b=<0|1>` or `Printexc.record_backtrace`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BacktraceRecordingMode {
    /// Exception backtraces are disabled (`b=0`).
    Disabled,
    /// Exception backtraces are recorded on raise (`b=1` or bare `b`).
    Enabled,
}

/// Parsed runtime configuration derived from `OCAMLRUNPARAM` / `CAMLRUNPARAM`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OcamlRunparamConfig {
    /// Per-domain minor nursery word capacity (`s=<words>`).
    pub minor_heap: MinorHeapWords,
    /// Major-heap increment (`i=<increment>`).
    pub major_slice: MajorSliceIncrement,
    /// Major-GC space overhead target (`o=<percent>`).
    pub space_overhead: SpaceOverheadPct,
    /// Exception backtrace recording mode (`b` / `b=<0|1>`).
    pub backtrace: BacktraceRecordingMode,
}

impl OcamlRunparamConfig {
    /// Default OCaml 5.5.2 runtime configuration (`2 MiB` nursery, `i=15`, `o=120`, `b=0`).
    pub const DEFAULT: Self = Self {
        minor_heap: MinorHeapWords::DEFAULT,
        major_slice: MajorSliceIncrement::DEFAULT,
        space_overhead: SpaceOverheadPct::DEFAULT,
        backtrace: BacktraceRecordingMode::Disabled,
    };

    /// Compact WebAssembly runtime configuration (`512 KiB` nursery, `i=15`, `o=120`, `b=0`).
    pub const DEFAULT_WASM: Self = Self {
        minor_heap: MinorHeapWords::DEFAULT_WASM,
        major_slice: MajorSliceIncrement::DEFAULT,
        space_overhead: SpaceOverheadPct::DEFAULT,
        backtrace: BacktraceRecordingMode::Disabled,
    };

    /// Returns the compile-target baseline [`OcamlRunparamConfig`] (`DEFAULT_WASM` on Wasm, `DEFAULT` on native).
    ///
    /// # Returns
    /// Baseline [`OcamlRunparamConfig`] for the target architecture.
    #[must_use]
    pub const fn platform_default() -> Self {
        #[cfg(target_family = "wasm")]
        {
            Self::DEFAULT_WASM
        }
        #[cfg(not(target_family = "wasm"))]
        {
            Self::DEFAULT
        }
    }

    /// Parses an `OCAMLRUNPARAM` comma-separated specification string starting from [`Self::DEFAULT`].
    ///
    /// Supports OCaml 5 unit suffixes `k` (`* 1024`), `M` (`* 1_048_576`), and `G` (`* 1_073_741_824`)
    /// on numeric values for `s=`, `i=`, and `o=`, as well as bare `b` or `b=<0|1>`.
    ///
    /// # Arguments
    /// * `raw` - Raw `OCAMLRUNPARAM` / `CAMLRUNPARAM` string.
    ///
    /// # Returns
    /// Parsed [`OcamlRunparamConfig`] falling back to [`Self::DEFAULT`] fields on malformed items.
    #[must_use]
    pub fn parse(raw: &str) -> Self {
        Self::parse_with_default(raw, Self::DEFAULT)
    }

    /// Parses an `OCAMLRUNPARAM` comma-separated specification string overriding `base` fields.
    ///
    /// # Arguments
    /// * `raw` - Raw `OCAMLRUNPARAM` / `CAMLRUNPARAM` string.
    /// * `base` - Baseline [`OcamlRunparamConfig`] preserved for unspecified or malformed keys.
    ///
    /// # Returns
    /// Parsed [`OcamlRunparamConfig`].
    #[must_use]
    pub fn parse_with_default(raw: &str, mut base: Self) -> Self {
        for token in raw.split(',') {
            let entry = token.trim();
            if entry == "b" {
                base.backtrace = BacktraceRecordingMode::Enabled;
                continue;
            }
            let Some((key, val_raw)) = entry.split_once('=') else {
                continue;
            };
            let key_trimmed = key.trim();
            let val_trimmed = val_raw.trim();
            match key_trimmed {
                "s" => {
                    if let Some(words) = parse_scaled_usize(val_trimmed) {
                        base.minor_heap = MinorHeapWords::clamped(words);
                    }
                }
                "i" => {
                    if let Some(inc) = parse_scaled_usize(val_trimmed) {
                        base.major_slice = MajorSliceIncrement::new(inc);
                    }
                }
                "o" => {
                    if let Some(pct_usize) = parse_scaled_usize(val_trimmed) {
                        let pct = u32::try_from(pct_usize).unwrap_or(u32::MAX);
                        base.space_overhead = SpaceOverheadPct::clamped(pct);
                    }
                }
                "b" => {
                    base.backtrace = if val_trimmed == "0" {
                        BacktraceRecordingMode::Disabled
                    } else {
                        BacktraceRecordingMode::Enabled
                    };
                }
                _ => {}
            }
        }
        base
    }

    /// Resolves configuration from optional `OCAMLRUNPARAM` (preferred) and `CAMLRUNPARAM` strings.
    ///
    /// # Arguments
    /// * `ocamlrunparam` - Optional value of `OCAMLRUNPARAM`.
    /// * `camlrunparam` - Optional value of legacy `CAMLRUNPARAM`.
    ///
    /// # Returns
    /// Parsed [`OcamlRunparamConfig`] or [`Self::DEFAULT`] when neither variable is set.
    #[must_use]
    pub fn from_env_pair(ocamlrunparam: Option<&str>, camlrunparam: Option<&str>) -> Self {
        Self::from_env_pair_with_default(ocamlrunparam, camlrunparam, Self::DEFAULT)
    }

    /// Resolves configuration from optional `OCAMLRUNPARAM` and `CAMLRUNPARAM` strings over `base`.
    ///
    /// # Arguments
    /// * `ocamlrunparam` - Optional value of `OCAMLRUNPARAM`.
    /// * `camlrunparam` - Optional value of legacy `CAMLRUNPARAM`.
    /// * `base` - Baseline [`OcamlRunparamConfig`] used when unset or partially specified.
    ///
    /// # Returns
    /// Resolved [`OcamlRunparamConfig`].
    #[must_use]
    pub fn from_env_pair_with_default(
        ocamlrunparam: Option<&str>,
        camlrunparam: Option<&str>,
        base: Self,
    ) -> Self {
        ocamlrunparam
            .or(camlrunparam)
            .map_or(base, |raw| Self::parse_with_default(raw, base))
    }

    /// Reads `OCAMLRUNPARAM` / `CAMLRUNPARAM` from the current process environment.
    ///
    /// # Returns
    /// Active [`OcamlRunparamConfig`] seeded from [`Self::platform_default`].
    #[must_use]
    pub fn from_process_env() -> Self {
        let primary = std::env::var("OCAMLRUNPARAM").ok();
        let legacy = std::env::var("CAMLRUNPARAM").ok();
        Self::from_env_pair_with_default(
            primary.as_deref(),
            legacy.as_deref(),
            Self::platform_default(),
        )
    }
}

/// Parses an unsigned decimal integer with optional OCaml `k`, `M`, or `G` binary multiplier suffix.
///
/// # Arguments
/// * `raw` - Trimmed value token after `=`.
///
/// # Returns
/// `Some(scaled_usize)` on valid non-empty digits, or `None` if empty or non-numeric.
fn parse_scaled_usize(raw: &str) -> Option<usize> {
    let (digits, scale) = raw
        .strip_suffix('k')
        .map(|s| (s, 1_024_usize))
        .or_else(|| raw.strip_suffix('M').map(|s| (s, 1_048_576_usize)))
        .or_else(|| raw.strip_suffix('G').map(|s| (s, 1_073_741_824_usize)))
        .unwrap_or((raw, 1_usize));
    let base = digits.parse::<usize>().ok()?;
    Some(base.saturating_mul(scale))
}
