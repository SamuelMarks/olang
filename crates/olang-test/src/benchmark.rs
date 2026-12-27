// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Replicable `olang` vs. `ocamlopt.opt` benchmark runner and `BENCHMARKS.md` table updater.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_ports::{
    fs::FsPort,
    process::{CommandSpec, ProcessPort},
};
use olang_types::{modes::TimeoutMillis, paths::SandboxDirPath};
use serde_json::Value;

use crate::ToolDiscoveryEnv;

/// Opening HTML comment marker delimiting the auto-generated native table inside `BENCHMARKS.md`.
pub const BENCHMARK_TABLE_START: &str = "<!-- BENCHMARK_TABLE_START -->";

/// Closing HTML comment marker delimiting the auto-generated native table inside `BENCHMARKS.md`.
pub const BENCHMARK_TABLE_END: &str = "<!-- BENCHMARK_TABLE_END -->";

/// Opening HTML comment marker delimiting the auto-generated `WebAssembly` table inside `BENCHMARKS.md`.
pub const WASM_BENCHMARK_TABLE_START: &str = "<!-- WASM_BENCHMARK_TABLE_START -->";

/// Closing HTML comment marker delimiting the auto-generated `WebAssembly` table inside `BENCHMARKS.md`.
pub const WASM_BENCHMARK_TABLE_END: &str = "<!-- WASM_BENCHMARK_TABLE_END -->";

/// Execution target mode for `olang-test benchmark` (`HostNative` by default, or `WasmWasi` via `--wasm`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BenchmarkSuiteMode {
    /// Benchmark host-native executables against `ocamlopt.opt -O2` (`BENCHMARK_TABLE_*`).
    #[default]
    HostNative,
    /// Benchmark `wasm32-wasip1*` `.wasm` modules under `Wasmtime` against `ocamlopt.opt -O2` (`WASM_BENCHMARK_TABLE_*`).
    WasmWasi,
}

impl BenchmarkSuiteMode {
    /// Returns the `(start_marker, end_marker)` HTML comment delimiter pair in `BENCHMARKS.md`.
    ///
    /// # Returns
    /// `(BENCHMARK_TABLE_START, BENCHMARK_TABLE_END)` for [`Self::HostNative`], or
    /// `(WASM_BENCHMARK_TABLE_START, WASM_BENCHMARK_TABLE_END)` for [`Self::WasmWasi`].
    #[must_use]
    pub const fn table_markers(self) -> (&'static str, &'static str) {
        match self {
            Self::HostNative => (BENCHMARK_TABLE_START, BENCHMARK_TABLE_END),
            Self::WasmWasi => (WASM_BENCHMARK_TABLE_START, WASM_BENCHMARK_TABLE_END),
        }
    }
}

/// Selects the WASI target triple (`wasm32-wasip1-threads` vs `wasm32-wasip1`) for a benchmark stem.
///
/// Stems containing `"multicore"` or `"domains"` (such as `bench_08_multicore_domains_atomics`)
/// target `"wasm32-wasip1-threads"`; all other stems target `"wasm32-wasip1"`.
///
/// # Arguments
/// * `stem` - Benchmark `.ml` filename stem.
///
/// # Returns
/// Static `WebAssembly` target triple string.
#[must_use]
pub fn wasm_benchmark_triple_for_stem(stem: &str) -> &'static str {
    if stem.contains("multicore") || stem.contains("domains") {
        "wasm32-wasip1-threads"
    } else {
        "wasm32-wasip1"
    }
}

/// Strongly typed CLI configuration for `olang-test benchmark`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BenchmarkCliArgs {
    /// Directory containing clean-room `.ml` benchmark workloads.
    pub suite_dir: PathBuf,
    /// Path to `BENCHMARKS.md` whose delimited table section is updated in place.
    pub markdown_out: PathBuf,
    /// Isolated scratch workspace directory for staged `.ml` sources, binaries, and JSON exports.
    pub work_dir: SandboxDirPath,
    /// Number of warmup runs executed by `hyperfine` prior to timed measurements.
    pub warmup_runs: u32,
    /// Number of timed runs executed by `hyperfine` per command (`>= 1`).
    pub measured_runs: u32,
    /// Optional substring filter restricting which `.ml` stems are benchmarked.
    pub suite_filter: Option<String>,
    /// Execution target mode (`HostNative` or `WasmWasi` via `--wasm`).
    pub mode: BenchmarkSuiteMode,
    /// Optional explicit path override for the `olang` compiler driver binary.
    pub olang_bin: Option<PathBuf>,
    /// Optional explicit path override for the official `ocamlopt.opt` 5.x binary.
    pub ocamlopt_bin: Option<PathBuf>,
    /// Optional explicit path override for the `hyperfine` binary.
    pub hyperfine_bin: Option<PathBuf>,
    /// Optional explicit path override for the `wasmtime` binary (`--wasmtime-bin`).
    pub wasmtime_bin: Option<PathBuf>,
}

/// Statistical wall-clock timing and peak resident memory summary parsed from `hyperfine` JSON.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SampleStats {
    /// Median wall-clock execution time in microseconds.
    pub median_us: u64,
    /// Standard deviation of wall-clock execution time in microseconds.
    pub stddev_us: u64,
    /// Median peak resident set size (RSS) in bytes (`0` when not reported by `hyperfine` 1.x).
    pub peak_rss_bytes: u64,
}

/// Complete compile-time, run-time, memory, and binary-size measurements for one compiler mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompilerModeMetrics {
    /// Warm steady-state compilation timing and compiler peak RSS.
    pub compile: SampleStats,
    /// Native executable run timing and runtime peak RSS.
    pub execution: SampleStats,
    /// Compiled native executable size in bytes.
    pub binary_bytes: u64,
}

/// Measured comparison row for a single OCaml `.ml` workload across all three compiler configurations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BenchmarkWorkloadRow {
    /// Canonical benchmark workload name (derived from filename stem).
    pub name: String,
    /// Official `ocamlopt.opt -O2` baseline measurements.
    pub ocamlopt: CompilerModeMetrics,
    /// `olang -O2` measurements.
    pub olang_o2: CompilerModeMetrics,
    /// `olang -O3` measurements.
    pub olang_o3: CompilerModeMetrics,
}

/// Mode-specific resolved runtime tool path for a benchmark suite execution.
enum ResolvedBenchMode {
    /// Host-native executable benchmarking (`ocamlopt.opt` vs native `olang`).
    HostNative,
    /// `WebAssembly` benchmarking via a verified `wasmtime` CLI path.
    WasmWasi {
        /// Verified `wasmtime` executable path.
        wasmtime: PathBuf,
    },
}

/// Resolved external executable paths used during a benchmark run.
struct BenchToolPaths {
    /// Verified `ocamlopt.opt` 5.x compiler path.
    ocamlopt: PathBuf,
    /// Verified `olang` compiler driver path.
    olang: PathBuf,
    /// Verified `hyperfine` timing harness path.
    hyperfine: PathBuf,
    /// Active target execution mode and optional `wasmtime` binary path.
    mode: ResolvedBenchMode,
}

/// Parses a non-negative JSON decimal or scientific-notation token into a scaled `u64` (`raw * 10^frac_digits`).
///
/// Uses exact 128-bit integer arithmetic with half-up rounding—avoiding IEEE-754 float imprecision
/// and satisfying workspace-wide `as_conversions = "forbid"` and `arithmetic_side_effects = "deny"`.
///
/// # Arguments
/// * `raw` - Raw JSON number token text (e.g. `"0.010030458"`, `"983040.0"`, or `"4.8e-5"`).
/// * `frac_digits` - Base-10 exponent shift (`6` for seconds-to-microseconds, `0` for bytes).
/// * `context` - JSON source label for diagnostic reporting.
///
/// # Returns
/// Scaled unsigned 64-bit integer value.
///
/// # Errors
/// Returns [`OlangError::JsonParse`] if `raw` is empty, negative, or malformed.
pub fn parse_scaled_u64(raw: &str, frac_digits: u32, context: &str) -> OlangResult<u64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.starts_with('-') {
        return Err(OlangError::JsonParse {
            context: context.to_owned(),
            message: format!("expected non-negative decimal number, got '{raw}'"),
        });
    }
    let (mantissa_raw, exp_val) = match trimmed.split_once(['e', 'E']) {
        Some((m, e_str)) => {
            let parsed_exp = e_str.parse::<i32>().map_err(|_| OlangError::JsonParse {
                context: context.to_owned(),
                message: format!("invalid exponent in number '{raw}'"),
            })?;
            (m, parsed_exp)
        }
        None => (trimmed, 0_i32),
    };
    let mantissa = mantissa_raw.strip_prefix('+').unwrap_or(mantissa_raw);
    let (int_part, frac_part) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    if int_part.is_empty() && frac_part.is_empty() {
        return Err(OlangError::JsonParse {
            context: context.to_owned(),
            message: format!("missing digits in number '{raw}'"),
        });
    }

    let mut acc: u128 = 0;
    for byte in int_part.bytes().chain(frac_part.bytes()) {
        if !byte.is_ascii_digit() {
            return Err(OlangError::JsonParse {
                context: context.to_owned(),
                message: format!("non-digit character in number '{raw}'"),
            });
        }
        acc = acc
            .saturating_mul(10)
            .saturating_add(u128::from(byte.saturating_sub(b'0')));
    }

    let frac_len = i32::try_from(frac_part.len()).unwrap_or(i32::MAX);
    let target_shift = i32::try_from(frac_digits).unwrap_or(0);
    let net_exp = target_shift
        .saturating_add(exp_val)
        .saturating_sub(frac_len);

    if net_exp >= 0 {
        for _ in 0..net_exp {
            acc = acc.saturating_mul(10);
        }
    } else {
        let down = net_exp.unsigned_abs();
        for _ in 1..down {
            acc /= 10;
        }
        acc = acc.saturating_add(5) / 10;
    }
    Ok(u64::try_from(acc).unwrap_or(u64::MAX))
}

/// Extracts a required numeric field `key` from `obj` and scales it by `10^frac_digits`.
///
/// # Arguments
/// * `obj` - Parent JSON object [`Value`].
/// * `key` - Field name to look up.
/// * `frac_digits` - Base-10 exponent shift.
/// * `context` - Diagnostic context label.
///
/// # Returns
/// Scaled `u64` value.
///
/// # Errors
/// Returns [`OlangError::JsonParse`] if `key` is missing, non-numeric, or negative.
fn extract_required_scaled(
    obj: &Value,
    key: &str,
    frac_digits: u32,
    context: &str,
) -> OlangResult<u64> {
    let num = obj
        .get(key)
        .and_then(Value::as_number)
        .ok_or_else(|| OlangError::JsonParse {
            context: context.to_owned(),
            message: format!("missing numeric field '{key}'"),
        })?;
    parse_scaled_u64(&num.to_string(), frac_digits, context)
}

/// Extracts an optional numeric field `key` from `obj` (defaulting to `0` when absent or `null`).
///
/// # Arguments
/// * `obj` - Parent JSON object [`Value`].
/// * `key` - Optional field name to look up.
/// * `frac_digits` - Base-10 exponent shift.
/// * `context` - Diagnostic context label.
///
/// # Returns
/// Scaled `u64` value, or `0` if absent/`null`.
///
/// # Errors
/// Returns [`OlangError::JsonParse`] if `key` is a malformed/negative number.
fn extract_optional_scaled(
    obj: &Value,
    key: &str,
    frac_digits: u32,
    context: &str,
) -> OlangResult<u64> {
    obj.get(key)
        .and_then(Value::as_number)
        .map_or(Ok(0), |num| {
            parse_scaled_u64(&num.to_string(), frac_digits, context)
        })
}

/// Parses a single `hyperfine` result object (`schema_version: 2` or `1.x`) into [`SampleStats`].
///
/// # Arguments
/// * `entry` - JSON object from `results[i]`.
/// * `context` - Diagnostic label or file path.
///
/// # Returns
/// Parsed [`SampleStats`].
///
/// # Errors
/// Returns [`OlangError::JsonParse`] if required wall-clock fields are missing or malformed.
fn parse_hyperfine_result_entry(entry: &Value, context: &str) -> OlangResult<SampleStats> {
    if let Some(summary) = entry.get("summary") {
        let wall = summary
            .get("time_wall_clock")
            .ok_or_else(|| OlangError::JsonParse {
                context: context.to_owned(),
                message: String::from("hyperfine v2 JSON missing 'summary.time_wall_clock'"),
            })?;
        let median_us = extract_required_scaled(wall, "median", 6, context)?;
        let stddev_us = extract_optional_scaled(wall, "stddev", 6, context)?;
        let peak_rss_bytes = summary.get("memory_peak_resident").map_or(Ok(0), |mem| {
            extract_optional_scaled(mem, "median", 0, context)
        })?;
        return Ok(SampleStats {
            median_us,
            stddev_us,
            peak_rss_bytes,
        });
    }

    let median_us = extract_required_scaled(entry, "median", 6, context)?;
    let stddev_us = extract_optional_scaled(entry, "stddev", 6, context)?;
    let peak_rss_bytes = extract_optional_scaled(entry, "memory_bytes", 0, context)?;
    Ok(SampleStats {
        median_us,
        stddev_us,
        peak_rss_bytes,
    })
}

/// Parses a `hyperfine --export-json` payload (supporting both `schema_version: 2` and `1.x` schemas).
///
/// # Arguments
/// * `context` - JSON file path or diagnostic label.
/// * `json_text` - Raw UTF-8 JSON text exported by `hyperfine`.
///
/// # Returns
/// Parsed [`SampleStats`] containing median/stddev microseconds and median peak RSS bytes.
///
/// # Errors
/// Returns [`OlangError::JsonParse`] if JSON syntax is invalid or `results[0]` timing fields are missing.
pub fn parse_hyperfine_json(context: &str, json_text: &str) -> OlangResult<SampleStats> {
    let doc: Value = serde_json::from_str(json_text).map_err(|err| OlangError::JsonParse {
        context: context.to_owned(),
        message: err.to_string(),
    })?;
    let first = doc
        .get("results")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .ok_or_else(|| OlangError::JsonParse {
            context: context.to_owned(),
            message: String::from("hyperfine JSON missing non-empty 'results' array"),
        })?;
    parse_hyperfine_result_entry(first, context)
}

/// Parses a 3-command interleaved `hyperfine --export-json` payload (`[ocamlopt, olang -O2, olang -O3]`).
///
/// # Arguments
/// * `context` - JSON file path or diagnostic label.
/// * `json_text` - Raw UTF-8 JSON text exported by `hyperfine`.
///
/// # Returns
/// Triple `[ref_stats, o2_stats, o3_stats]` of [`SampleStats`].
///
/// # Errors
/// Returns [`OlangError::JsonParse`] if JSON syntax is invalid or fewer than 3 `results` entries exist.
pub fn parse_hyperfine_triplet_json(
    context: &str,
    json_text: &str,
) -> OlangResult<[SampleStats; 3]> {
    let doc: Value = serde_json::from_str(json_text).map_err(|err| OlangError::JsonParse {
        context: context.to_owned(),
        message: err.to_string(),
    })?;
    let Some([r0, r1, r2, ..]) = doc
        .get("results")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
    else {
        return Err(OlangError::JsonParse {
            context: context.to_owned(),
            message: String::from("hyperfine JSON missing 3-element 'results' array"),
        });
    };
    Ok([
        parse_hyperfine_result_entry(r0, context)?,
        parse_hyperfine_result_entry(r1, context)?,
        parse_hyperfine_result_entry(r2, context)?,
    ])
}

/// Formats microseconds as milliseconds with two decimal places (e.g. `"12.34 ms"`).
///
/// # Arguments
/// * `us` - Duration in microseconds.
///
/// # Returns
/// Formatted `"<whole>.<frac:02> ms"` string.
#[must_use]
pub fn format_duration_ms(us: u64) -> String {
    let hundredths = us.saturating_add(5) / 10;
    let whole = hundredths / 100;
    let frac = hundredths % 100;
    format!("{whole}.{frac:02} ms")
}

/// Formats the relative latency ratio `candidate_us / baseline_us` with two decimal places (e.g. `"1.85x"`).
///
/// Values `< 1.00x` indicate `olang` ran faster than `ocamlopt.opt`; values `> 1.00x` indicate slower.
///
/// # Arguments
/// * `candidate_us` - Candidate (`olang`) duration in microseconds.
/// * `baseline_us` - Baseline (`ocamlopt.opt`) duration in microseconds.
///
/// # Returns
/// Formatted `"<whole>.<frac:02>x"` ratio string.
#[must_use]
pub fn format_speed_ratio(candidate_us: u64, baseline_us: u64) -> String {
    let denom = baseline_us.max(1);
    let hundredths = candidate_us
        .saturating_mul(100)
        .saturating_add(denom / 2)
        .checked_div(denom)
        .unwrap_or(0);
    let whole = hundredths / 100;
    let frac = hundredths % 100;
    format!("{whole}.{frac:02}x")
}

/// Formats a byte count in mebibytes (`MiB`) with one decimal place (e.g. `"2.4 MiB"`).
///
/// # Arguments
/// * `bytes` - Memory or size in bytes.
///
/// # Returns
/// Formatted `"<whole>.<tenths> MiB"` string.
#[must_use]
pub fn format_mib(bytes: u64) -> String {
    let tenths = bytes.saturating_mul(10).saturating_add(524_288) / 1_048_576;
    format!("{}.{} MiB", tenths / 10, tenths % 10)
}

/// Formats a byte count in kibibytes (`KiB`) rounded to the nearest integer (e.g. `"412 KiB"`).
///
/// # Arguments
/// * `bytes` - File size in bytes.
///
/// # Returns
/// Formatted `"<kib> KiB"` string.
#[must_use]
pub fn format_kib(bytes: u64) -> String {
    let kib = bytes.saturating_add(512) / 1024;
    format!("{kib} KiB")
}

/// Formats a clean display name from a benchmark stem (stripping an optional `"bench_"` prefix).
///
/// # Arguments
/// * `raw_name` - Raw `.ml` filename stem.
///
/// # Returns
/// Compact display label.
fn display_bench_name(raw_name: &str) -> &str {
    raw_name.strip_prefix("bench_").unwrap_or(raw_name)
}

/// Appends a single formatted [`BenchmarkWorkloadRow`] line onto `out`.
///
/// # Arguments
/// * `out` - Destination Markdown table buffer.
/// * `row` - Measured [`BenchmarkWorkloadRow`].
fn append_workload_row(out: &mut String, row: &BenchmarkWorkloadRow) {
    let label = display_bench_name(&row.name);
    let ref_run = format!(
        "{} ± {}",
        format_duration_ms(row.ocamlopt.execution.median_us),
        format_duration_ms(row.ocamlopt.execution.stddev_us)
    );
    let two_ratio = format_speed_ratio(
        row.olang_o2.execution.median_us,
        row.ocamlopt.execution.median_us,
    );
    let three_ratio = format_speed_ratio(
        row.olang_o3.execution.median_us,
        row.ocamlopt.execution.median_us,
    );
    let two_run = format!(
        "{} ± {} (**{two_ratio}**)",
        format_duration_ms(row.olang_o2.execution.median_us),
        format_duration_ms(row.olang_o2.execution.stddev_us)
    );
    let three_run = format!(
        "{} ± {} (**{three_ratio}**)",
        format_duration_ms(row.olang_o3.execution.median_us),
        format_duration_ms(row.olang_o3.execution.stddev_us)
    );
    let cmp_cell = format!(
        "{} / {} / {}",
        format_duration_ms(row.ocamlopt.compile.median_us),
        format_duration_ms(row.olang_o2.compile.median_us),
        format_duration_ms(row.olang_o3.compile.median_us)
    );
    let rss_cell = format!(
        "{} / {} / {}",
        format_mib(row.ocamlopt.execution.peak_rss_bytes),
        format_mib(row.olang_o2.execution.peak_rss_bytes),
        format_mib(row.olang_o3.execution.peak_rss_bytes)
    );
    let size_cell = format!(
        "{} / {} / {}",
        format_kib(row.ocamlopt.binary_bytes),
        format_kib(row.olang_o2.binary_bytes),
        format_kib(row.olang_o3.binary_bytes)
    );
    let _ = writeln!(
        out,
        "| `{label}` | {ref_run} | {two_run} | {three_run} | {cmp_cell} | {rss_cell} | {size_cell} |"
    );
}

/// Renders a `Markdown` comparison table for `HostNative` [`BenchmarkWorkloadRow`]s.
///
/// # Arguments
/// * `rows` - Ordered slice of completed workload measurements.
/// * `ocamlopt_version` - Verified official OCaml compiler version string (e.g. `"5.5.2"`).
///
/// # Returns
/// Complete `Markdown` table text (without outer HTML comment markers).
#[must_use]
pub fn render_benchmark_table(rows: &[BenchmarkWorkloadRow], ocamlopt_version: &str) -> String {
    render_benchmark_table_for_mode(rows, ocamlopt_version, BenchmarkSuiteMode::HostNative)
}

/// Renders a `Markdown` comparison table for `rows` under `mode` (`HostNative` or `WasmWasi`).
///
/// # Arguments
/// * `rows` - Ordered slice of completed workload measurements.
/// * `ocamlopt_version` - Verified official OCaml compiler version string (e.g. `"5.5.2"`).
/// * `mode` - Active [`BenchmarkSuiteMode`] selecting native vs `Wasmtime` column headers.
///
/// # Returns
/// Complete `Markdown` table text (without outer HTML comment markers).
#[must_use]
pub fn render_benchmark_table_for_mode(
    rows: &[BenchmarkWorkloadRow],
    ocamlopt_version: &str,
    mode: BenchmarkSuiteMode,
) -> String {
    let mut out = String::new();
    match mode {
        BenchmarkSuiteMode::HostNative => {
            let _ = writeln!(
                out,
                "| Benchmark | `ocamlopt {ocamlopt_version}` Run | `olang -O2` Run (vs `ocamlopt`) | `olang -O3` Run (vs `ocamlopt`) | Compile Warm (`ocamlopt` / `-O2` / `-O3`) | Peak RSS (`ocamlopt` / `-O2` / `-O3`) | Binary Size (`ocamlopt` / `-O2` / `-O3`) |"
            );
        }
        BenchmarkSuiteMode::WasmWasi => {
            let _ = writeln!(
                out,
                "| Benchmark | `ocamlopt {ocamlopt_version}` Native Run | `olang wasm32 -O2` `wasmtime` Run | `olang wasm32 -O3` `wasmtime` Run | Compile Warm (`ocamlopt` / `wasm -O2` / `wasm -O3`) | Peak RSS (`ocamlopt` / `wasm -O2` / `wasm -O3`) | Binary Size (`ocamlopt` / `.wasm -O2` / `.wasm -O3`) |"
            );
        }
    }
    let _ = writeln!(out, "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |");

    let mut sum_ref_run: u64 = 0;
    let mut sum_two_run: u64 = 0;
    let mut sum_three_run: u64 = 0;
    let mut sum_ref_cmp: u64 = 0;
    let mut sum_two_cmp: u64 = 0;
    let mut sum_three_cmp: u64 = 0;
    let mut max_ref_rss: u64 = 0;
    let mut max_two_rss: u64 = 0;
    let mut max_three_rss: u64 = 0;
    let mut sum_ref_bin: u64 = 0;
    let mut sum_two_bin: u64 = 0;
    let mut sum_three_bin: u64 = 0;

    for row in rows {
        append_workload_row(&mut out, row);
        sum_ref_run = sum_ref_run.saturating_add(row.ocamlopt.execution.median_us);
        sum_two_run = sum_two_run.saturating_add(row.olang_o2.execution.median_us);
        sum_three_run = sum_three_run.saturating_add(row.olang_o3.execution.median_us);
        sum_ref_cmp = sum_ref_cmp.saturating_add(row.ocamlopt.compile.median_us);
        sum_two_cmp = sum_two_cmp.saturating_add(row.olang_o2.compile.median_us);
        sum_three_cmp = sum_three_cmp.saturating_add(row.olang_o3.compile.median_us);
        max_ref_rss = max_ref_rss.max(row.ocamlopt.execution.peak_rss_bytes);
        max_two_rss = max_two_rss.max(row.olang_o2.execution.peak_rss_bytes);
        max_three_rss = max_three_rss.max(row.olang_o3.execution.peak_rss_bytes);
        sum_ref_bin = sum_ref_bin.saturating_add(row.ocamlopt.binary_bytes);
        sum_two_bin = sum_two_bin.saturating_add(row.olang_o2.binary_bytes);
        sum_three_bin = sum_three_bin.saturating_add(row.olang_o3.binary_bytes);
    }

    let count = u64::try_from(rows.len()).unwrap_or(1).max(1);
    let avg_ref_bin = sum_ref_bin.checked_div(count).unwrap_or(0);
    let avg_two_bin = sum_two_bin.checked_div(count).unwrap_or(0);
    let avg_three_bin = sum_three_bin.checked_div(count).unwrap_or(0);
    let tot_two_ratio = format_speed_ratio(sum_two_run, sum_ref_run);
    let tot_three_ratio = format_speed_ratio(sum_three_run, sum_ref_run);
    let _ = writeln!(
        out,
        "| **TOTAL / MAX-RSS / AVG-SIZE** | **{}** | **{} ({tot_two_ratio})** | **{} ({tot_three_ratio})** | **{} / {} / {}** | **{} / {} / {}** | **{} / {} / {}** |",
        format_duration_ms(sum_ref_run),
        format_duration_ms(sum_two_run),
        format_duration_ms(sum_three_run),
        format_duration_ms(sum_ref_cmp),
        format_duration_ms(sum_two_cmp),
        format_duration_ms(sum_three_cmp),
        format_mib(max_ref_rss),
        format_mib(max_two_rss),
        format_mib(max_three_rss),
        format_kib(avg_ref_bin),
        format_kib(avg_two_bin),
        format_kib(avg_three_bin),
    );
    out
}

/// Line-scanner state used by [`split_table_markers_for_mode`].
enum MarkerScanState {
    /// Scanning lines prior to a standalone opening marker line.
    BeforeStart,
    /// Skipping previous table lines until a standalone closing marker line.
    InsideTable,
    /// Copying all trailing `Markdown` lines verbatim after the closing marker.
    AfterEnd,
}

/// Splits `markdown` around the standalone opening and closing table markers for `mode`.
///
/// # Arguments
/// * `markdown` - Existing UTF-8 contents of `BENCHMARKS.md`.
/// * `mode` - [`BenchmarkSuiteMode`] selecting native vs `WebAssembly` table markers.
///
/// # Returns
/// Pair `(lines_before_start_marker, lines_after_end_marker)`.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if the standalone markers for `mode` are missing or out of order.
fn split_table_markers_for_mode(
    markdown: &str,
    mode: BenchmarkSuiteMode,
) -> OlangResult<(Vec<&str>, Vec<&str>)> {
    let (start_marker, end_marker) = mode.table_markers();
    let mut state = MarkerScanState::BeforeStart;
    let mut before_lines: Vec<&str> = Vec::new();
    let mut after_lines: Vec<&str> = Vec::new();

    for line in markdown.split('\n') {
        match state {
            MarkerScanState::BeforeStart => {
                if line.trim() == start_marker {
                    state = MarkerScanState::InsideTable;
                } else {
                    before_lines.push(line);
                }
            }
            MarkerScanState::InsideTable => {
                if line.trim() == end_marker {
                    state = MarkerScanState::AfterEnd;
                }
            }
            MarkerScanState::AfterEnd => {
                after_lines.push(line);
            }
        }
    }

    match state {
        MarkerScanState::BeforeStart => Err(OlangError::CliUsage {
            tool: "benchmark",
            message: format!("missing '{start_marker}' marker in target Markdown file"),
        }),
        MarkerScanState::InsideTable => Err(OlangError::CliUsage {
            tool: "benchmark",
            message: format!("missing '{end_marker}' marker after '{start_marker}'"),
        }),
        MarkerScanState::AfterEnd => Ok((before_lines, after_lines)),
    }
}

/// Reassembles `before_lines`, `rendered_table`, and `after_lines` bounded by `mode`'s table markers.
///
/// # Arguments
/// * `before_lines` - Document lines preceding the opening marker.
/// * `rendered_table` - Rendered `Markdown` table text.
/// * `after_lines` - Document lines following the closing marker.
/// * `mode` - [`BenchmarkSuiteMode`] selecting native vs `WebAssembly` table markers.
///
/// # Returns
/// Complete reassembled `Markdown` document string.
fn splice_table_for_mode(
    before_lines: &[&str],
    rendered_table: &str,
    after_lines: &[&str],
    mode: BenchmarkSuiteMode,
) -> String {
    let (start_marker, end_marker) = mode.table_markers();
    let trimmed = rendered_table.trim();
    let mut out_lines: Vec<&str> = Vec::with_capacity(
        before_lines
            .len()
            .saturating_add(after_lines.len())
            .saturating_add(5),
    );
    out_lines.extend_from_slice(before_lines);
    out_lines.push(start_marker);
    out_lines.push("");
    out_lines.push(trimmed);
    out_lines.push("");
    out_lines.push(end_marker);
    out_lines.extend_from_slice(after_lines);
    out_lines.join("\n")
}

/// Replaces **only** the region bounded by `mode`'s standalone table markers inside `markdown`.
///
/// # Arguments
/// * `markdown` - Existing UTF-8 contents of `BENCHMARKS.md`.
/// * `rendered_table` - Freshly rendered `Markdown` table text.
/// * `mode` - [`BenchmarkSuiteMode`] selecting native vs `WebAssembly` table markers.
///
/// # Returns
/// Updated `BENCHMARKS.md` document text.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `mode`'s standalone markers are missing or out of order.
pub fn upsert_benchmark_table_for_mode(
    markdown: &str,
    rendered_table: &str,
    mode: BenchmarkSuiteMode,
) -> OlangResult<String> {
    let (before_lines, after_lines) = split_table_markers_for_mode(markdown, mode)?;
    Ok(splice_table_for_mode(
        &before_lines,
        rendered_table,
        &after_lines,
        mode,
    ))
}

/// Replaces **only** the region bounded by standalone [`BENCHMARK_TABLE_START`] and [`BENCHMARK_TABLE_END`] lines inside `markdown`.
///
/// Line-anchored matching guarantees that all surrounding headings, inline backticked marker
/// references in prose, `WebAssembly` tables, and roadmap sections in `BENCHMARKS.md` remain
/// byte-for-byte untouched.
///
/// # Arguments
/// * `markdown` - Existing UTF-8 contents of `BENCHMARKS.md`.
/// * `rendered_table` - Freshly rendered `Markdown` table produced by [`render_benchmark_table`].
///
/// # Returns
/// Updated `BENCHMARKS.md` document text.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if standalone [`BENCHMARK_TABLE_START`] or [`BENCHMARK_TABLE_END`] lines are missing or out of order.
pub fn upsert_benchmark_table_in_markdown(
    markdown: &str,
    rendered_table: &str,
) -> OlangResult<String> {
    upsert_benchmark_table_for_mode(markdown, rendered_table, BenchmarkSuiteMode::HostNative)
}

/// Formats a filesystem [`Path`] for `hyperfine --shell=none` command strings.
///
/// Normalizes Windows `\` separators to `/` (preventing `hyperfine`'s internal `shell-words`
/// splitter from interpreting path separators as escape characters) and wraps paths containing
/// whitespace in double quotes.
///
/// # Arguments
/// * `path` - Filesystem path to embed inside a `hyperfine` command string.
///
/// # Returns
/// `hyperfine --shell=none`-safe path token string.
#[must_use]
pub fn format_hyperfine_path(path: &Path) -> String {
    let normalized = path.to_string_lossy().replace('\\', "/");
    if normalized.chars().any(char::is_whitespace) {
        format!("\"{normalized}\"")
    } else {
        normalized
    }
}

/// Builds a sanitized subprocess environment forwarding OS, SDK, LLVM/MLIR, and MSVC variables.
///
/// # Returns
/// Sanitized environment map for compiler, `hyperfine`, and benchmark binary subprocesses.
fn benchmark_subprocess_env() -> BTreeMap<String, String> {
    olang_oracle::build_toolchain_subprocess_env()
}

/// Runs `spec` via `runner`, returning [`OlangError::ProcessNonZeroExit`] on any non-zero exit code.
///
/// # Arguments
/// * `spec` - [`CommandSpec`] to execute.
/// * `runner` - [`ProcessPort`] implementation.
///
/// # Returns
/// Normalized UTF-8 standard output of the completed process.
///
/// # Errors
/// Returns [`OlangError`] on spawn failure, timeout, UTF-8 error, or non-zero exit status.
fn run_checked_stdout(spec: &CommandSpec, runner: &dyn ProcessPort) -> OlangResult<String> {
    let out = runner.run_command(spec)?;
    if !out.exit_code.is_success() {
        return Err(OlangError::ProcessNonZeroExit {
            binary: spec.binary.clone(),
            exit_code: out.exit_code.raw_code(),
            stderr: out.stderr_utf8()?,
        });
    }
    out.stdout_utf8()
}

/// Queries `ocamlopt.opt -version` and verifies that it reports an OCaml `5.x` compiler.
///
/// # Arguments
/// * `ocamlopt_bin` - Path to `ocamlopt.opt`.
/// * `runner` - [`ProcessPort`] implementation.
///
/// # Returns
/// Trimmed version string (e.g. `"5.5.2"`).
///
/// # Errors
/// Returns [`OlangError`] if `-version` fails or does not begin with `"5."`.
fn verify_ocamlopt_version(ocamlopt_bin: &Path, runner: &dyn ProcessPort) -> OlangResult<String> {
    let spec = CommandSpec {
        binary: ocamlopt_bin.to_path_buf(),
        args: vec![OsString::from("-version")],
        working_dir: None,
        env: benchmark_subprocess_env(),
        timeout: TimeoutMillis::TEN_SECONDS,
    };
    let ver = run_checked_stdout(&spec, runner)?.trim().to_owned();
    if !ver.starts_with("5.") {
        return Err(OlangError::OracleCalibrationFailure {
            test_path: ocamlopt_bin.to_path_buf(),
            details: format!("expected official OCaml 5.x compiler, got '{ver}'"),
        });
    }
    Ok(ver)
}

/// Executes `hyperfine --shell=none` interleaving `commands` in `sandbox` and parses the triplet JSON.
///
/// # Arguments
/// * `hyperfine_bin` - Path to `hyperfine`.
/// * `warmup_runs` - `--warmup` iteration count.
/// * `measured_runs` - `--runs` iteration count.
/// * `json_path` - Destination `--export-json` path inside `sandbox`.
/// * `commands` - `[ocamlopt_cmd, olang_o2_cmd, olang_o3_cmd]` command strings.
/// * `sandbox` - Working directory [`SandboxDirPath`].
/// * `ports` - `(fs, runner)` boundary ports.
///
/// # Returns
/// Parsed `[ref_stats, o2_stats, o3_stats]` [`SampleStats`] array.
///
/// # Errors
/// Returns [`OlangError`] on `hyperfine` failure, missing export file, or invalid JSON.
fn measure_triplet_with_hyperfine(
    hyperfine_bin: &Path,
    warmup_runs: u32,
    measured_runs: u32,
    json_path: &Path,
    commands: [&str; 3],
    sandbox: &SandboxDirPath,
    ports: (&dyn FsPort, &dyn ProcessPort),
) -> OlangResult<[SampleStats; 3]> {
    let (fs, runner) = ports;
    let [c0, c1, c2] = commands;
    let timeout = TimeoutMillis::new(900_000).unwrap_or(TimeoutMillis::ONE_HUNDRED_TWENTY_SECONDS);
    let spec = CommandSpec {
        binary: hyperfine_bin.to_path_buf(),
        args: vec![
            OsString::from("--shell=none"),
            OsString::from("--warmup"),
            OsString::from(warmup_runs.to_string()),
            OsString::from("--runs"),
            OsString::from(measured_runs.to_string()),
            OsString::from("--export-json"),
            json_path.as_os_str().to_owned(),
            OsString::from(c0),
            OsString::from(c1),
            OsString::from(c2),
        ],
        working_dir: Some(sandbox.clone()),
        env: benchmark_subprocess_env(),
        timeout,
    };
    let _ = run_checked_stdout(&spec, runner)?;
    let raw_json = fs.read_to_string(json_path)?;
    parse_hyperfine_triplet_json(&json_path.display().to_string(), &raw_json)
}

/// Compiles one staged `.ml` file, executes the binary once for stdout parity, and records binary size.
///
/// # Arguments
/// * `compiler_bin` - Compiler binary (`ocamlopt.opt` or `olang`).
/// * `opt_flag` - Optimization flag (`"-O2"` or `"-O3"`).
/// * `staged_ml_name` - Staged filename (`"<stem>.ml"`) inside `sandbox`.
/// * `exe_name` - Output binary filename inside `sandbox`.
/// * `sandbox` - Isolated per-benchmark [`SandboxDirPath`].
/// * `ports` - `(fs, runner)` boundary ports.
///
/// # Returns
/// Pair `(normalized_stdout, binary_size_bytes)`.
///
/// # Errors
/// Returns [`OlangError`] on compile failure, missing binary, or runtime failure.
fn compile_and_probe_once(
    compiler_bin: &Path,
    opt_flag: &str,
    staged_ml_name: &str,
    exe_name: &str,
    sandbox: &SandboxDirPath,
    ports: (&dyn FsPort, &dyn ProcessPort),
) -> OlangResult<(String, u64)> {
    let (fs, runner) = ports;
    let host_cwd = std::env::current_dir().unwrap_or_default();
    let abs_compiler = olang_oracle::absolutize_binary_with_cwd(compiler_bin, &host_cwd);
    let abs_sandbox = olang_oracle::absolutize_dir_with_cwd(sandbox.as_path(), &host_cwd);
    let env = benchmark_subprocess_env();
    let compile_spec = CommandSpec {
        binary: abs_compiler,
        args: vec![
            OsString::from(opt_flag),
            OsString::from(staged_ml_name),
            OsString::from("-o"),
            OsString::from(exe_name),
        ],
        working_dir: Some(sandbox.clone()),
        env: env.clone(),
        timeout: TimeoutMillis::ONE_HUNDRED_TWENTY_SECONDS,
    };
    let _ = run_checked_stdout(&compile_spec, runner)?;

    let exe_path = sandbox.as_path().join(exe_name);
    let bin_bytes = u64::try_from(fs.read_bytes(&exe_path)?.len()).unwrap_or(u64::MAX);

    let run_spec = CommandSpec {
        binary: abs_sandbox.join(exe_name),
        args: Vec::new(),
        working_dir: Some(sandbox.clone()),
        env,
        timeout: TimeoutMillis::ONE_HUNDRED_TWENTY_SECONDS,
    };
    let stdout = run_checked_stdout(&run_spec, runner)?;
    Ok((stdout, bin_bytes))
}

/// Builds `wasmtime` CLI arguments executing `wasm_path` for `triple`.
///
/// # Arguments
/// * `triple` - Target WASI triple (`"wasm32-wasip1"` or `"wasm32-wasip1-threads"`).
/// * `wasm_path` - Path to the compiled `.wasm` module.
///
/// # Returns
/// Ordered [`OsString`] argument vector for `wasmtime`.
fn build_wasmtime_bench_args(triple: &str, wasm_path: &Path) -> Vec<OsString> {
    let mut args = vec![
        OsString::from("run"),
        OsString::from("-W"),
        OsString::from("tail-call=y"),
        OsString::from("-W"),
        OsString::from("exceptions=y"),
    ];
    if triple == "wasm32-wasip1-threads" {
        args.push(OsString::from("-S"));
        args.push(OsString::from("threads=y"));
        args.push(OsString::from("-W"));
        args.push(OsString::from("threads=y"));
        args.push(OsString::from("-W"));
        args.push(OsString::from("shared-memory=y"));
    }
    args.push(wasm_path.as_os_str().to_owned());
    args
}

/// Cross-compiles one staged `.ml` file to `.wasm`, runs it under `Wasmtime`, and records size.
///
/// # Arguments
/// * `olang_bin` - `olang` compiler driver binary path.
/// * `wasmtime_bin` - `wasmtime` runtime binary path.
/// * `triple` - Target WASI triple (`"wasm32-wasip1"` or `"wasm32-wasip1-threads"`).
/// * `opt_flags` - `olang` optimization flags (`&["-O2"]` or `&["-O3", "-flto=thin", "--wasm-opt=O3"]`).
/// * `staged_io` - `(staged_ml_name, wasm_name)` inside `sandbox`.
/// * `sandbox` - Isolated per-benchmark [`SandboxDirPath`].
/// * `ports` - `(fs, runner)` boundary ports.
///
/// # Returns
/// Pair `(normalized_stdout, wasm_size_bytes)`.
///
/// # Errors
/// Returns [`OlangError`] on compile failure, missing `.wasm` output, or `Wasmtime` failure.
fn compile_and_probe_wasm_once(
    olang_bin: &Path,
    wasmtime_bin: &Path,
    triple: &str,
    opt_flags: &[&str],
    staged_io: (&str, &str),
    sandbox: &SandboxDirPath,
    ports: (&dyn FsPort, &dyn ProcessPort),
) -> OlangResult<(String, u64)> {
    let (fs, runner) = ports;
    let (staged_ml_name, wasm_name) = staged_io;
    let host_cwd = std::env::current_dir().unwrap_or_default();
    let abs_compiler = olang_oracle::absolutize_binary_with_cwd(olang_bin, &host_cwd);
    let abs_wasmtime = olang_oracle::absolutize_binary_with_cwd(wasmtime_bin, &host_cwd);
    let abs_sandbox = olang_oracle::absolutize_dir_with_cwd(sandbox.as_path(), &host_cwd);
    let env = benchmark_subprocess_env();

    let mut compile_args = vec![OsString::from("--target"), OsString::from(triple)];
    compile_args.extend(opt_flags.iter().map(OsString::from));
    compile_args.push(OsString::from(staged_ml_name));
    compile_args.push(OsString::from("-o"));
    compile_args.push(OsString::from(wasm_name));

    let compile_spec = CommandSpec {
        binary: abs_compiler,
        args: compile_args,
        working_dir: Some(sandbox.clone()),
        env: env.clone(),
        timeout: TimeoutMillis::ONE_HUNDRED_TWENTY_SECONDS,
    };
    let _ = run_checked_stdout(&compile_spec, runner)?;

    let wasm_path = sandbox.as_path().join(wasm_name);
    let wasm_bytes = u64::try_from(fs.read_bytes(&wasm_path)?.len()).unwrap_or(u64::MAX);

    let run_spec = CommandSpec {
        binary: abs_wasmtime,
        args: build_wasmtime_bench_args(triple, &abs_sandbox.join(wasm_name)),
        working_dir: Some(sandbox.clone()),
        env,
        timeout: TimeoutMillis::ONE_HUNDRED_TWENTY_SECONDS,
    };
    let stdout = run_checked_stdout(&run_spec, runner)?;
    Ok((stdout, wasm_bytes))
}

/// Builds the `(run_commands, compile_commands)` string triplets passed to `hyperfine --shell=none`.
///
/// # Arguments
/// * `staged_ml_name` - Staged `<stem>.ml` filename inside `abs_sb_dir`.
/// * `stem` - Workload filename stem (used to select `wasm32-wasip1-threads` vs `wasm32-wasip1`).
/// * `abs_sb_dir` - Anchored sandbox directory path.
/// * `host_cwd` - Host working directory used to anchor relative binary paths.
/// * `tools` - Resolved [`BenchToolPaths`].
///
/// # Returns
/// Pair `([ref_run, o2_run, o3_run], [ref_cmp, o2_cmp, o3_cmp])`.
fn build_hyperfine_command_triplets(
    staged_ml_name: &str,
    stem: &str,
    abs_sb_dir: &Path,
    host_cwd: &Path,
    tools: &BenchToolPaths,
) -> ([String; 3], [String; 3]) {
    let abs_ocamlopt = olang_oracle::absolutize_binary_with_cwd(&tools.ocamlopt, host_cwd);
    let abs_olang = olang_oracle::absolutize_binary_with_cwd(&tools.olang, host_cwd);
    let ocamlopt_tok = format_hyperfine_path(&abs_ocamlopt);
    let olang_tok = format_hyperfine_path(&abs_olang);
    let ref_run_cmd = format_hyperfine_path(&abs_sb_dir.join("ocamlopt_bin.exe"));
    let ref_cmp_cmd = format!("{ocamlopt_tok} -O2 {staged_ml_name} -o ocamlopt_cmp_bin.exe");

    match &tools.mode {
        ResolvedBenchMode::HostNative => {
            let two_run_cmd = format_hyperfine_path(&abs_sb_dir.join("olang_o2_bin.exe"));
            let three_run_cmd = format_hyperfine_path(&abs_sb_dir.join("olang_o3_bin.exe"));
            let two_cmp_cmd = format!("{olang_tok} -O2 {staged_ml_name} -o olang_o2_cmp_bin.exe");
            let three_cmp_cmd = format!("{olang_tok} -O3 {staged_ml_name} -o olang_o3_cmp_bin.exe");
            (
                [ref_run_cmd, two_run_cmd, three_run_cmd],
                [ref_cmp_cmd, two_cmp_cmd, three_cmp_cmd],
            )
        }
        ResolvedBenchMode::WasmWasi { wasmtime } => {
            let abs_wt = olang_oracle::absolutize_binary_with_cwd(wasmtime, host_cwd);
            let wt_tok = format_hyperfine_path(&abs_wt);
            let triple = wasm_benchmark_triple_for_stem(stem);
            let wt_flags = if triple == "wasm32-wasip1-threads" {
                "run -W tail-call=y -W exceptions=y -S threads=y -W threads=y -W shared-memory=y"
            } else {
                "run -W tail-call=y -W exceptions=y"
            };
            let o2_wasm = format_hyperfine_path(&abs_sb_dir.join("olang_o2_bin.wasm"));
            let o3_wasm = format_hyperfine_path(&abs_sb_dir.join("olang_o3_bin.wasm"));
            let two_run_cmd = format!("{wt_tok} {wt_flags} {o2_wasm}");
            let three_run_cmd = format!("{wt_tok} {wt_flags} {o3_wasm}");
            let two_cmp_cmd = format!(
                "{olang_tok} --target {triple} -O2 {staged_ml_name} -o olang_o2_cmp_bin.wasm"
            );
            let three_cmp_cmd = format!(
                "{olang_tok} --target {triple} -O3 -flto=thin --wasm-opt=O3 {staged_ml_name} -o olang_o3_cmp_bin.wasm"
            );
            (
                [ref_run_cmd, two_run_cmd, three_run_cmd],
                [ref_cmp_cmd, two_cmp_cmd, three_cmp_cmd],
            )
        }
    }
}

/// Measures all six `hyperfine` compile & run series inside `bench_sb` for a validated workload.
///
/// # Arguments
/// * `staged_ml_name` - Staged `<stem>.ml` filename inside `bench_sb`.
/// * `stem` - Workload filename stem.
/// * `bench_sb` - Isolated workload [`SandboxDirPath`].
/// * `args` - [`BenchmarkCliArgs`] supplying warmup and run counts.
/// * `tools` - Resolved [`BenchToolPaths`].
/// * `sizes` - `[ocamlopt_bytes, olang_o2_bytes, olang_o3_bytes]` binary/module sizes.
/// * `ports` - `(fs, runner)` boundary ports.
///
/// # Returns
/// Triple `(ocamlopt_metrics, olang_o2_metrics, olang_o3_metrics)`.
///
/// # Errors
/// Returns [`OlangError`] if any `hyperfine` run or JSON parse fails.
fn measure_all_compiler_modes(
    staged_ml_name: &str,
    stem: &str,
    bench_sb: &SandboxDirPath,
    args: &BenchmarkCliArgs,
    tools: &BenchToolPaths,
    sizes: [u64; 3],
    ports: (&dyn FsPort, &dyn ProcessPort),
) -> OlangResult<(
    CompilerModeMetrics,
    CompilerModeMetrics,
    CompilerModeMetrics,
)> {
    let sb_dir = bench_sb.as_path();
    let host_cwd = std::env::current_dir().unwrap_or_default();
    let abs_sb_dir = olang_oracle::absolutize_dir_with_cwd(sb_dir, &host_cwd);
    let ([ref_run_cmd, two_run_cmd, three_run_cmd], [ref_cmp_cmd, two_cmp_cmd, three_cmp_cmd]) =
        build_hyperfine_command_triplets(staged_ml_name, stem, &abs_sb_dir, &host_cwd, tools);

    let [ref_run, two_run, three_run] = measure_triplet_with_hyperfine(
        &tools.hyperfine,
        args.warmup_runs,
        args.measured_runs,
        &sb_dir.join("run_all.json"),
        [&ref_run_cmd, &two_run_cmd, &three_run_cmd],
        bench_sb,
        ports,
    )?;
    let [ref_cmp, two_cmp, three_cmp] = measure_triplet_with_hyperfine(
        &tools.hyperfine,
        args.warmup_runs,
        args.measured_runs,
        &sb_dir.join("compile_all.json"),
        [&ref_cmp_cmd, &two_cmp_cmd, &three_cmp_cmd],
        bench_sb,
        ports,
    )?;
    let [ref_bytes, two_bytes, three_bytes] = sizes;
    Ok((
        CompilerModeMetrics {
            compile: ref_cmp,
            execution: ref_run,
            binary_bytes: ref_bytes,
        },
        CompilerModeMetrics {
            compile: two_cmp,
            execution: two_run,
            binary_bytes: two_bytes,
        },
        CompilerModeMetrics {
            compile: three_cmp,
            execution: three_run,
            binary_bytes: three_bytes,
        },
    ))
}

/// Benchmarks a single `.ml` source file across `ocamlopt.opt -O2` and `olang` (`-O2` / `-O3`).
///
/// First compiles and runs all three configurations once—verifying exact `stdout` parity against
/// official `ocamlopt.opt` and pre-warming `olang`'s per-mask `stdlib` archive cache—before
/// invoking `hyperfine` to measure warm compilation and execution latencies + peak RSS.
///
/// # Arguments
/// * `ml_path` - Path to the `.ml` benchmark source file.
/// * `stem` - Filename stem (e.g. `"bench_01_int63_scalar_collatz_crc"`).
/// * `args` - [`BenchmarkCliArgs`] supplying warmup/run counts and `work_dir`.
/// * `tools` - Resolved [`BenchToolPaths`].
/// * `ports` - `(fs, runner)` boundary ports.
///
/// # Returns
/// Populated [`BenchmarkWorkloadRow`].
///
/// # Errors
/// Returns [`OlangError`] on I/O, compile/run failure, stdout parity mismatch, or `hyperfine` error.
fn benchmark_single_workload(
    ml_path: &Path,
    stem: &str,
    args: &BenchmarkCliArgs,
    tools: &BenchToolPaths,
    ports: (&dyn FsPort, &dyn ProcessPort),
) -> OlangResult<BenchmarkWorkloadRow> {
    let (fs, _) = ports;
    let bench_sb = args.work_dir.join_indexed_subdir(stem, 0);
    fs.create_dir_all(bench_sb.as_path())?;

    let staged_ml_name = format!("{stem}.ml");
    let ml_bytes = fs.read_bytes(ml_path)?;
    fs.write_bytes(&bench_sb.as_path().join(&staged_ml_name), &ml_bytes)?;

    let (ref_out, ref_bytes) = compile_and_probe_once(
        &tools.ocamlopt,
        "-O2",
        &staged_ml_name,
        "ocamlopt_bin.exe",
        &bench_sb,
        ports,
    )?;
    let ((two_out, two_bytes), (three_out, three_bytes)) = match &tools.mode {
        ResolvedBenchMode::HostNative => (
            compile_and_probe_once(
                &tools.olang,
                "-O2",
                &staged_ml_name,
                "olang_o2_bin.exe",
                &bench_sb,
                ports,
            )?,
            compile_and_probe_once(
                &tools.olang,
                "-O3",
                &staged_ml_name,
                "olang_o3_bin.exe",
                &bench_sb,
                ports,
            )?,
        ),
        ResolvedBenchMode::WasmWasi { wasmtime } => {
            let triple = wasm_benchmark_triple_for_stem(stem);
            (
                compile_and_probe_wasm_once(
                    &tools.olang,
                    wasmtime,
                    triple,
                    &["-O2"],
                    (&staged_ml_name, "olang_o2_bin.wasm"),
                    &bench_sb,
                    ports,
                )?,
                compile_and_probe_wasm_once(
                    &tools.olang,
                    wasmtime,
                    triple,
                    &["-O3", "-flto=thin", "--wasm-opt=O3"],
                    (&staged_ml_name, "olang_o3_bin.wasm"),
                    &bench_sb,
                    ports,
                )?,
            )
        }
    };

    if ref_out != two_out || ref_out != three_out {
        return Err(OlangError::OracleComparisonMismatch {
            test_path: ml_path.to_path_buf(),
            details: format!(
                "benchmark stdout mismatch: ocamlopt='{}', olang -O2='{}', olang -O3='{}'",
                ref_out.trim(),
                two_out.trim(),
                three_out.trim()
            ),
        });
    }

    let (ocamlopt, olang_o2, olang_o3) = measure_all_compiler_modes(
        &staged_ml_name,
        stem,
        &bench_sb,
        args,
        tools,
        [ref_bytes, two_bytes, three_bytes],
        ports,
    )?;
    Ok(BenchmarkWorkloadRow {
        name: stem.to_owned(),
        ocamlopt,
        olang_o2,
        olang_o3,
    })
}

/// Discovers matching `.ml` benchmark workloads inside `suite_dir`.
///
/// # Arguments
/// * `suite_dir` - Directory containing `.ml` benchmark files.
/// * `filter` - Optional substring filter matched against filename stems.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Non-empty sorted vector of `(ml_path, stem_string)` pairs.
///
/// # Errors
/// Returns [`OlangError`] if listing `suite_dir` fails or zero `.ml` workloads match.
fn collect_suite_workloads(
    suite_dir: &Path,
    filter: Option<&str>,
    fs: &dyn FsPort,
) -> OlangResult<Vec<(PathBuf, String)>> {
    let all_files = fs.list_files_recursive(suite_dir)?;
    let mut selected = Vec::new();
    for path in all_files {
        if path.extension().and_then(|e| e.to_str()) != Some("ml") {
            continue;
        }
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("bench")
            .to_owned();
        if let Some(needle) = filter
            && !stem.contains(needle)
        {
            continue;
        }
        selected.push((path, stem));
    }
    if selected.is_empty() {
        return Err(OlangError::CliUsage {
            tool: "benchmark",
            message: format!(
                "no matching .ml benchmark files found in '{}'",
                suite_dir.display()
            ),
        });
    }
    Ok(selected)
}

/// Executes the `olang-test benchmark` suite and surgically updates the table in `args.markdown_out`.
///
/// # Arguments
/// * `args` - Validated [`BenchmarkCliArgs`].
/// * `env` - [`ToolDiscoveryEnv`] supplying binary discovery paths.
/// * `fs` - [`FsPort`] implementation.
/// * `runner` - [`ProcessPort`] implementation.
///
/// # Returns
/// Summary status message reporting updated `BENCHMARKS.md` path and rendered table preview.
///
/// # Errors
/// Returns [`OlangError`] if binary lookup, OCaml version check, parity verification, `hyperfine`
/// execution, or `BENCHMARKS.md` marker replacement fails.
pub fn run_benchmark_suite(
    args: &BenchmarkCliArgs,
    env: &ToolDiscoveryEnv,
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
) -> OlangResult<String> {
    let existing_md = fs.read_to_string(&args.markdown_out)?;
    let (md_before, md_after) = split_table_markers_for_mode(&existing_md, args.mode)?;

    let resolved_mode = match args.mode {
        BenchmarkSuiteMode::HostNative => ResolvedBenchMode::HostNative,
        BenchmarkSuiteMode::WasmWasi => ResolvedBenchMode::WasmWasi {
            wasmtime: env.resolve_binary(
                "benchmark",
                "wasmtime",
                args.wasmtime_bin.as_deref(),
                fs,
            )?,
        },
    };
    let tools = BenchToolPaths {
        ocamlopt: env.resolve_binary(
            "benchmark",
            "ocamlopt.opt",
            args.ocamlopt_bin.as_deref(),
            fs,
        )?,
        olang: env.resolve_binary("benchmark", "olang", args.olang_bin.as_deref(), fs)?,
        hyperfine: env.resolve_binary(
            "benchmark",
            "hyperfine",
            args.hyperfine_bin.as_deref(),
            fs,
        )?,
        mode: resolved_mode,
    };
    let ocamlopt_ver = verify_ocamlopt_version(&tools.ocamlopt, runner)?;
    let workloads = collect_suite_workloads(&args.suite_dir, args.suite_filter.as_deref(), fs)?;

    let mut rows = Vec::with_capacity(workloads.len());
    for (ml_path, stem) in &workloads {
        rows.push(benchmark_single_workload(
            ml_path,
            stem,
            args,
            &tools,
            (fs, runner),
        )?);
    }

    let table = render_benchmark_table_for_mode(&rows, &ocamlopt_ver, args.mode);
    let updated_md = splice_table_for_mode(&md_before, &table, &md_after, args.mode);
    fs.write_bytes(&args.markdown_out, updated_md.as_bytes())?;

    Ok(format!(
        "benchmark: updated {} ({} workloads vs ocamlopt {ocamlopt_ver})\n\n{table}",
        args.markdown_out.display(),
        rows.len()
    ))
}
