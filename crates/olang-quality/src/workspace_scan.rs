// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Single-pass multithreaded content-addressed `olang-quality` workspace engine.
//!
//! Replaces 4 sequential directory walks with one directory enumeration, SHA-256 + mtime
//! persistent caching, `std::thread::scope` parallel workers, and deterministic error sorting.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_ports::fs::FsPort;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    WorkspacePathClass, classify_repo_rel_path,
    coverage_audit::compute_basis_points,
    doc_audit::audit_single_repo_file_docs_str,
    hygiene::{
        STAGED_WORKSPACE_MAX_RUST_LINES, audit_cargo_lock_bans, audit_single_repo_file_hygiene_str,
    },
    normalize_repo_rel_path,
    shields::{DocCoverageMetrics, ShieldKind, upsert_shield_in_markdown},
    spdx::{markdown_heading_slug, verify_spdx_header, verify_test_spec_citation_cached},
};

/// Monotonic schema version invalidating stale `olang-quality-audit-cache.json` entries whenever rules change.
pub const AUDITOR_SCHEMA_VERSION: u32 = 1;

/// Cache utilization policy for [`FusedAuditConfig`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AuditCacheMode {
    /// Read and write `<cache_path>` to skip unchanged verified files.
    Enabled,
    /// Ignore any existing cache file (`--no-cache`) and re-audit 100% of files from scratch.
    BypassNoCache,
}

/// `README.md` `% doc coverage` badge update policy during a fused workspace scan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DocShieldUpdatePolicy {
    /// Measure documentation coverage only without modifying `README.md`.
    ReadOnly,
    /// Atomically update `README.md`'s `% doc coverage` badge if changed.
    UpdateReadmeBadge,
}

/// Configuration bundle controlling [`run_workspace_fused_audit`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FusedAuditConfig {
    /// Cache utilization mode (`Enabled` vs `BypassNoCache`).
    pub cache_mode: AuditCacheMode,
    /// Optional persistent JSON cache path (`<target>/olang-quality-audit-cache.json`).
    pub cache_path: Option<PathBuf>,
    /// Maximum allowed line count for `.rs` files (`.py` and `.sh` always enforce `2,000`).
    pub max_rust_lines: usize,
    /// Whether to update `README.md`'s `% doc coverage` shield in the same single pass.
    pub doc_shield_policy: DocShieldUpdatePolicy,
}

impl Default for FusedAuditConfig {
    fn default() -> Self {
        Self {
            cache_mode: AuditCacheMode::Enabled,
            cache_path: None,
            max_rust_lines: STAGED_WORKSPACE_MAX_RUST_LINES,
            doc_shield_policy: DocShieldUpdatePolicy::ReadOnly,
        }
    }
}

/// Aggregated verification counts and doc-shield metrics produced by [`run_workspace_fused_audit`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FusedWorkspaceAuditReport {
    /// Total files verified for SPDX `Apache-2.0 WITH LLVM-exception` + `SPEC:` provenance.
    pub spdx_verified_files: usize,
    /// Total source/header/script/stdlib/WASM files verified at 100% doc coverage.
    pub doc_verified_files: usize,
    /// Total `.rs`, `.py`, and `.sh` files verified for hygiene and line-count limits.
    pub hygiene_verified_files: usize,
    /// Number of unchanged clean files satisfied from the persistent content-addressed cache.
    pub cache_hits: usize,
    /// Measured workspace `% doc coverage` metrics.
    pub doc_metrics: DocCoverageMetrics,
}

/// Persistent JSON envelope stored at `<target>/olang-quality-audit-cache.json`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct PersistentAuditCache {
    /// Schema version that wrote this cache (`AUDITOR_SCHEMA_VERSION`).
    schema_version: u32,
    /// Configured `max_rust_lines` ceiling active when entries were verified.
    max_rust_lines: usize,
    /// SHA-256 fingerprint of all `specs/*.md` heading anchor tables.
    specs_fingerprint_sha256: String,
    /// Per-file verified metadata keyed by normalized repository-relative path.
    entries: BTreeMap<String, CachedCleanFileEntry>,
}

/// Cached clean verification record for a single repository file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct CachedCleanFileEntry {
    /// Exact byte size at verification time.
    byte_len: u64,
    /// Whole seconds of file mtime (`0` on virtual filesystems).
    mtime_secs: i64,
    /// Subsecond nanoseconds of file mtime (`0` on virtual filesystems).
    mtime_nanos: u32,
    /// Lowercase 64-hex-character SHA-256 digest of raw file bytes.
    sha256_hex: String,
    /// Contribution (`0` or `1`) to `spdx_verified_files`.
    spdx_counted: u8,
    /// Contribution (`0` or `1`) to `doc_verified_files` and `DocCoverageMetrics`.
    doc_counted: u8,
    /// Contribution (`0` or `1`) to `hygiene_verified_files`.
    hygiene_counted: u8,
}

/// Per-file outcome emitted by a worker thread during [`run_workspace_fused_audit`].
struct FileScanOutcome {
    /// Normalized repository-relative path (used for deterministic sorting).
    rel_str: String,
    ///Whether this file was satisfied via cache hit (`true`) or freshly parsed (`false`).
    was_cache_hit: bool,
    /// Either the verified [`CachedCleanFileEntry`] or the first [`OlangError`] on this file.
    result: OlangResult<CachedCleanFileEntry>,
}

/// Computes the lowercase 64-char hex SHA-256 digest of `bytes`.
///
/// # Arguments
/// * `bytes` - Input byte slice.
///
/// # Returns
/// 64-character lowercase hexadecimal SHA-256 string.
#[must_use]
pub fn sha256_hex_bytes(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut hex = String::with_capacity(64);
    for byte in digest {
        let _ = write!(hex, "{byte:02x}");
    }
    hex
}

/// Pre-indexes all `specs/*.md` heading anchor slugs and returns `(slug_map, combined_sha256)`.
///
/// # Arguments
/// * `repo_root` - Workspace root directory.
/// * `candidate_files` - Pre-enumerated workspace file list.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Pair `(spec_doc_to_slugs, fingerprint_sha256)`.
///
/// # Errors
/// Returns [`OlangError`] if reading an existing `specs/*.md` file fails.
fn build_specs_slug_index(
    repo_root: &Path,
    candidate_files: &[(String, PathBuf, WorkspacePathClass)],
    fs: &dyn FsPort,
) -> OlangResult<(BTreeMap<String, BTreeSet<String>>, String)> {
    let mut slug_map: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut hasher = Sha256::new();
    for (rel_str, full_path, _) in candidate_files {
        if rel_str.starts_with("specs/") && crate::has_ascii_ext(rel_str, "md") {
            let rel_path = full_path.strip_prefix(repo_root).unwrap_or(full_path);
            let norm = normalize_repo_rel_path(rel_path);
            let text = fs.read_to_string(full_path)?;
            hasher.update(norm.as_bytes());
            hasher.update(b"\0");
            hasher.update(text.as_bytes());
            hasher.update(b"\0");
            let slugs: BTreeSet<String> = text.lines().filter_map(markdown_heading_slug).collect();
            slug_map.insert(norm, slugs);
        }
    }
    let digest = hasher.finalize();
    let mut fp = String::with_capacity(64);
    for byte in digest {
        let _ = write!(fp, "{byte:02x}");
    }
    Ok((slug_map, fp))
}

/// Loads a valid [`PersistentAuditCache`] when caching is enabled and schema/parameters match.
///
/// # Arguments
/// * `config` - Active [`FusedAuditConfig`].
/// * `specs_fp` - Current `specs/*.md` SHA-256 fingerprint.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Validated existing cache map, or an empty map on cold/mismatched/corrupt cache.
fn load_valid_audit_cache(
    config: &FusedAuditConfig,
    specs_fp: &str,
    fs: &dyn FsPort,
) -> BTreeMap<String, CachedCleanFileEntry> {
    if config.cache_mode == AuditCacheMode::BypassNoCache {
        return BTreeMap::new();
    }
    let Some(cache_path) = &config.cache_path else {
        return BTreeMap::new();
    };
    let Ok(raw) = fs.read_to_string(cache_path) else {
        return BTreeMap::new();
    };
    let Ok(parsed) = serde_json::from_str::<PersistentAuditCache>(&raw) else {
        return BTreeMap::new();
    };
    if parsed.schema_version == AUDITOR_SCHEMA_VERSION
        && parsed.max_rust_lines == config.max_rust_lines
        && parsed.specs_fingerprint_sha256 == specs_fp
    {
        parsed.entries
    } else {
        BTreeMap::new()
    }
}

/// Runs SPDX/`SPEC:`, language doc, and language hygiene checks on a decoded UTF-8 file string.
///
/// # Arguments
/// * `repo_root` - Workspace root path.
/// * `item` - Tuple `(rel_str, full_path, path_class)`.
/// * `source` - Decoded UTF-8 file contents.
/// * `max_rust_lines` - `.rs` line-limit ceiling.
/// * `specs_index` - Pre-computed `specs/*.md` heading slug index.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Triple `(spdx_counted, doc_counted, hygiene_counted)`.
///
/// # Errors
/// Returns [`OlangError`] on the first SPDX, doc, line-limit, or hygiene violation.
fn audit_decoded_file_contents(
    repo_root: &Path,
    item: &(String, PathBuf, WorkspacePathClass),
    source: &str,
    max_rust_lines: usize,
    specs_index: &BTreeMap<String, BTreeSet<String>>,
    fs: &dyn FsPort,
) -> OlangResult<(u8, u8, u8)> {
    let (rel_str, full_path, path_class) = item;
    let spdx_counted = if path_class.is_spdx_ignored() {
        0
    } else {
        let rel_path = full_path.strip_prefix(repo_root).unwrap_or(full_path);
        verify_spdx_header(full_path, source)?;
        verify_test_spec_citation_cached(repo_root, rel_path, source, Some(specs_index), fs)?;
        1
    };

    let doc_counted =
        if let Some(doc_res) = audit_single_repo_file_docs_str(rel_str, full_path, source) {
            doc_res?;
            1
        } else {
            0
        };

    let hygiene_counted = if let Some(hyg_res) =
        audit_single_repo_file_hygiene_str(rel_str, full_path, source, max_rust_lines)
    {
        hyg_res?;
        1
    } else {
        0
    };

    Ok((spdx_counted, doc_counted, hygiene_counted))
}

/// Audits a single workspace file, consulting `(byte_len, mtime)` and SHA-256 cache entries first.
///
/// # Arguments
/// * `repo_root` - Workspace root path.
/// * `item` - Tuple `(rel_str, full_path, path_class)`.
/// * `max_rust_lines` - `.rs` line-limit threshold.
/// * `specs_index` - Pre-computed `specs/*.md` heading slug index.
/// * `prior_cache` - Previously verified clean cache map.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// [`FileScanOutcome`] capturing either a clean cache entry or the deterministic violation.
fn scan_one_workspace_file(
    repo_root: &Path,
    item: &(String, PathBuf, WorkspacePathClass),
    max_rust_lines: usize,
    specs_index: &BTreeMap<String, BTreeSet<String>>,
    prior_cache: &BTreeMap<String, CachedCleanFileEntry>,
    fs: &dyn FsPort,
) -> FileScanOutcome {
    let (rel_str, full_path, _) = item;
    let stat_opt = fs.file_stat(full_path).ok();

    if let (Some(stat), Some(cached)) = (stat_opt, prior_cache.get(rel_str))
        && stat.mtime_secs != 0
        && stat.byte_len == cached.byte_len
        && stat.mtime_secs == cached.mtime_secs
        && stat.mtime_nanos == cached.mtime_nanos
    {
        return FileScanOutcome {
            rel_str: rel_str.clone(),
            was_cache_hit: true,
            result: Ok(cached.clone()),
        };
    }

    let raw_bytes = match fs.read_bytes(full_path) {
        Ok(b) => b,
        Err(err) => {
            return FileScanOutcome {
                rel_str: rel_str.clone(),
                was_cache_hit: false,
                result: Err(err),
            };
        }
    };
    let digest_hex = sha256_hex_bytes(&raw_bytes);
    let byte_len = u64::try_from(raw_bytes.len()).unwrap_or(0);
    let (mtime_secs, mtime_nanos) = stat_opt.map_or((0, 0), |st| (st.mtime_secs, st.mtime_nanos));

    if let Some(cached) = prior_cache.get(rel_str)
        && cached.byte_len == byte_len
        && cached.sha256_hex == digest_hex
    {
        return FileScanOutcome {
            rel_str: rel_str.clone(),
            was_cache_hit: true,
            result: Ok(CachedCleanFileEntry {
                mtime_secs,
                mtime_nanos,
                ..cached.clone()
            }),
        };
    }

    let source = match std::str::from_utf8(&raw_bytes) {
        Ok(s) => s,
        Err(utf8_err) => {
            return FileScanOutcome {
                rel_str: rel_str.clone(),
                was_cache_hit: false,
                result: Err(OlangError::utf8_slice(
                    full_path.display().to_string(),
                    utf8_err,
                )),
            };
        }
    };

    match audit_decoded_file_contents(repo_root, item, source, max_rust_lines, specs_index, fs) {
        Ok((spdx_counted, doc_counted, hygiene_counted)) => FileScanOutcome {
            rel_str: rel_str.clone(),
            was_cache_hit: false,
            result: Ok(CachedCleanFileEntry {
                byte_len,
                mtime_secs,
                mtime_nanos,
                sha256_hex: digest_hex,
                spdx_counted,
                doc_counted,
                hygiene_counted,
            }),
        },
        Err(err) => FileScanOutcome {
            rel_str: rel_str.clone(),
            was_cache_hit: false,
            result: Err(err),
        },
    }
}

/// Persists updated cache JSON (when enabled) and updates `README.md` `% doc coverage` badge (when requested).
///
/// # Arguments
/// * `repo_root` - Workspace root directory.
/// * `config` - Active [`FusedAuditConfig`].
/// * `specs_fp` - SHA-256 fingerprint of `specs/*.md`.
/// * `entries` - Verified clean per-file cache entries.
/// * `doc_bps` - Measured documentation coverage basis points.
/// * `fs` - [`FsPort`] implementation.
///
/// # Errors
/// Returns [`OlangError`] if reading or updating `README.md` fails under [`DocShieldUpdatePolicy::UpdateReadmeBadge`].
fn persist_cache_and_optional_doc_shield(
    repo_root: &Path,
    config: &FusedAuditConfig,
    specs_fp: String,
    entries: BTreeMap<String, CachedCleanFileEntry>,
    doc_bps: u32,
    fs: &dyn FsPort,
) -> OlangResult<()> {
    if config.cache_mode == AuditCacheMode::Enabled
        && let Some(cache_path) = &config.cache_path
    {
        if let Some(parent) = cache_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            let _ = fs.create_dir_all(parent);
        }
        let payload = PersistentAuditCache {
            schema_version: AUDITOR_SCHEMA_VERSION,
            max_rust_lines: config.max_rust_lines,
            specs_fingerprint_sha256: specs_fp,
            entries,
        };
        let serialized = serde_json::to_string(&payload).unwrap_or_default();
        let _ = fs.write_bytes(cache_path, serialized.as_bytes());
    }

    if config.doc_shield_policy == DocShieldUpdatePolicy::UpdateReadmeBadge {
        let readme_path = repo_root.join("README.md");
        let original = fs.read_to_string(&readme_path)?;
        let updated = upsert_shield_in_markdown(&original, ShieldKind::DocCoverage, doc_bps);
        if updated != original {
            fs.write_bytes(&readme_path, updated.as_bytes())?;
        }
    }
    Ok(())
}

/// Runs the fused multithreaded content-addressed workspace audit across SPDX, docs, hygiene, line limits, and doc-shield.
///
/// # Arguments
/// * `repo_root` - Workspace root directory.
/// * `config` - [`FusedAuditConfig`] specifying cache mode/path, Rust line cap, and `README.md` shield update policy.
/// * `fs` - [`FsPort`] implementation (`Send + Sync` across scoped worker threads).
///
/// # Returns
/// [`FusedWorkspaceAuditReport`] summarizing verified file counts, cache hits, and doc coverage metrics.
///
/// # Errors
/// Returns the first deterministically sorted [`OlangError`] if `Cargo.lock` or any workspace file fails verification.
pub fn run_workspace_fused_audit(
    repo_root: &Path,
    config: &FusedAuditConfig,
    fs: &dyn FsPort,
) -> OlangResult<FusedWorkspaceAuditReport> {
    let lock_path = repo_root.join("Cargo.lock");
    if fs.exists(&lock_path) {
        audit_cargo_lock_bans(&lock_path, fs)?;
    }

    let raw_files = fs.list_files_recursive(repo_root)?;
    let mut work_items: Vec<(String, PathBuf, WorkspacePathClass)> = Vec::new();
    for full_path in raw_files {
        let rel = full_path.strip_prefix(repo_root).unwrap_or(&full_path);
        let cls = classify_repo_rel_path(rel);
        if cls.is_ephemeral() {
            continue;
        }
        work_items.push((normalize_repo_rel_path(rel), full_path, cls));
    }
    work_items.sort_by(|a, b| a.0.cmp(&b.0));

    let (specs_index, specs_fp) = build_specs_slug_index(repo_root, &work_items, fs)?;
    let prior_cache = load_valid_audit_cache(config, &specs_fp, fs);

    let max_threads = std::thread::available_parallelism()
        .map_or(1, NonZeroUsize::get)
        .clamp(1, 8);
    let worker_count = work_items.len().min(max_threads).max(1);
    let chunk_size = work_items.len().div_ceil(worker_count).max(1);

    let chunks: Vec<&[(String, PathBuf, WorkspacePathClass)]> =
        work_items.chunks(chunk_size).collect();
    let mut chunk_batches: Vec<Vec<FileScanOutcome>> =
        (0..chunks.len()).map(|_| Vec::new()).collect();
    std::thread::scope(|scope| {
        for (chunk, out_slot) in chunks.into_iter().zip(chunk_batches.iter_mut()) {
            let specs_ref = &specs_index;
            let cache_ref = &prior_cache;
            let max_rs = config.max_rust_lines;
            scope.spawn(move || {
                let mut local = Vec::with_capacity(chunk.len());
                for item in chunk {
                    local.push(scan_one_workspace_file(
                        repo_root, item, max_rs, specs_ref, cache_ref, fs,
                    ));
                }
                *out_slot = local;
            });
        }
    });
    let mut outcomes: Vec<FileScanOutcome> = chunk_batches.into_iter().flatten().collect();

    outcomes.sort_by(|a, b| a.rel_str.cmp(&b.rel_str));
    let mut new_entries = BTreeMap::new();
    let mut spdx_verified_files: usize = 0;
    let mut doc_verified_files: usize = 0;
    let mut hygiene_verified_files: usize = 0;
    let mut cache_hits: usize = 0;

    for outcome in outcomes {
        let entry = outcome
            .result
            .map_err(|err| OlangError::CodeHygieneViolation {
                file: PathBuf::from(&outcome.rel_str),
                line: 1,
                construct: err.to_string(),
            })?;
        if outcome.was_cache_hit {
            cache_hits = cache_hits.saturating_add(1);
        }
        spdx_verified_files = spdx_verified_files.saturating_add(usize::from(entry.spdx_counted));
        doc_verified_files = doc_verified_files.saturating_add(usize::from(entry.doc_counted));
        hygiene_verified_files =
            hygiene_verified_files.saturating_add(usize::from(entry.hygiene_counted));
        new_entries.insert(outcome.rel_str, entry);
    }

    let doc_total_u64 = u64::try_from(doc_verified_files).unwrap_or(0);
    let doc_metrics = DocCoverageMetrics {
        compliant_files: doc_total_u64,
        total_files: doc_total_u64,
        percent_bps: compute_basis_points(doc_total_u64, doc_total_u64),
    };
    persist_cache_and_optional_doc_shield(
        repo_root,
        config,
        specs_fp,
        new_entries,
        doc_metrics.percent_bps,
        fs,
    )?;

    Ok(FusedWorkspaceAuditReport {
        spdx_verified_files,
        doc_verified_files,
        hygiene_verified_files,
        cache_hits,
        doc_metrics,
    })
}
