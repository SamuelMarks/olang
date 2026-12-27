// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Metadata-indexed `stdlib-stat-index.bin`, transitive dead-module pruning, and parallel wave builder.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use olang_codegen::{DebugInfoMode, LlvmTargetPort, LtoMode, OCMX_MAGIC, OcmxArtifactCache};
use olang_error::OlangResult;
use olang_mlir::PersistentMlirSession;
use olang_ports::{
    fs::{FileStatMetadata, FsPort},
    process::ProcessPort,
};
use olang_sema::{
    SemaAliasDepsMode, SemaConfig, check_interface, cmi::OCMI_V2_MAGIC, emit_verified_cmi,
};
use olang_syntax::{
    ast::{ModExpr, ModPath, StructItem},
    lexer::{TokenKind, tokenize},
    parser::parse_implementation,
};
use olang_types::compiler::{
    ArtifactNamingConvention, OptimizationLevel, PgoMode, StaticArchiverFlavor, TargetCpuPolicy,
    TargetTriple,
};

use crate::{
    cli::CompanionLibrary,
    dep_graph::{
        AliasDepsMode, STDLIB_BUILD_ORDER, extract_free_module_refs_ml_with_mode,
        extract_free_module_refs_mli_with_mode, stdlib_build_waves, unit_name_from_path,
    },
    startup::LinkedUnitSpec,
};

use super::{
    DriverToolchainPaths, OpaqueMode, PreparedStdlib, StdlibCacheProfile, UnitCodegenConfig,
    UnitLinkRole, archive_stdlib_objects, compile_ml_unit_with_config_and_cache,
};

/// 4-byte binary magic prefix (`"OLSI"`) for `stdlib-stat-index.bin`.
const STDLIB_STAT_INDEX_MAGIC: [u8; 4] = *b"OLSI";

/// Salted binary wire format version (`v30`) for `stdlib-stat-index.bin`.
///
/// Mixes `CARGO_PKG_VERSION`, [`OCMI_V2_MAGIC`], and [`OCMX_MAGIC`] so compiler or format upgrades
/// deterministically invalidate stale cached `stdlib` artifacts.
pub const STDLIB_STAT_INDEX_VERSION: u32 = {
    let mut hash: u32 = 0x811c_9dc5_u32 ^ 0x001f_u32;
    let mut pkg = env!("CARGO_PKG_VERSION").as_bytes();
    while let Some((&b, rest)) = pkg.split_first() {
        hash = (hash ^ u32::from_le_bytes([b, 0, 0, 0])).wrapping_mul(0x0100_0193);
        pkg = rest;
    }
    let mut cmi = OCMI_V2_MAGIC.as_slice();
    while let Some((&b, rest)) = cmi.split_first() {
        hash = (hash ^ u32::from_le_bytes([b, 0, 0, 0])).wrapping_mul(0x0100_0193);
        cmi = rest;
    }
    let mut ocmx = OCMX_MAGIC.as_slice();
    while let Some((&b, rest)) = ocmx.split_first() {
        hash = (hash ^ u32::from_le_bytes([b, 0, 0, 0])).wrapping_mul(0x0100_0193);
        ocmx = rest;
    }
    hash
};

/// Filename of the metadata-indexed `stdlib` tree manifest inside `cache_root_dir`.
pub const STDLIB_STAT_INDEX_FILENAME: &str = "stdlib-stat-index.bin";

/// Readiness stamp written inside `cmi_dir` once all required `.ocmi` and `.ocmx` artifacts are staged.
pub const STDLIB_READY_STAMP_FILENAME: &str = "cmi-ocmx-ready.stamp";

/// Cross-process advisory lock file coordinating concurrent cold `stdlib` builds in `profile_dir`.
pub const STDLIB_BUILD_LOCK_FILENAME: &str = ".stdlib-build.lock";

/// Reports whether `profile_dir` already contains both its archived `stdlib` library and readiness stamp.
///
/// # Arguments
/// * `archive_path` - Target `libolang_stdlib.a` / `olang_stdlib.lib` archive path.
/// * `ready_stamp` - Target [`STDLIB_READY_STAMP_FILENAME`] stamp path inside `cmi_dir`.
/// * `fs` - [`FsPort`] queried for path existence.
///
/// # Returns
/// `true` when both `archive_path` and `ready_stamp` exist.
fn is_stdlib_profile_ready(archive_path: &Path, ready_stamp: &Path, fs: &dyn FsPort) -> bool {
    fs.exists(archive_path) && fs.exists(ready_stamp)
}

/// Outcome of validating `stdlib-stat-index.bin` against filesystem `stat` metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StatCacheOutcome {
    /// Cached `stdlib-stat-index.bin` matched all `stdlib/*.{mli,ml}` `stat` entries with zero source reads.
    WarmHit,
    /// Manifest was missing, stale, or corrupted and was rebuilt from `stdlib/*.{mli,ml}` sources.
    ColdRebuild,
}

/// Decoded `stdlib-stat-index.bin` manifest mapping `(rel_path, stat)` -> `(tree_digest, stem_deps)`.
struct DecodedStdlibStatIndex {
    /// Cached 64-bit FNV-1a content digest of all `stdlib/*.{mli,ml}` files.
    tree_digest: u64,
    /// Ordered `(rel_filename, FileStatMetadata)` entries recorded when `tree_digest` was computed.
    file_stats: Vec<(String, FileStatMetadata)>,
    /// Cached runtime dependency lists keyed by `stdlib` stem.
    deps_by_stem: BTreeMap<String, Vec<String>>,
}

/// Appends a length-prefixed UTF-8 string (`u32` little-endian length + bytes) into `buf`.
///
/// # Arguments
/// * `buf` - Output byte buffer.
/// * `s` - UTF-8 string to append.
fn push_lp_str(buf: &mut Vec<u8>, s: &str) {
    let len = u32::try_from(s.len()).unwrap_or(0);
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

/// Reads a `u32` little-endian integer advancing `raw`.
///
/// # Arguments
/// * `raw` - Mutable slice cursor.
///
/// # Returns
/// Decoded `u32`, or `None` on EOF.
fn read_u32_le(raw: &mut &[u8]) -> Option<u32> {
    let (&arr, rest) = raw.split_first_chunk::<4>()?;
    *raw = rest;
    Some(u32::from_le_bytes(arr))
}

/// Reads a `u64` little-endian integer advancing `raw`.
///
/// # Arguments
/// * `raw` - Mutable slice cursor.
///
/// # Returns
/// Decoded `u64`, or `None` on EOF.
fn read_u64_le(raw: &mut &[u8]) -> Option<u64> {
    let (&arr, rest) = raw.split_first_chunk::<8>()?;
    *raw = rest;
    Some(u64::from_le_bytes(arr))
}

/// Reads a length-prefixed UTF-8 string advancing `raw`.
///
/// # Arguments
/// * `raw` - Mutable slice cursor.
///
/// # Returns
/// Decoded `String`, or `None` on EOF or invalid UTF-8.
fn read_lp_str(raw: &mut &[u8]) -> Option<String> {
    let len = usize::try_from(read_u32_le(raw)?).unwrap_or(usize::MAX);
    let (bytes, rest) = raw.split_at_checked(len)?;
    let text = std::str::from_utf8(bytes).ok()?.to_owned();
    *raw = rest;
    Some(text)
}

/// Serializes `(tree_digest, file_stats, deps_by_stem)` into `stdlib-stat-index.bin` bytes.
///
/// # Arguments
/// * `tree_digest` - Computed 64-bit FNV-1a digest.
/// * `file_stats` - Ordered `(rel_filename, FileStatMetadata)` slice.
/// * `deps_by_stem` - Map of `stem -> free_module_refs`.
///
/// # Returns
/// Serialized manifest byte vector.
fn encode_stdlib_stat_index(
    tree_digest: u64,
    file_stats: &[(String, FileStatMetadata)],
    deps_by_stem: &BTreeMap<String, Vec<String>>,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(2048);
    out.extend_from_slice(&STDLIB_STAT_INDEX_MAGIC);
    out.extend_from_slice(&STDLIB_STAT_INDEX_VERSION.to_le_bytes());
    out.extend_from_slice(&tree_digest.to_le_bytes());
    let fcount = u32::try_from(file_stats.len()).unwrap_or(0);
    out.extend_from_slice(&fcount.to_le_bytes());
    for (rel, st) in file_stats {
        push_lp_str(&mut out, rel);
        out.extend_from_slice(&st.byte_len.to_le_bytes());
        out.extend_from_slice(&st.mtime_secs.to_le_bytes());
        out.extend_from_slice(&st.mtime_nanos.to_le_bytes());
    }
    let dcount = u32::try_from(deps_by_stem.len()).unwrap_or(0);
    out.extend_from_slice(&dcount.to_le_bytes());
    for (stem, refs) in deps_by_stem {
        push_lp_str(&mut out, stem);
        let rcount = u32::try_from(refs.len()).unwrap_or(0);
        out.extend_from_slice(&rcount.to_le_bytes());
        for r in refs {
            push_lp_str(&mut out, r);
        }
    }
    out
}

/// Decodes `stdlib-stat-index.bin` bytes, returning `None` on magic/version mismatch, truncation, or trailing bytes.
///
/// # Arguments
/// * `raw` - Raw manifest byte slice.
///
/// # Returns
/// `Some(DecodedStdlibStatIndex)` when valid and trailing-byte-clean, else `None`.
fn decode_stdlib_stat_index(mut raw: &[u8]) -> Option<DecodedStdlibStatIndex> {
    let (&magic, rest) = raw.split_first_chunk::<4>()?;
    if magic != STDLIB_STAT_INDEX_MAGIC {
        return None;
    }
    raw = rest;
    if read_u32_le(&mut raw)? != STDLIB_STAT_INDEX_VERSION {
        return None;
    }
    let tree_digest = read_u64_le(&mut raw)?;
    let fcount = usize::try_from(read_u32_le(&mut raw)?).unwrap_or(0);
    let mut file_stats = Vec::with_capacity(fcount.min(256));
    for _ in 0..fcount {
        let rel = read_lp_str(&mut raw)?;
        let byte_len = read_u64_le(&mut raw)?;
        let mtime_secs = read_u64_le(&mut raw)?.cast_signed();
        let mtime_nanos = read_u32_le(&mut raw)?;
        file_stats.push((
            rel,
            FileStatMetadata {
                byte_len,
                mtime_secs,
                mtime_nanos,
            },
        ));
    }
    let dcount = usize::try_from(read_u32_le(&mut raw)?).unwrap_or(0);
    let mut deps_by_stem = BTreeMap::new();
    for _ in 0..dcount {
        let stem = read_lp_str(&mut raw)?;
        let rcount = usize::try_from(read_u32_le(&mut raw)?).unwrap_or(0);
        let mut refs = Vec::with_capacity(rcount.min(128));
        for _ in 0..rcount {
            refs.push(read_lp_str(&mut raw)?);
        }
        deps_by_stem.insert(stem, refs);
    }
    raw.is_empty().then_some(DecodedStdlibStatIndex {
        tree_digest,
        file_stats,
        deps_by_stem,
    })
}

/// Collects current `(rel_filename, FileStatMetadata)` entries across `STDLIB_BUILD_ORDER`.
///
/// # Arguments
/// * `stdlib_dir` - `stdlib/` source directory.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Ordered `(rel_filename, FileStatMetadata)` vector for all present `stdlib/*.{mli,ml}` files.
fn stat_stdlib_tree(stdlib_dir: &Path, fs: &dyn FsPort) -> Vec<(String, FileStatMetadata)> {
    let mut stats = Vec::with_capacity(STDLIB_BUILD_ORDER.len().saturating_mul(2));
    for &stem in &STDLIB_BUILD_ORDER {
        for ext in ["mli", "ml"] {
            let rel = format!("{stem}.{ext}");
            if let Ok(meta) = fs.file_stat(&stdlib_dir.join(&rel)) {
                stats.push((rel, meta));
            }
        }
    }
    stats
}

/// Scans `source` tokens for `Stdlib.<Upper>` qualified companion references, inserting `"Stdlib.<M>"` into `refs`.
///
/// # Arguments
/// * `path` - `.ml` or `.mli` file path.
/// * `source` - UTF-8 OCaml source text.
/// * `refs` - Mutable external module reference set.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on lexical errors.
fn append_qualified_stdlib_token_refs(
    path: &Path,
    source: &str,
    refs: &mut BTreeSet<String>,
) -> OlangResult<()> {
    let (tokens, _) = tokenize(path, source)?;
    for (idx, cur) in tokens.iter().enumerate() {
        if let TokenKind::Upper(u0) = &cur.kind
            && u0.as_str() == "Stdlib"
            && matches!(
                tokens.get(idx.saturating_add(1)).map(|t| &t.kind),
                Some(TokenKind::Dot)
            )
            && let Some(TokenKind::Upper(u1)) = tokens.get(idx.saturating_add(2)).map(|t| &t.kind)
        {
            refs.insert(format!("Stdlib.{}", u1.as_str()));
        }
    }
    Ok(())
}

/// Extracts free uppercase module references plus `Stdlib.<Module>` qualified companion references
/// from an OCaml `.ml` implementation unit.
///
/// # Arguments
/// * `path` - `.ml` file path.
/// * `source` - UTF-8 OCaml implementation text.
///
/// # Returns
/// Sorted set of referenced module names (`"Hashtbl"`, `"Stdlib.Hashtbl"`, etc.).
///
/// # Errors
/// Returns [`olang_error::OlangError`] on lexical or syntax errors.
pub fn extract_unit_stdlib_refs_ml(path: &Path, source: &str) -> OlangResult<BTreeSet<String>> {
    extract_unit_stdlib_refs_ml_with_mode(path, source, AliasDepsMode::TrackAliasDeps)
}

/// Extracts `.ml` free uppercase and `Stdlib.<Module>` references honoring `alias_mode` (`-no-alias-deps`).
///
/// # Arguments
/// * `path` - `.ml` file path.
/// * `source` - UTF-8 OCaml implementation text.
/// * `alias_mode` - [`AliasDepsMode`].
///
/// # Returns
/// Sorted set of referenced module names.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on lexical or syntax errors.
pub fn extract_unit_stdlib_refs_ml_with_mode(
    path: &Path,
    source: &str,
    alias_mode: AliasDepsMode,
) -> OlangResult<BTreeSet<String>> {
    let mut refs = extract_free_module_refs_ml_with_mode(path, source, alias_mode)?;
    append_qualified_stdlib_token_refs(path, source, &mut refs)?;
    Ok(refs)
}

/// Extracts free uppercase module references plus `Stdlib.<Module>` qualified companion references
/// from an OCaml `.mli` interface unit.
///
/// # Arguments
/// * `path` - `.mli` file path.
/// * `source` - UTF-8 OCaml interface text.
///
/// # Returns
/// Sorted set of referenced module names (`"Hashtbl"`, `"Stdlib.Hashtbl"`, etc.).
///
/// # Errors
/// Returns [`olang_error::OlangError`] on lexical or syntax errors.
pub fn extract_unit_stdlib_refs_mli(path: &Path, source: &str) -> OlangResult<BTreeSet<String>> {
    extract_unit_stdlib_refs_mli_with_mode(path, source, AliasDepsMode::TrackAliasDeps)
}

/// Extracts `.mli` free uppercase and `Stdlib.<Module>` references honoring `alias_mode` (`-no-alias-deps`).
///
/// # Arguments
/// * `path` - `.mli` file path.
/// * `source` - UTF-8 OCaml interface text.
/// * `alias_mode` - [`AliasDepsMode`].
///
/// # Returns
/// Sorted set of referenced module names.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on lexical or syntax errors.
pub fn extract_unit_stdlib_refs_mli_with_mode(
    path: &Path,
    source: &str,
    alias_mode: AliasDepsMode,
) -> OlangResult<BTreeSet<String>> {
    let mut refs = extract_free_module_refs_mli_with_mode(path, source, alias_mode)?;
    append_qualified_stdlib_token_refs(path, source, &mut refs)?;
    Ok(refs)
}

/// Blanks out top-level zero-side-effect companion module aliases (`module M = M` and `module M : S = M`)
/// inside `stdlib.ml` so only runtime-initializer dependencies remain.
///
/// # Arguments
/// * `ml_path` - Path to `stdlib.ml`.
/// * `ml_src` - UTF-8 contents of `stdlib.ml`.
///
/// # Returns
/// Space-masked UTF-8 source preserving all value/initializer items and line offsets.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on syntax or UTF-8 validation failure.
fn mask_stdlib_companion_aliases(ml_path: &Path, ml_src: &str) -> OlangResult<String> {
    let unit = parse_implementation(ml_path, ml_src)?;
    let mut alias_spans = Vec::new();
    for &item_id in &unit.items {
        let node = unit.arena.get(item_id)?;
        if let StructItem::Module(mb) = &node.kind {
            let mut expr_id = mb.expr;
            while let ModExpr::Constraint { expr, .. } = &unit.arena.get(expr_id)?.kind {
                expr_id = *expr;
            }
            if let Some(bound_name) = &mb.name
                && let ModExpr::Path(ModPath::Ident(target)) = &unit.arena.get(expr_id)?.kind
                && bound_name.as_str() == target.as_str()
            {
                alias_spans.push((node.span.start().get(), node.span.end().get()));
            }
        }
    }
    let mut masked = String::with_capacity(ml_src.len());
    for (byte_idx, ch) in ml_src.char_indices() {
        if alias_spans
            .iter()
            .any(|&(start, end)| byte_idx >= start && byte_idx < end)
        {
            masked.push(' ');
        } else {
            masked.push(ch);
        }
    }
    Ok(masked)
}

/// Extracts runtime link dependencies for a single `stdlib` unit stem, pruning pure `module M = M`
/// namespace aliases from `stdlib.ml`.
///
/// # Arguments
/// * `stem` - Lowercase `stdlib` stem (`"stdlib"`, `"hashtbl"`, etc.).
/// * `ml_path` - Path to `<stem>.ml`.
/// * `ml_src` - UTF-8 source text of `<stem>.ml`.
///
/// # Returns
/// Sorted set of runtime dependency module names.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on lexical or syntax errors.
fn extract_stdlib_stem_runtime_deps_ml(
    stem: &str,
    ml_path: &Path,
    ml_src: &str,
) -> OlangResult<BTreeSet<String>> {
    if stem == "stdlib" {
        let masked_src = mask_stdlib_companion_aliases(ml_path, ml_src)?;
        extract_unit_stdlib_refs_ml(ml_path, &masked_src)
    } else {
        extract_unit_stdlib_refs_ml(ml_path, ml_src)
    }
}

/// Resolves `(stdlib_tree_digest, deps_by_stem, StatCacheOutcome)` via `stdlib-stat-index.bin`
/// metadata validation, avoiding all `stdlib/*.{mli,ml}` reads on [`StatCacheOutcome::WarmHit`].
///
/// # Arguments
/// * `stdlib_dir` - `stdlib/` source directory.
/// * `cache_root_dir` - Persistent `olang-stdlib-cache` directory.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Triple `(tree_digest, deps_by_stem, outcome)`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if reading or scanning a present `stdlib/*.ml` file fails during rebuild.
pub fn resolve_stdlib_stat_index_with_outcome(
    stdlib_dir: &Path,
    cache_root_dir: &Path,
    fs: &dyn FsPort,
) -> OlangResult<(u64, BTreeMap<String, Vec<String>>, StatCacheOutcome)> {
    let current_stats = stat_stdlib_tree(stdlib_dir, fs);
    let manifest_path = cache_root_dir.join(STDLIB_STAT_INDEX_FILENAME);
    if let Ok(raw) = fs.read_bytes(&manifest_path)
        && let Some(decoded) = decode_stdlib_stat_index(&raw)
        && decoded.file_stats.len() == current_stats.len()
        && decoded.file_stats == current_stats
    {
        return Ok((
            decoded.tree_digest,
            decoded.deps_by_stem,
            StatCacheOutcome::WarmHit,
        ));
    }

    let tree_digest = compute_stdlib_tree_digest(stdlib_dir, fs);
    let mut deps_by_stem = BTreeMap::new();
    for &stem in &STDLIB_BUILD_ORDER {
        let ml_path = stdlib_dir.join(format!("{stem}.ml"));
        if fs.exists(&ml_path) {
            let ml_src = fs.read_to_string(&ml_path)?;
            let refs = extract_stdlib_stem_runtime_deps_ml(stem, &ml_path, &ml_src)?;
            deps_by_stem.insert(stem.to_owned(), refs.into_iter().collect());
        }
    }
    let _ = fs.create_dir_all(cache_root_dir);
    let encoded = encode_stdlib_stat_index(tree_digest, &current_stats, &deps_by_stem);
    let _ = fs.write_bytes(&manifest_path, &encoded);
    Ok((tree_digest, deps_by_stem, StatCacheOutcome::ColdRebuild))
}

/// Resolves `(stdlib_tree_digest, deps_by_stem)` via `stdlib-stat-index.bin` metadata validation.
///
/// Falls back to full FNV-1a content hashing and AST dependency scanning on cold or invalidated runs.
///
/// # Arguments
/// * `stdlib_dir` - `stdlib/` source directory.
/// * `cache_root_dir` - Persistent `olang-stdlib-cache` directory.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Pair `(tree_digest, deps_by_stem)`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if reading or scanning a present `stdlib/*.ml` file fails during rebuild.
pub fn resolve_stdlib_stat_index(
    stdlib_dir: &Path,
    cache_root_dir: &Path,
    fs: &dyn FsPort,
) -> OlangResult<(u64, BTreeMap<String, Vec<String>>)> {
    let (digest, deps, _outcome) =
        resolve_stdlib_stat_index_with_outcome(stdlib_dir, cache_root_dir, fs)?;
    Ok((digest, deps))
}

/// Normalizes an external module reference (`"Hashtbl"`, `"Stdlib.Hashtbl"`, or `"Stdlib.Hashtbl.Make"`)
/// to its top-level `stdlib` companion unit name (`"Hashtbl"`).
///
/// # Arguments
/// * `raw_ref` - Unqualified or `Stdlib.`-prefixed module path string.
///
/// # Returns
/// Canonical unit identifier candidate.
fn normalize_stdlib_unit_ref(raw_ref: &str) -> &str {
    let stripped = raw_ref.strip_prefix("Stdlib.").unwrap_or(raw_ref);
    match stripped.split_once('.') {
        Some((head, _)) => head,
        None => stripped,
    }
}

/// Resolves the minimal transitive closure of `stdlib` unit stems required by `seed_refs` and `companions`.
///
/// # Arguments
/// * `seed_refs` - External module names (`"Hashtbl"`, `"Stdlib.Hashtbl"`, etc.) referenced by user units.
/// * `companions` - Explicitly linked [`CompanionLibrary`] archives.
/// * `deps_by_stem` - Pre-indexed `stem -> runtime_module_refs` map from [`resolve_stdlib_stat_index`].
///
/// # Returns
/// Ordered vector of `stdlib/` stems following [`STDLIB_BUILD_ORDER`].
#[must_use]
pub fn compute_required_stdlib_stems(
    seed_refs: &BTreeSet<String>,
    companions: &[CompanionLibrary],
    deps_by_stem: &BTreeMap<String, Vec<String>>,
) -> Vec<String> {
    let mut cap_to_stem: BTreeMap<String, String> = BTreeMap::new();
    for &stem in &STDLIB_BUILD_ORDER {
        if deps_by_stem.contains_key(stem) {
            let fake_path = PathBuf::from(format!("{stem}.ml"));
            cap_to_stem.insert(
                unit_name_from_path(&fake_path).unwrap_or_default(),
                stem.to_owned(),
            );
        }
    }

    let mut needed_stems: BTreeSet<String> = BTreeSet::new();
    let mut worklist: Vec<String> = Vec::new();
    if deps_by_stem.contains_key("stdlib") {
        needed_stems.insert(String::from("stdlib"));
        worklist.push(String::from("stdlib"));
    }
    for comp in companions {
        for &st in comp.unit_stems() {
            if cap_to_stem.values().any(|v| v == st) && needed_stems.insert(st.to_owned()) {
                worklist.push(st.to_owned());
            }
        }
    }
    for r in seed_refs {
        let unit_key = normalize_stdlib_unit_ref(r);
        if let Some(stem) = cap_to_stem.get(unit_key)
            && needed_stems.insert(stem.clone())
        {
            worklist.push(stem.clone());
        }
    }

    while let Some(stem) = worklist.pop() {
        for dep_cap in deps_by_stem.get(&stem).into_iter().flatten() {
            let unit_key = normalize_stdlib_unit_ref(dep_cap);
            if let Some(dep_stem) = cap_to_stem.get(unit_key)
                && needed_stems.insert(dep_stem.clone())
            {
                worklist.push(dep_stem.clone());
            }
        }
    }

    let mut ordered = Vec::new();
    for &stem in &STDLIB_BUILD_ORDER {
        if needed_stems.contains(stem) {
            ordered.push(stem.to_owned());
        }
    }
    ordered
}

/// Computes a 64-bit FNV-1a content fingerprint across all present `stdlib/*.{mli,ml}` sources,
/// salted with [`STDLIB_STAT_INDEX_VERSION`].
///
/// # Arguments
/// * `stdlib_dir` - `stdlib/` source directory.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Deterministic 64-bit FNV-1a hash invalidating cached `.ocmi`/`.ocmx`/`.o` artifacts on any `stdlib` or compiler edit.
fn compute_stdlib_tree_digest(stdlib_dir: &Path, fs: &dyn FsPort) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325 ^ u64::from(STDLIB_STAT_INDEX_VERSION);
    hash = hash.wrapping_mul(0x0100_0000_01b3);
    for &stem in &STDLIB_BUILD_ORDER {
        for ext in ["mli", "ml"] {
            if let Ok(bytes) = fs.read_bytes(&stdlib_dir.join(format!("{stem}.{ext}"))) {
                for &b in &bytes {
                    hash ^= u64::from(b);
                    hash = hash.wrapping_mul(0x0100_0000_01b3);
                }
            }
        }
    }
    hash
}

/// Ensures `cmi_dir/<unit_lower>.ocmi` exists for `stem` whenever `<stem>.mli` is present.
///
/// # Arguments
/// * `stem` - Lowercase `stdlib` unit stem.
/// * `stdlib_src_dir` - `stdlib/` source directory.
/// * `cmi_dir` - Shared profile `cmi/` directory.
/// * `fs` - [`FsPort`] implementation.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if reading or typechecking `<stem>.mli` fails.
fn ensure_stdlib_stem_cmi(
    stem: &str,
    stdlib_src_dir: &Path,
    cmi_dir: &Path,
    fs: &dyn FsPort,
) -> OlangResult<()> {
    let mli_path = stdlib_src_dir.join(format!("{stem}.mli"));
    let ml_path = stdlib_src_dir.join(format!("{stem}.ml"));
    let cap_name = unit_name_from_path(&ml_path)?;
    let unit_lower = cap_name.to_ascii_lowercase();
    let pool_cmi = cmi_dir.join(format!("{unit_lower}.ocmi"));
    let stdlib_alias_mode = if stem == "stdlib" {
        SemaAliasDepsMode::NoAliasDeps
    } else {
        SemaAliasDepsMode::TrackAliasDeps
    };
    if fs.exists(&mli_path) && !fs.exists(&pool_cmi) {
        let mli_src = fs.read_to_string(&mli_path)?;
        let cfg = SemaConfig {
            include_dirs: vec![cmi_dir.to_path_buf()],
            emit_ocmi_output: Some(pool_cmi),
            alias_deps: stdlib_alias_mode,
            ..SemaConfig::default()
        };
        let typed_mli = check_interface(&mli_path, &mli_src, &cfg, Some(fs))?;
        let _ = emit_verified_cmi(&typed_mli, &mli_path, &cfg, Some(fs))?;
    }
    Ok(())
}

/// Compiles (when absent in `obj_dir` or `cmi_dir`) `<stem>.ml` into `obj_dir/<stem>.o` and `cmi_dir/<unit>.ocmx`.
///
/// # Arguments
/// * `stem` - Lowercase `stdlib` unit stem.
/// * `dirs` - `(stdlib_src_dir, cmi_dir, obj_dir)` paths.
/// * `profile` - [`StdlibCacheProfile`] governing optimization, LTO bitcode emission, and CPU tuning.
/// * `triple` - Target [`TargetTriple`].
/// * `ocmx_cache` - Shared [`OcmxArtifactCache`].
/// * `ports` - `(fs, mlir_session, llvm_target)` ports.
///
/// # Returns
/// Target `.o`/`.obj` path for `stem`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on implementation compilation or filesystem failure.
fn compile_stdlib_stem_ml_if_needed(
    stem: &str,
    dirs: (&Path, &Path, &Path),
    profile: &StdlibCacheProfile<'_>,
    triple: &TargetTriple,
    ocmx_cache: &OcmxArtifactCache,
    ports: (&dyn FsPort, &PersistentMlirSession, &dyn LlvmTargetPort),
) -> OlangResult<PathBuf> {
    let (stdlib_src_dir, cmi_dir, obj_dir) = dirs;
    let (fs, mlir_session, llvm_target) = ports;
    let ml_path = stdlib_src_dir.join(format!("{stem}.ml"));
    let cap_name = unit_name_from_path(&ml_path)?;
    let unit_lower = cap_name.to_ascii_lowercase();
    let pool_cmi = cmi_dir.join(format!("{unit_lower}.ocmi"));
    let pool_ocmx = cmi_dir.join(format!("{unit_lower}.ocmx"));
    let naming = ArtifactNamingConvention::for_object_format(triple.object_format());
    let obj_path = obj_dir.join(format!("{stem}.{}", naming.object_extension()));
    if fs.exists(&obj_path) && fs.exists(&pool_ocmx) {
        return Ok(obj_path);
    }
    let stdlib_alias_mode = if stem == "stdlib" {
        SemaAliasDepsMode::NoAliasDeps
    } else {
        SemaAliasDepsMode::TrackAliasDeps
    };
    let ml_src = fs.read_to_string(&ml_path)?;
    let cfg = SemaConfig {
        include_dirs: vec![cmi_dir.to_path_buf()],
        emit_ocmi_output: (!fs.exists(&pool_cmi)).then_some(pool_cmi),
        alias_deps: stdlib_alias_mode,
        ..SemaConfig::default()
    };
    let unit_cfg = UnitCodegenConfig {
        opt_level: profile.opt_level,
        debug_info: profile.debug_info,
        lto_mode: profile.lto_mode,
        cpu_policy: profile.cpu_policy.clone(),
        pgo_mode: PgoMode::Disabled,
        role: UnitLinkRole::LibraryOrIntermediate,
        opaque_mode: OpaqueMode::StandardCrossModule,
        for_pack_prefix: None,
    };
    let compiled = compile_ml_unit_with_config_and_cache(
        &ml_path,
        &ml_src,
        &cfg,
        &unit_cfg,
        triple,
        Some(ocmx_cache),
        (fs, mlir_session, llvm_target),
    )?;
    compiled.ocmx_summary.write_to_fs(fs, &pool_ocmx)?;
    ocmx_cache.insert_cached(pool_ocmx, Arc::new(compiled.ocmx_summary.clone()));
    fs.write_bytes(&obj_path, &compiled.object_bytes)?;
    Ok(obj_path)
}

/// Compiles a single parallel Kahn wave of `stdlib` `.ml` stems across `std::thread::scope` workers.
///
/// Uses the caller's `mlir_session` directly for 1-unit waves (zero thread spawn overhead) and
/// spawns scoped worker threads (each owning a thread-local [`PersistentMlirSession`]) for multi-unit waves.
///
/// # Arguments
/// * `wave` - Independent `stdlib` stems whose `.ocmx` dependencies are already written.
/// * `dirs` - `(stdlib_src_dir, cmi_dir, obj_dir)` paths.
/// * `profile` - [`StdlibCacheProfile`].
/// * `triple` - Target [`TargetTriple`].
/// * `ocmx_cache` - Shared [`OcmxArtifactCache`].
/// * `ports` - `(fs, mlir_session, llvm_target)` ports.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if any stem in `wave` fails compilation.
fn compile_stdlib_wave_parallel(
    wave: &[String],
    dirs: (&Path, &Path, &Path),
    profile: &StdlibCacheProfile<'_>,
    triple: &TargetTriple,
    ocmx_cache: &Arc<OcmxArtifactCache>,
    ports: (&dyn FsPort, &PersistentMlirSession, &dyn LlvmTargetPort),
) -> OlangResult<()> {
    let (fs, mlir_session, llvm_target) = ports;
    if let [single] = wave {
        let _ = compile_stdlib_stem_ml_if_needed(
            single,
            dirs,
            profile,
            triple,
            ocmx_cache,
            (fs, mlir_session, llvm_target),
        )?;
        return Ok(());
    }
    let max_threads = std::thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get);
    let chunk_size = wave.len().div_ceil(max_threads.max(1)).max(1);
    std::thread::scope(|scope| -> OlangResult<()> {
        let mut handles = Vec::new();
        for chunk in wave.chunks(chunk_size) {
            let cache_ref = Arc::clone(ocmx_cache);
            handles.push(scope.spawn(move || -> OlangResult<()> {
                let worker_session = PersistentMlirSession::new();
                for stem in chunk {
                    let _ = compile_stdlib_stem_ml_if_needed(
                        stem,
                        dirs,
                        profile,
                        triple,
                        &cache_ref,
                        (fs, &worker_session, llvm_target),
                    )?;
                }
                Ok(())
            }));
        }
        for handle in handles {
            handle.join().unwrap_or(Ok(()))?;
        }
        Ok(())
    })
}

/// Builds and caches `.ocmi` interfaces, `.o`/`.obj` objects, and static `stdlib` archive (`LtoMode::Disabled`).
///
/// # Arguments
/// * `toolchain` - Resolved [`DriverToolchainPaths`].
/// * `seed_refs` - External module names referenced by user units.
/// * `companions` - Requested [`CompanionLibrary`] archives.
/// * `opt_level` - [`OptimizationLevel`].
/// * `triple` - Target [`TargetTriple`].
/// * `ports` - `(fs, runner, mlir_session, llvm_target)` ports.
///
/// # Returns
/// [`PreparedStdlib`] ready for typechecking and native linking.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on `stdlib` compilation or static archiving failure.
pub fn ensure_stdlib_artifacts(
    toolchain: &DriverToolchainPaths,
    seed_refs: &BTreeSet<String>,
    companions: &[CompanionLibrary],
    opt_level: OptimizationLevel,
    triple: &TargetTriple,
    ports: (
        &dyn FsPort,
        &dyn ProcessPort,
        &PersistentMlirSession,
        &dyn LlvmTargetPort,
    ),
) -> OlangResult<PreparedStdlib> {
    let profile = StdlibCacheProfile {
        opt_level,
        debug_info: DebugInfoMode::Disabled,
        lto_mode: LtoMode::Disabled,
        cpu_policy: &TargetCpuPolicy::GenericBaseline,
    };
    ensure_stdlib_artifacts_with_profile(toolchain, seed_refs, companions, &profile, triple, ports)
}

/// Builds and caches `stdlib` `.ocmi`/`.ocmx`/`.o`/`.obj` and `.a`/`.lib` archives for `profile`.
///
/// Keys cached archives by `(opt_level, lto_mode, cpu_policy, triple, tree_digest)`.
///
/// # Arguments
/// * `toolchain` - Resolved [`DriverToolchainPaths`].
/// * `seed_refs` - External module names referenced by user units.
/// * `companions` - Requested [`CompanionLibrary`] archives.
/// * `profile` - [`StdlibCacheProfile`] controlling optimization, LTO bitcode, and CPU tuning.
/// * `triple` - Target [`TargetTriple`].
/// * `ports` - `(fs, runner, mlir_session, llvm_target)` ports.
///
/// # Returns
/// [`PreparedStdlib`] ready for typechecking and native linking.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on `stdlib` compilation or static archiving failure.
pub fn ensure_stdlib_artifacts_with_profile(
    toolchain: &DriverToolchainPaths,
    seed_refs: &BTreeSet<String>,
    companions: &[CompanionLibrary],
    profile: &StdlibCacheProfile<'_>,
    triple: &TargetTriple,
    ports: (
        &dyn FsPort,
        &dyn ProcessPort,
        &PersistentMlirSession,
        &dyn LlvmTargetPort,
    ),
) -> OlangResult<PreparedStdlib> {
    let (fs, runner, mlir_session, llvm_target) = ports;
    let (tree_digest, deps_by_stem, _stat_outcome) = resolve_stdlib_stat_index_with_outcome(
        &toolchain.stdlib_src_dir,
        &toolchain.cache_root_dir,
        fs,
    )?;
    let profile_dir = toolchain.cache_root_dir.join(format!(
        "v13-{STDLIB_STAT_INDEX_VERSION:08x}-{}-{}-{}-{}-{}-{}-{tree_digest:016x}",
        profile.opt_level.as_cli_flag().trim_start_matches('-'),
        profile.debug_slug(),
        profile.lto_slug(),
        profile.cpu_policy.cache_key_token(),
        profile.wasm_features_slug(triple),
        triple.as_str()
    ));
    let cmi_dir = profile_dir.join("cmi");
    let obj_dir = profile_dir.join("obj");

    let required_stems = compute_required_stdlib_stems(seed_refs, companions, &deps_by_stem);
    let mut linked_units = Vec::with_capacity(required_stems.len());
    for stem in &required_stems {
        let cap_name =
            unit_name_from_path(&PathBuf::from(format!("{stem}.ml"))).unwrap_or_default();
        linked_units.push(LinkedUnitSpec::from_unit_name_for_target(&cap_name, triple));
    }

    let naming = ArtifactNamingConvention::for_object_format(triple.object_format());
    let ready_stamp = cmi_dir.join(STDLIB_READY_STAMP_FILENAME);
    let archive_path = profile_dir.join(naming.format_static_lib_filename("olang_stdlib"));
    if is_stdlib_profile_ready(&archive_path, &ready_stamp, fs) {
        return Ok(PreparedStdlib {
            cmi_dir,
            archive_path,
            linked_units,
        });
    }

    fs.create_dir_all(&cmi_dir)?;
    fs.create_dir_all(&obj_dir)?;
    let _build_lock = fs.lock_exclusive(&profile_dir.join(STDLIB_BUILD_LOCK_FILENAME))?;
    if is_stdlib_profile_ready(&archive_path, &ready_stamp, fs) {
        return Ok(PreparedStdlib {
            cmi_dir,
            archive_path,
            linked_units,
        });
    }

    let present_stems: Vec<String> = STDLIB_BUILD_ORDER
        .iter()
        .copied()
        .filter(|stem| deps_by_stem.contains_key(*stem))
        .map(str::to_owned)
        .collect();
    for stem in &present_stems {
        ensure_stdlib_stem_cmi(stem, &toolchain.stdlib_src_dir, &cmi_dir, fs)?;
    }
    let ocmx_cache = Arc::new(OcmxArtifactCache::new());
    for wave in stdlib_build_waves(&present_stems, &deps_by_stem) {
        compile_stdlib_wave_parallel(
            &wave,
            (&toolchain.stdlib_src_dir, &cmi_dir, &obj_dir),
            profile,
            triple,
            &ocmx_cache,
            (fs, mlir_session, llvm_target),
        )?;
    }

    let obj_ext = naming.object_extension();
    let obj_paths: Vec<PathBuf> = present_stems
        .iter()
        .map(|stem| obj_dir.join(format!("{stem}.{obj_ext}")))
        .collect();
    if !obj_paths.is_empty() {
        let effective_ar = if toolchain.archiver.0 == StaticArchiverFlavor::PosixAr {
            (StaticArchiverFlavor::PosixAr, toolchain.ar_bin.as_path())
        } else {
            (toolchain.archiver.0, toolchain.archiver.1.as_path())
        };
        archive_stdlib_objects(effective_ar, &archive_path, &obj_paths, fs, runner)?;
    }
    fs.write_bytes(&ready_stamp, b"ready\n")?;

    Ok(PreparedStdlib {
        cmi_dir,
        archive_path,
        linked_units,
    })
}
