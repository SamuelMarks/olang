// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Compiled OCaml 5.5 artifact inspector (`olang-objinfo`).
//!
//! Decodes, `SHA-256`-verifies, and summarizes `.ocmi`/`.cmi` (`OLANGCMI\x01`, `OLANGCMI\x02`),
//! `.ocmx`/`.cmx` (`OLANGCMX\x01`), `.ocmo`/`.ocma`/`.cma` (`OLANGBC\x01` across all units),
//! `.cmxa` (`OLANGCMXA\x01`), `.ocmt`/`.cmt`/`.cmti` (`OLANGCMT\x01`, `OLANGCMT\x02`), and
//! `.cmxs` shared native plugins (`OLANGDYN\x02` `@__olang_plugin_descriptor`).

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::Path;

use olang_codegen::{OCMX_MAGIC, OcmxSummary, PurityFlag};
use olang_error::{OlangError, OlangResult};
use olang_ports::fs::FsPort;
use olang_sema::{
    cmi::{CompiledInterface, CompiledTypedArtifact, OCMI_MAGIC, OCMI_V2_MAGIC, OCMT_V2_MAGIC},
    resolve::value_name_key,
    types::format_digest_hex,
};
use olang_syntax::{
    ast::{SigItem, TypeExpr},
    parser::parse_interface,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// 8-byte binary header magic of `olang-bc` `.ocmo` / `.ocma` / executable artifacts.
pub const OCMO_MAGIC: &[u8; 8] = b"OLANGBC\x01";

/// 10-byte binary header magic of `olang` `.cmxa` native library archive manifests.
pub const CMXA_MAGIC: &[u8; 10] = b"OLANGCMXA\x01";

/// 9-byte binary header magic of `olang` `.ocmt` v1 typed-annotation summaries.
pub const OCMT_V1_MAGIC: &[u8; 9] = b"OLANGCMT\x01";

/// 9-byte binary descriptor magic embedded in `.cmxs` shared native plugins (`@__olang_plugin_descriptor`).
pub const CMXS_PLUGIN_MAGIC: &[u8; 9] = b"OLANGDYN\x02";

/// Structured summary of one inspected compiled unit, typed tree, plugin, or archive manifest.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObjInfoSummary {
    /// Artifact format label (`"ocmi"`, `"ocmx"`, `"ocmo"`, `"ocma"`, `"ocmo-exe"`, `"cmxa"`, `"ocmt"`, `"cmxs"`).
    pub format: String,
    /// Primary unit, plugin, or archive name (`"Demo"`, `"Alpha, Beta"`, `"libmath.a"`).
    pub unit_name: String,
    /// Lowercase 64-hex-character `SHA-256` self digest.
    pub self_sha256: String,
    /// Imported or interface `(module_or_unit_name, sha256_hex)` digests.
    pub assumptions: Vec<(String, String)>,
    /// Exported `(symbol_name, arity)` descriptors (including plugin initializers).
    pub exported_functions: Vec<(String, u16)>,
    /// Inlineable symbol names (`hloml` / IR snippets or plugin closure code table digests).
    pub inlineable_symbols: Vec<String>,
    /// Count of `DEF` typed symbol entries inside `.ocmt`/`.cmt` artifacts (`0` for other formats).
    #[serde(default)]
    pub typed_symbols: usize,
    /// Count of typed expression/pattern span or `REF` entries inside `.ocmt`/`.cmt` artifacts (`0` for other formats).
    #[serde(default)]
    pub typed_spans: usize,
}

/// Inspects an artifact file on `fs` and returns its formatted human-readable `olang-objinfo` report.
///
/// For multi-unit `.ocma` / `.cma` containers, renders a report section for every contained unit.
///
/// # Arguments
/// * `path` - Path to `.ocmi`, `.ocmx`, `.ocmo`, `.ocma`, `.cmxa`, `.ocmt`/`.cmt`, or `.cmxs` file.
/// * `fs` - Hexagonal [`FsPort`].
///
/// # Returns
/// Multi-line formatted `olang-objinfo` summary text.
///
/// # Errors
/// Returns [`OlangError`] on I/O, magic header, `SHA-256` checksum, or payload decoding failure.
pub fn inspect_artifact_file(path: &Path, fs: &dyn FsPort) -> OlangResult<String> {
    let units = summarize_artifact_units_file(path, fs)?;
    let sections: Vec<String> = units
        .iter()
        .map(|u| format_objinfo_summary(path, u))
        .collect();
    Ok(sections.join("\n"))
}

/// Decodes and `SHA-256`-verifies an artifact file on `fs` into an aggregated [`ObjInfoSummary`].
///
/// # Arguments
/// * `path` - Artifact path.
/// * `fs` - Hexagonal [`FsPort`].
///
/// # Returns
/// Structured [`ObjInfoSummary`].
///
/// # Errors
/// Returns [`OlangError`] on I/O, unknown magic, `SHA-256` mismatch, or malformed payload.
pub fn summarize_artifact_file(path: &Path, fs: &dyn FsPort) -> OlangResult<ObjInfoSummary> {
    let raw = fs.read_bytes(path)?;
    summarize_artifact_bytes(path, &raw, Some(fs))
}

/// Decodes an artifact file on `fs` into per-unit [`ObjInfoSummary`] entries (expanding multi-unit `.ocma`).
///
/// # Arguments
/// * `path` - Artifact path.
/// * `fs` - Hexagonal [`FsPort`].
///
/// # Returns
/// Ordered per-unit [`ObjInfoSummary`] vector.
///
/// # Errors
/// Returns [`OlangError`] on I/O, unknown magic, `SHA-256` mismatch, or malformed payload.
pub fn summarize_artifact_units_file(
    path: &Path,
    fs: &dyn FsPort,
) -> OlangResult<Vec<ObjInfoSummary>> {
    let raw = fs.read_bytes(path)?;
    summarize_artifact_units_bytes(path, &raw, Some(fs))
}

/// Decodes raw artifact bytes into a single (aggregated for multi-unit `.ocma`) [`ObjInfoSummary`].
///
/// # Arguments
/// * `path` - Artifact path for diagnostics and relative `.cmxa` companion `.ocmx` lookup.
/// * `raw` - Raw file bytes.
/// * `fs` - Optional [`FsPort`] used to inspect companion `.ocmx` files referenced by `.cmxa`.
///
/// # Returns
/// Structured [`ObjInfoSummary`].
///
/// # Errors
/// Returns [`OlangError`] on unrecognized magic, `SHA-256` failure, or truncated payload.
pub fn summarize_artifact_bytes(
    path: &Path,
    raw: &[u8],
    fs: Option<&dyn FsPort>,
) -> OlangResult<ObjInfoSummary> {
    let mut units = summarize_artifact_units_bytes(path, raw, fs)?;
    if units.len() > 1 {
        return Ok(aggregate_multi_unit_summaries(&units));
    }
    Ok(units.pop().unwrap_or_default())
}

/// Decodes raw artifact bytes into per-unit [`ObjInfoSummary`] records (`1..N` units for `.ocma`).
///
/// # Arguments
/// * `path` - Artifact path for diagnostics and relative `.cmxa` companion `.ocmx` lookup.
/// * `raw` - Raw file bytes.
/// * `fs` - Optional [`FsPort`] used to inspect companion `.ocmx` files referenced by `.cmxa`.
///
/// # Returns
/// Non-empty vector of decoded [`ObjInfoSummary`] records.
///
/// # Errors
/// Returns [`OlangError`] on unrecognized magic, `SHA-256` failure, or malformed payload.
pub fn summarize_artifact_units_bytes(
    path: &Path,
    raw: &[u8],
    fs: Option<&dyn FsPort>,
) -> OlangResult<Vec<ObjInfoSummary>> {
    let stripped = strip_shebang(raw);
    if stripped.starts_with(OCMI_MAGIC) || stripped.starts_with(OCMI_V2_MAGIC) {
        return summarize_ocmi(path, stripped).map(|s| vec![s]);
    }
    if stripped.starts_with(OCMX_MAGIC) {
        return summarize_ocmx(path, stripped).map(|s| vec![s]);
    }
    if stripped.starts_with(OCMT_V2_MAGIC) {
        return summarize_ocmt_v2(path, stripped).map(|s| vec![s]);
    }
    if stripped.starts_with(OCMT_V1_MAGIC) {
        return summarize_ocmt_v1(path, stripped).map(|s| vec![s]);
    }
    if stripped.starts_with(OCMO_MAGIC) {
        return summarize_ocmo_units(path, stripped);
    }
    if stripped.starts_with(CMXA_MAGIC) {
        return summarize_cmxa(path, stripped, fs).map(|s| vec![s]);
    }
    if let Some(desc_offset) = find_plugin_descriptor_offset(stripped) {
        return summarize_cmxs(path, stripped, desc_offset).map(|s| vec![s]);
    }
    Err(obj_err(
        path,
        "unrecognized artifact magic (expected .ocmi, .ocmx, .ocmo/.ocma, .cmxa, .ocmt, or .cmxs)",
    ))
}

/// Aggregates a multi-unit `.ocma` / executable slice of [`ObjInfoSummary`] items into one record.
///
/// # Arguments
/// * `units` - Non-empty slice with `units.len() >= 2`.
///
/// # Returns
/// Aggregated [`ObjInfoSummary`] combining all unit names, deduplicated assumptions, and `<Unit>.<fn>` exports.
fn aggregate_multi_unit_summaries(units: &[ObjInfoSummary]) -> ObjInfoSummary {
    let first = units.first().cloned().unwrap_or_default();
    let unit_names: Vec<&str> = units.iter().map(|u| u.unit_name.as_str()).collect();
    let mut seen_assumps = BTreeSet::new();
    let mut assumptions = Vec::new();
    let mut exported_functions = Vec::new();
    for u in units {
        for pair in &u.assumptions {
            if seen_assumps.insert(pair.clone()) {
                assumptions.push(pair.clone());
            }
        }
        for (fname, arity) in &u.exported_functions {
            exported_functions.push((format!("{}.{fname}", u.unit_name), *arity));
        }
    }
    ObjInfoSummary {
        format: first.format,
        unit_name: unit_names.join(", "),
        self_sha256: first.self_sha256,
        assumptions,
        exported_functions,
        inlineable_symbols: Vec::new(),
        typed_symbols: 0,
        typed_spans: 0,
    }
}

/// Formats an [`ObjInfoSummary`] into canonical `olang-objinfo` human-readable output.
///
/// # Arguments
/// * `path` - Inspected artifact path.
/// * `s` - Decoded [`ObjInfoSummary`].
///
/// # Returns
/// Multi-line formatted report string.
#[must_use]
pub fn format_objinfo_summary(path: &Path, s: &ObjInfoSummary) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "File: {} ({})", path.display(), s.format);
    let _ = writeln!(out, "Unit name: {}", s.unit_name);
    let _ = writeln!(out, "Self SHA-256: {}", s.self_sha256);
    if s.format == "ocmt" {
        let _ = writeln!(out, "Typed symbols: {}", s.typed_symbols);
        let _ = writeln!(out, "Typed spans: {}", s.typed_spans);
    }
    let _ = writeln!(out, "Imported assumptions ({}):", s.assumptions.len());
    for (mname, digest) in &s.assumptions {
        let _ = writeln!(out, "  {digest}  {mname}");
    }
    let _ = writeln!(
        out,
        "Exported functions/arities ({}):",
        s.exported_functions.len()
    );
    for (fname, arity) in &s.exported_functions {
        let _ = writeln!(out, "  {fname} (arity {arity})");
    }
    let _ = writeln!(out, "Inlineable symbols ({}):", s.inlineable_symbols.len());
    for sym in &s.inlineable_symbols {
        let _ = writeln!(out, "  {sym}");
    }
    out
}

/// Strips an optional leading `#!...` interpreter line.
///
/// # Arguments
/// * `bytes` - Raw file bytes.
///
/// # Returns
/// Byte slice after `#!...\n` if present, else `bytes`.
fn strip_shebang(bytes: &[u8]) -> &[u8] {
    if bytes.starts_with(b"#!")
        && let Some(nl) = bytes.iter().position(|&b| b == b'\n')
    {
        return bytes.get(nl.saturating_add(1)..).unwrap_or(&[]);
    }
    bytes
}

/// Summarizes a `.ocmi` / `.cmi` [`CompiledInterface`].
///
/// # Arguments
/// * `path` - `.ocmi` path.
/// * `bytes` - Raw `.ocmi` bytes.
///
/// # Returns
/// [`ObjInfoSummary`].
///
/// # Errors
/// Returns [`OlangError`] on corrupt `.ocmi`.
fn summarize_ocmi(path: &Path, bytes: &[u8]) -> OlangResult<ObjInfoSummary> {
    let (cmi, raw_assumps) = CompiledInterface::decode_bytes_with_assumptions(path, bytes)?;
    let self_sha256 = format_digest_hex(&cmi.interface_digest());
    let assumptions = raw_assumps
        .into_iter()
        .map(|(m, d)| (m, format_digest_hex(&d)))
        .collect();
    let exported_functions = extract_sig_value_arities(path, &cmi.canonical_signature);
    Ok(ObjInfoSummary {
        format: String::from("ocmi"),
        unit_name: cmi.module_name,
        self_sha256,
        assumptions,
        exported_functions,
        inlineable_symbols: Vec::new(),
        typed_symbols: 0,
        typed_spans: 0,
    })
}

/// Parses canonical `.mli` signature text to extract `(val_name, arrow_arity)` exports.
///
/// # Arguments
/// * `path` - Path for parser context.
/// * `sig_text` - Canonical OCaml signature text.
///
/// # Returns
/// Ordered `(symbol_name, arity)` vector.
fn extract_sig_value_arities(path: &Path, sig_text: &str) -> Vec<(String, u16)> {
    let mut out = Vec::new();
    let _ = parse_interface(path, sig_text).map(|iface| {
        for &id in &iface.items {
            let _ = iface.arena.get(id).map(|node| match &node.kind {
                SigItem::Value { name, ty } => {
                    let arity = count_surface_arrow_arity(&iface.arena, *ty);
                    out.push((value_name_key(name), arity));
                }
                SigItem::External(_)
                | SigItem::Type { .. }
                | SigItem::TypeExt(_)
                | SigItem::Exception(_)
                | SigItem::Module { .. }
                | SigItem::RecModule(_)
                | SigItem::ModuleType { .. }
                | SigItem::Open { .. }
                | SigItem::Include(_)
                | SigItem::Class(_)
                | SigItem::ClassType(_)
                | SigItem::FloatingAttr(_)
                | SigItem::Extension { .. } => {}
            });
        }
    });
    out
}

/// Counts top-level `->` arrows in a surface [`olang_types::compiler::TypeExprId`].
///
/// # Arguments
/// * `arena` - Surface [`olang_syntax::ast::AstArena`].
/// * `ty_id` - Type expression handle.
///
/// # Returns
/// Arrow parameter count (`0` for non-functions).
fn count_surface_arrow_arity(
    arena: &olang_syntax::ast::AstArena,
    mut ty_id: olang_types::compiler::TypeExprId,
) -> u16 {
    let mut arity: u16 = 0;
    loop {
        match arena.get(ty_id).ok().map(|n| &n.kind) {
            Some(TypeExpr::Arrow { codomain, .. } | TypeExpr::ModArrow { body: codomain, .. }) => {
                arity = arity.saturating_add(1);
                ty_id = *codomain;
            }
            Some(TypeExpr::Poly { body, .. }) => {
                ty_id = *body;
            }
            _ => break,
        }
    }
    arity
}

/// Summarizes a `.ocmx` [`OcmxSummary`].
///
/// # Arguments
/// * `path` - `.ocmx` path.
/// * `bytes` - Raw `.ocmx` bytes.
///
/// # Returns
/// [`ObjInfoSummary`].
///
/// # Errors
/// Returns [`OlangError`] on corrupt `.ocmx`.
fn summarize_ocmx(path: &Path, bytes: &[u8]) -> OlangResult<ObjInfoSummary> {
    let summary = OcmxSummary::decode_bytes(path, bytes)?;
    let sha_arr: [u8; 32] = bytes
        .get(9..41)
        .and_then(|s| s.try_into().ok())
        .unwrap_or([0; 32]);
    let self_sha256 = format_digest_hex(&sha_arr);

    let mut exported_functions = Vec::with_capacity(summary.exported_symbols.len());
    let mut inlineable_symbols = Vec::new();
    for sym in &summary.exported_symbols {
        exported_functions.push((sym.ocaml_name.as_str().to_owned(), sym.arity.get()));
        if let Some(snip) = &sym.inline_snippet {
            let purity_tag = match sym.purity {
                PurityFlag::PureNoEffects => "pure",
                PurityFlag::MayPerformEffects => "effectful",
            };
            inlineable_symbols.push(format!(
                "{} (ops={}, {purity_tag})",
                sym.direct_entry_symbol.as_str(),
                snip.op_count()
            ));
        }
    }
    for inf in &summary.inlineable_functions {
        inlineable_symbols.push(format!(
            "{} (cost={})",
            inf.direct_entry_symbol.as_str(),
            inf.instruction_cost
        ));
    }
    Ok(ObjInfoSummary {
        format: String::from("ocmx"),
        unit_name: summary.unit_name.as_str().to_owned(),
        self_sha256,
        assumptions: Vec::new(),
        exported_functions,
        inlineable_symbols,
        typed_symbols: 0,
        typed_spans: 0,
    })
}

/// Summarizes an `OLANGCMT\x02` `.ocmt` / `.cmt` / `.cmti` v2 [`CompiledTypedArtifact`].
///
/// # Arguments
/// * `path` - `.ocmt` / `.cmt` path.
/// * `bytes` - Raw `OLANGCMT\x02` bytes.
///
/// # Returns
/// [`ObjInfoSummary`] populated with unit name, `SHA-256`, and typed symbol/span counts.
///
/// # Errors
/// Returns [`OlangError`] on `SHA-256` failure or malformed `.ocmt` v2 payload.
fn summarize_ocmt_v2(path: &Path, bytes: &[u8]) -> OlangResult<ObjInfoSummary> {
    let cmt = CompiledTypedArtifact::decode_bytes(path, bytes)?;
    let sha_arr: [u8; 32] = bytes
        .get(9..41)
        .and_then(|s| s.try_into().ok())
        .unwrap_or([0; 32]);
    let self_sha256 = format_digest_hex(&sha_arr);
    let exported_functions = extract_sig_value_arities(path, &cmt.canonical_signature);
    let typed_symbols = cmt.symbols.len();
    let typed_spans = cmt.expr_types.len().saturating_add(cmt.pat_types.len());
    Ok(ObjInfoSummary {
        format: String::from("ocmt"),
        unit_name: cmt.unit_name,
        self_sha256,
        assumptions: Vec::new(),
        exported_functions,
        inlineable_symbols: Vec::new(),
        typed_symbols,
        typed_spans,
    })
}

/// Summarizes a legacy `OLANGCMT\x01` `.ocmt` v1 summary envelope.
///
/// # Arguments
/// * `path` - `.ocmt` path.
/// * `bytes` - Raw `OLANGCMT\x01` bytes.
///
/// # Returns
/// [`ObjInfoSummary`] populated with unit name, `SHA-256`, and `DEF`/`REF` counts.
///
/// # Errors
/// Returns [`OlangError`] on truncated header, `SHA-256` mismatch, or malformed strings.
fn summarize_ocmt_v1(path: &Path, bytes: &[u8]) -> OlangResult<ObjInfoSummary> {
    let Some(sha_slice) = bytes.get(9..41) else {
        return Err(obj_err(path, "truncated OLANGCMT v1 SHA-256 header"));
    };
    let mut cursor = bytes.get(41..).unwrap_or(&[]);
    let actual: [u8; 32] = Sha256::digest(cursor).into();
    if actual.as_slice() != sha_slice {
        return Err(obj_err(
            path,
            "OLANGCMT v1 SHA-256 integrity checksum mismatch",
        ));
    }
    let unit_name = take_str(path, &mut cursor)?;
    let _source_path = take_str(path, &mut cursor)?;
    let canonical_sig = take_str(path, &mut cursor)?;
    let symbol_dump = take_str(path, &mut cursor)?;
    if !cursor.is_empty() {
        return Err(obj_err(
            path,
            "trailing unparsed bytes in OLANGCMT v1 summary",
        ));
    }
    let typed_symbols = symbol_dump.lines().filter(|l| l.starts_with("DEF")).count();
    let typed_spans = symbol_dump.lines().filter(|l| l.starts_with("REF")).count();
    let exported_functions = extract_sig_value_arities(path, &canonical_sig);
    Ok(ObjInfoSummary {
        format: String::from("ocmt"),
        unit_name,
        self_sha256: format_digest_hex(&actual),
        assumptions: Vec::new(),
        exported_functions,
        inlineable_symbols: Vec::new(),
        typed_symbols,
        typed_spans,
    })
}

/// Locates the byte offset of an embedded `OLANGDYN\x02` `@__olang_plugin_descriptor` in `bytes`.
///
/// # Arguments
/// * `bytes` - Raw `.cmxs` ELF/Mach-O/PE or raw descriptor buffer.
///
/// # Returns
/// `Some(byte_offset)` if [`CMXS_PLUGIN_MAGIC`] is present, else `None`.
fn find_plugin_descriptor_offset(bytes: &[u8]) -> Option<usize> {
    bytes
        .windows(CMXS_PLUGIN_MAGIC.len())
        .position(|w| w == CMXS_PLUGIN_MAGIC)
}

/// Summarizes a `.cmxs` shared plugin from its embedded `OLANGDYN\x02` `@__olang_plugin_descriptor`.
///
/// # Arguments
/// * `path` - `.cmxs` path.
/// * `bytes` - Full `.cmxs` binary bytes.
/// * `offset` - Byte offset where `OLANGDYN\x02` starts inside `bytes`.
///
/// # Returns
/// [`ObjInfoSummary`] with unit names, self `SHA-256`, interface/implementation digests, and initializers.
///
/// # Errors
/// Returns [`OlangError`] if the embedded `OLANGDYN\x02` descriptor is truncated or malformed.
fn summarize_cmxs(path: &Path, bytes: &[u8], offset: usize) -> OlangResult<ObjInfoSummary> {
    let tail = bytes.get(offset..).unwrap_or(&[]);
    let mut hdr_cur = tail.get(9..).unwrap_or(&[]);
    let safety = take_u8(path, &mut hdr_cur)?;
    if safety > 1 {
        return Err(obj_err(
            path,
            format!("invalid OLANGDYN ffi_safety byte {safety}"),
        ));
    }
    let flags = take_u16(path, &mut hdr_cur)?;
    if (flags & !0x001F) != 0 {
        return Err(obj_err(
            path,
            format!("unknown OLANGDYN section flags {flags:#x}"),
        ));
    }
    let total_len = usize::try_from(take_u32(path, &mut hdr_cur)?).unwrap_or(0);
    let Some(desc_slice) = tail.get(..total_len).filter(|s| s.len() >= 16) else {
        return Err(obj_err(path, "truncated OLANGDYN total_byte_len payload"));
    };
    let mut cursor = desc_slice.get(16..).unwrap_or(&[]);
    decode_cmxs_descriptor_body(path, bytes, flags, &mut cursor)
}

/// Decodes the variable-length body of an `OLANGDYN\x02` plugin descriptor from `cursor`.
///
/// # Arguments
/// * `path` - `.cmxs` path.
/// * `full_bytes` - Full `.cmxs` file bytes for `self_sha256`.
/// * `flags` - Validated section presence bitmask.
/// * `cursor` - Mutable byte slice cursor starting at descriptor offset `16`.
///
/// # Returns
/// Populated [`ObjInfoSummary`].
///
/// # Errors
/// Returns [`OlangError`] on truncated fields or trailing bytes.
fn decode_cmxs_descriptor_body(
    path: &Path,
    full_bytes: &[u8],
    flags: u16,
    cursor: &mut &[u8],
) -> OlangResult<ObjInfoSummary> {
    let iface_cnt = usize::try_from(take_u32(path, cursor)?).unwrap_or(0);
    for _ in 0..iface_cnt {
        let _ = take_str(path, cursor)?;
    }
    let exp_units = read_unit_digest_pairs(path, cursor)?;
    let imp_units = read_unit_digest_pairs(path, cursor)?;
    for section_bit in [1_u16, 2_u16, 4_u16] {
        if (flags & section_bit) != 0 {
            skip_bytes(path, cursor, 16)?;
        }
    }
    let mut inlineable_symbols = Vec::new();
    if (flags & 8) != 0 {
        let code_dig = take_exact(path, cursor, 16)?;
        let fn_cnt = usize::try_from(take_u32(path, cursor)?).unwrap_or(0);
        skip_bytes(path, cursor, fn_cnt.saturating_mul(8))?;
        inlineable_symbols.push(format!(
            "closure_code_table (impl_digest={}, entries={fn_cnt})",
            format_hex_slice(code_dig)
        ));
    }
    let root_cnt = usize::try_from(take_u32(path, cursor)?).unwrap_or(0);
    skip_bytes(path, cursor, root_cnt.saturating_mul(8))?;
    let mut exported_functions = Vec::new();
    let mut assumptions = Vec::new();
    let mut unit_names = Vec::with_capacity(exp_units.len());
    for (uname, dig) in exp_units {
        assumptions.push((format!("interface:{uname}"), dig));
        exported_functions.push((format!("{uname}__init"), 1));
        unit_names.push(uname);
    }
    assumptions.extend(imp_units);
    if (flags & 16) != 0 {
        skip_bytes(path, cursor, 8)?;
        exported_functions.push((String::from("__olang_plugin_init"), 0));
    }
    if !cursor.is_empty() {
        return Err(obj_err(path, "trailing bytes in OLANGDYN descriptor"));
    }
    let file_sha: [u8; 32] = Sha256::digest(full_bytes).into();
    let unit_label = if unit_names.is_empty() {
        path.file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("plugin")
            .to_owned()
    } else {
        unit_names.join(", ")
    };
    Ok(ObjInfoSummary {
        format: String::from("cmxs"),
        unit_name: unit_label,
        self_sha256: format_digest_hex(&file_sha),
        assumptions,
        exported_functions,
        inlineable_symbols,
        typed_symbols: 0,
        typed_spans: 0,
    })
}

/// Reads a `u32`-prefixed list of `(unit_name, sha256_hex)` pairs from `cursor`.
///
/// # Arguments
/// * `path` - Artifact path for diagnostics.
/// * `cursor` - Mutable byte slice cursor.
///
/// # Returns
/// Vector of `(unit_name, sha256_hex)` pairs.
///
/// # Errors
/// Returns [`OlangError`] on truncated string or 32-byte digest.
fn read_unit_digest_pairs(path: &Path, cursor: &mut &[u8]) -> OlangResult<Vec<(String, String)>> {
    let count = usize::try_from(take_u32(path, cursor)?).unwrap_or(0);
    let mut out = Vec::with_capacity(count.min(256));
    for _ in 0..count {
        let name = take_str(path, cursor)?;
        let dbytes = take_exact(path, cursor, 32)?;
        let arr: [u8; 32] = dbytes.try_into().unwrap_or([0; 32]);
        out.push((name, format_digest_hex(&arr)));
    }
    Ok(out)
}

/// Formats an arbitrary byte slice as lowercase hexadecimal.
///
/// # Arguments
/// * `bytes` - Raw byte slice.
///
/// # Returns
/// Lowercase hex string (`2 * bytes.len()` chars).
fn format_hex_slice(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().saturating_mul(2));
    for &b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// Summarizes all `0..unit_count` compilation units inside an `OLANGBC\x01` `.ocmo` / `.ocma` / executable.
///
/// # Arguments
/// * `path` - Artifact path.
/// * `bytes` - Raw `OLANGBC\x01` bytes (after optional shebang).
///
/// # Returns
/// Ordered per-unit [`ObjInfoSummary`] vector.
///
/// # Errors
/// Returns [`OlangError`] on `SHA-256` mismatch, unknown tags, or truncated unit payloads.
fn summarize_ocmo_units(path: &Path, bytes: &[u8]) -> OlangResult<Vec<ObjInfoSummary>> {
    let Some(sha_slice) = bytes.get(8..40) else {
        return Err(obj_err(path, "truncated OLANGBC SHA-256 header"));
    };
    let payload = bytes.get(40..).unwrap_or(&[]);
    let actual: [u8; 32] = Sha256::digest(payload).into();
    if actual.as_slice() != sha_slice {
        return Err(obj_err(path, "OLANGBC SHA-256 integrity checksum mismatch"));
    }
    let self_sha256 = format_digest_hex(&actual);
    let mut cursor = payload;
    let kind = take_u8(path, &mut cursor)?;
    let (format, unit_count) = match kind {
        1 => (String::from("ocmo"), 1_usize),
        2 => (
            String::from("ocma"),
            usize::try_from(take_u32(path, &mut cursor)?).unwrap_or(0),
        ),
        3 => (
            String::from("ocmo-exe"),
            usize::try_from(take_u32(path, &mut cursor)?).unwrap_or(0),
        ),
        _ => return Err(obj_err(path, format!("unknown OLANGBC kind tag {kind}"))),
    };

    if unit_count == 0 {
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("archive")
            .to_owned();
        return Ok(vec![ObjInfoSummary {
            format,
            unit_name: stem,
            self_sha256,
            assumptions: Vec::new(),
            exported_functions: Vec::new(),
            inlineable_symbols: Vec::new(),
            typed_symbols: 0,
            typed_spans: 0,
        }]);
    }

    let mut summaries = Vec::with_capacity(unit_count.min(256));
    for _ in 0..unit_count {
        let hdr = read_ocmo_unit_header(path, &mut cursor)?;
        skip_ocmo_unit_body(path, &mut cursor)?;
        summaries.push(ObjInfoSummary {
            format: format.clone(),
            unit_name: hdr.unit_name,
            self_sha256: self_sha256.clone(),
            assumptions: hdr.assumptions,
            exported_functions: hdr.exports,
            inlineable_symbols: Vec::new(),
            typed_symbols: 0,
            typed_spans: 0,
        });
    }
    if !cursor.is_empty() {
        return Err(obj_err(
            path,
            "trailing unparsed bytes in OLANGBC container",
        ));
    }
    Ok(summaries)
}

/// Decoded header metadata of a single `OLANGBC\x01` unit inside `.ocmo` or `.ocma`.
struct OcmoUnitHeader {
    /// Unit name (`"Demo"`).
    unit_name: String,
    /// Imported `(module_name, sha256_hex)` assumption digests.
    assumptions: Vec<(String, String)>,
    /// Exported `(symbol_name, arity)` descriptors.
    exports: Vec<(String, u16)>,
}

/// Reads an [`OcmoUnitHeader`] from the start of an encoded `OLANGBC\x01` unit.
///
/// # Arguments
/// * `path` - Artifact path for diagnostics.
/// * `cursor` - Mutable byte slice cursor.
///
/// # Returns
/// Decoded [`OcmoUnitHeader`].
///
/// # Errors
/// Returns [`OlangError`] on truncated payload.
fn read_ocmo_unit_header(path: &Path, cursor: &mut &[u8]) -> OlangResult<OcmoUnitHeader> {
    let unit_name = take_str(path, cursor)?;
    let _source_file = take_str(path, cursor)?;
    let _canonical_sig = take_str(path, cursor)?;
    let assumptions = read_unit_digest_pairs(path, cursor)?;
    let ecount = usize::try_from(take_u32(path, cursor)?).unwrap_or(0);
    let mut exports = Vec::with_capacity(ecount.min(256));
    for _ in 0..ecount {
        let sname = take_str(path, cursor)?;
        let arity = take_u16(path, cursor)?;
        exports.push((sname, arity));
    }
    Ok(OcmoUnitHeader {
        unit_name,
        assumptions,
        exports,
    })
}

/// Advances `cursor` past the constant pool and function table of one `OLANGBC\x01` unit.
///
/// # Arguments
/// * `path` - Artifact path for diagnostics.
/// * `cursor` - Mutable byte slice cursor positioned after `exports`.
///
/// # Errors
/// Returns [`OlangError`] on truncated or unknown constant, instruction, or pattern wire tags.
fn skip_ocmo_unit_body(path: &Path, cursor: &mut &[u8]) -> OlangResult<()> {
    let const_count = usize::try_from(take_u32(path, cursor)?).unwrap_or(0);
    for _ in 0..const_count {
        skip_ocmo_const(path, cursor)?;
    }
    let fn_count = usize::try_from(take_u32(path, cursor)?).unwrap_or(0);
    for _ in 0..fn_count {
        let _fn_name = take_str(path, cursor)?;
        let _arity = take_u16(path, cursor)?;
        let code_count = usize::try_from(take_u32(path, cursor)?).unwrap_or(0);
        for _ in 0..code_count {
            skip_ocmo_instr(path, cursor)?;
        }
        let line_count = usize::try_from(take_u32(path, cursor)?).unwrap_or(0);
        skip_bytes(path, cursor, line_count.saturating_mul(4))?;
        let pat_count = usize::try_from(take_u32(path, cursor)?).unwrap_or(0);
        for _ in 0..pat_count {
            skip_ocmo_pattern(path, cursor)?;
        }
        let local_count = usize::try_from(take_u32(path, cursor)?).unwrap_or(0);
        for _ in 0..local_count {
            let _slot = take_u16(path, cursor)?;
            let _lname = take_str(path, cursor)?;
        }
    }
    Ok(())
}

/// Advances `cursor` past one `BcConst` entry (tags `0..=8`).
///
/// # Arguments
/// * `path` - Artifact path for diagnostics.
/// * `cursor` - Mutable byte slice cursor.
///
/// # Errors
/// Returns [`OlangError`] on EOF or unknown constant tag.
fn skip_ocmo_const(path: &Path, cursor: &mut &[u8]) -> OlangResult<()> {
    match take_u8(path, cursor)? {
        0 => Ok(()),
        1 | 4 => skip_bytes(path, cursor, 1),
        6 => skip_bytes(path, cursor, 4),
        2 | 3 | 7 | 8 => skip_bytes(path, cursor, 8),
        5 => {
            let _ = take_str(path, cursor)?;
            Ok(())
        }
        tag => Err(obj_err(path, format!("invalid OLANGBC constant tag {tag}"))),
    }
}

/// Advances `cursor` past one `Instr` wire entry (opcodes `0..=57`).
///
/// # Arguments
/// * `path` - Artifact path for diagnostics.
/// * `cursor` - Mutable byte slice cursor.
///
/// # Errors
/// Returns [`OlangError`] on EOF or unknown opcode byte.
fn skip_ocmo_instr(path: &Path, cursor: &mut &[u8]) -> OlangResult<()> {
    match take_u8(path, cursor)? {
        1 | 2 | 10 | 23 | 24 | 26..=28 | 31..=34 | 40 | 41 | 47 | 52..=54 => Ok(()),
        13 | 14 => skip_bytes(path, cursor, 1),
        3..=5 | 9 | 15 | 18 | 19 | 22 | 25 | 35 | 46 | 55 => skip_bytes(path, cursor, 2),
        0 | 6 | 7 | 11 | 12 | 16 | 17 | 20 | 21 | 30 | 39 | 42..=45 | 48..=51 | 56 => {
            skip_bytes(path, cursor, 4)
        }
        8 | 36..=38 | 57 => skip_bytes(path, cursor, 6),
        29 => skip_bytes(path, cursor, 8),
        op => Err(obj_err(path, format!("invalid OLANGBC opcode {op}"))),
    }
}

/// Advances `cursor` past one recursive `BcPattern` entry (tags `0..=10`).
///
/// # Arguments
/// * `path` - Artifact path for diagnostics.
/// * `cursor` - Mutable byte slice cursor.
///
/// # Errors
/// Returns [`OlangError`] on EOF or unknown pattern tag.
fn skip_ocmo_pattern(path: &Path, cursor: &mut &[u8]) -> OlangResult<()> {
    match take_u8(path, cursor)? {
        0 => Ok(()),
        1 => skip_bytes(path, cursor, 2),
        2 => {
            skip_ocmo_pattern(path, cursor)?;
            skip_bytes(path, cursor, 2)
        }
        3 => skip_ocmo_const(path, cursor),
        4 => {
            skip_ocmo_const(path, cursor)?;
            skip_ocmo_const(path, cursor)
        }
        5 | 8 => {
            let n = usize::try_from(take_u32(path, cursor)?).unwrap_or(0);
            for _ in 0..n {
                skip_ocmo_pattern(path, cursor)?;
            }
            Ok(())
        }
        6 => {
            let _tag = take_str(path, cursor)?;
            if take_u8(path, cursor)? != 0 {
                skip_ocmo_pattern(path, cursor)?;
            }
            Ok(())
        }
        7 => {
            let n = usize::try_from(take_u32(path, cursor)?).unwrap_or(0);
            for _ in 0..n {
                let _fname = take_str(path, cursor)?;
                skip_ocmo_pattern(path, cursor)?;
            }
            Ok(())
        }
        9 => {
            skip_ocmo_pattern(path, cursor)?;
            skip_ocmo_pattern(path, cursor)
        }
        10 => {
            let _tag = take_str(path, cursor)?;
            let _slot = take_u16(path, cursor)?;
            if take_u8(path, cursor)? != 0 {
                skip_ocmo_pattern(path, cursor)?;
            }
            Ok(())
        }
        ptag => Err(obj_err(path, format!("invalid OLANGBC pattern tag {ptag}"))),
    }
}

/// Summarizes an `OLANGCMXA\x01` `.cmxa` native library archive manifest.
///
/// # Arguments
/// * `path` - `.cmxa` path.
/// * `bytes` - Raw `.cmxa` bytes.
/// * `fs` - Optional [`FsPort`] used to inspect sibling `.ocmx` summaries listed in the manifest.
///
/// # Returns
/// [`ObjInfoSummary`].
///
/// # Errors
/// Returns [`OlangError`] on `SHA-256` failure or malformed `.cmxa` payload.
fn summarize_cmxa(
    path: &Path,
    bytes: &[u8],
    fs: Option<&dyn FsPort>,
) -> OlangResult<ObjInfoSummary> {
    let Some(sha_slice) = bytes.get(10..42) else {
        return Err(obj_err(path, "truncated .cmxa SHA-256 header"));
    };
    let mut cursor = bytes.get(42..).unwrap_or(&[]);
    let actual: [u8; 32] = Sha256::digest(cursor).into();
    if actual.as_slice() != sha_slice {
        return Err(obj_err(path, ".cmxa SHA-256 integrity checksum mismatch"));
    }
    let self_sha256 = format_digest_hex(&actual);
    let archive_filename = take_str(path, &mut cursor)?;
    let ucount = usize::try_from(take_u32(path, &mut cursor)?).unwrap_or(0);
    let mut unit_names = Vec::with_capacity(ucount.min(256));
    let mut assumptions = Vec::new();
    let mut exported_functions = Vec::new();
    let mut inlineable_symbols = Vec::new();
    let parent_str = path.parent().and_then(Path::to_str).unwrap_or(".");
    let parent_dir = Path::new(parent_str);

    for _ in 0..ucount {
        let uname = take_str(path, &mut cursor)?;
        let _init_sym = take_str(path, &mut cursor)?;
        let ocmx_file = take_str(path, &mut cursor)?;
        let ocmx_sha = take_str(path, &mut cursor)?;
        if !ocmx_sha.is_empty() {
            assumptions.push((uname.clone(), ocmx_sha));
        }
        if let Some(fs_port) = fs
            && !ocmx_file.is_empty()
        {
            let ocmx_path = parent_dir.join(&ocmx_file);
            if fs_port.exists(&ocmx_path)
                && let Ok(sub) = summarize_artifact_file(&ocmx_path, fs_port)
            {
                for (fn_name, arity) in sub.exported_functions {
                    exported_functions.push((format!("{uname}.{fn_name}"), arity));
                }
                inlineable_symbols.extend(sub.inlineable_symbols);
            }
        }
        unit_names.push(uname);
    }

    let ccopt_count = usize::try_from(take_u32(path, &mut cursor)?).unwrap_or(0);
    for _ in 0..ccopt_count {
        let _ = take_str(path, &mut cursor)?;
    }
    let cclib_count = usize::try_from(take_u32(path, &mut cursor)?).unwrap_or(0);
    for _ in 0..cclib_count {
        let _ = take_str(path, &mut cursor)?;
    }
    if !cursor.is_empty() {
        return Err(obj_err(path, "trailing unparsed bytes in .cmxa manifest"));
    }

    let label = if unit_names.is_empty() {
        archive_filename
    } else {
        format!("{archive_filename} [{}]", unit_names.join(", "))
    };
    Ok(ObjInfoSummary {
        format: String::from("cmxa"),
        unit_name: label,
        self_sha256,
        assumptions,
        exported_functions,
        inlineable_symbols,
        typed_symbols: 0,
        typed_spans: 0,
    })
}

/// Constructs an [`OlangError::ToolGeneration`] diagnostic for `olang-objinfo`.
///
/// # Arguments
/// * `path` - Artifact path.
/// * `reason` - Error description.
///
/// # Returns
/// [`OlangError::ToolGeneration`].
fn obj_err(path: &Path, reason: impl Into<String>) -> OlangError {
    OlangError::ToolGeneration {
        tool: "olang-objinfo",
        path: path.to_path_buf(),
        line: 1,
        column: 1,
        reason: reason.into(),
    }
}

/// Consumes `len` bytes from `cursor` and returns the borrowed subslice.
///
/// # Arguments
/// * `path` - Path for diagnostics.
/// * `cursor` - Mutable slice cursor.
/// * `len` - Byte length to read.
///
/// # Returns
/// Borrowed slice of length `len`.
///
/// # Errors
/// Returns [`OlangError::ToolGeneration`] on EOF.
fn take_exact<'a>(path: &Path, cursor: &mut &'a [u8], len: usize) -> OlangResult<&'a [u8]> {
    let Some((head, rest)) = cursor.split_at_checked(len) else {
        return Err(obj_err(path, "unexpected EOF in binary artifact"));
    };
    *cursor = rest;
    Ok(head)
}

/// Advances `cursor` past `len` bytes.
///
/// # Arguments
/// * `path` - Path for diagnostics.
/// * `cursor` - Mutable slice cursor.
/// * `len` - Byte count to skip.
///
/// # Errors
/// Returns [`OlangError::ToolGeneration`] on EOF.
fn skip_bytes(path: &Path, cursor: &mut &[u8], len: usize) -> OlangResult<()> {
    let _ = take_exact(path, cursor, len)?;
    Ok(())
}

/// Reads 1 byte from `cursor`.
///
/// # Arguments
/// * `path` - Path for diagnostics.
/// * `cursor` - Mutable slice cursor.
///
/// # Returns
/// Read `u8`.
///
/// # Errors
/// Returns [`OlangError::ToolGeneration`] on EOF.
fn take_u8(path: &Path, cursor: &mut &[u8]) -> OlangResult<u8> {
    let Some((&first, rest)) = cursor.split_first() else {
        return Err(obj_err(path, "unexpected EOF reading u8"));
    };
    *cursor = rest;
    Ok(first)
}

/// Reads a little-endian `u16` from `cursor`.
///
/// # Arguments
/// * `path` - Path for diagnostics.
/// * `cursor` - Mutable slice cursor.
///
/// # Returns
/// Read `u16`.
///
/// # Errors
/// Returns [`OlangError::ToolGeneration`] on EOF.
fn take_u16(path: &Path, cursor: &mut &[u8]) -> OlangResult<u16> {
    let Some((&arr, rest)) = cursor.split_first_chunk::<2>() else {
        return Err(obj_err(path, "unexpected EOF reading u16"));
    };
    *cursor = rest;
    Ok(u16::from_le_bytes(arr))
}

/// Reads a little-endian `u32` from `cursor`.
///
/// # Arguments
/// * `path` - Path for diagnostics.
/// * `cursor` - Mutable slice cursor.
///
/// # Returns
/// Read `u32`.
///
/// # Errors
/// Returns [`OlangError::ToolGeneration`] on EOF.
fn take_u32(path: &Path, cursor: &mut &[u8]) -> OlangResult<u32> {
    let Some((&arr, rest)) = cursor.split_first_chunk::<4>() else {
        return Err(obj_err(path, "unexpected EOF reading u32"));
    };
    *cursor = rest;
    Ok(u32::from_le_bytes(arr))
}

/// Reads a `u32`-length-prefixed UTF-8 string from `cursor`.
///
/// # Arguments
/// * `path` - Path for diagnostics.
/// * `cursor` - Mutable slice cursor.
///
/// # Returns
/// Decoded `String`.
///
/// # Errors
/// Returns [`OlangError`] on EOF or invalid UTF-8.
fn take_str(path: &Path, cursor: &mut &[u8]) -> OlangResult<String> {
    let len = usize::try_from(take_u32(path, cursor)?).unwrap_or(usize::MAX);
    let bytes = take_exact(path, cursor, len)?;
    let s = std::str::from_utf8(bytes)
        .map_err(|e| OlangError::utf8_slice(path.display().to_string(), e))?;
    Ok(s.to_owned())
}
