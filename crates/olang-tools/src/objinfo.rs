// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Compiled OCaml 5.5 artifact inspector (`olang-objinfo`).
//!
//! Decodes, `SHA-256`-verifies, and summarizes `.ocmi` (`OLANGCMI\x01`), `.ocmx` (`OLANGCMX\x01`),
//! `.ocmo` / `.ocma` (`OLANGBC\x01`), and `.cmxa` (`OLANGCMXA\x01`) artifacts, reporting unit names,
//! self `SHA-256` digests, imported assumption digests, exported functions/arities, and inlineable symbols.

use std::fmt::Write as _;
use std::path::Path;

use olang_codegen::{OCMX_MAGIC, OcmxSummary, PurityFlag};
use olang_error::{OlangError, OlangResult};
use olang_ports::fs::FsPort;
use olang_sema::{
    cmi::{CompiledInterface, OCMI_MAGIC},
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

/// Structured summary of one inspected compiled unit or archive manifest.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObjInfoSummary {
    /// Artifact format label (`"ocmi"`, `"ocmx"`, `"ocmo"`, `"ocma"`, `"cmxa"`).
    pub format: String,
    /// Primary unit or archive name (`"Demo"`, `"libmath.a"`).
    pub unit_name: String,
    /// Lowercase 64-hex-character `SHA-256` self digest.
    pub self_sha256: String,
    /// Imported `(module_or_unit_name, sha256_hex)` assumption digests.
    pub assumptions: Vec<(String, String)>,
    /// Exported `(symbol_name, arity)` descriptors.
    pub exported_functions: Vec<(String, u16)>,
    /// Inlineable symbol names (`hloml` or IR snippets).
    pub inlineable_symbols: Vec<String>,
}

/// Inspects an artifact file on `fs` and returns its formatted human-readable `olang-objinfo` report.
///
/// # Arguments
/// * `path` - Path to `.ocmi`, `.ocmx`, `.ocmo`, `.ocma`, or `.cmxa` file.
/// * `fs` - Hexagonal [`FsPort`].
///
/// # Returns
/// Multi-line formatted `olang-objinfo` summary text.
///
/// # Errors
/// Returns [`OlangError`] on I/O, magic header, `SHA-256` checksum, or payload decoding failure.
pub fn inspect_artifact_file(path: &Path, fs: &dyn FsPort) -> OlangResult<String> {
    let summary = summarize_artifact_file(path, fs)?;
    Ok(format_objinfo_summary(path, &summary))
}

/// Decodes and `SHA-256`-verifies an artifact file on `fs` into an [`ObjInfoSummary`].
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

/// Decodes raw artifact bytes into an [`ObjInfoSummary`].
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
    let stripped = strip_shebang(raw);
    if stripped.starts_with(OCMI_MAGIC) {
        return summarize_ocmi(path, stripped);
    }
    if stripped.starts_with(OCMX_MAGIC) {
        return summarize_ocmx(path, stripped);
    }
    if stripped.starts_with(OCMO_MAGIC) {
        return summarize_ocmo(path, stripped);
    }
    if stripped.starts_with(CMXA_MAGIC) {
        return summarize_cmxa(path, stripped, fs);
    }
    Err(OlangError::ToolGeneration {
        tool: "olang-objinfo",
        path: path.to_path_buf(),
        line: 1,
        column: 1,
        reason: String::from(
            "unrecognized artifact magic (expected .ocmi, .ocmx, .ocmo/.ocma, or .cmxa)",
        ),
    })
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

/// Summarizes a `.ocmi` [`CompiledInterface`].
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
    })
}

/// Summarizes an `OLANGBC\x01` `.ocmo` / `.ocma` / bytecode executable header.
///
/// # Arguments
/// * `path` - Artifact path.
/// * `bytes` - Raw `OLANGBC\x01` bytes (after optional shebang).
///
/// # Returns
/// [`ObjInfoSummary`].
///
/// # Errors
/// Returns [`OlangError`] on `SHA-256` mismatch or truncated unit headers.
fn summarize_ocmo(path: &Path, bytes: &[u8]) -> OlangResult<ObjInfoSummary> {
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

    // For multi-unit `.ocma` / executable containers, read the first unit's header summary
    // (or report archive stem when 0 units).
    if unit_count == 0 {
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("archive")
            .to_owned();
        return Ok(ObjInfoSummary {
            format,
            unit_name: stem,
            self_sha256,
            assumptions: Vec::new(),
            exported_functions: Vec::new(),
            inlineable_symbols: Vec::new(),
        });
    }
    let hdr = read_ocmo_unit_header(path, &mut cursor)?;
    Ok(ObjInfoSummary {
        format,
        unit_name: hdr.unit_name,
        self_sha256,
        assumptions: hdr.assumptions,
        exported_functions: hdr.exports,
        inlineable_symbols: Vec::new(),
    })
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
    let acount = usize::try_from(take_u32(path, cursor)?).unwrap_or(0);
    let mut assumptions = Vec::with_capacity(acount.min(256));
    for _ in 0..acount {
        let mname = take_str(path, cursor)?;
        let Some((dbytes, rest)) = cursor.split_at_checked(32) else {
            return Err(obj_err(path, "truncated assumption digest in OLANGBC"));
        };
        *cursor = rest;
        let arr: [u8; 32] = dbytes.try_into().unwrap_or([0; 32]);
        assumptions.push((mname, format_digest_hex(&arr)));
    }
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
    let Some((bytes, rest)) = cursor.split_at_checked(len) else {
        return Err(obj_err(path, "unexpected EOF reading string"));
    };
    let s = std::str::from_utf8(bytes)
        .map_err(|e| OlangError::utf8_slice(path.display().to_string(), e))?;
    *cursor = rest;
    Ok(s.to_owned())
}
