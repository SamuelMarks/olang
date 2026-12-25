// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `.ocmt` v2 span-indexed typed-AST, lexical-scope, docstring, and symbol-occurrence codec.

use super::OCMT_V2_MAGIC;
use super::canonical_text::format_sig_body_canonical;
use super::wire_io::{BinReader, BinWriter, frame_envelope, verify_sha256_body};
use crate::resolve::Namespace;
use crate::types::ExtractedDocstring;
use crate::types::LexicalScopeSnapshot;
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_types::compiler::SymbolId;
use olang_types::span::ByteOffset;
use olang_types::span::SourceSpan;
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::path::Path;

/// Span-indexed inferred expression or pattern type entry inside a `.cmt` / `.ocmt` v2 [`CompiledTypedArtifact`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OcmtTypedSpanEntry {
    /// Inclusive 0-based start byte offset in the preprocessed source buffer.
    pub start_byte: u64,
    /// Exclusive 0-based end byte offset in the preprocessed source buffer.
    pub end_byte: u64,
    /// Canonical formatted OCaml 5.5.2 type string (`"int -> string"`, `"'a list"`).
    pub formatted_ocaml_type: String,
}

/// Cross-unit or local symbol reference site `(use_file, use_line, use_col)` inside [`OcmtSymbolOccurrence`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct OcmtRefSite {
    /// Logical source file path containing the reference site.
    pub use_file: String,
    /// 1-based logical line number of the reference site.
    pub use_line: u32,
    /// 1-based UTF-8 column number of the reference site.
    pub use_col: u32,
}

/// Cross-unit `DEF` and `REF` symbol entry inside a `.cmt` / `.ocmt` v2 [`CompiledTypedArtifact`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OcmtSymbolOccurrence {
    /// Deterministic 0-based symbol identifier within the compilation unit.
    pub symbol_id: u32,
    /// Canonical OCaml namespace tag (`"val"`, `"type"`, `"ctor"`, `"field"`, `"module"`, `"modtype"`, `"class"`, `"classtype"`, `"ivar"`).
    pub namespace: String,
    /// Source-level symbol identifier.
    pub name: String,
    /// Logical definition file path.
    pub def_file: String,
    /// 1-based logical definition line number.
    pub def_line: u32,
    /// 1-based UTF-8 definition column number.
    pub def_col: u32,
    /// Optional formatted generalized OCaml [`crate::types::TypeScheme`] string.
    pub scheme_str: Option<String>,
    /// Ordered reference sites targeting this definition.
    pub ref_sites: Vec<OcmtRefSite>,
}

/// Span-indexed lexical scope snapshot entry inside a `.cmt` / `.ocmt` v2 [`CompiledTypedArtifact`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OcmtScopeEntry {
    /// Inclusive 0-based start byte offset of the lexical scope.
    pub start_byte: u64,
    /// Exclusive 0-based end byte offset of the lexical scope.
    pub end_byte: u64,
    /// Visible value bindings `(name, formatted_ocaml_type)` in deterministic key order.
    pub values: Vec<(String, String)>,
    /// Visible module identifiers in scope.
    pub modules: Vec<String>,
}

impl OcmtScopeEntry {
    /// Converts a [`LexicalScopeSnapshot`] into an [`OcmtScopeEntry`].
    ///
    /// # Arguments
    /// * `snap` - Source [`LexicalScopeSnapshot`].
    ///
    /// # Returns
    /// Span-indexed [`OcmtScopeEntry`].
    #[must_use]
    pub fn from_snapshot(snap: &LexicalScopeSnapshot) -> Self {
        Self {
            start_byte: u64::try_from(snap.span.start().get()).unwrap_or(u64::MAX),
            end_byte: u64::try_from(snap.span.end().get()).unwrap_or(u64::MAX),
            values: snap
                .values
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
            modules: snap.modules.clone(),
        }
    }

    /// Reconstructs a [`LexicalScopeSnapshot`] from this [`OcmtScopeEntry`].
    ///
    /// # Returns
    /// Reconstructed [`LexicalScopeSnapshot`].
    #[must_use]
    pub fn to_snapshot(&self) -> LexicalScopeSnapshot {
        let s = usize::try_from(self.start_byte).unwrap_or(usize::MAX);
        let e = usize::try_from(self.end_byte).unwrap_or(usize::MAX);
        LexicalScopeSnapshot {
            span: SourceSpan::from_ordered(ByteOffset::new(s), e.saturating_sub(s)),
            values: self.values.iter().cloned().collect(),
            modules: self.modules.clone(),
        }
    }
}

/// Span-indexed extracted `(** ... *)` docstring entry inside a `.cmt` / `.ocmt` v2 [`CompiledTypedArtifact`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OcmtDocEntry {
    /// Inclusive 0-based start byte offset of the documented item.
    pub start_byte: u64,
    /// Exclusive 0-based end byte offset of the documented item.
    pub end_byte: u64,
    /// Optional attached declaration identifier (`Some("foo")`, `None` for floating text).
    pub item_name: Option<String>,
    /// Cleaned docstring text body.
    pub body: String,
}

impl OcmtDocEntry {
    /// Converts an [`ExtractedDocstring`] into an [`OcmtDocEntry`].
    ///
    /// # Arguments
    /// * `doc` - Source [`ExtractedDocstring`].
    ///
    /// # Returns
    /// Span-indexed [`OcmtDocEntry`].
    #[must_use]
    pub fn from_extracted(doc: &ExtractedDocstring) -> Self {
        Self {
            start_byte: u64::try_from(doc.span.start().get()).unwrap_or(u64::MAX),
            end_byte: u64::try_from(doc.span.end().get()).unwrap_or(u64::MAX),
            item_name: doc.item_name.clone(),
            body: doc.body.clone(),
        }
    }

    /// Reconstructs an [`ExtractedDocstring`] from this [`OcmtDocEntry`].
    ///
    /// # Returns
    /// Reconstructed [`ExtractedDocstring`].
    #[must_use]
    pub fn to_extracted(&self) -> ExtractedDocstring {
        let s = usize::try_from(self.start_byte).unwrap_or(usize::MAX);
        let e = usize::try_from(self.end_byte).unwrap_or(usize::MAX);
        ExtractedDocstring {
            span: SourceSpan::from_ordered(ByteOffset::new(s), e.saturating_sub(s)),
            item_name: self.item_name.clone(),
            body: self.body.clone(),
        }
    }
}

/// Span-indexed `.cmt` / `.ocmt` v2 binary typed-tree artifact (`OLANGCMT\x02`) powering
/// `olang-lsp` hover/definition/references/completion and `olang-doc` typed API extraction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledTypedArtifact {
    /// Capitalized OCaml compilation unit name (`"Demo"`).
    pub unit_name: String,
    /// Logical source `.ml` or `.mli` file path string.
    pub source_path: String,
    /// Canonical OCaml 5.5.2 signature text of the compilation unit.
    pub canonical_signature: String,
    /// Span-indexed inferred expression types sorted by `(start_byte, end_byte)`.
    pub expr_types: Vec<OcmtTypedSpanEntry>,
    /// Span-indexed inferred pattern types sorted by `(start_byte, end_byte)`.
    pub pat_types: Vec<OcmtTypedSpanEntry>,
    /// Cross-unit `DEF` and `REF` symbol table entries.
    pub symbols: Vec<OcmtSymbolOccurrence>,
    /// Span-indexed lexical scope snapshots for `olang-lsp` completion.
    pub scope_snapshots: Vec<OcmtScopeEntry>,
    /// Span-indexed extracted `(** ... *)` docstrings.
    pub docstrings: Vec<OcmtDocEntry>,
}

impl CompiledTypedArtifact {
    /// Builds a complete span-indexed [`CompiledTypedArtifact`] from an elaborated [`crate::TypedModule`].
    ///
    /// # Arguments
    /// * `typed` - Elaborated [`crate::TypedModule`].
    /// * `source_path` - Source `.ml` or `.mli` path.
    ///
    /// # Returns
    /// Populated [`CompiledTypedArtifact`] ready for deterministic `OLANGCMT\x02` encoding.
    #[must_use]
    pub fn from_typed_module(typed: &crate::TypedModule, source_path: &Path) -> Self {
        let src_str = source_path.to_string_lossy().into_owned();
        let canonical_signature = format_sig_body_canonical(&typed.arena, &typed.sig_body);
        let mut expr_types = Vec::new();
        let mut pat_types = Vec::new();
        if let Some(unit) = &typed.ast_unit {
            for (&expr_id, &ty_id) in &typed.expr_types {
                if let Ok(node) = unit.arena.get(expr_id) {
                    expr_types.push(OcmtTypedSpanEntry {
                        start_byte: u64::try_from(node.span.start().get()).unwrap_or(u64::MAX),
                        end_byte: u64::try_from(node.span.end().get()).unwrap_or(u64::MAX),
                        formatted_ocaml_type: typed.arena.format_type(ty_id),
                    });
                }
            }
            for (&pat_id, &ty_id) in &typed.pat_types {
                if let Ok(node) = unit.arena.get(pat_id) {
                    pat_types.push(OcmtTypedSpanEntry {
                        start_byte: u64::try_from(node.span.start().get()).unwrap_or(u64::MAX),
                        end_byte: u64::try_from(node.span.end().get()).unwrap_or(u64::MAX),
                        formatted_ocaml_type: typed.arena.format_type(ty_id),
                    });
                }
            }
        }
        expr_types.sort_by(|a, b| {
            (a.start_byte, a.end_byte, a.formatted_ocaml_type.as_str()).cmp(&(
                b.start_byte,
                b.end_byte,
                b.formatted_ocaml_type.as_str(),
            ))
        });
        pat_types.sort_by(|a, b| {
            (a.start_byte, a.end_byte, a.formatted_ocaml_type.as_str()).cmp(&(
                b.start_byte,
                b.end_byte,
                b.formatted_ocaml_type.as_str(),
            ))
        });

        let symbols = extract_symbol_occurrences(typed, &src_str);
        let scope_snapshots = typed
            .scope_snapshots
            .iter()
            .map(OcmtScopeEntry::from_snapshot)
            .collect();
        let docstrings = extract_ocmt_doc_entries(typed);

        Self {
            unit_name: typed.unit_name.clone(),
            source_path: src_str,
            canonical_signature,
            expr_types,
            pat_types,
            symbols,
            scope_snapshots,
            docstrings,
        }
    }

    /// Queries the innermost expression type entry whose byte span `[start_byte, end_byte)` encloses `byte_offset`.
    ///
    /// # Arguments
    /// * `byte_offset` - 0-based cursor byte offset.
    ///
    /// # Returns
    /// Smallest enclosing [`OcmtTypedSpanEntry`], if any.
    #[must_use]
    pub fn innermost_expr_type_at(&self, byte_offset: u64) -> Option<&OcmtTypedSpanEntry> {
        find_innermost_typed_span(&self.expr_types, byte_offset)
    }

    /// Queries the innermost pattern type entry whose byte span `[start_byte, end_byte)` encloses `byte_offset`.
    ///
    /// # Arguments
    /// * `byte_offset` - 0-based cursor byte offset.
    ///
    /// # Returns
    /// Smallest enclosing [`OcmtTypedSpanEntry`], if any.
    #[must_use]
    pub fn innermost_pat_type_at(&self, byte_offset: u64) -> Option<&OcmtTypedSpanEntry> {
        find_innermost_typed_span(&self.pat_types, byte_offset)
    }

    /// Queries the innermost lexical scope snapshot enclosing `byte_offset`.
    ///
    /// # Arguments
    /// * `byte_offset` - 0-based cursor byte offset.
    ///
    /// # Returns
    /// Smallest enclosing [`OcmtScopeEntry`], if any.
    #[must_use]
    pub fn innermost_scope_at(&self, byte_offset: u64) -> Option<&OcmtScopeEntry> {
        self.scope_snapshots
            .iter()
            .filter(|s| s.start_byte <= byte_offset && byte_offset <= s.end_byte)
            .min_by_key(|s| s.end_byte.saturating_sub(s.start_byte))
    }

    /// Encodes this [`CompiledTypedArtifact`] into deterministic `OLANGCMT\x02` binary bytes
    /// protected by a 32-byte outer SHA-256 integrity digest.
    ///
    /// # Returns
    /// Framed `OLANGCMT\x02` byte vector.
    #[must_use]
    pub fn encode_bytes(&self) -> Vec<u8> {
        let mut w = BinWriter::with_capacity(256);
        w.put_str(&self.unit_name);
        w.put_str(&self.source_path);
        w.put_str(&self.canonical_signature);
        write_typed_span_table(&mut w, &self.expr_types);
        write_typed_span_table(&mut w, &self.pat_types);

        w.put_len(self.symbols.len());
        for sym in &self.symbols {
            w.put_u32(sym.symbol_id);
            w.put_str(&sym.namespace);
            w.put_str(&sym.name);
            w.put_str(&sym.def_file);
            w.put_u32(sym.def_line);
            w.put_u32(sym.def_col);
            w.put_opt_str(sym.scheme_str.as_deref());
            w.put_len(sym.ref_sites.len());
            for rs in &sym.ref_sites {
                w.put_str(&rs.use_file);
                w.put_u32(rs.use_line);
                w.put_u32(rs.use_col);
            }
        }

        w.put_len(self.scope_snapshots.len());
        for sc in &self.scope_snapshots {
            w.put_u64(sc.start_byte);
            w.put_u64(sc.end_byte);
            w.put_len(sc.values.len());
            for (k, v) in &sc.values {
                w.put_str(k);
                w.put_str(v);
            }
            w.put_len(sc.modules.len());
            for m in &sc.modules {
                w.put_str(m);
            }
        }

        w.put_len(self.docstrings.len());
        for doc in &self.docstrings {
            w.put_u64(doc.start_byte);
            w.put_u64(doc.end_byte);
            w.put_opt_str(doc.item_name.as_deref());
            w.put_str(&doc.body);
        }

        frame_envelope(OCMT_V2_MAGIC, &w.into_bytes())
    }

    /// Decodes and SHA-256-verifies an `OLANGCMT\x02` binary buffer into a [`CompiledTypedArtifact`].
    ///
    /// # Arguments
    /// * `path` - `.cmt` / `.ocmt` artifact path for diagnostics.
    /// * `bytes` - Raw `.cmt` / `.ocmt` byte slice.
    ///
    /// # Returns
    /// Verified [`CompiledTypedArtifact`].
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on bad magic, truncation, SHA-256 mismatch, or trailing bytes.
    pub fn decode_bytes(path: &Path, bytes: &[u8]) -> OlangResult<Self> {
        let Some((magic, after_magic)) = bytes.split_at_checked(9) else {
            return Err(OlangError::CmiSerialization {
                path: path.to_path_buf(),
                reason: String::from("truncated .ocmt v2 header (< 9 bytes)"),
            });
        };
        if magic != OCMT_V2_MAGIC {
            return Err(OlangError::CmiSerialization {
                path: path.to_path_buf(),
                reason: String::from("invalid .ocmt v2 magic header"),
            });
        }
        let payload = verify_sha256_body(path, after_magic, ".ocmt")?;
        let mut r = BinReader::new(path, payload);
        let unit_name = r.read_str("ocmt.unit_name")?;
        let source_path = r.read_str("ocmt.source_path")?;
        let canonical_signature = r.read_str("ocmt.canonical_signature")?;
        let expr_types = read_typed_span_table(&mut r, "ocmt.expr_types")?;
        let pat_types = read_typed_span_table(&mut r, "ocmt.pat_types")?;
        let symbols = read_ocmt_symbols(&mut r)?;
        let scope_snapshots = read_ocmt_scopes(&mut r)?;
        let docstrings = read_ocmt_docs(&mut r)?;
        r.finish(".ocmt v2 payload")?;
        Ok(Self {
            unit_name,
            source_path,
            canonical_signature,
            expr_types,
            pat_types,
            symbols,
            scope_snapshots,
            docstrings,
        })
    }
}

/// Finds the smallest-span [`OcmtTypedSpanEntry`] enclosing `byte_offset`.
///
/// # Arguments
/// * `entries` - Sorted [`OcmtTypedSpanEntry`] slice.
/// * `byte_offset` - 0-based target byte offset.
///
/// # Returns
/// Optional innermost [`OcmtTypedSpanEntry`].
pub(super) fn find_innermost_typed_span(
    entries: &[OcmtTypedSpanEntry],
    byte_offset: u64,
) -> Option<&OcmtTypedSpanEntry> {
    entries
        .iter()
        .filter(|e| {
            e.start_byte <= byte_offset
                && byte_offset < e.end_byte.max(e.start_byte.saturating_add(1))
        })
        .min_by_key(|e| e.end_byte.saturating_sub(e.start_byte))
}

/// Writes a slice of [`OcmtTypedSpanEntry`] records into `w`.
///
/// # Arguments
/// * `w` - Destination [`BinWriter`].
/// * `entries` - [`OcmtTypedSpanEntry`] slice.
pub(super) fn write_typed_span_table(w: &mut BinWriter, entries: &[OcmtTypedSpanEntry]) {
    w.put_len(entries.len());
    for entry in entries {
        w.put_u64(entry.start_byte);
        w.put_u64(entry.end_byte);
        w.put_str(&entry.formatted_ocaml_type);
    }
}

/// Reads a vector of [`OcmtTypedSpanEntry`] records from `r`.
///
/// # Arguments
/// * `r` - Source [`BinReader`].
/// * `label` - Diagnostic field label.
///
/// # Returns
/// Decoded [`OcmtTypedSpanEntry`] vector.
///
/// # Errors
/// Returns [`OlangError::CmiSerialization`] on malformed wire bytes.
pub(super) fn read_typed_span_table(
    r: &mut BinReader<'_>,
    label: &'static str,
) -> OlangResult<Vec<OcmtTypedSpanEntry>> {
    let count = r.read_count(label)?;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        out.push(OcmtTypedSpanEntry {
            start_byte: r.read_u64("span.start")?,
            end_byte: r.read_u64("span.end")?,
            formatted_ocaml_type: r.read_str("span.ty")?,
        });
    }
    Ok(out)
}

/// Reads the `symbols` table of [`CompiledTypedArtifact`] from `r`.
///
/// # Arguments
/// * `r` - Source [`BinReader`].
///
/// # Returns
/// Decoded [`OcmtSymbolOccurrence`] vector.
///
/// # Errors
/// Returns [`OlangError::CmiSerialization`] on malformed wire bytes.
pub(super) fn read_ocmt_symbols(r: &mut BinReader<'_>) -> OlangResult<Vec<OcmtSymbolOccurrence>> {
    let count = r.read_count("ocmt.symbols")?;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let symbol_id = r.read_u32("sym.id")?;
        let namespace = r.read_str("sym.ns")?;
        let name = r.read_str("sym.name")?;
        let def_file = r.read_str("sym.def_file")?;
        let def_line = r.read_u32("sym.def_line")?;
        let def_col = r.read_u32("sym.def_col")?;
        let scheme_str = r.read_opt_str("sym.scheme")?;
        let ref_n = r.read_count("sym.refs")?;
        let mut ref_sites = Vec::with_capacity(ref_n);
        for _ in 0..ref_n {
            ref_sites.push(OcmtRefSite {
                use_file: r.read_str("ref.file")?,
                use_line: r.read_u32("ref.line")?,
                use_col: r.read_u32("ref.col")?,
            });
        }
        out.push(OcmtSymbolOccurrence {
            symbol_id,
            namespace,
            name,
            def_file,
            def_line,
            def_col,
            scheme_str,
            ref_sites,
        });
    }
    Ok(out)
}

/// Reads the `scope_snapshots` table of [`CompiledTypedArtifact`] from `r`.
///
/// # Arguments
/// * `r` - Source [`BinReader`].
///
/// # Returns
/// Decoded [`OcmtScopeEntry`] vector.
///
/// # Errors
/// Returns [`OlangError::CmiSerialization`] on malformed wire bytes.
pub(super) fn read_ocmt_scopes(r: &mut BinReader<'_>) -> OlangResult<Vec<OcmtScopeEntry>> {
    let count = r.read_count("ocmt.scopes")?;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let start_byte = r.read_u64("scope.start")?;
        let end_byte = r.read_u64("scope.end")?;
        let val_n = r.read_count("scope.values")?;
        let mut values = Vec::with_capacity(val_n);
        for _ in 0..val_n {
            values.push((r.read_str("scope.vk")?, r.read_str("scope.vt")?));
        }
        let mod_n = r.read_count("scope.modules")?;
        let mut modules = Vec::with_capacity(mod_n);
        for _ in 0..mod_n {
            modules.push(r.read_str("scope.mod")?);
        }
        out.push(OcmtScopeEntry {
            start_byte,
            end_byte,
            values,
            modules,
        });
    }
    Ok(out)
}

/// Reads the `docstrings` table of [`CompiledTypedArtifact`] from `r`.
///
/// # Arguments
/// * `r` - Source [`BinReader`].
///
/// # Returns
/// Decoded [`OcmtDocEntry`] vector.
///
/// # Errors
/// Returns [`OlangError::CmiSerialization`] on malformed wire bytes.
pub(super) fn read_ocmt_docs(r: &mut BinReader<'_>) -> OlangResult<Vec<OcmtDocEntry>> {
    let count = r.read_count("ocmt.docs")?;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        out.push(OcmtDocEntry {
            start_byte: r.read_u64("doc.start")?,
            end_byte: r.read_u64("doc.end")?,
            item_name: r.read_opt_str("doc.item")?,
            body: r.read_str("doc.body")?,
        });
    }
    Ok(out)
}

/// Extracts structured [`OcmtSymbolOccurrence`] (`DEF` + `REF`) entries from `typed`.
///
/// # Arguments
/// * `typed` - Elaborated [`crate::TypedModule`].
/// * `default_file` - Logical source file path string.
///
/// # Returns
/// Ordered [`OcmtSymbolOccurrence`] vector.
pub(super) fn extract_symbol_occurrences(
    typed: &crate::TypedModule,
    default_file: &str,
) -> Vec<OcmtSymbolOccurrence> {
    let mut refs_by_def: BTreeMap<SymbolId, Vec<OcmtRefSite>> = BTreeMap::new();
    for sym_ref in typed.symbols.refs() {
        refs_by_def
            .entry(sym_ref.def_id)
            .or_default()
            .push(OcmtRefSite {
                use_file: default_file.to_owned(),
                use_line: u32::try_from(sym_ref.use_loc.line.get()).unwrap_or(u32::MAX),
                use_col: u32::try_from(sym_ref.use_loc.column.get()).unwrap_or(u32::MAX),
            });
    }

    let mut occurrences: Vec<OcmtSymbolOccurrence> = Vec::new();
    for def in typed.symbols.defs() {
        let Some(loc) = &def.loc else {
            continue;
        };
        let def_line = u32::try_from(loc.line.get()).unwrap_or(u32::MAX);
        let def_col = u32::try_from(loc.column.get()).unwrap_or(u32::MAX);
        let ns = def.namespace.as_str().to_owned();
        let scheme_str = def
            .scheme
            .as_ref()
            .map(|sch| typed.arena.format_scheme(sch));
        let known_sym_id = if def.namespace == Namespace::Value {
            typed
                .sig_body
                .values
                .get(&def.name)
                .and_then(|v| v.symbol_id)
                .map(SymbolId::raw)
        } else {
            None
        };
        let idx = occurrences.len();
        let symbol_id = known_sym_id.unwrap_or_else(|| u32::try_from(idx).unwrap_or(u32::MAX));
        let ref_sites = refs_by_def.remove(&def.id).unwrap_or_default();
        occurrences.push(OcmtSymbolOccurrence {
            symbol_id,
            namespace: ns,
            name: def.name.clone(),
            def_file: default_file.to_owned(),
            def_line,
            def_col,
            scheme_str,
            ref_sites,
        });
    }
    occurrences
}

/// Extracts deduplicated [`OcmtDocEntry`] records from `typed.docstrings` and `typed.sig_body.item_docs`.
///
/// # Arguments
/// * `typed` - Elaborated [`crate::TypedModule`].
///
/// # Returns
/// Ordered [`OcmtDocEntry`] vector.
pub(super) fn extract_ocmt_doc_entries(typed: &crate::TypedModule) -> Vec<OcmtDocEntry> {
    let mut out: Vec<OcmtDocEntry> = typed
        .docstrings
        .iter()
        .map(OcmtDocEntry::from_extracted)
        .collect();
    let mut seen_items: BTreeSet<(Option<String>, String)> = out
        .iter()
        .map(|d| (d.item_name.clone(), d.body.clone()))
        .collect();
    for ((ns, name), doc_body) in &typed.sig_body.item_docs {
        let item_opt = if name.is_empty() {
            None
        } else {
            Some(name.clone())
        };
        if !seen_items.insert((item_opt.clone(), doc_body.clone())) {
            continue;
        }
        let (sb, eb) =
            typed
                .sig_body
                .item_spans
                .get(&(*ns, name.clone()))
                .map_or((0_u64, 0_u64), |sp| {
                    (
                        u64::try_from(sp.start().get()).unwrap_or(u64::MAX),
                        u64::try_from(sp.end().get()).unwrap_or(u64::MAX),
                    )
                });
        out.push(OcmtDocEntry {
            start_byte: sb,
            end_byte: eb,
            item_name: item_opt,
            body: doc_body.clone(),
        });
    }
    out
}
