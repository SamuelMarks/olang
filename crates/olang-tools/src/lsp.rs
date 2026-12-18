// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Error-recovering, Dune/Merlin-aware, multi-file UTF-16 `JSON-RPC 2.0` Language Server (`olang-lsp`).
//!
//! Provides a hexagonal `Content-Length`-framed [`LspTransport`] port and [`LspServer`] supporting
//! incremental `textDocumentSync: 2` UTF-16 range edits, broken-buffer error recovery (`List.` /
//! `r.` / `obj#` trailing-member completion + multi-error syntax/type diagnostics), automatic
//! `stdlib`, `.merlin`, and `_build/default` `.cmi`/`.ocmi`/`.cmt`/`.ocmt` discovery, direct
//! in-memory `SymbolTable` / `TypeArena` / `CompiledTypedArtifact` queries, cross-file
//! `definition`, `declaration`, `typeDefinition`, `ocamllsp/switchImplIntf`, `references`,
//! `prepareRename`, `rename`, `inlayHint`, `signatureHelp`, `workspace/symbol`,
//! `semanticTokens/full`, `codeAction`, `hover`, `documentSymbol`, and `formatting`.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write as _;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use olang_error::{OlangError, OlangResult, warnings::WarningFilterSet};
use olang_ports::fs::{FileStatMetadata, FsPort, InMemoryFs};
use olang_sema::{
    SemaAliasDepsMode, SemaConfig, TypedModule, check_implementation, check_interface,
    cmi::{
        CompiledInterface, CompiledTypedArtifact, format_sig_body_canonical, module_name_from_path,
    },
    resolve::{Namespace, SymbolDef, value_name_key},
    types::{
        CtorPayload, ModuleSigBody, PrimTy, SemSig, SemTypeKind, SigId, Ty, TypeId, builtin_stamps,
    },
};
use olang_syntax::{
    ast::{AstArena, Expr, FuncParam, FunctionExpr, LetBinding, ModExpr, Pattern, StructItem},
    lexer::{TokenKind, tokenize_with_comments},
};
use olang_types::{
    compiler::{ExprId, PatId, StructItemId, SymbolId},
    span::SourceSpan,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{
    dep_tool::module_name_of_file,
    doc_gen::{DocItem, DocItemKind, extract_hover_docstrings_by_name, extract_module_docs},
    fmt_tool::format_ocaml_buffer,
};

/// Hexagonal transport port reading and writing framed `JSON-RPC 2.0` payloads.
pub trait LspTransport {
    /// Reads the next complete `JSON-RPC` payload string, returning `Ok(None)` on clean EOF.
    ///
    /// # Returns
    /// `Ok(Some(json_text))` or `Ok(None)` when the client closes the stream.
    ///
    /// # Errors
    /// Returns [`OlangError::LspProtocol`] on malformed `Content-Length` headers or truncated payloads.
    fn read_message(&mut self) -> OlangResult<Option<String>>;

    /// Frames and writes a `JSON-RPC` payload string to the client.
    ///
    /// # Arguments
    /// * `json_payload` - Serialized `JSON-RPC` message.
    ///
    /// # Errors
    /// Returns [`OlangError::LspProtocol`] if writing or flushing fails.
    fn write_message(&mut self, json_payload: &str) -> OlangResult<()>;
}

/// Standard `Content-Length: <N>\r\n\r\n<UTF-8 body>` wire transport over `BufRead` + `Write`.
#[derive(Debug)]
pub struct ContentLengthTransport<R, W> {
    /// Buffered input byte stream.
    reader: R,
    /// Output byte stream.
    writer: W,
}

impl<R: BufRead, W: Write> ContentLengthTransport<R, W> {
    /// Wraps `reader` and `writer` in a `Content-Length`-framed LSP transport.
    ///
    /// # Arguments
    /// * `reader` - Input stream implementing [`BufRead`].
    /// * `writer` - Output stream implementing [`Write`].
    ///
    /// # Returns
    /// Initialized [`ContentLengthTransport`].
    pub const fn new(reader: R, writer: W) -> Self {
        Self { reader, writer }
    }

    /// Consumes the transport and returns the underlying `(reader, writer)` pair.
    ///
    /// # Returns
    /// Inner `(R, W)` streams.
    pub fn into_parts(self) -> (R, W) {
        (self.reader, self.writer)
    }
}

/// Reads one `Content-Length`-framed payload from a dynamic [`BufRead`] stream.
///
/// # Arguments
/// * `reader` - Input byte stream.
///
/// # Returns
/// `Ok(Some(json))` on message, `Ok(None)` on clean EOF.
///
/// # Errors
/// Returns [`OlangError::LspProtocol`] on framing, I/O, or UTF-8 errors.
fn read_framed_message(reader: &mut dyn BufRead) -> OlangResult<Option<String>> {
    let mut content_len: Option<usize> = None;
    let mut saw_any_header = false;
    loop {
        let mut line = String::new();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| lsp_err("transport.read", e.to_string()))?;
        if n == 0 {
            if saw_any_header {
                return Err(lsp_err(
                    "transport.read",
                    "unexpected EOF inside LSP headers",
                ));
            }
            return Ok(None);
        }
        saw_any_header = true;
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((hname, hval)) = trimmed.split_once(':')
            && hname.trim().eq_ignore_ascii_case("Content-Length")
        {
            let parsed = hval
                .trim()
                .parse::<usize>()
                .map_err(|_| lsp_err("transport.header", "invalid Content-Length integer"))?;
            content_len = Some(parsed);
        }
    }
    let Some(len) = content_len else {
        return Err(lsp_err("transport.header", "missing Content-Length header"));
    };
    let mut buf = vec![0_u8; len];
    reader
        .read_exact(&mut buf)
        .map_err(|e| lsp_err("transport.body", e.to_string()))?;
    String::from_utf8(buf)
        .map(Some)
        .map_err(|e| lsp_err("transport.utf8", format!("non-UTF-8 JSON-RPC payload: {e}")))
}

/// Writes one `Content-Length`-framed payload to a dynamic [`Write`] stream.
///
/// # Arguments
/// * `writer` - Output byte stream.
/// * `json_payload` - UTF-8 JSON-RPC string.
///
/// # Errors
/// Returns [`OlangError::LspProtocol`] on I/O errors.
fn write_framed_message(writer: &mut dyn Write, json_payload: &str) -> OlangResult<()> {
    let bytes = json_payload.as_bytes();
    write!(writer, "Content-Length: {}\r\n\r\n", bytes.len())
        .and_then(|()| writer.write_all(bytes))
        .and_then(|()| writer.flush())
        .map_err(|e| lsp_err("transport.write", e.to_string()))
}

impl<R: BufRead, W: Write> LspTransport for ContentLengthTransport<R, W> {
    fn read_message(&mut self) -> OlangResult<Option<String>> {
        read_framed_message(&mut self.reader)
    }

    fn write_message(&mut self, json_payload: &str) -> OlangResult<()> {
        write_framed_message(&mut self.writer, json_payload)
    }
}

/// Queue-backed in-memory [`LspTransport`] test double.
#[derive(Clone, Debug, Default)]
pub struct InMemoryLspTransport {
    /// Queued incoming client messages.
    pub incoming: VecDeque<String>,
    /// Recorded outgoing server responses and notifications.
    pub outgoing: Vec<String>,
}

impl InMemoryLspTransport {
    /// Creates an empty [`InMemoryLspTransport`].
    ///
    /// # Returns
    /// Fresh [`InMemoryLspTransport`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Enqueues a raw JSON message from the simulated LSP client.
    ///
    /// # Arguments
    /// * `msg` - Serialized `JSON-RPC 2.0` request or notification.
    pub fn push_client_json(&mut self, msg: impl Into<String>) {
        self.incoming.push_back(msg.into());
    }
}

impl LspTransport for InMemoryLspTransport {
    fn read_message(&mut self) -> OlangResult<Option<String>> {
        Ok(self.incoming.pop_front())
    }

    fn write_message(&mut self, json_payload: &str) -> OlangResult<()> {
        self.outgoing.push(json_payload.to_owned());
        Ok(())
    }
}

/// 0-based line and UTF-16 code-unit character coordinate in the LSP 3.17 specification.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct LspPosition {
    /// 0-based physical/logical line index.
    pub line: usize,
    /// 0-based UTF-16 code-unit offset within `line`.
    pub character: usize,
}

/// Half-open `[start, end)` LSP document range in UTF-16 coordinates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct LspRange {
    /// Inclusive start coordinate.
    pub start: LspPosition,
    /// Exclusive end coordinate.
    pub end: LspPosition,
}

/// LSP diagnostic entry published via `textDocument/publishDiagnostics`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LspDiagnostic {
    /// Highlighted UTF-16 source range.
    pub range: LspRange,
    /// `1` = Error, `2` = Warning.
    pub severity: u8,
    /// Optional OCaml warning code (`"W8"`, `"W11"`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    /// Producer identifier (`"olang-sema"`).
    pub source: String,
    /// Human-readable diagnostic text.
    pub message: String,
}

/// Parsed `.merlin` project configuration (`S`, `B`, `PKG`, and `FLG -open ... -w ...`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MerlinConfig {
    /// `S <dir>` source directories resolved relative to the `.merlin` parent directory.
    pub source_dirs: Vec<PathBuf>,
    /// `B <dir>` and `FLG -I <dir>` build artifact directories.
    pub build_dirs: Vec<PathBuf>,
    /// `FLG -open <Mod>` implicitly opened module names.
    pub open_modules: Vec<String>,
    /// `FLG -w <spec>` and `-warn-error <spec>` warning filters.
    pub warning_filters: WarningFilterSet,
    /// `PKG <pkg>` package names.
    pub packages: Vec<String>,
}

/// Parses `.merlin` directives (`S`, `B`, `PKG`, `FLG -open <Mod> -w <spec> -warn-error <spec> -I <dir>`).
///
/// # Arguments
/// * `base_dir` - Directory containing the `.merlin` file.
/// * `content` - Raw UTF-8 `.merlin` file contents.
///
/// # Returns
/// Populated [`MerlinConfig`].
#[must_use]
pub fn parse_merlin_config(base_dir: &Path, content: &str) -> MerlinConfig {
    let mut cfg = MerlinConfig::default();
    for raw_line in content.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.splitn(2, char::is_whitespace);
        let directive = parts.next().unwrap_or("");
        let rest = parts.next().unwrap_or("").trim();
        if rest.is_empty() {
            continue;
        }
        match directive {
            "S" => cfg.source_dirs.push(resolve_merlin_dir(base_dir, rest)),
            "B" => cfg.build_dirs.push(resolve_merlin_dir(base_dir, rest)),
            "PKG" => {
                for pkg in rest.split_whitespace() {
                    cfg.packages.push(pkg.to_owned());
                }
            }
            "FLG" => parse_merlin_flg_tokens(base_dir, rest, &mut cfg),
            _ => {}
        }
    }
    cfg
}

/// Resolves a `.merlin` directory operand relative to `base_dir` (expanding `$MERLIN_ROOT` / `.`).
///
/// # Arguments
/// * `base_dir` - Enclosing `.merlin` directory.
/// * `raw_dir` - Raw path token from `S`, `B`, or `-I`.
///
/// # Returns
/// Resolved [`PathBuf`].
fn resolve_merlin_dir(base_dir: &Path, raw_dir: &str) -> PathBuf {
    let unquoted = raw_dir.trim_matches(['"', '\'']);
    if let Some(rel) = unquoted.strip_prefix("$MERLIN_ROOT/") {
        return base_dir.join(rel);
    }
    if unquoted == "." || unquoted == "$MERLIN_ROOT" {
        return base_dir.to_path_buf();
    }
    let p = Path::new(unquoted);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        base_dir.join(p)
    }
}

/// Parses `FLG` arguments (`-open <Mod>`, `-w <spec>`, `-warn-error <spec>`, `-I <dir>`) into `cfg`.
///
/// # Arguments
/// * `base_dir` - Enclosing `.merlin` directory.
/// * `flg_text` - Raw text after `FLG`.
/// * `cfg` - Mutable [`MerlinConfig`].
fn parse_merlin_flg_tokens(base_dir: &Path, flg_text: &str, cfg: &mut MerlinConfig) {
    let toks: Vec<&str> = flg_text
        .split_whitespace()
        .map(|t| t.trim_matches(['"', '\'']))
        .filter(|t| !t.is_empty())
        .collect();
    let mut i: usize = 0;
    while let Some(&tok) = toks.get(i) {
        if tok == "-open"
            && let Some(&mname) = toks.get(i.saturating_add(1))
        {
            if !cfg.open_modules.iter().any(|m| m == mname) {
                cfg.open_modules.push(mname.to_owned());
            }
            i = i.saturating_add(2);
        } else if tok == "-w"
            && let Some(&spec) = toks.get(i.saturating_add(1))
        {
            let _ = cfg.warning_filters.apply_warning_spec(spec);
            i = i.saturating_add(2);
        } else if (tok == "-warn-error" || tok == "-warnerror")
            && let Some(&spec) = toks.get(i.saturating_add(1))
        {
            let _ = cfg.warning_filters.apply_warn_error_spec(spec);
            i = i.saturating_add(2);
        } else if tok == "-I"
            && let Some(&dir) = toks.get(i.saturating_add(1))
        {
            cfg.build_dirs.push(resolve_merlin_dir(base_dir, dir));
            i = i.saturating_add(2);
        } else {
            i = i.saturating_add(1);
        }
    }
}

/// Converts a 0-based UTF-8 byte offset inside `text` into a 0-based UTF-16 [`LspPosition`].
///
/// Correctly counts UTF-16 surrogate pairs (`ch.len_utf16() == 2` for code points `> U+FFFF`)
/// and handles both LF (`\n`) and CRLF (`\r\n`) line endings.
///
/// # Arguments
/// * `text` - UTF-8 document text.
/// * `byte_offset` - Target byte offset (clamped to `text.len()`).
///
/// # Returns
/// UTF-16 [`LspPosition`].
#[must_use]
pub fn byte_offset_to_utf16_position(text: &str, byte_offset: usize) -> LspPosition {
    let clamped = byte_offset.min(text.len());
    let mut line: usize = 0;
    let mut col_utf16: usize = 0;
    let mut cur_byte: usize = 0;
    for ch in text.chars() {
        if cur_byte >= clamped {
            break;
        }
        if ch == '\n' {
            line = line.saturating_add(1);
            col_utf16 = 0;
        } else if ch != '\r' {
            col_utf16 = col_utf16.saturating_add(ch.len_utf16());
        }
        cur_byte = cur_byte.saturating_add(ch.len_utf8());
    }
    LspPosition {
        line,
        character: col_utf16,
    }
}

/// Converts a 0-based UTF-16 [`LspPosition`] into a clamped UTF-8 byte offset within `text`.
///
/// # Arguments
/// * `text` - UTF-8 document text.
/// * `pos` - 0-based UTF-16 [`LspPosition`].
///
/// # Returns
/// Clamped valid UTF-8 char-boundary byte offset in `0..=text.len()`.
#[must_use]
pub fn utf16_position_to_byte_offset(text: &str, pos: LspPosition) -> usize {
    let line_start_byte: usize = if pos.line == 0 {
        0
    } else {
        let mut cur_line: usize = 0;
        let mut found = text.len();
        for (idx, b) in text.bytes().enumerate() {
            if b == b'\n' {
                cur_line = cur_line.saturating_add(1);
                if cur_line == pos.line {
                    found = idx.saturating_add(1);
                    break;
                }
            }
        }
        found
    };
    let tail = text.get(line_start_byte..).unwrap_or("");
    let mut utf16_seen: usize = 0;
    let mut col_bytes: usize = 0;
    for ch in tail.chars() {
        if ch == '\n' || ch == '\r' || utf16_seen >= pos.character {
            break;
        }
        utf16_seen = utf16_seen.saturating_add(ch.len_utf16());
        col_bytes = col_bytes.saturating_add(ch.len_utf8());
    }
    line_start_byte.saturating_add(col_bytes).min(text.len())
}

/// Converts 1-based `(line_1, char_col_1)` from `olang_syntax::source_map::LogicalLocation`
/// (where `char_col_1` is 1-based Unicode scalar count) into a 0-based UTF-16 [`LspPosition`].
///
/// # Arguments
/// * `text` - UTF-8 document text.
/// * `line_1` - 1-based line number.
/// * `char_col_1` - 1-based Unicode scalar (`char`) column number.
///
/// # Returns
/// Exact 0-based UTF-16 [`LspPosition`].
#[must_use]
fn logical_loc_to_utf16_pos(text: &str, line_1: usize, char_col_1: usize) -> LspPosition {
    let l0 = line_1.saturating_sub(1);
    let target_chars = char_col_1.saturating_sub(1);
    let utf16_col = text.split('\n').nth(l0).map_or(target_chars, |raw_ln| {
        let ln = raw_ln.strip_suffix('\r').unwrap_or(raw_ln);
        ln.chars().take(target_chars).map(char::len_utf16).sum()
    });
    LspPosition {
        line: l0,
        character: utf16_col,
    }
}

/// Builds a 0-based UTF-16 [`LspRange`] covering identifier `name` at 1-based `(line_1, char_col_1)`.
///
/// # Arguments
/// * `text` - UTF-8 document text.
/// * `line_1` - 1-based line number.
/// * `char_col_1` - 1-based Unicode scalar column number.
/// * `name` - Identifier text.
///
/// # Returns
/// UTF-16 [`LspRange`].
fn logical_ident_utf16_range(text: &str, line_1: usize, char_col_1: usize, name: &str) -> LspRange {
    let start = logical_loc_to_utf16_pos(text, line_1, char_col_1);
    let name_utf16: usize = name.chars().map(char::len_utf16).sum::<usize>().max(1);
    LspRange {
        start,
        end: LspPosition {
            line: start.line,
            character: start.character.saturating_add(name_utf16),
        },
    }
}

/// Builds a 0-based UTF-16 [`LspRange`] covering the token starting at 1-based `(line_1, char_col_1)`.
///
/// # Arguments
/// * `text` - UTF-8 document text.
/// * `line_1` - 1-based line number.
/// * `char_col_1` - 1-based Unicode scalar column number.
///
/// # Returns
/// UTF-16 [`LspRange`].
fn one_based_token_utf16_range(text: &str, line_1: usize, char_col_1: usize) -> LspRange {
    let start = logical_loc_to_utf16_pos(text, line_1, char_col_1);
    let l0 = line_1.saturating_sub(1);
    let skip_chars = char_col_1.saturating_sub(1);
    let tok_utf16: usize = text
        .split('\n')
        .nth(l0)
        .map_or(0, |raw_ln| {
            let ln = raw_ln.strip_suffix('\r').unwrap_or(raw_ln);
            ln.chars()
                .skip(skip_chars)
                .take_while(|c| olang_types::compiler::is_ocaml_ident_continue(*c))
                .map(char::len_utf16)
                .sum()
        })
        .max(1);
    LspRange {
        start,
        end: LspPosition {
            line: start.line,
            character: start.character.saturating_add(tok_utf16),
        },
    }
}

/// Switches an OCaml/Reason implementation URI <-> interface URI (`.ml` <-> `.mli`, `.re` <-> `.rei`).
///
/// # Arguments
/// * `uri` - Source `file://` URI.
///
/// # Returns
/// Companion `.mli` / `.ml` / `.rei` / `.re` URI string.
#[must_use]
pub fn switch_impl_intf_uri(uri: &str) -> String {
    for (sfx, repl) in [
        (".mli", ".ml"),
        (".ml", ".mli"),
        (".rei", ".re"),
        (".re", ".rei"),
    ] {
        if let Some(stem) = uri.strip_suffix(sfx) {
            return format!("{stem}{repl}");
        }
    }
    format!("{uri}.mli")
}

/// Converts a `file://` URI into a local [`PathBuf`].
///
/// # Arguments
/// * `uri` - Document URI.
///
/// # Returns
/// Resolved [`PathBuf`].
#[must_use]
pub fn uri_to_path(uri: &str) -> PathBuf {
    let stripped = uri.strip_prefix("file://").unwrap_or(uri);
    PathBuf::from(stripped)
}

/// Converts a local [`Path`] into a `file://` URI string.
///
/// # Arguments
/// * `path` - Filesystem path.
///
/// # Returns
/// `file://` URI string.
#[must_use]
pub fn path_to_uri(path: &Path) -> String {
    let disp = path.display().to_string().replace('\\', "/");
    if disp.starts_with('/') {
        format!("file://{disp}")
    } else {
        format!("file:///{disp}")
    }
}

/// Embedded OCaml 5.5.2 `stdlib/*.mli` entry for zero-config out-of-the-box `List.` / `Map.` / `Effect.` resolution.
struct EmbeddedStdlibEntry {
    /// Lowercase or camelCase file stem.
    stem: &'static str,
    /// Capitalized OCaml module name.
    module_name: &'static str,
    /// Lowercase `.ocmi` filename.
    ocmi_filename: &'static str,
    /// Raw `.mli` interface text.
    mli_source: &'static str,
}

/// Topological embedded OCaml 5.5.2 standard-library table powering out-of-the-box `olang-lsp` resolution.
const LSP_STDLIB_UNITS: [EmbeddedStdlibEntry; 80] = [
    EmbeddedStdlibEntry {
        stem: "camlinternalFormatBasics",
        module_name: "CamlinternalFormatBasics",
        ocmi_filename: "camlinternalformatbasics.ocmi",
        mli_source: include_str!("../../../stdlib/camlinternalFormatBasics.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "camlinternalAtomic",
        module_name: "CamlinternalAtomic",
        ocmi_filename: "camlinternalatomic.ocmi",
        mli_source: include_str!("../../../stdlib/camlinternalAtomic.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "camlinternalLazy",
        module_name: "CamlinternalLazy",
        ocmi_filename: "camlinternallazy.ocmi",
        mli_source: include_str!("../../../stdlib/camlinternalLazy.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "camlinternalMod",
        module_name: "CamlinternalMod",
        ocmi_filename: "camlinternalmod.ocmi",
        mli_source: include_str!("../../../stdlib/camlinternalMod.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "camlinternalOO",
        module_name: "CamlinternalOO",
        ocmi_filename: "camlinternaloo.ocmi",
        mli_source: include_str!("../../../stdlib/camlinternalOO.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "oo",
        module_name: "Oo",
        ocmi_filename: "oo.ocmi",
        mli_source: include_str!("../../../stdlib/oo.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "stdlib",
        module_name: "Stdlib",
        ocmi_filename: "stdlib.ocmi",
        mli_source: include_str!("../../../stdlib/stdlib.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "unit",
        module_name: "Unit",
        ocmi_filename: "unit.ocmi",
        mli_source: include_str!("../../../stdlib/unit.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "bool",
        module_name: "Bool",
        ocmi_filename: "bool.ocmi",
        mli_source: include_str!("../../../stdlib/bool.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "char",
        module_name: "Char",
        ocmi_filename: "char.ocmi",
        mli_source: include_str!("../../../stdlib/char.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "uchar",
        module_name: "Uchar",
        ocmi_filename: "uchar.ocmi",
        mli_source: include_str!("../../../stdlib/uchar.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "sys",
        module_name: "Sys",
        ocmi_filename: "sys.ocmi",
        mli_source: include_str!("../../../stdlib/sys.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "obj",
        module_name: "Obj",
        ocmi_filename: "obj.ocmi",
        mli_source: include_str!("../../../stdlib/obj.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "int",
        module_name: "Int",
        ocmi_filename: "int.ocmi",
        mli_source: include_str!("../../../stdlib/int.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "int32",
        module_name: "Int32",
        ocmi_filename: "int32.ocmi",
        mli_source: include_str!("../../../stdlib/int32.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "int64",
        module_name: "Int64",
        ocmi_filename: "int64.ocmi",
        mli_source: include_str!("../../../stdlib/int64.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "nativeint",
        module_name: "Nativeint",
        ocmi_filename: "nativeint.ocmi",
        mli_source: include_str!("../../../stdlib/nativeint.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "float",
        module_name: "Float",
        ocmi_filename: "float.ocmi",
        mli_source: include_str!("../../../stdlib/float.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "complex",
        module_name: "Complex",
        ocmi_filename: "complex.ocmi",
        mli_source: include_str!("../../../stdlib/complex.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "bytes",
        module_name: "Bytes",
        ocmi_filename: "bytes.ocmi",
        mli_source: include_str!("../../../stdlib/bytes.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "bytesLabels",
        module_name: "BytesLabels",
        ocmi_filename: "byteslabels.ocmi",
        mli_source: include_str!("../../../stdlib/bytesLabels.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "string",
        module_name: "String",
        ocmi_filename: "string.ocmi",
        mli_source: include_str!("../../../stdlib/string.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "stringLabels",
        module_name: "StringLabels",
        ocmi_filename: "stringlabels.ocmi",
        mli_source: include_str!("../../../stdlib/stringLabels.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "fun",
        module_name: "Fun",
        ocmi_filename: "fun.ocmi",
        mli_source: include_str!("../../../stdlib/fun.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "option",
        module_name: "Option",
        ocmi_filename: "option.ocmi",
        mli_source: include_str!("../../../stdlib/option.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "result",
        module_name: "Result",
        ocmi_filename: "result.ocmi",
        mli_source: include_str!("../../../stdlib/result.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "either",
        module_name: "Either",
        ocmi_filename: "either.ocmi",
        mli_source: include_str!("../../../stdlib/either.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "pair",
        module_name: "Pair",
        ocmi_filename: "pair.ocmi",
        mli_source: include_str!("../../../stdlib/pair.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "list",
        module_name: "List",
        ocmi_filename: "list.ocmi",
        mli_source: include_str!("../../../stdlib/list.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "listLabels",
        module_name: "ListLabels",
        ocmi_filename: "listlabels.ocmi",
        mli_source: include_str!("../../../stdlib/listLabels.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "seq",
        module_name: "Seq",
        ocmi_filename: "seq.ocmi",
        mli_source: include_str!("../../../stdlib/seq.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "array",
        module_name: "Array",
        ocmi_filename: "array.ocmi",
        mli_source: include_str!("../../../stdlib/array.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "arrayLabels",
        module_name: "ArrayLabels",
        ocmi_filename: "arraylabels.ocmi",
        mli_source: include_str!("../../../stdlib/arrayLabels.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "iarray",
        module_name: "Iarray",
        ocmi_filename: "iarray.ocmi",
        mli_source: include_str!("../../../stdlib/iarray.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "dynarray",
        module_name: "Dynarray",
        ocmi_filename: "dynarray.ocmi",
        mli_source: include_str!("../../../stdlib/dynarray.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "pqueue",
        module_name: "Pqueue",
        ocmi_filename: "pqueue.ocmi",
        mli_source: include_str!("../../../stdlib/pqueue.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "repr",
        module_name: "Repr",
        ocmi_filename: "repr.ocmi",
        mli_source: include_str!("../../../stdlib/repr.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "queue",
        module_name: "Queue",
        ocmi_filename: "queue.ocmi",
        mli_source: include_str!("../../../stdlib/queue.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "stack",
        module_name: "Stack",
        ocmi_filename: "stack.ocmi",
        mli_source: include_str!("../../../stdlib/stack.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "hashtbl",
        module_name: "Hashtbl",
        ocmi_filename: "hashtbl.ocmi",
        mli_source: include_str!("../../../stdlib/hashtbl.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "map",
        module_name: "Map",
        ocmi_filename: "map.ocmi",
        mli_source: include_str!("../../../stdlib/map.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "set",
        module_name: "Set",
        ocmi_filename: "set.ocmi",
        mli_source: include_str!("../../../stdlib/set.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "moreLabels",
        module_name: "MoreLabels",
        ocmi_filename: "morelabels.ocmi",
        mli_source: include_str!("../../../stdlib/moreLabels.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "stdLabels",
        module_name: "StdLabels",
        ocmi_filename: "stdlabels.ocmi",
        mli_source: include_str!("../../../stdlib/stdLabels.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "buffer",
        module_name: "Buffer",
        ocmi_filename: "buffer.ocmi",
        mli_source: include_str!("../../../stdlib/buffer.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "digest",
        module_name: "Digest",
        ocmi_filename: "digest.ocmi",
        mli_source: include_str!("../../../stdlib/digest.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "random",
        module_name: "Random",
        ocmi_filename: "random.ocmi",
        mli_source: include_str!("../../../stdlib/random.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "lexing",
        module_name: "Lexing",
        ocmi_filename: "lexing.ocmi",
        mli_source: include_str!("../../../stdlib/lexing.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "parsing",
        module_name: "Parsing",
        ocmi_filename: "parsing.ocmi",
        mli_source: include_str!("../../../stdlib/parsing.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "effect",
        module_name: "Effect",
        ocmi_filename: "effect.ocmi",
        mli_source: include_str!("../../../stdlib/effect.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "atomic",
        module_name: "Atomic",
        ocmi_filename: "atomic.ocmi",
        mli_source: include_str!("../../../stdlib/atomic.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "type",
        module_name: "Type",
        ocmi_filename: "type.ocmi",
        mli_source: include_str!("../../../stdlib/type.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "mutex",
        module_name: "Mutex",
        ocmi_filename: "mutex.ocmi",
        mli_source: include_str!("../../../stdlib/mutex.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "condition",
        module_name: "Condition",
        ocmi_filename: "condition.ocmi",
        mli_source: include_str!("../../../stdlib/condition.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "semaphore",
        module_name: "Semaphore",
        ocmi_filename: "semaphore.ocmi",
        mli_source: include_str!("../../../stdlib/semaphore.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "domain",
        module_name: "Domain",
        ocmi_filename: "domain.ocmi",
        mli_source: include_str!("../../../stdlib/domain.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "lazy",
        module_name: "Lazy",
        ocmi_filename: "lazy.ocmi",
        mli_source: include_str!("../../../stdlib/lazy.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "weak",
        module_name: "Weak",
        ocmi_filename: "weak.ocmi",
        mli_source: include_str!("../../../stdlib/weak.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "ephemeron",
        module_name: "Ephemeron",
        ocmi_filename: "ephemeron.ocmi",
        mli_source: include_str!("../../../stdlib/ephemeron.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "gc",
        module_name: "Gc",
        ocmi_filename: "gc.ocmi",
        mli_source: include_str!("../../../stdlib/gc.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "callback",
        module_name: "Callback",
        ocmi_filename: "callback.ocmi",
        mli_source: include_str!("../../../stdlib/callback.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "marshal",
        module_name: "Marshal",
        ocmi_filename: "marshal.ocmi",
        mli_source: include_str!("../../../stdlib/marshal.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "printexc",
        module_name: "Printexc",
        ocmi_filename: "printexc.ocmi",
        mli_source: include_str!("../../../stdlib/printexc.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "camlinternalFormat",
        module_name: "CamlinternalFormat",
        ocmi_filename: "camlinternalformat.ocmi",
        mli_source: include_str!("../../../stdlib/camlinternalFormat.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "printf",
        module_name: "Printf",
        ocmi_filename: "printf.ocmi",
        mli_source: include_str!("../../../stdlib/printf.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "format",
        module_name: "Format",
        ocmi_filename: "format.ocmi",
        mli_source: include_str!("../../../stdlib/format.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "scanf",
        module_name: "Scanf",
        ocmi_filename: "scanf.ocmi",
        mli_source: include_str!("../../../stdlib/scanf.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "in_channel",
        module_name: "In_channel",
        ocmi_filename: "in_channel.ocmi",
        mli_source: include_str!("../../../stdlib/in_channel.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "out_channel",
        module_name: "Out_channel",
        ocmi_filename: "out_channel.ocmi",
        mli_source: include_str!("../../../stdlib/out_channel.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "filename",
        module_name: "Filename",
        ocmi_filename: "filename.ocmi",
        mli_source: include_str!("../../../stdlib/filename.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "arg",
        module_name: "Arg",
        ocmi_filename: "arg.ocmi",
        mli_source: include_str!("../../../stdlib/arg.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "bigarray",
        module_name: "Bigarray",
        ocmi_filename: "bigarray.ocmi",
        mli_source: include_str!("../../../stdlib/bigarray.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "unix",
        module_name: "Unix",
        ocmi_filename: "unix.ocmi",
        mli_source: include_str!("../../../stdlib/unix.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "unixLabels",
        module_name: "UnixLabels",
        ocmi_filename: "unixlabels.ocmi",
        mli_source: include_str!("../../../stdlib/unixLabels.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "str",
        module_name: "Str",
        ocmi_filename: "str.ocmi",
        mli_source: include_str!("../../../stdlib/str.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "runtime_events",
        module_name: "Runtime_events",
        ocmi_filename: "runtime_events.ocmi",
        mli_source: include_str!("../../../stdlib/runtime_events.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "thread",
        module_name: "Thread",
        ocmi_filename: "thread.ocmi",
        mli_source: include_str!("../../../stdlib/thread.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "event",
        module_name: "Event",
        ocmi_filename: "event.ocmi",
        mli_source: include_str!("../../../stdlib/event.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "dynlink",
        module_name: "Dynlink",
        ocmi_filename: "dynlink.ocmi",
        mli_source: include_str!("../../../stdlib/dynlink.mli"),
    },
    EmbeddedStdlibEntry {
        stem: "std_exit",
        module_name: "Std_exit",
        ocmi_filename: "std_exit.ocmi",
        mli_source: include_str!("../../../stdlib/std_exit.mli"),
    },
];

/// Virtual directory path hosting demand-compiled embedded `stdlib` `.ocmi` interfaces.
const VIRTUAL_LSP_STDLIB_DIR: &str = "/__olang_lsp_stdlib";

/// Virtual directory path hosting live `.ocmi` interfaces synthesized from open workspace documents.
const VIRTUAL_LSP_OPEN_DOCS_DIR: &str = "/__olang_lsp_open_docs";

/// Pre-indexed dependency graph over [`LSP_STDLIB_UNITS`].
struct LspStdlibGraph {
    /// Module name -> topological index in `0..80`.
    by_mod: BTreeMap<&'static str, usize>,
    /// Direct dependency indices per unit.
    deps: Vec<Vec<usize>>,
}

/// Global lazy dependency graph for [`LSP_STDLIB_UNITS`].
static LSP_STDLIB_GRAPH: OnceLock<LspStdlibGraph> = OnceLock::new();

/// Global demand-compiled `.ocmi` byte cache for [`LSP_STDLIB_UNITS`].
static LSP_STDLIB_CACHE: Mutex<BTreeMap<String, Vec<u8>>> = Mutex::new(BTreeMap::new());

/// Builds or fetches the static [`LspStdlibGraph`].
///
/// # Returns
/// Static reference to [`LspStdlibGraph`].
fn lsp_stdlib_graph() -> &'static LspStdlibGraph {
    LSP_STDLIB_GRAPH.get_or_init(|| {
        let mut by_mod = BTreeMap::new();
        for (i, u) in LSP_STDLIB_UNITS.iter().enumerate() {
            by_mod.insert(u.module_name, i);
        }
        let mut deps = Vec::with_capacity(LSP_STDLIB_UNITS.len());
        for (self_idx, u) in LSP_STDLIB_UNITS.iter().enumerate() {
            let mut ids = BTreeSet::new();
            let filtered: String;
            let scan_txt = if u.stem == "stdlib" {
                filtered = u
                    .mli_source
                    .lines()
                    .filter(|ln| !ln.trim_start().starts_with("module "))
                    .collect::<Vec<_>>()
                    .join("\n");
                filtered.as_str()
            } else {
                u.mli_source
            };
            scan_uppercase_tokens(scan_txt, &mut ids);
            let mut unit_deps = Vec::new();
            for name in ids {
                if let Some(&d_idx) = by_mod.get(name.as_str())
                    && d_idx != self_idx
                {
                    unit_deps.push(d_idx);
                }
            }
            deps.push(unit_deps);
        }
        LspStdlibGraph { by_mod, deps }
    })
}

/// Scans `text` for uppercase OCaml module tokens (`[A-Z][A-Za-z0-9_']*`) and inserts them into `out`.
///
/// # Arguments
/// * `text` - UTF-8 OCaml text.
/// * `out` - Destination identifier set.
fn scan_uppercase_tokens(text: &str, out: &mut BTreeSet<String>) {
    for tok in text.split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '\'') {
        if tok.as_bytes().first().is_some_and(u8::is_ascii_uppercase) {
            out.insert(tok.to_owned());
        }
    }
}

/// Compiles and returns `(ocmi_filename, ocmi_bytes)` for all embedded `stdlib` units transitively
/// referenced by `seed_names` (plus `extra_all` when `CodeAction` searches all stdlib signatures).
///
/// # Arguments
/// * `seed_names` - Referenced uppercase module names.
///
/// # Returns
/// Ordered `(ocmi_filename, ocmi_bytes)` pairs.
fn demand_compile_stdlib_ocmis(seed_names: &BTreeSet<String>) -> Vec<(String, Vec<u8>)> {
    let graph = lsp_stdlib_graph();
    let mut selected = BTreeSet::new();
    let mut work = Vec::new();
    for name in seed_names {
        if let Some(&idx) = graph.by_mod.get(name.as_str()) {
            selected.insert(idx);
            work.push(idx);
        }
    }
    while let Some(idx) = work.pop() {
        let empty: &[usize] = &[];
        for &d_idx in graph.deps.get(idx).map_or(empty, Vec::as_slice) {
            if selected.insert(d_idx) {
                work.push(d_idx);
            }
        }
    }
    if selected.is_empty() {
        return Vec::new();
    }
    let scratch = InMemoryFs::new();
    let vdir = Path::new(VIRTUAL_LSP_STDLIB_DIR);
    let mut out = Vec::with_capacity(selected.len());
    for (idx, unit) in LSP_STDLIB_UNITS.iter().enumerate() {
        if !selected.contains(&idx) {
            continue;
        }
        let cached = LSP_STDLIB_CACHE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(unit.ocmi_filename)
            .cloned();
        let bytes = cached
            .or_else(|| {
                let mli_p = vdir.join(format!("{}.mli", unit.stem));
                let cfg = SemaConfig {
                    include_dirs: vec![vdir.to_path_buf()],
                    alias_deps: if unit.stem == "stdlib" {
                        SemaAliasDepsMode::NoAliasDeps
                    } else {
                        SemaAliasDepsMode::TrackAliasDeps
                    },
                    ..SemaConfig::default()
                };
                check_interface(&mli_p, unit.mli_source, &cfg, Some(&scratch))
                    .ok()
                    .map(|typed| {
                        let sig = format_sig_body_canonical(&typed.arena, &typed.sig_body);
                        let cmi = CompiledInterface {
                            module_name: typed.unit_name,
                            canonical_signature: sig,
                        };
                        let enc = cmi.encode_bytes();
                        LSP_STDLIB_CACHE
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .insert(unit.ocmi_filename.to_owned(), enc.clone());
                        enc
                    })
            })
            .unwrap_or_default();
        let _ = scratch.write_bytes(&vdir.join(unit.ocmi_filename), &bytes);
        out.push((unit.ocmi_filename.to_owned(), bytes));
    }
    out
}

/// Overlay [`FsPort`] layering virtual `.ocmi` artifacts (open docs + embedded stdlib) above an optional host [`FsPort`].
#[derive(Debug)]
pub struct LspOverlayFs<'a> {
    /// Virtual in-memory layer checked first.
    overlay: InMemoryFs,
    /// Optional backing workspace [`FsPort`].
    backing: Option<&'a dyn FsPort>,
}

impl<'a> LspOverlayFs<'a> {
    /// Creates a new [`LspOverlayFs`] combining an [`InMemoryFs`] overlay with an optional backing [`FsPort`].
    ///
    /// # Arguments
    /// * `overlay` - High-priority virtual [`InMemoryFs`].
    /// * `backing` - Optional fallback workspace [`FsPort`].
    ///
    /// # Returns
    /// Initialized [`LspOverlayFs`].
    #[must_use]
    pub const fn new(overlay: InMemoryFs, backing: Option<&'a dyn FsPort>) -> Self {
        Self { overlay, backing }
    }
}

impl FsPort for LspOverlayFs<'_> {
    fn read_to_string(&self, path: &Path) -> OlangResult<String> {
        if self.overlay.exists(path) {
            return self.overlay.read_to_string(path);
        }
        if let Some(fs) = self.backing {
            return fs.read_to_string(path);
        }
        self.overlay.read_to_string(path)
    }

    fn read_bytes(&self, path: &Path) -> OlangResult<Vec<u8>> {
        if self.overlay.exists(path) {
            return self.overlay.read_bytes(path);
        }
        if let Some(fs) = self.backing {
            return fs.read_bytes(path);
        }
        self.overlay.read_bytes(path)
    }

    fn write_bytes(&self, path: &Path, contents: &[u8]) -> OlangResult<()> {
        self.overlay.write_bytes(path, contents)
    }

    fn remove_file(&self, path: &Path) -> OlangResult<()> {
        self.overlay.remove_file(path)
    }

    fn create_dir_all(&self, path: &Path) -> OlangResult<()> {
        self.overlay.create_dir_all(path)
    }

    fn remove_dir_all(&self, path: &Path) -> OlangResult<()> {
        self.overlay.remove_dir_all(path)
    }

    fn exists(&self, path: &Path) -> bool {
        self.overlay.exists(path) || self.backing.is_some_and(|fs| fs.exists(path))
    }

    fn set_executable(&self, path: &Path) -> OlangResult<()> {
        self.overlay.set_executable(path)
    }

    fn is_executable(&self, path: &Path) -> bool {
        self.overlay.is_executable(path) || self.backing.is_some_and(|fs| fs.is_executable(path))
    }

    fn file_stat(&self, path: &Path) -> OlangResult<FileStatMetadata> {
        if self.overlay.exists(path) {
            return self.overlay.file_stat(path);
        }
        if let Some(fs) = self.backing {
            return fs.file_stat(path);
        }
        self.overlay.file_stat(path)
    }

    fn list_files_recursive(&self, dir: &Path) -> OlangResult<Vec<PathBuf>> {
        let mut out = self.overlay.list_files_recursive(dir).unwrap_or_default();
        if let Some(fs) = self.backing
            && fs.exists(dir)
        {
            out.extend(fs.list_files_recursive(dir)?);
        }
        out.sort();
        out.dedup();
        Ok(out)
    }
}

/// Tracked open text document in [`LspServer`].
#[derive(Clone, Debug)]
struct OpenDoc {
    /// Canonical `file://...` URI.
    uri: String,
    /// Local filesystem path derived from `uri`.
    path: PathBuf,
    /// Current full UTF-8 document text.
    text: String,
}

/// Lifecycle state of an [`LspServer`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LspLifecycle {
    /// Active before `shutdown`.
    #[default]
    Active,
    /// Received `shutdown` request, awaiting `exit`.
    ShutdownRequested,
    /// Received `exit` notification.
    Exited,
}

/// Combined outcome of broken-buffer analysis on an [`OpenDoc`].
struct AnalyzedBuffer {
    /// Full or recovered partial [`TypedModule`], if any chunks elaborated.
    typed: Option<TypedModule>,
    /// All collected warning and error [`LspDiagnostic`]s across the buffer.
    diagnostics: Vec<LspDiagnostic>,
    /// Raw compiler errors observed on broken chunks (used by quickfix code actions).
    raw_errors: Vec<OlangError>,
}

/// Single top-level synchronization chunk extracted for broken-buffer error recovery.
struct TopLevelChunk {
    /// 1-based physical line where this chunk begins in `doc.text`.
    start_line_1: usize,
    /// Raw UTF-8 text of this chunk.
    raw_text: String,
}

/// Clean-room OCaml 5.5 Language Server Protocol engine.
#[derive(Clone, Debug, Default)]
pub struct LspServer {
    /// Open document buffers keyed by URI.
    docs: BTreeMap<String, OpenDoc>,
    /// Explicit `-I <dir>` include search paths supplied at construction.
    include_dirs: Vec<PathBuf>,
    /// Workspace root paths discovered during `initialize` or `didOpen`.
    workspace_roots: Vec<PathBuf>,
    /// Auto-discovered `_build/default/**`, `.merlin` `B`, and `stdlib` directories.
    discovered_dirs: Vec<PathBuf>,
    /// Auto-discovered `.merlin` `S` source directories.
    source_dirs: Vec<PathBuf>,
    /// Auto-discovered `.cmt` / `.ocmt` typed artifact paths keyed by module name (`"Foo"` / `"Lib__Foo"`).
    cmt_artifacts: BTreeMap<String, PathBuf>,
    /// Implicit `-open <Mod>` modules from `.merlin` and Dune wrapped libraries (`Lib__`).
    open_modules: Vec<String>,
    /// Dune `<ShortMod> -> <Lib__ShortMod>` module alias pairs when `<lib>__.ocmi` is absent.
    dune_module_aliases: Vec<(String, String)>,
    /// Active `.merlin` warning filter configuration.
    warning_filters: WarningFilterSet,
    /// Injected environment variable overrides (`OLANG_STDLIB_DIR`, `OLANG_OPAM_WHERE`) for deterministic hexagonal testing.
    env_vars: BTreeMap<String, String>,
    /// Server lifecycle phase.
    lifecycle: LspLifecycle,
}

/// Incoming `JSON-RPC 2.0` message envelope.
#[derive(Debug, Deserialize)]
struct RpcIncoming {
    /// Optional request ID (`None` for notifications).
    #[serde(default)]
    id: Option<Value>,
    /// Method name (`"initialize"`, `"textDocument/hover"`, ...).
    method: String,
    /// Optional parameters object.
    #[serde(default)]
    params: Value,
}

impl LspServer {
    /// Creates a fresh [`LspServer`] with optional `-I` include directories.
    ///
    /// # Arguments
    /// * `include_dirs` - Ordered `.ocmi` / `.cmi` search directories.
    ///
    /// # Returns
    /// Initialized [`LspServer`].
    #[must_use]
    pub fn new(include_dirs: Vec<PathBuf>) -> Self {
        Self {
            include_dirs,
            ..Self::default()
        }
    }

    /// Returns the current [`LspLifecycle`] phase.
    ///
    /// # Returns
    /// Active [`LspLifecycle`].
    #[must_use]
    pub const fn lifecycle(&self) -> LspLifecycle {
        self.lifecycle
    }

    /// Sets a deterministic environment variable override (`OLANG_STDLIB_DIR`, `OLANG_OPAM_WHERE`) on this server.
    ///
    /// # Arguments
    /// * `key` - Environment variable name.
    /// * `value` - Environment variable value.
    pub fn set_env_var(&mut self, key: impl Into<String>, value: impl Into<String>) {
        self.env_vars.insert(key.into(), value.into());
    }

    /// Processes messages from `transport` until EOF or `exit` notification.
    ///
    /// # Arguments
    /// * `transport` - Framed [`LspTransport`] implementation.
    /// * `fs` - Optional hexagonal [`FsPort`] for `-I` `.ocmi`/`.ocmt`/`.merlin` lookups.
    ///
    /// # Errors
    /// Returns [`OlangError`] on transport framing or malformed JSON errors.
    pub fn serve_loop(
        &mut self,
        transport: &mut dyn LspTransport,
        fs: Option<&dyn FsPort>,
    ) -> OlangResult<()> {
        while let Some(raw_msg) = transport.read_message()? {
            let outgoing = self.handle_raw_json(&raw_msg, fs)?;
            for msg in outgoing {
                transport.write_message(&msg)?;
            }
            if self.lifecycle == LspLifecycle::Exited {
                break;
            }
        }
        Ok(())
    }

    /// Handles a single raw `JSON-RPC 2.0` message and returns zero or more serialized JSON responses/notifications.
    ///
    /// # Arguments
    /// * `raw_json` - Raw incoming JSON string.
    /// * `fs` - Optional [`FsPort`].
    ///
    /// # Returns
    /// Ordered outgoing `JSON-RPC 2.0` payload strings.
    ///
    /// # Errors
    /// Returns [`OlangError::JsonParse`] if `raw_json` is not valid `JSON-RPC`.
    pub fn handle_raw_json(
        &mut self,
        raw_json: &str,
        fs: Option<&dyn FsPort>,
    ) -> OlangResult<Vec<String>> {
        let req: RpcIncoming =
            serde_json::from_str(raw_json).map_err(|e| OlangError::JsonParse {
                context: String::from("olang-lsp"),
                message: e.to_string(),
            })?;
        let mut out_vals = Vec::new();
        self.dispatch_rpc(req, fs, &mut out_vals);
        Ok(out_vals.iter().map(Value::to_string).collect())
    }

    /// Dispatches a decoded [`RpcIncoming`] request or notification.
    ///
    /// # Arguments
    /// * `req` - Decoded incoming RPC envelope.
    /// * `fs` - Optional [`FsPort`].
    /// * `out` - Outgoing JSON message accumulator.
    fn dispatch_rpc(&mut self, req: RpcIncoming, fs: Option<&dyn FsPort>, out: &mut Vec<Value>) {
        match req.method.as_str() {
            "initialize" => {
                self.on_initialize(&req.params, fs);
                push_ok_response(req.id, build_initialize_result(), out);
            }
            "initialized" => {}
            "shutdown" => {
                self.lifecycle = LspLifecycle::ShutdownRequested;
                push_ok_response(req.id, Value::Null, out);
            }
            "exit" => {
                self.lifecycle = LspLifecycle::Exited;
            }
            "textDocument/didOpen" => self.on_did_open(&req.params, fs, out),
            "textDocument/didChange" => self.on_did_change(&req.params, fs, out),
            "textDocument/didClose" => self.on_did_close(&req.params, out),
            "textDocument/hover" => push_ok_response(req.id, self.on_hover(&req.params, fs), out),
            "textDocument/definition" => {
                push_ok_response(
                    req.id,
                    self.on_goto(&req.params, fs, GotoFlavor::Definition),
                    out,
                );
            }
            "textDocument/declaration" => {
                push_ok_response(
                    req.id,
                    self.on_goto(&req.params, fs, GotoFlavor::Declaration),
                    out,
                );
            }
            "textDocument/typeDefinition" => {
                push_ok_response(req.id, self.on_type_definition(&req.params, fs), out);
            }
            "ocamllsp/switchImplIntf" => {
                push_ok_response(req.id, on_switch_impl_intf(&req.params), out);
            }
            "textDocument/references" => {
                push_ok_response(req.id, self.on_references(&req.params, fs), out);
            }
            "textDocument/prepareRename" => {
                push_ok_response(req.id, self.on_prepare_rename(&req.params, fs), out);
            }
            "textDocument/rename" => {
                push_ok_response(req.id, self.on_rename(&req.params, fs), out);
            }
            "textDocument/completion" => {
                push_ok_response(req.id, self.on_completion(&req.params, fs), out);
            }
            "textDocument/signatureHelp" => {
                push_ok_response(req.id, self.on_signature_help(&req.params, fs), out);
            }
            "textDocument/inlayHint" => {
                push_ok_response(req.id, self.on_inlay_hint(&req.params, fs), out);
            }
            "textDocument/documentSymbol" => {
                push_ok_response(req.id, self.on_document_symbol(&req.params, fs), out);
            }
            "workspace/symbol" => {
                push_ok_response(req.id, self.on_workspace_symbol(&req.params, fs), out);
            }
            "textDocument/semanticTokens/full" => {
                push_ok_response(req.id, self.on_semantic_tokens_full(&req.params, fs), out);
            }
            "textDocument/codeAction" => {
                push_ok_response(req.id, self.on_code_action(&req.params, fs), out);
            }
            "textDocument/formatting" => {
                push_ok_response(req.id, self.on_formatting(&req.params), out);
            }
            unknown => {
                if let Some(id) = req.id {
                    out.push(json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "error": {
                            "code": -32601,
                            "message": format!("Method not found: {unknown}")
                        }
                    }));
                }
            }
        }
    }

    /// Processes `initialize` parameters (`rootUri`, `rootPath`, `workspaceFolders`) and runs auto-discovery.
    ///
    /// # Arguments
    /// * `params` - `InitializeParams` JSON value.
    /// * `fs` - Optional [`FsPort`].
    fn on_initialize(&mut self, params: &Value, fs: Option<&dyn FsPort>) {
        if let Some(root_uri) = params.get("rootUri").and_then(Value::as_str)
            && !root_uri.is_empty()
        {
            push_unique_path(&mut self.workspace_roots, uri_to_path(root_uri));
        }
        if let Some(root_path) = params.get("rootPath").and_then(Value::as_str)
            && !root_path.is_empty()
        {
            push_unique_path(&mut self.workspace_roots, PathBuf::from(root_path));
        }
        if let Some(folders) = params.get("workspaceFolders").and_then(Value::as_array) {
            for f in folders {
                if let Some(furi) = f.get("uri").and_then(Value::as_str)
                    && !furi.is_empty()
                {
                    push_unique_path(&mut self.workspace_roots, uri_to_path(furi));
                }
            }
        }
        self.discover_stdlib_from_env(fs);
        let roots = self.workspace_roots.clone();
        for root in &roots {
            self.discover_workspace_from_dir(root, fs);
        }
    }

    /// Discovers `stdlib` directories from `OLANG_STDLIB_DIR` and `OLANG_OPAM_WHERE` environment variables.
    ///
    /// # Arguments
    /// * `fs` - Optional [`FsPort`].
    fn discover_stdlib_from_env(&mut self, fs: Option<&dyn FsPort>) {
        for key in ["OLANG_STDLIB_DIR", "OLANG_OPAM_WHERE"] {
            let val_opt = self
                .env_vars
                .get(key)
                .cloned()
                .or_else(|| std::env::var(key).ok());
            if let Some(val) = val_opt
                && !val.is_empty()
            {
                let p = PathBuf::from(&val);
                let sub = p.join("stdlib");
                if fs.is_some_and(|f| f.exists(&sub)) {
                    push_unique_path(&mut self.discovered_dirs, sub);
                } else if fs.is_none_or(|f| f.exists(&p)) {
                    push_unique_path(&mut self.discovered_dirs, p);
                }
            }
        }
    }

    /// Scans `dir` (and its ancestors on `fs`) for `.merlin`, `stdlib`, and `_build/default` artifacts.
    ///
    /// # Arguments
    /// * `dir` - Starting directory path.
    /// * `fs` - Optional [`FsPort`].
    fn discover_workspace_from_dir(&mut self, dir: &Path, fs: Option<&dyn FsPort>) {
        let Some(fs_port) = fs else {
            return;
        };
        let mut cur_opt = Some(dir);
        let mut visited_depth: usize = 0;
        while let Some(cur) = cur_opt
            && visited_depth < 8
        {
            visited_depth = visited_depth.saturating_add(1);
            let merlin_path = cur.join(".merlin");
            if fs_port.exists(&merlin_path)
                && let Ok(content) = fs_port.read_to_string(&merlin_path)
            {
                let parsed = parse_merlin_config(cur, &content);
                for sd in parsed.source_dirs {
                    push_unique_path(&mut self.source_dirs, sd);
                }
                for bd in parsed.build_dirs {
                    push_unique_path(&mut self.discovered_dirs, bd.clone());
                    self.index_artifact_directory(&bd, fs_port);
                }
                for om in parsed.open_modules {
                    if !self.open_modules.contains(&om) {
                        self.open_modules.push(om);
                    }
                }
                self.warning_filters = parsed.warning_filters;
            }
            let stdlib_cand = cur.join("stdlib");
            if fs_port.exists(&stdlib_cand) {
                push_unique_path(&mut self.discovered_dirs, stdlib_cand.clone());
                self.index_artifact_directory(&stdlib_cand, fs_port);
            }
            let build_default = cur.join("_build").join("default");
            if fs_port.exists(&build_default)
                || !fs_port
                    .list_files_recursive(&build_default)
                    .unwrap_or_default()
                    .is_empty()
            {
                self.index_artifact_directory(&build_default, fs_port);
            } else {
                let build_plain = cur.join("_build");
                if fs_port.exists(&build_plain)
                    || !fs_port
                        .list_files_recursive(&build_plain)
                        .unwrap_or_default()
                        .is_empty()
                {
                    self.index_artifact_directory(&build_plain, fs_port);
                }
            }
            cur_opt = cur.parent().filter(|p| !p.as_os_str().is_empty());
        }
    }

    /// Recursively indexes `.cmi`, `.ocmi`, `.cmt`, `.ocmt`, and Dune `<lib>__<Mod>` artifacts under `root`.
    ///
    /// # Arguments
    /// * `root` - Build or library directory.
    /// * `fs_port` - Backing [`FsPort`].
    fn index_artifact_directory(&mut self, root: &Path, fs_port: &dyn FsPort) {
        let files = fs_port.list_files_recursive(root).unwrap_or_default();
        let mut wrapper_mods_with_cmi = BTreeSet::new();
        let mut pending_wrapped = Vec::new();
        for fpath in files {
            let ext = fpath.extension().and_then(|e| e.to_str()).unwrap_or("");
            let stem = fpath.file_stem().and_then(|s| s.to_str()).unwrap_or("");
            if matches!(ext, "cmi" | "ocmi") {
                let _ = fpath.parent().map(|parent| {
                    push_unique_path(&mut self.discovered_dirs, parent.to_path_buf());
                });
                if let Some(lib_prefix) = stem.strip_suffix("__").filter(|p| !p.is_empty()) {
                    let cap_wrapper = format!("{}__", capitalize_ascii(lib_prefix));
                    wrapper_mods_with_cmi.insert(cap_wrapper.clone());
                    if !self.open_modules.contains(&cap_wrapper) {
                        self.open_modules.push(cap_wrapper);
                    }
                } else if let Some((lib_prefix, short_mod)) = stem.split_once("__")
                    && !lib_prefix.is_empty()
                {
                    let cap_wrapper = format!("{}__", capitalize_ascii(lib_prefix));
                    let cap_short = capitalize_ascii(short_mod);
                    let cap_full = format!("{}__{short_mod}", capitalize_ascii(lib_prefix));
                    pending_wrapped.push((cap_wrapper, cap_short, cap_full));
                }
            } else if matches!(ext, "cmt" | "ocmt") {
                let mname = module_name_from_path(&fpath);
                self.cmt_artifacts.insert(mname, fpath.clone());
                if let Some((_, short_mod)) = stem.split_once("__")
                    && !short_mod.is_empty()
                {
                    self.cmt_artifacts
                        .entry(capitalize_ascii(short_mod))
                        .or_insert(fpath);
                }
            }
        }
        for (wrapper, short_mod, full_mod) in pending_wrapped {
            if !wrapper_mods_with_cmi.contains(&wrapper) {
                let pair = (short_mod, full_mod);
                if !self.dune_module_aliases.contains(&pair) {
                    self.dune_module_aliases.push(pair);
                }
            }
        }
    }

    /// Handles `textDocument/didOpen`, discovering ancestor `.merlin`/`_build` and publishing diagnostics.
    ///
    /// # Arguments
    /// * `params` - RPC `params`.
    /// * `fs` - Optional [`FsPort`].
    /// * `out` - Outgoing message list.
    fn on_did_open(&mut self, params: &Value, fs: Option<&dyn FsPort>, out: &mut Vec<Value>) {
        let Some(td) = params.get("textDocument") else {
            return;
        };
        let uri = td
            .get("uri")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        if uri.is_empty() {
            return;
        }
        let text = td
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let path = uri_to_path(&uri);
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            self.discover_workspace_from_dir(parent, fs);
            push_unique_path(&mut self.source_dirs, parent.to_path_buf());
        }
        let doc = OpenDoc {
            uri: uri.clone(),
            path,
            text,
        };
        self.docs.insert(uri, doc.clone());
        self.publish_diagnostics_for(&doc, fs, out);
    }

    /// Handles `textDocument/didChange`, applying UTF-16 incremental range edits or full-text updates.
    ///
    /// # Arguments
    /// * `params` - RPC `params`.
    /// * `fs` - Optional [`FsPort`].
    /// * `out` - Outgoing message list.
    fn on_did_change(&mut self, params: &Value, fs: Option<&dyn FsPort>, out: &mut Vec<Value>) {
        let uri = params
            .get("textDocument")
            .and_then(|t| t.get("uri"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let Some(changes) = params.get("contentChanges").and_then(Value::as_array) else {
            return;
        };
        let Some(doc) = self.docs.get_mut(&uri) else {
            return;
        };
        for ch in changes {
            let Some(new_text) = ch.get("text").and_then(Value::as_str) else {
                continue;
            };
            if let Some(range) = ch.get("range").and_then(parse_lsp_range_json) {
                apply_utf16_incremental_edit(&mut doc.text, range, new_text);
            } else {
                new_text.clone_into(&mut doc.text);
            }
        }
        let snap = doc.clone();
        self.publish_diagnostics_for(&snap, fs, out);
    }

    /// Handles `textDocument/didClose`, removing the open buffer and clearing client diagnostics.
    ///
    /// # Arguments
    /// * `params` - RPC `params`.
    /// * `out` - Outgoing message list.
    fn on_did_close(&mut self, params: &Value, out: &mut Vec<Value>) {
        let uri = params
            .get("textDocument")
            .and_then(|t| t.get("uri"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let _ = self.docs.remove(uri);
        out.push(json!({
            "jsonrpc": "2.0",
            "method": "textDocument/publishDiagnostics",
            "params": { "uri": uri, "diagnostics": [] }
        }));
    }

    /// Runs error-recovering `olang-sema` on `doc` and emits `textDocument/publishDiagnostics`.
    ///
    /// # Arguments
    /// * `doc` - Open document snapshot.
    /// * `fs` - Optional [`FsPort`].
    /// * `out` - Outgoing message list.
    fn publish_diagnostics_for(
        &self,
        doc: &OpenDoc,
        fs: Option<&dyn FsPort>,
        out: &mut Vec<Value>,
    ) {
        let analyzed = self.analyze_doc_recovering(doc, fs);
        out.push(json!({
            "jsonrpc": "2.0",
            "method": "textDocument/publishDiagnostics",
            "params": { "uri": doc.uri, "diagnostics": analyzed.diagnostics }
        }));
    }

    /// Builds an [`LspOverlayFs`] and [`SemaConfig`] combining user `-I` dirs, `_build/default`,
    /// live peer open-doc `.ocmi`s, and demand-compiled embedded `stdlib` `.ocmi`s.
    ///
    /// # Arguments
    /// * `doc` - Primary [`OpenDoc`] being analyzed.
    /// * `fs` - Optional backing [`FsPort`].
    ///
    /// # Returns
    /// Pair `(SemaConfig, LspOverlayFs)`.
    fn prepare_sema_env<'a>(
        &self,
        doc: &OpenDoc,
        fs: Option<&'a dyn FsPort>,
    ) -> (SemaConfig, LspOverlayFs<'a>) {
        let overlay = InMemoryFs::new();
        let mut inc_dirs = self.include_dirs.clone();
        for d in &self.discovered_dirs {
            push_unique_path(&mut inc_dirs, d.clone());
        }
        if let Some(parent) = doc.path.parent()
            && !parent.as_os_str().is_empty()
        {
            push_unique_path(&mut inc_dirs, parent.to_path_buf());
        }

        // Stage sibling .mli from open docs if open in memory, and compile open peer units into .ocmi!
        let self_mod = module_name_of_file(&doc.path);
        let mut staged_open_peers = false;
        let mut seeds = BTreeSet::new();
        scan_uppercase_tokens(&doc.text, &mut seeds);
        for peer in self.docs.values() {
            scan_uppercase_tokens(&peer.text, &mut seeds);
            if peer.uri == doc.uri {
                continue;
            }
            if peer.path == doc.path.with_extension("mli") {
                let _ = overlay.write_bytes(&peer.path, peer.text.as_bytes());
                continue;
            }
            let peer_mod = module_name_of_file(&peer.path);
            if peer_mod == self_mod {
                continue;
            }
            if let Some(cmi_bytes) = compile_open_peer_cmi(peer, &inc_dirs, fs) {
                let fname = format!("{}.ocmi", peer_mod.to_ascii_lowercase());
                let _ = overlay.write_bytes(
                    &Path::new(VIRTUAL_LSP_OPEN_DOCS_DIR).join(fname),
                    &cmi_bytes,
                );
                staged_open_peers = true;
            }
        }
        if staged_open_peers {
            inc_dirs.insert(0, PathBuf::from(VIRTUAL_LSP_OPEN_DOCS_DIR));
        }

        // Demand-stage embedded 80-unit stdlib .ocmi interfaces for any referenced Stdlib modules!
        for om in &self.open_modules {
            seeds.insert(om.clone());
        }
        let std_artifacts = demand_compile_stdlib_ocmis(&seeds);
        if !std_artifacts.is_empty() {
            let sdir = Path::new(VIRTUAL_LSP_STDLIB_DIR);
            for (fname, bytes) in std_artifacts {
                let _ = overlay.write_bytes(&sdir.join(fname), &bytes);
            }
            push_unique_path(&mut inc_dirs, sdir.to_path_buf());
        }

        let cfg = SemaConfig {
            include_dirs: inc_dirs,
            warning_filters: self.warning_filters,
            ..SemaConfig::default()
        };
        (cfg, LspOverlayFs::new(overlay, fs))
    }

    /// Builds the implicit `-open` and Dune wrapped-library alias prelude for `doc`.
    ///
    /// # Arguments
    /// * `doc` - Primary [`OpenDoc`].
    /// * `with_hole_prim` - Whether to bind `external __olang_typed_hole : unit -> 'a = "%identity"`.
    ///
    /// # Returns
    /// Prelude string ending with `# 1\n` (empty when no opens/aliases/holes are needed).
    fn build_unit_prelude(&self, doc: &OpenDoc, with_hole_prim: RecoveryHoleMode) -> String {
        let is_mli = doc.path.extension().and_then(|e| e.to_str()) == Some("mli");
        let self_mod = module_name_of_file(&doc.path);
        let mut pre = String::new();
        if !is_mli {
            for (short_m, full_m) in &self.dune_module_aliases {
                if short_m != &self_mod && full_m != &self_mod {
                    let _ = writeln!(pre, "module {short_m} = {full_m}");
                }
            }
        }
        for om in &self.open_modules {
            if om != &self_mod {
                let _ = writeln!(pre, "open! {om}");
            }
        }
        if with_hole_prim == RecoveryHoleMode::IncludeHolePrimitive && !is_mli {
            let _ = writeln!(
                pre,
                "[@@@ocaml.warning \"-26-27-32-33-34-60\"] external __olang_typed_hole : unit -> 'a = \"%identity\""
            );
        }
        if pre.is_empty() {
            pre
        } else {
            format!("# 1 \"__olang_prelude__.ml\"\n{pre}# 1\n")
        }
    }

    /// Runs `olang-sema` on `doc`, falling back to chunked broken-buffer recovery with multi-error
    /// diagnostics and trailing `Mod.` / `r.` / `obj#` synthetic hole insertion when full checking fails.
    ///
    /// # Arguments
    /// * `doc` - Open document.
    /// * `fs` - Optional [`FsPort`].
    ///
    /// # Returns
    /// [`AnalyzedBuffer`] containing the full or partial [`TypedModule`] and all diagnostics.
    fn analyze_doc_recovering(&self, doc: &OpenDoc, fs: Option<&dyn FsPort>) -> AnalyzedBuffer {
        let (cfg, overlay_fs) = self.prepare_sema_env(doc, fs);
        let is_mli = doc.path.extension().and_then(|e| e.to_str()) == Some("mli");
        let has_backing_fs = fs.is_some()
            || overlay_fs
                .overlay
                .exists(Path::new(VIRTUAL_LSP_OPEN_DOCS_DIR))
            || overlay_fs.overlay.exists(Path::new(VIRTUAL_LSP_STDLIB_DIR));
        let eff_fs: Option<&dyn FsPort> = if has_backing_fs {
            Some(&overlay_fs)
        } else {
            None
        };

        let base_prelude = self.build_unit_prelude(doc, RecoveryHoleMode::NoHolePrimitive);
        let full_src = if base_prelude.is_empty() {
            doc.text.clone()
        } else {
            format!("{base_prelude}{}", doc.text)
        };

        if let Ok(typed) = run_sema_check(is_mli, &doc.path, &full_src, &cfg, eff_fs) {
            let diagnostics = collect_sema_warning_diagnostics(&doc.text, &typed, fs.is_some());
            return AnalyzedBuffer {
                typed: Some(typed),
                diagnostics,
                raw_errors: Vec::new(),
            };
        }

        self.recover_broken_buffer(doc, is_mli, &cfg, eff_fs)
    }

    /// Incrementally elaborates top-level chunks of a broken buffer, repairing trailing member
    /// projections / missing expressions and collecting multiple syntax and semantic diagnostics.
    ///
    /// # Arguments
    /// * `doc` - Broken [`OpenDoc`].
    /// * `is_mli` - Whether `doc` is an `.mli` interface.
    /// * `cfg` - Prepared [`SemaConfig`].
    /// * `eff_fs` - Effective [`FsPort`] overlay.
    ///
    /// # Returns
    /// Recovered [`AnalyzedBuffer`].
    fn recover_broken_buffer(
        &self,
        doc: &OpenDoc,
        is_mli: bool,
        cfg: &SemaConfig,
        eff_fs: Option<&dyn FsPort>,
    ) -> AnalyzedBuffer {
        let chunks = split_top_level_sync_chunks(&doc.text);
        let mut accepted = self.build_unit_prelude(doc, RecoveryHoleMode::IncludeHolePrimitive);
        let mut diagnostics = Vec::new();
        let mut raw_errors = Vec::new();
        let mut seen_keys = BTreeSet::new();

        for chunk in &chunks {
            let candidate_raw = format!("{accepted}# {}\n{}\n", chunk.start_line_1, chunk.raw_text);
            match run_sema_check(is_mli, &doc.path, &candidate_raw, cfg, eff_fs) {
                Ok(_) => {
                    accepted = candidate_raw;
                }
                Err(err) => {
                    push_unique_diag(
                        &mut diagnostics,
                        &mut seen_keys,
                        error_to_lsp_diagnostic(&doc.text, &err),
                    );
                    raw_errors.push(err);
                    let repaired = repair_broken_chunk_text(&chunk.raw_text, is_mli);
                    if repaired != chunk.raw_text {
                        let candidate_rep =
                            format!("{accepted}# {}\n{repaired}\n", chunk.start_line_1);
                        if run_sema_check(is_mli, &doc.path, &candidate_rep, cfg, eff_fs).is_ok() {
                            accepted = candidate_rep;
                        }
                    }
                }
            }
        }

        let mut no_mli_cfg = cfg.clone();
        let _ = no_mli_cfg.warning_filters.apply_warning_spec("-70");
        let typed = run_sema_check(is_mli, &doc.path, &accepted, &no_mli_cfg, eff_fs).ok();
        if let Some(t) = &typed {
            for wdiag in collect_sema_warning_diagnostics(&doc.text, t, true) {
                push_unique_diag(&mut diagnostics, &mut seen_keys, wdiag);
            }
        }
        AnalyzedBuffer {
            typed,
            diagnostics,
            raw_errors,
        }
    }
}

/// Distinguishes `textDocument/definition` vs `textDocument/declaration` cross-file target selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GotoFlavor {
    /// Prefer `.ml` implementation definition site (`textDocument/definition`).
    Definition,
    /// Prefer `.mli` interface specification site (`textDocument/declaration`).
    Declaration,
}

/// Controls whether `__olang_typed_hole` is injected into the recovery prelude.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RecoveryHoleMode {
    /// Clean fast-path check without synthetic bindings.
    NoHolePrimitive,
    /// Recovery check binding `external __olang_typed_hole : unit -> 'a = "%identity"`.
    IncludeHolePrimitive,
}

impl LspServer {
    /// Computes `textDocument/hover` Markdown (inferred OCaml 5.5 type + `(** ... *)` docstring).
    ///
    /// Queries `SymbolTable::defs()` / `refs()`, cross-module signatures, and `expr_types` / `pat_types`
    /// directly in memory without `format_dump` string re-parsing.
    ///
    /// # Arguments
    /// * `params` - Hover request params.
    /// * `fs` - Optional [`FsPort`].
    ///
    /// # Returns
    /// LSP `Hover` JSON object or `Value::Null`.
    fn on_hover(&self, params: &Value, fs: Option<&dyn FsPort>) -> Value {
        let Some((doc, pos)) = self.extract_doc_and_pos(params) else {
            return Value::Null;
        };
        let analyzed = self.analyze_doc_recovering(doc, fs);
        let Some(typed) = &analyzed.typed else {
            return Value::Null;
        };
        let docstrings = extract_docstrings_recovering(&doc.path, &doc.text);

        if let Some((sym_name, ns, scheme_opt, range)) =
            find_symbol_occurrence_at(&doc.text, typed, pos)
        {
            let ty_text =
                scheme_opt.map_or_else(|| ns.as_str().to_owned(), |s| typed.arena.format_scheme(s));
            let kw = ns.as_str();
            let mut md = format!("```ocaml\n{kw} {sym_name} : {ty_text}\n```");
            if let Some(ds) = docstrings.get(&sym_name) {
                md.push_str("\n\n---\n\n");
                md.push_str(ds);
            }
            return json!({
                "contents": { "kind": "markdown", "value": md },
                "range": range
            });
        }

        if let Some((mod_chain, member, tok_range)) = qualified_ident_at(&doc.text, pos)
            && !mod_chain.is_empty()
            && let Some(md) = self.format_qualified_hover(typed, &mod_chain, &member, fs)
        {
            return json!({
                "contents": { "kind": "markdown", "value": md },
                "range": tok_range
            });
        }

        if let Some((ty_s, range)) = find_innermost_typed_node_at(&doc.text, typed, pos) {
            return json!({
                "contents": { "kind": "markdown", "value": format!("```ocaml\n{ty_s}\n```") },
                "range": range
            });
        }
        Value::Null
    }

    /// Formats hover Markdown (signature + cross-file docstring) for a qualified `Mod.Sub.sym` reference.
    ///
    /// # Arguments
    /// * `typed` - Elaborated [`TypedModule`].
    /// * `mod_chain` - Non-empty module path segments (`["List"]`, `["M", "Sub"]`).
    /// * `member` - Terminal identifier (`"map"`, `"t"`, or submodule name).
    /// * `fs` - Optional [`FsPort`].
    ///
    /// # Returns
    /// Formatted Markdown string, if resolved.
    fn format_qualified_hover(
        &self,
        typed: &TypedModule,
        mod_chain: &[String],
        member: &str,
        fs: Option<&dyn FsPort>,
    ) -> Option<String> {
        let body = resolve_module_chain_sig_body(typed, mod_chain)?;
        let prefix = mod_chain.join(".");
        let header = if let Some(v) = body.values.get(member) {
            format!(
                "val {prefix}.{member} : {}",
                typed.arena.format_scheme(&v.scheme)
            )
        } else if body.types.contains_key(member) {
            format!("type {prefix}.{member}")
        } else if body.modules.contains_key(member) {
            format!("module {prefix}.{member}")
        } else {
            let c = body.ctors.get(member)?;
            format!("constructor {prefix}.{member} : {}", c.owner_name)
        };
        let mut md = format!("```ocaml\n{header}\n```");
        let root_mod = mod_chain.first().map_or("", String::as_str);
        if let Some(ds) = self.lookup_external_docstring(root_mod, member, body, fs) {
            md.push_str("\n\n---\n\n");
            md.push_str(&ds);
        }
        Some(md)
    }

    /// Looks up a docstring for `member` inside `root_mod` from `body.item_docs`, open docs, `.ocmt`, or `fs`.
    ///
    /// # Arguments
    /// * `root_mod` - Root uppercase module name.
    /// * `member` - Member identifier.
    /// * `body` - Resolved [`ModuleSigBody`].
    /// * `fs` - Optional [`FsPort`].
    ///
    /// # Returns
    /// Optional docstring text.
    fn lookup_external_docstring(
        &self,
        root_mod: &str,
        member: &str,
        body: &ModuleSigBody,
        fs: Option<&dyn FsPort>,
    ) -> Option<String> {
        for ns in [
            Namespace::Value,
            Namespace::Type,
            Namespace::Module,
            Namespace::Constructor,
        ] {
            if let Some(d) = body.item_docs.get(&(ns.tag_u8(), member.to_owned()))
                && !d.trim().is_empty()
            {
                return Some(d.trim().to_owned());
            }
        }
        for peer in self.docs.values() {
            if module_name_of_file(&peer.path) == root_mod {
                let map = extract_hover_docstrings_by_name(&peer.path, &peer.text);
                if let Some(d) = map.get(member) {
                    return Some(d.clone());
                }
            }
        }
        if let Some(art) = self.load_cmt_for_module(root_mod, fs) {
            for d in &art.docstrings {
                if d.item_name.as_deref() == Some(member) && !d.body.trim().is_empty() {
                    return Some(d.body.trim().to_owned());
                }
            }
        }
        None
    }

    /// Computes `textDocument/definition` or `textDocument/declaration` across intra-file and cross-file targets.
    ///
    /// # Arguments
    /// * `params` - Request params.
    /// * `fs` - Optional [`FsPort`].
    /// * `flavor` - [`GotoFlavor`] (`Definition` prefers `.ml`; `Declaration` prefers `.mli`).
    ///
    /// # Returns
    /// LSP `Location` JSON object or `Value::Null`.
    fn on_goto(&self, params: &Value, fs: Option<&dyn FsPort>, flavor: GotoFlavor) -> Value {
        let Some((doc, pos)) = self.extract_doc_and_pos(params) else {
            return Value::Null;
        };
        let analyzed = self.analyze_doc_recovering(doc, fs);
        let Some(typed) = &analyzed.typed else {
            return Value::Null;
        };

        if let Some((def, _)) = find_symbol_def_at(&doc.text, typed, pos)
            && let Some(loc) = def
                .loc
                .as_ref()
                .filter(|l| l.file != Path::new("__olang_prelude__.ml"))
        {
            if flavor == GotoFlavor::Declaration
                && doc.path.extension().and_then(|e| e.to_str()) != Some("mli")
                && let Some(mli_loc) = self.find_sibling_mli_declaration(&doc.path, &def.name, fs)
            {
                return mli_loc;
            }
            let target_uri = if loc.file == doc.path {
                doc.uri.clone()
            } else {
                path_to_uri(&loc.file)
            };
            let target_text = self
                .read_text_for_path(&loc.file, fs)
                .unwrap_or_else(|| doc.text.clone());
            let range = logical_ident_utf16_range(
                &target_text,
                loc.line.get(),
                loc.column.get(),
                &def.name,
            );
            return json!({ "uri": target_uri, "range": range });
        }

        if let Some((mod_chain, member, _)) = qualified_ident_at(&doc.text, pos) {
            if let Some(root_mod) = mod_chain.first() {
                if let Some(loc_val) = self.resolve_external_member_location(
                    root_mod,
                    Some(member.as_str()),
                    flavor,
                    fs,
                ) {
                    return loc_val;
                }
            } else if member
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_uppercase())
                && let Some(loc_val) =
                    self.resolve_external_member_location(&member, None, flavor, fs)
            {
                return loc_val;
            } else {
                for om in self.open_modules.iter().rev() {
                    if let Some(loc_val) =
                        self.resolve_external_member_location(om, Some(member.as_str()), flavor, fs)
                    {
                        return loc_val;
                    }
                }
            }
        }
        Value::Null
    }

    /// Computes `textDocument/typeDefinition`, jumping to the `type` declaration of the symbol or expression at `pos`.
    ///
    /// # Arguments
    /// * `params` - Request params.
    /// * `fs` - Optional [`FsPort`].
    ///
    /// # Returns
    /// LSP `Location` JSON object or `Value::Null`.
    fn on_type_definition(&self, params: &Value, fs: Option<&dyn FsPort>) -> Value {
        let Some((doc, pos)) = self.extract_doc_and_pos(params) else {
            return Value::Null;
        };
        let analyzed = self.analyze_doc_recovering(doc, fs);
        let Some(typed) = &analyzed.typed else {
            return Value::Null;
        };

        let ty_opt = find_symbol_occurrence_at(&doc.text, typed, pos)
            .and_then(|(name, ns, sch, _)| {
                sch.map(|s| s.body).or_else(|| {
                    (ns == Namespace::Label)
                        .then(|| typed.sig_body.fields.get(&name).map(|f| f.field_ty))
                        .flatten()
                })
            })
            .or_else(|| find_innermost_type_id_at(&doc.text, typed, pos));
        let Some(ty_id) = ty_opt else {
            return Value::Null;
        };
        let Some((constr_stamp, type_path)) = extract_nominal_type_target(&typed.arena, ty_id)
        else {
            return Value::Null;
        };

        if let Some((mod_part, tname)) = type_path.rsplit_once('.') {
            let root_mod = mod_part.split('.').next().unwrap_or(mod_part);
            if root_mod != typed.unit_name
                && let Some(loc_val) = self.resolve_external_member_location(
                    root_mod,
                    Some(tname),
                    GotoFlavor::Definition,
                    fs,
                )
            {
                return loc_val;
            }
            if let Some(loc_val) = find_local_type_def_location(doc, typed, tname) {
                return loc_val;
            }
        } else {
            if let Some(loc_val) = find_local_type_def_location(doc, typed, &type_path) {
                return loc_val;
            }
            for (ext_mod, &sid) in &typed.external_modules {
                if sig_id_as_structure(&typed.arena, sid)
                    .and_then(|body| body.types.get(&type_path))
                    .is_some_and(|&td_stamp| td_stamp == constr_stamp)
                    && let Some(loc_val) = self.resolve_external_member_location(
                        ext_mod,
                        Some(&type_path),
                        GotoFlavor::Definition,
                        fs,
                    )
                {
                    return loc_val;
                }
            }
        }
        Value::Null
    }

    /// Computes `textDocument/references` across the active buffer and all open workspace documents.
    ///
    /// # Arguments
    /// * `params` - `ReferenceParams` JSON value.
    /// * `fs` - Optional [`FsPort`].
    ///
    /// # Returns
    /// JSON array of UTF-16 `Location` objects.
    fn on_references(&self, params: &Value, fs: Option<&dyn FsPort>) -> Value {
        let Some((doc, pos)) = self.extract_doc_and_pos(params) else {
            return json!([]);
        };
        let include_decl = params
            .get("context")
            .and_then(|c| c.get("includeDeclaration"))
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let locations = self.collect_reference_locations(doc, pos, include_decl, fs);
        let vals: Vec<Value> = locations
            .into_iter()
            .map(|(uri, range)| json!({ "uri": uri, "range": range }))
            .collect();
        Value::Array(vals)
    }

    /// Computes `textDocument/prepareRename` validating that `pos` lands on a renamable identifier.
    ///
    /// # Arguments
    /// * `params` - `TextDocumentPositionParams` JSON value.
    /// * `fs` - Optional [`FsPort`].
    ///
    /// # Returns
    /// `{ "range": ..., "placeholder": ... }` or `Value::Null`.
    fn on_prepare_rename(&self, params: &Value, fs: Option<&dyn FsPort>) -> Value {
        let Some((doc, pos)) = self.extract_doc_and_pos(params) else {
            return Value::Null;
        };
        let analyzed = self.analyze_doc_recovering(doc, fs);
        if let Some(typed) = &analyzed.typed
            && let Some((name, _, _, range)) = find_symbol_occurrence_at(&doc.text, typed, pos)
            && is_valid_rename_ident(&name)
        {
            return json!({ "range": range, "placeholder": name });
        }
        if let Some((mod_chain, member, range)) = qualified_ident_at(&doc.text, pos)
            && !mod_chain.is_empty()
            && is_valid_rename_ident(&member)
            && mod_chain.first().is_some_and(|m| {
                self.docs
                    .values()
                    .any(|d| module_name_of_file(&d.path) == *m)
            })
        {
            return json!({ "range": range, "placeholder": member });
        }
        Value::Null
    }

    /// Computes `textDocument/rename` returning a multi-file `WorkspaceEdit` across open workspace files.
    ///
    /// # Arguments
    /// * `params` - `RenameParams` JSON value.
    /// * `fs` - Optional [`FsPort`].
    ///
    /// # Returns
    /// LSP `WorkspaceEdit` `{ "changes": { uri: [TextEdit...] } }` or `Value::Null`.
    fn on_rename(&self, params: &Value, fs: Option<&dyn FsPort>) -> Value {
        let Some((doc, pos)) = self.extract_doc_and_pos(params) else {
            return Value::Null;
        };
        let new_name = params
            .get("newName")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        if !is_valid_rename_ident(new_name) {
            return Value::Null;
        }
        let locations = self.collect_reference_locations(doc, pos, true, fs);
        if locations.is_empty() {
            return Value::Null;
        }
        let mut grouped: BTreeMap<String, Vec<Value>> = BTreeMap::new();
        for (uri, range) in locations {
            grouped
                .entry(uri)
                .or_default()
                .push(json!({ "range": range, "newText": new_name }));
        }
        let changes: serde_json::Map<String, Value> = grouped
            .into_iter()
            .map(|(k, v)| (k, Value::Array(v)))
            .collect();
        json!({ "changes": Value::Object(changes) })
    }

    /// Computes `textDocument/completion` across `Mod.Sub.`, record `r.`, object `obj#`, and lexical scopes.
    ///
    /// # Arguments
    /// * `params` - `CompletionParams` JSON value.
    /// * `fs` - Optional [`FsPort`].
    ///
    /// # Returns
    /// JSON array of LSP `CompletionItem`s.
    fn on_completion(&self, params: &Value, fs: Option<&dyn FsPort>) -> Value {
        let Some((doc, pos)) = self.extract_doc_and_pos(params) else {
            return json!([]);
        };
        let trigger = extract_completion_trigger(&doc.text, pos);
        let analyzed = self.analyze_doc_recovering(doc, fs);
        let mut seen: BTreeMap<String, (u8, String)> = BTreeMap::new();

        if let Some(typed) = &analyzed.typed {
            match &trigger {
                CompletionTrigger::ModuleMember { mod_chain, .. } => {
                    collect_module_chain_completions(typed, mod_chain, &mut seen);
                }
                CompletionTrigger::RecordField { receiver, .. } => {
                    collect_record_field_completions(&doc.text, typed, pos, receiver, &mut seen);
                }
                CompletionTrigger::ObjectMethod { receiver, .. } => {
                    collect_object_method_completions(&doc.text, typed, pos, receiver, &mut seen);
                }
                CompletionTrigger::Unqualified { .. } => {
                    collect_scope_and_top_completions(&doc.text, typed, pos, &mut seen);
                }
            }
        }

        let prefix = trigger.prefix();
        let mut items = Vec::new();
        for (label, (kind_num, detail)) in seen {
            if !is_synthetic_recovery_ident(&label) && label.starts_with(prefix) {
                items.push(json!({
                    "label": label,
                    "kind": kind_num,
                    "detail": detail
                }));
            }
        }
        Value::Array(items)
    }

    /// Computes `textDocument/signatureHelp` for the active function call and parameter index around `pos`.
    ///
    /// # Arguments
    /// * `params` - `SignatureHelpParams` JSON value.
    /// * `fs` - Optional [`FsPort`].
    ///
    /// # Returns
    /// LSP `SignatureHelp` JSON object or `Value::Null`.
    fn on_signature_help(&self, params: &Value, fs: Option<&dyn FsPort>) -> Value {
        let Some((doc, pos)) = self.extract_doc_and_pos(params) else {
            return Value::Null;
        };
        let cursor_byte = utf16_position_to_byte_offset(&doc.text, pos);
        let Some(call_site) = detect_active_call_site(&doc.text, cursor_byte) else {
            return Value::Null;
        };
        let analyzed = self.analyze_doc_recovering(doc, fs);
        let Some(typed) = &analyzed.typed else {
            return Value::Null;
        };
        let Some(fn_ty_str) = lookup_callee_type_string(&doc.text, typed, pos, &call_site.callee)
        else {
            return Value::Null;
        };
        let arrow_parts = split_top_level_arrow_params(&fn_ty_str);
        if arrow_parts.len() < 2 {
            return Value::Null;
        }
        let param_slices = arrow_parts
            .get(..arrow_parts.len().saturating_sub(1))
            .unwrap_or(&[]);
        let active_idx = select_active_param_index(
            param_slices,
            call_site.arg_index,
            call_site.active_label.as_deref(),
        );
        let params_json: Vec<Value> = param_slices.iter().map(|p| json!({ "label": p })).collect();
        let docstrings = extract_docstrings_recovering(&doc.path, &doc.text);
        let doc_val = docstrings.get(&call_site.callee).cloned().or_else(|| {
            typed
                .sig_body
                .item_docs
                .get(&(Namespace::Value.tag_u8(), call_site.callee.clone()))
                .map(|raw| raw.trim().to_owned())
        });
        let mut sig_map = serde_json::Map::new();
        sig_map.insert(
            String::from("label"),
            Value::String(format!("val {} : {fn_ty_str}", call_site.callee)),
        );
        sig_map.insert(String::from("parameters"), Value::Array(params_json));
        if let Some(ds) = doc_val.filter(|s| !s.is_empty()) {
            sig_map.insert(
                String::from("documentation"),
                json!({ "kind": "markdown", "value": ds }),
            );
        }
        json!({
            "signatures": [Value::Object(sig_map)],
            "activeSignature": 0,
            "activeParameter": active_idx
        })
    }

    /// Computes `textDocument/inlayHint` type annotations for unannotated `let` bindings and parameters.
    ///
    /// # Arguments
    /// * `params` - `InlayHintParams` JSON value.
    /// * `fs` - Optional [`FsPort`].
    ///
    /// # Returns
    /// JSON array of LSP `InlayHint` objects.
    fn on_inlay_hint(&self, params: &Value, fs: Option<&dyn FsPort>) -> Value {
        let uri = params
            .get("textDocument")
            .and_then(|t| t.get("uri"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let Some(doc) = self.docs.get(uri) else {
            return json!([]);
        };
        let filter_range = params.get("range").and_then(parse_lsp_range_json);
        let analyzed = self.analyze_doc_recovering(doc, fs);
        let Some(typed) = &analyzed.typed else {
            return json!([]);
        };
        let Some(ast_unit) = &typed.ast_unit else {
            return json!([]);
        };
        let mut hints: Vec<(LspPosition, String)> = Vec::new();
        collect_struct_inlay_hints(
            &doc.text,
            typed,
            &ast_unit.arena,
            &ast_unit.items,
            &mut hints,
        );
        hints.sort_by_key(|a| a.0);
        hints.dedup();
        let out: Vec<Value> = hints
            .into_iter()
            .filter(|(pos, _)| filter_range.is_none_or(|r| *pos >= r.start && *pos <= r.end))
            .map(|(pos, label)| {
                json!({
                    "position": pos,
                    "label": label,
                    "kind": 1,
                    "paddingLeft": true
                })
            })
            .collect();
        Value::Array(out)
    }

    /// Computes `textDocument/documentSymbol` entries (with type-checked `olang-doc` signatures & nested children).
    ///
    /// # Arguments
    /// * `params` - `DocumentSymbolParams` JSON value.
    /// * `fs` - Optional [`FsPort`].
    ///
    /// # Returns
    /// JSON array of LSP `DocumentSymbol` objects.
    fn on_document_symbol(&self, params: &Value, fs: Option<&dyn FsPort>) -> Value {
        let uri = params
            .get("textDocument")
            .and_then(|t| t.get("uri"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let Some(doc) = self.docs.get(uri) else {
            return json!([]);
        };
        let (cfg, overlay) = self.prepare_sema_env(doc, fs);
        if let Ok(doc_mod) = crate::doc_gen::extract_module_docs_with_sema(
            &doc.path,
            &doc.text,
            &cfg,
            Some(&overlay),
        ) {
            return Value::Array(
                doc_mod
                    .items
                    .iter()
                    .map(|item| doc_item_to_lsp_symbol(&doc.text, item))
                    .collect(),
            );
        }
        let recovered_items = extract_recovering_doc_symbols(&doc.path, &doc.text);
        if !recovered_items.is_empty() {
            return Value::Array(recovered_items);
        }
        let analyzed = self.analyze_doc_recovering(doc, fs);
        let Some(typed) = &analyzed.typed else {
            return json!([]);
        };
        let mut syms = Vec::new();
        for (def, loc) in typed
            .symbols
            .defs()
            .iter()
            .filter(|d| !is_synthetic_recovery_ident(&d.name))
            .filter_map(|d| d.loc.as_ref().map(|l| (d, l)))
        {
            let r =
                logical_ident_utf16_range(&doc.text, loc.line.get(), loc.column.get(), &def.name);
            let detail = def
                .scheme
                .as_ref()
                .map_or_default(|s| typed.arena.format_scheme(s));
            syms.push(json!({
                "name": def.name,
                "detail": detail,
                "kind": namespace_to_symbol_kind(def.namespace),
                "range": r,
                "selectionRange": r
            }));
        }
        Value::Array(syms)
    }

    /// Computes `workspace/symbol` fuzzy/substring matches across open buffers and workspace `.ocmt`/`.ocmi` units.
    ///
    /// # Arguments
    /// * `params` - `WorkspaceSymbolParams` JSON value.
    /// * `fs` - Optional [`FsPort`].
    ///
    /// # Returns
    /// JSON array of LSP `SymbolInformation` objects.
    fn on_workspace_symbol(&self, params: &Value, fs: Option<&dyn FsPort>) -> Value {
        let query = params
            .get("query")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        let mut results = Vec::new();
        let mut seen_keys = BTreeSet::new();

        for doc in self.docs.values() {
            let analyzed = self.analyze_doc_recovering(doc, fs);
            if let Some(typed) = &analyzed.typed {
                for (def, loc) in typed
                    .symbols
                    .defs()
                    .iter()
                    .filter_map(|d| d.loc.as_ref().map(|l| (d, l)))
                {
                    if is_synthetic_recovery_ident(&def.name)
                        || !fuzzy_or_substring_match(&def.name, query)
                    {
                        continue;
                    }
                    let range = logical_ident_utf16_range(
                        &doc.text,
                        loc.line.get(),
                        loc.column.get(),
                        &def.name,
                    );
                    let key = (doc.uri.clone(), def.name.clone(), loc.line.get());
                    if seen_keys.insert(key) {
                        results.push(json!({
                            "name": def.name,
                            "kind": namespace_to_symbol_kind(def.namespace),
                            "containerName": typed.unit_name,
                            "location": { "uri": doc.uri, "range": range }
                        }));
                    }
                }
            }
        }
        self.collect_artifact_workspace_symbols(query, fs, &mut seen_keys, &mut results);
        Value::Array(results)
    }

    /// Computes `textDocument/semanticTokens/full` delta-encoded UTF-16 tokens.
    ///
    /// # Arguments
    /// * `params` - `SemanticTokensParams` JSON value.
    /// * `fs` - Optional [`FsPort`].
    ///
    /// # Returns
    /// `{ "data": [u32...] }` JSON object.
    fn on_semantic_tokens_full(&self, params: &Value, fs: Option<&dyn FsPort>) -> Value {
        let uri = params
            .get("textDocument")
            .and_then(|t| t.get("uri"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let Some(doc) = self.docs.get(uri) else {
            return json!({ "data": [] });
        };
        let analyzed = self.analyze_doc_recovering(doc, fs);
        let data = encode_semantic_tokens_utf16(doc, analyzed.typed.as_ref());
        json!({ "data": data })
    }

    /// Computes `textDocument/codeAction` quickfixes and Merlin refactorings.
    ///
    /// 1. Insert missing `match` arms from `W8` counterexample warnings,
    /// 2. Case-split / `destruct` a variable of variant / `bool` / `option` / `list` / `result` type,
    /// 3. Qualify or `open` an unbound identifier found in workspace or 80-unit `stdlib` `.cmi`s,
    /// 4. Fill `_` / typed hole with type-compatible in-scope bindings or default constructors.
    ///
    /// # Arguments
    /// * `params` - `CodeActionParams` JSON value.
    /// * `fs` - Optional [`FsPort`].
    ///
    /// # Returns
    /// JSON array of LSP `CodeAction` objects.
    fn on_code_action(&self, params: &Value, fs: Option<&dyn FsPort>) -> Value {
        let uri = params
            .get("textDocument")
            .and_then(|t| t.get("uri"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let Some(doc) = self.docs.get(uri) else {
            return json!([]);
        };
        let Some(req_range) = params.get("range").and_then(parse_lsp_range_json) else {
            return json!([]);
        };
        let analyzed = self.analyze_doc_recovering(doc, fs);
        let mut actions = Vec::new();
        collect_w8_missing_arm_actions(doc, req_range, &analyzed, &mut actions);
        collect_destruct_variable_actions(doc, req_range, analyzed.typed.as_ref(), &mut actions);
        self.collect_unbound_import_actions(doc, req_range, &analyzed, fs, &mut actions);
        collect_typed_hole_fill_actions(doc, req_range, analyzed.typed.as_ref(), &mut actions);
        Value::Array(actions)
    }

    /// Computes `textDocument/formatting` full-document `TextEdit` via `olang-fmt` in UTF-16 coordinates.
    ///
    /// # Arguments
    /// * `params` - Formatting request params.
    ///
    /// # Returns
    /// JSON array of `TextEdit`s (empty when already formatted or on syntax error).
    fn on_formatting(&self, params: &Value) -> Value {
        let uri = params
            .get("textDocument")
            .and_then(|t| t.get("uri"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let Some(doc) = self.docs.get(uri) else {
            return json!([]);
        };
        let Ok(formatted) = format_ocaml_buffer(&doc.path, &doc.text) else {
            return json!([]);
        };
        if formatted == doc.text {
            return json!([]);
        }
        let end_pos = byte_offset_to_utf16_position(&doc.text, doc.text.len());
        json!([{
            "range": {
                "start": { "line": 0, "character": 0 },
                "end": { "line": end_pos.line.saturating_add(1), "character": 0 }
            },
            "newText": formatted
        }])
    }

    /// Extracts `(&OpenDoc, LspPosition)` from `TextDocumentPositionParams`.
    ///
    /// # Arguments
    /// * `params` - RPC `params`.
    ///
    /// # Returns
    /// `Some((&OpenDoc, LspPosition))` if valid.
    fn extract_doc_and_pos(&self, params: &Value) -> Option<(&OpenDoc, LspPosition)> {
        let uri = params
            .get("textDocument")
            .and_then(|t| t.get("uri"))
            .and_then(Value::as_str)?;
        let doc = self.docs.get(uri)?;
        let p = params.get("position")?;
        let line = usize::try_from(p.get("line").and_then(Value::as_u64)?).unwrap_or(usize::MAX);
        let character =
            usize::try_from(p.get("character").and_then(Value::as_u64)?).unwrap_or(usize::MAX);
        Some((doc, LspPosition { line, character }))
    }
}

impl LspServer {
    /// Reads source text for `path` from open documents first, then `fs`.
    ///
    /// # Arguments
    /// * `path` - Target file path.
    /// * `fs` - Optional [`FsPort`].
    ///
    /// # Returns
    /// `Some(text)` if available.
    fn read_text_for_path(&self, path: &Path, fs: Option<&dyn FsPort>) -> Option<String> {
        for d in self.docs.values() {
            if d.path == path {
                return Some(d.text.clone());
            }
        }
        fs.and_then(|f| f.read_to_string(path).ok())
    }

    /// Loads and decodes a `.cmt` / `.ocmt` [`CompiledTypedArtifact`] for `module_name`, if indexed.
    ///
    /// # Arguments
    /// * `module_name` - Capitalized OCaml module name.
    /// * `fs` - Optional [`FsPort`].
    ///
    /// # Returns
    /// Decoded [`CompiledTypedArtifact`], if present and valid.
    fn load_cmt_for_module(
        &self,
        module_name: &str,
        fs: Option<&dyn FsPort>,
    ) -> Option<CompiledTypedArtifact> {
        let fs_port = fs?;
        let cmt_path = self.cmt_artifacts.get(module_name)?;
        let bytes = fs_port.read_bytes(cmt_path).ok()?;
        CompiledTypedArtifact::decode_bytes(cmt_path, &bytes).ok()
    }

    /// Locates the declaration of `sym_name` inside the sibling `.mli` of `impl_path`, if present.
    ///
    /// # Arguments
    /// * `impl_path` - `.ml` file path.
    /// * `sym_name` - Exported declaration name.
    /// * `fs` - Optional [`FsPort`].
    ///
    /// # Returns
    /// LSP `Location` JSON value if found in sibling `.mli`.
    fn find_sibling_mli_declaration(
        &self,
        impl_path: &Path,
        sym_name: &str,
        fs: Option<&dyn FsPort>,
    ) -> Option<Value> {
        let mli_path = impl_path.with_extension("mli");
        let mli_text = self.read_text_for_path(&mli_path, fs)?;
        let range = find_decl_range_in_source(&mli_path, &mli_text, Some(sym_name))?;
        let uri = self
            .docs
            .values()
            .find(|d| d.path == mli_path)
            .map_or_else(|| path_to_uri(&mli_path), |d| d.uri.clone());
        Some(json!({ "uri": uri, "range": range }))
    }

    /// Resolves `root_mod` (and optional `member`) across open docs, `.ocmt` v2 artifacts, and `fs` `.ml`/`.mli` files.
    ///
    /// # Arguments
    /// * `root_mod` - Capitalized root module name (`"Helper"`, `"Foo"`).
    /// * `member` - Optional member identifier (`Some("scale")`, `None` for module jump).
    /// * `flavor` - [`GotoFlavor`] (`Definition` prefers `.ml`; `Declaration` prefers `.mli`).
    /// * `fs` - Optional [`FsPort`].
    ///
    /// # Returns
    /// LSP `Location` JSON object, if resolved.
    fn resolve_external_member_location(
        &self,
        root_mod: &str,
        member: Option<&str>,
        flavor: GotoFlavor,
        fs: Option<&dyn FsPort>,
    ) -> Option<Value> {
        let ext_order = match flavor {
            GotoFlavor::Definition => ["ml", "mli"],
            GotoFlavor::Declaration => ["mli", "ml"],
        };
        let target_mods = self.candidate_module_names(root_mod);

        for ext in ext_order {
            for doc in self.docs.values() {
                if doc.path.extension().and_then(|e| e.to_str()) == Some(ext)
                    && target_mods.contains(&module_name_of_file(&doc.path))
                    && let Some(range) = find_decl_range_in_source(&doc.path, &doc.text, member)
                {
                    return Some(json!({ "uri": doc.uri, "range": range }));
                }
            }
        }

        for mname in &target_mods {
            if let Some(art) = self.load_cmt_for_module(mname, fs)
                && let Some(loc_val) = self.location_from_cmt_artifact(&art, member, flavor, fs)
            {
                return Some(loc_val);
            }
        }

        if let Some(fs_port) = fs {
            for ext in ext_order {
                for cand_path in self.candidate_source_paths(&target_mods, ext) {
                    if fs_port.exists(&cand_path)
                        && let Ok(src) = fs_port.read_to_string(&cand_path)
                        && let Some(range) = find_decl_range_in_source(&cand_path, &src, member)
                    {
                        return Some(json!({
                            "uri": path_to_uri(&cand_path),
                            "range": range
                        }));
                    }
                }
            }
        }
        None
    }

    /// Expands `root_mod` with any Dune wrapped-library full module names (`"Foo"` -> `["Foo", "Mylib__Foo"]`).
    ///
    /// # Arguments
    /// * `root_mod` - Requested uppercase module name.
    ///
    /// # Returns
    /// Ordered candidate module names.
    fn candidate_module_names(&self, root_mod: &str) -> Vec<String> {
        let mut names = vec![root_mod.to_owned()];
        for (short_m, full_m) in &self.dune_module_aliases {
            if short_m == root_mod {
                names.push(full_m.clone());
            }
        }
        names
    }

    /// Generates candidate `.ml` or `.mli` paths across `include_dirs`, `discovered_dirs`, `source_dirs`, and `workspace_roots`.
    ///
    /// # Arguments
    /// * `mod_names` - Candidate module names.
    /// * `ext` - `"ml"` or `"mli"`.
    ///
    /// # Returns
    /// Candidate [`PathBuf`] vector.
    fn candidate_source_paths(&self, mod_names: &[String], ext: &str) -> Vec<PathBuf> {
        let mut dirs = Vec::new();
        for d in self
            .source_dirs
            .iter()
            .chain(&self.include_dirs)
            .chain(&self.discovered_dirs)
            .chain(&self.workspace_roots)
        {
            push_unique_path(&mut dirs, d.clone());
        }
        let mut out = Vec::new();
        for dir in &dirs {
            for mname in mod_names {
                let lower = mname.to_ascii_lowercase();
                let uncap = uncapitalize_ascii(mname);
                out.push(dir.join(format!("{uncap}.{ext}")));
                if lower != uncap {
                    out.push(dir.join(format!("{lower}.{ext}")));
                }
            }
        }
        out
    }

    /// Extracts an LSP `Location` from a decoded `.cmt` / `.ocmt` [`CompiledTypedArtifact`].
    ///
    /// # Arguments
    /// * `art` - Decoded [`CompiledTypedArtifact`].
    /// * `member` - Optional member identifier (`None` selects line 0 of `art.source_path`).
    /// * `flavor` - [`GotoFlavor`].
    /// * `fs` - Optional [`FsPort`].
    ///
    /// # Returns
    /// LSP `Location` JSON value, if matched.
    fn location_from_cmt_artifact(
        &self,
        art: &CompiledTypedArtifact,
        member: Option<&str>,
        flavor: GotoFlavor,
        fs: Option<&dyn FsPort>,
    ) -> Option<Value> {
        let base_path = PathBuf::from(&art.source_path);
        if flavor == GotoFlavor::Declaration {
            let mli_p = base_path.with_extension("mli");
            if let Some(mli_txt) = self.read_text_for_path(&mli_p, fs)
                && let Some(r) = find_decl_range_in_source(&mli_p, &mli_txt, member)
            {
                return Some(json!({ "uri": path_to_uri(&mli_p), "range": r }));
            }
        }
        let Some(sym_name) = member else {
            return Some(json!({
                "uri": path_to_uri(&base_path),
                "range": LspRange::default()
            }));
        };
        let occ = art.symbols.iter().find(|s| s.name == sym_name)?;
        let def_path = PathBuf::from(&occ.def_file);
        let txt = self.read_text_for_path(&def_path, fs).unwrap_or_default();
        let ln = usize::try_from(occ.def_line).unwrap_or(1);
        let cl = usize::try_from(occ.def_col).unwrap_or(1);
        let range = logical_ident_utf16_range(&txt, ln, cl, &occ.name);
        Some(json!({ "uri": path_to_uri(&def_path), "range": range }))
    }

    /// Collects deduplicated `(uri, LspRange)` reference sites across `doc` and all open workspace files.
    ///
    /// # Arguments
    /// * `doc` - Active [`OpenDoc`].
    /// * `pos` - Cursor [`LspPosition`].
    /// * `include_decl` - Whether to include the target definition site(s).
    /// * `fs` - Optional [`FsPort`].
    ///
    /// # Returns
    /// Ordered deduplicated `(uri, LspRange)` pairs.
    fn collect_reference_locations(
        &self,
        doc: &OpenDoc,
        pos: LspPosition,
        include_decl: bool,
        fs: Option<&dyn FsPort>,
    ) -> Vec<(String, LspRange)> {
        let mut out: BTreeSet<(String, LspRange)> = BTreeSet::new();
        let analyzed = self.analyze_doc_recovering(doc, fs);
        if let Some(typed) = &analyzed.typed
            && let Some((def, _)) = find_symbol_def_at(&doc.text, typed, pos)
        {
            let def_id = def.id;
            if include_decl {
                let decl_range = def.loc.as_ref().map_or_default(|loc| {
                    logical_ident_utf16_range(
                        &doc.text,
                        loc.line.get(),
                        loc.column.get(),
                        &def.name,
                    )
                });
                out.insert((doc.uri.clone(), decl_range));
                let companion_uri = switch_impl_intf_uri(&doc.uri);
                if let Some(comp_doc) = self.docs.get(&companion_uri)
                    && let Some(r) =
                        find_decl_range_in_source(&comp_doc.path, &comp_doc.text, Some(&def.name))
                {
                    out.insert((comp_doc.uri.clone(), r));
                }
            }
            for r in typed.symbols.refs() {
                if r.def_id == def_id {
                    out.insert((
                        doc.uri.clone(),
                        logical_ident_utf16_range(
                            &doc.text,
                            r.use_loc.line.get(),
                            r.use_loc.column.get(),
                            &r.name,
                        ),
                    ));
                }
            }
            let is_exported = is_top_level_exported(&typed.sig_body, def.namespace, &def.name);
            if is_exported {
                self.collect_cross_doc_qualified_refs(
                    &typed.unit_name,
                    &def.name,
                    &doc.uri,
                    &mut out,
                );
            }
            return out.into_iter().collect();
        }

        if let Some((mod_chain, member, _)) = qualified_ident_at(&doc.text, pos)
            && let Some(root_mod) = mod_chain.first()
        {
            self.collect_peer_def_references(root_mod, &member, include_decl, fs, &mut out);
            self.collect_cross_doc_qualified_refs(root_mod, &member, "", &mut out);
        }
        out.into_iter().collect()
    }

    /// Collects intra-module definitions and references for `member` inside any open peer matching `root_mod`.
    ///
    /// # Arguments
    /// * `root_mod` - Capitalized module name.
    /// * `member` - Target member identifier.
    /// * `include_decl` - Whether to include the target definition site.
    /// * `fs` - Optional [`FsPort`].
    /// * `out` - Destination `(uri, LspRange)` set.
    fn collect_peer_def_references(
        &self,
        root_mod: &str,
        member: &str,
        include_decl: bool,
        fs: Option<&dyn FsPort>,
        out: &mut BTreeSet<(String, LspRange)>,
    ) {
        for peer in self.docs.values() {
            if module_name_of_file(&peer.path) != root_mod {
                continue;
            }
            let peer_an = self.analyze_doc_recovering(peer, fs);
            let Some(ptyped) = &peer_an.typed else {
                continue;
            };
            for (pdef, ploc) in ptyped
                .symbols
                .defs()
                .iter()
                .filter_map(|d| d.loc.as_ref().map(|l| (d, l)))
            {
                if pdef.name == member {
                    if include_decl {
                        out.insert((
                            peer.uri.clone(),
                            logical_ident_utf16_range(
                                &peer.text,
                                ploc.line.get(),
                                ploc.column.get(),
                                &pdef.name,
                            ),
                        ));
                    }
                    for pr in ptyped.symbols.refs() {
                        if pr.def_id == pdef.id {
                            out.insert((
                                peer.uri.clone(),
                                logical_ident_utf16_range(
                                    &peer.text,
                                    pr.use_loc.line.get(),
                                    pr.use_loc.column.get(),
                                    &pr.name,
                                ),
                            ));
                        }
                    }
                }
            }
        }
    }

    /// Scans open workspace buffers for `<mod_name>.<sym_name>` references (token-aware, skipping comments/strings).
    ///
    /// # Arguments
    /// * `mod_name` - Qualifying module name (`"Helper"`).
    /// * `sym_name` - Member identifier (`"scale"`).
    /// * `skip_uri` - URI already covered by intra-file `SymbolTable` scan.
    /// * `out` - Destination `(uri, LspRange)` set.
    fn collect_cross_doc_qualified_refs(
        &self,
        mod_name: &str,
        sym_name: &str,
        skip_uri: &str,
        out: &mut BTreeSet<(String, LspRange)>,
    ) {
        for peer in self.docs.values() {
            if peer.uri == skip_uri || module_name_of_file(&peer.path) == mod_name {
                continue;
            }
            for range in
                find_qualified_token_occurrences(&peer.path, &peer.text, mod_name, sym_name)
            {
                out.insert((peer.uri.clone(), range));
            }
        }
    }

    /// Appends `workspace/symbol` matches from discovered `.ocmt` and `.ocmi`/`.cmi` artifacts.
    ///
    /// # Arguments
    /// * `query` - Workspace symbol query string.
    /// * `fs` - Optional [`FsPort`].
    /// * `seen_keys` - Deduplication set `(uri, name, line)`.
    /// * `results` - Output JSON `SymbolInformation` list.
    fn collect_artifact_workspace_symbols(
        &self,
        query: &str,
        fs: Option<&dyn FsPort>,
        seen_keys: &mut BTreeSet<(String, String, usize)>,
        results: &mut Vec<Value>,
    ) {
        let Some(fs_port) = fs else {
            return;
        };
        for mname in self.cmt_artifacts.keys() {
            if let Some(art) = self.load_cmt_for_module(mname, fs) {
                let uri = path_to_uri(Path::new(&art.source_path));
                for sym in &art.symbols {
                    if !fuzzy_or_substring_match(&sym.name, query) {
                        continue;
                    }
                    let ln = usize::try_from(sym.def_line).unwrap_or(1);
                    let cl = usize::try_from(sym.def_col).unwrap_or(1);
                    let key = (uri.clone(), sym.name.clone(), ln);
                    if seen_keys.insert(key) {
                        results.push(json!({
                            "name": sym.name,
                            "kind": ns_str_to_symbol_kind(&sym.namespace),
                            "containerName": art.unit_name,
                            "location": {
                                "uri": uri,
                                "range": logical_ident_utf16_range("", ln, cl, &sym.name)
                            }
                        }));
                    }
                }
            }
        }
        for dir in self.include_dirs.iter().chain(&self.discovered_dirs) {
            if !fs_port.exists(dir) {
                continue;
            }
            let files = fs_port.list_files_recursive(dir).unwrap_or_default();
            for fpath in files {
                if !matches!(
                    fpath.extension().and_then(|e| e.to_str()),
                    Some("ocmi" | "cmi")
                ) {
                    continue;
                }
                let mname = module_name_from_path(&fpath);
                if fuzzy_or_substring_match(&mname, query) {
                    let uri = path_to_uri(&fpath);
                    if seen_keys.insert((uri.clone(), mname.clone(), 0)) {
                        results.push(json!({
                            "name": mname,
                            "kind": 2,
                            "location": { "uri": uri, "range": LspRange::default() }
                        }));
                    }
                }
            }
        }
    }

    /// Collects `"quickfix"` code actions qualifying (`Mod.sym`) or importing (`open Mod`) unbound identifiers.
    ///
    /// # Arguments
    /// * `doc` - Active [`OpenDoc`].
    /// * `req_range` - Requested [`LspRange`].
    /// * `analyzed` - [`AnalyzedBuffer`].
    /// * `fs` - Optional [`FsPort`].
    /// * `actions` - Destination `CodeAction` array.
    fn collect_unbound_import_actions(
        &self,
        doc: &OpenDoc,
        req_range: LspRange,
        analyzed: &AnalyzedBuffer,
        fs: Option<&dyn FsPort>,
        actions: &mut Vec<Value>,
    ) {
        let mut unbound_targets: Vec<(String, LspRange)> = Vec::new();
        for err in &analyzed.raw_errors {
            if let OlangError::NameResolution {
                line,
                column,
                symbol,
                ..
            } = err
            {
                let erange = logical_ident_utf16_range(&doc.text, *line, *column, symbol);
                if ranges_overlap(erange, req_range) {
                    let short = symbol.rsplit_once('.').map_or(symbol.as_str(), |(_, s)| s);
                    unbound_targets.push((short.to_owned(), erange));
                }
            }
        }
        if unbound_targets.is_empty()
            && let Some((_, member, trange)) = qualified_ident_at(&doc.text, req_range.start)
            && analyzed
                .diagnostics
                .iter()
                .any(|d| d.severity == 1 && ranges_overlap(d.range, req_range))
        {
            unbound_targets.push((member, trange));
        }
        if unbound_targets.is_empty() {
            return;
        }
        let candidate_map = self.index_available_module_exports(analyzed.typed.as_ref(), fs);
        for (sym, sym_range) in unbound_targets {
            let Some(mods) = candidate_map.get(&sym) else {
                continue;
            };
            for mname in mods.iter().take(4) {
                let qual_title = format!("Qualify as '{mname}.{sym}'");
                let mut q_changes = serde_json::Map::new();
                q_changes.insert(
                    doc.uri.clone(),
                    json!([{ "range": sym_range, "newText": format!("{mname}.{sym}") }]),
                );
                actions.push(json!({
                    "title": qual_title,
                    "kind": "quickfix",
                    "edit": { "changes": Value::Object(q_changes) }
                }));

                let open_title = format!("Add 'open {mname}' at top of file");
                let mut o_changes = serde_json::Map::new();
                o_changes.insert(
                    doc.uri.clone(),
                    json!([{
                        "range": LspRange::default(),
                        "newText": format!("open {mname}\n")
                    }]),
                );
                actions.push(json!({
                    "title": open_title,
                    "kind": "quickfix",
                    "edit": { "changes": Value::Object(o_changes) }
                }));
            }
        }
    }

    /// Indexes exported value/type/constructor identifiers across workspace modules and embedded `stdlib`.
    ///
    /// # Arguments
    /// * `typed_opt` - Optional elaborated [`TypedModule`].
    /// * `fs` - Optional [`FsPort`].
    ///
    /// # Returns
    /// Map `exported_ident -> sorted Vec<ModuleName>`.
    fn index_available_module_exports(
        &self,
        typed_opt: Option<&TypedModule>,
        fs: Option<&dyn FsPort>,
    ) -> BTreeMap<String, Vec<String>> {
        let mut map: BTreeMap<String, Vec<String>> = BTreeMap::new();
        if let Some(typed) = typed_opt {
            for (mname, &sid) in &typed.external_modules {
                let _ = sig_id_as_structure(&typed.arena, sid)
                    .map(|body| record_sig_exports_into_map(mname, body, &mut map));
            }
        }
        for peer in self.docs.values() {
            let mname = module_name_of_file(&peer.path);
            if let Ok(dmod) = extract_module_docs(&peer.path, &peer.text) {
                for it in dmod.items {
                    push_export_mod(&mut map, &it.name, &mname);
                }
            }
        }
        if let Some(fs_port) = fs {
            for dir in self.include_dirs.iter().chain(&self.discovered_dirs) {
                if !fs_port.exists(dir) {
                    continue;
                }
                for fpath in fs_port.list_files_recursive(dir).unwrap_or_default() {
                    if matches!(
                        fpath.extension().and_then(|e| e.to_str()),
                        Some("ocmi" | "cmi")
                    ) && let Ok(bytes) = fs_port.read_bytes(&fpath)
                        && let Ok(cmi) = CompiledInterface::decode_bytes(&fpath, &bytes)
                    {
                        scan_sig_text_exports(&cmi.module_name, &cmi.canonical_signature, &mut map);
                    }
                }
            }
        }
        for unit in &LSP_STDLIB_UNITS {
            scan_sig_text_exports(unit.module_name, unit.mli_source, &mut map);
        }
        map
    }
}

/// Inserts `mod_name` under `sym_name` in `map` without duplicates.
///
/// # Arguments
/// * `map` - Export index map.
/// * `sym_name` - Exported symbol identifier.
/// * `mod_name` - Owning module name.
fn push_export_mod(map: &mut BTreeMap<String, Vec<String>>, sym_name: &str, mod_name: &str) {
    let list = map.entry(sym_name.to_owned()).or_default();
    if !list.iter().any(|m| m == mod_name) {
        list.push(mod_name.to_owned());
    }
}

/// Records all exported values, types, and constructors of `body` under `mod_name` in `map`.
///
/// # Arguments
/// * `mod_name` - Owning module name.
/// * `body` - [`ModuleSigBody`].
/// * `map` - Export index map.
fn record_sig_exports_into_map(
    mod_name: &str,
    body: &ModuleSigBody,
    map: &mut BTreeMap<String, Vec<String>>,
) {
    for k in body
        .values
        .keys()
        .chain(body.types.keys())
        .chain(body.ctors.keys())
    {
        push_export_mod(map, k, mod_name);
    }
}

/// Scans `.mli` / canonical signature lines for `val <name>`, `external <name>`, and `type <name>` exports.
///
/// # Arguments
/// * `mod_name` - Owning module name.
/// * `sig_text` - `.mli` or canonical signature text.
/// * `map` - Export index map.
fn scan_sig_text_exports(mod_name: &str, sig_text: &str, map: &mut BTreeMap<String, Vec<String>>) {
    for line in sig_text.lines() {
        let t = line.trim_start();
        let rest_opt = t
            .strip_prefix("val ")
            .or_else(|| t.strip_prefix("external "))
            .or_else(|| t.strip_prefix("exception "));
        if let Some(rest) = rest_opt {
            let ident: String = rest
                .trim_start()
                .chars()
                .take_while(|c| olang_types::compiler::is_ocaml_ident_continue(*c))
                .collect();
            if !ident.is_empty() {
                push_export_mod(map, &ident, mod_name);
            }
        }
    }
}

/// Builds the `InitializeResult` JSON advertising all Merlin-grade OCaml 5.5 LSP capabilities.
///
/// # Returns
/// `InitializeResult` JSON object.
fn build_initialize_result() -> Value {
    json!({
        "capabilities": {
            "textDocumentSync": 2,
            "hoverProvider": true,
            "definitionProvider": true,
            "declarationProvider": true,
            "typeDefinitionProvider": true,
            "referencesProvider": true,
            "renameProvider": { "prepareProvider": true },
            "completionProvider": { "triggerCharacters": [".", "#", "~", "?"] },
            "signatureHelpProvider": { "triggerCharacters": ["(", " ", "~", "?"] },
            "inlayHintProvider": true,
            "documentSymbolProvider": true,
            "workspaceSymbolProvider": true,
            "codeActionProvider": {
                "codeActionKinds": ["quickfix", "refactor.rewrite"]
            },
            "documentFormattingProvider": true,
            "semanticTokensProvider": {
                "legend": {
                    "tokenTypes": [
                        "keyword", "namespace", "type", "function", "variable",
                        "enumMember", "string", "number", "operator", "property"
                    ],
                    "tokenModifiers": ["declaration", "readonly"]
                },
                "full": true
            },
            "experimental": {
                "ocamllsp": {
                    "interfaceSpecificLangId": true,
                    "handleSwitchImplIntf": true
                }
            }
        },
        "serverInfo": { "name": "olang-lsp", "version": "0.0.2" }
    })
}

/// Handles `ocamllsp/switchImplIntf` (`["file:///.../foo.ml"]` or `{"uri": ...}` -> `["file:///.../foo.mli"]`).
///
/// # Arguments
/// * `params` - Incoming RPC params.
///
/// # Returns
/// JSON array of companion URI strings.
fn on_switch_impl_intf(params: &Value) -> Value {
    let uri_opt = params
        .as_array()
        .and_then(|arr| arr.first())
        .and_then(Value::as_str)
        .or_else(|| params.get("uri").and_then(Value::as_str))
        .or_else(|| params.as_str());
    let Some(uri) = uri_opt else {
        return json!([]);
    };
    json!([switch_impl_intf_uri(uri)])
}

/// Parses an [`LspRange`] from a JSON value `{ "start": { "line", "character" }, "end": ... }`.
///
/// # Arguments
/// * `val` - JSON range object.
///
/// # Returns
/// `Some(LspRange)` when valid.
fn parse_lsp_range_json(val: &Value) -> Option<LspRange> {
    let s = val.get("start")?;
    let e = val.get("end")?;
    let sl = usize::try_from(s.get("line")?.as_u64()?).unwrap_or(usize::MAX);
    let sc = usize::try_from(s.get("character")?.as_u64()?).unwrap_or(usize::MAX);
    let el = usize::try_from(e.get("line")?.as_u64()?).unwrap_or(usize::MAX);
    let ec = usize::try_from(e.get("character")?.as_u64()?).unwrap_or(usize::MAX);
    Some(LspRange {
        start: LspPosition {
            line: sl,
            character: sc,
        },
        end: LspPosition {
            line: el,
            character: ec,
        },
    })
}

/// Applies a single UTF-16 incremental `contentChange` (`range` -> `replacement`) in place on `text`.
///
/// # Arguments
/// * `text` - Mutable UTF-8 document text.
/// * `range` - Half-open UTF-16 [`LspRange`] to replace.
/// * `replacement` - Inserted UTF-8 text.
fn apply_utf16_incremental_edit(text: &mut String, range: LspRange, replacement: &str) {
    let start_b = utf16_position_to_byte_offset(text, range.start);
    let end_b = utf16_position_to_byte_offset(text, range.end).max(start_b);
    let prefix = text.get(..start_b).unwrap_or("").to_owned();
    let suffix = text.get(end_b..).unwrap_or("").to_owned();
    let mut updated = String::with_capacity(
        prefix
            .len()
            .saturating_add(replacement.len())
            .saturating_add(suffix.len()),
    );
    updated.push_str(&prefix);
    updated.push_str(replacement);
    updated.push_str(&suffix);
    *text = updated;
}

/// Compiles an open peer document into in-memory `.ocmi` bytes when it typechecks cleanly.
///
/// # Arguments
/// * `peer` - Peer [`OpenDoc`].
/// * `include_dirs` - Base `-I` search directories.
/// * `fs` - Optional [`FsPort`].
///
/// # Returns
/// Encoded `OLANGCMI\x01` bytes if elaboration succeeds.
fn compile_open_peer_cmi(
    peer: &OpenDoc,
    include_dirs: &[PathBuf],
    fs: Option<&dyn FsPort>,
) -> Option<Vec<u8>> {
    let mut cfg = SemaConfig {
        include_dirs: include_dirs.to_vec(),
        ..SemaConfig::default()
    };
    let _ = cfg.warning_filters.apply_warning_spec("-70");
    let is_mli = peer.path.extension().and_then(|e| e.to_str()) == Some("mli");
    let typed = run_sema_check(is_mli, &peer.path, &peer.text, &cfg, fs).ok()?;
    CompiledInterface::encode_v2_from_typed(&typed)
        .ok()
        .map(|(_, bytes)| bytes)
}

/// Dispatches `check_interface` (when `is_mli`) or `check_implementation` on `(path, src)`.
///
/// # Arguments
/// * `is_mli` - Interface vs implementation selector.
/// * `path` - Logical file path.
/// * `src` - UTF-8 OCaml source text.
/// * `cfg` - [`SemaConfig`].
/// * `fs` - Optional [`FsPort`].
///
/// # Returns
/// Elaborated [`TypedModule`].
///
/// # Errors
/// Returns [`OlangError`] on lexical, syntax, or semantic errors.
fn run_sema_check(
    is_mli: bool,
    path: &Path,
    src: &str,
    cfg: &SemaConfig,
    fs: Option<&dyn FsPort>,
) -> OlangResult<TypedModule> {
    if is_mli {
        check_interface(path, src, cfg, fs)
    } else {
        check_implementation(path, src, cfg, fs)
    }
}

/// Converts `typed.warnings` into UTF-16 [`LspDiagnostic`]s (suppressing synthetic `W70` when `fs` was virtual-only).
///
/// # Arguments
/// * `doc_text` - User's UTF-8 document text.
/// * `typed` - Elaborated [`TypedModule`].
/// * `had_real_fs` - Whether the caller supplied a real workspace [`FsPort`].
///
/// # Returns
/// Vector of warning [`LspDiagnostic`]s.
fn collect_sema_warning_diagnostics(
    doc_text: &str,
    typed: &TypedModule,
    had_real_fs: bool,
) -> Vec<LspDiagnostic> {
    let mut out = Vec::new();
    for w in &typed.warnings {
        let wnum = w.warning_number();
        if !had_real_fs && wnum.is_some_and(|n| n.code() == 70) {
            continue;
        }
        let code = wnum.map(|wn| format!("W{}", wn.code()));
        out.push(LspDiagnostic {
            range: one_based_token_utf16_range(doc_text, w.line, w.column),
            severity: 2,
            code,
            source: String::from("olang-sema"),
            message: w.message.clone(),
        });
    }
    out
}

/// Splits an OCaml buffer into top-level declaration chunks at column-0 synchronization keywords
/// (`let`, `type`, `module`, `val`, `external`, `exception`, `class`, `open`, `include`, `;;`).
///
/// # Arguments
/// * `source` - Raw UTF-8 document text.
///
/// # Returns
/// Ordered [`TopLevelChunk`] vector.
fn split_top_level_sync_chunks(source: &str) -> Vec<TopLevelChunk> {
    let mut chunks: Vec<TopLevelChunk> = Vec::new();
    let mut cur_lines: Vec<&str> = Vec::new();
    let mut cur_start_line: usize = 1;
    let mut comment_depth: usize = 0;

    for (idx, raw_line) in source.split('\n').enumerate() {
        let line_1 = idx.saturating_add(1);
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        let starts_sync = comment_depth == 0 && is_column0_sync_boundary(line);
        if starts_sync && cur_lines.iter().any(|l| !l.trim().is_empty()) {
            chunks.push(TopLevelChunk {
                start_line_1: cur_start_line,
                raw_text: cur_lines.join("\n"),
            });
            cur_lines.clear();
            cur_start_line = line_1;
        } else if cur_lines.is_empty() {
            cur_start_line = line_1;
        }
        update_line_comment_depth(line, &mut comment_depth);
        cur_lines.push(line);
    }
    if cur_lines.iter().any(|l| !l.trim().is_empty()) {
        chunks.push(TopLevelChunk {
            start_line_1: cur_start_line,
            raw_text: cur_lines.join("\n"),
        });
    }
    chunks
}

/// Reports whether a physical line starts a new column-0 top-level OCaml declaration or `;;`.
///
/// # Arguments
/// * `line` - Single LF-stripped source line.
///
/// # Returns
/// `true` if column 0 begins with a top-level synchronization keyword.
fn is_column0_sync_boundary(line: &str) -> bool {
    if line.starts_with(";;") {
        return true;
    }
    for kw in [
        "let",
        "type",
        "module",
        "val",
        "external",
        "exception",
        "class",
        "open",
        "include",
    ] {
        if let Some(rest) = line.strip_prefix(kw)
            && (rest.is_empty() || rest.starts_with([' ', '\t', '!']))
        {
            return true;
        }
    }
    false
}

/// Updates nested OCaml `(* ... *)` comment depth across `line` (ignoring `(*` inside `"..."`).
///
/// # Arguments
/// * `line` - Single source line.
/// * `depth` - Mutable nesting depth.
fn update_line_comment_depth(line: &str, depth: &mut usize) {
    let bytes = line.as_bytes();
    let mut i: usize = 0;
    let mut in_str = false;
    while let Some(&b) = bytes.get(i) {
        if *depth == 0 && b == b'"' {
            in_str = !in_str;
            i = i.saturating_add(1);
        } else if in_str && b == b'\\' {
            i = i.saturating_add(2);
        } else if !in_str && b == b'(' && bytes.get(i.saturating_add(1)) == Some(&b'*') {
            *depth = depth.saturating_add(1);
            i = i.saturating_add(2);
        } else if !in_str
            && *depth > 0
            && b == b'*'
            && bytes.get(i.saturating_add(1)) == Some(&b')')
        {
            *depth = depth.saturating_sub(1);
            i = i.saturating_add(2);
        } else {
            i = i.saturating_add(1);
        }
    }
}

/// Repairs a broken OCaml top-level chunk by inserting synthetic holes and balancing closers.
///
/// Rewrites trailing `Mod.` / `r.` / `obj#` member projections and incomplete `=`, `->`, `in`, or
/// binary-operator tails to `(__olang_typed_hole ())` and closes unclosed `(`, `[`, `{`, `begin`,
/// `struct`, `sig`, or `object` delimiters.
///
/// # Arguments
/// * `raw` - Raw top-level chunk text.
/// * `is_mli` - Whether the buffer is an `.mli` interface.
///
/// # Returns
/// Repaired OCaml source chunk ready for speculative `olang-sema` elaboration.
fn repair_broken_chunk_text(raw: &str, is_mli: bool) -> String {
    let trimmed = raw.trim_end();
    if is_mli {
        return trimmed.to_owned();
    }
    let mut out = rewrite_incomplete_member_or_rhs(trimmed);
    append_missing_closing_delimiters(&mut out);
    out
}

/// Rewrites trailing `Mod.Sub.[prefix]`, `r.[prefix]`, `obj#[prefix]`, or dangling `=` / `->` / `in` / operators.
///
/// # Arguments
/// * `trimmed` - Right-trimmed chunk text.
///
/// # Returns
/// Rewritten chunk text prior to delimiter balancing.
fn rewrite_incomplete_member_or_rhs(trimmed: &str) -> String {
    // Strip trailing partial identifier after `.` or `#` if the line ends mid-member (e.g. `List.` or `r.` or `obj#`).
    let tok_start = trimmed
        .rfind(|c: char| {
            !(olang_types::compiler::is_ocaml_ident_continue(c) || c == '.' || c == '#')
        })
        .map_or(0, |idx| idx.saturating_add(1));
    let tail_tok = trimmed.get(tok_start..).unwrap_or("");
    let before_tok = trimmed.get(..tok_start).unwrap_or("");

    if tail_tok == "_" && !before_tok.trim_end().ends_with('|') {
        return format!("{before_tok}__olang_typed_hole ()");
    }
    if let Some((recv, _partial)) = tail_tok.rsplit_once('#')
        && !recv.is_empty()
    {
        return format!("{before_tok}(let _ = {recv} in __olang_typed_hole ())");
    }
    if let Some((qual, _partial)) = tail_tok.rsplit_once('.')
        && !qual.is_empty()
    {
        let first_is_upper = qual.chars().next().is_some_and(|c| c.is_ascii_uppercase());
        if first_is_upper {
            return format!("{before_tok}(let module Olang_m_ = {qual} in __olang_typed_hole ())");
        }
        return format!("{before_tok}(let _ = {qual} in __olang_typed_hole ())");
    }

    for suffix in [
        "=", "->", "in", "then", "else", "+", "-", "*", "/", "^", "@", "::", "|>", "@@", ";",
    ] {
        if trimmed.ends_with(suffix) {
            let prev_ok = !matches!(suffix, "in" | "then" | "else")
                || trimmed
                    .strip_suffix(suffix)
                    .and_then(|p| p.chars().last())
                    .is_none_or(char::is_whitespace);
            if prev_ok {
                return format!("{trimmed} (__olang_typed_hole ())");
            }
        }
    }
    if trimmed.ends_with("with") || trimmed.ends_with('|') {
        let base = trimmed.strip_suffix('|').unwrap_or(trimmed);
        return format!("{base} | _ -> (__olang_typed_hole ())");
    }
    trimmed.to_owned()
}

/// Scans `src` for unclosed `(`, `[`, `[|`, `{`, and `begin`/`struct`/`sig`/`object` blocks and appends matching closers.
///
/// # Arguments
/// * `src` - Mutable repaired chunk string.
fn append_missing_closing_delimiters(src: &mut String) {
    let mut closers: Vec<&'static str> = Vec::new();
    let bytes = src.as_bytes();
    let mut i: usize = 0;
    let mut in_str = false;
    let mut comment_d: usize = 0;
    while let Some(&b) = bytes.get(i) {
        if comment_d == 0 && b == b'"' {
            in_str = !in_str;
            i = i.saturating_add(1);
        } else if in_str && b == b'\\' {
            i = i.saturating_add(2);
        } else if !in_str && b == b'(' && bytes.get(i.saturating_add(1)) == Some(&b'*') {
            comment_d = comment_d.saturating_add(1);
            i = i.saturating_add(2);
        } else if !in_str
            && comment_d > 0
            && b == b'*'
            && bytes.get(i.saturating_add(1)) == Some(&b')')
        {
            comment_d = comment_d.saturating_sub(1);
            i = i.saturating_add(2);
        } else if !in_str && comment_d == 0 {
            i = step_unquoted_delimiter(src, bytes, i, b, &mut closers);
        } else {
            i = i.saturating_add(1);
        }
    }
    while let Some(c) = closers.pop() {
        src.push_str(c);
    }
}

/// Advances one unquoted, uncommented byte or identifier in `src` while updating `closers`.
///
/// # Arguments
/// * `src` - Repaired chunk text.
/// * `bytes` - UTF-8 byte view of `src`.
/// * `i` - Current byte index.
/// * `b` - Byte at `i`.
/// * `closers` - Stack of pending closing delimiter strings.
///
/// # Returns
/// Next byte index after processing `b`.
fn step_unquoted_delimiter(
    src: &str,
    bytes: &[u8],
    i: usize,
    b: u8,
    closers: &mut Vec<&'static str>,
) -> usize {
    match b {
        b'(' => {
            closers.push(")");
            i.saturating_add(1)
        }
        b')' => {
            if closers.last() == Some(&")") {
                let _ = closers.pop();
            }
            i.saturating_add(1)
        }
        b'[' if bytes.get(i.saturating_add(1)) == Some(&b'|') => {
            closers.push("|]");
            i.saturating_add(2)
        }
        b'|' if bytes.get(i.saturating_add(1)) == Some(&b']') => {
            if closers.last() == Some(&"|]") {
                let _ = closers.pop();
            }
            i.saturating_add(2)
        }
        b'[' => {
            closers.push("]");
            i.saturating_add(1)
        }
        b']' => {
            if closers.last() == Some(&"]") {
                let _ = closers.pop();
            }
            i.saturating_add(1)
        }
        b'{' => {
            closers.push("}");
            i.saturating_add(1)
        }
        b'}' => {
            if closers.last() == Some(&"}") {
                let _ = closers.pop();
            }
            i.saturating_add(1)
        }
        _ if b.is_ascii_alphabetic() => {
            let rest = src.get(i..).unwrap_or("");
            let word: String = rest
                .chars()
                .take_while(|c| olang_types::compiler::is_ocaml_ident_continue(*c))
                .collect();
            let prev_ident = i
                .checked_sub(1)
                .and_then(|p| bytes.get(p))
                .is_some_and(|&pb| olang_types::compiler::is_ocaml_ident_continue(char::from(pb)));
            if !prev_ident {
                if matches!(word.as_str(), "begin" | "struct" | "sig" | "object") {
                    closers.push(" end");
                } else if word == "end" && closers.last() == Some(&" end") {
                    let _ = closers.pop();
                }
            }
            i.saturating_add(word.len().max(1))
        }
        _ => i.saturating_add(1),
    }
}

/// Reports whether `name` is an internal broken-buffer recovery placeholder identifier.
///
/// # Arguments
/// * `name` - Candidate identifier.
///
/// # Returns
/// `true` for `__olang_typed_hole` or `Olang_m_`.
fn is_synthetic_recovery_ident(name: &str) -> bool {
    matches!(name, "__olang_typed_hole" | "Olang_m_")
}

/// Looks up a [`SymbolDef`] by [`SymbolId`] inside `typed.symbols.defs()`.
///
/// # Arguments
/// * `typed` - Elaborated [`TypedModule`].
/// * `id` - Target [`SymbolId`].
///
/// # Returns
/// Borrowed [`SymbolDef`], if in bounds.
fn lookup_symbol_def(typed: &TypedModule, id: SymbolId) -> Option<&SymbolDef> {
    let idx = usize::try_from(id.raw()).unwrap_or(usize::MAX);
    typed.symbols.defs().get(idx)
}

/// Verifies that a `SymbolRef` at `rng` actually spells `name` in `doc_text`.
///
/// Filters out module-qualified `Mod.val` references whose span starts on `Mod` and legacy `.ocmi`
/// scratch IDs.
///
/// # Arguments
/// * `doc_text` - UTF-8 document text.
/// * `rng` - Candidate UTF-16 [`LspRange`].
/// * `name` - Target symbol definition identifier.
///
/// # Returns
/// `true` when `name` is an operator or matches the UTF-8 slice at `rng`.
fn symbol_ref_matches_doc_slice(doc_text: &str, rng: LspRange, name: &str) -> bool {
    if !name
        .chars()
        .all(olang_types::compiler::is_ocaml_ident_continue)
    {
        return true;
    }
    let sb = utf16_position_to_byte_offset(doc_text, rng.start);
    let eb = utf16_position_to_byte_offset(doc_text, rng.end);
    doc_text.get(sb..eb) == Some(name)
}

/// Finds the `(&SymbolDef, LspRange)` of any `SymbolRef` or `SymbolDef` covering UTF-16 `pos` in `doc_text`.
///
/// # Arguments
/// * `doc_text` - UTF-8 document text.
/// * `typed` - Elaborated [`TypedModule`].
/// * `pos` - 0-based UTF-16 [`LspPosition`].
///
/// # Returns
/// `Some((target_def, occurrence_range))` if `pos` lands on a user symbol.
fn find_symbol_def_at<'a>(
    doc_text: &str,
    typed: &'a TypedModule,
    pos: LspPosition,
) -> Option<(&'a SymbolDef, LspRange)> {
    for r in typed.symbols.refs() {
        if is_synthetic_recovery_ident(&r.name) {
            continue;
        }
        let rng = logical_ident_utf16_range(
            doc_text,
            r.use_loc.line.get(),
            r.use_loc.column.get(),
            &r.name,
        );
        if rng.start.line == pos.line
            && pos.character >= rng.start.character
            && pos.character <= rng.end.character
            && symbol_ref_matches_doc_slice(doc_text, rng, &r.name)
        {
            return lookup_symbol_def(typed, r.def_id).map(|def| (def, rng));
        }
    }
    for (d, loc) in typed
        .symbols
        .defs()
        .iter()
        .filter_map(|d| d.loc.as_ref().map(|l| (d, l)))
    {
        if is_synthetic_recovery_ident(&d.name) || loc.file == Path::new("__olang_prelude__.ml") {
            continue;
        }
        let rng = symbol_def_utf16_range(doc_text, loc.line.get(), loc.column.get(), &d.name);
        if rng.start.line == pos.line
            && pos.character >= rng.start.character
            && pos.character <= rng.end.character
        {
            return Some((d, rng));
        }
    }
    None
}

/// Computes the UTF-16 [`LspRange`] of a [`SymbolDef`] at 1-based `(line_1, char_col_1)`.
///
/// Snaps forward to the whole-word occurrence of `name` on that line when `d.loc` points to the
/// enclosing declaration keyword (`type`, `module`, `class`, or record field owner).
///
/// # Arguments
/// * `doc_text` - UTF-8 document text.
/// * `line_1` - 1-based logical line number.
/// * `char_col_1` - 1-based logical Unicode scalar column.
/// * `name` - Defined symbol identifier.
///
/// # Returns
/// UTF-16 [`LspRange`] covering `name`.
fn symbol_def_utf16_range(
    doc_text: &str,
    line_1: usize,
    char_col_1: usize,
    name: &str,
) -> LspRange {
    let base = logical_ident_utf16_range(doc_text, line_1, char_col_1, name);
    if symbol_ref_matches_doc_slice(doc_text, base, name) {
        return base;
    }
    if let Some(raw_ln) = doc_text.split('\n').nth(line_1.saturating_sub(1)) {
        let ln = raw_ln.strip_suffix('\r').unwrap_or(raw_ln);
        if let Some(bpos) = find_whole_word_in_line(ln, name) {
            let prefix = ln.get(..bpos).unwrap_or("");
            let exact_col_1 = prefix.chars().count().saturating_add(1);
            return logical_ident_utf16_range(doc_text, line_1, exact_col_1, name);
        }
    }
    base
}

/// Finds `(name, Namespace, Option<&TypeScheme>, LspRange)` for any `SymbolDef` or `SymbolRef` at `pos`.
///
/// # Arguments
/// * `doc_text` - UTF-8 document text.
/// * `typed` - Elaborated [`TypedModule`].
/// * `pos` - 0-based UTF-16 [`LspPosition`].
///
/// # Returns
/// Symbol metadata tuple when `pos` lands on a `DEF` or `REF`.
fn find_symbol_occurrence_at<'a>(
    doc_text: &str,
    typed: &'a TypedModule,
    pos: LspPosition,
) -> Option<(
    String,
    Namespace,
    Option<&'a olang_sema::types::TypeScheme>,
    LspRange,
)> {
    let (def, rng) = find_symbol_def_at(doc_text, typed, pos)?;
    Some((def.name.clone(), def.namespace, def.scheme.as_ref(), rng))
}

/// Converts an AST [`SourceSpan`] inside `typed` (accounting for `#line` anchors) into an [`LspRange`] in `doc_text`.
///
/// # Arguments
/// * `doc_text` - Original UTF-8 document text.
/// * `typed` - Elaborated [`TypedModule`].
/// * `span` - AST [`SourceSpan`].
///
/// # Returns
/// UTF-16 [`LspRange`].
fn sema_span_to_utf16_range(doc_text: &str, typed: &TypedModule, span: SourceSpan) -> LspRange {
    let sloc = typed.source_map.resolve_offset(span.start());
    let eloc = typed.source_map.resolve_offset(span.end());
    LspRange {
        start: logical_loc_to_utf16_pos(doc_text, sloc.line.get(), sloc.column.get()),
        end: logical_loc_to_utf16_pos(doc_text, eloc.line.get(), eloc.column.get()),
    }
}

/// Finds the innermost inferred `(TypeId, LspRange)` across `expr_types` and `pat_types` enclosing `pos`.
///
/// # Arguments
/// * `doc_text` - UTF-8 document text.
/// * `typed` - Elaborated [`TypedModule`].
/// * `pos` - 0-based UTF-16 [`LspPosition`].
///
/// # Returns
/// `Some((TypeId, LspRange))` of the smallest enclosing AST node.
fn find_innermost_type_id_and_range_at(
    doc_text: &str,
    typed: &TypedModule,
    pos: LspPosition,
) -> Option<(TypeId, LspRange)> {
    let ast_unit = typed.ast_unit.as_ref()?;
    let mut best: Option<(usize, TypeId, LspRange)> = None;
    for (&expr_id, &ty_id) in &typed.expr_types {
        let _ = ast_unit.arena.get(expr_id).map(|enode| {
            let is_hole_ident = if let Expr::Ident(qid) = &enode.kind {
                value_name_key(&qid.name) == "__olang_typed_hole"
            } else {
                false
            };
            if is_hole_ident {
                return;
            }
            let rng = sema_span_to_utf16_range(doc_text, typed, enode.span);
            if pos >= rng.start && pos <= rng.end {
                let len = enode
                    .span
                    .end()
                    .get()
                    .saturating_sub(enode.span.start().get());
                if best.as_ref().is_none_or(|(blen, _, _)| len <= *blen) {
                    best = Some((len, ty_id, rng));
                }
            }
        });
    }
    for (&pat_id, &ty_id) in &typed.pat_types {
        let _ = ast_unit.arena.get(pat_id).map(|pnode| {
            let rng = sema_span_to_utf16_range(doc_text, typed, pnode.span);
            if pos >= rng.start && pos <= rng.end {
                let len = pnode
                    .span
                    .end()
                    .get()
                    .saturating_sub(pnode.span.start().get());
                if best.as_ref().is_none_or(|(blen, _, _)| len <= *blen) {
                    best = Some((len, ty_id, rng));
                }
            }
        });
    }
    best.map(|(_, tid, rng)| (tid, rng))
}

/// Finds the innermost formatted OCaml type string and UTF-16 range enclosing `pos`.
///
/// # Arguments
/// * `doc_text` - UTF-8 document text.
/// * `typed` - Elaborated [`TypedModule`].
/// * `pos` - 0-based UTF-16 [`LspPosition`].
///
/// # Returns
/// `Some((formatted_type, LspRange))`.
fn find_innermost_typed_node_at(
    doc_text: &str,
    typed: &TypedModule,
    pos: LspPosition,
) -> Option<(String, LspRange)> {
    let (tid, rng) = find_innermost_type_id_and_range_at(doc_text, typed, pos)?;
    Some((typed.arena.format_type(tid), rng))
}

/// Finds the innermost [`TypeId`] enclosing `pos`.
///
/// # Arguments
/// * `doc_text` - UTF-8 document text.
/// * `typed` - Elaborated [`TypedModule`].
/// * `pos` - 0-based UTF-16 [`LspPosition`].
///
/// # Returns
/// `Some(TypeId)`.
fn find_innermost_type_id_at(
    doc_text: &str,
    typed: &TypedModule,
    pos: LspPosition,
) -> Option<TypeId> {
    find_innermost_type_id_and_range_at(doc_text, typed, pos).map(|(tid, _)| tid)
}

/// Extracts the primary nominal [`olang_types::compiler::StampId`] and display name from `ty_id`.
///
/// # Arguments
/// * `arena` - [`olang_sema::types::TypeArena`].
/// * `ty_id` - Inspected [`TypeId`].
///
/// # Returns
/// `Some((constr_stamp, display_name))` when `ty_id` (or its return/element type) references a nominal `Ty::Constr`.
fn extract_nominal_type_target(
    arena: &olang_sema::types::TypeArena,
    ty_id: TypeId,
) -> Option<(olang_types::compiler::StampId, String)> {
    arena.get(ty_id).ok().and_then(|node| match node {
        Ty::Var(v) => arena.var_state(*v).ok().and_then(|st| match st {
            olang_sema::types::TypeVarState::Link(next) => extract_nominal_type_target(arena, next),
            olang_sema::types::TypeVarState::Unbound { .. } => None,
        }),
        Ty::Constr {
            stamp,
            display_name,
            ..
        } => Some((*stamp, display_name.clone())),
        Ty::Arrow { codomain, .. } | Ty::ModArrow { codomain, .. } => {
            extract_nominal_type_target(arena, *codomain)
        }
        Ty::Poly(sch) => extract_nominal_type_target(arena, sch.body),
        Ty::Tuple(items) => items
            .first()
            .and_then(|(_, first_ty)| extract_nominal_type_target(arena, *first_ty)),
        Ty::Prim(_) | Ty::Skolem(_) | Ty::PolyVariant(_) | Ty::Object(_) | Ty::Package { .. } => {
            None
        }
    })
}

/// Locates a local `type <tname>` definition inside `typed` and returns its LSP `Location` JSON value.
///
/// # Arguments
/// * `doc` - Active [`OpenDoc`].
/// * `typed` - Elaborated [`TypedModule`].
/// * `tname` - Unqualified type constructor name.
///
/// # Returns
/// LSP `Location` JSON value, if declared in `doc`.
fn find_local_type_def_location(doc: &OpenDoc, typed: &TypedModule, tname: &str) -> Option<Value> {
    for (def, loc) in typed
        .symbols
        .defs()
        .iter()
        .filter_map(|d| d.loc.as_ref().map(|l| (d, l)))
    {
        if def.namespace == Namespace::Type && def.name == tname {
            let range =
                logical_ident_utf16_range(&doc.text, loc.line.get(), loc.column.get(), &def.name);
            return Some(json!({ "uri": doc.uri, "range": range }));
        }
    }
    None
}

/// Extracts `(module_prefix_segments, terminal_ident, terminal_utf16_range)` around `pos` in `text`.
///
/// For `Helper.Sub.scale` with cursor on `scale`, returns `(["Helper", "Sub"], "scale", range_of_scale)`.
/// For `Helper.scale` with cursor on `Helper`, returns `([], "Helper", range_of_Helper)`.
///
/// # Arguments
/// * `text` - UTF-8 document text.
/// * `pos` - 0-based UTF-16 [`LspPosition`].
///
/// # Returns
/// `Some((mod_chain, member_ident, member_range))`.
fn qualified_ident_at(text: &str, pos: LspPosition) -> Option<(Vec<String>, String, LspRange)> {
    let byte_pos = utf16_position_to_byte_offset(text, pos);
    let bytes = text.as_bytes();
    let is_qchar = |c: char| olang_types::compiler::is_ocaml_ident_continue(c) || c == '.';

    let before = text.get(..byte_pos).unwrap_or("");
    let start_b = before
        .rfind(|c: char| !is_qchar(c))
        .map_or(0, |idx| idx.saturating_add(1));

    let after_ident = text.get(byte_pos..).unwrap_or("");
    let seg_tail_len: usize = after_ident
        .chars()
        .take_while(|c| olang_types::compiler::is_ocaml_ident_continue(*c))
        .map(char::len_utf8)
        .sum();
    let end_b = byte_pos.saturating_add(seg_tail_len);
    let _ = bytes;
    let slice = text.get(start_b..end_b).unwrap_or("").trim_matches('.');
    let parts: Vec<&str> = slice.split('.').filter(|s| !s.is_empty()).collect();
    let last = (*parts.last()?).to_owned();
    let mod_chain: Vec<String> = parts
        .get(..parts.len().saturating_sub(1))
        .unwrap_or(&[])
        .iter()
        .map(|&s| s.to_owned())
        .collect();
    let member_start_b = end_b.saturating_sub(last.len());
    let range = LspRange {
        start: byte_offset_to_utf16_position(text, member_start_b),
        end: byte_offset_to_utf16_position(text, end_b),
    };
    Some((mod_chain, last, range))
}

/// Extracts the [`ModuleSigBody`] of `sid` when `sid` denotes a `SemSig::Structure`.
///
/// # Arguments
/// * `arena` - [`olang_sema::types::TypeArena`].
/// * `sid` - Target [`SigId`].
///
/// # Returns
/// `Some(&ModuleSigBody)` for structures, `None` for functors.
fn sig_id_as_structure(arena: &olang_sema::types::TypeArena, sid: SigId) -> Option<&ModuleSigBody> {
    arena.get_sig(sid).ok().and_then(|s| match s {
        SemSig::Structure(body) => Some(body.as_ref()),
        SemSig::Functor { .. } => None,
    })
}

/// Resolves a module path `["List"]` or `["M", "Sub"]` to its [`ModuleSigBody`] inside `typed`.
///
/// # Arguments
/// * `typed` - Elaborated [`TypedModule`].
/// * `mod_chain` - Non-empty module path segments.
///
/// # Returns
/// Borrowed [`ModuleSigBody`], if resolved.
fn resolve_module_chain_sig_body<'a>(
    typed: &'a TypedModule,
    mod_chain: &[String],
) -> Option<&'a ModuleSigBody> {
    let first = mod_chain.first()?;
    let mut sid: SigId = typed
        .sig_body
        .modules
        .get(first)
        .map(|m| m.sig_id)
        .or_else(|| typed.external_modules.get(first).copied())?;
    for sub in mod_chain.get(1..).unwrap_or(&[]) {
        let body = sig_id_as_structure(&typed.arena, sid)?;
        sid = body.modules.get(sub)?.sig_id;
    }
    sig_id_as_structure(&typed.arena, sid)
}

/// Categorized completion trigger immediately preceding the cursor.
enum CompletionTrigger {
    /// `Mod.Sub.<prefix>` uppercase module member completion.
    ModuleMember {
        /// Module path segments (`["List"]`, `["M", "Sub"]`).
        mod_chain: Vec<String>,
        /// Partial identifier after `.`.
        prefix: String,
    },
    /// `r.<prefix>` lowercase record field projection completion.
    RecordField {
        /// Receiver identifier (`"r"`).
        receiver: String,
        /// Partial field prefix after `.`.
        prefix: String,
    },
    /// `obj#<prefix>` object method send completion.
    ObjectMethod {
        /// Receiver identifier (`"obj"`).
        receiver: String,
        /// Partial method prefix after `#`.
        prefix: String,
    },
    /// Unqualified `<prefix>` in lexical scope.
    Unqualified {
        /// Partial identifier prefix.
        prefix: String,
    },
}

impl CompletionTrigger {
    /// Returns the identifier filter prefix after any `.` or `#` separator.
    ///
    /// # Returns
    /// Prefix slice.
    fn prefix(&self) -> &str {
        match self {
            Self::ModuleMember { prefix, .. }
            | Self::RecordField { prefix, .. }
            | Self::ObjectMethod { prefix, .. }
            | Self::Unqualified { prefix } => prefix,
        }
    }
}

/// Classifies the token immediately preceding UTF-16 `pos` in `text` into a [`CompletionTrigger`].
///
/// # Arguments
/// * `text` - UTF-8 document text.
/// * `pos` - 0-based UTF-16 cursor [`LspPosition`].
///
/// # Returns
/// [`CompletionTrigger`].
fn extract_completion_trigger(text: &str, pos: LspPosition) -> CompletionTrigger {
    let byte_pos = utf16_position_to_byte_offset(text, pos);
    let before = text.get(..byte_pos).unwrap_or("");
    let line_prefix = before.rsplit('\n').next().unwrap_or(before);
    let tok_start = line_prefix
        .rfind(|c: char| {
            !(olang_types::compiler::is_ocaml_ident_continue(c) || c == '.' || c == '#')
        })
        .map_or(0, |idx| idx.saturating_add(1));
    let expr_tok = line_prefix.get(tok_start..).unwrap_or("");
    if let Some((recv, mpart)) = expr_tok.rsplit_once('#')
        && !recv.is_empty()
    {
        return CompletionTrigger::ObjectMethod {
            receiver: recv.to_owned(),
            prefix: mpart.to_owned(),
        };
    }
    if let Some((qual, fpart)) = expr_tok.rsplit_once('.')
        && !qual.is_empty()
    {
        let first_upper = qual.chars().next().is_some_and(|c| c.is_ascii_uppercase());
        if first_upper {
            let mod_chain: Vec<String> = qual
                .split('.')
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect();
            return CompletionTrigger::ModuleMember {
                mod_chain,
                prefix: fpart.to_owned(),
            };
        }
        return CompletionTrigger::RecordField {
            receiver: qual.to_owned(),
            prefix: fpart.to_owned(),
        };
    }
    CompletionTrigger::Unqualified {
        prefix: expr_tok.to_owned(),
    }
}

/// Populates completions `(label -> (lsp_kind, detail))` for `Mod.Sub.` member access.
///
/// # Arguments
/// * `typed` - [`TypedModule`].
/// * `mod_chain` - Module path segments.
/// * `out` - Completion map accumulator.
fn collect_module_chain_completions(
    typed: &TypedModule,
    mod_chain: &[String],
    out: &mut BTreeMap<String, (u8, String)>,
) {
    let Some(body) = resolve_module_chain_sig_body(typed, mod_chain) else {
        return;
    };
    let qual = mod_chain.join(".");
    for (vname, ventry) in &body.values {
        out.insert(
            vname.clone(),
            (3, typed.arena.format_scheme(&ventry.scheme)),
        );
    }
    for tname in body.types.keys() {
        out.insert(tname.clone(), (22, format!("type {qual}.{tname}")));
    }
    for cname in body.ctors.keys() {
        out.insert(cname.clone(), (20, format!("constructor {qual}.{cname}")));
    }
    for fname in body.fields.keys() {
        out.insert(fname.clone(), (5, format!("field {qual}.{fname}")));
    }
    for sub_m in body.modules.keys() {
        out.insert(sub_m.clone(), (9, format!("module {qual}.{sub_m}")));
    }
    for mt in body.mod_types.keys() {
        out.insert(mt.clone(), (8, format!("module type {qual}.{mt}")));
    }
}

/// Finds the inferred [`TypeId`] of local/top-level value `var_name` nearest `pos`.
///
/// # Arguments
/// * `doc_text` - UTF-8 document text.
/// * `typed` - Elaborated [`TypedModule`].
/// * `pos` - Cursor [`LspPosition`].
/// * `var_name` - Variable identifier (or dotted record chain `r.inner`).
///
/// # Returns
/// Resolved [`TypeId`], if found.
fn lookup_variable_type_id(
    doc_text: &str,
    typed: &TypedModule,
    pos: LspPosition,
    var_name: &str,
) -> Option<TypeId> {
    let mut segs = var_name.split('.');
    let root_var = segs.next()?;
    let mut ty_id: Option<TypeId> = typed
        .symbols
        .defs()
        .iter()
        .rev()
        .find(|def| {
            def.namespace == Namespace::Value
                && def.name == root_var
                && def
                    .loc
                    .as_ref()
                    .is_some_and(|l| l.line.get().saturating_sub(1) <= pos.line)
        })
        .and_then(|def| def.scheme.as_ref().map(|sch| sch.body));
    if ty_id.is_none()
        && let Some(v) = typed.sig_body.values.get(root_var)
    {
        ty_id = Some(v.scheme.body);
    }
    let _ = doc_text;
    let mut cur = ty_id?;
    for field_seg in segs {
        let head = typed.arena.peel_head_type(cur);
        let stamp = typed.arena.get(head).ok().and_then(|ty| {
            if let Ty::Constr { stamp, .. } = ty {
                Some(*stamp)
            } else {
                None
            }
        })?;
        let decl = typed.arena.get_type_decl(stamp)?;
        let finfo = decl.record_fields().iter().find(|f| f.name == field_seg)?;
        cur = finfo.field_ty;
    }
    Some(cur)
}

/// Populates record-field completions (`CompletionItemKind::Field = 5`) for `r.` projections.
///
/// # Arguments
/// * `doc_text` - UTF-8 document text.
/// * `typed` - Elaborated [`TypedModule`].
/// * `pos` - Cursor [`LspPosition`].
/// * `receiver` - Record variable or chain before `.`.
/// * `out` - Completion map accumulator.
fn collect_record_field_completions(
    doc_text: &str,
    typed: &TypedModule,
    pos: LspPosition,
    receiver: &str,
    out: &mut BTreeMap<String, (u8, String)>,
) {
    if let Some(ty_id) = lookup_variable_type_id(doc_text, typed, pos, receiver) {
        let head = typed.arena.peel_head_type(ty_id);
        let decl_opt = typed
            .arena
            .get(head)
            .ok()
            .and_then(|ty| {
                if let Ty::Constr { stamp, .. } = ty {
                    Some(*stamp)
                } else {
                    None
                }
            })
            .and_then(|st| typed.arena.get_type_decl(st));
        if let Some(decl) = decl_opt
            && !decl.record_fields().is_empty()
        {
            for field in decl.record_fields() {
                out.insert(
                    field.name.clone(),
                    (5, typed.arena.format_type(field.field_ty)),
                );
            }
            return;
        }
    }
    for (fname, finfo) in &typed.sig_body.fields {
        out.insert(fname.clone(), (5, typed.arena.format_type(finfo.field_ty)));
    }
}

/// Populates object-method completions (`CompletionItemKind::Method = 2`) for `obj#` method sends.
///
/// # Arguments
/// * `doc_text` - UTF-8 document text.
/// * `typed` - Elaborated [`TypedModule`].
/// * `pos` - Cursor [`LspPosition`].
/// * `receiver` - Object variable before `#`.
/// * `out` - Completion map accumulator.
fn collect_object_method_completions(
    doc_text: &str,
    typed: &TypedModule,
    pos: LspPosition,
    receiver: &str,
    out: &mut BTreeMap<String, (u8, String)>,
) {
    let Some(ty_id) = lookup_variable_type_id(doc_text, typed, pos, receiver) else {
        return;
    };
    let head = typed.arena.peel_head_type(ty_id);
    let row_opt = typed.arena.get(head).ok().and_then(|ty| {
        if let Ty::Object(row_id) = ty {
            typed.arena.repr_obj_row(*row_id).ok()
        } else {
            None
        }
    });
    if let Some((_, row_state)) = row_opt {
        for (mname, mentry) in &row_state.methods {
            out.insert(mname.clone(), (2, typed.arena.format_type(mentry.ty)));
        }
    }
}

/// Populates unqualified completions from the innermost [`olang_sema::types::LexicalScopeSnapshot`],
/// `SymbolTable::defs()`, `sig_body`, and `external_modules`.
///
/// # Arguments
/// * `doc_text` - UTF-8 document text.
/// * `typed` - Elaborated [`TypedModule`].
/// * `pos` - Cursor [`LspPosition`].
/// * `out` - Completion map accumulator.
fn collect_scope_and_top_completions(
    doc_text: &str,
    typed: &TypedModule,
    pos: LspPosition,
    out: &mut BTreeMap<String, (u8, String)>,
) {
    for snap in &typed.scope_snapshots {
        let sr = sema_span_to_utf16_range(doc_text, typed, snap.span);
        if pos >= sr.start && pos <= sr.end {
            for (vname, vty) in &snap.values {
                out.insert(vname.clone(), (6, vty.clone()));
            }
            for mname in &snap.modules {
                out.entry(mname.clone())
                    .or_insert_with(|| (9, format!("module {mname}")));
            }
        }
    }
    for (vname, ventry) in &typed.sig_body.values {
        out.insert(
            vname.clone(),
            (6, typed.arena.format_scheme(&ventry.scheme)),
        );
    }
    for tname in typed.sig_body.types.keys() {
        out.insert(tname.clone(), (22, format!("type {tname}")));
    }
    for cname in typed.sig_body.ctors.keys() {
        out.insert(cname.clone(), (20, String::from("constructor")));
    }
    for mname in typed.sig_body.modules.keys() {
        out.insert(mname.clone(), (9, format!("module {mname}")));
    }
    for ext_m in typed.external_modules.keys() {
        out.entry(ext_m.clone())
            .or_insert_with(|| (9, format!("module {ext_m}")));
    }
    for def in typed.symbols.defs() {
        if def.name == "__olang_typed_hole" {
            continue;
        }
        let kind: u8 = if def.namespace == Namespace::Module {
            9
        } else if def.namespace == Namespace::Type {
            22
        } else if def.namespace == Namespace::Constructor {
            20
        } else {
            6
        };
        let detail = def.scheme.as_ref().map_or_else(
            || def.namespace.as_str().to_owned(),
            |s| typed.arena.format_scheme(s),
        );
        out.entry(def.name.clone()).or_insert((kind, detail));
    }
}

/// Active function application context around the cursor for `textDocument/signatureHelp`.
struct ActiveCallSite {
    /// Callee identifier (`"double"`, `"List.fold_left"`, `"Helper.scale"`).
    callee: String,
    /// 0-based positional argument index at the cursor.
    arg_index: usize,
    /// Optional active labeled/optional argument name (`"hi"` for `~hi:` or `?hi:`).
    active_label: Option<String>,
}

/// Strips any top-level `let ... =` or `match/fun ... ->` binding header from `line_raw`,
/// ignoring `=` and `->` inside closed `(...)` / `[...]` / `{...}` groups and `"..."` strings.
///
/// # Arguments
/// * `line_raw` - Single line prefix up to the cursor.
///
/// # Returns
/// Trimmed active call expression slice.
fn strip_top_level_rhs_prefix(line_raw: &str) -> &str {
    let bytes = line_raw.as_bytes();
    let mut depth: usize = 0;
    let mut in_str = false;
    let mut last_cut: usize = 0;
    let mut i: usize = 0;
    while let Some(&b) = bytes.get(i) {
        if b == b'"' {
            in_str = !in_str;
        } else if in_str && b == b'\\' {
            i = i.saturating_add(1);
        } else if !in_str {
            match b {
                b'(' | b'[' | b'{' => depth = depth.saturating_add(1),
                b')' | b']' | b'}' => depth = depth.saturating_sub(1),
                b'-' if depth == 0 && bytes.get(i.saturating_add(1)) == Some(&b'>') => {
                    last_cut = i.saturating_add(2);
                    i = i.saturating_add(1);
                }
                b'=' if depth == 0 => {
                    let prev = i.checked_sub(1).and_then(|p| bytes.get(p)).copied();
                    let next = bytes.get(i.saturating_add(1)).copied();
                    let is_cmp = matches!(prev, Some(b'=' | b'!' | b'<' | b'>' | b':'))
                        || matches!(next, Some(b'=' | b'>'));
                    if !is_cmp {
                        last_cut = i.saturating_add(1);
                    }
                }
                _ => {}
            }
        }
        i = i.saturating_add(1);
    }
    line_raw.get(last_cut..).unwrap_or(line_raw).trim_start()
}

/// Detects the enclosing function call head and argument index before `cursor_byte` in `text`.
///
/// Supports both parenthesized calls `Helper.scale (` and curried OCaml whitespace applications
/// `List.fold_left (fun a x -> a + x) 0 `.
///
/// # Arguments
/// * `text` - UTF-8 document text.
/// * `cursor_byte` - 0-based cursor byte offset.
///
/// # Returns
/// `Some(ActiveCallSite)` when inside a function application.
fn detect_active_call_site(text: &str, cursor_byte: usize) -> Option<ActiveCallSite> {
    let prefix = text.get(..cursor_byte).unwrap_or(text);
    let line_raw = prefix.rsplit('\n').next().unwrap_or(prefix);
    let expr_part = strip_top_level_rhs_prefix(line_raw);

    let tokens = split_call_tokens_shallow(expr_part);
    let first = tokens.first()?.as_str();
    if matches!(
        first,
        "let" | "in" | "match" | "with" | "fun" | "function" | "if" | "then" | "else"
    ) {
        return None;
    }
    let trailing_ws = expr_part.ends_with(char::is_whitespace) || expr_part.ends_with('(');
    if tokens.len() == 1 && !trailing_ws {
        return None;
    }

    let last_tok = tokens.last().map_or("", String::as_str);
    let active_label = if trailing_ws {
        None
    } else {
        last_tok
            .strip_prefix('~')
            .or_else(|| last_tok.strip_prefix('?'))
            .map(|s| s.split(':').next().unwrap_or(s).to_owned())
            .filter(|s| !s.is_empty())
    };

    let completed_args = if trailing_ws {
        tokens.len().saturating_sub(1)
    } else {
        tokens.len().saturating_sub(2)
    };
    Some(ActiveCallSite {
        callee: first.trim_start_matches('(').to_owned(),
        arg_index: completed_args,
        active_label,
    })
}

/// Splits an incomplete call expression into top-level argument chunks, collapsing balanced `(...)` / `[...]` / `{...}`.
///
/// # Arguments
/// * `expr` - Partial call expression text.
///
/// # Returns
/// Non-empty token chunks at the innermost unclosed call level.
fn split_call_tokens_shallow(expr: &str) -> Vec<String> {
    let bytes = expr.as_bytes();
    let mut unclosed_parens: Vec<usize> = Vec::new();
    let mut i: usize = 0;
    let mut in_str = false;
    while let Some(&b) = bytes.get(i) {
        if b == b'"' {
            in_str = !in_str;
        } else if in_str && b == b'\\' {
            i = i.saturating_add(1);
        } else if !in_str && b == b'(' {
            unclosed_parens.push(i);
        } else if !in_str && b == b')' {
            let _ = unclosed_parens.pop();
        }
        i = i.saturating_add(1);
    }
    let active_slice = if let Some(&open_idx) = unclosed_parens.last() {
        let inside = expr
            .get(open_idx.saturating_add(1)..)
            .unwrap_or("")
            .trim_start();
        let before = expr.get(..open_idx).unwrap_or("").trim_end();
        let prev_callee: String = before
            .chars()
            .rev()
            .take_while(|c| olang_types::compiler::is_ocaml_ident_continue(*c) || *c == '.')
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        if inside.is_empty() && !prev_callee.is_empty() {
            return vec![prev_callee];
        }
        inside
    } else {
        expr
    };

    let mut out = Vec::new();
    let mut cur = String::new();
    let mut depth: usize = 0;
    let mut str_open = false;
    let mut escaped = false;
    for ch in active_slice.chars() {
        if escaped {
            escaped = false;
            cur.push(ch);
            continue;
        }
        if str_open {
            if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                str_open = false;
            }
            cur.push(ch);
            continue;
        }
        match ch {
            '"' => {
                str_open = true;
                cur.push(ch);
            }
            '(' | '[' | '{' => {
                depth = depth.saturating_add(1);
                cur.push(ch);
            }
            ')' | ']' | '}' => {
                depth = depth.saturating_sub(1);
                cur.push(ch);
            }
            c if c.is_whitespace() && depth == 0 => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            c => cur.push(c),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Resolves the formatted OCaml type scheme of `callee` (`"double"` or `"List.fold_left"`).
///
/// # Arguments
/// * `doc_text` - UTF-8 document text.
/// * `typed` - Elaborated [`TypedModule`].
/// * `pos` - Cursor [`LspPosition`].
/// * `callee` - Unqualified or module-qualified callee name.
///
/// # Returns
/// Formatted arrow type string, if found.
fn lookup_callee_type_string(
    doc_text: &str,
    typed: &TypedModule,
    pos: LspPosition,
    callee: &str,
) -> Option<String> {
    if let Some((mod_prefix, member)) = callee.rsplit_once('.') {
        let chain: Vec<String> = mod_prefix.split('.').map(str::to_owned).collect();
        let body = resolve_module_chain_sig_body(typed, &chain)?;
        let ventry = body.values.get(member)?;
        return Some(typed.arena.format_scheme(&ventry.scheme));
    }
    for snap in &typed.scope_snapshots {
        let sr = sema_span_to_utf16_range(doc_text, typed, snap.span);
        if pos >= sr.start
            && pos <= sr.end
            && let Some(ty_s) = snap.values.get(callee)
        {
            return Some(ty_s.clone());
        }
    }
    if let Some(v) = typed.sig_body.values.get(callee) {
        return Some(typed.arena.format_scheme(&v.scheme));
    }
    typed
        .symbols
        .defs()
        .iter()
        .rev()
        .find(|def| def.namespace == Namespace::Value && def.name == callee)
        .and_then(|def| {
            def.scheme
                .as_ref()
                .map(|sch| typed.arena.format_scheme(sch))
        })
}

/// Splits a formatted OCaml function type `a -> (b -> c) -> d` at top-level `->` arrows.
///
/// # Arguments
/// * `ty_str` - Canonical OCaml type string.
///
/// # Returns
/// Vector `[param_0, param_1, ..., return_ty]`.
fn split_top_level_arrow_params(ty_str: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut depth: usize = 0;
    let mut start: usize = 0;
    let mut idx: usize = 0;
    while let Some(sub) = ty_str.get(idx..).filter(|s| !s.is_empty()) {
        if depth == 0 && sub.starts_with(" -> ") {
            parts.push(ty_str.get(start..idx).unwrap_or("").trim().to_owned());
            idx = idx.saturating_add(4);
            start = idx;
            continue;
        }
        if sub.starts_with("->") {
            idx = idx.saturating_add(2);
            continue;
        }
        let ch = sub.chars().next().unwrap_or(' ');
        match ch {
            '(' | '[' | '<' | '{' => depth = depth.saturating_add(1),
            ')' | ']' | '>' | '}' => depth = depth.saturating_sub(1),
            _ => {}
        }
        idx = idx.saturating_add(ch.len_utf8());
    }
    parts.push(ty_str.get(start..).unwrap_or("").trim().to_owned());
    parts
}

/// Selects the 0-based active parameter index matching `active_label` or clamped `arg_index`.
///
/// # Arguments
/// * `params` - Top-level parameter type slices.
/// * `arg_index` - Positional argument index.
/// * `active_label` - Optional active `~lbl` / `?opt` name.
///
/// # Returns
/// Clamped 0-based active parameter index.
fn select_active_param_index(
    params: &[String],
    arg_index: usize,
    active_label: Option<&str>,
) -> usize {
    if let Some(lbl) = active_label {
        for (idx, p) in params.iter().enumerate() {
            let trimmed = p.trim_start_matches('?');
            if let Some((plbl, _)) = trimmed.split_once(':')
                && plbl == lbl
            {
                return idx;
            }
        }
    }
    arg_index.min(params.len().saturating_sub(1))
}

/// Recursively collects `textDocument/inlayHint` type hints across top-level and nested [`StructItemId`]s.
///
/// # Arguments
/// * `doc_text` - UTF-8 document text.
/// * `typed` - Elaborated [`TypedModule`].
/// * `arena` - Surface [`AstArena`].
/// * `items` - Slice of [`StructItemId`]s.
/// * `out` - Output `(LspPosition, label)` accumulator.
fn collect_struct_inlay_hints(
    doc_text: &str,
    typed: &TypedModule,
    arena: &AstArena,
    items: &[StructItemId],
    out: &mut Vec<(LspPosition, String)>,
) {
    for &id in items {
        let _ = arena.get(id).map(|node| match &node.kind {
            StructItem::Value { bindings, .. } => {
                for b in bindings {
                    collect_let_binding_inlay_hints(doc_text, typed, arena, b, out);
                }
            }
            StructItem::Eval(e) => collect_expr_inlay_hints(doc_text, typed, arena, *e, out),
            StructItem::Module(mb) => {
                let sub_opt = arena.get(mb.expr).ok().and_then(|mnode| {
                    if let ModExpr::Struct(sub_items) = &mnode.kind {
                        Some(sub_items.as_slice())
                    } else {
                        None
                    }
                });
                if let Some(sub_items) = sub_opt {
                    collect_struct_inlay_hints(doc_text, typed, arena, sub_items, out);
                }
            }
            StructItem::External(_)
            | StructItem::Type { .. }
            | StructItem::TypeExt(_)
            | StructItem::Exception(_)
            | StructItem::RecModule(_)
            | StructItem::ModuleType { .. }
            | StructItem::Open { .. }
            | StructItem::Include(_)
            | StructItem::Class(_)
            | StructItem::ClassType(_)
            | StructItem::FloatingAttr(_)
            | StructItem::Extension { .. } => {}
        });
    }
}

/// Emits inlay hints for unannotated parameters and binding types on a [`LetBinding`].
///
/// # Arguments
/// * `doc_text` - UTF-8 document text.
/// * `typed` - Elaborated [`TypedModule`].
/// * `arena` - Surface [`AstArena`].
/// * `b` - [`LetBinding`] node.
/// * `out` - Output `(LspPosition, label)` accumulator.
fn collect_let_binding_inlay_hints(
    doc_text: &str,
    typed: &TypedModule,
    arena: &AstArena,
    b: &LetBinding,
    out: &mut Vec<(LspPosition, String)>,
) {
    for param in &b.params {
        if let FuncParam::Val { pat, .. } = param {
            emit_unannotated_pat_hint(doc_text, typed, arena, *pat, out);
        }
    }
    if b.ty_constraint.is_none() {
        if b.params.is_empty() {
            emit_unannotated_pat_hint(doc_text, typed, arena, b.pat, out);
        } else if let Some(last_pos) = last_param_end_pos(doc_text, typed, arena, &b.params) {
            let _ = typed.expr_types.get(&b.expr).map(|&ret_ty| {
                out.push((last_pos, format!(": {}", typed.arena.format_type(ret_ty))));
            });
        }
    }
    collect_expr_inlay_hints(doc_text, typed, arena, b.expr, out);
}

/// Emits `: <inferred_type>` at the end of `pat_id` if `pat_id` is an unannotated `Pattern::Var`.
///
/// # Arguments
/// * `doc_text` - UTF-8 document text.
/// * `typed` - Elaborated [`TypedModule`].
/// * `arena` - Surface [`AstArena`].
/// * `pat_id` - Pattern handle.
/// * `out` - Output `(LspPosition, label)` accumulator.
fn emit_unannotated_pat_hint(
    doc_text: &str,
    typed: &TypedModule,
    arena: &AstArena,
    pat_id: PatId,
    out: &mut Vec<(LspPosition, String)>,
) {
    let _ = arena.get(pat_id).map(|pnode| {
        if let Pattern::Var(vn) = &pnode.kind {
            let vname = value_name_key(vn);
            if !vname.starts_with('_') {
                let _ = typed.pat_types.get(&pat_id).map(|&ty_id| {
                    let rng = sema_span_to_utf16_range(doc_text, typed, pnode.span);
                    out.push((rng.end, format!(": {}", typed.arena.format_type(ty_id))));
                });
            }
        }
    });
}

/// Returns the UTF-16 end coordinate of the last value parameter in `params`.
///
/// # Arguments
/// * `doc_text` - UTF-8 document text.
/// * `typed` - Elaborated [`TypedModule`].
/// * `arena` - Surface [`AstArena`].
/// * `params` - Formal parameter slice.
///
/// # Returns
/// Optional UTF-16 [`LspPosition`].
fn last_param_end_pos(
    doc_text: &str,
    typed: &TypedModule,
    arena: &AstArena,
    params: &[FuncParam],
) -> Option<LspPosition> {
    for p in params.iter().rev() {
        if let FuncParam::Val { pat, .. } = p {
            return arena
                .get(*pat)
                .ok()
                .map(|pnode| sema_span_to_utf16_range(doc_text, typed, pnode.span).end);
        }
    }
    None
}

/// Recursively walks an expression subtree to collect inlay hints on local `let` bindings and `fun` parameters.
///
/// # Arguments
/// * `doc_text` - UTF-8 document text.
/// * `typed` - Elaborated [`TypedModule`].
/// * `arena` - Surface [`AstArena`].
/// * `expr_id` - Expression handle.
/// * `out` - Output `(LspPosition, label)` accumulator.
fn collect_expr_inlay_hints(
    doc_text: &str,
    typed: &TypedModule,
    arena: &AstArena,
    expr_id: ExprId,
    out: &mut Vec<(LspPosition, String)>,
) {
    let _ = arena.get(expr_id).map(|enode| match &enode.kind {
        Expr::Let { bindings, body, .. } => {
            for b in bindings {
                collect_let_binding_inlay_hints(doc_text, typed, arena, b, out);
            }
            collect_expr_inlay_hints(doc_text, typed, arena, *body, out);
        }
        Expr::Function(FunctionExpr::Fun { params, body, .. }) => {
            for p in params {
                if let FuncParam::Val { pat, .. } = p {
                    emit_unannotated_pat_hint(doc_text, typed, arena, *pat, out);
                }
            }
            collect_expr_inlay_hints(doc_text, typed, arena, *body, out);
        }
        Expr::Function(FunctionExpr::Cases(arms)) => {
            for arm in arms {
                if let olang_syntax::ast::MatchRhs::Expr(rhs) = arm.rhs {
                    collect_expr_inlay_hints(doc_text, typed, arena, rhs, out);
                }
            }
        }
        Expr::Match { scrutinee, arms } => {
            collect_expr_inlay_hints(doc_text, typed, arena, *scrutinee, out);
            for arm in arms {
                if let olang_syntax::ast::MatchRhs::Expr(rhs) = arm.rhs {
                    collect_expr_inlay_hints(doc_text, typed, arena, rhs, out);
                }
            }
        }
        Expr::Apply { func, args } => {
            collect_expr_inlay_hints(doc_text, typed, arena, *func, out);
            for a in args {
                collect_expr_inlay_hints(doc_text, typed, arena, a.expr, out);
            }
        }
        Expr::Sequence { first, second } => {
            collect_expr_inlay_hints(doc_text, typed, arena, *first, out);
            collect_expr_inlay_hints(doc_text, typed, arena, *second, out);
        }
        Expr::IfThenElse {
            cond,
            then_br,
            else_br,
        } => {
            collect_expr_inlay_hints(doc_text, typed, arena, *cond, out);
            collect_expr_inlay_hints(doc_text, typed, arena, *then_br, out);
            if let Some(eb) = else_br {
                collect_expr_inlay_hints(doc_text, typed, arena, *eb, out);
            }
        }
        Expr::Ident(_)
        | Expr::Constant(_)
        | Expr::LetOp { .. }
        | Expr::LetLocalItem { .. }
        | Expr::Try { .. }
        | Expr::Tuple(_)
        | Expr::Construct { .. }
        | Expr::PolyVariant { .. }
        | Expr::Record { .. }
        | Expr::Field { .. }
        | Expr::SetField { .. }
        | Expr::Index { .. }
        | Expr::AtomicLoc { .. }
        | Expr::Array { .. }
        | Expr::While { .. }
        | Expr::For { .. }
        | Expr::Constraint { .. }
        | Expr::Coerce { .. }
        | Expr::SendMethod { .. }
        | Expr::NewInstance(_)
        | Expr::SetInstVar { .. }
        | Expr::CloneObject(_)
        | Expr::ImmediateObject(_)
        | Expr::PackModule { .. }
        | Expr::Assert(_)
        | Expr::Lazy(_)
        | Expr::Extension { .. }
        | Expr::Attributed { .. } => {}
    });
}

/// Recursively converts a [`DocItem`] (and its nested module/class children) into an LSP `DocumentSymbol`.
///
/// # Arguments
/// * `doc_text` - UTF-8 document text.
/// * `item` - [`DocItem`] to render.
///
/// # Returns
/// LSP `DocumentSymbol` JSON object.
fn doc_item_to_lsp_symbol(doc_text: &str, item: &DocItem) -> Value {
    let kind_code: u8 = match item.kind {
        DocItemKind::Module | DocItemKind::ModuleType => 2,
        DocItemKind::Class => 5,
        DocItemKind::Value => 12,
        DocItemKind::Type | DocItemKind::Exception => 23,
    };
    let r = one_based_token_utf16_range(doc_text, item.decl_line, 1);
    let children: Vec<Value> = item
        .children
        .iter()
        .map(|c| doc_item_to_lsp_symbol(doc_text, c))
        .collect();
    if children.is_empty() {
        json!({
            "name": item.name,
            "detail": item.signature,
            "kind": kind_code,
            "range": r,
            "selectionRange": r
        })
    } else {
        json!({
            "name": item.name,
            "detail": item.signature,
            "kind": kind_code,
            "range": r,
            "selectionRange": r,
            "children": children
        })
    }
}

/// Shifts `item.decl_line` (and all nested `children`) by `line_offset`.
///
/// # Arguments
/// * `item` - Mutable [`DocItem`].
/// * `line_offset` - 0-based line offset of the enclosing top-level sync chunk.
fn offset_doc_item_lines(item: &mut DocItem, line_offset: usize) {
    item.decl_line = item.decl_line.saturating_add(line_offset);
    for child in &mut item.children {
        offset_doc_item_lines(child, line_offset);
    }
}

/// Extracts hierarchical LSP `DocumentSymbol` objects from valid top-level sync chunks in a broken buffer.
///
/// # Arguments
/// * `path` - Logical file path (`.ml` or `.mli`).
/// * `doc_text` - Raw UTF-8 document text.
///
/// # Returns
/// Vector of hierarchical LSP `DocumentSymbol` JSON objects.
fn extract_recovering_doc_symbols(path: &Path, doc_text: &str) -> Vec<Value> {
    let mut out = Vec::new();
    for chunk in split_top_level_sync_chunks(doc_text) {
        if let Ok(mut dmod) = extract_module_docs(path, &chunk.raw_text) {
            let line_offset = chunk.start_line_1.saturating_sub(1);
            for item in &mut dmod.items {
                offset_doc_item_lines(item, line_offset);
                out.push(doc_item_to_lsp_symbol(doc_text, item));
            }
        }
    }
    out
}

/// Maps a [`Namespace`] to its LSP `SymbolKind` integer.
///
/// # Arguments
/// * `ns` - OCaml [`Namespace`].
///
/// # Returns
/// LSP `SymbolKind` code.
const fn namespace_to_symbol_kind(ns: Namespace) -> u8 {
    match ns {
        Namespace::Module | Namespace::ModuleType => 2,
        Namespace::Class | Namespace::ClassType => 5,
        Namespace::Label | Namespace::InstVar => 8,
        Namespace::Value => 12,
        Namespace::Constructor => 22,
        Namespace::Type => 23,
    }
}

/// Maps a serialized `.ocmt` namespace tag string (`"val"`, `"type"`, ...) to its LSP `SymbolKind` code.
///
/// # Arguments
/// * `ns` - Namespace tag string.
///
/// # Returns
/// LSP `SymbolKind` code.
fn ns_str_to_symbol_kind(ns: &str) -> u8 {
    match ns {
        "module" | "modtype" => 2,
        "class" | "classtype" => 5,
        "field" | "ivar" => 8,
        "ctor" => 22,
        "type" => 23,
        _ => 12,
    }
}

/// Case-insensitive substring and ordered-subsequence fuzzy matcher for `workspace/symbol`.
///
/// # Arguments
/// * `candidate` - Candidate symbol name.
/// * `query` - User search string (empty matches all).
///
/// # Returns
/// `true` if `query` is a case-insensitive substring or subsequence of `candidate`.
fn fuzzy_or_substring_match(candidate: &str, query: &str) -> bool {
    if query.is_empty() {
        return true;
    }
    let cand_low = candidate.to_ascii_lowercase();
    let q_low = query.to_ascii_lowercase();
    if cand_low.contains(&q_low) {
        return true;
    }
    let mut q_chars = q_low.chars().peekable();
    for ch in cand_low.chars() {
        if q_chars.peek() == Some(&ch) {
            let _ = q_chars.next();
        }
    }
    q_chars.peek().is_none()
}

/// Locates the UTF-16 [`LspRange`] of a declaration `member` (or line 0 when `member` is `None`) in `source`.
///
/// # Arguments
/// * `path` - Logical file path (`.ml` or `.mli`).
/// * `source` - UTF-8 source text.
/// * `member` - Optional declaration identifier.
///
/// # Returns
/// UTF-16 [`LspRange`], if found.
fn find_decl_range_in_source(path: &Path, source: &str, member: Option<&str>) -> Option<LspRange> {
    let Some(target) = member else {
        return Some(LspRange::default());
    };
    if let Ok(dmod) = extract_module_docs(path, source) {
        for item in &dmod.items {
            if item.name == target {
                let raw_ln = source
                    .split('\n')
                    .nth(item.decl_line.saturating_sub(1))
                    .unwrap_or("");
                let ln = raw_ln.strip_suffix('\r').unwrap_or(raw_ln);
                if let Some(bpos) = find_whole_word_in_line(ln, target) {
                    let prefix = ln.get(..bpos).unwrap_or("");
                    let char_col_1 = prefix.chars().count().saturating_add(1);
                    return Some(logical_ident_utf16_range(
                        source,
                        item.decl_line,
                        char_col_1,
                        target,
                    ));
                }
                return Some(one_based_token_utf16_range(source, item.decl_line, 1));
            }
        }
    }
    for (idx, raw_ln) in source.split('\n').enumerate() {
        let ln = raw_ln.strip_suffix('\r').unwrap_or(raw_ln);
        let t = ln.trim_start();
        let is_decl = [
            "let ",
            "val ",
            "type ",
            "module ",
            "exception ",
            "external ",
            "class ",
        ]
        .iter()
        .any(|kw| t.starts_with(kw));
        if is_decl && let Some(bpos) = find_whole_word_in_line(ln, target) {
            let prefix = ln.get(..bpos).unwrap_or("");
            let char_col_1 = prefix.chars().count().saturating_add(1);
            return Some(logical_ident_utf16_range(
                source,
                idx.saturating_add(1),
                char_col_1,
                target,
            ));
        }
    }
    None
}

/// Finds the byte offset of whole-word identifier `word` inside `line`, if present.
///
/// # Arguments
/// * `line` - Single line string.
/// * `word` - Target identifier.
///
/// # Returns
/// Byte offset of `word` within `line`.
fn find_whole_word_in_line(line: &str, word: &str) -> Option<usize> {
    let mut from: usize = 0;
    while let Some(rel) = line.get(from..).and_then(|s| s.find(word)) {
        let pos = from.saturating_add(rel);
        let after = pos.saturating_add(word.len());
        let before_ok = line
            .get(..pos)
            .and_then(|s| s.chars().last())
            .is_none_or(|c| !olang_types::compiler::is_ocaml_ident_continue(c));
        let after_ok = line
            .get(after..)
            .and_then(|s| s.chars().next())
            .is_none_or(|c| !olang_types::compiler::is_ocaml_ident_continue(c));
        if before_ok && after_ok {
            return Some(pos);
        }
        from = pos.saturating_add(1);
    }
    None
}

/// Tokenizes `source` and returns UTF-16 [`LspRange`]s of `<mod_name>.<sym_name>` member tokens.
///
/// # Arguments
/// * `path` - File path.
/// * `source` - UTF-8 OCaml text.
/// * `mod_name` - Qualifying module name (`"Helper"`).
/// * `sym_name` - Target member identifier (`"scale"`).
///
/// # Returns
/// Vector of UTF-16 [`LspRange`]s covering `<sym_name>` in `<mod_name>.<sym_name>`.
fn find_qualified_token_occurrences(
    path: &Path,
    source: &str,
    mod_name: &str,
    sym_name: &str,
) -> Vec<LspRange> {
    let Ok((tokens, _, smap)) = tokenize_with_comments(path, source) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut i: usize = 0;
    while i < tokens.len() {
        if let Some([t0, t1, t2, ..]) = tokens.get(i..)
            && let TokenKind::Upper(u) = &t0.kind
            && u.as_str() == mod_name
            && matches!(t1.kind, TokenKind::Dot)
        {
            let matched_name = if let TokenKind::Lower(l) = &t2.kind {
                (l.as_str() == sym_name).then_some(l.as_str())
            } else if let TokenKind::Upper(u2) = &t2.kind {
                (u2.as_str() == sym_name).then_some(u2.as_str())
            } else {
                None
            };
            if let Some(m) = matched_name {
                let loc = smap.resolve_offset(t2.span.start());
                out.push(logical_ident_utf16_range(
                    source,
                    loc.line.get(),
                    loc.column.get(),
                    m,
                ));
                i = i.saturating_add(3);
                continue;
            }
        }
        i = i.saturating_add(1);
    }
    out
}

/// Checks whether `(ns, name)` is exported in `body`.
///
/// # Arguments
/// * `body` - [`ModuleSigBody`].
/// * `ns` - [`Namespace`].
/// * `name` - Identifier name.
///
/// # Returns
/// `true` if exported on the module signature.
fn is_top_level_exported(body: &ModuleSigBody, ns: Namespace, name: &str) -> bool {
    match ns {
        Namespace::Value | Namespace::InstVar => body.values.contains_key(name),
        Namespace::Type => body.types.contains_key(name),
        Namespace::Constructor => body.ctors.contains_key(name),
        Namespace::Label => body.fields.contains_key(name),
        Namespace::Module => body.modules.contains_key(name),
        Namespace::ModuleType => body.mod_types.contains_key(name),
        Namespace::Class => body.classes.contains_key(name),
        Namespace::ClassType => body.class_types.contains_key(name),
    }
}

/// Validates that `name` is a non-keyword OCaml value/type/module identifier suitable for rename.
///
/// # Arguments
/// * `name` - Candidate identifier string.
///
/// # Returns
/// `true` when `name` is a valid non-keyword OCaml identifier.
fn is_valid_rename_ident(name: &str) -> bool {
    let mut cs = name.chars();
    let Some(first) = cs.next() else {
        return false;
    };
    if name == "_"
        || name == "__olang_typed_hole"
        || olang_syntax::lexer::Keyword::from_ident(name).is_some()
    {
        return false;
    }
    let valid_start =
        olang_types::compiler::is_ocaml_lower_start(first) || first.is_ascii_uppercase();
    valid_start && cs.all(olang_types::compiler::is_ocaml_ident_continue)
}

/// Encodes LSP `textDocument/semanticTokens/full` delta-packed `[dLine, dChar, lenUtf16, typeIdx, modMask]` values.
///
/// Legend indices:
/// `0 = keyword`, `1 = namespace`, `2 = type`, `3 = function`, `4 = variable`,
/// `5 = enumMember`, `6 = string`, `7 = number`, `8 = operator`, `9 = property`.
///
/// # Arguments
/// * `doc` - Active [`OpenDoc`].
/// * `typed_opt` - Optional elaborated [`TypedModule`].
///
/// # Returns
/// Delta-encoded `Vec<u32>`.
fn encode_semantic_tokens_utf16(doc: &OpenDoc, typed_opt: Option<&TypedModule>) -> Vec<u32> {
    let Ok((tokens, _, smap)) = tokenize_with_comments(&doc.path, &doc.text) else {
        return Vec::new();
    };
    let mut raw_tokens: Vec<(usize, usize, usize, u32, u32)> = Vec::new();
    for tok in &tokens {
        let sloc = smap.resolve_offset(tok.span.start());
        let eloc = smap.resolve_offset(tok.span.end());
        let spos = logical_loc_to_utf16_pos(&doc.text, sloc.line.get(), sloc.column.get());
        let epos = logical_loc_to_utf16_pos(&doc.text, eloc.line.get(), eloc.column.get());
        if spos.line != epos.line || epos.character <= spos.character {
            continue;
        }
        let len_u16 = epos.character.saturating_sub(spos.character);
        if let Some((ty_idx, mod_mask)) =
            classify_semantic_token(&doc.text, &tok.kind, spos, typed_opt)
        {
            raw_tokens.push((spos.line, spos.character, len_u16, ty_idx, mod_mask));
        }
    }
    raw_tokens.sort_by_key(|&(ln, ch, _, _, _)| (ln, ch));

    let mut data = Vec::with_capacity(raw_tokens.len().saturating_mul(5));
    let mut prev_line: usize = 0;
    let mut prev_char: usize = 0;
    for (ln, ch, len_u16, ty_idx, mod_mask) in raw_tokens {
        let d_line = ln.saturating_sub(prev_line);
        let d_char = if d_line == 0 {
            ch.saturating_sub(prev_char)
        } else {
            ch
        };
        data.push(u32::try_from(d_line).unwrap_or(0));
        data.push(u32::try_from(d_char).unwrap_or(0));
        data.push(u32::try_from(len_u16).unwrap_or(1));
        data.push(ty_idx);
        data.push(mod_mask);
        prev_line = ln;
        prev_char = ch;
    }
    data
}

/// Classifies a single lexical [`TokenKind`] at `pos` into `(token_type_index, modifier_bitmask)`.
///
/// # Arguments
/// * `doc_text` - UTF-8 document text.
/// * `kind` - Lexical [`TokenKind`].
/// * `pos` - Token start UTF-16 [`LspPosition`].
/// * `typed_opt` - Optional [`TypedModule`].
///
/// # Returns
/// `Some((type_idx, mod_mask))` for highlighted tokens.
fn classify_semantic_token(
    doc_text: &str,
    kind: &TokenKind,
    pos: LspPosition,
    typed_opt: Option<&TypedModule>,
) -> Option<(u32, u32)> {
    match kind {
        TokenKind::Keyword(_) | TokenKind::LetOp(_) => Some((0, 0)),
        TokenKind::TypeVar(_) => Some((2, 0)),
        TokenKind::StringLit(_) | TokenKind::RawStringLit(_, _) | TokenKind::CharLit(_) => {
            Some((6, 0))
        }
        TokenKind::IntLit(_, _) | TokenKind::FloatLit(_) => Some((7, 0)),
        TokenKind::PrefixOp(_)
        | TokenKind::InfixOp(_)
        | TokenKind::Arrow
        | TokenKind::LeftArrow
        | TokenKind::Equal
        | TokenKind::ColonColon
        | TokenKind::ColonEqual
        | TokenKind::PlusEqual => Some((8, 0)),
        TokenKind::BacktickTag(_) => Some((5, 0)),
        TokenKind::TildeLabel(_)
        | TokenKind::TildePun(_)
        | TokenKind::OptLabel(_)
        | TokenKind::OptPun(_) => Some((9, 0)),
        TokenKind::Upper(u) => Some(classify_upper_semantic_token(
            doc_text,
            u.as_str(),
            pos,
            typed_opt,
        )),
        TokenKind::Lower(_) => Some(classify_lower_semantic_token(doc_text, pos, typed_opt)),
        TokenKind::Underscore
        | TokenKind::LParen
        | TokenKind::RParen
        | TokenKind::LBracket
        | TokenKind::RBracket
        | TokenKind::LBrace
        | TokenKind::RBrace
        | TokenKind::LArray
        | TokenKind::RArray
        | TokenKind::LObjCopy
        | TokenKind::RObjCopy
        | TokenKind::LBracketGt
        | TokenKind::LBracketLt
        | TokenKind::LBracketAt
        | TokenKind::LBracketAtAt
        | TokenKind::LBracketAtAtAt
        | TokenKind::LBracketPercent
        | TokenKind::LBracketPercentPercent
        | TokenKind::Comma
        | TokenKind::Semi
        | TokenKind::SemiSemi
        | TokenKind::Colon
        | TokenKind::Coerce
        | TokenKind::Pipe
        | TokenKind::Dot
        | TokenKind::DotDot
        | TokenKind::Hash
        | TokenKind::Question
        | TokenKind::Tilde
        | TokenKind::Quote
        | TokenKind::Eof => None,
    }
}

/// Classifies an uppercase `TokenKind::Upper` token into `(token_type_index, modifier_bitmask)`.
///
/// # Arguments
/// * `doc_text` - UTF-8 document text.
/// * `ident` - Uppercase identifier text.
/// * `pos` - Token start UTF-16 [`LspPosition`].
/// * `typed_opt` - Optional [`TypedModule`].
///
/// # Returns
/// `(type_idx, mod_mask)` pair.
fn classify_upper_semantic_token(
    doc_text: &str,
    ident: &str,
    pos: LspPosition,
    typed_opt: Option<&TypedModule>,
) -> (u32, u32) {
    if let Some(typed) = typed_opt
        && let Some((_, ns, _, _)) = find_symbol_occurrence_at(doc_text, typed, pos)
    {
        let is_decl = u32::from(is_symbol_def_at(doc_text, typed, pos));
        let idx = if ns == Namespace::Constructor { 5 } else { 1 };
        return (idx, is_decl);
    }
    let is_mod = typed_opt.is_some_and(|t| {
        t.sig_body.modules.contains_key(ident) || t.external_modules.contains_key(ident)
    });
    (if is_mod { 1 } else { 5 }, 0)
}

/// Classifies a lowercase `TokenKind::Lower` token into `(token_type_index, modifier_bitmask)`.
///
/// # Arguments
/// * `doc_text` - UTF-8 document text.
/// * `pos` - Token start UTF-16 [`LspPosition`].
/// * `typed_opt` - Optional [`TypedModule`].
///
/// # Returns
/// `(type_idx, mod_mask)` pair.
fn classify_lower_semantic_token(
    doc_text: &str,
    pos: LspPosition,
    typed_opt: Option<&TypedModule>,
) -> (u32, u32) {
    if let Some(typed) = typed_opt
        && let Some((_, ns, sch_opt, _)) = find_symbol_occurrence_at(doc_text, typed, pos)
    {
        let is_decl = u32::from(is_symbol_def_at(doc_text, typed, pos));
        let idx = match ns {
            Namespace::Type | Namespace::Class | Namespace::ClassType => 2,
            Namespace::Label | Namespace::InstVar => 9,
            Namespace::Value => {
                let is_fn = sch_opt.is_some_and(|s| {
                    let r = typed.arena.peel_head_type(s.body);
                    typed
                        .arena
                        .get(r)
                        .is_ok_and(|ty| matches!(ty, Ty::Arrow { .. } | Ty::ModArrow { .. }))
                });
                if is_fn { 3 } else { 4 }
            }
            Namespace::Constructor | Namespace::Module | Namespace::ModuleType => 1,
        };
        return (idx, is_decl);
    }
    (4, 0)
}

/// Checks whether `pos` coincides with the definition site of a [`SymbolDef`] in `typed`.
///
/// # Arguments
/// * `doc_text` - UTF-8 document text.
/// * `typed` - Elaborated [`TypedModule`].
/// * `pos` - Token start [`LspPosition`].
///
/// # Returns
/// `true` if `pos` is a `DEF` site.
fn is_symbol_def_at(doc_text: &str, typed: &TypedModule, pos: LspPosition) -> bool {
    typed.symbols.defs().iter().any(|d| {
        d.loc.as_ref().is_some_and(|loc| {
            logical_loc_to_utf16_pos(doc_text, loc.line.get(), loc.column.get()) == pos
        })
    })
}

/// Emits `"quickfix"` code actions inserting missing `match` / `function` arms from `W8` counterexample warnings.
///
/// # Arguments
/// * `doc` - Active [`OpenDoc`].
/// * `req_range` - Requested [`LspRange`].
/// * `analyzed` - [`AnalyzedBuffer`].
/// * `actions` - Destination `CodeAction` list.
fn collect_w8_missing_arm_actions(
    doc: &OpenDoc,
    req_range: LspRange,
    analyzed: &AnalyzedBuffer,
    actions: &mut Vec<Value>,
) {
    let Some(typed) = &analyzed.typed else {
        return;
    };
    for diag in &analyzed.diagnostics {
        if diag.code.as_deref() != Some("W8") || !ranges_overlap(diag.range, req_range) {
            continue;
        }
        let found = diag
            .message
            .split_once("(missing: ")
            .and_then(|(_, after_missing)| after_missing.rsplit_once(')'))
            .and_then(|(witness, _)| {
                find_enclosing_match_end_pos(&doc.text, typed, diag.range.start)
                    .map(|insert_pos| (witness, insert_pos))
            });
        let _ = found.map(|(witness, insert_pos)| {
            let new_arm = format!("\n  | {witness} -> failwith \"todo\"");
            let mut changes = serde_json::Map::new();
            changes.insert(
                doc.uri.clone(),
                json!([{
                    "range": { "start": insert_pos, "end": insert_pos },
                    "newText": new_arm
                }]),
            );
            actions.push(json!({
                "title": format!("Insert missing match case '| {witness} -> ...'"),
                "kind": "quickfix",
                "edit": { "changes": Value::Object(changes) }
            }));
        });
    }
}

/// Finds the UTF-16 end coordinate of the last arm of the `match` or `function` expression at `match_start`.
///
/// # Arguments
/// * `doc_text` - UTF-8 document text.
/// * `typed` - Elaborated [`TypedModule`].
/// * `match_start` - UTF-16 start coordinate of the `W8` warning.
///
/// # Returns
/// UTF-16 [`LspPosition`] at the end of the last arm.
fn find_enclosing_match_end_pos(
    doc_text: &str,
    typed: &TypedModule,
    match_start: LspPosition,
) -> Option<LspPosition> {
    let ast_unit = typed.ast_unit.as_ref()?;
    let mut best: Option<(usize, LspPosition)> = None;
    for &expr_id in typed.expr_types.keys() {
        let _ = ast_unit.arena.get(expr_id).map(|enode| {
            if let Expr::Match { arms, .. } | Expr::Function(FunctionExpr::Cases(arms)) =
                &enode.kind
            {
                let _ = arms.last().map(|last_arm| {
                    let rng = sema_span_to_utf16_range(doc_text, typed, enode.span);
                    if match_start >= rng.start && match_start <= rng.end {
                        let len = enode
                            .span
                            .end()
                            .get()
                            .saturating_sub(enode.span.start().get());
                        let arm_end = sema_span_to_utf16_range(doc_text, typed, last_arm.span).end;
                        if best.as_ref().is_none_or(|(blen, _)| len <= *blen) {
                            best = Some((len, arm_end));
                        }
                    }
                });
            }
        });
    }
    best.map(|(_, pos)| pos)
}

/// Emits `"refactor.rewrite"` Merlin `destruct` / case-split actions for variables of `bool`, `option`, `list`, `result`, or user variant type.
///
/// # Arguments
/// * `doc` - Active [`OpenDoc`].
/// * `req_range` - Requested [`LspRange`].
/// * `typed_opt` - Optional [`TypedModule`].
/// * `actions` - Destination `CodeAction` list.
fn collect_destruct_variable_actions(
    doc: &OpenDoc,
    req_range: LspRange,
    typed_opt: Option<&TypedModule>,
    actions: &mut Vec<Value>,
) {
    let Some(typed) = typed_opt else {
        return;
    };
    let Some((var_name, ns, sch_opt, var_range)) =
        find_symbol_occurrence_at(&doc.text, typed, req_range.start)
    else {
        return;
    };
    let Some(tid) = (ns == Namespace::Value)
        .then_some(sch_opt)
        .flatten()
        .map(|s| s.body)
    else {
        return;
    };
    let ctors = synthesize_destruct_patterns(&typed.arena, tid);
    if ctors.is_empty() {
        return;
    }
    let is_pat_site = is_symbol_def_at(&doc.text, typed, var_range.start);
    let replacement = if is_pat_site {
        ctors.join(" | ")
    } else {
        let arms: Vec<String> = ctors
            .iter()
            .map(|c| format!("| {c} -> failwith \"todo\""))
            .collect();
        format!("(match {var_name} with {})", arms.join(" "))
    };
    let mut changes = serde_json::Map::new();
    changes.insert(
        doc.uri.clone(),
        json!([{ "range": var_range, "newText": replacement }]),
    );
    actions.push(json!({
        "title": format!("Destruct '{var_name}' into {} cases", ctors.len()),
        "kind": "refactor.rewrite",
        "edit": { "changes": Value::Object(changes) }
    }));
}

/// Enumerates constructor pattern strings for `bool`, `option`, `list`, `result`, or nominal `SemTypeKind::Variant` types.
///
/// # Arguments
/// * `arena` - [`olang_sema::types::TypeArena`].
/// * `ty_id` - Target [`TypeId`].
///
/// # Returns
/// Non-empty constructor pattern list when destructible, otherwise empty.
fn synthesize_destruct_patterns(
    arena: &olang_sema::types::TypeArena,
    ty_id: TypeId,
) -> Vec<String> {
    let head = arena.peel_head_type(ty_id);
    arena
        .get(head)
        .ok()
        .map_or_else(Vec::new, |node| match node {
            Ty::Prim(PrimTy::Bool) => vec![String::from("true"), String::from("false")],
            Ty::Constr { stamp, .. } if *stamp == builtin_stamps::OPTION => {
                vec![String::from("None"), String::from("Some v")]
            }
            Ty::Constr { stamp, .. } if *stamp == builtin_stamps::LIST => {
                vec![String::from("[]"), String::from("hd :: tl")]
            }
            Ty::Constr { stamp, .. } if *stamp == builtin_stamps::RESULT => {
                vec![String::from("Ok v"), String::from("Error err")]
            }
            Ty::Constr { stamp, .. } => arena.get_type_decl(*stamp).map_or_default(|decl| {
                let SemTypeKind::Variant(ctors) = &decl.kind else {
                    return Vec::new();
                };
                ctors
                    .iter()
                    .map(|c| match &c.payload {
                        CtorPayload::Nullary => c.name.clone(),
                        CtorPayload::Tuple(ts) => {
                            if ts.len() <= 1 {
                                format!("{} v", c.name)
                            } else {
                                let vs: Vec<String> =
                                    (0..ts.len()).map(|i| format!("v{i}")).collect();
                                format!("{} ({})", c.name, vs.join(", "))
                            }
                        }
                        CtorPayload::InlineRecord(fs) => {
                            let fnames: Vec<&str> = fs.iter().map(|f| f.name.as_str()).collect();
                            format!("{} {{ {} }}", c.name, fnames.join("; "))
                        }
                    })
                    .collect()
            }),
            Ty::Var(_)
            | Ty::Prim(_)
            | Ty::Tuple(_)
            | Ty::Arrow { .. }
            | Ty::ModArrow { .. }
            | Ty::Skolem(_)
            | Ty::Poly(_)
            | Ty::PolyVariant(_)
            | Ty::Object(_)
            | Ty::Package { .. } => Vec::new(),
        })
}

/// Emits code actions filling a `_` wildcard / typed hole at `req_range` with type-compatible in-scope bindings or default values.
///
/// # Arguments
/// * `doc` - Active [`OpenDoc`].
/// * `req_range` - Requested [`LspRange`].
/// * `typed_opt` - Optional [`TypedModule`].
/// * `actions` - Destination `CodeAction` list.
fn collect_typed_hole_fill_actions(
    doc: &OpenDoc,
    req_range: LspRange,
    typed_opt: Option<&TypedModule>,
    actions: &mut Vec<Value>,
) {
    let Some(hole_range) = locate_underscore_hole_at(&doc.text, req_range.start) else {
        return;
    };
    let Some(typed) = typed_opt else {
        return;
    };
    let hole_tid_opt = find_innermost_type_id_at(&doc.text, typed, hole_range.start);
    let expected_ty_str = hole_tid_opt.map(|tid| typed.arena.format_type(tid));
    let is_poly = expected_ty_str
        .as_deref()
        .is_none_or(|s| s.starts_with('\''));

    let mut candidates = Vec::new();
    for snap in &typed.scope_snapshots {
        let sr = sema_span_to_utf16_range(&doc.text, typed, snap.span);
        if (sr.start..=sr.end).contains(&hole_range.start) {
            for (vname, vty) in &snap.values {
                if vname != "__olang_typed_hole"
                    && (is_poly || expected_ty_str.as_deref() == Some(vty.as_str()))
                    && !candidates.contains(vname)
                {
                    candidates.push(vname.clone());
                }
            }
        }
    }
    let hole_line_1 = hole_range.start.line.saturating_add(1);
    for (def, sch) in typed
        .symbols
        .defs()
        .iter()
        .rev()
        .filter_map(|d| d.scheme.as_ref().map(|s| (d, s)))
    {
        if def.loc.as_ref().is_some_and(|l| {
            l.file != Path::new("__olang_prelude__.ml") && l.line.get() <= hole_line_1
        }) {
            let dty = typed.arena.format_scheme(sch);
            if (is_poly || expected_ty_str.as_deref() == Some(dty.as_str()))
                && !candidates.contains(&def.name)
            {
                candidates.push(def.name.clone());
            }
        }
    }
    if let Some(tid) = hole_tid_opt
        && let Some(def_val) = default_value_for_type(&typed.arena, tid)
    {
        candidates.push(def_val);
    }

    for cand in candidates.into_iter().take(5) {
        let mut changes = serde_json::Map::new();
        changes.insert(
            doc.uri.clone(),
            json!([{ "range": hole_range, "newText": cand }]),
        );
        actions.push(json!({
            "title": format!("Fill hole with '{cand}'"),
            "kind": "quickfix",
            "edit": { "changes": Value::Object(changes) }
        }));
    }
}

/// Checks if `pos` touches a standalone `_` hole token in `text` and returns its UTF-16 [`LspRange`].
///
/// # Arguments
/// * `text` - UTF-8 document text.
/// * `pos` - Cursor [`LspPosition`].
///
/// # Returns
/// UTF-16 [`LspRange`] of `_`, if found at `pos`.
fn locate_underscore_hole_at(text: &str, pos: LspPosition) -> Option<LspRange> {
    let bpos = utf16_position_to_byte_offset(text, pos);
    for cand_b in [bpos, bpos.saturating_sub(1)] {
        if text.as_bytes().get(cand_b) == Some(&b'_') {
            let before_ok = text
                .get(..cand_b)
                .and_then(|s| s.chars().last())
                .is_none_or(|c| !olang_types::compiler::is_ocaml_ident_continue(c));
            let after_ok = text
                .get(cand_b.saturating_add(1)..)
                .and_then(|s| s.chars().next())
                .is_none_or(|c| !olang_types::compiler::is_ocaml_ident_continue(c));
            if before_ok && after_ok {
                let s = byte_offset_to_utf16_position(text, cand_b);
                return Some(LspRange {
                    start: s,
                    end: LspPosition {
                        line: s.line,
                        character: s.character.saturating_add(1),
                    },
                });
            }
        }
    }
    None
}

/// Synthesizes a canonical default OCaml value literal or nullary constructor for `ty_id`.
///
/// # Arguments
/// * `arena` - [`olang_sema::types::TypeArena`].
/// * `ty_id` - Expected [`TypeId`].
///
/// # Returns
/// Optional default expression/pattern text.
fn default_value_for_type(arena: &olang_sema::types::TypeArena, ty_id: TypeId) -> Option<String> {
    let head = arena.peel_head_type(ty_id);
    arena.get(head).ok().and_then(|ty| match ty {
        Ty::Prim(PrimTy::Unit) => Some(String::from("()")),
        Ty::Prim(PrimTy::Bool) => Some(String::from("false")),
        Ty::Prim(PrimTy::Int) => Some(String::from("0")),
        Ty::Prim(PrimTy::Float) => Some(String::from("0.0")),
        Ty::Prim(PrimTy::String) => Some(String::from("\"\"")),
        Ty::Prim(PrimTy::Char) => Some(String::from("'a'")),
        Ty::Constr { stamp, .. } if *stamp == builtin_stamps::OPTION => Some(String::from("None")),
        Ty::Constr { stamp, .. } if *stamp == builtin_stamps::LIST => Some(String::from("[]")),
        Ty::Constr { stamp, .. } => {
            let decl = arena.get_type_decl(*stamp)?;
            if let SemTypeKind::Variant(ctors) = &decl.kind {
                for c in ctors {
                    if matches!(c.payload, CtorPayload::Nullary) {
                        return Some(c.name.clone());
                    }
                }
            }
            None
        }
        Ty::Prim(
            PrimTy::Int32 | PrimTy::Int64 | PrimTy::Nativeint | PrimTy::Bytes | PrimTy::Exn,
        )
        | Ty::Var(_)
        | Ty::Tuple(_)
        | Ty::Arrow { .. }
        | Ty::ModArrow { .. }
        | Ty::Skolem(_)
        | Ty::Poly(_)
        | Ty::PolyVariant(_)
        | Ty::Object(_)
        | Ty::Package { .. } => None,
    })
}

/// Reports whether two UTF-16 [`LspRange`]s overlap or touch.
///
/// # Arguments
/// * `a` - First [`LspRange`].
/// * `b` - Second [`LspRange`].
///
/// # Returns
/// `true` if `a` and `b` intersect.
fn ranges_overlap(a: LspRange, b: LspRange) -> bool {
    a.start <= b.end && b.start <= a.end
}

/// Appends `path` to `list` if not already present.
///
/// # Arguments
/// * `list` - Path vector.
/// * `path` - Candidate [`PathBuf`].
fn push_unique_path(list: &mut Vec<PathBuf>, path: PathBuf) {
    if !list.contains(&path) {
        list.push(path);
    }
}

/// Appends `diag` to `out` if its `(range, severity, message)` key has not been seen yet.
///
/// # Arguments
/// * `out` - Diagnostic vector.
/// * `seen` - Deduplication set.
/// * `diag` - Candidate [`LspDiagnostic`].
fn push_unique_diag(
    out: &mut Vec<LspDiagnostic>,
    seen: &mut BTreeSet<(LspRange, u8, String)>,
    diag: LspDiagnostic,
) {
    let key = (diag.range, diag.severity, diag.message.clone());
    if seen.insert(key) {
        out.push(diag);
    }
}

/// Capitalizes the first ASCII character of `s`.
///
/// # Arguments
/// * `s` - Input string slice.
///
/// # Returns
/// Capitalized string.
fn capitalize_ascii(s: &str) -> String {
    let mut cs = s.chars();
    cs.next().map_or_else(String::new, |first| {
        let mut out = String::with_capacity(s.len());
        out.push(first.to_ascii_uppercase());
        out.push_str(cs.as_str());
        out
    })
}

/// Uncapitalizes the first ASCII character of `s`.
///
/// # Arguments
/// * `s` - Input string slice.
///
/// # Returns
/// Uncapitalized string.
fn uncapitalize_ascii(s: &str) -> String {
    let mut cs = s.chars();
    cs.next().map_or_else(String::new, |first| {
        let mut out = String::with_capacity(s.len());
        out.push(first.to_ascii_lowercase());
        out.push_str(cs.as_str());
        out
    })
}

/// Appends a `JSON-RPC 2.0` success response if `id` is `Some`.
///
/// # Arguments
/// * `id` - Optional request ID.
/// * `result` - Result JSON payload.
/// * `out` - Outgoing message vector.
fn push_ok_response(id: Option<Value>, result: Value, out: &mut Vec<Value>) {
    if let Some(req_id) = id {
        let mut obj = serde_json::Map::with_capacity(3);
        obj.insert(String::from("jsonrpc"), Value::String(String::from("2.0")));
        obj.insert(String::from("id"), req_id);
        obj.insert(String::from("result"), result);
        out.push(Value::Object(obj));
    }
}

/// Constructs an [`OlangError::LspProtocol`] error.
///
/// # Arguments
/// * `method` - Stage or RPC method.
/// * `reason` - Error details.
///
/// # Returns
/// [`OlangError::LspProtocol`].
fn lsp_err(method: &str, reason: impl Into<String>) -> OlangError {
    OlangError::LspProtocol {
        method: method.to_owned(),
        reason: reason.into(),
    }
}

/// Converts a frontend/semantic [`OlangError`] into a UTF-16 positioned [`LspDiagnostic`].
///
/// # Arguments
/// * `text` - Document text.
/// * `err` - Compiler [`OlangError`].
///
/// # Returns
/// Error [`LspDiagnostic`] (`severity == 1`).
fn error_to_lsp_diagnostic(text: &str, err: &OlangError) -> LspDiagnostic {
    let (line_1, col_1, msg) = extract_error_coords(err);
    LspDiagnostic {
        range: one_based_token_utf16_range(text, line_1, col_1),
        severity: 1,
        code: None,
        source: String::from("olang-sema"),
        message: msg,
    }
}

/// Extracts `(1_based_line, 1_based_col, message)` from a diagnostic-bearing [`OlangError`].
///
/// # Arguments
/// * `err` - [`OlangError`].
///
/// # Returns
/// `Some((line_1, col_1, clean_message))` when formatted as `<file>:<line>:<col>: error: <msg>`.
fn try_extract_error_coords(err: &OlangError) -> Option<(usize, usize, String)> {
    let diag_line = err.format_compiler_diagnostic()?;
    let (prefix, msg) = diag_line.split_once(": error: ")?;
    let mut rev = prefix.rsplitn(3, ':');
    let cl = rev.next()?.parse::<usize>().ok()?;
    let ln = rev.next()?.parse::<usize>().ok()?;
    Some((ln, cl, msg.to_owned()))
}

/// Extracts 1-based `(line, column, detail_message)` coordinates from an [`OlangError`].
///
/// # Arguments
/// * `err` - Diagnostic error value.
///
/// # Returns
/// `(line, column, message)`, defaulting to `(1, 1, err.to_string())` when unparsed.
fn extract_error_coords(err: &OlangError) -> (usize, usize, String) {
    try_extract_error_coords(err).unwrap_or_else(|| (1, 1, err.to_string()))
}

/// Extracts `symbol_name -> markdown_docstring` from `text`, falling back to valid synchronization
/// chunks when `text` contains broken top-level items.
///
/// # Arguments
/// * `path` - Logical file path (`.ml` or `.mli`).
/// * `text` - Raw UTF-8 document text.
///
/// # Returns
/// Map from symbol identifier to formatted Markdown docstring.
fn extract_docstrings_recovering(path: &Path, text: &str) -> BTreeMap<String, String> {
    let direct = extract_hover_docstrings_by_name(path, text);
    if !direct.is_empty() {
        return direct;
    }
    let mut merged = BTreeMap::new();
    let mut pending_comments = String::new();
    for chunk in split_top_level_sync_chunks(text) {
        let first_line = chunk
            .raw_text
            .lines()
            .find(|l| !l.trim().is_empty())
            .unwrap_or("");
        if !is_column0_sync_boundary(first_line) {
            pending_comments.push_str(&chunk.raw_text);
            pending_comments.push('\n');
            continue;
        }
        let combined = if pending_comments.is_empty() {
            chunk.raw_text
        } else {
            let mut c = std::mem::take(&mut pending_comments);
            c.push_str(&chunk.raw_text);
            c
        };
        for (k, v) in extract_hover_docstrings_by_name(path, &combined) {
            merged.entry(k).or_insert(v);
        }
    }
    merged
}
