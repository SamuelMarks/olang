// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Hexagonal `JSON-RPC 2.0` transport, UTF-16/URI framing, `.merlin` parser, and `LspServer` types (`olang-lsp`).

/// Dot-qualified/record/object/lexical completion, signature help, and Hindley-Milner inlay hints.
mod completion_and_hints;
/// Type/odoc hover rendering, go-to-definition/type-definition, `.ml`<->`.mli` switch, and symbol queries.
mod nav_and_hover;
/// Scope-aware multi-file rename, find-references, and quick-fix code actions.
mod refactor_and_actions;
/// JSON-RPC lifecycle/request dispatcher, workspace discovery, and broken-buffer recovery.
mod server_dispatch;
/// Embedded `Stdlib` interface graph, `LspOverlayFs`, `OpenDoc`, and UTF-16 incremental sync.
mod stdlib_and_overlay;

use self::nav_and_hover::find_symbol_occurrence_at;
use self::server_dispatch::{is_column0_sync_boundary, split_top_level_sync_chunks};
use self::stdlib_and_overlay::OpenDoc;
use crate::doc_gen::extract_hover_docstrings_by_name;
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_error::warnings::WarningFilterSet;
use olang_ports::fs::FsPort;
use olang_sema::TypedModule;
use olang_sema::resolve::Namespace;
use olang_sema::types::Ty;
use olang_syntax::lexer::TokenKind;
use olang_syntax::lexer::tokenize_with_comments;
use serde::Deserialize;
use serde::Serialize;
use serde_json::Value;
use serde_json::json;
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::collections::VecDeque;
use std::io::BufRead;
use std::io::Write;
use std::path::Path;
use std::path::PathBuf;

pub use self::server_dispatch::LspLifecycle;
pub use self::stdlib_and_overlay::LspOverlayFs;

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
    if p.has_root() {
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

/// Converts a `file://` URI into a local [`PathBuf`], normalizing Windows drive-letter URIs
/// (`file:///C:/...`, `file:///c%3A/...`, and `file:///c%3a/...`).
///
/// # Arguments
/// * `uri` - Document URI.
///
/// # Returns
/// Resolved [`PathBuf`].
#[must_use]
pub fn uri_to_path(uri: &str) -> PathBuf {
    let stripped = uri.strip_prefix("file://").unwrap_or(uri);
    let mut chars = stripped.chars();
    if chars.next() == Some('/')
        && let Some(drive) = chars.next().filter(char::is_ascii_alphabetic)
    {
        let tail = chars.as_str();
        if let Some(rest) = tail.strip_prefix(':') {
            return PathBuf::from(format!("{drive}:{rest}"));
        }
        if let Some(rest) = tail
            .strip_prefix("%3A")
            .or_else(|| tail.strip_prefix("%3a"))
        {
            return PathBuf::from(format!("{drive}:{rest}"));
        }
    }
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

/// Checks whether `pos` coincides with the definition site of a [`olang_sema::resolve::SymbolDef`] in `typed`.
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
