// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Clean-room `JSON-RPC 2.0` Language Server Protocol engine (`olang-lsp`).
//!
//! Provides a hexagonal `Content-Length`-framed [`LspTransport`] port and [`LspServer`]
//! supporting `initialize`, `initialized`, `textDocument/didOpen`, `didChange`, `didClose`
//! (publishing live `olang-sema` diagnostics and warning codes), `hover` (inferred OCaml 5.5
//! types + `(** ... *)` docstrings), `definition` (`DEF`/`REF` lookup), `completion`,
//! `documentSymbol`, `formatting` (`olang-fmt`), `shutdown`, and `exit`.

use std::collections::{BTreeMap, VecDeque};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_ports::fs::FsPort;
use olang_sema::{SemaConfig, TypedModule, check_implementation, check_interface, types::SemSig};
use olang_types::span::ByteOffset;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{
    doc_gen::{DocItemKind, extract_hover_docstrings_by_name, extract_module_docs},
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
    /// Reads one `Content-Length` framed JSON-RPC message from `self.reader`.
    ///
    /// # Returns
    /// `Ok(Some(json))` on message receipt, or `Ok(None)` on clean EOF.
    ///
    /// # Errors
    /// Returns [`OlangError`] on framing or I/O errors.
    fn read_message(&mut self) -> OlangResult<Option<String>> {
        read_framed_message(&mut self.reader)
    }

    /// Writes one `Content-Length` framed JSON-RPC message to `self.writer`.
    ///
    /// # Arguments
    /// * `json_payload` - Serialized JSON-RPC payload.
    ///
    /// # Errors
    /// Returns [`OlangError`] on write/flush failure.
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
    /// Pops the next queued incoming JSON-RPC client message, if any.
    ///
    /// # Returns
    /// `Ok(Some(msg))` when a queued message exists, or `Ok(None)` when empty.
    ///
    /// # Errors
    /// Never fails.
    fn read_message(&mut self) -> OlangResult<Option<String>> {
        Ok(self.incoming.pop_front())
    }

    /// Appends `json_payload` to `self.outgoing`.
    ///
    /// # Arguments
    /// * `json_payload` - Serialized JSON-RPC response or notification.
    ///
    /// # Errors
    /// Never fails.
    fn write_message(&mut self, json_payload: &str) -> OlangResult<()> {
        self.outgoing.push(json_payload.to_owned());
        Ok(())
    }
}

/// 0-based UTF-8 line and character coordinate in the LSP specification.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LspPosition {
    /// 0-based line index.
    pub line: usize,
    /// 0-based character offset within `line`.
    pub character: usize,
}

/// Half-open `[start, end)` LSP document range.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LspRange {
    /// Inclusive start coordinate.
    pub start: LspPosition,
    /// Exclusive end coordinate.
    pub end: LspPosition,
}

/// LSP diagnostic entry published via `textDocument/publishDiagnostics`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LspDiagnostic {
    /// Highlighted source range.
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

/// Clean-room OCaml 5.5 Language Server Protocol engine.
#[derive(Clone, Debug, Default)]
pub struct LspServer {
    /// Open document buffers keyed by URI.
    docs: BTreeMap<String, OpenDoc>,
    /// `-I <dir>` include search paths for cross-module `.ocmi` resolution.
    include_dirs: Vec<PathBuf>,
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
    /// * `include_dirs` - Ordered `.ocmi` search directories.
    ///
    /// # Returns
    /// Initialized [`LspServer`].
    #[must_use]
    pub const fn new(include_dirs: Vec<PathBuf>) -> Self {
        Self {
            docs: BTreeMap::new(),
            include_dirs,
            lifecycle: LspLifecycle::Active,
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

    /// Processes messages from `transport` until EOF or `exit` notification.
    ///
    /// # Arguments
    /// * `transport` - Framed [`LspTransport`] implementation.
    /// * `fs` - Optional hexagonal [`FsPort`] for `-I` `.ocmi` lookups.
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
        let serialized: Vec<String> = out_vals.iter().map(Value::to_string).collect();
        Ok(serialized)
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
                let res = json!({
                    "capabilities": {
                        "textDocumentSync": 1,
                        "hoverProvider": true,
                        "definitionProvider": true,
                        "completionProvider": { "triggerCharacters": ["."] },
                        "documentSymbolProvider": true,
                        "documentFormattingProvider": true
                    },
                    "serverInfo": { "name": "olang-lsp", "version": "0.0.2" }
                });
                push_ok_response(req.id, res, out);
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
            "textDocument/hover" => {
                let res = self.on_hover(&req.params, fs);
                push_ok_response(req.id, res, out);
            }
            "textDocument/definition" => {
                let res = self.on_definition(&req.params, fs);
                push_ok_response(req.id, res, out);
            }
            "textDocument/completion" => {
                let res = self.on_completion(&req.params, fs);
                push_ok_response(req.id, res, out);
            }
            "textDocument/documentSymbol" => {
                let res = self.on_document_symbol(&req.params);
                push_ok_response(req.id, res, out);
            }
            "textDocument/formatting" => {
                let res = self.on_formatting(&req.params);
                push_ok_response(req.id, res, out);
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

    /// Handles `textDocument/didOpen`, storing document text and publishing diagnostics.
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
        let text = td
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        if uri.is_empty() {
            return;
        }
        let path = uri_to_path(&uri);
        let doc = OpenDoc {
            uri: uri.clone(),
            path,
            text,
        };
        self.publish_diagnostics_for(&doc, fs, out);
        self.docs.insert(uri, doc);
    }

    /// Handles `textDocument/didChange`, updating full text and re-publishing diagnostics.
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
        if let Some(doc) = self.docs.get_mut(&uri) {
            for ch in changes {
                if let Some(new_text) = ch.get("text").and_then(Value::as_str) {
                    new_text.clone_into(&mut doc.text);
                }
            }
            let snap = doc.clone();
            self.publish_diagnostics_for(&snap, fs, out);
        }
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

    /// Runs `olang-sema` on `doc` and emits a `textDocument/publishDiagnostics` notification.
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
        let diags = match self.analyze_doc(doc, fs) {
            Ok(typed) => typed
                .warnings
                .iter()
                .map(|w| {
                    let code = w.warning_number().map(|wn| format!("W{}", wn.code()));
                    LspDiagnostic {
                        range: one_based_token_range(&doc.text, w.line, w.column),
                        severity: 2,
                        code,
                        source: String::from("olang-sema"),
                        message: w.message.clone(),
                    }
                })
                .collect(),
            Err(err) => vec![error_to_lsp_diagnostic(&doc.text, &err)],
        };
        out.push(json!({
            "jsonrpc": "2.0",
            "method": "textDocument/publishDiagnostics",
            "params": { "uri": doc.uri, "diagnostics": diags }
        }));
    }

    /// Runs `olang-sema` (`check_interface` for `.mli`, `check_implementation` for `.ml`) on `doc`.
    ///
    /// # Arguments
    /// * `doc` - Open document.
    /// * `fs` - Optional [`FsPort`].
    ///
    /// # Returns
    /// Elaborated [`TypedModule`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on lexical, syntax, or semantic errors.
    fn analyze_doc(&self, doc: &OpenDoc, fs: Option<&dyn FsPort>) -> OlangResult<TypedModule> {
        let cfg = SemaConfig {
            include_dirs: self.include_dirs.clone(),
            emit_ocmi_output: None,
        };
        if doc.path.extension().and_then(|e| e.to_str()) == Some("mli") {
            check_interface(&doc.path, &doc.text, &cfg, fs)
        } else {
            check_implementation(&doc.path, &doc.text, &cfg, fs)
        }
    }

    /// Computes `textDocument/hover` Markdown (inferred OCaml 5.5 type + `(** ... *)` docstring).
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
        let Ok(typed) = self.analyze_doc(doc, fs) else {
            return Value::Null;
        };
        let docstrings = extract_hover_docstrings_by_name(&doc.path, &doc.text);
        let line_1 = pos.line.saturating_add(1);
        let col_1 = pos.character.saturating_add(1);
        let dump = typed.symbols.format_dump(&typed.arena);
        let parsed_syms = parse_symbol_dump(&dump);

        if let Some((sym_name, ty_opt)) = find_symbol_type_at(&parsed_syms, line_1, col_1) {
            let ty_text = ty_opt.unwrap_or_else(|| sym_name.clone());
            let mut md = format!("```ocaml\nval {sym_name} : {ty_text}\n```");
            if let Some(ds) = docstrings.get(&sym_name) {
                md.push_str("\n\n---\n\n");
                md.push_str(ds);
            }
            return json!({
                "contents": { "kind": "markdown", "value": md },
                "range": one_based_token_range(&doc.text, line_1, col_1)
            });
        }

        let cursor_byte = position_to_byte_offset(&doc.text, pos);
        if let Some(ast_unit) = &typed.ast_unit {
            let mut best: Option<(usize, String, LspRange)> = None;
            for (&expr_id, &ty_id) in &typed.expr_types {
                let _ = ast_unit.arena.get(expr_id).map(|enode| {
                    let s = enode.span.start().get();
                    let e = enode.span.end().get();
                    if cursor_byte >= s && cursor_byte <= e {
                        let span_len = e.saturating_sub(s);
                        if best.as_ref().is_none_or(|(blen, _, _)| span_len <= *blen) {
                            let sloc = typed.source_map.resolve_offset(ByteOffset::new(s));
                            let eloc = typed.source_map.resolve_offset(ByteOffset::new(e));
                            let range = LspRange {
                                start: LspPosition {
                                    line: sloc.line.get().saturating_sub(1),
                                    character: sloc.column.get().saturating_sub(1),
                                },
                                end: LspPosition {
                                    line: eloc.line.get().saturating_sub(1),
                                    character: eloc.column.get().saturating_sub(1),
                                },
                            };
                            best = Some((span_len, typed.arena.format_type(ty_id), range));
                        }
                    }
                });
            }
            if let Some((_, ty_s, range)) = best {
                return json!({
                    "contents": { "kind": "markdown", "value": format!("```ocaml\n{ty_s}\n```") },
                    "range": range
                });
            }
        }
        Value::Null
    }

    /// Computes `textDocument/definition` via `olang-sema`'s `DEF` / `REF` symbol table.
    ///
    /// # Arguments
    /// * `params` - Definition request params.
    /// * `fs` - Optional [`FsPort`].
    ///
    /// # Returns
    /// LSP `Location` JSON object or `Value::Null`.
    fn on_definition(&self, params: &Value, fs: Option<&dyn FsPort>) -> Value {
        let Some((doc, pos)) = self.extract_doc_and_pos(params) else {
            return Value::Null;
        };
        let Ok(typed) = self.analyze_doc(doc, fs) else {
            return Value::Null;
        };
        let line_1 = pos.line.saturating_add(1);
        let col_1 = pos.character.saturating_add(1);
        let dump = typed.symbols.format_dump(&typed.arena);
        let parsed = parse_symbol_dump(&dump);

        for r in &parsed.refs {
            let end_col = r.use_col.saturating_add(r.name.chars().count().max(1));
            if r.use_line == line_1 && col_1 >= r.use_col && col_1 <= end_col {
                return json!({
                    "uri": doc.uri,
                    "range": one_based_ident_range(r.def_line, r.def_col, &r.name)
                });
            }
        }
        for d in &parsed.defs {
            let end_col = d.line.saturating_add(0);
            let name_end = d.col.saturating_add(d.name.chars().count().max(1));
            if end_col == line_1 && col_1 >= d.col && col_1 <= name_end {
                return json!({
                    "uri": doc.uri,
                    "range": one_based_ident_range(d.line, d.col, &d.name)
                });
            }
        }
        Value::Null
    }

    /// Computes `textDocument/completion` items from in-scope values, types, constructors, and modules.
    ///
    /// # Arguments
    /// * `params` - Completion request params.
    /// * `fs` - Optional [`FsPort`].
    ///
    /// # Returns
    /// JSON array of LSP `CompletionItem`s.
    fn on_completion(&self, params: &Value, fs: Option<&dyn FsPort>) -> Value {
        let Some((doc, pos)) = self.extract_doc_and_pos(params) else {
            return json!([]);
        };
        let (mod_qualifier, prefix) = completion_prefix_at(&doc.text, pos);
        let mut items = Vec::new();
        let mut seen = BTreeMap::new();

        if let Ok(typed) = self.analyze_doc(doc, fs) {
            if let Some(mod_name) = &mod_qualifier {
                collect_qualified_module_completions(&typed, mod_name, &mut seen);
            } else {
                collect_top_scope_completions(&typed, &mut seen);
            }
        }
        for (label, (kind_num, detail)) in seen {
            if label.starts_with(&prefix) {
                items.push(json!({
                    "label": label,
                    "kind": kind_num,
                    "detail": detail
                }));
            }
        }
        Value::Array(items)
    }

    /// Computes `textDocument/documentSymbol` entries for `.ml` / `.mli` declarations.
    ///
    /// # Arguments
    /// * `params` - `DocumentSymbol` request params.
    ///
    /// # Returns
    /// JSON array of LSP `DocumentSymbol` objects.
    fn on_document_symbol(&self, params: &Value) -> Value {
        let uri = params
            .get("textDocument")
            .and_then(|t| t.get("uri"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let Some(doc) = self.docs.get(uri) else {
            return json!([]);
        };
        let Ok(doc_mod) = extract_module_docs(&doc.path, &doc.text) else {
            return json!([]);
        };
        let symbols: Vec<Value> = doc_mod
            .items
            .iter()
            .map(|item| {
                let kind_code: u8 = match item.kind {
                    DocItemKind::Module | DocItemKind::ModuleType => 2,
                    DocItemKind::Class => 5,
                    DocItemKind::Value => 12,
                    DocItemKind::Type | DocItemKind::Exception => 23,
                };
                let r = one_based_token_range(&doc.text, item.decl_line, 1);
                json!({
                    "name": item.name,
                    "detail": item.signature,
                    "kind": kind_code,
                    "range": r,
                    "selectionRange": r
                })
            })
            .collect();
        Value::Array(symbols)
    }

    /// Computes `textDocument/formatting` full-document `TextEdit` via `olang-fmt`.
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
        let line_count = doc.text.lines().count().saturating_add(1);
        json!([{
            "range": {
                "start": { "line": 0, "character": 0 },
                "end": { "line": line_count, "character": 0 }
            },
            "newText": formatted
        }])
    }

    /// Extracts `(OpenDoc, LspPosition)` from `TextDocumentPositionParams`.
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
        let line = usize::try_from(p.get("line").and_then(Value::as_u64)?).ok()?;
        let character = usize::try_from(p.get("character").and_then(Value::as_u64)?).ok()?;
        Some((doc, LspPosition { line, character }))
    }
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

/// Parsed `DEF` entry from `SymbolTable::format_dump`.
struct DumpDef {
    /// 1-based line.
    line: usize,
    /// 1-based column.
    col: usize,
    /// Symbol name.
    name: String,
    /// Namespace tag (`"val"`, `"type"`, ...).
    kind: String,
    /// Optional formatted OCaml type scheme.
    ty: Option<String>,
}

/// Parsed `REF` entry from `SymbolTable::format_dump`.
struct DumpRef {
    /// 1-based reference line.
    use_line: usize,
    /// 1-based reference column.
    use_col: usize,
    /// 1-based target definition line.
    def_line: usize,
    /// 1-based target definition column.
    def_col: usize,
    /// Referenced symbol name.
    name: String,
}

/// Parsed `DEF` and `REF` records for a compilation unit.
struct ParsedSymbolDump {
    /// Definitions.
    defs: Vec<DumpDef>,
    /// References.
    refs: Vec<DumpRef>,
}

/// Parses `olang_sema`'s deterministic `DEF` / `REF` dump lines.
///
/// # Arguments
/// * `dump` - Output of `SymbolTable::format_dump`.
///
/// # Returns
/// [`ParsedSymbolDump`].
/// Parses a single `DEF <line>:<col> <name> : <kind>[ <ty>]` dump suffix.
///
/// # Arguments
/// * `rest` - Suffix after `"DEF "`.
///
/// # Returns
/// `Some(DumpDef)` when valid.
fn parse_def_line(rest: &str) -> Option<DumpDef> {
    let (coords, rhs) = rest.split_once(' ')?;
    let (ls, cs) = coords.split_once(':')?;
    let ln = ls.parse::<usize>().ok()?;
    let cl = cs.parse::<usize>().ok()?;
    let (name, kind_and_ty) = rhs.split_once(" : ")?;
    let mut kt = kind_and_ty.splitn(2, ' ');
    let kind = kt.next().unwrap_or("val").to_owned();
    let ty = kt.next().map(str::to_owned);
    Some(DumpDef {
        line: ln,
        col: cl,
        name: name.to_owned(),
        kind,
        ty,
    })
}

/// Parses a single `REF <ul:uc> -> <dl:dc> (<kind> <name>)` dump suffix.
///
/// # Arguments
/// * `rest` - Suffix after `"REF "`.
///
/// # Returns
/// `Some(DumpRef)` when valid.
fn parse_ref_line(rest: &str) -> Option<DumpRef> {
    let (ucoords, after_u) = rest.split_once(" -> ")?;
    let (dcoords, paren_part) = after_u.split_once(" (")?;
    let (ul, uc) = ucoords.split_once(':')?;
    let (dl, dc) = dcoords.split_once(':')?;
    let uln = ul.parse::<usize>().ok()?;
    let ucl = uc.parse::<usize>().ok()?;
    let dln = dl.parse::<usize>().ok()?;
    let dcl = dc.parse::<usize>().ok()?;
    let inner = paren_part.trim_end_matches(')');
    let name = inner.split_once(' ').map_or(inner, |(_, n)| n).to_owned();
    Some(DumpRef {
        use_line: uln,
        use_col: ucl,
        def_line: dln,
        def_col: dcl,
        name,
    })
}

/// Splits an `olang-sema` symbol table dump into structured `DEF` and `REF` records.
///
/// # Arguments
/// * `dump` - Raw symbol dump text from `olang_sema::format_symbol_dump`.
///
/// # Returns
/// [`ParsedSymbolDump`] containing all parsed definitions and references.
fn parse_symbol_dump(dump: &str) -> ParsedSymbolDump {
    let mut defs = Vec::new();
    let mut refs = Vec::new();
    for line in dump.lines() {
        let _ = line
            .strip_prefix("DEF ")
            .and_then(parse_def_line)
            .map(|d| defs.push(d));
        let _ = line
            .strip_prefix("REF ")
            .and_then(parse_ref_line)
            .map(|r| refs.push(r));
    }
    ParsedSymbolDump { defs, refs }
}

/// Finds `(symbol_name, optional_type)` if 1-based `(line, col)` lands on a `DEF` or `REF`.
///
/// # Arguments
/// * `parsed` - [`ParsedSymbolDump`].
/// * `line` - 1-based line.
/// * `col` - 1-based column.
///
/// # Returns
/// `Some((name, optional_formatted_type))` if matched.
fn find_symbol_type_at(
    parsed: &ParsedSymbolDump,
    line: usize,
    col: usize,
) -> Option<(String, Option<String>)> {
    for d in &parsed.defs {
        let end_c = d.col.saturating_add(d.name.chars().count().max(1));
        if d.line == line && col >= d.col && col <= end_c {
            return Some((d.name.clone(), d.ty.clone()));
        }
    }
    for r in &parsed.refs {
        let end_c = r.use_col.saturating_add(r.name.chars().count().max(1));
        if r.use_line == line && col >= r.use_col && col <= end_c {
            let def_ty = parsed
                .defs
                .iter()
                .find(|d| d.line == r.def_line && d.col == r.def_col)
                .and_then(|d| d.ty.clone());
            return Some((r.name.clone(), def_ty));
        }
    }
    None
}

/// Populates completions `(label -> (lsp_kind, detail))` for `Mod.` member access.
///
/// # Arguments
/// * `typed` - [`TypedModule`].
/// * `mod_name` - Module prefix before `.`.
/// * `out` - Completion map accumulator.
fn collect_qualified_module_completions(
    typed: &TypedModule,
    mod_name: &str,
    out: &mut BTreeMap<String, (u8, String)>,
) {
    let sig_id_opt = typed
        .sig_body
        .modules
        .get(mod_name)
        .map(|m| m.sig_id)
        .or_else(|| typed.external_modules.get(mod_name).copied());
    if let Some(sig_id) = sig_id_opt
        && let Ok(SemSig::Structure(body)) = typed.arena.get_sig(sig_id)
    {
        for (vname, ventry) in &body.values {
            out.insert(
                vname.clone(),
                (3, typed.arena.format_scheme(&ventry.scheme)),
            );
        }
        for tname in body.types.keys() {
            out.insert(tname.clone(), (22, format!("type {mod_name}.{tname}")));
        }
        for sub_m in body.modules.keys() {
            out.insert(sub_m.clone(), (9, format!("module {mod_name}.{sub_m}")));
        }
    }
}

/// Populates root/local scope completions `(label -> (lsp_kind, detail))`.
///
/// # Arguments
/// * `typed` - [`TypedModule`].
/// * `out` - Completion map accumulator.
fn collect_top_scope_completions(typed: &TypedModule, out: &mut BTreeMap<String, (u8, String)>) {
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
    let dump = typed.symbols.format_dump(&typed.arena);
    for d in parse_symbol_dump(&dump).defs {
        let kind: u8 = if d.kind == "module" { 9 } else { 6 };
        let detail = d.ty.unwrap_or(d.kind);
        out.entry(d.name).or_insert((kind, detail));
    }
}

/// Extracts optional `(Some("Mod"), "prefix")` or `(None, "prefix")` immediately preceding `pos`.
///
/// # Arguments
/// * `text` - Full document text.
/// * `pos` - 0-based cursor [`LspPosition`].
///
/// # Returns
/// `(optional_module_qualifier, identifier_prefix)`.
fn completion_prefix_at(text: &str, pos: LspPosition) -> (Option<String>, String) {
    let Some(line_str) = text.lines().nth(pos.line) else {
        return (None, String::new());
    };
    let prefix_chars: String = line_str.chars().take(pos.character).collect();
    let token_start = prefix_chars
        .rfind(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '\'' || c == '.'))
        .map_or(0, |idx| idx.saturating_add(1));
    let expr_tok = prefix_chars.get(token_start..).unwrap_or("");
    if let Some((mpart, fpart)) = expr_tok.rsplit_once('.') {
        (Some(mpart.to_owned()), fpart.to_owned())
    } else {
        (None, expr_tok.to_owned())
    }
}

/// Converts a 0-based [`LspPosition`] into a byte offset within `text`.
///
/// # Arguments
/// * `text` - UTF-8 document text.
/// * `pos` - 0-based [`LspPosition`].
///
/// # Returns
/// Clamped byte offset.
fn position_to_byte_offset(text: &str, pos: LspPosition) -> usize {
    let mut cur_line: usize = 0;
    let mut line_start_byte: usize = 0;
    for (idx, b) in text.bytes().enumerate() {
        if cur_line == pos.line {
            line_start_byte = idx;
            break;
        }
        if b == b'\n' {
            cur_line = cur_line.saturating_add(1);
            line_start_byte = idx.saturating_add(1);
        }
    }
    let tail = text.get(line_start_byte..).unwrap_or("");
    let mut col_bytes: usize = 0;
    for (c_idx, ch) in tail.chars().enumerate() {
        if c_idx >= pos.character || ch == '\n' {
            break;
        }
        col_bytes = col_bytes.saturating_add(ch.len_utf8());
    }
    line_start_byte.saturating_add(col_bytes).min(text.len())
}

/// Builds a 0-based [`LspRange`] covering `name` at 1-based `(line_1, col_1)`.
///
/// # Arguments
/// * `line_1` - 1-based line.
/// * `col_1` - 1-based column.
/// * `name` - Identifier string.
///
/// # Returns
/// [`LspRange`].
fn one_based_ident_range(line_1: usize, col_1: usize, name: &str) -> LspRange {
    let l0 = line_1.saturating_sub(1);
    let c0 = col_1.saturating_sub(1);
    let len = name.chars().count().max(1);
    LspRange {
        start: LspPosition {
            line: l0,
            character: c0,
        },
        end: LspPosition {
            line: l0,
            character: c0.saturating_add(len),
        },
    }
}

/// Builds a 0-based [`LspRange`] covering the token starting at 1-based `(line_1, col_1)` in `text`.
///
/// # Arguments
/// * `text` - Document text.
/// * `line_1` - 1-based line number.
/// * `col_1` - 1-based column number.
///
/// # Returns
/// [`LspRange`].
fn one_based_token_range(text: &str, line_1: usize, col_1: usize) -> LspRange {
    let l0 = line_1.saturating_sub(1);
    let c0 = col_1.saturating_sub(1);
    let tok_len = text
        .lines()
        .nth(l0)
        .map_or(0, |ln| {
            ln.chars()
                .skip(c0)
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '\'')
                .count()
        })
        .max(1);
    LspRange {
        start: LspPosition {
            line: l0,
            character: c0,
        },
        end: LspPosition {
            line: l0,
            character: c0.saturating_add(tok_len),
        },
    }
}

/// Converts a frontend/semantic [`OlangError`] into a positioned [`LspDiagnostic`].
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
        range: one_based_token_range(text, line_1, col_1),
        severity: 1,
        code: None,
        source: String::from("olang-sema"),
        message: msg,
    }
}

/// Extracts `(1_based_line, 1_based_col, message)` from source-bearing [`OlangError`] variants.
///
/// Parses `<file>:<line>:<col>: error: <msg>` via [`OlangError::format_compiler_diagnostic`].
///
/// # Arguments
/// * `err` - [`OlangError`].
///
/// # Returns
/// `(line_1, col_1, clean_message)`.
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
/// `(line, column, message)`, defaulting to `(1, 1, "")` when unparsed.
fn extract_error_coords(err: &OlangError) -> (usize, usize, String) {
    try_extract_error_coords(err).unwrap_or((1, 1, String::new()))
}
