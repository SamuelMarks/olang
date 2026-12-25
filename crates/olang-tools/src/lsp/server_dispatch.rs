// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! JSON-RPC lifecycle/request dispatcher, Dune/`.merlin` workspace discovery, and broken-buffer recovery.

use super::nav_and_hover::on_switch_impl_intf;
use super::stdlib_and_overlay::{OpenDoc, VIRTUAL_LSP_OPEN_DOCS_DIR, VIRTUAL_LSP_STDLIB_DIR};
use super::{
    AnalyzedBuffer, GotoFlavor, LspDiagnostic, LspPosition, LspServer, LspTransport,
    RecoveryHoleMode, TopLevelChunk, byte_offset_to_utf16_position, capitalize_ascii,
    error_to_lsp_diagnostic, one_based_token_utf16_range, parse_merlin_config, push_ok_response,
    push_unique_diag, push_unique_path, uncapitalize_ascii, uri_to_path,
};
use crate::fmt_tool::format_ocaml_buffer;
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_ports::fs::FsPort;
use olang_sema::SemaConfig;
use olang_sema::TypedModule;
use olang_sema::check_implementation;
use olang_sema::check_interface;
use olang_sema::cmi::CompiledTypedArtifact;
use olang_sema::cmi::module_name_from_path;
use serde::Deserialize;
use serde_json::Value;
use serde_json::json;
use std::collections::BTreeSet;
use std::path::Path;
use std::path::PathBuf;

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
    pub(super) fn discover_workspace_from_dir(&mut self, dir: &Path, fs: Option<&dyn FsPort>) {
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
    /// Runs error-recovering `olang-sema` on `doc` and emits `textDocument/publishDiagnostics`.
    ///
    /// # Arguments
    /// * `doc` - Open document snapshot.
    /// * `fs` - Optional [`FsPort`].
    /// * `out` - Outgoing message list.
    pub(super) fn publish_diagnostics_for(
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
    /// Runs `olang-sema` on `doc`, falling back to chunked broken-buffer recovery with multi-error
    /// diagnostics and trailing `Mod.` / `r.` / `obj#` synthetic hole insertion when full checking fails.
    ///
    /// # Arguments
    /// * `doc` - Open document.
    /// * `fs` - Optional [`FsPort`].
    ///
    /// # Returns
    /// [`AnalyzedBuffer`] containing the full or partial [`TypedModule`] and all diagnostics.
    pub(super) fn analyze_doc_recovering(
        &self,
        doc: &OpenDoc,
        fs: Option<&dyn FsPort>,
    ) -> AnalyzedBuffer {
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
    pub(super) fn extract_doc_and_pos(&self, params: &Value) -> Option<(&OpenDoc, LspPosition)> {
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
    pub(super) fn read_text_for_path(
        &self,
        path: &Path,
        fs: Option<&dyn FsPort>,
    ) -> Option<String> {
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
    pub(super) fn load_cmt_for_module(
        &self,
        module_name: &str,
        fs: Option<&dyn FsPort>,
    ) -> Option<CompiledTypedArtifact> {
        let fs_port = fs?;
        let cmt_path = self.cmt_artifacts.get(module_name)?;
        let bytes = fs_port.read_bytes(cmt_path).ok()?;
        CompiledTypedArtifact::decode_bytes(cmt_path, &bytes).ok()
    }
    /// Expands `root_mod` with any Dune wrapped-library full module names (`"Foo"` -> `["Foo", "Mylib__Foo"]`).
    ///
    /// # Arguments
    /// * `root_mod` - Requested uppercase module name.
    ///
    /// # Returns
    /// Ordered candidate module names.
    pub(super) fn candidate_module_names(&self, root_mod: &str) -> Vec<String> {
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
    pub(super) fn candidate_source_paths(&self, mod_names: &[String], ext: &str) -> Vec<PathBuf> {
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
pub(super) fn run_sema_check(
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
pub(super) fn split_top_level_sync_chunks(source: &str) -> Vec<TopLevelChunk> {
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
pub(super) fn is_column0_sync_boundary(line: &str) -> bool {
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
pub(super) fn is_synthetic_recovery_ident(name: &str) -> bool {
    matches!(name, "__olang_typed_hole" | "Olang_m_")
}
