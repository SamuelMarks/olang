// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Scope-aware multi-file rename, find-references, and `W8`/destruct/hole/import quick-fix code actions.

use super::completion_and_hints::sig_id_as_structure;
use super::nav_and_hover::{
    find_innermost_type_id_at, find_symbol_def_at, find_symbol_occurrence_at, qualified_ident_at,
    sema_span_to_utf16_range,
};
use super::stdlib_and_overlay::{LSP_STDLIB_UNITS, OpenDoc, parse_lsp_range_json};
use super::{
    AnalyzedBuffer, LspPosition, LspRange, LspServer, byte_offset_to_utf16_position,
    is_symbol_def_at, logical_ident_utf16_range, one_based_token_utf16_range, ranges_overlap,
    switch_impl_intf_uri, utf16_position_to_byte_offset,
};
use crate::dep_tool::module_name_of_file;
use crate::doc_gen::extract_module_docs;
use olang_error::OlangError;
use olang_ports::fs::FsPort;
use olang_sema::TypedModule;
use olang_sema::cmi::CompiledInterface;
use olang_sema::resolve::Namespace;
use olang_sema::types::CtorPayload;
use olang_sema::types::ModuleSigBody;
use olang_sema::types::PrimTy;
use olang_sema::types::SemTypeKind;
use olang_sema::types::Ty;
use olang_sema::types::TypeId;
use olang_sema::types::builtin_stamps;
use olang_syntax::ast::Expr;
use olang_syntax::ast::FunctionExpr;
use olang_syntax::lexer::TokenKind;
use olang_syntax::lexer::tokenize_with_comments;
use serde_json::Value;
use serde_json::json;
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::path::Path;

impl LspServer {
    /// Computes `textDocument/references` across the active buffer and all open workspace documents.
    ///
    /// # Arguments
    /// * `params` - `ReferenceParams` JSON value.
    /// * `fs` - Optional [`FsPort`].
    ///
    /// # Returns
    /// JSON array of UTF-16 `Location` objects.
    pub(super) fn on_references(&self, params: &Value, fs: Option<&dyn FsPort>) -> Value {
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
    pub(super) fn on_prepare_rename(&self, params: &Value, fs: Option<&dyn FsPort>) -> Value {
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
    pub(super) fn on_rename(&self, params: &Value, fs: Option<&dyn FsPort>) -> Value {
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
    pub(super) fn on_code_action(&self, params: &Value, fs: Option<&dyn FsPort>) -> Value {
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

/// Locates the UTF-16 [`LspRange`] of a declaration `member` (or line 0 when `member` is `None`) in `source`.
///
/// # Arguments
/// * `path` - Logical file path (`.ml` or `.mli`).
/// * `source` - UTF-8 source text.
/// * `member` - Optional declaration identifier.
///
/// # Returns
/// UTF-16 [`LspRange`], if found.
pub(super) fn find_decl_range_in_source(
    path: &Path,
    source: &str,
    member: Option<&str>,
) -> Option<LspRange> {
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
pub(super) fn find_whole_word_in_line(line: &str, word: &str) -> Option<usize> {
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
