// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Type/odoc hover rendering, go-to-definition/type-definition, `.ml`<->`.mli` switch, and symbol queries.

use super::completion_and_hints::{resolve_module_chain_sig_body, sig_id_as_structure};
use super::refactor_and_actions::{find_decl_range_in_source, find_whole_word_in_line};
use super::server_dispatch::{is_synthetic_recovery_ident, split_top_level_sync_chunks};
use super::stdlib_and_overlay::OpenDoc;
use super::{
    GotoFlavor, LspPosition, LspRange, LspServer, byte_offset_to_utf16_position,
    extract_docstrings_recovering, logical_ident_utf16_range, logical_loc_to_utf16_pos,
    one_based_token_utf16_range, path_to_uri, switch_impl_intf_uri, utf16_position_to_byte_offset,
};
use crate::dep_tool::module_name_of_file;
use crate::doc_gen::DocItem;
use crate::doc_gen::DocItemKind;
use crate::doc_gen::extract_hover_docstrings_by_name;
use crate::doc_gen::extract_module_docs;
use olang_ports::fs::FsPort;
use olang_sema::TypedModule;
use olang_sema::cmi::CompiledTypedArtifact;
use olang_sema::cmi::module_name_from_path;
use olang_sema::resolve::Namespace;
use olang_sema::resolve::SymbolDef;
use olang_sema::resolve::value_name_key;
use olang_sema::types::ModuleSigBody;
use olang_sema::types::Ty;
use olang_sema::types::TypeId;
use olang_syntax::ast::Expr;
use olang_types::compiler::SymbolId;
use olang_types::span::SourceSpan;
use serde_json::Value;
use serde_json::json;
use std::collections::BTreeSet;
use std::path::Path;
use std::path::PathBuf;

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
    pub(super) fn on_hover(&self, params: &Value, fs: Option<&dyn FsPort>) -> Value {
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
    pub(super) fn on_goto(
        &self,
        params: &Value,
        fs: Option<&dyn FsPort>,
        flavor: GotoFlavor,
    ) -> Value {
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
    pub(super) fn on_type_definition(&self, params: &Value, fs: Option<&dyn FsPort>) -> Value {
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
    /// Computes `textDocument/documentSymbol` entries (with type-checked `olang-doc` signatures & nested children).
    ///
    /// # Arguments
    /// * `params` - `DocumentSymbolParams` JSON value.
    /// * `fs` - Optional [`FsPort`].
    ///
    /// # Returns
    /// JSON array of LSP `DocumentSymbol` objects.
    pub(super) fn on_document_symbol(&self, params: &Value, fs: Option<&dyn FsPort>) -> Value {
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
    pub(super) fn on_workspace_symbol(&self, params: &Value, fs: Option<&dyn FsPort>) -> Value {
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
}

/// Handles `ocamllsp/switchImplIntf` (`["file:///.../foo.ml"]` or `{"uri": ...}` -> `["file:///.../foo.mli"]`).
///
/// # Arguments
/// * `params` - Incoming RPC params.
///
/// # Returns
/// JSON array of companion URI strings.
pub(super) fn on_switch_impl_intf(params: &Value) -> Value {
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
pub(super) fn find_symbol_def_at<'a>(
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
pub(super) fn find_symbol_occurrence_at<'a>(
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
pub(super) fn sema_span_to_utf16_range(
    doc_text: &str,
    typed: &TypedModule,
    span: SourceSpan,
) -> LspRange {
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
pub(super) fn find_innermost_type_id_at(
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
pub(super) fn qualified_ident_at(
    text: &str,
    pos: LspPosition,
) -> Option<(Vec<String>, String, LspRange)> {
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
