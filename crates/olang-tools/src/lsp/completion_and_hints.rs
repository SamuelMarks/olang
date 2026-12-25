// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Dot-qualified/record/object/lexical completion, active-call signature help, and Hindley-Milner inlay hints.

use super::nav_and_hover::sema_span_to_utf16_range;
use super::server_dispatch::is_synthetic_recovery_ident;
use super::stdlib_and_overlay::parse_lsp_range_json;
use super::{LspPosition, LspServer, extract_docstrings_recovering, utf16_position_to_byte_offset};
use olang_ports::fs::FsPort;
use olang_sema::TypedModule;
use olang_sema::resolve::Namespace;
use olang_sema::resolve::value_name_key;
use olang_sema::types::ModuleSigBody;
use olang_sema::types::SemSig;
use olang_sema::types::SigId;
use olang_sema::types::Ty;
use olang_sema::types::TypeId;
use olang_syntax::ast::AstArena;
use olang_syntax::ast::Expr;
use olang_syntax::ast::FuncParam;
use olang_syntax::ast::FunctionExpr;
use olang_syntax::ast::LetBinding;
use olang_syntax::ast::ModExpr;
use olang_syntax::ast::Pattern;
use olang_syntax::ast::StructItem;
use olang_types::compiler::ExprId;
use olang_types::compiler::PatId;
use olang_types::compiler::StructItemId;
use serde_json::Value;
use serde_json::json;
use std::collections::BTreeMap;

impl LspServer {
    /// Computes `textDocument/completion` across `Mod.Sub.`, record `r.`, object `obj#`, and lexical scopes.
    ///
    /// # Arguments
    /// * `params` - `CompletionParams` JSON value.
    /// * `fs` - Optional [`FsPort`].
    ///
    /// # Returns
    /// JSON array of LSP `CompletionItem`s.
    pub(super) fn on_completion(&self, params: &Value, fs: Option<&dyn FsPort>) -> Value {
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
    pub(super) fn on_signature_help(&self, params: &Value, fs: Option<&dyn FsPort>) -> Value {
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
    pub(super) fn on_inlay_hint(&self, params: &Value, fs: Option<&dyn FsPort>) -> Value {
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
}

/// Extracts the [`ModuleSigBody`] of `sid` when `sid` denotes a `SemSig::Structure`.
///
/// # Arguments
/// * `arena` - [`olang_sema::types::TypeArena`].
/// * `sid` - Target [`SigId`].
///
/// # Returns
/// `Some(&ModuleSigBody)` for structures, `None` for functors.
pub(super) fn sig_id_as_structure(
    arena: &olang_sema::types::TypeArena,
    sid: SigId,
) -> Option<&ModuleSigBody> {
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
pub(super) fn resolve_module_chain_sig_body<'a>(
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
