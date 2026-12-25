// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Broken-buffer error recovery, UTF-16 coordinate mapping, and `CompleteAt` / `HoverAt` IDE queries.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use olang_ports::fs::FsPort;
use olang_sema::{
    SemaConfig, TypedModule,
    resolve::{Namespace, SymbolDef},
    types::{ModuleSigBody, SemSig, SigId, Ty, TypeId},
};
use olang_types::{
    compiler::{SymbolId, is_ocaml_ident_continue},
    span::SourceSpan,
};

use crate::protocol::{WasmCompletionItem, WasmDiagnostic, WasmHoverInfo};

use super::{FrontendSourceKind, split_wasm_sync_chunks, typecheck_virtual_unit};

/// 0-based UTF-16 `(line, character)` coordinate pair used by `complete_at` and `hover_at`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Utf16Pos {
    /// 0-based line number.
    pub(super) line: usize,
    /// 0-based UTF-16 code-unit offset within `line`.
    pub(super) character: usize,
}

/// Half-open `[start, end)` UTF-16 range.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Utf16Span {
    /// Inclusive start coordinate.
    start: Utf16Pos,
    /// Exclusive end coordinate.
    end: Utf16Pos,
}

/// Categorized completion trigger immediately before the UTF-16 cursor.
enum WasmCompletionTrigger {
    /// `Mod.Sub.<prefix>` uppercase module projection.
    ModuleChain {
        /// Module path segments (`["List"]`, `["M", "Sub"]`).
        chain: Vec<String>,
        /// Partial identifier after `.`.
        prefix: String,
    },
    /// `r.<prefix>` lowercase record field projection.
    RecordField {
        /// Receiver variable or dotted field chain.
        receiver: String,
        /// Partial field prefix after `.`.
        prefix: String,
    },
    /// `obj#<prefix>` object method send.
    ObjectMethod {
        /// Receiver object variable.
        receiver: String,
        /// Partial method prefix after `#`.
        prefix: String,
    },
    /// Unqualified identifier `<prefix>` in lexical scope.
    Scope {
        /// Partial identifier prefix.
        prefix: String,
    },
}

impl WasmCompletionTrigger {
    /// Returns the identifier filter prefix following any `.` or `#` trigger character.
    ///
    /// # Returns
    /// Prefix string slice.
    fn prefix(&self) -> &str {
        match self {
            Self::ModuleChain { prefix, .. }
            | Self::RecordField { prefix, .. }
            | Self::ObjectMethod { prefix, .. }
            | Self::Scope { prefix } => prefix,
        }
    }
}

/// Typechecks `source`, falling back to chunked broken-buffer error recovery when full checking fails.
///
/// # Arguments
/// * `kind` - `.ml` or `.mli` classification.
/// * `clean_rel` - User-facing filename for diagnostics.
/// * `vpath` - Virtual `/workspace/...` path.
/// * `source` - Raw UTF-8 OCaml buffer (possibly incomplete, e.g. `let y = List.`).
/// * `cfg` - Prepared [`SemaConfig`].
/// * `mem_fs` - Virtual [`FsPort`].
/// * `diagnostics` - Warning and broken-chunk error diagnostic accumulator.
///
/// # Returns
/// Full or partial [`TypedModule`], if elaboration succeeded.
pub(super) fn elaborate_recovering_unit(
    kind: FrontendSourceKind,
    clean_rel: &str,
    vpath: &Path,
    source: &str,
    cfg: &SemaConfig,
    mem_fs: &dyn FsPort,
    diagnostics: &mut Vec<WasmDiagnostic>,
) -> Option<TypedModule> {
    if let Ok(typed) = typecheck_virtual_unit(kind, vpath, source, cfg, mem_fs) {
        diagnostics.extend(
            typed
                .warnings
                .iter()
                .map(WasmDiagnostic::from_sema_diagnostic),
        );
        return Some(typed);
    }

    let chunks = split_wasm_sync_chunks(source);
    let mut accepted = match kind {
        FrontendSourceKind::Implementation => String::from(
            "[@@@ocaml.warning \"-26-27-32-33-34-60\"] external __olang_typed_hole : unit -> 'a = \"%identity\"\n# 1\n",
        ),
        FrontendSourceKind::Interface => String::new(),
    };
    let mut seen_msgs = BTreeSet::new();
    for chunk in &chunks {
        let cand_raw = format!("{accepted}# {}\n{}\n", chunk.start_line_1, chunk.raw_text);
        match typecheck_virtual_unit(kind, vpath, &cand_raw, cfg, mem_fs) {
            Ok(_) => accepted = cand_raw,
            Err(err) => {
                let diag = WasmDiagnostic::from_olang_error(&err, clean_rel);
                if seen_msgs.insert((diag.line, diag.column, diag.message.clone())) {
                    diagnostics.push(diag);
                }
                if kind == FrontendSourceKind::Implementation {
                    let repaired = repair_wasm_broken_chunk(&chunk.raw_text);
                    if repaired != chunk.raw_text {
                        let cand_rep = format!("{accepted}# {}\n{repaired}\n", chunk.start_line_1);
                        if typecheck_virtual_unit(kind, vpath, &cand_rep, cfg, mem_fs).is_ok() {
                            accepted = cand_rep;
                        }
                    }
                }
            }
        }
    }

    let mut rec_cfg = cfg.clone();
    let _ = rec_cfg.warning_filters.apply_warning_spec("-70");
    let typed = typecheck_virtual_unit(kind, vpath, &accepted, &rec_cfg, mem_fs).ok()?;
    for w in &typed.warnings {
        let diag = WasmDiagnostic::from_sema_diagnostic(w);
        if seen_msgs.insert((diag.line, diag.column, diag.message.clone())) {
            diagnostics.push(diag);
        }
    }
    Some(typed)
}

/// Repairs a broken `.ml` chunk by replacing trailing `List.` / `r.` / `obj#` or missing RHS
/// expressions with `__olang_typed_hole ()` and closing unclosed `(`, `[`, `{` delimiters.
///
/// # Arguments
/// * `raw` - Raw broken chunk text.
///
/// # Returns
/// Repaired OCaml source chunk.
fn repair_wasm_broken_chunk(raw: &str) -> String {
    let trimmed = raw.trim_end();
    let tok_start = trimmed
        .rfind(|c: char| !(is_ocaml_ident_continue(c) || c == '.' || c == '#'))
        .map_or(0, |idx| idx.saturating_add(1));
    let tail_tok = trimmed.get(tok_start..).unwrap_or("");
    let before = trimmed.get(..tok_start).unwrap_or("");

    let mut out = if let Some((recv, _)) = tail_tok.rsplit_once('#')
        && !recv.is_empty()
    {
        format!("{before}(let _ = {recv} in __olang_typed_hole ())")
    } else if let Some((qual, _)) = tail_tok.rsplit_once('.')
        && !qual.is_empty()
    {
        let is_mod = qual.chars().next().is_some_and(|c| c.is_ascii_uppercase());
        if is_mod {
            format!("{before}(let module Olang_m_ = {qual} in __olang_typed_hole ())")
        } else {
            format!("{before}(let _ = {qual} in __olang_typed_hole ())")
        }
    } else if ["=", "->", "in", "then", "else", "+", "-", "*", ";"]
        .iter()
        .any(|sfx| trimmed.ends_with(sfx))
    {
        format!("{trimmed} (__olang_typed_hole ())")
    } else if trimmed.ends_with("with") || trimmed.ends_with('|') {
        let base = trimmed.strip_suffix('|').unwrap_or(trimmed);
        format!("{base} | _ -> (__olang_typed_hole ())")
    } else {
        trimmed.to_owned()
    };

    balance_wasm_chunk_closers(&mut out);
    out
}

/// Appends missing closing `)`, `]`, and `}` delimiters to `src`.
///
/// # Arguments
/// * `src` - Mutable repaired chunk string.
fn balance_wasm_chunk_closers(src: &mut String) {
    let mut stack: Vec<char> = Vec::new();
    let mut in_str = false;
    let bytes = src.as_bytes();
    let mut i: usize = 0;
    while let Some(&b) = bytes.get(i) {
        if b == b'"' {
            in_str = !in_str;
        } else if in_str && b == b'\\' {
            i = i.saturating_add(1);
        } else if !in_str {
            match b {
                b'(' => stack.push(')'),
                b'[' => stack.push(']'),
                b'{' => stack.push('}'),
                b')' if stack.last() == Some(&')') => {
                    let _ = stack.pop();
                }
                b']' if stack.last() == Some(&']') => {
                    let _ = stack.pop();
                }
                b'}' if stack.last() == Some(&'}') => {
                    let _ = stack.pop();
                }
                _ => {}
            }
        }
        i = i.saturating_add(1);
    }
    while let Some(c) = stack.pop() {
        src.push(c);
    }
}

/// Converts a 0-based UTF-8 byte offset in `text` to a 0-based UTF-16 [`Utf16Pos`].
///
/// # Arguments
/// * `text` - UTF-8 source buffer.
/// * `byte_offset` - Target byte offset.
///
/// # Returns
/// UTF-16 [`Utf16Pos`].
fn byte_to_utf16_pos(text: &str, byte_offset: usize) -> Utf16Pos {
    let clamped = byte_offset.min(text.len());
    let mut line: usize = 0;
    let mut col_u16: usize = 0;
    let mut seen_bytes: usize = 0;
    for ch in text.chars() {
        if seen_bytes >= clamped {
            break;
        }
        if ch == '\n' {
            line = line.saturating_add(1);
            col_u16 = 0;
        } else if ch != '\r' {
            col_u16 = col_u16.saturating_add(ch.len_utf16());
        }
        seen_bytes = seen_bytes.saturating_add(ch.len_utf8());
    }
    Utf16Pos {
        line,
        character: col_u16,
    }
}

/// Converts a 0-based UTF-16 [`Utf16Pos`] into a clamped UTF-8 byte offset in `text`.
///
/// # Arguments
/// * `text` - UTF-8 source buffer.
/// * `pos` - 0-based UTF-16 [`Utf16Pos`].
///
/// # Returns
/// Clamped UTF-8 char-boundary byte offset.
fn utf16_pos_to_byte(text: &str, pos: Utf16Pos) -> usize {
    let line_start: usize = if pos.line == 0 {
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
    let tail = text.get(line_start..).unwrap_or("");
    let mut u16_seen: usize = 0;
    let mut col_bytes: usize = 0;
    for ch in tail.chars() {
        if ch == '\n' || ch == '\r' || u16_seen >= pos.character {
            break;
        }
        u16_seen = u16_seen.saturating_add(ch.len_utf16());
        col_bytes = col_bytes.saturating_add(ch.len_utf8());
    }
    line_start.saturating_add(col_bytes).min(text.len())
}

/// Converts 1-based `(line_1, char_col_1)` from `SourceMap` into a 0-based UTF-16 [`Utf16Pos`].
///
/// # Arguments
/// * `text` - UTF-8 source buffer.
/// * `line_1` - 1-based line number.
/// * `char_col_1` - 1-based Unicode scalar column number.
///
/// # Returns
/// UTF-16 [`Utf16Pos`].
fn logical_to_utf16_pos(text: &str, line_1: usize, char_col_1: usize) -> Utf16Pos {
    let l0 = line_1.saturating_sub(1);
    let n_chars = char_col_1.saturating_sub(1);
    let col_u16 = text.split('\n').nth(l0).map_or(n_chars, |raw_ln| {
        let ln = raw_ln.strip_suffix('\r').unwrap_or(raw_ln);
        ln.chars().take(n_chars).map(char::len_utf16).sum()
    });
    Utf16Pos {
        line: l0,
        character: col_u16,
    }
}

/// Finds whole-word identifier `word` inside `line`, returning its byte offset when present.
///
/// # Arguments
/// * `line` - Single LF-stripped source line.
/// * `word` - Identifier to locate.
///
/// # Returns
/// Byte offset of `word` within `line`.
fn find_wasm_word_in_line(line: &str, word: &str) -> Option<usize> {
    let mut from: usize = 0;
    while let Some(rel) = line.get(from..).and_then(|s| s.find(word)) {
        let pos = from.saturating_add(rel);
        let after = pos.saturating_add(word.len());
        let before_ok = line
            .get(..pos)
            .and_then(|s| s.chars().last())
            .is_none_or(|c| !is_ocaml_ident_continue(c));
        let after_ok = line
            .get(after..)
            .and_then(|s| s.chars().next())
            .is_none_or(|c| !is_ocaml_ident_continue(c));
        if before_ok && after_ok {
            return Some(pos);
        }
        from = pos.saturating_add(1);
    }
    None
}

/// Builds a UTF-16 [`Utf16Span`] covering identifier `name` at 1-based `(line_1, char_col_1)`.
///
/// # Arguments
/// * `text` - UTF-8 source buffer.
/// * `line_1` - 1-based line number.
/// * `char_col_1` - 1-based Unicode scalar column number.
/// * `name` - Identifier text.
///
/// # Returns
/// UTF-16 [`Utf16Span`].
fn ident_utf16_span(text: &str, line_1: usize, char_col_1: usize, name: &str) -> Utf16Span {
    let mut start = logical_to_utf16_pos(text, line_1, char_col_1);
    let l0 = line_1.saturating_sub(1);
    if let Some(raw_ln) = text.split('\n').nth(l0) {
        let ln = raw_ln.strip_suffix('\r').unwrap_or(raw_ln);
        let tail: String = ln.chars().skip(char_col_1.saturating_sub(1)).collect();
        if !tail.starts_with(name)
            && let Some(bpos) = find_wasm_word_in_line(ln, name)
        {
            start.character = ln
                .get(..bpos)
                .unwrap_or("")
                .chars()
                .map(char::len_utf16)
                .sum();
        }
    }
    let len_u16: usize = name.chars().map(char::len_utf16).sum::<usize>().max(1);
    Utf16Span {
        start,
        end: Utf16Pos {
            line: start.line,
            character: start.character.saturating_add(len_u16),
        },
    }
}

/// Converts an AST [`SourceSpan`] inside `typed` into a UTF-16 [`Utf16Span`] in `text`.
///
/// # Arguments
/// * `text` - UTF-8 source buffer.
/// * `typed` - Elaborated [`TypedModule`].
/// * `span` - AST [`SourceSpan`].
///
/// # Returns
/// UTF-16 [`Utf16Span`].
fn ast_span_to_utf16(text: &str, typed: &TypedModule, span: SourceSpan) -> Utf16Span {
    let sl = typed.source_map.resolve_offset(span.start());
    let el = typed.source_map.resolve_offset(span.end());
    Utf16Span {
        start: logical_to_utf16_pos(text, sl.line.get(), sl.column.get()),
        end: logical_to_utf16_pos(text, el.line.get(), el.column.get()),
    }
}

/// Reports whether `name` is an internal broken-buffer recovery placeholder identifier.
///
/// # Arguments
/// * `name` - Candidate identifier.
///
/// # Returns
/// `true` for `__olang_typed_hole` or `Olang_m_`.
fn is_wasm_recovery_ident(name: &str) -> bool {
    matches!(name, "__olang_typed_hole" | "Olang_m_")
}

/// Extracts the [`ModuleSigBody`] of `sid` when `sid` is a `SemSig::Structure`.
///
/// # Arguments
/// * `arena` - [`olang_sema::types::TypeArena`].
/// * `sid` - Target [`SigId`].
///
/// # Returns
/// `Some(&ModuleSigBody)` for structure modules, `None` for functors.
fn wasm_sig_as_structure(
    arena: &olang_sema::types::TypeArena,
    sid: SigId,
) -> Option<&ModuleSigBody> {
    arena.get_sig(sid).ok().and_then(|s| match s {
        SemSig::Structure(body) => Some(body.as_ref()),
        SemSig::Functor { .. } => None,
    })
}

/// Resolves a module chain `["List"]` or `["M", "Sub"]` to its [`ModuleSigBody`] in `typed`.
///
/// # Arguments
/// * `typed` - Elaborated [`TypedModule`].
/// * `chain` - Non-empty module path segments.
///
/// # Returns
/// Borrowed [`ModuleSigBody`], if resolved.
fn resolve_wasm_module_chain<'a>(
    typed: &'a TypedModule,
    chain: &[String],
) -> Option<&'a ModuleSigBody> {
    let root = chain.first()?;
    let mut sid: SigId = typed
        .sig_body
        .modules
        .get(root)
        .map(|m| m.sig_id)
        .or_else(|| typed.external_modules.get(root).copied())?;
    for sub in chain.get(1..).unwrap_or(&[]) {
        let body = wasm_sig_as_structure(&typed.arena, sid)?;
        sid = body.modules.get(sub)?.sig_id;
    }
    wasm_sig_as_structure(&typed.arena, sid)
}

/// Classifies the token immediately before UTF-16 `pos` in `text` into a [`WasmCompletionTrigger`].
///
/// # Arguments
/// * `text` - UTF-8 source buffer.
/// * `pos` - UTF-16 cursor [`Utf16Pos`].
///
/// # Returns
/// [`WasmCompletionTrigger`].
fn classify_wasm_completion_trigger(text: &str, pos: Utf16Pos) -> WasmCompletionTrigger {
    let bpos = utf16_pos_to_byte(text, pos);
    let before = text.get(..bpos).unwrap_or("");
    let line_prefix = before.rsplit('\n').next().unwrap_or(before);
    let tok_start = line_prefix
        .rfind(|c: char| !(is_ocaml_ident_continue(c) || c == '.' || c == '#'))
        .map_or(0, |i| i.saturating_add(1));
    let expr_tok = line_prefix.get(tok_start..).unwrap_or("");
    if let Some((recv, mpart)) = expr_tok.rsplit_once('#')
        && !recv.is_empty()
    {
        return WasmCompletionTrigger::ObjectMethod {
            receiver: recv.to_owned(),
            prefix: mpart.to_owned(),
        };
    }
    if let Some((qual, fpart)) = expr_tok.rsplit_once('.')
        && !qual.is_empty()
    {
        if qual.chars().next().is_some_and(|c| c.is_ascii_uppercase()) {
            let chain: Vec<String> = qual
                .split('.')
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect();
            return WasmCompletionTrigger::ModuleChain {
                chain,
                prefix: fpart.to_owned(),
            };
        }
        return WasmCompletionTrigger::RecordField {
            receiver: qual.to_owned(),
            prefix: fpart.to_owned(),
        };
    }
    WasmCompletionTrigger::Scope {
        prefix: expr_tok.to_owned(),
    }
}

/// Computes sorted [`WasmCompletionItem`] candidates at UTF-16 `pos` in `text`.
///
/// # Arguments
/// * `text` - UTF-8 source buffer.
/// * `pos` - UTF-16 cursor [`Utf16Pos`].
/// * `typed_opt` - Optional elaborated [`TypedModule`].
///
/// # Returns
/// Ordered [`WasmCompletionItem`] vector.
pub(super) fn compute_wasm_completions(
    text: &str,
    pos: Utf16Pos,
    typed_opt: Option<&TypedModule>,
) -> Vec<WasmCompletionItem> {
    let Some(typed) = typed_opt else {
        return Vec::new();
    };
    let trigger = classify_wasm_completion_trigger(text, pos);
    let mut map: BTreeMap<String, (u8, String)> = BTreeMap::new();
    match &trigger {
        WasmCompletionTrigger::ModuleChain { chain, .. } => {
            if let Some(body) = resolve_wasm_module_chain(typed, chain) {
                let qual = chain.join(".");
                for (k, v) in &body.values {
                    map.insert(k.clone(), (3, typed.arena.format_scheme(&v.scheme)));
                }
                for t in body.types.keys() {
                    map.insert(t.clone(), (22, format!("type {qual}.{t}")));
                }
                for c in body.ctors.keys() {
                    map.insert(c.clone(), (20, format!("constructor {qual}.{c}")));
                }
                for f in body.fields.keys() {
                    map.insert(f.clone(), (5, format!("field {qual}.{f}")));
                }
                for m in body.modules.keys() {
                    map.insert(m.clone(), (9, format!("module {qual}.{m}")));
                }
            }
        }
        WasmCompletionTrigger::RecordField { receiver, .. } => {
            populate_wasm_record_completions(typed, pos, receiver, &mut map);
        }
        WasmCompletionTrigger::ObjectMethod { receiver, .. } => {
            populate_wasm_object_completions(typed, pos, receiver, &mut map);
        }
        WasmCompletionTrigger::Scope { .. } => {
            populate_wasm_scope_completions(text, typed, pos, &mut map);
        }
    }
    let prefix = trigger.prefix();
    map.into_iter()
        .filter(|(lbl, _)| !is_wasm_recovery_ident(lbl) && lbl.starts_with(prefix))
        .map(|(label, (kind, detail))| WasmCompletionItem {
            label,
            kind,
            detail,
        })
        .collect()
}

/// Finds the inferred [`TypeId`] of variable `var_name` nearest `pos` in `typed`.
///
/// # Arguments
/// * `typed` - Elaborated [`TypedModule`].
/// * `pos` - Cursor [`Utf16Pos`].
/// * `var_name` - Variable identifier.
///
/// # Returns
/// Optional [`TypeId`].
fn lookup_wasm_var_type(typed: &TypedModule, pos: Utf16Pos, var_name: &str) -> Option<TypeId> {
    typed
        .symbols
        .defs()
        .iter()
        .rev()
        .find(|def| {
            def.namespace == Namespace::Value
                && def.name == var_name
                && def
                    .loc
                    .as_ref()
                    .is_some_and(|l| l.line.get().saturating_sub(1) <= pos.line)
        })
        .and_then(|def| def.scheme.as_ref().map(|sch| sch.body))
        .or_else(|| typed.sig_body.values.get(var_name).map(|v| v.scheme.body))
}

/// Populates record-field completion candidates for `r.` projections.
///
/// # Arguments
/// * `typed` - Elaborated [`TypedModule`].
/// * `pos` - Cursor [`Utf16Pos`].
/// * `receiver` - Receiver variable name.
/// * `out` - Destination `(label -> (kind, detail))` map.
fn populate_wasm_record_completions(
    typed: &TypedModule,
    pos: Utf16Pos,
    receiver: &str,
    out: &mut BTreeMap<String, (u8, String)>,
) {
    let decl_opt = lookup_wasm_var_type(typed, pos, receiver)
        .and_then(|tid| {
            let head = typed.arena.peel_head_type(tid);
            typed.arena.get(head).ok().and_then(|ty| {
                if let Ty::Constr { stamp, .. } = ty {
                    Some(*stamp)
                } else {
                    None
                }
            })
        })
        .and_then(|st| typed.arena.get_type_decl(st));
    if let Some(decl) = decl_opt
        && !decl.record_fields().is_empty()
    {
        for f in decl.record_fields() {
            out.insert(f.name.clone(), (5, typed.arena.format_type(f.field_ty)));
        }
        return;
    }
    for (fname, finfo) in &typed.sig_body.fields {
        out.insert(fname.clone(), (5, typed.arena.format_type(finfo.field_ty)));
    }
}

/// Populates object-method completion candidates for `obj#` method sends.
///
/// # Arguments
/// * `typed` - Elaborated [`TypedModule`].
/// * `pos` - Cursor [`Utf16Pos`].
/// * `receiver` - Receiver object variable name.
/// * `out` - Destination `(label -> (kind, detail))` map.
fn populate_wasm_object_completions(
    typed: &TypedModule,
    pos: Utf16Pos,
    receiver: &str,
    out: &mut BTreeMap<String, (u8, String)>,
) {
    let row_opt = lookup_wasm_var_type(typed, pos, receiver).and_then(|tid| {
        let head = typed.arena.peel_head_type(tid);
        typed.arena.get(head).ok().and_then(|ty| {
            if let Ty::Object(row_id) = ty {
                typed.arena.repr_obj_row(*row_id).ok()
            } else {
                None
            }
        })
    });
    if let Some((_, row_state)) = row_opt {
        for (mname, mentry) in &row_state.methods {
            out.insert(mname.clone(), (2, typed.arena.format_type(mentry.ty)));
        }
    }
}

/// Populates unqualified lexical-scope and top-level completion candidates at `pos`.
///
/// # Arguments
/// * `text` - UTF-8 source buffer.
/// * `typed` - Elaborated [`TypedModule`].
/// * `pos` - Cursor [`Utf16Pos`].
/// * `out` - Destination `(label -> (kind, detail))` map.
fn populate_wasm_scope_completions(
    text: &str,
    typed: &TypedModule,
    pos: Utf16Pos,
    out: &mut BTreeMap<String, (u8, String)>,
) {
    for snap in &typed.scope_snapshots {
        let sr = ast_span_to_utf16(text, typed, snap.span);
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
    for mname in typed
        .sig_body
        .modules
        .keys()
        .chain(typed.external_modules.keys())
    {
        out.entry(mname.clone())
            .or_insert_with(|| (9, format!("module {mname}")));
    }
    let max_line = pos.line.saturating_add(1);
    for def in typed.symbols.defs() {
        if def.loc.as_ref().is_some_and(|l| l.line.get() <= max_line) {
            match def.namespace {
                Namespace::Value => {
                    let detail = def
                        .scheme
                        .as_ref()
                        .map_or(String::new(), |sc| typed.arena.format_scheme(sc));
                    out.entry(def.name.clone()).or_insert((6, detail));
                }
                Namespace::Module => {
                    out.entry(def.name.clone())
                        .or_insert_with(|| (9, format!("module {}", def.name)));
                }
                Namespace::Type
                | Namespace::Constructor
                | Namespace::Label
                | Namespace::ModuleType
                | Namespace::Class
                | Namespace::ClassType
                | Namespace::InstVar => {}
            }
        }
    }
}

/// Looks up a [`SymbolDef`] by [`SymbolId`] inside `typed.symbols.defs()`.
///
/// # Arguments
/// * `typed` - Elaborated [`TypedModule`].
/// * `id` - Target [`SymbolId`].
///
/// # Returns
/// Borrowed [`SymbolDef`], if in bounds.
fn lookup_wasm_symbol_def(typed: &TypedModule, id: SymbolId) -> Option<&SymbolDef> {
    let idx = usize::try_from(id.raw()).unwrap_or(usize::MAX);
    typed.symbols.defs().get(idx)
}

/// Computes a structured [`WasmHoverInfo`] card at UTF-16 `pos` in `text`.
///
/// # Arguments
/// * `text` - UTF-8 source buffer.
/// * `pos` - UTF-16 cursor [`Utf16Pos`].
/// * `typed` - Elaborated [`TypedModule`].
///
/// # Returns
/// `Some(WasmHoverInfo)` when `pos` lands on a symbol, qualified member, or typed expression/pattern.
pub(super) fn compute_wasm_hover(
    text: &str,
    pos: Utf16Pos,
    typed: &TypedModule,
) -> Option<WasmHoverInfo> {
    if let Some((def, span)) = find_wasm_symbol_at(text, pos, typed) {
        let ty_s = def.scheme.as_ref().map_or_else(
            || def.namespace.as_str().to_owned(),
            |s| typed.arena.format_scheme(s),
        );
        let hdr = format!("{} {} : {ty_s}", def.namespace.as_str(), def.name);
        return Some(build_hover_info(&hdr, ty_s, span));
    }

    if let Some((chain, member, span)) = extract_wasm_qualified_at(text, pos)
        && !chain.is_empty()
        && let Some(body) = resolve_wasm_module_chain(typed, &chain)
    {
        let qual = format!("{}.{member}", chain.join("."));
        if let Some(v) = body.values.get(&member) {
            let ty_s = typed.arena.format_scheme(&v.scheme);
            return Some(build_hover_info(
                &format!("val {qual} : {ty_s}"),
                ty_s,
                span,
            ));
        }
        if body.types.contains_key(&member) {
            let hdr = format!("type {qual}");
            let inferred = hdr.clone();
            return Some(build_hover_info(&hdr, inferred, span));
        }
    }

    let ast_unit = typed.ast_unit.as_ref()?;
    let mut best: Option<(usize, TypeId, Utf16Span)> = None;
    for (&eid, &tid) in &typed.expr_types {
        let _ = ast_unit.arena.get(eid).map(|enode| {
            let sp = ast_span_to_utf16(text, typed, enode.span);
            if pos >= sp.start && pos <= sp.end {
                let len = enode
                    .span
                    .end()
                    .get()
                    .saturating_sub(enode.span.start().get());
                if best.as_ref().is_none_or(|(bl, _, _)| len <= *bl) {
                    best = Some((len, tid, sp));
                }
            }
        });
    }
    let (_, tid, span) = best?;
    let ty_s = typed.arena.format_type(tid);
    let inferred = ty_s.clone();
    Some(build_hover_info(&ty_s, inferred, span))
}

/// Builds a [`WasmHoverInfo`] from a code header, inferred type string, and [`Utf16Span`].
///
/// # Arguments
/// * `code_header` - OCaml signature or type header inside the fenced code block.
/// * `inferred_type` - Canonical OCaml type string.
/// * `span` - Highlighted UTF-16 [`Utf16Span`].
///
/// # Returns
/// [`WasmHoverInfo`].
fn build_hover_info(code_header: &str, inferred_type: String, span: Utf16Span) -> WasmHoverInfo {
    WasmHoverInfo {
        markdown: format!("```ocaml\n{code_header}\n```"),
        inferred_type,
        start_line: span.start.line,
        start_character: span.start.character,
        end_line: span.end.line,
        end_character: span.end.character,
    }
}

/// Finds a `SymbolRef` or `SymbolDef` covering UTF-16 `pos` in `text`.
///
/// # Arguments
/// * `text` - UTF-8 source buffer.
/// * `pos` - UTF-16 cursor [`Utf16Pos`].
/// * `typed` - Elaborated [`TypedModule`].
///
/// # Returns
/// `Some((&SymbolDef, Utf16Span))` when matched.
fn find_wasm_symbol_at<'a>(
    text: &str,
    pos: Utf16Pos,
    typed: &'a TypedModule,
) -> Option<(&'a SymbolDef, Utf16Span)> {
    for r in typed.symbols.refs() {
        if is_wasm_recovery_ident(&r.name) {
            continue;
        }
        let sp = ident_utf16_span(text, r.use_loc.line.get(), r.use_loc.column.get(), &r.name);
        if sp.start.line == pos.line
            && pos.character >= sp.start.character
            && pos.character <= sp.end.character
        {
            let def = lookup_wasm_symbol_def(typed, r.def_id)?;
            return Some((def, sp));
        }
    }
    for (d, loc) in typed
        .symbols
        .defs()
        .iter()
        .filter_map(|d| d.loc.as_ref().map(|loc| (d, loc)))
    {
        if is_wasm_recovery_ident(&d.name) {
            continue;
        }
        let sp = ident_utf16_span(text, loc.line.get(), loc.column.get(), &d.name);
        if sp.start.line == pos.line
            && pos.character >= sp.start.character
            && pos.character <= sp.end.character
        {
            return Some((d, sp));
        }
    }
    None
}

/// Extracts `(module_chain, member_ident, member_utf16_span)` around UTF-16 `pos` in `text`.
///
/// # Arguments
/// * `text` - UTF-8 source buffer.
/// * `pos` - UTF-16 cursor [`Utf16Pos`].
///
/// # Returns
/// `Some((chain, member, span))` if `pos` touches an identifier.
fn extract_wasm_qualified_at(
    text: &str,
    pos: Utf16Pos,
) -> Option<(Vec<String>, String, Utf16Span)> {
    let bpos = utf16_pos_to_byte(text, pos);
    let before = text.get(..bpos).unwrap_or("");
    let start_b = before
        .rfind(|c: char| !(is_ocaml_ident_continue(c) || c == '.'))
        .map_or(0, |i| i.saturating_add(1));
    let tail_len: usize = text
        .get(bpos..)
        .unwrap_or("")
        .chars()
        .take_while(|c| is_ocaml_ident_continue(*c))
        .map(char::len_utf8)
        .sum();
    let end_b = bpos.saturating_add(tail_len);
    let slice = text.get(start_b..end_b).unwrap_or("").trim_matches('.');
    let parts: Vec<&str> = slice.split('.').filter(|s| !s.is_empty()).collect();
    let last = (*parts.last()?).to_owned();
    let chain: Vec<String> = parts
        .get(..parts.len().saturating_sub(1))
        .unwrap_or(&[])
        .iter()
        .map(|&s| s.to_owned())
        .collect();
    let member_start = end_b.saturating_sub(last.len());
    let span = Utf16Span {
        start: byte_to_utf16_pos(text, member_start),
        end: byte_to_utf16_pos(text, end_b),
    };
    Some((chain, last, span))
}
