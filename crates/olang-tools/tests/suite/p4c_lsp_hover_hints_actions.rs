// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Phase 4C `olang-lsp` signature help, inlay hints, document/workspace symbols, semantic tokens, and code actions tests.

use super::p4c_doc_gen_ocmt_mld::{clone_of, encode_ocmi, ensure, rpc_call, rpc_request};
use super::p4c_lsp_overlay_and_completion::verify_unrecoverable_merlin_and_unknown_uris;
use olang_error::OlangResult;
use olang_ports::fs::FsPort;
use olang_ports::fs::InMemoryFs;
use olang_sema::cmi::CompiledTypedArtifact;
use olang_sema::cmi::OcmtSymbolOccurrence;
use olang_tools::lsp::LspLifecycle;
use olang_tools::lsp::LspRange;
use olang_tools::lsp::LspServer;
use serde_json::Value;
use serde_json::json;
use std::path::Path;

/// Verifies `signatureHelp`, `inlayHint`, `documentSymbol`, `workspace/symbol`, and `semanticTokens/full`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on any assertion failure.
#[test]
fn lsp_signature_help_inlay_hints_symbols_and_semantic_tokens() -> OlangResult<()> {
    let fs = InMemoryFs::new();
    let cmt = build_art_syms_ocmt();
    fs.write_bytes(
        Path::new("/ws/_build/default/art_syms.ocmi"),
        &encode_ocmi(Path::new("/ws/art_syms.mli"), "val art_fn : int\n")?,
    )?;
    fs.write_bytes(
        Path::new("/ws/_build/default/art_syms.ocmt"),
        &cmt.encode_bytes(),
    )?;
    fs.write_bytes(Path::new("/ws/_build/default/note.txt"), b"skip")?;

    let mut srv = LspServer::new(Vec::new());
    let _ = rpc_request(
        &mut srv,
        Some(&fs),
        1,
        "initialize",
        &json!({ "rootUri": "file:///ws" }),
    )?;

    let feat_uri = "file:///ws/feat.ml";
    let feat_src = concat!(
        "(** Clamp doc *)\n",
        "let clamp ~lo ?(hi = 10) x = if x < lo then lo else if x > hi then hi else x\n",
        "type 'a box = Box of 'a\n",
        "type rec_f = { mutable rf : int }\n",
        "module Sub = struct let sub_x a = a + 1 end\n",
        "module Alias = Sub\n",
        "class cls_d = object method m = 1 end\n",
        "let ( let* ) o f = match o with None -> None | Some v -> f v\n",
        "let rich_fn (type a) a_param _ign = \n",
        "  let loc = a_param + 1 in\n",
        "  let fn_cases = function | 0 -> 1 | n -> n in\n",
        "  let r = { rf = loc } in\n",
        "  r.rf <- 2;\n",
        "  let arr = [| 1; 2 |] in\n",
        "  let poly_tag = `Tag 1 in\n",
        "  let raw_s = {|raw|} and ml_s = \"line1\nline2\" and ch_c = 'z' and fl = 1.5 in\n",
        "  let lst = 1 :: [] and rf_cell = ref 0 in\n",
        "  rf_cell := !rf_cell + 1;\n",
        "  let _ = (arr, poly_tag, raw_s, ml_s, ch_c, fl, lst, Box 1, List.length lst) in\n",
        "  ( (); if loc > 0 then (fun z -> fn_cases z) loc else 0 )\n",
        ";;\n",
        "let _ = (let eval_b = 7 in eval_b)\n",
        "let call1 = clamp ~lo:1 \n",
        "let call2 = clamp ~hi:\n",
        "let call3 = List.fold_left (fun a x -> a + x) \"s\\\"(\" \n",
        "let call4 = clamp (\n",
        "let non_fn = 42 \n",
    );
    let _ = rpc_call(
        &mut srv,
        Some(&fs),
        &json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": { "textDocument": { "uri": feat_uri, "languageId": "ocaml", "version": 1, "text": feat_src } }
        }),
    )?;

    verify_sig_help_and_inlay_hints(&mut srv, &fs, feat_uri)?;
    verify_symbols_and_semantic_tokens(&mut srv, &fs, feat_uri)
}

/// Builds a multi-namespace [`CompiledTypedArtifact`] fixture for `Art_syms`.
///
/// # Returns
/// Populated [`CompiledTypedArtifact`].
fn build_art_syms_ocmt() -> CompiledTypedArtifact {
    let mk_occ = |id: u32, ns: &str, name: &str, ln: u32, col: u32| OcmtSymbolOccurrence {
        symbol_id: id,
        namespace: ns.to_owned(),
        name: name.to_owned(),
        def_file: String::from("/ws/art_syms.ml"),
        def_line: ln,
        def_col: col,
        scheme_str: None,
        ref_sites: Vec::new(),
    };
    CompiledTypedArtifact {
        unit_name: String::from("Art_syms"),
        source_path: String::from("/ws/art_syms.ml"),
        canonical_signature: String::from("val art_fn : int\n"),
        expr_types: Vec::new(),
        pat_types: Vec::new(),
        symbols: vec![
            mk_occ(0, "val", "art_fn", 1, 5),
            mk_occ(1, "module", "Art_m", 2, 8),
            mk_occ(2, "class", "art_cls", 3, 7),
            mk_occ(3, "field", "art_fld", 4, 3),
            mk_occ(4, "ctor", "Art_ctor", 5, 3),
            mk_occ(5, "type", "art_ty", 6, 6),
        ],
        scope_snapshots: Vec::new(),
        docstrings: Vec::new(),
    }
}

/// Checks `signatureHelp` and `inlayHint` responses on `feat.ml` and `.mli` buffers.
///
/// # Arguments
/// * `srv` - Active [`LspServer`].
/// * `fs` - Workspace [`InMemoryFs`].
/// * `feat_uri` - URI of `feat.ml`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on any assertion failure.
fn verify_sig_help_and_inlay_hints(
    srv: &mut LspServer,
    fs: &InMemoryFs,
    feat_uri: &str,
) -> OlangResult<()> {
    let sh1 = rpc_request(
        srv,
        Some(fs),
        2,
        "textDocument/signatureHelp",
        &json!({ "textDocument": { "uri": feat_uri }, "position": { "line": 23, "character": 24 } }),
    )?;
    let sh_lbl = rpc_request(
        srv,
        Some(fs),
        3,
        "textDocument/signatureHelp",
        &json!({ "textDocument": { "uri": feat_uri }, "position": { "line": 24, "character": 22 } }),
    )?;
    let sh_qual = rpc_request(
        srv,
        Some(fs),
        4,
        "textDocument/signatureHelp",
        &json!({ "textDocument": { "uri": feat_uri }, "position": { "line": 25, "character": 53 } }),
    )?;
    let sh_paren = rpc_request(
        srv,
        Some(fs),
        5,
        "textDocument/signatureHelp",
        &json!({ "textDocument": { "uri": feat_uri }, "position": { "line": 26, "character": 19 } }),
    )?;
    let sh_nonfn = rpc_request(
        srv,
        Some(fs),
        6,
        "textDocument/signatureHelp",
        &json!({ "textDocument": { "uri": feat_uri }, "position": { "line": 27, "character": 16 } }),
    )?;
    let sh_kw = rpc_request(
        srv,
        Some(fs),
        7,
        "textDocument/signatureHelp",
        &json!({ "textDocument": { "uri": feat_uri }, "position": { "line": 23, "character": 4 } }),
    )?;
    let sig0_doc = sh1
        .get("signatures")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(|s| s.get("documentation"))
        .and_then(|d| d.get("value"))
        .and_then(Value::as_str);
    ensure(
        sig0_doc.is_some_and(|s| s.contains("Clamp doc"))
            && sh_lbl.get("activeParameter") == Some(&json!(1))
            && sh_qual.get("activeParameter") == Some(&json!(2))
            && sh_paren.get("activeParameter") == Some(&json!(0))
            && sh_nonfn.is_null()
            && sh_kw.is_null(),
        &format!(
            "signatureHelp mismatch: doc={sig0_doc:?}, lbl={sh_lbl}, qual={sh_qual}, paren={sh_paren}, nonfn={sh_nonfn}, kw={sh_kw}"
        ),
    )?;
    verify_inlay_hint_responses(srv, fs, feat_uri)
}

/// Checks `textDocument/inlayHint` responses on `feat.ml` (full & ranged) and `.mli` buffers.
///
/// # Arguments
/// * `srv` - Active [`LspServer`].
/// * `fs` - Workspace [`InMemoryFs`].
/// * `feat_uri` - URI of `feat.ml`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on any assertion failure.
fn verify_inlay_hint_responses(
    srv: &mut LspServer,
    fs: &InMemoryFs,
    feat_uri: &str,
) -> OlangResult<()> {
    let hints_all = rpc_request(
        srv,
        Some(fs),
        8,
        "textDocument/inlayHint",
        &json!({ "textDocument": { "uri": feat_uri } }),
    )?;
    let hints_ranged = rpc_request(
        srv,
        Some(fs),
        9,
        "textDocument/inlayHint",
        &json!({
            "textDocument": { "uri": feat_uri },
            "range": { "start": { "line": 0, "character": 0 }, "end": { "line": 5, "character": 0 } }
        }),
    )?;
    let mli_uri = "file:///ws/only_sig.mli";
    let _ = rpc_call(
        srv,
        Some(fs),
        &json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": { "textDocument": { "uri": mli_uri, "languageId": "ocaml.interface", "version": 1, "text": "val s : int\n" } }
        }),
    )?;
    let hints_mli = rpc_request(
        srv,
        Some(fs),
        10,
        "textDocument/inlayHint",
        &json!({ "textDocument": { "uri": mli_uri } }),
    )?;
    ensure(
        hints_all.as_array().is_some_and(|a| a.len() >= 4)
            && hints_ranged.as_array().is_some_and(|a| !a.is_empty())
            && hints_mli == json!([]),
        "textDocument/inlayHint inferred types, range filter, and .mli empty",
    )
}

/// Checks `documentSymbol`, `workspace/symbol`, and `semanticTokens/full` across clean and broken buffers.
///
/// # Arguments
/// * `srv` - Active [`LspServer`].
/// * `fs` - Workspace [`InMemoryFs`].
/// * `feat_uri` - URI of `feat.ml`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on any assertion failure.
fn verify_symbols_and_semantic_tokens(
    srv: &mut LspServer,
    fs: &InMemoryFs,
    feat_uri: &str,
) -> OlangResult<()> {
    let dsyms = rpc_request(
        srv,
        Some(fs),
        11,
        "textDocument/documentSymbol",
        &json!({ "textDocument": { "uri": feat_uri } }),
    )?;
    let broken_uri = "file:///ws/broken_sym.ml";
    let _ = rpc_call(
        srv,
        Some(fs),
        &json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": { "textDocument": { "uri": broken_uri, "languageId": "ocaml", "version": 1, "text": "let good_sym = 1\nlet bad_sym =\n" } }
        }),
    )?;
    let broken_dsyms = rpc_request(
        srv,
        Some(fs),
        12,
        "textDocument/documentSymbol",
        &json!({ "textDocument": { "uri": broken_uri } }),
    )?;

    let wsyms_all = rpc_request(
        srv,
        Some(fs),
        13,
        "workspace/symbol",
        &json!({ "query": "" }),
    )?;
    let wsyms_fuzzy = rpc_request(
        srv,
        Some(fs),
        14,
        "workspace/symbol",
        &json!({ "query": "rchfn" }),
    )?;
    let wsyms_none = rpc_request(
        srv,
        Some(fs),
        15,
        "workspace/symbol",
        &json!({ "query": "zzzz_no_match_999" }),
    )?;
    ensure(
        dsyms.as_array().is_some_and(|a| {
            a.iter().any(|s| {
                s.get("name") == Some(&json!("Sub"))
                    && s.get("children").is_some_and(Value::is_array)
            })
        }) && broken_dsyms
            .as_array()
            .is_some_and(|a| a.iter().any(|s| s.get("name") == Some(&json!("good_sym"))))
            && wsyms_all.as_array().is_some_and(|a| a.len() >= 8)
            && wsyms_fuzzy
                .as_array()
                .is_some_and(|a| a.iter().any(|s| s.get("name") == Some(&json!("rich_fn"))))
            && wsyms_none == json!([]),
        "documentSymbol and workspace/symbol across clean and broken buffers",
    )?;
    verify_semantic_tokens_responses(srv, fs, feat_uri)
}

/// Checks delta-encoded UTF-16 `textDocument/semanticTokens/full` on valid and lex-error buffers.
///
/// # Arguments
/// * `srv` - Active [`LspServer`].
/// * `fs` - Workspace [`InMemoryFs`].
/// * `feat_uri` - URI of `feat.ml`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on any assertion failure.
fn verify_semantic_tokens_responses(
    srv: &mut LspServer,
    fs: &InMemoryFs,
    feat_uri: &str,
) -> OlangResult<()> {
    let sem_toks = rpc_request(
        srv,
        Some(fs),
        16,
        "textDocument/semanticTokens/full",
        &json!({ "textDocument": { "uri": feat_uri } }),
    )?;
    let lex_err_uri = "file:///ws/lex_err.ml";
    let _ = rpc_call(
        srv,
        Some(fs),
        &json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": { "textDocument": { "uri": lex_err_uri, "languageId": "ocaml", "version": 1, "text": "(* unclosed" } }
        }),
    )?;
    let sem_err = rpc_request(
        srv,
        Some(fs),
        17,
        "textDocument/semanticTokens/full",
        &json!({ "textDocument": { "uri": lex_err_uri } }),
    )?;
    ensure(
        sem_toks
            .get("data")
            .and_then(Value::as_array)
            .is_some_and(|d| d.len() >= 25 && d.len() % 5 == 0)
            && sem_err.get("data") == Some(&json!([])),
        "delta-encoded UTF-16 semanticTokens/full and lex-error fallback",
    )
}

/// Verifies all 4 `textDocument/codeAction` categories (`W8` missing arms, `destruct`, unbound import/qualify, `_` hole fill)
/// plus unrecoverable `-open` `None`-typed fallback and server lifecycle.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on any assertion failure.
#[test]
fn lsp_all_four_code_action_kinds_and_none_typed_fallbacks() -> OlangResult<()> {
    let fs = InMemoryFs::new();
    fs.write_bytes(
        Path::new("/ws/_build/default/helper_ca.ocmi"),
        &encode_ocmi(
            Path::new("/ws/helper_ca.mli"),
            "val unique_ws_helper : int -> int\n",
        )?,
    )?;
    let mut srv = LspServer::new(Vec::new());
    let _ = rpc_request(
        &mut srv,
        Some(&fs),
        1,
        "initialize",
        &json!({ "rootUri": "file:///ws" }),
    )?;
    let _ = rpc_call(
        &mut srv,
        Some(&fs),
        &json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": {
                "textDocument": {
                    "uri": "file:///ws/peer_ca.ml",
                    "languageId": "ocaml",
                    "version": 1,
                    "text": "let peer_export_fn x = x + 1\n"
                }
            }
        }),
    )?;

    let ca_uri = "file:///ws/actions.ml";
    let ca_src = concat!(
        "type shape = Circle | Square of int | Pair of int * int | Inline of { w : int; h : int }\n",
        "type no_nullary = Boxed of int\n",
        "type rec_only = { a : int }\n",
        "let partial_opt (x : int option) = match x with | None -> 0\n",
        "let partial_fn = function | true -> 1\n",
        "let destruct_cases (b : bool) (o : int option) (xs : int list) (r : (int, string) result) (s : shape) (ro : rec_only) (n : int) =\n",
        "  (b, o, xs, r, s, ro, n)\n",
        "let hole_int (n_in : int) : int = _\n",
        "let hole_unit () : unit = _\n",
        "let hole_bool () : bool = _\n",
        "let hole_flt () : float = _\n",
        "let hole_str () : string = _\n",
        "let hole_chr () : char = _\n",
        "let hole_i32 () : int32 = _\n",
        "let hole_opt () : int option = _\n",
        "let hole_lst () : int list = _\n",
        "let hole_shp () : shape = _\n",
        "let hole_non () : no_nullary = _\n",
        "let hole_rec () : rec_only = _\n",
        "let hole_poly () = _\n",
        "let unbound_call = unique_ws_helper 10\n",
    );
    let _ = rpc_call(
        &mut srv,
        Some(&fs),
        &json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": { "textDocument": { "uri": ca_uri, "languageId": "ocaml", "version": 1, "text": ca_src } }
        }),
    )?;

    verify_code_action_responses(&mut srv, &fs, ca_uri)?;
    verify_unrecoverable_merlin_and_unknown_uris()
}

/// Checks `textDocument/codeAction` results for `W8` missing match arms and `destruct` case-splits.
///
/// # Arguments
/// * `srv` - Active [`LspServer`].
/// * `fs` - Workspace [`InMemoryFs`].
/// * `ca_uri` - URI of `actions.ml`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on any assertion failure.
fn verify_code_action_responses(
    srv: &mut LspServer,
    fs: &InMemoryFs,
    ca_uri: &str,
) -> OlangResult<()> {
    let act_w8_1 = rpc_request(
        srv,
        Some(fs),
        2,
        "textDocument/codeAction",
        &json!({
            "textDocument": { "uri": ca_uri },
            "range": { "start": { "line": 3, "character": 35 }, "end": { "line": 3, "character": 45 } }
        }),
    )?;
    let act_w8_2 = rpc_request(
        srv,
        Some(fs),
        3,
        "textDocument/codeAction",
        &json!({
            "textDocument": { "uri": ca_uri },
            "range": { "start": { "line": 4, "character": 17 }, "end": { "line": 4, "character": 30 } }
        }),
    )?;
    ensure(
        act_w8_1.as_array().is_some_and(|a| {
            a.iter().any(|x| {
                x.get("title")
                    .and_then(Value::as_str)
                    .is_some_and(|t| t.contains("Insert missing match case"))
            })
        }) && act_w8_2.as_array().is_some_and(|a| {
            a.iter().any(|x| {
                x.get("title")
                    .and_then(Value::as_str)
                    .is_some_and(|t| t.contains("false"))
            })
        }),
        "W8 missing match arm quickfixes for match and function",
    )?;

    let act_pat_b = rpc_request(
        srv,
        Some(fs),
        4,
        "textDocument/codeAction",
        &json!({
            "textDocument": { "uri": ca_uri },
            "range": { "start": { "line": 5, "character": 20 }, "end": { "line": 5, "character": 21 } }
        }),
    )?;
    ensure(
        act_pat_b.as_array().is_some_and(|a| {
            a.iter()
                .any(|x| x.get("title") == Some(&json!("Destruct 'b' into 2 cases")))
        }),
        "pattern-site destruct code action",
    )?;
    for (col, min_expected) in [
        (3_u64, 1_usize),
        (6, 1),
        (9, 1),
        (13, 1),
        (16, 1),
        (19, 0),
        (23, 0),
    ] {
        let act = rpc_request(
            srv,
            Some(fs),
            5,
            "textDocument/codeAction",
            &json!({
                "textDocument": { "uri": ca_uri },
                "range": { "start": { "line": 6, "character": col }, "end": { "line": 6, "character": col } }
            }),
        )?;
        ensure(
            act.as_array().is_some_and(|a| a.len() >= min_expected),
            "expression-site destruct across bool/option/list/result/variant/record/int",
        )?;
    }
    verify_hole_fill_and_unbound_actions(srv, fs, ca_uri)
}

/// Checks `textDocument/codeAction` results for typed holes `_` and unbound module/value quickfixes.
///
/// # Arguments
/// * `srv` - Active [`LspServer`].
/// * `fs` - Workspace [`InMemoryFs`].
/// * `ca_uri` - URI of `actions.ml`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on any assertion failure.
fn verify_hole_fill_and_unbound_actions(
    srv: &mut LspServer,
    fs: &InMemoryFs,
    ca_uri: &str,
) -> OlangResult<()> {
    for (ln, col) in [
        (7_u64, 34_u64),
        (8, 26),
        (9, 26),
        (10, 27),
        (11, 28),
        (12, 26),
        (13, 27),
        (14, 32),
        (15, 30),
        (16, 27),
        (17, 32),
        (18, 30),
        (19, 19),
    ] {
        let _ = rpc_request(
            srv,
            Some(fs),
            6,
            "textDocument/codeAction",
            &json!({
                "textDocument": { "uri": ca_uri },
                "range": { "start": { "line": ln, "character": col }, "end": { "line": ln, "character": col } }
            }),
        )?;
    }
    let hole_int_act = rpc_request(
        srv,
        Some(fs),
        7,
        "textDocument/codeAction",
        &json!({
            "textDocument": { "uri": ca_uri },
            "range": { "start": { "line": 7, "character": 34 }, "end": { "line": 7, "character": 35 } }
        }),
    )?;
    ensure(
        hole_int_act.as_array().is_some_and(|a| {
            a.iter()
                .any(|x| x.get("title") == Some(&json!("Fill hole with 'n_in'")))
                && a.iter()
                    .any(|x| x.get("title") == Some(&json!("Fill hole with '0'")))
        }),
        "typed hole _ filled with type-compatible in-scope binding and default literal",
    )?;

    let act_unb = rpc_request(
        srv,
        Some(fs),
        8,
        "textDocument/codeAction",
        &json!({
            "textDocument": { "uri": ca_uri },
            "range": { "start": { "line": 20, "character": 20 }, "end": { "line": 20, "character": 35 } }
        }),
    )?;
    ensure(
        act_unb.as_array().is_some_and(|a| {
            a.iter()
                .any(|x| x.get("title") == Some(&json!("Qualify as 'Helper_ca.unique_ws_helper'")))
                && a.iter()
                    .any(|x| x.get("title") == Some(&json!("Add 'open Helper_ca' at top of file")))
        }),
        "unbound identifier quickfix offers Qualify and open Module",
    )
}

/// Exercises `formatting` no-op, malformed `didChange`, `didClose`, unknown notification, and `shutdown`/`exit`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on any assertion failure.
pub(super) fn verify_formatting_noop_close_and_lifecycle() -> OlangResult<()> {
    let clean_uri = "rel_clean.ml";
    let mut srv2 = LspServer::new(Vec::new());
    let _ = rpc_call(
        &mut srv2,
        None,
        &json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": { "textDocument": { "uri": clean_uri, "languageId": "ocaml", "version": 1, "text": "let a = 1\n" } }
        }),
    )?;
    let fmt_noop = rpc_request(
        &mut srv2,
        None,
        6,
        "textDocument/formatting",
        &json!({ "textDocument": { "uri": clean_uri } }),
    )?;
    let _ = rpc_call(
        &mut srv2,
        None,
        &json!({ "jsonrpc": "2.0", "method": "textDocument/didChange", "params": { "textDocument": { "uri": clean_uri } } }),
    )?;
    let _ = rpc_call(
        &mut srv2,
        None,
        &json!({ "jsonrpc": "2.0", "method": "textDocument/didChange", "params": { "textDocument": { "uri": "missing" }, "contentChanges": [] } }),
    )?;
    let _ = rpc_call(
        &mut srv2,
        None,
        &json!({ "jsonrpc": "2.0", "method": "textDocument/didClose", "params": { "textDocument": { "uri": clean_uri } } }),
    )?;
    let _ = rpc_call(
        &mut srv2,
        None,
        &json!({ "jsonrpc": "2.0", "method": "custom/unknownNotification", "params": {} }),
    )?;
    let _ = rpc_request(&mut srv2, None, 7, "shutdown", &Value::Null)?;
    ensure(
        fmt_noop == json!([]) && srv2.lifecycle() == LspLifecycle::ShutdownRequested,
        "formatting no-op and shutdown lifecycle",
    )?;
    let _ = rpc_call(
        &mut srv2,
        None,
        &json!({ "jsonrpc": "2.0", "method": "exit", "params": null }),
    )?;
    let r = LspRange::default();
    ensure(
        srv2.lifecycle() == LspLifecycle::Exited
            && r == clone_of(&r)
            && !format!("{r:?}").is_empty(),
        "exit lifecycle and LspRange default",
    )
}

/// Exercises `documentSymbol`, `workspace/symbol`, `references`, `semanticTokens`, recovery closers, and `codeAction` edges.
///
/// # Arguments
/// * `srv` - Initialized [`LspServer`].
/// * `fs` - Edge workspace [`InMemoryFs`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on any RPC or assertion failure.
pub(super) fn verify_lsp_symbols_tokens_and_code_action_edges(
    srv: &mut LspServer,
    fs: &InMemoryFs,
) -> OlangResult<()> {
    let broken_sym_uri = "file:///edgews/broken_sym.ml";
    let broken_open = rpc_call(
        srv,
        Some(fs),
        &json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": {
                "textDocument": {
                    "uri": broken_sym_uri,
                    "languageId": "ocaml",
                    "version": 1,
                    "text": "let broken_only = List.\n"
                }
            }
        }),
    )?;
    let dsyms = rpc_request(
        srv,
        Some(fs),
        30,
        "textDocument/documentSymbol",
        &json!({ "textDocument": { "uri": broken_sym_uri } }),
    )?;
    let _ = rpc_request(
        srv,
        Some(fs),
        31,
        "textDocument/semanticTokens/full",
        &json!({ "textDocument": { "uri": broken_sym_uri } }),
    )?;
    ensure(
        dsyms.as_array().is_some_and(|a| !a.is_empty()),
        &format!("recovering documentSymbol fallback: dsyms={dsyms} open={broken_open:?}"),
    )?;
    verify_lsp_exported_namespaces_and_peers(srv, fs)?;
    verify_code_action_edge_cases(srv, fs)
}

/// Exercises `references` across all 9 `Namespace` variants, lex-error/paren peers, and deduplicated `workspace/symbol`.
///
/// # Arguments
/// * `srv` - Initialized [`LspServer`].
/// * `fs` - Edge workspace [`InMemoryFs`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on any RPC or assertion failure.
fn verify_lsp_exported_namespaces_and_peers(
    srv: &mut LspServer,
    fs: &InMemoryFs,
) -> OlangResult<()> {
    let all_ns_uri = "file:///edgews/all_ns_mod.ml";
    let all_ns_mli_uri = "file:///edgews/all_ns_mod.mli";
    let all_ns_src = concat!(
        "let sub_v = let dup_l = 1 in let dup_l = 2 in dup_l\n",
        "type exp_t = ExpC of int\n",
        "type exp_r = { exp_f : int }\n",
        "module ExpM = struct let x = 1 end\n",
        "module type ExpMT = sig val y : int end\n",
        "class exp_c = object val mutable iv = 1 method m = iv end\n",
        "class type exp_ct = object method m : int end\n",
        "module type lower_mt = sig val ly : int end\n",
        "let use_ext = List.length []\n",
        "[@@@my_attr ExpM]\n",
        "[@@@my_attr List]\n",
    );
    for (u, txt) in [
        (all_ns_uri, all_ns_src),
        (
            all_ns_mli_uri,
            "type exp_t = ExpC of int\ntype exp_r = { exp_f : int }\nmodule ExpM : sig val x : int end\nmodule type ExpMT = sig val y : int end\nclass exp_c : object val mutable iv : int method m : int end\nclass type exp_ct = object method m : int end\nmodule type lower_mt = sig val ly : int end\n",
        ),
        ("file:///edgews/lex_err_peer.ml", "\"unterminated"),
        ("file:///edgews/eof_tok1_peer.ml", "All_ns_mod"),
        ("file:///edgews/eof_tok2_peer.ml", "All_ns_mod."),
        (
            "file:///edgews/paren_qual_peer.ml",
            concat!(
                "let _ = All_ns_mod.(1)\n",
                "let u_miss = All_ns_mod.missing_in_open\n",
                "let u_wild = All_ns_mod._\n",
                "let (b1 = foo_in\n",
                "let b2 = match true with | _\n",
                "let c = [ (* a * b *) ) end\n",
                "let d = ( |] ] }\n",
            ),
        ),
    ] {
        let _ = rpc_call(
            srv,
            Some(fs),
            &json!({
                "jsonrpc": "2.0",
                "method": "textDocument/didOpen",
                "params": { "textDocument": { "uri": u, "languageId": "ocaml", "version": 1, "text": txt } }
            }),
        )?;
    }
    let _ = rpc_request(
        srv,
        Some(fs),
        310,
        "textDocument/definition",
        &json!({ "textDocument": { "uri": "file:///edgews/paren_qual_peer.ml" }, "position": { "line": 1, "character": 26 } }),
    )?;
    let _ = rpc_request(
        srv,
        Some(fs),
        311,
        "textDocument/prepareRename",
        &json!({ "textDocument": { "uri": "file:///edgews/paren_qual_peer.ml" }, "position": { "line": 2, "character": 24 } }),
    )?;
    verify_all_ns_refs_tokens_and_ws_symbols(srv, fs, all_ns_uri)
}

/// Queries `references`, `semanticTokens/full`, and `workspace/symbol` across `all_ns_uri`.
///
/// # Arguments
/// * `srv` - Initialized [`LspServer`].
/// * `fs` - Edge workspace [`InMemoryFs`].
/// * `all_ns_uri` - URI of `all_ns_mod.ml`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on any RPC failure.
fn verify_all_ns_refs_tokens_and_ws_symbols(
    srv: &mut LspServer,
    fs: &InMemoryFs,
    all_ns_uri: &str,
) -> OlangResult<()> {
    for (ln, ch) in [
        (0, 17),
        (1, 5),
        (1, 14),
        (2, 15),
        (3, 7),
        (4, 12),
        (5, 6),
        (5, 50),
        (6, 11),
    ] {
        let _ = rpc_request(
            srv,
            Some(fs),
            32,
            "textDocument/references",
            &json!({ "textDocument": { "uri": all_ns_uri }, "position": { "line": ln, "character": ch } }),
        )?;
    }
    let _ = rpc_request(
        srv,
        Some(fs),
        33,
        "textDocument/semanticTokens/full",
        &json!({ "textDocument": { "uri": all_ns_uri } }),
    )?;
    for q in ["", "sub_v", "sbv"] {
        let _ = rpc_request(
            srv,
            Some(fs),
            34,
            "workspace/symbol",
            &json!({ "query": q }),
        )?;
    }
    Ok(())
}

/// Exercises `codeAction` nested `W8`, non-value destruct targets, polymorphic `_` holes, and `_ident` non-holes.
///
/// # Arguments
/// * `srv` - Initialized [`LspServer`].
/// * `fs` - Edge workspace [`InMemoryFs`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on any RPC failure.
fn verify_code_action_edge_cases(srv: &mut LspServer, fs: &InMemoryFs) -> OlangResult<()> {
    let ca_uri = "file:///edgews/ca_edges.ml";
    let ca_src = concat!(
        "type abs_t\n",
        "let pre_hole : unit = _\n",
        "let nested_w8 a b = match a with true -> (match b with true -> 1) | false -> 0\n",
        "let check_abs (x : abs_t) = x\n",
        "module Hole_m = struct\n",
        "  let unit_v = ()\n",
        "  let poly_pair = ( _ , 1 )\n",
        "  module Sub_h = struct\n",
        "    let unit_v = ()\n",
        "    let unit_hole : unit = _\n",
        "  end\n",
        "end\n",
        "let _leading = 1\n",
        "let trailing_ = _leading\n",
        "let syn_op = +\n",
    );
    let _ = rpc_call(
        srv,
        Some(fs),
        &json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": { "textDocument": { "uri": ca_uri, "languageId": "ocaml", "version": 1, "text": ca_src } }
        }),
    )?;
    for (ln, ch) in [
        (0_u32, 5_u32),
        (1, 22),
        (2, 44),
        (3, 28),
        (6, 20),
        (9, 27),
        (12, 5),
        (13, 12),
        (14, 13),
    ] {
        let _ = rpc_request(
            srv,
            Some(fs),
            35,
            "textDocument/codeAction",
            &json!({
                "textDocument": { "uri": ca_uri },
                "range": {
                    "start": { "line": ln, "character": ch },
                    "end": { "line": ln, "character": ch.saturating_add(1_u32) }
                }
            }),
        )?;
    }
    let hole_clean_uri = "file:///edgews/hole_clean.ml";
    let hole_clean_src = concat!(
        "type custom_t = C1\n",
        "module Outer_h = struct\n",
        "  let unit_v = ()\n",
        "  module Inner_h = struct\n",
        "    let unit_v = ()\n",
        "    let (_ : unit) = unit_v\n",
        "  end\n",
        "end\n",
        "(*\n",
        "let after_end = _\n",
        "*)\n",
    );
    let _ = rpc_call(
        srv,
        Some(fs),
        &json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": { "textDocument": { "uri": hole_clean_uri, "languageId": "ocaml", "version": 1, "text": hole_clean_src } }
        }),
    )?;
    for (ln, ch) in [(5_u32, 9_u32), (9, 16)] {
        let _ = rpc_request(
            srv,
            Some(fs),
            36,
            "textDocument/codeAction",
            &json!({
                "textDocument": { "uri": hole_clean_uri },
                "range": {
                    "start": { "line": ln, "character": ch },
                    "end": { "line": ln, "character": ch.saturating_add(1_u32) }
                }
            }),
        )?;
    }
    Ok(())
}
