// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Phase 4C `olang-lsp` cross-file navigation, rename refactoring, `.merlin`/Dune discovery, and fault-recovery tests.

use super::p4c_doc_gen_ocmt_mld::{encode_ocmi, ensure, rpc_call, rpc_request};
use super::p4c_lsp_hover_hints_actions::verify_lsp_symbols_tokens_and_code_action_edges;
use super::p4c_lsp_overlay_and_completion::{
    setup_edge_workspace_fs, verify_lsp_completion_sighelp_and_inlay_edges,
};
use olang_error::OlangResult;
use olang_ports::fs::FsPort;
use olang_ports::fs::InMemoryFs;
use olang_sema::cmi::CompiledTypedArtifact;
use olang_sema::cmi::OcmtDocEntry;
use olang_sema::cmi::OcmtSymbolOccurrence;
use olang_tools::lsp::LspServer;
use serde_json::Value;
use serde_json::json;
use std::path::Path;
use std::path::PathBuf;

/// Verifies cross-file `definition`, `declaration`, `typeDefinition`, `switchImplIntf`, `references`,
/// `prepareRename`, and multi-file `rename` `WorkspaceEdit`s.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on any assertion failure.
#[test]
fn lsp_cross_file_navigation_references_and_rename() -> OlangResult<()> {
    let fs = InMemoryFs::new();
    stage_cross_file_disk_workspace(&fs)?;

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
        &json!({ "jsonrpc": "2.0", "method": "initialized", "params": {} }),
    )?;

    let peer_intf_uri = "file:///ws/helper.mli";
    let peer_impl_uri = "file:///ws/helper.ml";
    let app_ml_uri = "file:///ws/app.ml";
    for (u, txt) in [
        (
            peer_intf_uri,
            "(** Helper scale doc *)\ntype box_t = Box of int\nval scale : int -> box_t\n",
        ),
        (
            peer_impl_uri,
            "type box_t = Box of int\n(** Scale impl *)\nlet scale n = Box (n * 2)\nlet use_s = scale 3\n",
        ),
        (
            app_ml_uri,
            concat!(
                "type local_t = Loc of int\n",
                "type poly_r = { pf : 'a. 'a -> local_t }\n",
                "let mk_loc x = Loc x\n",
                "let tup_loc = (Loc 1, 2)\n",
                "let id_poly z = z\n",
                "let prim_v = 42\n",
                "let v1 = Helper.scale 5\n",
                "let v2 = Helper.Box 7\n",
                "let v3 = Cmt_mod.cfn (MyDisk.dfn (disk_fn 1))\n",
            ),
        ),
    ] {
        let _ = rpc_call(
            &mut srv,
            Some(&fs),
            &json!({
                "jsonrpc": "2.0",
                "method": "textDocument/didOpen",
                "params": { "textDocument": { "uri": u, "languageId": "ocaml", "version": 1, "text": txt } }
            }),
        )?;
    }

    verify_goto_typedef_and_switch(&mut srv, &fs, peer_impl_uri, peer_intf_uri, app_ml_uri)?;
    verify_references_and_rename(&mut srv, &fs, peer_impl_uri, peer_intf_uri, app_ml_uri)
}

/// Stages `.merlin`, `disk_open`, `myDisk`, and `cmt_mod.ocmt` on `fs` for cross-file LSP navigation tests.
///
/// # Arguments
/// * `fs` - Target [`InMemoryFs`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on encoding or [`FsPort`] write failure.
fn stage_cross_file_disk_workspace(fs: &InMemoryFs) -> OlangResult<()> {
    fs.write_bytes(
        Path::new("/ws/.merlin"),
        b"S .\nB _build/default\nFLG -open Disk_open\n",
    )?;
    fs.write_bytes(
        Path::new("/ws/_build/default/disk_open.ocmi"),
        &encode_ocmi(Path::new("/ws/disk_open.mli"), "val disk_fn : int -> int\n")?,
    )?;
    fs.write_bytes(
        Path::new("/ws/disk_open.mli"),
        b"val disk_fn : int -> int\n",
    )?;
    fs.write_bytes(Path::new("/ws/disk_open.ml"), b"let disk_fn x = x + 1\n")?;
    fs.write_bytes(
        Path::new("/ws/_build/default/myDisk.ocmi"),
        &encode_ocmi(
            Path::new("/ws/myDisk.mli"),
            "(** Disk doc *)\ntype dt = int\nval dfn : dt -> dt\n",
        )?,
    )?;
    fs.write_bytes(
        Path::new("/ws/myDisk.mli"),
        b"(** Disk doc *)\ntype dt = int\nval dfn : dt -> dt\n",
    )?;
    fs.write_bytes(
        Path::new("/ws/myDisk.ml"),
        b"type dt = int\nlet\n  dfn x = x\n",
    )?;

    let cmt = CompiledTypedArtifact {
        unit_name: String::from("Cmt_mod"),
        source_path: String::from("/ws/cmt_mod.ml"),
        canonical_signature: String::from("val cfn : int -> int\n"),
        expr_types: Vec::new(),
        pat_types: Vec::new(),
        symbols: vec![OcmtSymbolOccurrence {
            symbol_id: 0,
            namespace: String::from("val"),
            name: String::from("cfn"),
            def_file: String::from("/ws/cmt_mod.ml"),
            def_line: 1,
            def_col: 5,
            scheme_str: Some(String::from("int -> int")),
            ref_sites: Vec::new(),
        }],
        scope_snapshots: Vec::new(),
        docstrings: vec![OcmtDocEntry {
            start_byte: 0,
            end_byte: 10,
            item_name: Some(String::from("cfn")),
            body: String::from("Doc from Cmt_mod.ocmt."),
        }],
    };
    fs.write_bytes(
        Path::new("/ws/_build/default/cmt_mod.ocmi"),
        &encode_ocmi(Path::new("/ws/cmt_mod.mli"), "val cfn : int -> int\n")?,
    )?;
    fs.write_bytes(
        Path::new("/ws/_build/default/cmt_mod.ocmt"),
        &cmt.encode_bytes(),
    )?;
    fs.write_bytes(Path::new("/ws/cmt_mod.ml"), b"let cfn a = a\n")?;
    fs.write_bytes(Path::new("/ws/cmt_mod.mli"), b"val cfn : int -> int\n")
}

/// Exercises `definition` and `declaration` across intra-file, open-peer, `.ocmt`, disk, and `-open` targets.
///
/// # Arguments
/// * `srv` - Active [`LspServer`].
/// * `fs` - Workspace [`InMemoryFs`].
/// * `peer_impl_uri` - URI of `helper.ml`.
/// * `peer_intf_uri` - URI of `helper.mli`.
/// * `app_ml_uri` - URI of `app.ml`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on any assertion failure.
fn verify_goto_typedef_and_switch(
    srv: &mut LspServer,
    fs: &InMemoryFs,
    peer_impl_uri: &str,
    peer_intf_uri: &str,
    app_ml_uri: &str,
) -> OlangResult<()> {
    for (method, u, ln, ch, exp_uri) in [
        (
            "textDocument/definition",
            peer_impl_uri,
            3_u64,
            13_u64,
            peer_impl_uri,
        ),
        (
            "textDocument/declaration",
            peer_impl_uri,
            3,
            13,
            peer_intf_uri,
        ),
        ("textDocument/definition", app_ml_uri, 6, 17, peer_impl_uri),
        ("textDocument/declaration", app_ml_uri, 6, 17, peer_intf_uri),
        (
            "textDocument/definition",
            app_ml_uri,
            8,
            11,
            "file:///ws/cmt_mod.ml",
        ),
        (
            "textDocument/definition",
            app_ml_uri,
            8,
            18,
            "file:///ws/cmt_mod.ml",
        ),
        (
            "textDocument/declaration",
            app_ml_uri,
            8,
            18,
            "file:///ws/cmt_mod.mli",
        ),
        (
            "textDocument/definition",
            app_ml_uri,
            8,
            31,
            "file:///ws/myDisk.ml",
        ),
        (
            "textDocument/definition",
            app_ml_uri,
            8,
            37,
            "file:///ws/disk_open.ml",
        ),
    ] {
        let res = rpc_request(
            srv,
            Some(fs),
            2,
            method,
            &json!({ "textDocument": { "uri": u }, "position": { "line": ln, "character": ch } }),
        )?;
        ensure(
            res.get("uri") == Some(&json!(exp_uri)),
            &format!("goto URI match ({method}, {u}, {ln}, {ch}): got {res}, expected {exp_uri}"),
        )?;
    }
    verify_hover_typedef_and_switch(srv, fs, peer_impl_uri, peer_intf_uri, app_ml_uri)
}

/// Exercises qualified `hover`, `typeDefinition`, and `ocamllsp/switchImplIntf`.
///
/// # Arguments
/// * `srv` - Active [`LspServer`].
/// * `fs` - Workspace [`InMemoryFs`].
/// * `peer_impl_uri` - URI of `helper.ml`.
/// * `peer_intf_uri` - URI of `helper.mli`.
/// * `app_ml_uri` - URI of `app.ml`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on any assertion failure.
fn verify_hover_typedef_and_switch(
    srv: &mut LspServer,
    fs: &InMemoryFs,
    peer_impl_uri: &str,
    peer_intf_uri: &str,
    app_ml_uri: &str,
) -> OlangResult<()> {
    for (ln, col) in [(6_u64, 17_u64), (7, 17)] {
        let h = rpc_request(
            srv,
            Some(fs),
            11,
            "textDocument/hover",
            &json!({ "textDocument": { "uri": app_ml_uri }, "position": { "line": ln, "character": col } }),
        )?;
        ensure(
            h.get("contents").and_then(|c| c.get("value")).is_some(),
            "qualified hover",
        )?;
    }
    let h_cmt = rpc_request(
        srv,
        Some(fs),
        13,
        "textDocument/hover",
        &json!({ "textDocument": { "uri": app_ml_uri }, "position": { "line": 8, "character": 18 } }),
    )?;
    ensure(
        h_cmt
            .get("contents")
            .and_then(|c| c.get("value"))
            .and_then(Value::as_str)
            .is_some_and(|s| s.contains("Doc from Cmt_mod.ocmt.")),
        "qualified hover loads docstring from .ocmt artifact",
    )?;

    for (ln, col, exp_opt) in [
        (2_u64, 5_u64, Some(app_ml_uri)),
        (3, 5, Some(app_ml_uri)),
        (1, 16, Some(app_ml_uri)),
        (4, 5, None),
        (5, 5, None),
        (6, 5, Some(peer_impl_uri)),
    ] {
        let td = rpc_request(
            srv,
            Some(fs),
            14,
            "textDocument/typeDefinition",
            &json!({ "textDocument": { "uri": app_ml_uri }, "position": { "line": ln, "character": col } }),
        )?;
        if let Some(eu) = exp_opt {
            ensure(
                td.get("uri") == Some(&json!(eu)),
                &format!("typeDefinition target ({ln}, {col}): got {td}, expected {eu}"),
            )?;
        } else {
            ensure(td.is_null(), "typeDefinition null on unbound/prim")?;
        }
    }

    let sw1 = rpc_request(
        srv,
        Some(fs),
        20,
        "ocamllsp/switchImplIntf",
        &json!([peer_impl_uri]),
    )?;
    let sw2 = rpc_request(
        srv,
        Some(fs),
        21,
        "ocamllsp/switchImplIntf",
        &json!({ "uri": peer_intf_uri }),
    )?;
    let sw3 = rpc_request(srv, Some(fs), 22, "ocamllsp/switchImplIntf", &json!({}))?;
    ensure(
        sw1 == json!([peer_intf_uri]) && sw2 == json!([peer_impl_uri]) && sw3 == json!([]),
        "ocamllsp/switchImplIntf array, object, and empty params",
    )
}

/// Exercises `references`, `prepareRename`, and multi-file `rename` across `helper.ml`, `helper.mli`, and `app.ml`.
///
/// # Arguments
/// * `srv` - Active [`LspServer`].
/// * `fs` - Workspace [`InMemoryFs`].
/// * `peer_impl_uri` - URI of `helper.ml`.
/// * `peer_intf_uri` - URI of `helper.mli`.
/// * `app_ml_uri` - URI of `app.ml`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on any assertion failure.
fn verify_references_and_rename(
    srv: &mut LspServer,
    fs: &InMemoryFs,
    peer_impl_uri: &str,
    peer_intf_uri: &str,
    app_ml_uri: &str,
) -> OlangResult<()> {
    for (u, ln, ch, inc_decl, min_len) in [
        (peer_impl_uri, 2_u64, 5_u64, true, 4_usize),
        (peer_impl_uri, 2, 5, false, 2),
        (app_ml_uri, 6, 18, true, 3),
        (app_ml_uri, 7, 17, false, 1),
    ] {
        let refs = rpc_request(
            srv,
            Some(fs),
            30,
            "textDocument/references",
            &json!({
                "textDocument": { "uri": u },
                "position": { "line": ln, "character": ch },
                "context": { "includeDeclaration": inc_decl }
            }),
        )?;
        ensure(
            refs.as_array().is_some_and(|a| a.len() >= min_len),
            "multi-file references honoring includeDeclaration",
        )?;
    }

    let prep_local = rpc_request(
        srv,
        Some(fs),
        34,
        "textDocument/prepareRename",
        &json!({ "textDocument": { "uri": peer_impl_uri }, "position": { "line": 2, "character": 5 } }),
    )?;
    let prep_qual = rpc_request(
        srv,
        Some(fs),
        35,
        "textDocument/prepareRename",
        &json!({ "textDocument": { "uri": app_ml_uri }, "position": { "line": 6, "character": 18 } }),
    )?;
    let prep_kw = rpc_request(
        srv,
        Some(fs),
        36,
        "textDocument/prepareRename",
        &json!({ "textDocument": { "uri": app_ml_uri }, "position": { "line": 6, "character": 1 } }),
    )?;
    ensure(
        prep_local.get("placeholder") == Some(&json!("scale"))
            && prep_qual.get("placeholder") == Some(&json!("scale"))
            && prep_kw.is_null(),
        "prepareRename local, cross-file qualified, and keyword rejection",
    )?;

    verify_multi_file_rename(srv, fs, peer_impl_uri, peer_intf_uri, app_ml_uri)
}

/// Exercises invalid-identifier rejection and multi-file `WorkspaceEdit` `textDocument/rename`.
///
/// # Arguments
/// * `srv` - Active [`LspServer`].
/// * `fs` - Workspace [`InMemoryFs`].
/// * `peer_impl_uri` - URI of `helper.ml`.
/// * `peer_intf_uri` - URI of `helper.mli`.
/// * `app_ml_uri` - URI of `app.ml`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on any assertion failure.
fn verify_multi_file_rename(
    srv: &mut LspServer,
    fs: &InMemoryFs,
    peer_impl_uri: &str,
    peer_intf_uri: &str,
    app_ml_uri: &str,
) -> OlangResult<()> {
    for bad_name in ["", "_", "let", "123bad"] {
        let r_bad = rpc_request(
            srv,
            Some(fs),
            37,
            "textDocument/rename",
            &json!({ "textDocument": { "uri": peer_impl_uri }, "position": { "line": 2, "character": 5 }, "newName": bad_name }),
        )?;
        ensure(r_bad.is_null(), "invalid rename identifier rejected")?;
    }

    let ws_edit = rpc_request(
        srv,
        Some(fs),
        38,
        "textDocument/rename",
        &json!({ "textDocument": { "uri": peer_impl_uri }, "position": { "line": 2, "character": 5 }, "newName": "rescale" }),
    )?;
    let changes = ws_edit.get("changes");
    ensure(
        changes
            .and_then(|c| c.get(peer_impl_uri))
            .is_some_and(Value::is_array)
            && changes
                .and_then(|c| c.get(peer_intf_uri))
                .is_some_and(Value::is_array)
            && changes
                .and_then(|c| c.get(app_ml_uri))
                .is_some_and(Value::is_array),
        "multi-file WorkspaceEdit rename updates .ml, .mli, and caller .ml",
    )
}

/// Exercises `lsp.rs` workspace discovery, `.merlin` read faults, Dune aliases, and virtual `W70` suppression.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on any RPC or assertion failure.
#[test]
fn lsp_remaining_discovery_and_handler_branches() -> OlangResult<()> {
    let fs = setup_edge_workspace_fs()?;
    let mut srv = LspServer::new(vec![
        PathBuf::from("/nonexistent_inc_dir"),
        PathBuf::from("/edgews/_build/default"),
    ]);
    let _ = rpc_request(
        &mut srv,
        Some(&fs),
        1,
        "initialize",
        &json!({
            "rootUri": "",
            "rootPath": "",
            "workspaceFolders": [{}, { "uri": "" }, { "uri": "file:///edgews" }, { "uri": "file:///plainws" }]
        }),
    )?;

    for (uri, text) in [
        ("bare_rel.ml", "let bare_v = 1\n"),
        ("file:///", "   \n  "),
        (
            "file:///edgews/broken_intf.mli",
            "val ok_v : int\nval bad_v :\n",
        ),
        (
            "file:///edgews/bad_warn.ml",
            "[@@@ocaml.warning \"invalid_xyz\"]\nlet a = 1\n",
        ),
        (
            "file:///edgews/empty_chunk.ml",
            "(*\nlet in_comment = 1\n*)\nlet\n  bare_kw =\nletter\n",
        ),
    ] {
        let _ = rpc_call(
            &mut srv,
            Some(&fs),
            &json!({
                "jsonrpc": "2.0",
                "method": "textDocument/didOpen",
                "params": { "textDocument": { "uri": uri, "languageId": "ocaml", "version": 1, "text": text } }
            }),
        )?;
    }

    let _ = rpc_request(
        &mut srv,
        Some(&fs),
        2,
        "textDocument/hover",
        &json!({ "textDocument": { "uri": "file:///" }, "position": { "line": 0, "character": 0 } }),
    )?;
    verify_sub_merlin_and_nofs_w70(&fs)?;
    verify_lsp_hover_goto_typedef_and_rename_edges(&mut srv, &fs)?;
    verify_lsp_completion_sighelp_and_inlay_edges(&mut srv, &fs)?;
    verify_lsp_symbols_tokens_and_code_action_edges(&mut srv, &fs)
}

/// Exercises self-module `-open` / Dune alias exclusion and virtual-FS `W70` suppression.
///
/// # Arguments
/// * `fs` - Edge workspace [`InMemoryFs`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on any RPC or assertion failure.
fn verify_sub_merlin_and_nofs_w70(fs: &InMemoryFs) -> OlangResult<()> {
    let mut sub_srv = LspServer::new(Vec::new());
    let _ = rpc_request(
        &mut sub_srv,
        Some(fs),
        1,
        "initialize",
        &json!({ "rootUri": "file:///edgews" }),
    )?;
    for (uri, text) in [
        ("file:///edgews/subd/sub.ml", "let self_v = 1\n"),
        ("file:///edgews/subd/wraplib__Sub.ml", "let full_v = 2\n"),
        (
            "file:///edgews/subd/other_subd.ml",
            "let ok = 1\nlet miss = nope_id\n",
        ),
    ] {
        let _ = rpc_call(
            &mut sub_srv,
            Some(fs),
            &json!({
                "jsonrpc": "2.0",
                "method": "textDocument/didOpen",
                "params": { "textDocument": { "uri": uri, "languageId": "ocaml", "version": 1, "text": text } }
            }),
        )?;
    }
    let _ = rpc_request(
        &mut sub_srv,
        Some(fs),
        3,
        "textDocument/definition",
        &json!({ "textDocument": { "uri": "file:///edgews/subd/other_subd.ml" }, "position": { "line": 1, "character": 12 } }),
    )?;

    let mut nofs_srv = LspServer::new(Vec::new());
    let diags = rpc_call(
        &mut nofs_srv,
        None,
        &json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": {
                "textDocument": {
                    "uri": "file:///nofs/w70.ml",
                    "languageId": "ocaml",
                    "version": 1,
                    "text": "[@@@ocaml.warning \"+70\"]\nlet f x = match x with true -> List.length []\n"
                }
            }
        }),
    )?;
    ensure(!diags.is_empty(), "W70 suppressed while W8 emitted")?;
    verify_lsp_unrecoverable_and_corrupt_cmi_fallbacks(&mut nofs_srv)
}

/// Exercises `typed == None` and `fs == None` fallbacks across `signatureHelp`, `documentSymbol`, `definition`, `references`, and `codeAction`.
///
/// # Arguments
/// * `nofs_srv` - [`LspServer`] running without a backing [`FsPort`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on any RPC failure.
fn verify_lsp_unrecoverable_and_corrupt_cmi_fallbacks(nofs_srv: &mut LspServer) -> OlangResult<()> {
    let _ = rpc_call(
        nofs_srv,
        None,
        &json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": {
                "textDocument": {
                    "uri": "file:///nofs/ext_miss.ml",
                    "languageId": "ocaml",
                    "version": 1,
                    "text": "(* top comment *)\nlet a = UnknownNoFs.fn\n"
                }
            }
        }),
    )?;
    let _ = rpc_call(
        nofs_srv,
        None,
        &json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": {
                "textDocument": {
                    "uri": "file:///nofs/clean_top.ml",
                    "languageId": "ocaml",
                    "version": 1,
                    "text": "(* f 1  *)\nlet f a b = a + b\n"
                }
            }
        }),
    )?;
    let _ = rpc_request(
        nofs_srv,
        None,
        78,
        "textDocument/completion",
        &json!({ "textDocument": { "uri": "file:///nofs/clean_top.ml" }, "position": { "line": 0, "character": 0 } }),
    )?;
    let _ = rpc_request(
        nofs_srv,
        None,
        77,
        "textDocument/signatureHelp",
        &json!({ "textDocument": { "uri": "file:///nofs/clean_top.ml" }, "position": { "line": 0, "character": 7 } }),
    )?;
    let _ = rpc_request(
        nofs_srv,
        None,
        80,
        "textDocument/definition",
        &json!({ "textDocument": { "uri": "file:///nofs/ext_miss.ml" }, "position": { "line": 1, "character": 21 } }),
    )?;
    let _ = rpc_request(
        nofs_srv,
        None,
        81,
        "textDocument/codeAction",
        &json!({
            "textDocument": { "uri": "file:///nofs/ext_miss.ml" },
            "range": { "start": { "line": 1, "character": 8 }, "end": { "line": 1, "character": 22 } }
        }),
    )?;
    verify_lsp_corrupt_cmi_and_none_typed_handlers()
}

/// Exercises `typed == None` handlers and corrupt / fault-injected `.ocmi` export scanning.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on any RPC failure.
fn verify_lsp_corrupt_cmi_and_none_typed_handlers() -> OlangResult<()> {
    let bad_fs = InMemoryFs::new();
    bad_fs.write_bytes(
        Path::new("/badcmi/.merlin"),
        b"FLG -open Missing_merlin_m\n",
    )?;
    bad_fs.write_bytes(Path::new("/badcmi/corrupt.ocmi"), b"bad")?;
    bad_fs.write_bytes(Path::new("/badcmi/io_fail.ocmi"), b"bad")?;
    bad_fs.inject_io_failure(Path::new("/badcmi/io_fail.ocmi"));
    let mut bad_srv = LspServer::new(vec![PathBuf::from("/badcmi")]);
    let _ = rpc_request(
        &mut bad_srv,
        Some(&bad_fs),
        1,
        "initialize",
        &json!({ "rootUri": "file:///badcmi" }),
    )?;
    for (u, txt) in [
        ("file:///badcmi/peer_t.ml", "let x = (\n"),
        (
            "file:///badcmi/main_t.ml",
            "let s = foo 1 \nlet h = _\nlet p = Peer_t.x\n",
        ),
    ] {
        let _ = rpc_call(
            &mut bad_srv,
            Some(&bad_fs),
            &json!({
                "jsonrpc": "2.0",
                "method": "textDocument/didOpen",
                "params": { "textDocument": { "uri": u, "languageId": "ocaml", "version": 1, "text": txt } }
            }),
        )?;
    }
    let _ = rpc_request(
        &mut bad_srv,
        Some(&bad_fs),
        2,
        "textDocument/documentSymbol",
        &json!({ "textDocument": { "uri": "file:///badcmi/peer_t.ml" } }),
    )?;
    let _ = rpc_request(
        &mut bad_srv,
        Some(&bad_fs),
        3,
        "textDocument/signatureHelp",
        &json!({ "textDocument": { "uri": "file:///badcmi/main_t.ml" }, "position": { "line": 0, "character": 14 } }),
    )?;
    let _ = rpc_request(
        &mut bad_srv,
        Some(&bad_fs),
        4,
        "textDocument/references",
        &json!({ "textDocument": { "uri": "file:///badcmi/main_t.ml" }, "position": { "line": 2, "character": 15 } }),
    )?;
    let _ = rpc_request(
        &mut bad_srv,
        Some(&bad_fs),
        6,
        "textDocument/semanticTokens/full",
        &json!({ "textDocument": { "uri": "file:///badcmi/main_t.ml" } }),
    )?;
    for ln in [1, 2] {
        let _ = rpc_request(
            &mut bad_srv,
            Some(&bad_fs),
            5,
            "textDocument/codeAction",
            &json!({
                "textDocument": { "uri": "file:///badcmi/main_t.ml" },
                "range": { "start": { "line": ln, "character": 8 }, "end": { "line": ln, "character": 9 } }
            }),
        )?;
    }
    Ok(())
}

/// Exercises qualified hover, goto definition/declaration, `typeDefinition`, and `prepareRename`/`rename` edge branches.
///
/// # Arguments
/// * `srv` - Initialized [`LspServer`].
/// * `fs` - Edge workspace [`InMemoryFs`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on any RPC or assertion failure.
fn verify_lsp_hover_goto_typedef_and_rename_edges(
    srv: &mut LspServer,
    fs: &InMemoryFs,
) -> OlangResult<()> {
    let disk_impl_uri = "file:///edgews/only_disk.ml";
    let _ = rpc_call(
        srv,
        Some(fs),
        &json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": {
                "textDocument": {
                    "uri": disk_impl_uri,
                    "languageId": "ocaml",
                    "version": 1,
                    "text": "let multiline_decl x = x\nlet disk_decl_fn x = x + 1\nlet local_only = 9\n"
                }
            }
        }),
    )?;
    for (ln, ch) in [(0, 6), (1, 5), (2, 5)] {
        let _ = rpc_request(
            srv,
            Some(fs),
            9,
            "textDocument/declaration",
            &json!({ "textDocument": { "uri": disk_impl_uri }, "position": { "line": ln, "character": ch } }),
        )?;
    }
    verify_clean_line_directives_and_self_typedef(srv, fs)?;

    let nav_uri = "file:///edgews/nav_edges.ml";
    let nav_src = concat!(
        "module LocalM = struct\n",
        "  type sub_t = Box of int\n",
        "  module Nested = struct let z = 1 end\n",
        "  let doc_fn x = x [@@ocaml.doc \"Inline attr doc\"]\n",
        "  let blank_fn x = x [@@ocaml.doc \"   \"]\n",
        "end\n",
        "type rec_lbl = { my_lbl : LocalM.sub_t }\n",
        "let make_sub v = LocalM.Box v\n",
        "let link_fn x = let _ : LocalM.sub_t = x in x\n",
        "let ((pat_a, _), _) = ((1, true), 2)\n",
        "let disk_decl_fn x = x + Sub.sub_v\n",
        "let ( ++ ) a b = a + b\n",
        "let use_all (r : rec_lbl) (ev : Sub.ext_sub_t) (iv : Sub.Inner.inner_t) (fv : Sub.Found_ext.found_t) = (make_sub 1, r.my_lbl, LocalM.doc_fn, LocalM.blank_fn)\n",
        "type use_t = LocalM.sub_t\n",
        "module Use_n = LocalM.Nested\n",
        "let unres = (UnknownMod.foo, UnknownMod, Disk_broken.target_fn, Disk_broken.missing_fn, Io_fail_mod.x, LocalM.nope, Sub.nope_m, No_mli_art.nm_v)\n",
    );
    let _ = rpc_call(
        srv,
        Some(fs),
        &json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": { "textDocument": { "uri": nav_uri, "languageId": "ocaml", "version": 1, "text": nav_src } }
        }),
    )?;

    for (ln, ch) in [
        (13, 21),
        (14, 23),
        (12, 134),
        (12, 151),
        (10, 29),
        (9, 13),
        (9, 17),
        (15, 25),
        (15, 111),
    ] {
        let _ = rpc_request(
            srv,
            Some(fs),
            10,
            "textDocument/hover",
            &json!({ "textDocument": { "uri": nav_uri }, "position": { "line": ln, "character": ch } }),
        )?;
    }
    verify_lsp_goto_typedef_and_rename_queries(srv, fs, nav_uri)
}

/// Exercises clean `#line` file remapping, out-of-bounds `#line` `SymbolDef` ranges, and self-unit `typeDefinition`.
///
/// # Arguments
/// * `srv` - Initialized [`LspServer`].
/// * `fs` - Edge workspace [`InMemoryFs`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on any RPC failure.
fn verify_clean_line_directives_and_self_typedef(
    srv: &mut LspServer,
    fs: &InMemoryFs,
) -> OlangResult<()> {
    let gen_uri = "file:///edgews/self_mod.ml";
    let gen_src = concat!(
        "# 1 \"/missing_gen/gen.ml\"\n",
        "let gen_val = 42\n",
        "# 999 \"/edgews/self_mod.ml\"\n",
        "type oob_line_t = int\n",
        "# 1 \"/edgews/self_mod.ml\"\n",
        "type wrong_line_t = int\n",
        "# 8 \"/edgews/self_mod.ml\"\n",
        "open Seq\n",
        "module Self_mod = struct type self_t = SBox of int end\n",
        "let use_gen = gen_val\n",
        "let take_self (self_box : Self_mod.self_t) = self_box\n",
        "let check_seq (sn : int node) = sn\n",
    );
    let _ = rpc_call(
        srv,
        Some(fs),
        &json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": { "textDocument": { "uri": gen_uri, "languageId": "ocaml", "version": 1, "text": gen_src } }
        }),
    )?;
    let _ = rpc_request(
        srv,
        Some(fs),
        100,
        "textDocument/hover",
        &json!({ "textDocument": { "uri": gen_uri }, "position": { "line": 0, "character": 0 } }),
    )?;
    let _ = rpc_request(
        srv,
        Some(fs),
        101,
        "textDocument/definition",
        &json!({ "textDocument": { "uri": gen_uri }, "position": { "line": 9, "character": 15 } }),
    )?;
    for (ln, ch) in [(10, 16), (11, 16)] {
        let _ = rpc_request(
            srv,
            Some(fs),
            102,
            "textDocument/typeDefinition",
            &json!({ "textDocument": { "uri": gen_uri }, "position": { "line": ln, "character": ch } }),
        )?;
    }
    Ok(())
}

/// Runs `declaration`, `definition`, `typeDefinition`, `prepareRename`, and `rename` queries on `nav_uri`.
///
/// # Arguments
/// * `srv` - Initialized [`LspServer`].
/// * `fs` - Edge workspace [`InMemoryFs`].
/// * `nav_uri` - Target document URI.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on any RPC failure.
fn verify_lsp_goto_typedef_and_rename_queries(
    srv: &mut LspServer,
    fs: &InMemoryFs,
    nav_uri: &str,
) -> OlangResult<()> {
    for (method, uri, ln, ch) in [
        ("textDocument/declaration", nav_uri, 10, 5),
        ("textDocument/declaration", nav_uri, 11, 6),
        ("textDocument/declaration", nav_uri, 7, 5),
        (
            "textDocument/declaration",
            "file:///edgews/broken_intf.mli",
            0,
            5,
        ),
        ("textDocument/declaration", nav_uri, 10, 29),
        ("textDocument/declaration", nav_uri, 10, 26),
        ("textDocument/declaration", nav_uri, 15, 132),
        ("textDocument/definition", nav_uri, 10, 25),
        ("textDocument/definition", nav_uri, 15, 14),
        ("textDocument/definition", nav_uri, 15, 30),
        ("textDocument/definition", nav_uri, 15, 55),
        ("textDocument/definition", nav_uri, 15, 80),
        ("textDocument/definition", nav_uri, 15, 95),
        ("textDocument/definition", nav_uri, 15, 120),
        ("textDocument/typeDefinition", nav_uri, 12, 118),
        ("textDocument/typeDefinition", nav_uri, 12, 104),
        ("textDocument/typeDefinition", nav_uri, 12, 0),
        ("textDocument/typeDefinition", nav_uri, 12, 27),
        ("textDocument/typeDefinition", nav_uri, 12, 49),
        ("textDocument/typeDefinition", nav_uri, 12, 74),
        ("textDocument/typeDefinition", nav_uri, 8, 12),
        ("textDocument/references", nav_uri, 7, 5),
        ("textDocument/prepareRename", nav_uri, 11, 6),
        ("textDocument/prepareRename", nav_uri, 10, 29),
        ("textDocument/rename", nav_uri, 12, 0),
    ] {
        let _ = rpc_request(
            srv,
            Some(fs),
            11,
            method,
            &json!({
                "textDocument": { "uri": uri },
                "position": { "line": ln, "character": ch },
                "newName": "renamed_ok"
            }),
        )?;
    }
    let _ = rpc_request(
        srv,
        Some(fs),
        12,
        "textDocument/rename",
        &json!({
            "textDocument": { "uri": nav_uri },
            "position": { "line": 7, "character": 5 },
            "newName": "__olang_typed_hole"
        }),
    )?;
    Ok(())
}
