// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Phase 4C `olang-lsp` UTF-16/URI helpers, `LspOverlayFs`, incremental sync, and broken-buffer completion tests.

use super::p4c_doc_gen_ocmt_mld::{clone_of, encode_ocmi, ensure, rpc_call, rpc_request};
use super::p4c_lsp_hover_hints_actions::verify_formatting_noop_close_and_lifecycle;
use olang_error::OlangResult;
use olang_ports::fs::FsPort;
use olang_ports::fs::InMemoryFs;
use olang_sema::SemaConfig;
use olang_sema::check_interface;
use olang_sema::cmi::CompiledInterface;
use olang_sema::cmi::CompiledTypedArtifact;
use olang_sema::cmi::OcmtDocEntry;
use olang_sema::cmi::OcmtSymbolOccurrence;
use olang_tools::lsp::LspOverlayFs;
use olang_tools::lsp::LspPosition;
use olang_tools::lsp::LspServer;
use olang_tools::lsp::byte_offset_to_utf16_position;
use olang_tools::lsp::parse_merlin_config;
use olang_tools::lsp::path_to_uri;
use olang_tools::lsp::switch_impl_intf_uri;
use olang_tools::lsp::uri_to_path;
use olang_tools::lsp::utf16_position_to_byte_offset;
use serde_json::Value;
use serde_json::json;
use std::path::Path;
use std::path::PathBuf;

/// Verifies `parse_merlin_config`, UTF-16 <-> byte conversions, `switch_impl_intf_uri`, and `LspOverlayFs`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on any assertion failure.
#[test]
fn lsp_merlin_utf16_uri_and_overlay_fs_covered() -> OlangResult<()> {
    let merlin_txt = concat!(
        "# comment\n\n",
        "S\n",
        "S .\n",
        "S $MERLIN_ROOT\n",
        "S $MERLIN_ROOT/src\n",
        "S /abs/src\n",
        "S \"rel_src\"\n",
        "B _build/default/lib\n",
        "PKG unix str\n",
        "FLG \"\" -open Util -open Util -w +a-4 -warn-error +8 -warnerror -8 -I _build/inc -rectypes\n",
        "FLG -open\n",
        "FLG -w\n",
        "FLG -warn-error\n",
        "FLG -I\n",
        "EXT oUnit\n",
    );
    let mcfg = parse_merlin_config(Path::new("/ws"), merlin_txt);
    ensure(
        mcfg == clone_of(&mcfg)
            && !format!("{mcfg:?}").is_empty()
            && mcfg.source_dirs.len() == 5
            && mcfg.build_dirs.len() == 2
            && mcfg.open_modules == vec![String::from("Util")]
            && mcfg.packages.len() == 2,
        ".merlin parser directives and flags",
    )?;

    verify_utf16_and_uri_helpers()?;
    verify_lsp_overlay_fs_all_methods()
}

/// Verifies UTF-16 surrogate-pair / CRLF conversions, `switch_impl_intf_uri`, `uri_to_path`, and `path_to_uri`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on any assertion failure.
fn verify_utf16_and_uri_helpers() -> OlangResult<()> {
    // Emoji `🚀` is 4 UTF-8 bytes and 2 UTF-16 code units; CRLF `\r\n` has `\r` ignored in UTF-16 column count.
    let txt = "a🚀b\r\ncd\n";
    let p_after_emoji = byte_offset_to_utf16_position(txt, 5);
    let b_after_emoji = utf16_position_to_byte_offset(
        txt,
        LspPosition {
            line: 0,
            character: 3,
        },
    );
    let p_line2 = byte_offset_to_utf16_position(txt, 8);
    let b_line2 = utf16_position_to_byte_offset(
        txt,
        LspPosition {
            line: 1,
            character: 1,
        },
    );
    let b_oob_line = utf16_position_to_byte_offset(
        txt,
        LspPosition {
            line: 99,
            character: 5,
        },
    );
    let b_oob_col = utf16_position_to_byte_offset(
        txt,
        LspPosition {
            line: 0,
            character: 99,
        },
    );
    ensure(
        p_after_emoji
            == LspPosition {
                line: 0,
                character: 3,
            }
            && b_after_emoji == 5
            && p_line2
                == LspPosition {
                    line: 1,
                    character: 0,
                }
            && b_line2 == 9
            && b_oob_line == txt.len()
            && b_oob_col == 6,
        "UTF-16 surrogate-pair and CRLF conversions",
    )?;

    ensure(
        switch_impl_intf_uri("file:///a.ml") == "file:///a.mli"
            && switch_impl_intf_uri("file:///a.mli") == "file:///a.ml"
            && switch_impl_intf_uri("file:///a.re") == "file:///a.rei"
            && switch_impl_intf_uri("file:///a.rei") == "file:///a.re"
            && switch_impl_intf_uri("file:///a.txt") == "file:///a.txt.mli"
            && uri_to_path("rel/a.ml") == Path::new("rel/a.ml")
            && uri_to_path("file:///123/a.ml") == Path::new("/123/a.ml")
            && uri_to_path("file:///ws/a.ml") == Path::new("/ws/a.ml")
            && uri_to_path("file:///D:/ws/a.ml") == Path::new("D:/ws/a.ml")
            && uri_to_path("file:///c%3A/ws/a.ml") == Path::new("c:/ws/a.ml")
            && uri_to_path("file:///c%3a/ws/a.ml") == Path::new("c:/ws/a.ml")
            && path_to_uri(Path::new("/ws/a.ml")) == "file:///ws/a.ml"
            && path_to_uri(Path::new("rel/a.ml")) == "file:///rel/a.ml",
        "switch_impl_intf_uri, Windows drive-letter uri_to_path, and path_to_uri",
    )
}

/// Exercises all 7 [`FsPort`] methods on [`LspOverlayFs`] across both `Some(&backing)` and `None`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on any assertion failure.
fn verify_lsp_overlay_fs_all_methods() -> OlangResult<()> {
    let backing = InMemoryFs::new();
    backing.write_bytes(Path::new("/dir/back.txt"), b"from_backing")?;
    backing.set_executable(Path::new("/dir/back.txt"))?;
    let over1 = InMemoryFs::new();
    over1.write_bytes(Path::new("/dir/over.txt"), b"from_overlay")?;

    let layered = LspOverlayFs::new(over1, Some(&backing));
    layered.create_dir_all(Path::new("/dir/sub"))?;
    layered.write_bytes(Path::new("/dir/sub/new.txt"), b"written")?;
    layered.set_executable(Path::new("/dir/sub/new.txt"))?;
    ensure(
        layered.exists(Path::new("/dir/over.txt"))
            && layered.exists(Path::new("/dir/back.txt"))
            && !layered.exists(Path::new("/dir/missing.txt"))
            && layered.is_executable(Path::new("/dir/sub/new.txt"))
            && layered.is_executable(Path::new("/dir/back.txt"))
            && !layered.is_executable(Path::new("/dir/missing.txt"))
            && layered.file_stat(Path::new("/dir/over.txt"))?.byte_len == 12
            && layered.file_stat(Path::new("/dir/back.txt"))?.byte_len == 12
            && !format!("{layered:?}").is_empty()
            && layered.read_to_string(Path::new("/dir/over.txt"))? == "from_overlay"
            && layered.read_to_string(Path::new("/dir/back.txt"))? == "from_backing"
            && layered.read_bytes(Path::new("/dir/over.txt"))? == b"from_overlay"
            && layered.read_bytes(Path::new("/dir/back.txt"))? == b"from_backing"
            && layered.list_files_recursive(Path::new("/dir"))?.len() == 3
            && layered
                .list_files_recursive(Path::new("/absent"))?
                .is_empty(),
        "LspOverlayFs with backing Some",
    )?;
    layered.remove_file(Path::new("/dir/sub/new.txt"))?;
    layered.remove_dir_all(Path::new("/dir/sub"))?;

    let fail_back = InMemoryFs::new();
    fail_back.write_bytes(Path::new("/fdir/a.txt"), b"x")?;
    fail_back.inject_io_failure("/fdir");
    let layered_fail = LspOverlayFs::new(InMemoryFs::new(), Some(&fail_back));
    ensure(
        layered_fail
            .list_files_recursive(Path::new("/fdir"))
            .is_err(),
        "LspOverlayFs propagates backing list_files_recursive error",
    )?;

    let standalone = LspOverlayFs::new(InMemoryFs::new(), None);
    standalone.write_bytes(Path::new("/only/a.txt"), b"hi")?;
    ensure(
        standalone.exists(Path::new("/only/a.txt"))
            && !standalone.exists(Path::new("/only/no.txt"))
            && !standalone.is_executable(Path::new("/only/no.txt"))
            && standalone.file_stat(Path::new("/only/no.txt")).is_err()
            && standalone.read_to_string(Path::new("/only/a.txt"))? == "hi"
            && standalone
                .read_to_string(Path::new("/only/no.txt"))
                .is_err()
            && standalone.read_bytes(Path::new("/only/no.txt")).is_err()
            && standalone.list_files_recursive(Path::new("/only"))?.len() == 1,
        "LspOverlayFs without backing",
    )
}

/// Verifies `initialize` auto-discovery, incremental UTF-16 `didChange`, and broken-buffer completions.
///
/// Exercises `OLANG_STDLIB_DIR`, `OLANG_OPAM_WHERE`, `.merlin`, `_build/default`, Dune `__`,
/// and `List.` / `r.` / `obj#` member completions.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on any assertion failure.
#[test]
fn lsp_discovery_incremental_utf16_and_broken_buffer_completion() -> OlangResult<()> {
    let fs = InMemoryFs::new();
    stage_discovery_workspace_artifacts(&fs)?;

    let mut srv = LspServer::new(vec![PathBuf::from("/absent_inc")]);
    srv.set_env_var("OLANG_OPAM_WHERE", "/opam");
    srv.set_env_var("OLANG_STDLIB_DIR", "/custom_std");

    let init_res = rpc_request(
        &mut srv,
        Some(&fs),
        1,
        "initialize",
        &json!({
            "rootUri": "file:///ws",
            "rootPath": "/plain_b",
            "workspaceFolders": [
                { "uri": "file:///a/b/c/d/e/f/g/h/i" },
                { "uri": "" }
            ]
        }),
    )?;
    let caps = init_res.get("capabilities");
    ensure(
        caps.and_then(|c| c.get("textDocumentSync")) == Some(&json!(2))
            && caps.and_then(|c| c.get("declarationProvider")) == Some(&json!(true))
            && caps.and_then(|c| c.get("typeDefinitionProvider")) == Some(&json!(true))
            && caps.and_then(|c| c.get("inlayHintProvider")) == Some(&json!(true))
            && caps
                .and_then(|c| c.get("signatureHelpProvider"))
                .is_some_and(Value::is_object)
            && caps.and_then(|c| c.get("workspaceSymbolProvider")) == Some(&json!(true))
            && caps
                .and_then(|c| c.get("semanticTokensProvider"))
                .is_some_and(Value::is_object)
            && caps
                .and_then(|c| c.get("codeActionProvider"))
                .is_some_and(Value::is_object),
        "initialize advertises textDocumentSync=2 and all Merlin capabilities",
    )?;

    let mut srv_env2 = LspServer::new(Vec::new());
    srv_env2.set_env_var("OLANG_STDLIB_DIR", "/does_not_exist");
    srv_env2.set_env_var("OLANG_OPAM_WHERE", "");
    let _ = rpc_request(&mut srv_env2, Some(&fs), 1, "initialize", &json!({}))?;
    let _ = rpc_request(&mut srv_env2, None, 2, "initialize", &json!({}))?;

    verify_broken_buffer_and_incremental_sync(&mut srv, &fs)
}

/// Stages `.merlin`, opam/stdlib `.ocmi`s, Dune `__` wrapped/unwrapped `.ocmi`s, and `mylib__Util.ocmt`.
///
/// # Arguments
/// * `fs` - Target [`InMemoryFs`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on encoding or [`FsPort`] write failure.
fn stage_discovery_workspace_artifacts(fs: &InMemoryFs) -> OlangResult<()> {
    fs.write_bytes(
        Path::new("/opam/stdlib/opam_mod.ocmi"),
        &encode_ocmi(Path::new("/opam/stdlib/opam_mod.mli"), "val opam_v : int\n")?,
    )?;
    fs.write_bytes(
        Path::new("/custom_std/cstd.ocmi"),
        &encode_ocmi(Path::new("/custom_std/cstd.mli"), "val cstd_v : int\n")?,
    )?;
    fs.write_bytes(
        Path::new("/ws/.merlin"),
        b"S src\nB _build/merlin_b\nFLG -open Auto_open -w +a-4\n",
    )?;
    fs.write_bytes(
        Path::new("/ws/stdlib/local_std.ocmi"),
        &encode_ocmi(Path::new("/ws/stdlib/local_std.mli"), "val lstd : int\n")?,
    )?;
    fs.write_bytes(
        Path::new("/ws/_build/merlin_b/auto_open.ocmi"),
        &encode_ocmi(
            Path::new("/ws/src/auto_open.mli"),
            "val auto_helper : int -> int\n",
        )?,
    )?;
    fs.write_bytes(
        Path::new("/ws/src/auto_open.mli"),
        b"val auto_helper : int -> int\n",
    )?;
    fs.write_bytes(
        Path::new("/ws/src/auto_open.ml"),
        b"let auto_helper x = x + 1\n",
    )?;
    fs.write_bytes(
        Path::new("/ws/_build/default/lib/mylib__Util.ocmi"),
        &encode_ocmi(
            Path::new("/ws/_build/default/lib/mylib__Util.mli"),
            "val ufn : int -> int\n",
        )?,
    )?;
    fs.write_bytes(
        Path::new("/ws/_build/default/lib/mylib__.ocmi"),
        &CompiledInterface {
            module_name: String::from("Mylib__"),
            canonical_signature: String::from("module Util = Mylib__Util\n"),
        }
        .encode_bytes(),
    )?;
    fs.write_bytes(
        Path::new("/ws/_build/default/other/pkg__Sub.ocmi"),
        &encode_ocmi(Path::new("/ws/src/pkg__Sub.mli"), "val sub_fn : int\n")?,
    )?;
    fs.write_bytes(
        Path::new("/ws/_build/default/lib/mylib__Util.ocmt"),
        &build_sample_util_ocmt().encode_bytes(),
    )?;
    fs.write_bytes(Path::new("/ws/src/util.ml"), b"let ufn x = x * 3\n")?;
    fs.write_bytes(Path::new("/ws/src/util.mli"), b"val ufn : int -> int\n")?;
    fs.write_bytes(Path::new("/plain_b/_build/x.txt"), b"plain_build")
}

/// Builds a multi-namespace [`CompiledTypedArtifact`] fixture for `Mylib__Util`.
///
/// # Returns
/// Populated [`CompiledTypedArtifact`].
fn build_sample_util_ocmt() -> CompiledTypedArtifact {
    let mk_occ = |id: u32, ns: &str, name: &str, ln: u32, col: u32, sch: Option<&str>| {
        OcmtSymbolOccurrence {
            symbol_id: id,
            namespace: ns.to_owned(),
            name: name.to_owned(),
            def_file: String::from("/ws/src/util.ml"),
            def_line: ln,
            def_col: col,
            scheme_str: sch.map(str::to_owned),
            ref_sites: Vec::new(),
        }
    };
    CompiledTypedArtifact {
        unit_name: String::from("Mylib__Util"),
        source_path: String::from("/ws/src/util.ml"),
        canonical_signature: String::from("val ufn : int -> int\n"),
        expr_types: Vec::new(),
        pat_types: Vec::new(),
        symbols: vec![
            mk_occ(0, "val", "ufn", 1, 5, Some("int -> int")),
            mk_occ(1, "type", "ut", 2, 6, None),
            mk_occ(2, "module", "Umod", 3, 8, None),
            mk_occ(3, "class", "ucls", 4, 7, None),
            mk_occ(4, "field", "ufld", 5, 3, None),
            mk_occ(5, "ctor", "Uctor", 6, 3, None),
        ],
        scope_snapshots: Vec::new(),
        docstrings: vec![OcmtDocEntry {
            start_byte: 0,
            end_byte: 10,
            item_name: Some(String::from("ufn")),
            body: String::from("Util function from ocmt."),
        }],
    }
}

/// Exercises incremental UTF-16 `didChange` around emoji and broken-buffer `List.` / `r.` / `obj#` recovery.
///
/// # Arguments
/// * `srv` - Initialized [`LspServer`].
/// * `fs` - Workspace [`InMemoryFs`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on any assertion failure.
fn verify_broken_buffer_and_incremental_sync(
    srv: &mut LspServer,
    fs: &InMemoryFs,
) -> OlangResult<()> {
    let _ = rpc_call(
        srv,
        Some(fs),
        &json!({ "jsonrpc": "2.0", "method": "textDocument/didOpen", "params": {} }),
    )?;
    let _ = rpc_call(
        srv,
        Some(fs),
        &json!({ "jsonrpc": "2.0", "method": "textDocument/didOpen", "params": { "textDocument": { "uri": "" } } }),
    )?;

    let uri = "file:///ws/src/main.ml";
    // Line 0 contains non-BMP emoji `🚀` (2 UTF-16 code units), line 1 has type error, line 2 is incomplete!
    let initial = "let tag = \"🚀\" in tag\nlet bad_ty : int = \"wrong\"\nlet res = List\n";
    let open_out = rpc_call(
        srv,
        Some(fs),
        &json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": { "textDocument": { "uri": uri, "languageId": "ocaml", "version": 1, "text": initial } }
        }),
    )?;
    ensure(!open_out.is_empty(), "didOpen emits diagnostics")?;

    // Incremental UTF-16 edit appending `.` after `List` on line 2 (UTF-16 character 14) + no-text change ignored:
    let change_out = rpc_call(
        srv,
        Some(fs),
        &json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didChange",
            "params": {
                "textDocument": { "uri": uri, "version": 2 },
                "contentChanges": [
                    { "ignored": true },
                    {
                        "range": {
                            "start": { "line": 2, "character": 14 },
                            "end": { "line": 2, "character": 14 }
                        },
                        "text": "."
                    }
                ]
            }
        }),
    )?;
    let diags_opt = change_out
        .first()
        .and_then(|v| v.get("params"))
        .and_then(|p| p.get("diagnostics"))
        .and_then(Value::as_array);
    ensure(
        diags_opt.is_some_and(|a| a.len() >= 2),
        "broken buffer emits multiple diagnostics across broken top-level items",
    )?;

    let comp = rpc_request(
        srv,
        Some(fs),
        10,
        "textDocument/completion",
        &json!({
            "textDocument": { "uri": uri },
            "position": { "line": 2, "character": 15 }
        }),
    )?;
    let empty_vals: &[Value] = &[];
    let labels: Vec<&str> = comp
        .as_array()
        .map_or(empty_vals, Vec::as_slice)
        .iter()
        .filter_map(|v| v.get("label").and_then(Value::as_str))
        .collect();
    ensure(
        labels.contains(&"map") && labels.contains(&"fold_left") && labels.contains(&"t"),
        "List. completion succeeds inside broken buffer with multiple errors",
    )?;
    verify_all_completion_and_recovery_branches(srv, fs)
}

/// Covers record `r.` / `r.inner.`, object `obj#`, nested `M.Sub.`, functor `F.`, and delimiter-balancing recovery.
///
/// # Arguments
/// * `srv` - Active [`LspServer`].
/// * `fs` - Workspace [`InMemoryFs`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on any assertion failure.
fn verify_all_completion_and_recovery_branches(
    srv: &mut LspServer,
    fs: &InMemoryFs,
) -> OlangResult<()> {
    let base = concat!(
        "(* comment (* nested *) \"s\\\"x\" *)\n;;\n",
        "type leaf = { lx : int }\n",
        "type box_r = { inner : leaf; count : int }\n",
        "module type S = sig val sv : int end\n",
        "module F (X : S) = struct let fv = X.sv end\n",
        "module M = struct\n",
        "  module type MT = S\n",
        "  module Sub = struct type st = A | B type sr = { sf : int } module Deep = struct end let sval = 1 end\n",
        "end\n",
        "let br = { inner = { lx = 1 }; count = 2 }\n",
        "let ob = object method hello = 1 method private hidden = 2 end\n",
        "let num = 9\n",
        "let fn_scope p_arg = let module Lm = List in p_arg + Auto_open.auto_helper 1 + Sub.sub_fn\n",
    );
    let uri = "file:///ws/src/comp_cases.ml";
    let _ = rpc_call(
        srv,
        Some(fs),
        &json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": { "textDocument": { "uri": uri, "languageId": "ocaml", "version": 1, "text": base } }
        }),
    )?;
    run_tail_completion_cases(srv, fs, uri, base)?;
    let scope_res = rpc_request(
        srv,
        Some(fs),
        21,
        "textDocument/completion",
        &json!({ "textDocument": { "uri": uri }, "position": { "line": 13, "character": 47 } }),
    )?;
    ensure(
        scope_res
            .as_array()
            .is_some_and(|arr| arr.iter().any(|i| i.get("label") == Some(&json!("p_arg")))),
        "unqualified scope snapshot completion",
    )
}

/// Runs trailing-member and broken-delimiter completion probe cases against `uri`.
///
/// # Arguments
/// * `srv` - Active [`LspServer`].
/// * `fs` - Workspace [`InMemoryFs`].
/// * `uri` - Target document URI.
/// * `base` - Prefix OCaml declarations.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on any assertion failure.
fn run_tail_completion_cases(
    srv: &mut LspServer,
    fs: &InMemoryFs,
    uri: &str,
    base: &str,
) -> OlangResult<()> {
    for (tail, expected_opt) in [
        ("let _ = M.Sub.", Some("sval")),
        ("let _ = M.", Some("MT")),
        ("let _ = br.", Some("inner")),
        ("let _ = br.inner.", Some("lx")),
        ("let _ = num.nope.", Some("lx")),
        ("let _ = ob#", Some("hello")),
        ("let _ = num#", None),
        ("let _ = F.", None),
        ("let _ = F.Sub.", None),
        (
            "let a = (1 + [2] + [|3|] + { lx = 4 } + begin 5 + (let module K = struct let z = 1 in 0",
            None,
        ),
        (
            "let b = (1) + [2] + [|3|] + { lx = 4 } + begin 5 end + \"str\\\"(\"",
            None,
        ),
        ("let c = match true with", None),
        ("let d = match true with |", None),
        ("let e = if true then 1 else", None),
        ("let g = let z = 1 in", None),
        ("let 123", None),
    ] {
        let full = format!("{base}{tail}");
        let _ = rpc_call(
            srv,
            Some(fs),
            &json!({
                "jsonrpc": "2.0",
                "method": "textDocument/didChange",
                "params": {
                    "textDocument": { "uri": uri, "version": 2 },
                    "contentChanges": [{ "text": full }]
                }
            }),
        )?;
        let res = rpc_request(
            srv,
            Some(fs),
            20,
            "textDocument/completion",
            &json!({
                "textDocument": { "uri": uri },
                "position": { "line": 14, "character": tail.len() }
            }),
        )?;
        if let Some(exp) = expected_opt {
            let has = res
                .as_array()
                .is_some_and(|arr| arr.iter().any(|i| i.get("label") == Some(&json!(exp))));
            ensure(has, &format!("expected completion '{exp}' for '{tail}'"))?;
        }
    }
    Ok(())
}

/// Exercises `analyzed.typed == None` (via `.merlin` `-open MissingMerlinMod`) and unknown URIs across all handlers.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on any assertion failure.
pub(super) fn verify_unrecoverable_merlin_and_unknown_uris() -> OlangResult<()> {
    let fs = InMemoryFs::new();
    fs.write_bytes(
        Path::new("/badws/.merlin"),
        b"FLG -open Missing_merlin_mod\n",
    )?;
    let mut srv = LspServer::new(Vec::new());
    let _ = rpc_request(
        &mut srv,
        Some(&fs),
        1,
        "initialize",
        &json!({ "rootUri": "file:///badws" }),
    )?;
    let bad_uri = "file:///badws/unrec.ml";
    let _ = rpc_call(
        &mut srv,
        Some(&fs),
        &json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": { "textDocument": { "uri": bad_uri, "languageId": "ocaml", "version": 1, "text": "let   x = 1 + 2\n" } }
        }),
    )?;

    for u in [bad_uri, "file:///badws/not_open.ml"] {
        let pos_p =
            json!({ "textDocument": { "uri": u }, "position": { "line": 0, "character": 4 } });
        let rng_p = json!({
            "textDocument": { "uri": u },
            "range": { "start": { "line": 0, "character": 0 }, "end": { "line": 0, "character": 5 } },
            "newName": "y"
        });
        for m in [
            "textDocument/hover",
            "textDocument/definition",
            "textDocument/declaration",
            "textDocument/typeDefinition",
            "textDocument/references",
            "textDocument/prepareRename",
            "textDocument/completion",
            "textDocument/signatureHelp",
        ] {
            let _ = rpc_request(&mut srv, Some(&fs), 2, m, &pos_p)?;
        }
        for m in [
            "textDocument/rename",
            "textDocument/inlayHint",
            "textDocument/documentSymbol",
            "textDocument/semanticTokens/full",
            "textDocument/codeAction",
            "textDocument/formatting",
        ] {
            let _ = rpc_request(&mut srv, Some(&fs), 3, m, &rng_p)?;
        }
    }
    let _ = rpc_request(
        &mut srv,
        Some(&fs),
        4,
        "textDocument/codeAction",
        &json!({ "textDocument": { "uri": bad_uri } }),
    )?;
    let _ = rpc_request(
        &mut srv,
        None,
        5,
        "workspace/symbol",
        &json!({ "query": "x" }),
    )?;
    verify_formatting_noop_close_and_lifecycle()
}

/// Populates an [`InMemoryFs`] with Dune aliases, `.ocmt` metadata, broken disk sources, and fault-injected `.merlin`.
///
/// # Returns
/// Configured [`InMemoryFs`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on compilation or virtual FS failure.
pub(super) fn setup_edge_workspace_fs() -> OlangResult<InMemoryFs> {
    let fs = InMemoryFs::new();
    fs.write_bytes(Path::new("/edgews/.merlin"), b"S src\n")?;
    fs.inject_io_failure(Path::new("/edgews/.merlin"));
    fs.write_bytes(Path::new("/edgews/subd/.merlin"), b"FLG -open Sub\n")?;

    let sub_typed = check_interface(
        Path::new("wraplib__Sub.mli"),
        concat!(
            "val sub_v : int\n",
            "type ext_sub_t = ExtBox of int\n",
            "type ext_rec = { erf : int }\n",
            "val ext_r : ext_rec\n",
            "val ext_add : int -> int -> int\n",
            "module Inner : sig type inner_t = IBox of int end\n",
            "module Found_ext : sig type found_t = FBox of int end\n",
        ),
        &SemaConfig::default(),
        None,
    )?;
    let (_, sub_cmi_bytes) = CompiledInterface::encode_v2_from_typed(&sub_typed)?;
    fs.write_bytes(
        Path::new("/edgews/_build/default/wraplib__Sub.ocmi"),
        &sub_cmi_bytes,
    )?;
    fs.write_bytes(
        Path::new("/edgews/_build/default/__empty.ocmi"),
        &sub_cmi_bytes,
    )?;
    fs.write_bytes(Path::new("/edgews/_build/default/__.ocmi"), &sub_cmi_bytes)?;
    fs.write_bytes(
        Path::new("/edgews/_build/default/trail__.ocmt"),
        b"bad_ocmt",
    )?;
    fs.write_bytes(
        Path::new("/plainws/_build/nested/plain_m.ocmi"),
        &sub_cmi_bytes,
    )?;
    populate_edge_ocmt_and_disk_files(&fs)?;
    Ok(fs)
}

/// Writes `.ocmt` v2 artifacts and disk `.ml`/`.mli` fixtures onto `fs`.
///
/// # Arguments
/// * `fs` - Target [`InMemoryFs`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on virtual FS write failure.
fn populate_edge_ocmt_and_disk_files(fs: &InMemoryFs) -> OlangResult<()> {
    let cmt_art = CompiledTypedArtifact {
        unit_name: String::from("Wraplib__Sub"),
        source_path: String::from("/edgews/wraplib__Sub.ml"),
        canonical_signature: String::from("val sub_v : int\n"),
        expr_types: Vec::new(),
        pat_types: Vec::new(),
        scope_snapshots: Vec::new(),
        docstrings: vec![
            OcmtDocEntry {
                start_byte: 0,
                end_byte: 5,
                item_name: Some(String::from("other")),
                body: String::from("Other doc"),
            },
            OcmtDocEntry {
                start_byte: 6,
                end_byte: 10,
                item_name: Some(String::from("sub_v")),
                body: String::from("   "),
            },
        ],
        symbols: vec![OcmtSymbolOccurrence {
            symbol_id: 0,
            namespace: String::from("val"),
            name: String::from("sub_v"),
            def_file: String::from("/edgews/wraplib__Sub.ml"),
            def_line: 1,
            def_col: 5,
            scheme_str: Some(String::from("int")),
            ref_sites: Vec::new(),
        }],
    };
    fs.write_bytes(
        Path::new("/edgews/_build/default/wraplib__Sub.ocmt"),
        &cmt_art.encode_bytes(),
    )?;
    fs.write_bytes(
        Path::new("/edgews/wraplib__Sub.mli"),
        b"val only_in_mli : int\ntype found_t = FBox of int\n",
    )?;
    let no_mli_art = CompiledTypedArtifact {
        unit_name: String::from("No_mli_art"),
        source_path: String::from("/edgews/no_mli_art.ml"),
        canonical_signature: String::from("val nm_v : int\n"),
        expr_types: Vec::new(),
        pat_types: Vec::new(),
        scope_snapshots: Vec::new(),
        docstrings: Vec::new(),
        symbols: vec![OcmtSymbolOccurrence {
            symbol_id: 0,
            namespace: String::from("val"),
            name: String::from("nm_v"),
            def_file: String::from("/edgews/no_mli_art.ml"),
            def_line: 1,
            def_col: 5,
            scheme_str: Some(String::from("int")),
            ref_sites: Vec::new(),
        }],
    };
    fs.write_bytes(
        Path::new("/edgews/_build/default/no_mli_art.ocmt"),
        &no_mli_art.encode_bytes(),
    )?;
    fs.write_bytes(
        Path::new("/edgews/found_ext.ml"),
        b"type found_t = FBox of int\n",
    )?;
    fs.write_bytes(
        Path::new("/edgews/disk_broken.ml"),
        b"let prefix_target_fn = 0\nlet target_fn_suffix = 0\nlet target_fn x = x\nlet broken = (\n",
    )?;
    fs.write_bytes(
        Path::new("/edgews/only_disk.mli"),
        b"val\n  multiline_decl : int -> int\nval disk_decl_fn : int -> int\n",
    )?;
    fs.write_bytes(Path::new("/edgews/io_fail_mod.ml"), b"let x = 1\n")?;
    fs.inject_io_failure(Path::new("/edgews/io_fail_mod.ml"));
    Ok(())
}

/// Exercises `completion`, `signatureHelp`, and `inlayHint` edge branches.
///
/// # Arguments
/// * `srv` - Initialized [`LspServer`].
/// * `fs` - Edge workspace [`InMemoryFs`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on any RPC or assertion failure.
pub(super) fn verify_lsp_completion_sighelp_and_inlay_edges(
    srv: &mut LspServer,
    fs: &InMemoryFs,
) -> OlangResult<()> {
    let comp_uri = "file:///edgews/comp_edges.ml";
    let comp_src = concat!(
        "(* header comment *)\n",
        "type rec_t = { rf : int }\n",
        "type var_t = V1 of int\n",
        "include Wraplib__Sub\n",
        "let box_v = V1 1\n",
        "let int_v = 42\n",
        "let p1 = ext_r.\n",
        "let p2 = box_v.\n",
        "let p3 = int_v.\n",
        "let p4 = unknown_obj#\n",
        "let p5 = #\n",
        "let p6 = .\n",
    );
    let _ = rpc_call(
        srv,
        Some(fs),
        &json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": { "textDocument": { "uri": comp_uri, "languageId": "ocaml", "version": 1, "text": comp_src } }
        }),
    )?;
    for (ln, ch) in [
        (0, 0),
        (6, 15),
        (7, 15),
        (8, 15),
        (9, 21),
        (10, 10),
        (11, 10),
    ] {
        let _ = rpc_request(
            srv,
            Some(fs),
            20,
            "textDocument/completion",
            &json!({ "textDocument": { "uri": comp_uri }, "position": { "line": ln, "character": ch } }),
        )?;
    }
    verify_signature_help_edge_cases(srv, fs)?;
    verify_inlay_hint_edge_cases(srv, fs)
}

/// Exercises `signatureHelp` edge cases including trailing comments, optional labels, and nested parens.
///
/// # Arguments
/// * `srv` - Initialized [`LspServer`].
/// * `fs` - Edge workspace [`InMemoryFs`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on any RPC failure.
fn verify_signature_help_edge_cases(srv: &mut LspServer, fs: &InMemoryFs) -> OlangResult<()> {
    let sig_uri = "file:///edgews/sig_edges.ml";
    let sig_src = concat!(
        "module Doc_inc = struct let inc_doc_fn a b = a + b [@@ocaml.doc \"From sig_body\"] end\n",
        "include Doc_inc\n",
        "let plain_fn a b = a - b\n",
        "let opt_fn ?(hi = 1) x = hi + x\n",
        "let non_fn = 7\n",
        "let s1 = (1 = 1) && plain_fn   1 > 0\n",
        "let s2 = 1 - plain_fn 1 \n",
        "let s3 = non_fn 1 \n",
        "let s4 = fun x -> plain_fn 1 \n",
        "let s5 = 1 == 2 && plain_fn 1 \n",
        "let s6 = Doc_inc.inc_doc_fn (\n",
        "let s7 = opt_fn ?hi\n",
        "let s8 = opt_fn ~nope:1\n",
        "let s9 = (\n",
        "let s10 = let local_fn a b = a + b in local_fn 1 \n",
        "let s11 = plain_fn\n",
        "let s12 = plain_fn (plain_fn 1 \n",
    );
    let _ = rpc_call(
        srv,
        Some(fs),
        &json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": { "textDocument": { "uri": sig_uri, "languageId": "ocaml", "version": 1, "text": sig_src } }
        }),
    )?;
    for (ln, ch) in [
        (5, 32),
        (6, 24),
        (7, 18),
        (8, 29),
        (9, 30),
        (10, 29),
        (11, 19),
        (12, 23),
        (13, 10),
        (14, 49),
        (15, 18),
        (16, 31),
    ] {
        let _ = rpc_request(
            srv,
            Some(fs),
            21,
            "textDocument/signatureHelp",
            &json!({ "textDocument": { "uri": sig_uri }, "position": { "line": ln, "character": ch } }),
        )?;
    }

    let after_sig_uri = "file:///edgews/after_sig.ml";
    let after_sig_src = concat!(
        "module Doc_inc = struct let inc_doc_fn a b = a + b [@@ocaml.doc \"From sig_body\"] end\n",
        "include Doc_inc\n",
        "(*\n",
        "let ghost = inc_doc_fn 1 \n",
        "*)\n",
    );
    let _ = rpc_call(
        srv,
        Some(fs),
        &json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": { "textDocument": { "uri": after_sig_uri, "languageId": "ocaml", "version": 1, "text": after_sig_src } }
        }),
    )?;
    let _ = rpc_request(
        srv,
        Some(fs),
        23,
        "textDocument/signatureHelp",
        &json!({ "textDocument": { "uri": after_sig_uri }, "position": { "line": 3, "character": 25 } }),
    )?;
    verify_inlay_hint_edge_cases(srv, fs)
}

/// Exercises `inlayHint` on `Eval`, annotated bindings, `(type a)`, `else`-less `if`, and GADT refutation `.` arms.
///
/// # Arguments
/// * `srv` - Initialized [`LspServer`].
/// * `fs` - Edge workspace [`InMemoryFs`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on any RPC failure.
fn verify_inlay_hint_edge_cases(srv: &mut LspServer, fs: &InMemoryFs) -> OlangResult<()> {
    let ih_uri = "file:///edgews/ih_edges.ml";
    let ih_src = concat!(
        "type _ gadt = GInt : int gadt\n",
        "let (ann_v : int) = 1\n",
        "let ann_fn (x : int) : int = x\n",
        "let nt_only (type a) = ()\n",
        "let fn_nt = fun (type a) x -> if true then ()\n",
        "let refut_m (x : bool gadt) : int = match x with _ -> .\n",
        "let refut_f : bool gadt -> int = function _ -> .\n",
        ";; let eval_local = 123 in eval_local\n",
    );
    let _ = rpc_call(
        srv,
        Some(fs),
        &json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": { "textDocument": { "uri": ih_uri, "languageId": "ocaml", "version": 1, "text": ih_src } }
        }),
    )?;
    let _ = rpc_request(
        srv,
        Some(fs),
        22,
        "textDocument/inlayHint",
        &json!({
            "textDocument": { "uri": ih_uri },
            "range": { "start": { "line": 7, "character": 0 }, "end": { "line": 7, "character": 40 } }
        }),
    )?;
    let _ = rpc_call(
        srv,
        Some(fs),
        &json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didClose",
            "params": { "textDocument": { "uri": ih_uri } }
        }),
    )?;
    Ok(())
}
