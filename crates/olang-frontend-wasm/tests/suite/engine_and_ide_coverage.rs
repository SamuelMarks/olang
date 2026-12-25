// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Engine syntactic/semantic phases, virtual workspaces, and IDE completion/hover error-recovery tests.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Mutex;

use olang_error::OlangResult;
use olang_frontend_wasm::{
    StdlibMode, WasmDiagnosticSeverity, WasmFrontendPhase, WasmResponseStatus,
    embedded_stdlib::{EmbeddedStdlibUnit, stage_units_ocmis_for_sources},
    engine::{FrontendSourceKind, classify_virtual_source_path, normalize_virtual_rel_path},
    execute_frontend_json_bytes, execute_frontend_request, execute_frontend_request_with_fs,
};
use olang_ports::fs::InMemoryFs;

use crate::{clone_val, from_bool_check, make_req};

/// Covers all 9 compiler phases, OCaml 5.5.2 stdlib + algebraic effects, and syntactic errors in [`engine`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on any assertion failure.
#[test]
fn engine_all_six_phases_and_ocaml55_stdlib_effects_covered() -> OlangResult<()> {
    let k_ml = FrontendSourceKind::Implementation;
    let k_mli = FrontendSourceKind::Interface;
    let k_cp = k_ml;
    from_bool_check(
        k_cp == clone_val(&k_ml)
            && k_ml != k_mli
            && !format!("{k_ml:?}{k_mli:?}").is_empty()
            && normalize_virtual_rel_path("./sub\\a.ml") == "sub/a.ml"
            && normalize_virtual_rel_path("/workspace/b.mli") == "b.mli"
            && classify_virtual_source_path("bad.txt").is_err(),
        "FrontendSourceKind and path normalization",
    )?;

    let bad_file_resp = execute_frontend_request(&make_req(
        WasmFrontendPhase::TypeAndEffectCheck,
        "bad.txt",
        "let x = 1",
    ));
    from_bool_check(
        bad_file_resp.status == WasmResponseStatus::Error,
        "bad filename rejected",
    )?;

    let p_ok = execute_frontend_request(&make_req(
        WasmFrontendPhase::Preprocess,
        "p.ml",
        "# 10 \"orig.ml\"\nlet x = 1\n",
    ));
    let p_err = execute_frontend_request(&make_req(
        WasmFrontendPhase::Preprocess,
        "p.ml",
        "# 0 \"bad.ml\"",
    ));
    let t_ok = execute_frontend_request(&make_req(
        WasmFrontendPhase::DumpTokens,
        "t.ml",
        "let x = 42\n",
    ));
    let t_err = execute_frontend_request(&make_req(
        WasmFrontendPhase::DumpTokens,
        "t.ml",
        "(* unclosed",
    ));
    let f_ml = execute_frontend_request(&make_req(
        WasmFrontendPhase::FormatUnparse,
        "f.ml",
        "let   add x y = x+y\n",
    ));
    let f_mli = execute_frontend_request(&make_req(
        WasmFrontendPhase::FormatUnparse,
        "f.mli",
        "val   add : int->int->int\n",
    ));
    let f_err = execute_frontend_request(&make_req(
        WasmFrontendPhase::FormatUnparse,
        "f.ml",
        "let = 1",
    ));
    let fmt_src_ml = execute_frontend_request(&make_req(
        WasmFrontendPhase::FormatSource,
        "fmt.ml",
        "(* keep comment *)\nlet   add x y = x+y\n",
    ));
    let fmt_src_mli = execute_frontend_request(&make_req(
        WasmFrontendPhase::FormatSource,
        "fmt.mli",
        "(** doc *)\nval   add : int->int->int\n",
    ));
    let fmt_src_err = execute_frontend_request(&make_req(
        WasmFrontendPhase::FormatSource,
        "fmt.ml",
        "let = 1",
    ));
    from_bool_check(
        p_ok.status == WasmResponseStatus::Ok
            && p_ok.output.contains("let x = 1")
            && p_err.status == WasmResponseStatus::Error
            && t_ok.output.contains("INT(42)")
            && t_err.status == WasmResponseStatus::Error
            && f_ml.output.contains("let add")
            && f_mli.output.contains("val add : int -> int -> int")
            && f_err.status == WasmResponseStatus::Error
            && fmt_src_ml.status == WasmResponseStatus::Ok
            && fmt_src_ml.output.contains("(* keep comment *)")
            && fmt_src_mli.status == WasmResponseStatus::Ok
            && fmt_src_mli.output.contains("(** doc *)")
            && fmt_src_err.status == WasmResponseStatus::Error,
        "syntactic phases ok and error",
    )?;

    check_engine_semantic_stdlib_and_effects()?;
    check_engine_ide_completion_and_hover_recovery()
}

/// Exercises `TypeAndEffectCheck`, `DumpSymbols`, and `EmitCmi` with 80-unit stdlib modules and OCaml 5.5 effects.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on any assertion failure.
fn check_engine_semantic_stdlib_and_effects() -> OlangResult<()> {
    let ocaml55_src = r#"
type _ Effect.t += Ask : int Effect.t

let run_with_const (k_val : int) =
  Effect.Deep.try_with
    (fun () ->
      let xs = List.map (fun v -> v + Effect.perform Ask) [1; 2; 3] in
      let da = Dynarray.create () in
      List.iter (Dynarray.add_last da) xs;
      let tbl = Hashtbl.create 4 in
      Hashtbl.replace tbl "len" (Dynarray.length da);
      let p = Pair.make (Printf.sprintf "n=%d" k_val) (Atomic.make 9) in
      (Pair.fst p, Atomic.get (Pair.snd p), Hashtbl.find_opt tbl "len"))
    ()
    { Effect.Deep.effc = (fun (type a) (eff : a Effect.t) ->
        match eff with
        | Ask -> Some (fun (k : (a, _) Effect.Deep.continuation) -> Effect.Deep.continue k k_val)
        | _ -> None) }
"#;
    let check_resp = execute_frontend_request(&make_req(
        WasmFrontendPhase::TypeAndEffectCheck,
        "effects_demo.ml",
        ocaml55_src,
    ));
    from_bool_check(
        check_resp.status == WasmResponseStatus::Ok
            && check_resp.unit_name == "Effects_demo"
            && check_resp
                .inferred_signature
                .as_deref()
                .is_some_and(|s| s.contains("val run_with_const : int ->")),
        "OCaml 5.5.2 algebraic effects + List + Dynarray + Hashtbl + Pair + Printf + Atomic",
    )?;

    let plain_resp = execute_frontend_request(&make_req(
        WasmFrontendPhase::TypeAndEffectCheck,
        "plain.ml",
        "let x = 1 + 2\n",
    ));
    let mut core_only_req = make_req(
        WasmFrontendPhase::TypeAndEffectCheck,
        "nostd.ml",
        "let d = Dynarray.create ()\n",
    );
    core_only_req.stdlib_mode = StdlibMode::CorePreludeOnly;
    let core_only_resp = execute_frontend_request(&core_only_req);
    from_bool_check(
        plain_resp.status == WasmResponseStatus::Ok
            && core_only_resp.status == WasmResponseStatus::Error,
        "zero-stdlib fast path and CorePreludeOnly rejection",
    )?;

    let warn_sym = execute_frontend_request(&make_req(
        WasmFrontendPhase::DumpSymbols,
        "warn.ml",
        "let partial = function true -> 1\n",
    ));
    let mli_cmi = execute_frontend_request(&make_req(
        WasmFrontendPhase::EmitCmi,
        "sig_only.mli",
        "type t = int\nval id : t -> t\n",
    ));
    from_bool_check(
        warn_sym.status == WasmResponseStatus::Ok
            && warn_sym.output.contains("partial")
            && warn_sym
                .diagnostics
                .iter()
                .any(|d| d.severity == WasmDiagnosticSeverity::Warning)
            && mli_cmi.status == WasmResponseStatus::Ok
            && mli_cmi.cmi_artifact.is_some(),
        "DumpSymbols with warning and .mli EmitCmi",
    )
}

/// Covers multi-file `virtual_files`, `precompiled_cmis`, peer errors, I/O faults, and JSON byte entrypoints.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on any assertion failure.
#[test]
fn engine_virtual_workspace_precompiled_cmis_and_faults_covered() -> OlangResult<()> {
    let ext_cmi_resp = execute_frontend_request(&make_req(
        WasmFrontendPhase::EmitCmi,
        "ext_mod.mli",
        "val triple : int -> int\n",
    ));
    let Some(ext_art) = ext_cmi_resp.cmi_artifact else {
        return from_bool_check(false, "missing ext_mod cmi_artifact");
    };

    let mut ws_req = make_req(
        WasmFrontendPhase::EmitCmi,
        "app.ml",
        "let run v = A_consumer.wrap (Util.inc (Pair_mod.base + Ext_mod.triple v))\n",
    );
    ws_req
        .precompiled_cmis
        .insert(ext_art.ocmi_filename, ext_art.ocmi_bytes);
    ws_req.virtual_files.insert(
        String::from("app.ml"),
        String::from("ignored duplicate primary"),
    );
    ws_req.virtual_files.insert(
        String::from("app.mli"),
        String::from("val run : int -> Z_types.box\n"),
    );
    ws_req.virtual_files.insert(
        String::from("a_consumer.mli"),
        String::from("val wrap : int -> Z_types.box\n"),
    );
    ws_req.virtual_files.insert(
        String::from("z_types.mli"),
        String::from("type box = int\n"),
    );
    ws_req.virtual_files.insert(
        String::from("util.ml"),
        String::from("let inc x = x + 1\nlet warn_fn = function true -> 1\n"),
    );
    ws_req.virtual_files.insert(
        String::from("pair_mod.mli"),
        String::from("val base : int\n"),
    );
    ws_req.virtual_files.insert(
        String::from("pair_mod.ml"),
        String::from("let base = 10\nlet w = function false -> 0\n"),
    );
    let ws_resp = execute_frontend_request(&ws_req);
    from_bool_check(
        ws_resp.status == WasmResponseStatus::Ok
            && ws_resp.workspace_cmis.contains_key("a_consumer.ocmi")
            && ws_resp.workspace_cmis.contains_key("z_types.ocmi")
            && ws_resp.workspace_cmis.contains_key("util.ocmi")
            && ws_resp.workspace_cmis.contains_key("pair_mod.ocmi")
            && ws_resp.diagnostics.len() >= 2,
        "multi-file virtual workspace DAG + sibling .mli + precompiled .ocmi",
    )?;

    check_engine_workspace_error_and_fault_branches()
}

/// Exercises peer semantic errors, bad virtual filenames, `InMemoryFs` write faults, and `execute_frontend_json_bytes`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on any assertion failure.
fn check_engine_workspace_error_and_fault_branches() -> OlangResult<()> {
    let mut bad_peers = make_req(WasmFrontendPhase::TypeAndEffectCheck, "m.ml", "let x = 1\n");
    bad_peers.virtual_files.insert(
        String::from("b1.mli"),
        String::from("val x : Missing_one.t\n"),
    );
    bad_peers.virtual_files.insert(
        String::from("b2.mli"),
        String::from("val y : Missing_two.t\n"),
    );
    from_bool_check(
        execute_frontend_request(&bad_peers).status == WasmResponseStatus::Error,
        "two failing cmi peers",
    )?;

    let mut bad_impl_peer = make_req(WasmFrontendPhase::TypeAndEffectCheck, "m.ml", "let x = 1\n");
    bad_impl_peer
        .virtual_files
        .insert(String::from("p.mli"), String::from("val k : int\n"));
    bad_impl_peer
        .virtual_files
        .insert(String::from("p.ml"), String::from("let k = \"wrong\"\n"));
    from_bool_check(
        execute_frontend_request(&bad_impl_peer).status == WasmResponseStatus::Error,
        "failing impl peer against sibling .mli",
    )?;

    let mut bad_vname = make_req(WasmFrontendPhase::TypeAndEffectCheck, "m.ml", "let x = 1\n");
    bad_vname
        .virtual_files
        .insert(String::from("notes.txt"), String::from("hi"));
    from_bool_check(
        execute_frontend_request(&bad_vname).status == WasmResponseStatus::Error,
        "invalid virtual_files extension",
    )?;

    for fault_path in [
        "/stdlib/list.ocmi",
        "/workspace_cmis/pre.ocmi",
        "/workspace/m.ml",
        "/workspace/peer.mli",
        "/workspace/peer.ocmi",
    ] {
        let mut req = make_req(
            WasmFrontendPhase::TypeAndEffectCheck,
            "m.ml",
            "let xs = List.map ((+) 1) [1]\n",
        );
        if fault_path == "/workspace_cmis/pre.ocmi" {
            req.precompiled_cmis
                .insert(String::from("pre.ocmi"), vec![1, 2, 3]);
        }
        req.virtual_files
            .insert(String::from("peer.mli"), String::from("val z : int\n"));
        let mem = InMemoryFs::new();
        mem.inject_io_failure(fault_path);
        from_bool_check(
            execute_frontend_request_with_fs(&req, &mem).status == WasmResponseStatus::Error,
            "injected virtual workspace I/O fault handled cleanly",
        )?;
    }

    let ok_json = execute_frontend_json_bytes(br#"{"source":"let a = 1 + 2"}"#);
    let bad_json = execute_frontend_json_bytes(b"{not valid json");
    let bad_utf8 = execute_frontend_json_bytes(&[0xFF, 0xFE, 0xFD]);
    from_bool_check(
        ok_json.contains(r#""status":"ok""#)
            && bad_json.contains(r#""status":"error""#)
            && bad_utf8.contains(r#""status":"error""#),
        "execute_frontend_json_bytes ok, malformed json, and invalid utf8",
    )
}

/// Exercises error-recovering `CompleteAt` across `List.`, nested modules/functors, records, objects, and broken buffers.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on any assertion failure.
fn check_engine_ide_completion_and_hover_recovery() -> OlangResult<()> {
    let broken_list = "(* header (* nested *) \"a\\\"b\" *)\r\n;;\r\nlet ok_x = 10\r\nlet partial_w = function true -> 1\r\nlet y = List.";
    let mut req_list = make_req(WasmFrontendPhase::CompleteAt, "ide.ml", broken_list);
    req_list.cursor_line = Some(4);
    req_list.cursor_character = Some(13);
    let resp_list = execute_frontend_request(&req_list);
    from_bool_check(
        resp_list.status == WasmResponseStatus::Ok
            && resp_list.completions.iter().any(|c| c.label == "map")
            && resp_list.completions.iter().any(|c| c.label == "fold_left")
            && !resp_list.diagnostics.is_empty()
            && resp_list.output.contains("map :"),
        "broken-buffer List. completion against 80-unit embedded stdlib",
    )?;

    let rich_src = concat!(
        "type color = Red | Blue\n",
        "type pt = { px : int; py : int }\n",
        "module F (X : sig end) = struct let fx = 1 end\n",
        "module Outer = struct\n",
        "  module Inner = struct\n",
        "    type it = One\n",
        "    type ir = { ifield : int }\n",
        "    module Leaf = struct end\n",
        "    let iv = 7\n",
        "  end\n",
        "end\n",
        "let p_rec = { px = 1; py = 2 }\n",
        "let obj_v = object method greet = \"hi\" method private sec = 0 end\n",
        "let plain_n = 5\n",
        "let scoped arg_v = let module Loc = List in arg_v + 1\n",
    );

    let cases: &[(&str, usize, usize, &str)] = &[
        ("let _ = Outer.Inner.", 15, 20, "iv"),
        ("let _ = p_rec.", 15, 14, "px"),
        ("let _ = plain_n.", 15, 16, "px"),
        ("let _ = nope_rec.", 15, 17, "px"),
        ("let _ = obj_v#", 15, 14, "greet"),
    ];
    for &(extra, ln, ch_col, expected_lbl) in cases {
        let src = format!("{rich_src}{extra}");
        let mut r = make_req(WasmFrontendPhase::CompleteAt, "rich.ml", &src);
        r.cursor_line = Some(ln);
        r.cursor_character = Some(ch_col);
        let res = execute_frontend_request(&r);
        from_bool_check(
            res.completions.iter().any(|c| c.label == expected_lbl),
            "member completion case",
        )?;
    }

    for extra in [
        "let _ = F.",
        "let _ = F.Sub.",
        "let _ = Outer.Missing.",
        "let _ = plain_n#",
        "let _ = nope_obj#",
        "let _ = #",
        "let _ = .",
        "let\n  a = (1 + [2] + { px = 3; py = 4 }",
        "let b = (\"unclosed_esc\\\"(\"",
        "let c = match Red with",
        "let d = match Red with |",
        "let e =",
        "let 123",
        "let u = NoSuchStdMod.",
    ] {
        let src = format!("{rich_src}{extra}");
        let mut r = make_req(WasmFrontendPhase::CompleteAt, "edge.ml", &src);
        r.cursor_line = Some(15);
        r.cursor_character = Some(extra.len());
        let _ = execute_frontend_request(&r);
    }

    let mut scope_req = make_req(WasmFrontendPhase::CompleteAt, "rich.ml", rich_src);
    scope_req.cursor_line = Some(14);
    scope_req.cursor_character = Some(44);
    let scope_resp = execute_frontend_request(&scope_req);
    from_bool_check(
        scope_resp.completions.iter().any(|c| c.label == "arg_v")
            && scope_resp.completions.iter().any(|c| c.label == "Red"),
        "lexical scope + top-level completions",
    )?;

    check_engine_ide_hover_and_edge_branches(rich_src)
}

/// Exercises `HoverAt` across UTF-16 emoji offsets, `DEF`/`REF` sites, qualified paths, expressions, `.mli`, and error paths.
///
/// # Arguments
/// * `rich_src` - Shared multi-construct OCaml module source.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on any assertion failure.
fn check_engine_ide_hover_and_edge_branches(rich_src: &str) -> OlangResult<()> {
    let utf16_src = "let rocket = \"🚀\" in rocket\r\nlet sum = (10 + 20)\nlet m = List.map\nlet _ = ([] : int List.t)\n";
    let mut h_ref = make_req(WasmFrontendPhase::HoverAt, "u16.ml", utf16_src);
    h_ref.cursor_line = Some(0);
    h_ref.cursor_character = Some(22);
    let resp_ref = execute_frontend_request(&h_ref);

    let mut hover_decl_req = make_req(WasmFrontendPhase::HoverAt, "u16.ml", utf16_src);
    hover_decl_req.cursor_line = Some(0);
    hover_decl_req.cursor_character = Some(5);
    let decl_hover_resp = execute_frontend_request(&hover_decl_req);

    let mut h_expr = make_req(WasmFrontendPhase::HoverAt, "u16.ml", utf16_src);
    h_expr.cursor_line = Some(1);
    h_expr.cursor_character = Some(12);
    let resp_expr = execute_frontend_request(&h_expr);

    let mut h_qval = make_req(WasmFrontendPhase::HoverAt, "u16.ml", utf16_src);
    h_qval.cursor_line = Some(2);
    h_qval.cursor_character = Some(15);
    let resp_qval = execute_frontend_request(&h_qval);

    let mut h_qty = make_req(WasmFrontendPhase::HoverAt, "u16.ml", utf16_src);
    h_qty.cursor_line = Some(3);
    h_qty.cursor_character = Some(23);
    let resp_qty = execute_frontend_request(&h_qty);

    from_bool_check(
        resp_ref
            .hover
            .as_ref()
            .is_some_and(|h| h.start_character == 21 && h.inferred_type == "string"),
        &format!("UTF-16 emoji hover on ref: {:?}", resp_ref.hover),
    )?;
    from_bool_check(
        decl_hover_resp
            .hover
            .as_ref()
            .is_some_and(|h| h.markdown.contains("val rocket : string")),
        &format!("UTF-16 emoji hover on def: {:?}", decl_hover_resp.hover),
    )?;
    from_bool_check(
        resp_expr
            .hover
            .as_ref()
            .is_some_and(|h| h.inferred_type == "int"),
        &format!("UTF-16 emoji hover on expr: {:?}", resp_expr.hover),
    )?;
    from_bool_check(
        resp_qval
            .hover
            .as_ref()
            .is_some_and(|h| h.markdown.contains("val List.map")),
        &format!("UTF-16 emoji hover on List.map: {:?}", resp_qval.hover),
    )?;
    from_bool_check(
        resp_qty
            .hover
            .as_ref()
            .is_some_and(|h| h.markdown.contains("type List.t")),
        &format!("UTF-16 emoji hover on List.t: {:?}", resp_qty.hover),
    )?;
    check_engine_ide_hover_fallbacks(rich_src)
}

/// Exercises `HoverAt` and `CompleteAt` fallback paths on type defs, out-of-bounds cursors, broken `.mli`s, and peer errors.
///
/// # Arguments
/// * `rich_src` - Shared multi-construct OCaml module source.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on any assertion failure.
fn check_engine_ide_hover_fallbacks(rich_src: &str) -> OlangResult<()> {
    let mut h_ty_def = make_req(WasmFrontendPhase::HoverAt, "rich.ml", rich_src);
    h_ty_def.cursor_line = Some(0);
    h_ty_def.cursor_character = Some(6);
    let mut h_oob = make_req(WasmFrontendPhase::HoverAt, "rich.ml", rich_src);
    h_oob.cursor_line = Some(99);
    h_oob.cursor_character = Some(99);
    from_bool_check(
        execute_frontend_request(&h_ty_def).hover.is_some()
            && execute_frontend_request(&h_oob).hover.is_none(),
        "type def hover and out-of-bounds hover",
    )?;

    let broken_mli = make_req(
        WasmFrontendPhase::HoverAt,
        "broken.mli",
        "val ok_sig : int\nval bad_sig :\n",
    );
    from_bool_check(
        execute_frontend_request(&broken_mli).hover.is_none(),
        "broken .mli hover recovery",
    )?;

    for phase in [WasmFrontendPhase::CompleteAt, WasmFrontendPhase::HoverAt] {
        let mut unrec = make_req(phase, "main.ml", "let 123");
        unrec.virtual_files.insert(
            String::from("main.mli"),
            String::from("val required_item : int\n"),
        );
        let r_unrec = execute_frontend_request(&unrec);
        from_bool_check(
            r_unrec.status == WasmResponseStatus::Ok && r_unrec.inferred_signature.is_none(),
            "IDE phase graceful None typed fallback on mismatching .mli",
        )?;
    }

    let mut peer_fail_ide = make_req(WasmFrontendPhase::CompleteAt, "main.ml", "let x = 1");
    peer_fail_ide.virtual_files.insert(
        String::from("bad_peer.mli"),
        String::from("val z : Missing_peer_mod.t\n"),
    );
    from_bool_check(
        execute_frontend_request(&peer_fail_ide).status == WasmResponseStatus::Error,
        "IDE phase peer compilation error propagation",
    )
}

/// Closes remaining `embedded_stdlib` alias-stripping and `engine` IDE recovery/UTF-16/hover branches.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on any assertion failure.
#[test]
fn ide_and_stdlib_alias_remaining_branch_closure() -> OlangResult<()> {
    let units = [
        EmbeddedStdlibUnit {
            stem: "int",
            module_name: "Int",
            ocmi_filename: "int.ocmi",
            mli_source: "type t = int\n",
        },
        EmbeddedStdlibUnit {
            stem: "stdlib",
            module_name: "Stdlib",
            ocmi_filename: "stdlib.ocmi",
            mli_source: "module Other = Int\nmodule Self = Self\nval v : int\n",
        },
    ];
    let cache = Mutex::new(BTreeMap::new());
    let mem = InMemoryFs::new();
    let staged = stage_units_ocmis_for_sources(
        &units,
        &cache,
        &mem,
        Path::new("/custom_std"),
        &["Stdlib.v"],
    )?;
    from_bool_check(staged == 2, "stdlib module Other = Int vs Self = Self")?;

    let mut blank_with_mli = make_req(WasmFrontendPhase::CompleteAt, "blank.ml", "   \n  \n");
    blank_with_mli.virtual_files.insert(
        String::from("blank.mli"),
        String::from("val required_v : int\n"),
    );
    let empty_ide = execute_frontend_request(&blank_with_mli);
    from_bool_check(
        empty_ide.status == WasmResponseStatus::Ok,
        "whitespace-only buffer sync chunks after sibling .mli mismatch",
    )?;

    let dup_err_src = concat!(
        "(* multi * star\nlet inside_comment = 1\n*)\n",
        "let f x =\nletter_not_kw\n",
        "let e1 =\n# 1\n  no_such_binding\n",
        "let e2 =\n# 1\n  no_such_binding\n",
        "let unmatch = ) ] } +\n",
    );
    let _ = execute_frontend_request(&make_req(
        WasmFrontendPhase::CompleteAt,
        "dup_err.ml",
        dup_err_src,
    ));

    let dup_warn_src = concat!(
        "let w1 =\n# 1\n  function true -> 1\n",
        "let w2 =\n# 1\n  function true -> 1\n",
        "let broken_tail = List.",
    );
    let mut h_rec = make_req(WasmFrontendPhase::HoverAt, "dup_warn.ml", dup_warn_src);
    h_rec.cursor_line = Some(0);
    h_rec.cursor_character = Some(99);
    let _ = execute_frontend_request(&h_rec);

    let mut crlf_oob = make_req(WasmFrontendPhase::HoverAt, "crlf.ml", "let a = 1\r\n");
    crlf_oob.cursor_line = Some(0);
    crlf_oob.cursor_character = Some(99);
    let _ = execute_frontend_request(&crlf_oob);

    verify_ide_scope_record_and_hover_edges()
}

/// Exercises `include` value lookup, variant-typed `r.`, line-0 scope completions, and word/hover edge paths.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on any assertion failure.
fn verify_ide_scope_record_and_hover_edges() -> OlangResult<()> {
    let mut r_inc = make_req(
        WasmFrontendPhase::CompleteAt,
        "inc.ml",
        "include Inc_peer\nlet _ = ext_inc_r.",
    );
    r_inc.virtual_files.insert(
        String::from("inc_peer.mli"),
        String::from("type r_ty = { rf : int }\nval ext_inc_r : r_ty\n"),
    );
    r_inc.cursor_line = Some(1);
    r_inc.cursor_character = Some(18);
    from_bool_check(
        execute_frontend_request(&r_inc)
            .completions
            .iter()
            .any(|c| c.label == "rf"),
        "record completion via included external peer sig_body value",
    )?;

    let var_rec_src = concat!(
        "type r_ty = { rf : int }\n",
        "type v_ty = OnlyA\n",
        "let v = OnlyA\n",
        "let r_dup = { rf = 1 }\n",
        "let _ = r_dup.\n",
        "let r_dup = { rf = 2 }\n",
        "let _ = v.",
    );
    for (ln, col) in [(4_usize, 14_usize), (6, 10), (0, 0)] {
        let mut req = make_req(WasmFrontendPhase::CompleteAt, "vr.ml", var_rec_src);
        req.cursor_line = Some(ln);
        req.cursor_character = Some(col);
        let _ = execute_frontend_request(&req);
    }

    let scope_top = "(* hdr *)\nmodule Sub = struct let s = 1 end\n";
    let mut r_top = make_req(WasmFrontendPhase::CompleteAt, "top.ml", scope_top);
    r_top.cursor_line = Some(0);
    r_top.cursor_character = Some(0);
    let _ = execute_frontend_request(&r_top);

    let mut h_word = make_req(
        WasmFrontendPhase::HoverAt,
        "word.ml",
        "(* u_suffix *) type u = int\ntype\n  split_t = int\nlet top_e = let x = 1 in x + 20\n",
    );
    for (ln, col) in [(0_usize, 20_usize), (1, 1), (3, 30)] {
        h_word.cursor_line = Some(ln);
        h_word.cursor_character = Some(col);
        let _ = execute_frontend_request(&h_word);
    }

    let mut h_shift = make_req(
        WasmFrontendPhase::HoverAt,
        "shift.ml",
        "let top_s =\n# 500\n  let inner_s = 1 in inner_s\n",
    );
    h_shift.cursor_line = Some(0);
    h_shift.cursor_character = Some(99);
    let _ = execute_frontend_request(&h_shift);

    let mut h_unqual = make_req(
        WasmFrontendPhase::HoverAt,
        "unq.ml",
        "module M = struct type ct = Ctor end\nlet ok = M.Ctor\nlet bad = UnknownMod.foo\n",
    );
    for (ln, col) in [(1_usize, 13_usize), (2, 22)] {
        h_unqual.cursor_line = Some(ln);
        h_unqual.cursor_character = Some(col);
        let _ = execute_frontend_request(&h_unqual);
    }
    Ok(())
}
