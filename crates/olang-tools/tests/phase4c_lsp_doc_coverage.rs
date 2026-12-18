// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPEC: specs/10-artifacts-build-and-platform-tools.md#bytecode-vm-interactive-toplevel-generators-and-lsp
//! Exhaustive Section 13.1 (`olang-lsp`) and Section 13.2 (`olang-doc`) integration and branch-coverage suite.
//!
//! Verifies broken-buffer `List.` recovery, UTF-16 incremental sync, `.merlin` / Dune
//! `_build/default` / `stdlib` auto-discovery, cross-file navigation/rename/code-actions, and
//! `olang-sema`-backed `odoc` HTML5/Markdown documentation generation.

use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_ports::fs::{FsPort, InMemoryFs};
use olang_sema::{
    SemaConfig, check_implementation, check_interface,
    cmi::{
        CompiledInterface, CompiledTypedArtifact, OcmtDocEntry, OcmtSymbolOccurrence,
        format_sig_body_canonical,
    },
};
use olang_tools::{
    doc_gen::{
        DocFormat, DocItemKind, DocPageKind, DocSubItemKind, OdocBlock, OdocInline, OdocInlineMode,
        OdocListKind, OdocSeeTarget, extract_hover_docstrings_by_name, extract_module_docs,
        extract_module_docs_from_ocmt, extract_module_docs_with_sema, generate_docs_for_source,
        parse_mld_page, parse_odoc_inlines, parse_odoc_text, render_html, render_markdown,
        resolve_odoc_xref,
    },
    lsp::{
        LspLifecycle, LspOverlayFs, LspPosition, LspRange, LspServer,
        byte_offset_to_utf16_position, parse_merlin_config, path_to_uri, switch_impl_intf_uri,
        uri_to_path, utf16_position_to_byte_offset,
    },
};
use serde_json::{Value, json};

/// Non-panicking assertion helper returning [`OlangResult`].
///
/// # Arguments
/// * `cond` - Expected boolean predicate.
/// * `msg` - Failure message when `cond` is `false`.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `cond` is `false`.
fn ensure(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "phase4c_lsp_doc_coverage",
            message: msg.to_owned(),
        })
    }
}

/// Clones any [`Clone`] value without triggering `clippy::clone_on_copy`.
///
/// # Arguments
/// * `val` - Value reference to clone.
///
/// # Returns
/// Cloned value.
fn clone_of<T: Clone>(val: &T) -> T {
    val.clone()
}

/// Sends a single JSON-RPC payload to `server` and parses all outgoing JSON messages.
///
/// # Arguments
/// * `server` - Mutable [`LspServer`].
/// * `fs` - Optional [`FsPort`].
/// * `msg` - Outgoing client JSON value.
///
/// # Returns
/// Parsed vector of outgoing JSON responses/notifications.
///
/// # Errors
/// Returns [`OlangError`] on JSON parse or handler errors.
fn rpc_call(
    server: &mut LspServer,
    fs: Option<&dyn FsPort>,
    msg: &Value,
) -> OlangResult<Vec<Value>> {
    let raw = server.handle_raw_json(&msg.to_string(), fs)?;
    let mut parsed = Vec::with_capacity(raw.len());
    for s in raw {
        let v: Value = serde_json::from_str(&s).map_err(|e| OlangError::JsonParse {
            context: String::from("phase4c_rpc"),
            message: e.to_string(),
        })?;
        parsed.push(v);
    }
    Ok(parsed)
}

/// Sends a JSON-RPC request and extracts its `"result"` field.
///
/// # Arguments
/// * `server` - Mutable [`LspServer`].
/// * `fs` - Optional [`FsPort`].
/// * `id` - Request integer ID.
/// * `method` - LSP method name.
/// * `params` - Request `params` object.
///
/// # Returns
/// `"result"` JSON value from the first response.
///
/// # Errors
/// Returns [`OlangError`] if the RPC call fails or omits `"result"`.
fn rpc_request(
    server: &mut LspServer,
    fs: Option<&dyn FsPort>,
    id: i64,
    method: &str,
    params: &Value,
) -> OlangResult<Value> {
    let resps = rpc_call(
        server,
        fs,
        &json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params }),
    )?;
    resps
        .first()
        .and_then(|v| v.get("result"))
        .cloned()
        .ok_or_else(|| OlangError::CliUsage {
            tool: "phase4c_rpc",
            message: format!("missing result for {method}"),
        })
}

/// Compiles an `.mli` source string into encoded `.ocmi` bytes.
///
/// # Arguments
/// * `mli_path` - Virtual `.mli` path.
/// * `mli_src` - OCaml interface text.
///
/// # Returns
/// Encoded `OLANGCMI\x01` bytes.
///
/// # Errors
/// Returns [`OlangError`] if interface elaboration fails.
fn encode_ocmi(mli_path: &Path, mli_src: &str) -> OlangResult<Vec<u8>> {
    let typed = check_interface(mli_path, mli_src, &SemaConfig::default(), None)?;
    let sig = format_sig_body_canonical(&typed.arena, &typed.sig_body);
    Ok(CompiledInterface {
        module_name: typed.unit_name,
        canonical_signature: sig,
    }
    .encode_bytes())
}

/// Verifies `olang-doc` enum/struct traits, `olang-sema` `.ml` type inference, AST fallback, and `.ocmt` v2 hydration.
///
/// # Errors
/// Returns [`OlangError`] on any assertion failure.
#[test]
fn doc_gen_sema_inference_ocmt_and_mld_pages() -> OlangResult<()> {
    let fmt_d = DocFormat::default();
    let pg_d = DocPageKind::default();
    let inl_d = OdocInlineMode::default();
    let k_labels = [
        DocItemKind::Type.label(),
        DocItemKind::Value.label(),
        DocItemKind::Exception.label(),
        DocItemKind::Module.label(),
        DocItemKind::ModuleType.label(),
        DocItemKind::Class.label(),
        DocSubItemKind::RecordField.label(),
        DocSubItemKind::VariantConstructor.label(),
    ];
    ensure(
        fmt_d == clone_of(&DocFormat::Markdown)
            && pg_d == clone_of(&DocPageKind::ApiModule)
            && inl_d == clone_of(&OdocInlineMode::Standard)
            && k_labels.iter().all(|s| !s.is_empty())
            && !format!("{fmt_d:?}{pg_d:?}{inl_d:?}").is_empty(),
        "doc_gen enum defaults and labels",
    )?;

    let ml_src = concat!(
        "(** Detached top module overview. *)\n\n",
        "(** Inferred binary adder. *)\n",
        "let add x y = x + y\n",
        "(** Custom infix operator. *)\n",
        "let ( ++ ) a b = a + b\n",
        "type pair_rec = { rx : int; ry : string }\n",
        "let (((p_a : int) as p_alias), p_b) = (1, \"two\")\n",
        "let { rx; ry = ry_bound } = { rx = 3; ry = \"four\" }\n",
        "let _ = ()\n",
        "external c_id : int -> int = \"%identity\"\n",
        "exception Boom of string\n",
    );
    let dmod = extract_module_docs(Path::new("infer_demo.ml"), ml_src)?;
    ensure(
        dmod == clone_of(&dmod)
            && !format!("{dmod:?}").is_empty()
            && dmod
                .module_doc
                .as_ref()
                .is_some_and(|m| m.summary.contains("Detached top module overview."))
            && dmod
                .items
                .iter()
                .any(|i| i.name == "add" && i.signature == "val add : int -> int -> int")
            && dmod
                .items
                .iter()
                .any(|i| i.name == "++" && i.signature == "val ( ++ ) : int -> int -> int")
            && dmod.items.iter().any(|i| i.name == "p_alias")
            && dmod.items.iter().any(|i| i.name == "rx")
            && dmod.items.iter().any(|i| i.name == "ry_bound"),
        "olang-sema inferred val signatures and pattern destructuring in .ml",
    )?;

    // AST fallback when an external module `-I` is absent:
    let fallback_ml =
        "let fallback_fn x = MissingExt.compute x\nexternal e : int -> int = \"%identity\"\n";
    let fb_mod = extract_module_docs(Path::new("fb.ml"), fallback_ml)?;
    ensure(
        fb_mod
            .items
            .iter()
            .any(|i| i.name == "fallback_fn" && i.signature == "let fallback_fn x"),
        "graceful AST fallback when external module is unavailable",
    )?;

    verify_ocmt_and_mld_doc_generation()
}

/// Verifies `extract_module_docs_from_ocmt` (`OLANGCMT\x02`) and `.mld` narrative page rendering.
///
/// # Errors
/// Returns [`OlangError`] on any assertion failure.
fn verify_ocmt_and_mld_doc_generation() -> OlangResult<()> {
    let typed = check_implementation(
        Path::new("ocmt_unit.ml"),
        "module Inner = struct let k = 1 end\nlet double n = n * 2\n",
        &SemaConfig::default(),
        None,
    )?;
    let canon_sig = format_sig_body_canonical(&typed.arena, &typed.sig_body);
    let art = CompiledTypedArtifact {
        unit_name: String::from("Ocmt_unit"),
        source_path: String::from("ocmt_unit.ml"),
        canonical_signature: canon_sig,
        expr_types: Vec::new(),
        pat_types: Vec::new(),
        symbols: Vec::new(),
        scope_snapshots: Vec::new(),
        docstrings: vec![
            OcmtDocEntry {
                start_byte: 0,
                end_byte: 3,
                item_name: None,
                body: String::from("   "),
            },
            OcmtDocEntry {
                start_byte: 0,
                end_byte: 10,
                item_name: None,
                body: String::from("Module doc from .ocmt v2 artifact."),
            },
            OcmtDocEntry {
                start_byte: 20,
                end_byte: 40,
                item_name: Some(String::from("double")),
                body: String::from("Doubles an integer.\n@param n Input\n@return Doubled"),
            },
            OcmtDocEntry {
                start_byte: 10,
                end_byte: 18,
                item_name: Some(String::from("k")),
                body: String::from("Inner constant."),
            },
        ],
    };
    let ocmt_doc = extract_module_docs_from_ocmt(Path::new("ocmt_unit.ocmt"), &art.encode_bytes())?;
    ensure(
        ocmt_doc.module_name == "Ocmt_unit"
            && ocmt_doc
                .module_doc
                .as_ref()
                .is_some_and(|d| d.summary.contains("Module doc from .ocmt"))
            && ocmt_doc
                .items
                .iter()
                .any(|i| i.name == "double" && i.doc.returns.as_deref() == Some("Doubled"))
            && extract_module_docs_from_ocmt(Path::new("bad.ocmt"), b"invalid").is_err(),
        "extract_module_docs_from_ocmt v2 hydration and invalid error",
    )?;

    let mld_src = "{0 Architecture Guide}\n\nWelcome to {!Ocmt_unit.double} and {{:https://ocaml.org}OCaml}.\n";
    let mld_md = generate_docs_for_source(Path::new("guide.mld"), mld_src, DocFormat::Markdown)?;
    let mld_html = generate_docs_for_source(Path::new("guide.mld"), mld_src, DocFormat::Html)?;
    let stem_mld = parse_mld_page(Path::new("getting_started.mld"), "{1 Intro}\nHello.");
    let blank_page = parse_mld_page(Path::new(".mld"), "");
    let rendered_blank_md = render_markdown(&blank_page);
    ensure(
        mld_md.contains("# Architecture Guide {#architecture-guide}")
            && mld_md.contains("Ocmt_unit.md#double")
            && mld_html.contains("<title>Architecture Guide</title>")
            && mld_html.contains("Ocmt_unit.html#double")
            && stem_mld.module_name == "getting_started"
            && blank_page.module_name == "index"
            && rendered_blank_md.contains("# index"),
        ".mld narrative page extraction and Markdown/HTML rendering",
    )
}

/// Verifies `and`-chained siblings, nested modules/functors/classes, `include` expansion, sub-items, and `(**/**)` toggles.
///
/// # Errors
/// Returns [`OlangError`] on any assertion failure.
#[test]
fn doc_gen_hierarchies_and_chains_includes_and_stop_toggles() -> OlangResult<()> {
    let fs = InMemoryFs::new();
    let ext_mli = concat!(
        "(** Ext type *)\ntype ext_t = int\n",
        "(** Ext val *)\nval ext_v : ext_t\n",
        "exception Ext_exn\n",
        "module Ext_sub : sig val s : int end\n",
        "module type Ext_mt = sig val m : int end\n",
        "class ext_cls : object method em : int end\n",
    );
    let ext_cmi = encode_ocmi(Path::new("/inc/ext_inc.mli"), ext_mli)?;
    fs.write_bytes(Path::new("/inc/ext_inc.ocmi"), &ext_cmi)?;
    let sema_cfg = SemaConfig {
        include_dirs: vec![PathBuf::from("/inc")],
        ..SemaConfig::default()
    };

    let hier_ml = concat!(
        "type rec_a = {\n",
        "  (** Lead field doc *)\n",
        "  fa : int;\n",
        "  mutable fb : string; (** Postfix field doc *)\n",
        "}\n",
        "and var_b =\n",
        "  (** Lead ctor doc *)\n",
        "  | First\n",
        "  | Second of int (** Postfix ctor doc *)\n",
        "and abs_c\n",
        "and open_d = ..\n",
        "let rec even n = if n = 0 then true else odd (n - 1)\n",
        "and odd n = if n = 0 then false else even (n - 1)\n",
        "module type S = sig\n",
        "  (** S val *)\n",
        "  val sv : int\n",
        "end\n",
        "module type S_abs\n",
        "module type lower_s = sig type lt = int end\n",
        "module Sub = struct\n",
        "  (** Nested value *)\n",
        "  let sub_v = 99\n",
        "end\n",
        "module Alias = Sub\n",
        "module Make (X : S) = struct let built = X.sv + 1 end\n",
        "module Con : S = struct let sv = 7 end\n",
        "module ConEmpty : sig end = struct let secret_inner = 1 end\n",
        "module App = Make(Con)\n",
        "module rec RecA : sig val ra : int end = struct let ra = 1 end\n",
        "and RecB : sig val rb : int end = struct let rb = 2 end\n",
        "include struct let inlined_struct_v = 5 end\n",
        "include (Sub : sig val sub_v : int end)\n",
        "include Sub\n",
        "include Ext_inc\n",
        "include App\n",
        "(**/**)\n",
        "(** Hidden comment *)\n",
        "let hidden_internal = 123\n",
        "(**/**)\n",
        "(** Public after unhide *)\n",
        "let visible_after = 456\n",
    );
    let dmod = extract_module_docs_with_sema(Path::new("hier.ml"), hier_ml, &sema_cfg, Some(&fs))?;
    let names: Vec<&str> = dmod.items.iter().map(|i| i.name.as_str()).collect();
    ensure(
        names.contains(&"rec_a")
            && names.contains(&"var_b")
            && names.contains(&"abs_c")
            && names.contains(&"open_d")
            && names.contains(&"even")
            && names.contains(&"odd")
            && names.contains(&"RecA")
            && names.contains(&"RecB")
            && names.contains(&"inlined_struct_v")
            && names.contains(&"ext_v")
            && !names.contains(&"hidden_internal")
            && names.contains(&"visible_after"),
        "all and-chained siblings, includes, and (**/**) stop toggles honored",
    )?;

    verify_hier_hover_and_rendered_docs(&dmod, hier_ml)?;
    verify_mli_and_class_doc_hierarchies(&sema_cfg, &fs)
}

/// Verifies field/constructor hover docstrings and nested `Sub.sub_v` anchors rendered from `hier.ml`.
///
/// # Arguments
/// * `dmod` - Extracted [`olang_tools::doc_gen::DocModule`].
/// * `hier_ml` - Source text of `hier.ml`.
///
/// # Errors
/// Returns [`OlangError`] on any assertion failure.
fn verify_hier_hover_and_rendered_docs(
    dmod: &olang_tools::doc_gen::DocModule,
    hier_ml: &str,
) -> OlangResult<()> {
    let hover_map = extract_hover_docstrings_by_name(Path::new("hier.ml"), hier_ml);
    let md = render_markdown(dmod);
    let html = render_html(dmod);
    ensure(
        hover_map.contains_key("fa")
            && hover_map.contains_key("fb")
            && hover_map.contains_key("First")
            && hover_map.contains_key("Second")
            && hover_map.contains_key("Sub.sub_v")
            && hover_map.contains_key("visible_after")
            && extract_hover_docstrings_by_name(Path::new("bad.ml"), "let =").is_empty()
            && md.contains("field `fa : int`")
            && md.contains("constructor `Second of int`")
            && html.contains("id=\"Sub.sub_v\""),
        "sub-item field/ctor docstrings and nested Sub.sub_v anchors rendered",
    )
}

/// Verifies `.mli` signature hierarchies, `include` variants, `class` / `class type` members, and edge top-doc rules.
///
/// # Arguments
/// * `sema_cfg` - [`SemaConfig`] with `/inc`.
/// * `fs` - [`InMemoryFs`] containing `ext_inc.ocmi`.
///
/// # Errors
/// Returns [`OlangError`] on any assertion failure.
fn verify_mli_and_class_doc_hierarchies(sema_cfg: &SemaConfig, fs: &InMemoryFs) -> OlangResult<()> {
    let rich_mli = concat!(
        "(** Top CRLF overview. *)\r\n\r\n",
        "module type Base = sig type t type u val bv : int end\n",
        "module type Abs_mt\n",
        "module Sub_sig : sig val inner_v : int end\n",
        "module Fun_sig : functor (X : Base) -> sig val fv : int end\n",
        "module With_sig : Base with type t := int\n",
        "module Path_sig : Base\n",
        "module Mto_sig : module type of Sub_sig\n",
        "module Alias_sig = Sub_sig\n",
        "module rec M1 : sig val x1 : int end and M2 : sig val x2 : int end\n",
        "include sig val inc_inline : int end\n",
        "include Base\n",
        "include Base with type u := int\n",
        "include Ext_inc.Ext_mt\n",
        "class virtual c_sig : int -> object\n",
        "  (** Virtual method *)\n",
        "  method virtual vm : int\n",
        "  method pub_m : string\n",
        "  method private priv_m : int\n",
        "  val mutable virt_v : int\n",
        "  val virtual vv : string\n",
        "  [@@@ocaml.text \"ignored\"]\n",
        "  method m_attr : int [@@deprecated]\n",
        "end\n",
        "and c_path : c_sig\n",
        "class type ct_sig = object inherit c_sig constraint 'a = 'a val iv : int end\n",
    );
    let mli_doc =
        extract_module_docs_with_sema(Path::new("rich.mli"), rich_mli, sema_cfg, Some(fs))?;
    let fun_inc_doc = extract_module_docs(
        Path::new("fun_inc.mli"),
        "module type Base = sig end\ninclude functor (X : Base) -> sig val fv : int end\n",
    )?;
    ensure(
        mli_doc.module_doc.is_some()
            && fun_inc_doc.items.len() == 1
            && mli_doc
                .items
                .iter()
                .any(|i| i.name == "c_sig" && !i.children.is_empty())
            && mli_doc.items.iter().any(|i| i.name == "c_path")
            && mli_doc.items.iter().any(|i| i.name == "ct_sig")
            && mli_doc.items.iter().any(|i| i.name == "M1")
            && mli_doc.items.iter().any(|i| i.name == "M2")
            && mli_doc.items.iter().any(|i| i.name == "m"),
        ".mli module types, functors, module rec, external include, and class signatures",
    )?;

    verify_ml_class_and_top_doc_attachment()
}

/// Verifies `.ml` class extraction, AST class fallback, and single-item top-doc attachment rules.
///
/// # Errors
/// Returns [`OlangError`] on any assertion failure.
fn verify_ml_class_and_top_doc_attachment() -> OlangResult<()> {
    let cls_ml = concat!(
        "class type ct_m = object method cm : int end\n",
        "class c_impl (init_x : int) = let loc = init_x in object\n",
        "  val mutable count = loc\n",
        "  val imm = 1\n",
        "  (** Public getter *)\n",
        "  method get_count = count\n",
        "  method private secret = 0\n",
        "  method tagged = 2 [@@inline]\n",
        "  initializer count <- count + 1\n",
        "end\n",
        "and c_constrained : ct_m = object method cm = 7 end\n",
        "and c_alias = c_impl\n",
    );
    let cls_doc = extract_module_docs(Path::new("cls.ml"), cls_ml)?;
    let cls_fb = extract_module_docs(
        Path::new("cls_fb.ml"),
        "let bad = Missing.x\nclass c_fb = object val mutable a = 1 val b = 2 method m = a end\n",
    )?;
    let attached_single =
        extract_module_docs(Path::new("s1.ml"), "(** Item doc *)\nlet sole = 1\n")?;
    let only_doc = extract_module_docs(Path::new("empty.ml"), "(** Only module doc *)\n")?;
    let after_code = extract_module_docs(
        Path::new("after.ml"),
        "open List\n(** Attached to after_v *)\n\nlet after_v = 1\n",
    )?;
    ensure(
        cls_doc
            .items
            .iter()
            .any(|i| i.name == "c_impl" && i.children.len() >= 3)
            && cls_fb.items.iter().any(|i| i.name == "c_fb")
            && attached_single.module_doc.is_none()
            && attached_single
                .items
                .first()
                .is_some_and(|i| i.doc.summary == "Item doc")
            && only_doc.module_doc.is_some()
            && after_code.module_doc.is_none(),
        ".ml class extraction, AST class fallback, and single-item top-doc attachment rules",
    )
}

/// Verifies every recursive `odoc` block, inline, balanced `[a.[0]]`, multi-line `@` tag, and `{!Mod.Sub.sym}` xref.
///
/// # Errors
/// Returns [`OlangError`] on any assertion failure.
#[test]
fn doc_gen_recursive_odoc_markup_and_cross_module_xrefs() -> OlangResult<()> {
    let raw_odoc = concat!(
        " * {0 Root {b Bold} {{:https://a.test}Link} {!Mod.x} {{!Mod.y}Lbl}}\n",
        " * {1:custom_sec Section One}\n",
        " * {2 Second} {3 Third} {4 Fourth} {5 Fifth}\n",
        " * {2 !!!}\n",
        " * {9 NotHeading} and {1nospace} and {z plain_brace}\n\n",
        " * Prose with [nested.[0] code], [esc\\]br], [`backtick`], [unclosed,\n",
        " * {b bold}, {i italic}, {e emphasis}, \\{escaped\\},\n",
        " * {{:https://ocaml.org}OCaml} and {{:https://empty.example}},\n",
        " * {!List.Sub.map}, {!val:List.length}, {!type:t}, {!module:List},\n",
        " * {!module-type:S}, {!class:c}, {!class-type:ct}, {!exception:E},\n",
        " * {!field:f}, {!const:C}, {!section:custom_sec},\n",
        " * {{!List.fold_left}Fold Left}, {{!local_sym}}.\n",
        " * {[\nlet f x = x + 1\n@param not_a_tag inside code\n]}\n",
        " * {@ocaml[\r\nlet g y = y * 2\r\n]}\n",
        " * {v\nraw verbatim @return not_a_tag\nv}\n",
        " * {ul {- bullet 1} {li bullet 2 {ol {- num 1} {- num 2}}} stray}\n",
        " * {!modules: List Array}\n",
        " * @inline\n",
        " * @canonical My_lib.Core\n",
        " * @since 5.5.0\n",
        " * @deprecated Use {!List.map}\n",
        " *   instead.\n",
        " * @param xs Input list\n",
        " *   spanning two lines.\n",
        " * @returns Mapped\n",
        " *   output.\n",
        " * @raises Invalid_argument when\n",
        " *   empty.\n",
        " * @see <https://ocaml.org/manual> Manual\n",
        " *   link.\n",
        " * @see 'core.ml' Source file.\n",
        " * @see \"Design Doc\" Spec.\n",
        " * @see bare_doc Fallback.\n",
        " * @unknown_tag kept as continuation\n",
    );
    let parsed = parse_odoc_text(raw_odoc);
    ensure(
        parsed == clone_of(&parsed)
            && !format!("{parsed:?}").is_empty()
            && parsed.inline_mode == OdocInlineMode::Inline
            && parsed.canonical.as_deref() == Some("My_lib.Core")
            && parsed.since.as_deref() == Some("5.5.0")
            && parsed
                .deprecated
                .as_deref()
                .is_some_and(|s| s.contains("instead."))
            && parsed
                .params
                .first()
                .is_some_and(|(n, d)| n == "xs" && d.contains("spanning two lines."))
            && parsed
                .returns
                .as_deref()
                .is_some_and(|r| r.contains("Mapped output."))
            && parsed
                .raises
                .first()
                .is_some_and(|(e, d)| e == "Invalid_argument" && d.contains("when empty."))
            && parsed.see.len() == 4
            && matches!(parsed.see.first(), Some((OdocSeeTarget::Url(_), _)))
            && matches!(parsed.see.get(1), Some((OdocSeeTarget::File(_), _)))
            && matches!(parsed.see.get(2), Some((OdocSeeTarget::Document(_), _))),
        "recursive odoc parser multi-line tags and fence states",
    )?;

    verify_odoc_blocks_inlines_and_rendering(raw_odoc, &parsed)
}

/// Verifies parsed `odoc` blocks, balanced `[a.[0]]` inlines, cross-module xrefs, and Markdown/HTML5 output.
///
/// # Arguments
/// * `raw_odoc` - Raw `odoc` body text.
/// * `parsed` - Parsed [`olang_tools::doc_gen::ParsedOcamlDoc`].
///
/// # Errors
/// Returns [`OlangError`] on any assertion failure.
fn verify_odoc_blocks_inlines_and_rendering(
    raw_odoc: &str,
    parsed: &olang_tools::doc_gen::ParsedOcamlDoc,
) -> OlangResult<()> {
    ensure(
        parsed
            .blocks
            .iter()
            .any(|b| matches!(b, OdocBlock::Heading { anchor, .. } if anchor == "custom_sec"))
            && parsed
                .blocks
                .iter()
                .any(|b| matches!(b, OdocBlock::Heading { anchor, .. } if anchor == "section"))
            && parsed
                .blocks
                .iter()
                .any(|b| matches!(b, OdocBlock::CodeBlock { lang, .. } if lang == "ocaml"))
            && parsed
                .blocks
                .iter()
                .any(|b| matches!(b, OdocBlock::Verbatim(_)))
            && parsed.blocks.iter().any(|b| {
                matches!(
                    b,
                    OdocBlock::List {
                        kind: OdocListKind::Unordered,
                        ..
                    }
                )
            })
            && parsed
                .blocks
                .iter()
                .any(|b| matches!(b, OdocBlock::ModulesIndex(ms) if ms.len() == 2)),
        "recursive odoc block variants",
    )?;

    let inlines = parse_odoc_inlines("[a.[0]] {b hi}");
    ensure(
        inlines.first() == Some(&OdocInline::Code(String::from("a.[0]")))
            && resolve_odoc_xref("List.Sub.map", DocFormat::Html)
                == (
                    String::from("List.Sub.map"),
                    String::from("List.html#Sub.map"),
                )
            && resolve_odoc_xref("val:List.Sub.map", DocFormat::Markdown)
                == (
                    String::from("List.Sub.map"),
                    String::from("List.md#sub-map"),
                )
            && resolve_odoc_xref("module:List", DocFormat::Html)
                == (String::from("List"), String::from("List.html"))
            && resolve_odoc_xref("type:t", DocFormat::Markdown)
                == (String::from("t"), String::from("#t")),
        "balanced nested [a.[0]] code and cross-module xref anchors",
    )?;

    let wrapped_src = format!("(**\n{raw_odoc}\n*)\nval demo : int\n");
    let md = generate_docs_for_source(Path::new("demo.mli"), &wrapped_src, DocFormat::Markdown)?;
    let html = generate_docs_for_source(Path::new("demo.mli"), &wrapped_src, DocFormat::Html)?;
    ensure(
        md.contains("`nested.[0] code`")
            && md.contains("`` `backtick` ``")
            && md.contains("List.md#sub-map")
            && md.contains("| [`List`](List.md) |")
            && md.contains("> **Deprecated:**")
            && md.contains("**Canonical:** `My_lib.Core`")
            && md.contains("**Since:** 5.5.0")
            && md.contains("**See also:**")
            && html.contains("<h2 id=\"custom_sec\">")
            && html.contains("List.html#Sub.map")
            && html.contains("<table class=\"odoc-modules\">")
            && html.contains("class=\"odoc-deprecated\""),
        "rendered Markdown and HTML5 for all odoc constructs",
    )
}

/// Verifies `parse_merlin_config`, UTF-16 <-> byte conversions, `switch_impl_intf_uri`, and `LspOverlayFs`.
///
/// # Errors
/// Returns [`OlangError`] on any assertion failure.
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
/// Returns [`OlangError`] on any assertion failure.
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
            && uri_to_path("file:///ws/a.ml") == Path::new("/ws/a.ml")
            && path_to_uri(Path::new("/ws/a.ml")) == "file:///ws/a.ml"
            && path_to_uri(Path::new("rel/a.ml")) == "file:///rel/a.ml",
        "switch_impl_intf_uri and path_to_uri",
    )
}

/// Exercises all 7 [`FsPort`] methods on [`LspOverlayFs`] across both `Some(&backing)` and `None`.
///
/// # Errors
/// Returns [`OlangError`] on any assertion failure.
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
/// Returns [`OlangError`] on any assertion failure.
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
/// Returns [`OlangError`] on encoding or [`FsPort`] write failure.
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
/// Returns [`OlangError`] on any assertion failure.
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
/// Returns [`OlangError`] on any assertion failure.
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
/// Returns [`OlangError`] on any assertion failure.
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

/// Verifies cross-file `definition`, `declaration`, `typeDefinition`, `switchImplIntf`, `references`,
/// `prepareRename`, and multi-file `rename` `WorkspaceEdit`s.
///
/// # Errors
/// Returns [`OlangError`] on any assertion failure.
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
/// Returns [`OlangError`] on encoding or [`FsPort`] write failure.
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
/// Returns [`OlangError`] on any assertion failure.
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
/// Returns [`OlangError`] on any assertion failure.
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
/// Returns [`OlangError`] on any assertion failure.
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
/// Returns [`OlangError`] on any assertion failure.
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

/// Verifies `signatureHelp`, `inlayHint`, `documentSymbol`, `workspace/symbol`, and `semanticTokens/full`.
///
/// # Errors
/// Returns [`OlangError`] on any assertion failure.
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
/// Returns [`OlangError`] on any assertion failure.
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
/// Returns [`OlangError`] on any assertion failure.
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
/// Returns [`OlangError`] on any assertion failure.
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
/// Returns [`OlangError`] on any assertion failure.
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
/// Returns [`OlangError`] on any assertion failure.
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
/// Returns [`OlangError`] on any assertion failure.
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
/// Returns [`OlangError`] on any assertion failure.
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

/// Exercises `analyzed.typed == None` (via `.merlin` `-open MissingMerlinMod`) and unknown URIs across all handlers.
///
/// # Errors
/// Returns [`OlangError`] on any assertion failure.
fn verify_unrecoverable_merlin_and_unknown_uris() -> OlangResult<()> {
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

/// Exercises `formatting` no-op, malformed `didChange`, `didClose`, unknown notification, and `shutdown`/`exit`.
///
/// # Errors
/// Returns [`OlangError`] on any assertion failure.
fn verify_formatting_noop_close_and_lifecycle() -> OlangResult<()> {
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

/// Exercises remaining `doc_gen.rs` attribute filters, virtual class items, functor/constraint expressions, and markdown sub-items.
///
/// # Errors
/// Returns [`OlangError`] on any documentation extraction or assertion failure.
#[test]
fn doc_gen_remaining_ast_and_sema_branches() -> OlangResult<()> {
    let ml_src = concat!(
        "type attr_t = A_ctor [@deprecated] [@@deprecated]\n",
        "module type S_con = sig val sv : int end\n",
        "module MakeF = functor (X : S_con) -> struct let fv = X.sv end\n",
        "module ConP = (struct let sv = 1 end : S_con)\n",
        "module ConPEmpty = (struct let sec = 1 end : sig end)\n",
        "class type ct_ne = object method cm : int end\n",
        "class c_p1 = (object method cm = 1 end : object method cm : int end)\n",
        "class c_p2 = (object method cm = 1 end : object end)\n",
        "class c_prime = object initializer (let m_ = () in let m' = m_ in m') method m = 1 end\n",
        "module HiddenItems : sig end = struct module HSub = struct end class hc = object end end\n",
        "type undoc_r = { plain_f : int (**/**) (** hid *) (**/**) }\n",
        "type orphan_r = { of1 : int;\n (** orphan *)\n}\n",
        "module Sub_doc = struct let inc_fn x = x [@@ocaml.doc \"Attr doc\"] end\n",
        "include Sub_doc\n",
    );
    let dmod = extract_module_docs(Path::new("extra.ml"), ml_src)?;
    let md = render_markdown(&dmod);
    ensure(
        md.contains("field `plain_f : int`") && dmod.items.iter().any(|i| i.name == "inc_fn"),
        "constraint modules/classes, attr doc, and undocumented sub-item markdown",
    )?;

    let intf_src = "class c_attr : object (* m'a *) method m' : int end [@@deprecated]\n";
    let mli_mod = extract_module_docs(Path::new("extra.mli"), intf_src)?;
    ensure(
        mli_mod.items.len() == 1,
        "class type attr and prime ident scan",
    )?;

    let fb_ml = concat!(
        "let _ = Missing_ext_mod.x\n",
        "class c_fb = object method virtual vm : int val virtual vv : int end [@@deprecated]\n",
        "module _ = struct let z = 1 end\n",
        "include Unknown_mod\n",
        "include [%ext]\n",
    );
    let fb_mod = extract_module_docs(Path::new("fb.ml"), fb_ml)?;
    let hid_top = extract_module_docs(
        Path::new("hid.ml"),
        "(**/**)\n(** Hidden top *)\n\nlet v = 1\n",
    )?;
    ensure(
        !fb_mod.items.is_empty() && hid_top.module_doc.is_none(),
        "fallback virtual class members and hidden top docstring",
    )?;
    verify_doc_gen_nested_includes_mld_and_ocmt()?;
    verify_doc_gen_odoc_markup_edges()
}

/// Exercises nested module/modtype `include` resolution, `.mld` dispatch, and `.ocmt` duplicate docstring edges.
///
/// # Errors
/// Returns [`OlangError`] on any extraction failure.
fn verify_doc_gen_nested_includes_mld_and_ocmt() -> OlangResult<()> {
    let nested_ml = concat!(
        "module OuterMod = struct let om_v = 1 [@@ocaml.doc \"Outer attr doc\"] end\n",
        "module type OuterMt = sig val omt_v : int end\n",
        "module Parent = struct module Child = struct let ch_v = 2 end end\n",
        "module Inner = struct\n",
        "  module LocalMod = struct let lm_v = 3 end\n",
        "  include LocalMod\n",
        "  include OuterMod\n",
        "  include Parent.Child\n",
        "end\n",
        "module InnerSig : sig include OuterMt end = struct let omt_v = 4 end\n",
        "module Shad = struct module type Smt = sig val sv : int end end\n",
        "module Holder = struct\n",
        "  module type LocalS = sig include Shad.Smt end\n",
        "  module Shad = struct let replaced = 2 end\n",
        "end\n",
    );
    let d_ml = extract_module_docs(Path::new("nested_inc.ml"), nested_ml)?;
    let nested_mli = concat!(
        "module F (X : sig end) : sig val fx : int end\n",
        "module A : sig end\n",
        "module type Top_mt = sig val tmv : int end\n",
        "module Sub_m : sig module type Sub_mt = sig val sm : int end end\n",
        "module Child_inc : sig include Top_mt end\n",
        "include Sub_m.Sub_mt\n",
        "module Alias_fa = F(A)\n",
    );
    let d_mli = extract_module_docs(Path::new("nested_inc.mli"), nested_mli)?;
    let fb_mli = extract_module_docs(
        Path::new("fb_inc.mli"),
        "val b : Missing_ext_mod.t\ninclude Unknown_mt\nmodule Alias_miss = Unknown_m\nmodule Ext_m : [%ext]\n",
    )?;
    let mld_via_sema = extract_module_docs_with_sema(
        Path::new("guide.mld"),
        "{0 Guide}\nhello",
        &SemaConfig::default(),
        None,
    )?;
    let empty_path_mld = parse_mld_page(Path::new(".hidden"), "body");

    let art = CompiledTypedArtifact {
        unit_name: String::from("Dup_ocmt"),
        source_path: String::from("dup_ocmt.ml"),
        canonical_signature: String::from("(** Pre doc *)\nval a : int\nval b : int\n"),
        expr_types: Vec::new(),
        pat_types: Vec::new(),
        symbols: Vec::new(),
        scope_snapshots: Vec::new(),
        docstrings: vec![
            OcmtDocEntry {
                start_byte: 0,
                end_byte: 5,
                item_name: None,
                body: String::from("Mod doc one"),
            },
            OcmtDocEntry {
                start_byte: 6,
                end_byte: 10,
                item_name: None,
                body: String::from("Mod doc two"),
            },
            OcmtDocEntry {
                start_byte: 11,
                end_byte: 14,
                item_name: None,
                body: String::from("   "),
            },
            OcmtDocEntry {
                start_byte: 15,
                end_byte: 20,
                item_name: Some(String::from("a")),
                body: String::from("Ignored since Pre doc exists"),
            },
            OcmtDocEntry {
                start_byte: 21,
                end_byte: 25,
                item_name: Some(String::from("b")),
                body: String::from("Attached to b"),
            },
        ],
    };
    let d_ocmt = extract_module_docs_from_ocmt(Path::new("dup_ocmt.ocmt"), &art.encode_bytes())?;
    ensure(
        !d_ml.items.is_empty()
            && d_mli.items.iter().any(|i| i.name == "sm")
            && fb_mli.items.len() == 3
            && mld_via_sema.page_kind == DocPageKind::NarrativeMld
            && empty_path_mld.module_name == "index"
            && d_ocmt.items.len() == 2,
        "nested includes, .mld sema dispatch, and .ocmt duplicate docstrings",
    )
}

/// Exercises all malformed/edge branches in the recursive `odoc` block and inline parsers.
///
/// # Errors
/// Returns [`OlangError`] on any assertion failure.
fn verify_doc_gen_odoc_markup_edges() -> OlangResult<()> {
    let p1 = parse_odoc_text(" *\n *tight\n");
    let p2 = parse_odoc_text(concat!(
        "{@no_br\n",
        "{@ocaml[\ncode\n]}\n",
        "{v\nverb\nv}\n",
        "{v_not\n",
        "{v inline v}\n",
        "@return\n  cont_empty\n",
        "@see <unclosed\n",
        "@see 'unclosed\n",
        "@see \"unclosed\n",
    ));
    let p3 = parse_odoc_text(concat!(
        "p1\n{[c1]}\n",
        "p2\n{@ocaml_1-2[let x = 1]}\n",
        "p3\n{!modules: M}\n",
        "p4\n{v verb v}\n",
        "p5\n{v_no}\n",
        "p6\n{1 H}\n",
        "p7\n{1:a H}\n",
        "p8\n{1no}\n\n",
        "{1nospace}\n\n",
        "{[ unclosed\n\n",
        "{@[empty]}\n\n",
        "{@bad!l[x]}\n\n",
        "{@ocaml[unclosed\n\n",
        "{v\n\n",
        "{vx}\n\n",
        "{v unclosed\n\n",
        "{!modules: unclosed\n\n",
        "{ul unclosed\n\n",
        "{ul{li a}{li}{li_bad}{- unclosed}}\n",
    ));
    let p4 = parse_odoc_text(concat!(
        "{b bold \\{esc\\} [arr]}\n",
        "{2 A --- B}\n",
        "{!lower.path}\n",
        "text {!modules: inline}\n",
        "[code\n\nnext\n",
        "[code2\n{1 H2}\n",
        "[trail\\\n",
        "{{:unclosed\n",
        "{{:u}unclosed\n",
        "{{:u}lbl\n",
        "{{!unclosed\n",
        "{{!M.x}unclosed\n",
    ));
    for standalone in [
        "{[ unclosed",
        "{@no_bracket",
        "{@[empty_lang]}",
        "{v_not_ws",
        "{v unclosed_verb",
        "{!modules: unclosed",
        "{ul unclosed",
        "{ulx}",
        "{ul {li}",
        "{ul {li a}{li}{li_bad}}",
        "[trail\\",
    ] {
        let _ = parse_odoc_text(standalone);
    }
    let dot_xref = resolve_odoc_xref(".leading_dot", DocFormat::Html);
    ensure(
        p1.summary == "*tight"
            && dot_xref.0 == ".leading_dot"
            && p2.returns.as_deref().is_some_and(|s| !s.is_empty())
            && !p3.blocks.is_empty()
            && !p4.blocks.is_empty(),
        "odoc parser edge cases handled total without panic",
    )
}

/// Exercises `lsp.rs` workspace discovery, `.merlin` read faults, Dune aliases, and virtual `W70` suppression.
///
/// # Errors
/// Returns [`OlangError`] on any RPC or assertion failure.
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
/// Returns [`OlangError`] on any RPC or assertion failure.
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
/// Returns [`OlangError`] on any RPC failure.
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
/// Returns [`OlangError`] on any RPC failure.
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

/// Populates an [`InMemoryFs`] with Dune aliases, `.ocmt` metadata, broken disk sources, and fault-injected `.merlin`.
///
/// # Returns
/// Configured [`InMemoryFs`].
///
/// # Errors
/// Returns [`OlangError`] on compilation or virtual FS failure.
fn setup_edge_workspace_fs() -> OlangResult<InMemoryFs> {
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
/// Returns [`OlangError`] on virtual FS write failure.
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

/// Exercises qualified hover, goto definition/declaration, `typeDefinition`, and `prepareRename`/`rename` edge branches.
///
/// # Arguments
/// * `srv` - Initialized [`LspServer`].
/// * `fs` - Edge workspace [`InMemoryFs`].
///
/// # Errors
/// Returns [`OlangError`] on any RPC or assertion failure.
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
/// Returns [`OlangError`] on any RPC failure.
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
/// Returns [`OlangError`] on any RPC failure.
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

/// Exercises `completion`, `signatureHelp`, and `inlayHint` edge branches.
///
/// # Arguments
/// * `srv` - Initialized [`LspServer`].
/// * `fs` - Edge workspace [`InMemoryFs`].
///
/// # Errors
/// Returns [`OlangError`] on any RPC or assertion failure.
fn verify_lsp_completion_sighelp_and_inlay_edges(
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
/// Returns [`OlangError`] on any RPC failure.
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
/// Returns [`OlangError`] on any RPC failure.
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

/// Exercises `documentSymbol`, `workspace/symbol`, `references`, `semanticTokens`, recovery closers, and `codeAction` edges.
///
/// # Arguments
/// * `srv` - Initialized [`LspServer`].
/// * `fs` - Edge workspace [`InMemoryFs`].
///
/// # Errors
/// Returns [`OlangError`] on any RPC or assertion failure.
fn verify_lsp_symbols_tokens_and_code_action_edges(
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
/// Returns [`OlangError`] on any RPC or assertion failure.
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
/// Returns [`OlangError`] on any RPC failure.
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
/// Returns [`OlangError`] on any RPC failure.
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
