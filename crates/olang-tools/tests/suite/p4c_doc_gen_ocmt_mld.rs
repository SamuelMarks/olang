// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Phase 4C `olang-doc` semantic type inference, `.ocmt` v2 hydration, `.mld` pages, and `odoc` markup tests.

use olang_error::OlangError;
use olang_error::OlangResult;
use olang_ports::fs::FsPort;
use olang_ports::fs::InMemoryFs;
use olang_sema::SemaConfig;
use olang_sema::check_implementation;
use olang_sema::check_interface;
use olang_sema::cmi::CompiledInterface;
use olang_sema::cmi::CompiledTypedArtifact;
use olang_sema::cmi::OcmtDocEntry;
use olang_sema::cmi::format_sig_body_canonical;
use olang_tools::doc_gen::DocFormat;
use olang_tools::doc_gen::DocItemKind;
use olang_tools::doc_gen::DocPageKind;
use olang_tools::doc_gen::DocSubItemKind;
use olang_tools::doc_gen::OdocBlock;
use olang_tools::doc_gen::OdocInline;
use olang_tools::doc_gen::OdocInlineMode;
use olang_tools::doc_gen::OdocListKind;
use olang_tools::doc_gen::OdocSeeTarget;
use olang_tools::doc_gen::extract_hover_docstrings_by_name;
use olang_tools::doc_gen::extract_module_docs;
use olang_tools::doc_gen::extract_module_docs_from_ocmt;
use olang_tools::doc_gen::extract_module_docs_with_sema;
use olang_tools::doc_gen::generate_docs_for_source;
use olang_tools::doc_gen::parse_mld_page;
use olang_tools::doc_gen::parse_odoc_inlines;
use olang_tools::doc_gen::parse_odoc_text;
use olang_tools::doc_gen::render_html;
use olang_tools::doc_gen::render_markdown;
use olang_tools::doc_gen::resolve_odoc_xref;
use olang_tools::lsp::LspServer;
use serde_json::Value;
use serde_json::json;
use std::path::Path;
use std::path::PathBuf;

/// Non-panicking assertion helper returning [`OlangResult`].
///
/// # Arguments
/// * `cond` - Expected boolean predicate.
/// * `msg` - Failure message when `cond` is `false`.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `cond` is `false`.
pub(super) fn ensure(cond: bool, msg: &str) -> OlangResult<()> {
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
pub(super) fn clone_of<T: Clone>(val: &T) -> T {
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
pub(super) fn rpc_call(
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
pub(super) fn rpc_request(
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
pub(super) fn encode_ocmi(mli_path: &Path, mli_src: &str) -> OlangResult<Vec<u8>> {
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
