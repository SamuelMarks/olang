// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Comment-preserving formatter, `DocIR`, PPX payload, custom indexing, and bivariant coverage tests.

use super::parser_unparse_ast_and_roundtrip::{
    check, check_enum_traits, verify_ml_roundtrip, verify_mli_roundtrip,
};
use olang_error::OlangResult;
use olang_syntax::ast::AstArena;
use olang_syntax::ast::AttrPayload;
use olang_syntax::ast::Constant;
use olang_syntax::ast::Expr;
use olang_syntax::ast::ImplementationUnit;
use olang_syntax::ast::ModPath;
use olang_syntax::ast::QualIdent;
use olang_syntax::ast::RecordExprField;
use olang_syntax::ast::StructItem;
use olang_syntax::ast::Variance;
use olang_syntax::doc_ir::DEFAULT_FORMAT_MARGIN;
use olang_syntax::doc_ir::DEFAULT_INDENT_WIDTH;
use olang_syntax::doc_ir::DocIR;
use olang_syntax::doc_ir::DocstringFormatPolicy;
use olang_syntax::doc_ir::FormatProfile;
use olang_syntax::doc_ir::FormatStyleConfig;
use olang_syntax::doc_ir::render_doc_ir;
use olang_syntax::format::format_implementation_with_comments;
use olang_syntax::format::format_interface_with_comments;
use olang_syntax::format::format_ocaml_source_preserving_comments;
use olang_syntax::format::format_ocaml_source_with_config;
use olang_syntax::parser::parse_implementation;
use olang_syntax::parser::parse_interface;
use olang_syntax::source_map::SourceMap;
use olang_types::compiler::LowerIdent;
use olang_types::compiler::UpperIdent;
use olang_types::span::ByteOffset;
use olang_types::span::SourceSpan;
use std::path::Path;

/// Exercises `format_ocaml_source_preserving_comments` across shebangs, `.ml`/`.mli`, comments, and errors.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if comment preservation, idempotence, or error diagnostics fail.
#[test]
fn formatter_preserves_shebangs_and_comments_idempotently() -> OlangResult<()> {
    let impl_src = concat!(
        "#!/usr/bin/env ocaml\n",
        "(** Top module documentation. *)\n",
        "(* Nested (* \"*)\" {|*)|} *) comment *)\n",
        "let a = 1 + 2 (* trailing on a *)\n",
        "let b = 3 let c = (* inside c *) 4 (* trailing on c *)\n",
        "(* Footer comment *)\n",
    );
    let impl_path = Path::new("script.ml");
    let f1 = format_ocaml_source_preserving_comments(impl_path, impl_src)?;
    let f2 = format_ocaml_source_preserving_comments(impl_path, &f1)?;
    check(
        f1 == f2
            && f1.starts_with("#!/usr/bin/env ocaml\n")
            && f1.contains("(** Top module documentation. *)\n")
            && f1.contains("let a = ( + ) 1 2 (* trailing on a *)\n")
            && f1.contains("(* inside c *)")
            && f1.contains("(* trailing on c *)\n")
            && !f1.contains(";;")
            && f1.ends_with("(* Footer comment *)\n"),
        "ml formatter preserves shebang and interior/trailing comment positions idempotently without ;;",
    )?;

    let intf_src = "(** Interface doc *)\nval x : int (* x doc *)\n(* end mli *)\n";
    let intf_path = Path::new("api.mli");
    let mf1 = format_ocaml_source_preserving_comments(intf_path, intf_src)?;
    let mf2 = format_ocaml_source_preserving_comments(intf_path, &mf1)?;
    check(
        mf1 == mf2
            && mf1.contains("(** Interface doc *)\n")
            && mf1.contains("val x : int (* x doc *)\n")
            && !mf1.contains(";;")
            && mf1.ends_with("(* end mli *)\n"),
        "mli formatter preserves comments idempotently with zero ;;",
    )?;

    let empty_f = format_ocaml_source_preserving_comments(impl_path, "")?;
    let only_comments = format_ocaml_source_preserving_comments(impl_path, "(* solo *)")?;
    check(
        empty_f.is_empty() && only_comments == "(* solo *)\n",
        "empty and comment-only files format cleanly",
    )?;

    check(
        format_ocaml_source_preserving_comments(impl_path, "(* unclosed").is_err()
            && format_ocaml_source_preserving_comments(impl_path, "let = 1").is_err()
            && format_ocaml_source_preserving_comments(intf_path, "let x = 1").is_err(),
        "formatter propagates lexical and .ml/.mli syntax errors",
    )
}

/// Exercises OCaml 5.5 PPX payloads (`PStr`, `PSig`, `PTyp`, `PPat`), 8-family `[%ext]`,
/// keyword `%ext` forms, `module%ext rec`, GADT `type a.`, `with module type`, custom `.%()` ops,
/// and `(** ... *)` docstring AST attribute attachment.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on parse/unparse or AST assertion failure.
#[test]
fn ocaml55_ppx_payloads_custom_index_ops_and_docstrings_roundtrip() -> OlangResult<()> {
    let ml_src = r#"
(** Floating module doc *)

(** Value doc *)
let ( .%() ) a i = a.(i)
let ( .%()<- ) a i v = a.(i) <- v
let ( .%[] ) s i = s.[i]
let ( .%[]<- ) b i v = b.[i] <- v
let ( .%{} ) ba i = ba.{i}
let ( .%{}<- ) ba i v = ba.{i} <- v
let ( .%(;..) ) a idx = (a, idx)
let ( .%[;..]<- ) a idx v = ignore (a, idx, v)
let ( .%{;..} ) a idx = (a, idx)
let ( .!+() ) a i = a.(i)

let use_custom_idx a m_arr =
  let _ = a.M.%(1; 2) in
  a.M.%(1; 2) <- 9;
  let _ = m_arr.M.N.%[0] in
  m_arr.M.N.%[0; 1] <- 3;
  let _ = a.M.%{0; 1; 2} in
  a.M.%{0} <- 7

[%%multi_str let s1 = 1 let s2 = 2]
[%%sig_payload: val sx : int val sy : string]
[%%pat_payload? Some px when px > 0]
[%%pat_no_guard? None]

type ext_ty = [%ty_ext: int -> string]
type _ explicit_gadt =
  | GExp : type a b. a * b -> (a * b) explicit_gadt
  | GInlineExp : type a. { gx : a } -> a explicit_gadt

let pat_and_kw_exts (x [@warning "-27"]) =
  while%lwt false do () done;
  for%lwt i = 0 to 1 do ignore i done;
  let _ = assert%ext true in
  let _ = lazy%ext 42 in
  let _ = new%ext M.cls in
  let _ = object%ext method m = 1 end in
  let%ext type lt = int in
  let%ext exception LEx of int in
  let%ext open M in
  let%ext open! M in
  let%ext class lc = object end in
  let%ext class type lct = object end in
  match x with
  | ([%pat_ext? Some y] [@pat_attr]) -> y
  | _ -> 0

type%ppx_t t_ext = int
type%ppx_tn nonrec tn_ext = int
type%ppx_te exn += ExtCtor of int
external%ppx_ext c_fn : int -> int = "c_fn"
exception%ppx_ex ExPpx of int
open%ppx_op M
open%ppx_opb! M
include%ppx_inc M

module%ppx_mrec rec RecPpxA : sig val a : int end = struct let a = 1 end
  and RecPpxB : sig val b : int end = struct let b = 2 end

module ModFromExt : [%mt_ext: val k : int] = [%me_ext let k = 1]

class%ppx_cls cls_with_exts =
  object
    [@@@cls_floating "f"]
    [%%cls_field_ext 1]
    val mutable v = 0 [@@val_item_attr]
    method m = v [@@meth_item_attr]
  end
and cls_from_ext = [%ce_ext 42]

class%ppx_ct type ct_with_exts =
  object
    [@@@csig_floating]
    [%%csig_field_ext: val x : int]
    val x : int [@@csig_val_attr]
    method m : int [@@csig_meth_attr]
  end
and ct_from_ext = [%cte_ext: val x : int]

module type WithModType = S
  with module type SubS = TargetS
  and module type SubS2 := TargetS2
  and type ('a) vt = 'a M.vt = private | VA | VB of 'a
  and type rt = M.rt = { rf : int }
"#;
    verify_ml_roundtrip("ocaml55_ppx_idx.ml", ml_src)?;

    let parsed = parse_implementation(Path::new("doc_check.ml"), ml_src)?;
    verify_docstring_and_mrec_attrs(&parsed)
}

/// Verifies `ocaml.text`, `ocaml.doc`, and `module%ext rec` `AttrPayload::Structure` nodes in `parsed`.
///
/// # Arguments
/// * `parsed` - Parsed `.ml` [`ImplementationUnit`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] if any expected AST node is absent.
fn verify_docstring_and_mrec_attrs(parsed: &ImplementationUnit) -> OlangResult<()> {
    let has_floating_text = parsed.items.iter().any(|&id| {
        parsed.arena.get(id).is_ok_and(
            |n| matches!(&n.kind, StructItem::FloatingAttr(a) if a.name.as_str() == "ocaml.text"),
        )
    });
    let has_attached_doc = parsed.items.iter().any(|&id| {
        parsed
            .arena
            .get(id)
            .is_ok_and(|n| n.attrs.iter().any(|a| a.name.as_str() == "ocaml.doc"))
    });
    let has_mrec_payload = parsed.items.iter().any(|&id| {
        parsed.arena.get(id).is_ok_and(|n| {
            matches!(
                &n.kind,
                StructItem::Extension { name, payload: AttrPayload::Structure(sub) }
                    if name.as_str() == "ppx_mrec" && !sub.is_empty()
            )
        })
    });
    check(
        has_floating_text && has_attached_doc && has_mrec_payload,
        "ocaml.text, ocaml.doc, and module%ext rec PStr payload preserved in AST",
    )
}

/// Exercises OCaml 5.5 PPX extensions, `module%ext rec`, custom `.%()` ops, and docstrings in `.mli`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on parse/unparse failure.
#[test]
fn ocaml55_ppx_payloads_custom_index_ops_and_docstrings_mli_roundtrip() -> OlangResult<()> {
    let mli_src = r#"
(** Floating interface doc *)

(** Val doc *)
val ( .%() ) : 'a array -> int -> 'a
val ( .%(;..) ) : 'a array -> int array -> 'a
val%ppx_v vx : int
external%ppx_e ex_fn : int -> int = "ex_fn"
type%ppx_t tx = [%ty_e: int]
type%ppx_te exn += SigExtPpx of int
exception%ppx_exn SigExPpx
module%ppx_m SubM : [%mt_e: val z : int]
module%ppx_mt type SubMT = sig end
module%ppx_mr rec SRec1 : sig val a : int end and SRec2 : sig val b : int end
open%ppx_o M
open%ppx_ob! M
include%ppx_i S
class%ppx_c sc :
  object
    [@@@csig_float]
    [%%csig_ext]
    method m : int [@@m_attr]
  end
and sc_ext : [%cte_s: val m : int]
class%ppx_ct type sct = object end
"#;
    verify_mli_roundtrip("ocaml55_ppx_idx.mli", mli_src)
}

/// Exercises `DocIR` combinators and `FormatStyleConfig::from_ocamlformat_str` valid/error branches.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on layout or configuration failure.
#[test]
fn doc_ir_and_ocamlformat_config_covered() -> OlangResult<()> {
    let def_cfg = FormatStyleConfig::default();
    check(
        def_cfg.margin == DEFAULT_FORMAT_MARGIN && def_cfg.indent_width == DEFAULT_INDENT_WIDTH,
        "default FormatStyleConfig constants",
    )?;
    let parsed_js = FormatStyleConfig::from_ocamlformat_str(
        "# comment\n\nprofile = janestreet\nindent-width = 4\nparse-docstrings = false\nunknown-opt = foo\n",
    )?;
    let parsed_conv = FormatStyleConfig::from_ocamlformat_str(
        "profile = conventional\nmargin = 40\nindent-after-in = 2\nparse-docstrings = true\n",
    )?;
    let parsed_of = FormatStyleConfig::from_ocamlformat_str(
        "margin = 50\nprofile = janestreet\nprofile = default\nprofile = ocamlformat\n",
    )?;
    check(
        parsed_js.profile == FormatProfile::Janestreet
            && parsed_js.margin == 90
            && parsed_js.indent_width == 4
            && parsed_js.parse_docstrings == DocstringFormatPolicy::PreserveRaw
            && parsed_conv.profile == FormatProfile::Conventional
            && parsed_conv.margin == 40
            && parsed_of.profile == FormatProfile::Ocamlformat,
        ".ocamlformat valid configuration parsing",
    )?;

    for bad_cfg in [
        "missing_equals_sign",
        "profile = unknown_profile",
        "margin = abc",
        "margin = 10",
        "indent-width = xyz",
        "indent-width = 0",
        "indent-after-in = 9",
        "parse-docstrings = maybe",
    ] {
        check(
            FormatStyleConfig::from_ocamlformat_str(bad_cfg).is_err(),
            bad_cfg,
        )?;
    }
    verify_doc_ir_combinators_and_rendering(&def_cfg)
}

/// Exercises all [`DocIR`] layout combinators under wide and narrow margins.
///
/// # Arguments
/// * `def_cfg` - Default [`FormatStyleConfig`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on unexpected rendering output.
fn verify_doc_ir_combinators_and_rendering(def_cfg: &FormatStyleConfig) -> OlangResult<()> {
    let doc_tree = DocIR::concat(vec![
        DocIR::text(""),
        DocIR::group(DocIR::concat(vec![
            DocIR::text("head"),
            DocIR::IfBreak {
                broken: Box::new(DocIR::text("[B]")),
                flat: Box::new(DocIR::text("[F]")),
            },
            DocIR::SoftLine,
            DocIR::SpaceOrLine,
            DocIR::indent(2, DocIR::text("tail")),
        ])),
        DocIR::HardLine,
        DocIR::group(DocIR::concat(vec![
            DocIR::text("multi\nline"),
            DocIR::SoftLine,
            DocIR::IfBreak {
                broken: Box::new(DocIR::SoftLine),
                flat: Box::new(DocIR::SpaceOrLine),
            },
            DocIR::SpaceOrLine,
            DocIR::text("after"),
        ])),
        DocIR::LineSuffixComment(String::from("(* eof_suffix *)")),
    ]);
    let single_concat = DocIR::concat(vec![DocIR::Empty, DocIR::text("solo")]);
    let empty_concat = DocIR::concat(vec![DocIR::Empty]);
    let wide_out = render_doc_ir(&doc_tree, def_cfg);
    let narrow_cfg = FormatStyleConfig {
        margin: 24,
        indent_width: 2,
        profile: FormatProfile::Default,
        parse_docstrings: DocstringFormatPolicy::NormalizeWhitespace,
    };
    let narrow_out = render_doc_ir(
        &DocIR::group(DocIR::concat(vec![
            DocIR::text("alpha_beta_gamma"),
            DocIR::SpaceOrLine,
            DocIR::text("delta_epsilon_zeta"),
        ])),
        &narrow_cfg,
    );
    let edge_doc = DocIR::concat(vec![
        DocIR::LineSuffixComment(String::from("(* col0_suffix *)")),
        DocIR::HardLine,
        DocIR::LineSuffixComment(String::from("(* after_nl_suffix *)")),
        DocIR::HardLine,
        DocIR::text("x"),
        DocIR::LineSuffixComment(String::from("(* pre_group_suffix *)")),
        DocIR::group(DocIR::text("y")),
        DocIR::HardLine,
        DocIR::group(DocIR::text("a")),
        DocIR::IfBreak {
            broken: Box::new(DocIR::SoftLine),
            flat: Box::new(DocIR::Empty),
        },
        DocIR::text("trailing   "),
    ]);
    let edge_out = render_doc_ir(&edge_doc, def_cfg);
    let eof_nl_out = render_doc_ir(
        &DocIR::LineSuffixComment(String::from("(* solo_eof *)")),
        def_cfg,
    );
    let eof_after_nl_out = render_doc_ir(
        &DocIR::concat(vec![
            DocIR::text("x"),
            DocIR::HardLine,
            DocIR::LineSuffixComment(String::from("(* nl_eof *)")),
        ]),
        def_cfg,
    );
    check(
        single_concat == DocIR::Text(String::from("solo"))
            && empty_concat == DocIR::Empty
            && wide_out.contains("head[F] tail")
            && wide_out.contains("(* eof_suffix *)")
            && narrow_out.contains('\n')
            && !edge_out.ends_with(' ')
            && eof_nl_out == "(* solo_eof *)"
            && eof_after_nl_out.ends_with("(* nl_eof *)"),
        "DocIR combinators and flat/break rendering",
    )
}

/// Exercises `[@@@ocamlformat "disable"]`, width-driven breaking, and interior comment attachment.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on layout or idempotence failure.
#[test]
fn formatter_width_aware_interior_comments_and_disable_regions_covered() -> OlangResult<()> {
    let narrow_cfg = FormatStyleConfig {
        margin: 24,
        indent_width: 2,
        profile: FormatProfile::Default,
        parse_docstrings: DocstringFormatPolicy::NormalizeWhitespace,
    };

    let rich_ml = r#"
(** Multi-line docstring with trailing spaces   
    second line   *)
(**)
[@@@other_attr "ok"]
[@@@ocamlformat]
[@@@ocamlformat 42]
[@@@ocamlformat "other"]

type 'a box_v =
  (* lead ctor A *)
  | BoxA (* after BoxA *)
  | BoxB of 'a (* after BoxB *)

and rec_t = {
  (* lead field f1 *)
  f1 : int; (* after f1 *)
  f2 : string (* after f2 *)
  (* dangling in record decl *)
}

and priv_v = private | PA | PB
and constrained_v = 'a list constraint 'a = int

module SubM : sig
  (* inside sig *)
  val x : int
  type st = A | B
  module Inner : sig end
  module type InnerS = sig val y : int end
  class virtual c_sig : object (* empty class sig comment *) end
  class ['a] c_param : object method m : 'a end
  class type ct_sig = object method m : int (* after m *) end
  class type ['a] ct_param = object method m : 'a end
end = struct
  (* inside struct *)
  let x = 1
  type st = A | B
  module Inner = struct end
  module FunUnit = functor () -> (struct end : sig end)
  module Alias = Inner
  module type InnerS = sig val y : int end
end
"#;
    let ml_path = Path::new("rich_fmt_mods.ml");
    let f1 = format_ocaml_source_with_config(ml_path, rich_ml, &narrow_cfg)?;
    let f2 = format_ocaml_source_with_config(ml_path, &f1, &narrow_cfg)?;
    check(
        f1 == f2 && f1.contains("(* inside struct *)"),
        "module/type interior comments",
    )?;
    verify_formatter_expr_comments_and_disable(&narrow_cfg)
}

/// Exercises expression-level interior comments and `[@@@ocamlformat "disable"]` verbatim spans.
///
/// # Arguments
/// * `narrow_cfg` - Narrow-margin [`FormatStyleConfig`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on formatting or idempotence failure.
fn verify_formatter_expr_comments_and_disable(narrow_cfg: &FormatStyleConfig) -> OlangResult<()> {
    let expr_ml = r#"
let complex_fn arg1 arg2 =
  (* inside let body *)
  let rec helper n =
    if n <= 0 then
      if n = 0 then 0
    else
      helper (n - 1)
  and second_helper m = m + 1 in
  let module LocalM = struct let k = 1 end in
  let open LocalM in
  let open! LocalM in
  let type local_alias = int in
  let r = {
    (* before f1 *)
    f1 = 10; (* trailing f1 *)
    f2 = "hi"
    (* dangling in record expr *)
  } in
  let r2 = { r with f1 = 20 } in
  let pun = 1 in
  let _ = { pun } in
  let arr_empty = [| (* inside empty array *) |] in
  let iarr_empty = [|: (* inside empty iarray *) :|] in
  let arr_vals = [| (let z = 1 in z); 2 |] in
  let tup_long = (arg1, ~lbl_alpha:arg2, (1 + 2), [| 3 |]) in
  let obj_empty = object (* inside empty obj *) end in
  let obj_self = object (self) method m = 1 (* inside obj *) end in
  let obj_typed = object (self : 'a) method m = 2 end in
  (if arg1 > 0 then () else ());
  let matched =
    match tup_long with
    (* before arm 1 *)
    | (0, ~lbl_alpha:b, _, _) when (match b with | 0 -> true | _ -> false) ->
      (* inside arm 1 *)
      (try helper b with | _ -> 0) (* trailing arm 1 *)
    | (n, ~lbl_alpha:b, _, _) ->
      if n > 10 then
        match b with | 0 -> 1 | k -> k
      else
        0
  in
  let fn_cases = function | None -> 0 | Some v -> v in
  ignore (r2, arr_empty, iarr_empty, arr_vals, obj_empty, obj_self, obj_typed, matched, fn_cases);
  second_helper (arg1 + arg2 + k)

;;
complex_fn 1 2

[@@@ocamlformat "disable"]
let   unformatted_keep   =   1   +   2  (* verbatim comment *)
[@@@ocamlformat "enable"]

let after_enable = 3

[@@@ocamlformat "disable"]
let   unformatted_to_eof   =   4   +   5
"#;
    let ml_path = Path::new("rich_fmt.ml");
    let f1 = format_ocaml_source_with_config(ml_path, expr_ml, narrow_cfg)?;
    let f2 = format_ocaml_source_with_config(ml_path, &f1, narrow_cfg)?;
    check(
        f1 == f2
            && f1.contains("let   unformatted_keep   =   1   +   2  (* verbatim comment *)")
            && f1.contains("let   unformatted_to_eof   =   4   +   5")
            && f1.contains("(* inside let body *)")
            && f1.contains("(* inside arm 1 *)")
            && f1.contains("(* inside empty array *)")
            && f1.contains("(* inside empty obj *)"),
        "width-aware formatter preserves disabled regions and all interior comments idempotently",
    )
}

/// Exercises `.mli` class/module/type formatting, nested module docstrings, and remaining AST/formatter branches.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on formatting, parsing, or idempotence failure.
#[test]
fn formatter_mli_classes_nested_docstrings_and_edge_branches_covered() -> OlangResult<()> {
    let raw_cfg = FormatStyleConfig {
        margin: 80,
        indent_width: 2,
        profile: FormatProfile::Default,
        parse_docstrings: DocstringFormatPolicy::PreserveRaw,
    };
    let mli_src = r"
(*** Banner comment ***)
(** Raw docstring   
    preserved   *)
type t = A | B
type nonrec nt = orig = { a : int }
module Sub : sig
  (** Nested sig doc *)
  val z : int (** Same-line sig doc *)
  (** Trailing nested sig doc *)
end
module _ : sig end
module SubPath : S
module FunMod (X : S) : sig end
module type SubT = sig
  (** Nested modtype doc *)
  val k : int
end
module type lower_mt = sig end
class virtual vc : object
  val x : int
  method m : int (* after m *)
end
and c2 : object (* empty csig *) end
and c3 : object end
and c_attr : object end [@@c_a]
and c_self : object ('s) end
class ['a] pc : [%ty_ext: 'a] -> object method m : 'a end
class type ct1 = object val x : int method y : int end
and ['a] ct2 = object method z : 'a end
val (* inside val *) v : int
module type RebindS1 = S with type vt = M.vt = VA | VB of int and type st = M.st = Solo
(** Trailing mli doc *)
";
    let mli_path = Path::new("rich_fmt.mli");
    let mf1 = format_ocaml_source_with_config(mli_path, mli_src, &raw_cfg)?;
    let mf2 = format_ocaml_source_with_config(mli_path, &mf1, &raw_cfg)?;
    let _ = parse_interface(mli_path, mli_src)?;
    let c_only_mli = format_ocaml_source_preserving_comments(
        Path::new("comments_only.mli"),
        "(* mli c1 *)\n(* mli c2 *)",
    )?;
    check(
        mf1 == mf2 && c_only_mli == "(* mli c1 *)\n(* mli c2 *)\n",
        "rich .mli formatter and nested sig docstrings",
    )?;
    verify_extra_ml_edge_branches(&raw_cfg)
}

/// Exercises remaining `.ml` custom-index, pattern, docstring, and pre-parsed formatter entrypoints.
///
/// # Arguments
/// * `raw_cfg` - [`FormatStyleConfig`] with `PreserveRaw`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on parse or format failure.
fn verify_extra_ml_edge_branches(raw_cfg: &FormatStyleConfig) -> OlangResult<()> {
    let ml_src = r#"
(*** Banner ***)
(**   *)
let ( .() ) a i = a.M.(i)
[%%attr_item let x = 1 [@@on_x]]
[%%attr_eval 1 + 2 [@@on_eval]]
type nonrec nrec_t = orig = { nf : int }
(* before type *)
and second_t = A | B
module _ = struct end
module DocSub = struct
  (** Submodule doc *)
  let sx = 1 (** Same-line struct doc *)
  (** Trailing submodule doc *)
end
module BindAlias : S with type a = M.a = OtherMod
module BindDot : S with type a = M.a = OtherMod.Sub
module BindRebind : S with type t = M.t = Solo = OtherMod
let edge_exprs v =
  let f = fun x : int -> x in
  let r = { M.N.field = 1 } in
  let arr = [| 1 (* inside non-empty arr *) |] in
  let obj1 = object (self) end in
  let obj2 = object ((self : 'a)) end in
  let obj3 = object ((self : 'a) [@self_attr]) end in
  (let seq_lhs = 1 in ignore seq_lhs);
  (if true then () else ());
  match v with
  | None [@nullary_attr] -> 0
  | Some y [@cons_attr] -> f y
  | lazy%ppx_lz (Some z) -> z
  | _ -> (ignore (r, arr, obj1, obj2, obj3); 0)
(* lead before disable *)
[@@@ocamlformat "disable"]
let d1 = 1
[@@@other_inside]
[@@@ocamlformat "enable"]
(* comment after enable *)
let d2 = 2
(** Trailing ml doc *)
"#;
    let ml_path = Path::new("extra_edges.ml");
    verify_ml_roundtrip("extra_edges.ml", ml_src)?;
    let f1 = format_ocaml_source_with_config(ml_path, ml_src, raw_cfg)?;
    let f2 = format_ocaml_source_with_config(ml_path, &f1, raw_cfg)?;
    let prep_ml = parse_implementation(ml_path, "[@@@ocamlformat \"disable\"]\nlet a = 1\n")?;
    let prep_mli = parse_interface(Path::new("p.mli"), "val a : int\n")?;
    let sm = SourceMap::new(ml_path, "");
    let direct_ml = format_implementation_with_comments(Some("#!/bin/sh"), &prep_ml, &[], &sm)?;
    let direct_mli = format_interface_with_comments(Some("#!/bin/sh"), &prep_mli, &[], &sm)?;
    let mut synth_arena = AstArena::new();
    let sp = SourceSpan::from_ordered(ByteOffset::new(0), 0);
    let unit_e = synth_arena.alloc(Expr::Constant(Constant::Unit), sp);
    let rec_e = synth_arena.alloc(
        Expr::Record {
            base: None,
            fields: vec![RecordExprField {
                field: QualIdent {
                    module_path: Some(ModPath::Apply(
                        Box::new(ModPath::Ident(UpperIdent::new("F")?)),
                        Box::new(ModPath::Ident(UpperIdent::new("A")?)),
                    )),
                    name: LowerIdent::new("f")?,
                },
                value: Some(unit_e),
            }],
        },
        sp,
    );
    let eval_item = synth_arena.alloc(StructItem::Eval(rec_e), sp);
    let synth_unit = ImplementationUnit {
        arena: synth_arena,
        items: vec![eval_item],
    };
    let synth_fmt = format_implementation_with_comments(None, &synth_unit, &[], &sm)?;
    check(
        f1 == f2
            && direct_ml.starts_with("#!/bin/sh\n")
            && direct_mli.starts_with("#!/bin/sh\n")
            && synth_fmt.contains("F(A).f"),
        "extra .ml edge branches and direct pre-parsed formatters",
    )
}

/// Covers OCaml 5.5 bivariant (`+-`, `+-!`, `!+-`, `-+`, `-+!`) type parameters and `| ()` unit constructors.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if any roundtrip or trait assertion fails.
#[test]
fn bivariant_type_params_and_unit_ctor_roundtrip() -> OlangResult<()> {
    check_enum_traits(
        Variance::Bivariant,
        Variance::Invariant,
        "Variance::Bivariant",
    )?;
    let ml_src = r"
type +-'a b1
type +- !'a b2
type +-!'a b3
type ! +-'a b4
type !+-'a b5
type -+'a b6
type -+!'a b7
type fake_unit = | ()
type fake_unit2 = ()
type 'a my_list = [] | ( :: ) of 'a * 'a my_list
type 'a cons_first = ( :: ) of 'a * 'a cons_first | []
type ('a, 'b) p_args = [] : ('a, 'a) p_args | ( :: ) : 'a * ('b, 'c) p_args -> ('a -> 'b, 'c) p_args
type poly_manifest = [ `Tag ]
type 'a open_empty_pv = [> ] as 'a
type paren_manifest = (int * int)
";
    verify_ml_roundtrip("bivariant_and_unit.ml", ml_src)?;
    for (name, bad_src) in [
        ("bad_unit_ctor.ml", "type bad = | (int\n"),
        ("bad_cons_ctor1.ml", "type bad = | ( :: int\n"),
        ("bad_cons_ctor2.ml", "type bad = ( :: int\n"),
        ("bad_nil_ctor.ml", "type bad = | [int\n"),
    ] {
        let bad = parse_implementation(Path::new(name), bad_src);
        check(
            bad.is_err(),
            "malformed special constructor syntax must fail",
        )?;
    }
    Ok(())
}
