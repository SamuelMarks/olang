// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! End-to-end semantic/MLIR deriving tests, fast paths, and synthetic `AstArena` branch coverage.

use olang_error::OlangError;
use olang_error::OlangResult;
use olang_fc1::Fc1Command;
use olang_fc1::Fc1Execution;
use olang_fc1::PpxSyntaxKind;
use olang_fc1::deriving::DeriverKind;
use olang_fc1::deriving::SourceTextEdit;
use olang_fc1::deriving::apply_source_text_edits;
use olang_fc1::deriving::collect_impl_deriving_edits;
use olang_fc1::deriving::collect_intf_deriving_edits;
use olang_fc1::deriving::sanitize_cookie_ident;
use olang_fc1::execute_fc1;
use olang_fc1::execute_fc1_with_ports;
use olang_fc1::expand_builtin_deriving;
use olang_mlir::MeliorBackend;
use olang_ports::fs::FsPort;
use olang_ports::fs::InMemoryFs;
use olang_ports::process::OSProcessRunner;
use olang_syntax::ast::AstArena;
use olang_syntax::ast::AttrPayload;
use olang_syntax::ast::AttrStyle;
use olang_syntax::ast::Attribute;
use olang_syntax::ast::ClosedFlag;
use olang_syntax::ast::ImplementationUnit;
use olang_syntax::ast::InjectivityFlag;
use olang_syntax::ast::InterfaceUnit;
use olang_syntax::ast::ModExpr;
use olang_syntax::ast::ModType;
use olang_syntax::ast::MutableFlag;
use olang_syntax::ast::ParamLabel;
use olang_syntax::ast::PolyVariantField;
use olang_syntax::ast::PolyVariantKind;
use olang_syntax::ast::PrivateFlag;
use olang_syntax::ast::QualIdent;
use olang_syntax::ast::RecordFieldDecl;
use olang_syntax::ast::SigItem;
use olang_syntax::ast::StructItem;
use olang_syntax::ast::TypeDecl;
use olang_syntax::ast::TypeDeclKind;
use olang_syntax::ast::TypeExpr;
use olang_syntax::ast::Variance;
use olang_syntax::parser::parse_implementation_with_source_map;
use olang_syntax::parser::parse_interface_with_source_map;
use olang_syntax::source_map::SourceMap;
use olang_types::compiler::AttrName;
use olang_types::compiler::ExprId;
use olang_types::compiler::ExternalTypeTag;
use olang_types::compiler::LowerIdent;
use olang_types::compiler::ModExprId;
use olang_types::compiler::ModTypeId;
use olang_types::compiler::SigItemId;
use olang_types::compiler::StructItemId;
use olang_types::compiler::TypeExprId;
use olang_types::compiler::UpperIdent;
use olang_types::span::ByteOffset;
use olang_types::span::SourceSpan;
use std::path::Path;

/// Non-panicking boolean assertion helper for `fc1_deriving_and_ppx`.
///
/// # Arguments
/// * `cond` - Condition expected to evaluate to `true`.
/// * `msg` - Diagnostic message reported when `cond` is `false`.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `cond` is `false`.
pub(super) fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "fc1_deriving_and_ppx",
            message: msg.to_owned(),
        })
    }
}

/// Generic `Clone` helper avoiding `clippy::clone_on_copy` in trait-coverage assertions.
///
/// # Arguments
/// * `val` - Value to clone.
///
/// # Returns
/// Cloned `T` instance.
pub(super) fn clone_val<T: Clone>(val: &T) -> T {
    val.clone()
}

/// Compiles lightweight self-contained `Stdlib` `.mli` units into `/stdlib_inc/*.ocmi` inside `fs`.
///
/// # Arguments
/// * `fs` - Destination [`InMemoryFs`] receiving `.mli` sources and compiled `.ocmi` artifacts.
///
/// # Errors
/// Returns [`OlangError`] if any interface fails `-emit-cmi`.
pub(super) fn populate_stdlib_ocmis_for_deriving(fs: &InMemoryFs) -> OlangResult<()> {
    let units: &[(&str, &str)] = &[
        (
            "camlinternalFormatBasics",
            "type ('a, 'b, 'c, 'd, 'e, 'f) format6\n",
        ),
        ("stdlib", "type nonrec 'a option = 'a option\n"),
        ("option", "type +'a t = 'a option\n"),
        ("int32", "val to_string : int32 -> string\n"),
        ("int64", "val to_string : int64 -> string\n"),
        ("nativeint", "val to_string : nativeint -> string\n"),
        (
            "char",
            "val code : char -> int\nval escaped : char -> string\n",
        ),
        (
            "bytes",
            "val of_string : string -> bytes\nval to_string : bytes -> string\n",
        ),
        (
            "string",
            "val length : string -> int\nval get : string -> int -> char\nval make : int -> char -> string\nval concat : string -> string list -> string\nval escaped : string -> string\n",
        ),
        (
            "float",
            "val infinity : float\nval neg_infinity : float\nval compare : float -> float -> int\nval to_string : float -> string\n",
        ),
        (
            "buffer",
            "type t\nval create : int -> t\nval add_char : t -> char -> unit\nval add_string : t -> string -> unit\nval contents : t -> string\n",
        ),
        (
            "printf",
            "type ('a, 'b, 'c, 'd) format4 = ('a, 'b, 'c, 'c, 'c, 'd) CamlinternalFormatBasics.format6\ntype ('a, 'b, 'c) format = ('a, 'b, 'c, 'c) format4\nval sprintf : ('a, unit, string) format -> 'a\n",
        ),
        (
            "format",
            "type formatter\ntype ('a, 'b, 'c, 'd) format4 = ('a, 'b, 'c, 'c, 'c, 'd) CamlinternalFormatBasics.format6\nval pp_print_int : formatter -> int -> unit\nval pp_print_float : formatter -> float -> unit\nval pp_print_bool : formatter -> bool -> unit\nval pp_print_string : formatter -> string -> unit\nval asprintf : ('a, formatter, unit, string) format4 -> 'a\n",
        ),
        ("hashtbl", "val hash : 'a -> int\n"),
    ];
    for &(stem, src) in units {
        let mli = format!("/stdlib_inc/{stem}.mli");
        let ocmi = format!("/stdlib_inc/{stem}.ocmi");
        fs.write_bytes(Path::new(&mli), src.as_bytes())?;
        let cmd = Fc1Command::parse(&[
            String::from("-I"),
            String::from("/stdlib_inc"),
            String::from("-emit-cmi"),
            String::from("-o"),
            ocmi,
            mli,
        ])?;
        let _ = execute_fc1(&cmd, fs)?;
    }
    Ok(())
}

/// Type-checks `intf_src` (`-emit-cmi`) and lowers `impl_src` (`-emit-llvm-dialect`) with zero warnings.
///
/// # Arguments
/// * `fs` - [`InMemoryFs`] pre-populated via [`populate_stdlib_ocmis_for_deriving`].
/// * `stem` - Unit stem under `/work/<stem>.{mli,ml}`.
/// * `intf_src` - `.mli` interface source containing `[@@deriving ...]`.
/// * `impl_src` - `.ml` implementation source containing `[@@deriving ...]`.
///
/// # Returns
/// Pair `(intf_exec, impl_exec)` of [`Fc1Execution`] outputs.
///
/// # Errors
/// Returns [`OlangError`] on expansion, typechecking, warning, or MLIR lowering failure.
pub(super) fn compile_derived_pair_to_llvm_dialect(
    fs: &InMemoryFs,
    stem: &str,
    intf_src: &str,
    impl_src: &str,
) -> OlangResult<(Fc1Execution, Fc1Execution)> {
    let intf_path = format!("/work/{stem}.mli");
    let ocmi_path = format!("/stdlib_inc/{stem}.ocmi");
    let impl_path = format!("/work/{stem}.ml");
    fs.write_bytes(Path::new(&intf_path), intf_src.as_bytes())?;
    fs.write_bytes(Path::new(&impl_path), impl_src.as_bytes())?;

    let mut be = MeliorBackend::new();
    let cmd_intf = Fc1Command::parse(&[
        String::from("-I"),
        String::from("/stdlib_inc"),
        String::from("-emit-cmi"),
        String::from("-o"),
        ocmi_path.clone(),
        intf_path,
    ])?;
    let intf_exec = execute_fc1_with_ports(&cmd_intf, fs, &OSProcessRunner, &mut be)?;
    check(
        fs.exists(Path::new(&ocmi_path)) && intf_exec.stderr.is_empty(),
        "derived .mli emitted .ocmi with zero warnings",
    )?;

    let cmd_impl = Fc1Command::parse(&[
        String::from("-I"),
        String::from("/stdlib_inc"),
        String::from("-emit-llvm-dialect"),
        impl_path,
    ])?;
    let impl_exec = execute_fc1_with_ports(&cmd_impl, fs, &OSProcessRunner, &mut be)?;
    check(
        impl_exec.stdout.contains("llvm.func") && impl_exec.stderr.is_empty(),
        &format!(
            "derived .ml lowered to MLIR llvm dialect with zero warnings, got stderr: {}",
            impl_exec.stderr
        ),
    )?;
    Ok((intf_exec, impl_exec))
}

/// Verifies ADTs, inline records, GADTs, `[@@deriving make]`, polymorphic variants, and mutually recursive groups.
///
/// # Errors
/// Returns [`OlangError`] if deriving, typechecking, or MLIR lowering fails.
#[test]
fn builtin_deriving_adts_gadts_records_make_and_poly_variants_typecheck_and_lower()
-> OlangResult<()> {
    let fs = InMemoryFs::new();
    populate_stdlib_ocmis_for_deriving(&fs)?;

    let intf_src = build_complex_shapes_mli();
    let impl_src = build_complex_shapes_ml();
    let (intf_exec, _) =
        compile_derived_pair_to_llvm_dialect(&fs, "shapes_suite", &intf_src, &impl_src)?;
    check(
        intf_exec.stdout.contains("val make_cfg :")
            && intf_exec.stdout.contains("val make_strict_rec :")
            && intf_exec.stdout.contains("val compare_expr :")
            && intf_exec.stdout.contains("val yojson_of_forest :"),
        "expected ADT, GADT, make, and recursive group signatures",
    )
}

/// Returns the `.mli` interface source for [`builtin_deriving_adts_gadts_records_make_and_poly_variants_typecheck_and_lower`].
///
/// # Returns
/// Multi-line `.mli` source text.
fn build_complex_shapes_mli() -> String {
    String::from(
        r"
module Sub : sig
  type t = SubVal of int [@@deriving show, eq, ord, hash, sexp_of_lite, yojson_of_lite]
  type 'a wrap = Wrap of 'a [@@deriving show, eq, ord, hash, sexp_of_lite, yojson_of_lite]
  type ('a, 'b) pair = Pair of 'a * 'b [@@deriving show, eq, ord, hash, sexp_of_lite, yojson_of_lite]
  type pv = [ `SubA | `SubB of int ] [@@deriving show, eq, ord, hash, sexp_of_lite, yojson_of_lite]
end

type single_ctor = Only of int [@@deriving show, eq, ord, hash, sexp_of_lite, yojson_of_lite]

type ('p1, _, _) clash_names = ClashNames of 'p1
[@@deriving show, eq, ord, hash, sexp_of_lite, yojson_of_lite]

type ('a, 'b) rich_adt =
  | Empty
  | One of 'a Sub.wrap
  | Many of Sub.t * ('a, 'b) Sub.pair
  | Inline of { mutable count : int; label : string }
[@@deriving show, eq, ord, hash, sexp_of_lite, yojson_of_lite]

type mono_gadt =
  | MonoA : mono_gadt
  | MonoB : int -> mono_gadt
[@@deriving show, eq, ord, hash, sexp_of_lite, yojson_of_lite]

type 'a poly_box = [ `Boxed ] [@@deriving show, eq, ord, hash, sexp_of_lite, yojson_of_lite]
type base_pv = [ `Alpha | `Beta of string ] [@@deriving show, eq, ord, hash, sexp_of_lite, yojson_of_lite]

type ('a, 'b) eq_wit =
  | Refl : 'x -> ('x, 'x) eq_wit
[@@deriving show, eq, ord, hash, sexp_of_lite, yojson_of_lite]

type 'a expr =
  | LitInt : int -> int expr
  | RecLit : { v : int } -> int expr
  | Dup : 'x * 'x -> ('x * 'x) expr
  | Add : int expr * int expr -> int expr
  | RichEx : Sub.t * 'e list * int * 'e * [ `Empty | `One of 'e | base_pv ] * ('e -> 'e) * 'b -> 'b expr
[@@deriving show, eq, ord, hash, sexp_of_lite, yojson_of_lite]

type cfg = {
  host : string;
  mutable port : int;
  tag : string option;
  sopt : int Stdlib.option;
  oopt : bool Option.t;
  explicit_opt : string option;
  fn_hook : int -> int;
  coords : int * int;
} [@@deriving show, eq, ord, hash, make, sexp_of_lite, yojson_of_lite]

type strict_rec = { a : int; b : string } [@@deriving make]
type nonrec only_make = { k : int } [@@deriving make]

type ext_pv = [ base_pv | Sub.pv | `Gamma ] [@@deriving show, eq, ord, hash, sexp_of_lite, yojson_of_lite]
type 'a open_pv = [> `OpenA | `OpenB of int ] as 'a [@@deriving show, eq, ord, hash, sexp_of_lite, yojson_of_lite]
type empty_pv = [ ] [@@deriving show, eq, ord, hash, sexp_of_lite, yojson_of_lite]

type tree = Leaf of int | Node of forest
and forest = Nil | Cons of tree * forest
[@@deriving show, eq, ord, hash, sexp_of_lite, yojson_of_lite]
",
    )
}

/// Returns the `.ml` implementation source for [`builtin_deriving_adts_gadts_records_make_and_poly_variants_typecheck_and_lower`].
///
/// # Returns
/// Multi-line `.ml` source text.
fn build_complex_shapes_ml() -> String {
    String::from(
        r#"
module Sub = struct
  type t = SubVal of int [@@deriving show, eq, ord, hash, sexp_of_lite, yojson_of_lite]
  type 'a wrap = Wrap of 'a [@@deriving show, eq, ord, hash, sexp_of_lite, yojson_of_lite]
  type ('a, 'b) pair = Pair of 'a * 'b [@@deriving show, eq, ord, hash, sexp_of_lite, yojson_of_lite]
  type pv = [ `SubA | `SubB of int ] [@@deriving show, eq, ord, hash, sexp_of_lite, yojson_of_lite]
end

type single_ctor = Only of int [@@deriving show, eq, ord, hash, sexp_of_lite, yojson_of_lite]

type ('p1, _, _) clash_names = ClashNames of 'p1
[@@deriving show, eq, ord, hash, sexp_of_lite, yojson_of_lite]

type ('a, 'b) rich_adt =
  | Empty
  | One of 'a Sub.wrap
  | Many of Sub.t * ('a, 'b) Sub.pair
  | Inline of { mutable count : int; label : string }
[@@deriving show, eq, ord, hash, sexp_of_lite, yojson_of_lite]

type mono_gadt =
  | MonoA : mono_gadt
  | MonoB : int -> mono_gadt
[@@deriving show, eq, ord, hash, sexp_of_lite, yojson_of_lite]

type 'a poly_box = [ `Boxed ] [@@deriving show, eq, ord, hash, sexp_of_lite, yojson_of_lite]
type base_pv = [ `Alpha | `Beta of string ] [@@deriving show, eq, ord, hash, sexp_of_lite, yojson_of_lite]

type ('a, 'b) eq_wit =
  | Refl : 'x -> ('x, 'x) eq_wit
[@@deriving show, eq, ord, hash, sexp_of_lite, yojson_of_lite]

type 'a expr =
  | LitInt : int -> int expr
  | RecLit : { v : int } -> int expr
  | Dup : 'x * 'x -> ('x * 'x) expr
  | Add : int expr * int expr -> int expr
  | RichEx : Sub.t * 'e list * int * 'e * [ `Empty | `One of 'e | base_pv ] * ('e -> 'e) * 'b -> 'b expr
[@@deriving show, eq, ord, hash, sexp_of_lite, yojson_of_lite]

type cfg = {
  host : string;
  mutable port : int [@default 8080];
  tag : string option;
  sopt : int Stdlib.option;
  oopt : bool Option.t;
  explicit_opt : string option [@@ocaml.default Some "hi"];
  fn_hook : int -> int [@default fun x -> x];
  coords : int * int [@default (1, 2)];
} [@@deriving show, eq, ord, hash, make, sexp_of_lite, yojson_of_lite]

type strict_rec = { a : int [@custom_note]; b : string } [@@deriving make]
type nonrec only_make = { k : int } [@@deriving make]

type ext_pv = [ base_pv | Sub.pv | `Gamma ] [@@deriving show, eq, ord, hash, sexp_of_lite, yojson_of_lite]
type 'a open_pv = [> `OpenA | `OpenB of int ] as 'a [@@deriving show, eq, ord, hash, sexp_of_lite, yojson_of_lite]
type empty_pv = [ ] [@@deriving show, eq, ord, hash, sexp_of_lite, yojson_of_lite]

type tree = Leaf of int | Node of forest
and forest = Nil | Cons of tree * forest
[@@deriving show, eq, ord, hash, sexp_of_lite, yojson_of_lite]

type left_only = LeftA [@@deriving show]
and right_plain = RightB

let built_cfg = make_cfg ~host:"localhost" ()
let built_strict = make_strict_rec ~a:1 ~b:"two"
let _ = (show_left_only LeftA, RightB, built_cfg, built_strict, make_only_make ~k:9)
"#,
    )
}

/// Covers fast paths, cookie preambles, error diagnostics, and synthetic arena branches in `deriving.rs`.
///
/// # Errors
/// Returns [`OlangError`] if any expected branch behaves unexpectedly.
#[test]
fn builtin_deriving_fast_paths_errors_and_synthetic_arena_branches_covered() -> OlangResult<()> {
    let dk = DeriverKind::Show;
    let ed_a = SourceTextEdit {
        start: 4,
        end: 5,
        replacement: String::from("two"),
    };
    let ed_b = SourceTextEdit {
        start: 0,
        end: 3,
        replacement: String::from("let"),
    };
    check(
        DeriverKind::from_ident("show") == Some(DeriverKind::Show)
            && DeriverKind::from_ident("eq") == Some(DeriverKind::Equal)
            && DeriverKind::from_ident("equal") == Some(DeriverKind::Equal)
            && DeriverKind::from_ident("ord") == Some(DeriverKind::Compare)
            && DeriverKind::from_ident("compare") == Some(DeriverKind::Compare)
            && DeriverKind::from_ident("hash") == Some(DeriverKind::Hash)
            && DeriverKind::from_ident("make") == Some(DeriverKind::Make)
            && DeriverKind::from_ident("sexp_of_lite") == Some(DeriverKind::SexpOfLite)
            && DeriverKind::from_ident("sexp_of") == Some(DeriverKind::SexpOfLite)
            && DeriverKind::from_ident("yojson_of_lite") == Some(DeriverKind::YojsonOfLite)
            && DeriverKind::from_ident("yojson_of") == Some(DeriverKind::YojsonOfLite)
            && DeriverKind::from_ident("unknown").is_none()
            && dk == clone_val(&dk)
            && dk < DeriverKind::YojsonOfLite
            && ed_a == clone_val(&ed_a)
            && !format!("{dk:?}{ed_a:?}").is_empty()
            && apply_source_text_edits("abc", &[]) == "abc"
            && apply_source_text_edits("val x", &[ed_a, ed_b]) == "let two"
            && sanitize_cookie_ident("library-name.v1") == "library_name_v1",
        "DeriverKind, SourceTextEdit, and sanitize_cookie_ident basics",
    )?;

    exercise_deriving_fast_paths_and_syntax_errors()?;
    exercise_synthetic_arena_deriving_branches()
}

/// Exercises `expand_builtin_deriving` fast paths, cookie preambles, and malformed input rejections.
///
/// # Errors
/// Returns [`OlangError`] on unexpected success or failure.
fn exercise_deriving_fast_paths_and_syntax_errors() -> OlangResult<()> {
    let f_ml = Path::new("fast.ml");
    let f_mli = Path::new("fast.mli");
    check(
        expand_builtin_deriving(f_ml, PpxSyntaxKind::Implementation, "let x = 1", &[])?
            == "let x = 1"
            && expand_builtin_deriving(
                f_ml,
                PpxSyntaxKind::Implementation,
                "(* deriving *) let x = 1",
                &[],
            )? == "(* deriving *) let x = 1"
            && expand_builtin_deriving(
                f_ml,
                PpxSyntaxKind::Implementation,
                "type t = A [@@deriving]",
                &[],
            )? == "type t = A ",
        "fast paths and empty [@@deriving] attribute",
    )?;

    let cookies = [(String::from("lib\"\\name"), String::from("\"my_lib\""))];
    let impl_cookie =
        expand_builtin_deriving(f_ml, PpxSyntaxKind::Implementation, "let x = 1", &cookies)?;
    let intf_cookie =
        expand_builtin_deriving(f_mli, PpxSyntaxKind::Interface, "val x : int", &cookies)?;
    check(
        impl_cookie.contains("let __olang_ppx_cookie_lib__name = (\"my_lib\")")
            && intf_cookie.contains("[@@@olang.cookie (\"lib\\\"\\\\name\", (\"my_lib\"))]"),
        "cookie preamble emitted in .ml and .mli",
    )?;

    let ignored_third_party = expand_builtin_deriving(
        f_ml,
        PpxSyntaxKind::Implementation,
        "type t = A [@@deriving bogus]",
        &[],
    )?;
    let mixed_third_party = expand_builtin_deriving(
        f_ml,
        PpxSyntaxKind::Implementation,
        "type t = A [@@deriving show, bogus]",
        &[],
    )?;
    check(
        ignored_third_party == "type t = A " && mixed_third_party.contains("let show "),
        "unrecognized third-party [@@deriving] plugins ignored without rejecting built-ins",
    )?;

    let bad_ml_cases = [
        "# 0 \"bad.ml\"\n(* deriving *)",
        "type = (* deriving *)",
        "type t = A [@@deriving 42]",
        "type t = A [@@deriving M.show]",
        "type t = A [@@deriving ( + )]",
        "type t = A [@@deriving: int]",
        "type r = { x : int [@default] } [@@deriving make]",
        "type v = C of { x : int [@default] } [@@deriving show]",
        "type v = A [@@deriving make]",
        "type abs [@@deriving show]",
        "type ext = .. [@@deriving show]",
    ];
    for src in bad_ml_cases {
        check(
            expand_builtin_deriving(f_ml, PpxSyntaxKind::Implementation, src, &[]).is_err(),
            "invalid .ml deriving rejected",
        )?;
    }
    for bad_mli in ["val : (* deriving *)", "type v = A [@@deriving make]"] {
        check(
            expand_builtin_deriving(f_mli, PpxSyntaxKind::Interface, bad_mli, &[]).is_err(),
            "invalid .mli deriving rejected",
        )?;
    }
    let bad_cookie = [(String::from("k"), String::from("let ="))];
    check(
        expand_builtin_deriving(
            f_ml,
            PpxSyntaxKind::Implementation,
            "let x = 1",
            &bad_cookie,
        )
        .is_err()
            && expand_builtin_deriving(f_mli, PpxSyntaxKind::Interface, "val x : int", &bad_cookie)
                .is_err(),
        "malformed --cookie expression rejected in .ml and .mli",
    )
}

/// Exercises synthetic [`AstArena`] edge cases and out-of-bounds handle error paths in `deriving.rs`.
///
/// # Errors
/// Returns [`OlangError`] if any synthetic arena branch behaves unexpectedly.
fn exercise_synthetic_arena_deriving_branches() -> OlangResult<()> {
    let sp = SourceSpan::new(ByteOffset::new(0), ByteOffset::new(0))?;
    let sm = SourceMap::new(Path::new("synth.ml"), "");

    // Out-of-bounds top-level & nested StructItemId, ModExprId, ModTypeId, SigItemId:
    let mut bad_impl = ImplementationUnit {
        arena: AstArena::new(),
        items: Vec::new(),
    };
    bad_impl.items.push(StructItemId::new(99));
    check(
        collect_impl_deriving_edits(&bad_impl, "", &sm).is_err(),
        "oob StructItemId",
    )?;

    let mut bad_intf = InterfaceUnit {
        arena: AstArena::new(),
        items: Vec::new(),
    };
    bad_intf.items.push(SigItemId::new(99));
    check(
        collect_intf_deriving_edits(&bad_intf, "", &sm).is_err(),
        "oob SigItemId",
    )?;

    let mut bad_mod = ImplementationUnit {
        arena: AstArena::new(),
        items: Vec::new(),
    };
    let inc_oob = bad_mod
        .arena
        .alloc(StructItem::Include(ModExprId::new(99)), sp);
    bad_mod.items.push(inc_oob);
    check(
        collect_impl_deriving_edits(&bad_mod, "", &sm).is_err(),
        "oob ModExprId",
    )?;

    let mut bad_mt = InterfaceUnit {
        arena: AstArena::new(),
        items: Vec::new(),
    };
    let inc_mt_oob = bad_mt.arena.alloc(SigItem::Include(ModTypeId::new(99)), sp);
    bad_mt.items.push(inc_mt_oob);
    check(
        collect_intf_deriving_edits(&bad_mt, "", &sm).is_err(),
        "oob ModTypeId",
    )?;

    let mut bad_sub_struct = ImplementationUnit {
        arena: AstArena::new(),
        items: Vec::new(),
    };
    let me = bad_sub_struct
        .arena
        .alloc(ModExpr::Struct(vec![StructItemId::new(77)]), sp);
    let it = bad_sub_struct.arena.alloc(StructItem::Include(me), sp);
    bad_sub_struct.items.push(it);
    check(
        collect_impl_deriving_edits(&bad_sub_struct, "", &sm).is_err(),
        "oob nested StructItemId",
    )?;

    let mut bad_sub_sig = InterfaceUnit {
        arena: AstArena::new(),
        items: Vec::new(),
    };
    let mt = bad_sub_sig
        .arena
        .alloc(ModType::Sig(vec![SigItemId::new(77)]), sp);
    let sit = bad_sub_sig.arena.alloc(SigItem::Include(mt), sp);
    bad_sub_sig.items.push(sit);
    check(
        collect_intf_deriving_edits(&bad_sub_sig, "", &sm).is_err(),
        "oob nested SigItemId",
    )?;

    exercise_synthetic_type_and_attr_arena_nodes(&sm, sp)
}

/// Exercises synthetic `ExprId`, `TypeExprId`, empty `TypeExpr::Tuple`, `ModArrow`, `PolyVariant`, and `External` nodes.
///
/// # Arguments
/// * `sm` - Empty [`SourceMap`] for synthetic tests.
/// * `sp` - Zero-length [`SourceSpan`].
///
/// # Errors
/// Returns [`OlangError`] on unexpected outcomes.
fn exercise_synthetic_type_and_attr_arena_nodes(sm: &SourceMap, sp: SourceSpan) -> OlangResult<()> {
    let (mut u1, _) =
        parse_implementation_with_source_map(Path::new("s1.ml"), "type t = A [@@deriving show]")?;
    let root1 = u1.items.first().copied().unwrap_or(StructItemId::new(0));
    let mut item1 = u1.arena.get(root1)?.kind.clone();
    if let StructItem::Type { decls, .. } = &mut item1
        && let Some(d) = decls.first_mut()
    {
        d.attrs = vec![Attribute {
            name: AttrName::new("deriving")?,
            payload: AttrPayload::Expr(ExprId::new(999)),
            style: AttrStyle::DeclAtAt,
            span: sp,
        }];
    }
    let rep1 = u1.arena.alloc(item1, sp);
    u1.items = vec![rep1];
    check(
        collect_impl_deriving_edits(&u1, "", sm).is_err(),
        "oob deriving ExprId",
    )?;

    let (mut u2, _) = parse_implementation_with_source_map(
        Path::new("s2.ml"),
        "type r = { x : int } [@@deriving make]",
    )?;
    let root2 = u2.items.first().copied().unwrap_or(StructItemId::new(0));
    let mut item2 = u2.arena.get(root2)?.kind.clone();
    if let StructItem::Type { decls, .. } = &mut item2
        && let Some(d) = decls.first_mut()
        && let TypeDeclKind::Record(fields) = &mut d.kind
        && let Some(rf) = fields.first_mut()
    {
        rf.attrs.push(Attribute {
            name: AttrName::new("default")?,
            payload: AttrPayload::Expr(ExprId::new(999)),
            style: AttrStyle::ItemAt,
            span: sp,
        });
    }
    let rep2 = u2.arena.alloc(item2, sp);
    u2.items = vec![rep2];
    check(
        collect_impl_deriving_edits(&u2, "", sm).is_err(),
        "oob default ExprId",
    )?;
    exercise_synthetic_field_and_manifest_shapes(sm, sp)
}

/// Exercises synthetic record field and manifest `TypeExpr` shapes across `.mli` and `.ml` collectors.
///
/// # Arguments
/// * `sm` - Empty [`SourceMap`] for synthetic tests.
/// * `sp` - Zero-length [`SourceSpan`].
///
/// # Errors
/// Returns [`OlangError`] on unexpected outcomes.
fn exercise_synthetic_field_and_manifest_shapes(sm: &SourceMap, sp: SourceSpan) -> OlangResult<()> {
    let (mut u3, _) = parse_interface_with_source_map(
        Path::new("s3.mli"),
        "type ext_t [@@deriving show]\ntype r = { a : int } [@@deriving show, make]",
    )?;
    let empty_tup = u3.arena.alloc(TypeExpr::Tuple(Vec::new()), sp);
    let mod_arr = u3.arena.alloc(
        TypeExpr::ModArrow {
            name: UpperIdent::new("M")?,
            sig_ty: ModTypeId::new(0),
            body: empty_tup,
        },
        sp,
    );
    let var_ty = u3.arena.alloc(TypeExpr::Var(String::from("a")), sp);
    let pv_non_constr_inh = u3.arena.alloc(
        TypeExpr::PolyVariant {
            kind: PolyVariantKind::Closed,
            fields: vec![PolyVariantField::Inherit(var_ty)],
            gt_tags: Vec::new(),
        },
        sp,
    );
    let opt_oob_inner = u3.arena.alloc(
        TypeExpr::Constr {
            args: vec![TypeExprId::new(888)],
            path: QualIdent {
                module_path: None,
                name: LowerIdent::new("option")?,
            },
        },
        sp,
    );
    let s0_id = u3.items.first().copied().unwrap_or(SigItemId::new(0));
    let s1_id = u3.items.get(1).copied().unwrap_or(SigItemId::new(1));
    let mut sig0 = u3.arena.get(s0_id)?.kind.clone();
    if let SigItem::Type { decls, .. } = &mut sig0
        && let Some(d0) = decls.first_mut()
    {
        d0.kind = TypeDeclKind::External(ExternalTypeTag::new("c_type")?);
    }
    let mut sig1 = u3.arena.get(s1_id)?.kind.clone();
    if let SigItem::Type { decls, .. } = &mut sig1
        && let Some(d1) = decls.first_mut()
        && let TypeDeclKind::Record(fields) = &mut d1.kind
    {
        for (idx, ty_id) in [
            TypeExprId::new(777),
            mod_arr,
            pv_non_constr_inh,
            opt_oob_inner,
        ]
        .into_iter()
        .enumerate()
        {
            fields.push(RecordFieldDecl {
                mutable_flag: MutableFlag::Immutable,
                name: LowerIdent::new(format!("f{idx}"))?,
                ty: ty_id,
                attrs: Vec::new(),
            });
        }
    }
    let rep_sig0 = u3.arena.alloc(sig0, sp);
    let rep_sig1 = u3.arena.alloc(sig1, sp);
    u3.items = vec![rep_sig0, rep_sig1];
    check(
        !collect_intf_deriving_edits(&u3, "", sm)?.is_empty(),
        "synthetic interface deriving edits emitted",
    )?;
    exercise_synthetic_impl_manifest_edits(sm, sp)
}

/// Exercises synthetic `.ml` manifest `TypeExpr` nodes (`Tuple(vec![])` and `PolyVariant` `Inherit(Var)`).
///
/// # Arguments
/// * `sm` - Empty [`SourceMap`] for synthetic tests.
/// * `sp` - Zero-length [`SourceSpan`].
///
/// # Errors
/// Returns [`OlangError`] on unexpected outcomes.
fn exercise_synthetic_impl_manifest_edits(sm: &SourceMap, sp: SourceSpan) -> OlangResult<()> {
    let (mut u4, _) = parse_implementation_with_source_map(
        Path::new("s4.ml"),
        "type a = int [@@deriving show, eq, ord, hash, sexp_of_lite, yojson_of_lite]",
    )?;
    let et4 = u4.arena.alloc(TypeExpr::Tuple(Vec::new()), sp);
    let vt4 = u4.arena.alloc(TypeExpr::Var(String::from("z")), sp);
    let pv4 = u4.arena.alloc(
        TypeExpr::PolyVariant {
            kind: PolyVariantKind::Closed,
            fields: vec![PolyVariantField::Inherit(vt4)],
            gt_tags: Vec::new(),
        },
        sp,
    );
    let root4 = u4.items.first().copied().unwrap_or(StructItemId::new(0));
    let mut item4 = u4.arena.get(root4)?.kind.clone();
    if let StructItem::Type { decls, .. } = &mut item4 {
        if let Some(d0) = decls.first_mut() {
            d0.manifest = Some(et4);
        }
        decls.push(TypeDecl {
            params: Vec::new(),
            name: LowerIdent::new("b_pv")?,
            kind: TypeDeclKind::Abstract,
            private_flag: PrivateFlag::Public,
            manifest: Some(pv4),
            constraints: Vec::new(),
            attrs: Vec::new(),
            span: sp,
        });
        let _ = (
            ClosedFlag::Closed,
            InjectivityFlag::NonInjective,
            ParamLabel::Nolabel,
            Variance::Invariant,
        );
    }
    let rep4 = u4.arena.alloc(item4, sp);
    u4.items = vec![rep4];
    let impl_edits = collect_impl_deriving_edits(&u4, "", sm)?;
    check(
        !impl_edits.is_empty(),
        "synthetic implementation edits emitted cleanly",
    )
}
