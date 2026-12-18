// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPEC: specs/01-lexical-and-syntax.md
//! Comprehensive semantic, MLIR-lowering, PPX JSON/cookie, and `Caml1999M`/`N` binary-AST bridge
//! tests achieving 100% function, line, and branch coverage for `olang-fc1` Section 11.2.

use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_fc1::{
    Fc1Command, Fc1Execution, PpxBinaryBridgePolicy, PpxInputOrigin, PpxLocationDirective,
    PpxStageOptions, PpxSyntaxKind, convert_binary_ast_to_source,
    convert_binary_ast_to_source_with_bridge, decode_ppx_output_payload,
    deriving::{
        DeriverKind, SourceTextEdit, apply_source_text_edits, collect_impl_deriving_edits,
        collect_intf_deriving_edits, sanitize_cookie_ident,
    },
    detect_binary_ast_magic, execute_fc1, execute_fc1_with_ports, expand_builtin_deriving,
    is_binary_ast_magic_rejection, load_filtered_source, load_filtered_source_with_cookies,
    parse_ppx_cookie, resolve_ocaml_ast_bridge_cmd, resolve_ppx_binary_bridge_policy,
    run_ppx_pipeline_with_cookies, run_ppx_pipeline_with_options,
};
use olang_mlir::MeliorBackend;
use olang_ports::{
    fs::{FsPort, InMemoryFs, current_process_nonce},
    process::{CommandOutput, OSProcessRunner, RecordedProcessRunner},
};
use olang_syntax::{
    ast::{
        AstArena, AttrPayload, AttrStyle, Attribute, ClosedFlag, ImplementationUnit,
        InjectivityFlag, InterfaceUnit, ModExpr, ModType, MutableFlag, ParamLabel,
        PolyVariantField, PolyVariantKind, PrivateFlag, QualIdent, RecordFieldDecl, SigItem,
        StructItem, TypeDecl, TypeDeclKind, TypeExpr, Variance,
    },
    parser::{parse_implementation_with_source_map, parse_interface_with_source_map},
    source_map::SourceMap,
};
use olang_types::{
    compiler::{
        AttrName, ExprId, ExternalTypeTag, LowerIdent, ModExprId, ModTypeId, SigItemId,
        StructItemId, TypeExprId, UpperIdent,
    },
    modes::ProcessExitCode,
    span::{ByteOffset, SourceSpan},
};

/// Non-panicking boolean assertion helper for `fc1_deriving_and_ppx`.
///
/// # Arguments
/// * `cond` - Condition expected to evaluate to `true`.
/// * `msg` - Diagnostic message reported when `cond` is `false`.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `cond` is `false`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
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
fn clone_val<T: Clone>(val: &T) -> T {
    val.clone()
}

/// Enqueues a synthetic [`CommandOutput`] on `runner`.
///
/// # Arguments
/// * `runner` - Target [`RecordedProcessRunner`].
/// * `code` - Process exit status code.
/// * `stdout` - Raw stdout bytes.
/// * `stderr` - Raw stderr bytes.
fn push_proc(runner: &RecordedProcessRunner, code: i32, stdout: &[u8], stderr: &[u8]) {
    runner.push_response(Ok(CommandOutput {
        exit_code: ProcessExitCode::new(code),
        raw_stdout: stdout.to_vec(),
        raw_stderr: stderr.to_vec(),
        duration_ms: 1,
    }));
}

/// Compiles lightweight self-contained `Stdlib` `.mli` units into `/stdlib_inc/*.ocmi` inside `fs`.
///
/// # Arguments
/// * `fs` - Destination [`InMemoryFs`] receiving `.mli` sources and compiled `.ocmi` artifacts.
///
/// # Errors
/// Returns [`OlangError`] if any interface fails `-emit-cmi`.
fn populate_stdlib_ocmis_for_deriving(fs: &InMemoryFs) -> OlangResult<()> {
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
fn compile_derived_pair_to_llvm_dialect(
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

/// Verifies all built-in derivers on scalar primitives, OCaml 5.4+ tuples, containers, aliases, and opaque types.
///
/// # Errors
/// Returns [`OlangError`] if `.mli` or `.ml` deriving, typechecking, or MLIR lowering fails.
#[test]
fn builtin_deriving_primitives_tuples_and_containers_typecheck_and_lower() -> OlangResult<()> {
    let fs = InMemoryFs::new();
    populate_stdlib_ocmis_for_deriving(&fs)?;
    let intf_src = build_prim_suite_intf();
    let impl_src = build_prim_suite_impl();
    let (intf_exec, _) =
        compile_derived_pair_to_llvm_dialect(&fs, "prim_suite", intf_src, impl_src)?;
    check(
        intf_exec.stdout.contains("val pp :")
            && intf_exec.stdout.contains("val show_containers :")
            && intf_exec.stdout.contains("val yojson_of_t_alias :"),
        "expected derived signature items in .ocmi dump",
    )
}

/// Returns the `.mli` interface source for [`builtin_deriving_primitives_tuples_and_containers_typecheck_and_lower`].
///
/// # Returns
/// Static `.mli` source text.
const fn build_prim_suite_intf() -> &'static str {
    r"
type t = {
  i : int;
  i32 : int32;
  i64 : int64;
  ni : nativeint;
  fl : float;
  bo : bool;
  ch : char;
  st : string;
  by : bytes;
  un : unit;
} [@@deriving show, eq, ord, hash, sexp_of_lite, yojson_of_lite]

type ('a, 'b) containers = {
  tup_plain : int * string;
  tup_all_lbl : x:int * y:string;
  tup_mixed : x:int * string;
  opt_v : 'a option;
  lst_v : 'a list;
  arr_v : 'a array;
  iarr_v : int iarray;
  res_v : ('a, 'b) result;
  aliased : int as 'k;
  fn_opaque : int -> int;
  poly_fn : 'x. 'x -> 'x;
  base_ref : t;
} [@@ocaml.deriving show { with_path = false }, equal, compare, hash, sexp_of, yojson_of]

type nonrec t_alias = t [@@deriving show, eq, ord, hash, sexp_of_lite, yojson_of_lite]
"
}

/// Returns the `.ml` implementation source for [`builtin_deriving_primitives_tuples_and_containers_typecheck_and_lower`].
///
/// # Returns
/// Static `.ml` source text.
const fn build_prim_suite_impl() -> &'static str {
    r#"
type t = {
  i : int;
  i32 : int32;
  i64 : int64;
  ni : nativeint;
  fl : float;
  bo : bool;
  ch : char;
  st : string;
  by : bytes;
  un : unit;
} [@@deriving show, eq, equal, ord, compare, hash, sexp_of_lite, yojson_of_lite]

type ('a, 'b) containers = {
  tup_plain : int * string;
  tup_all_lbl : x:int * y:string;
  tup_mixed : x:int * string;
  opt_v : 'a option;
  lst_v : 'a list;
  arr_v : 'a array;
  iarr_v : int iarray;
  res_v : ('a, 'b) result;
  aliased : int as 'k;
  fn_opaque : int -> int;
  poly_fn : 'x. 'x -> 'x;
  base_ref : t;
} [@@ocaml.deriving show { with_path = false }, equal, compare, hash, sexp_of, yojson_of]

type nonrec t_alias = t [@@deriving show, eq, ord, hash, sexp_of_lite, yojson_of_lite]

let sample_t : t = {
  i = 7; i32 = 3l; i64 = 9L; ni = 5n; fl = 1.5;
  bo = true; ch = 'z'; st = "ok"; by = Bytes.of_string "b"; un = ();
}

let check_use =
  let _s = show sample_t in
  let _e = equal sample_t sample_t in
  let _c = compare sample_t sample_t in
  let _h = hash sample_t in
  let _sx = sexp_of_t sample_t in
  let _js = yojson_of_t sample_t in
  let _al = show_t_alias sample_t in
  (_s, _e, _c, _h, _sx, _js, _al)
"#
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

/// Covers all nested module, functor, recursive-module, module-type, `with`, `module type of`, and `include` paths.
///
/// # Errors
/// Returns [`OlangError`] if any nested module or signature deriving expansion fails.
#[test]
fn builtin_deriving_nested_modules_functors_and_signatures_covered() -> OlangResult<()> {
    let impl_nested = r"
let top_val = 1
module PlainAlias = List
module Sub = struct
  type t = A [@@deriving eq]
end
module F (X : sig type t [@@deriving eq, sexp_of_lite] end) () : sig type u [@@deriving eq, sexp_of_lite] end = struct
  type u = U of F(Sub).t [@@deriving eq, sexp_of_lite]
end
type 'b explicit_gadt =
  | RichEx : type e. Sub.t * e list * int * e * [ `Empty | `One of e | e Sub.pv ] * (e -> e) * 'b -> 'b explicit_gadt
  | InlineEx : type e. { ex_val : e; ex_plain : int } -> 'b explicit_gadt
[@@deriving show, eq, ord, hash, sexp_of_lite, yojson_of_lite]
module MF = functor (X : sig type t [@@deriving eq] end) -> functor () ->
  (struct type r = R [@@deriving eq] end : sig type r [@@deriving eq] end)
module AppNamed = (functor (X : sig end) -> struct type a = A [@@deriving eq] end) (struct type b = B [@@deriving eq] end)
module AppUnit = (functor () -> struct type a = A [@@deriving eq] end) ()
module rec R1 : sig type t [@@deriving eq] end = struct type t = R [@@deriving eq] end
module type SConcrete = sig type t [@@deriving eq] end
module type SAbstract
include struct type inc_t = Inc [@@deriving eq] end
";
    let expanded_impl = expand_builtin_deriving(
        Path::new("nested.ml"),
        PpxSyntaxKind::Implementation,
        impl_nested,
        &[],
    )?;
    check(
        expanded_impl.contains("let rec equal_inc_t")
            && expanded_impl.contains("val equal_u")
            && expanded_impl.contains("let module Olang_f_ = F(Sub) in Olang_f_.equal")
            && expanded_impl.contains("let module Olang_f_ = F(Sub) in Olang_f_.sexp_of_t")
            && expanded_impl.contains("equal_explicit_gadt")
            && !expanded_impl.contains("deriving"),
        "nested .ml structures and functors expanded",
    )?;

    let intf_nested = r"
val top_val : int
module Sub : sig
  type t [@@deriving eq]
end
module F (X : sig type t [@@deriving eq] end) () : sig type u [@@deriving eq] end
module MF : functor (X : sig type t [@@deriving eq] end) -> functor () -> sig type r [@@deriving eq] end
module rec R1 : sig type t [@@deriving eq] end
module type SConcrete = sig type t [@@deriving eq] end
module type SAbstract
module type SAlias = SConcrete
module type SWith = sig type t type w [@@deriving eq] end with type t = int
module type SOf = module type of struct type m = M [@@deriving eq] end
include sig type inc_s [@@deriving eq] end
type abs_ok [@@deriving show]
type open_ok = .. [@@deriving eq]
";
    let expanded_intf = expand_builtin_deriving(
        Path::new("nested.mli"),
        PpxSyntaxKind::Interface,
        intf_nested,
        &[],
    )?;
    check(
        expanded_intf.contains("val equal_inc_s")
            && expanded_intf.contains("val equal_w")
            && expanded_intf.contains("let rec equal_m")
            && expanded_intf.contains("val pp_abs_ok")
            && expanded_intf.contains("val equal_open_ok")
            && !expanded_intf.contains("deriving"),
        "nested .mli signatures, ModType::With, and ModuleTypeOf expanded",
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

/// Covers `serde_json` location envelopes, `--cookie`, `detect_binary_ast_magic`, and `Caml1999M`/`N` bridges.
///
/// # Errors
/// Returns [`OlangError`] on unexpected test outcomes.
#[test]
fn json_locations_cookies_and_binary_ast_bridge_fully_covered() -> OlangResult<()> {
    exercise_json_locations_and_cookie_parsing()?;
    exercise_binary_magic_and_ast_conversion_helpers()?;
    exercise_as_ppx_binary_bridge_and_filtered_loader()
}

/// Covers `PpxLocationDirective` JSON envelopes, `parse_ppx_cookie`, and `--cookie` CLI commands.
///
/// # Errors
/// Returns [`OlangError`] on unexpected test outcomes.
fn exercise_json_locations_and_cookie_parsing() -> OlangResult<()> {
    let loc_dir = PpxLocationDirective {
        line: 1,
        file: String::from("orig.ml"),
        source_line: Some(10),
    };
    let pol = PpxBinaryBridgePolicy::default();
    let st_opts = PpxStageOptions::default();
    check(
        loc_dir == clone_val(&loc_dir)
            && pol == clone_val(&pol)
            && pol == PpxBinaryBridgePolicy::AutoDetect
            && st_opts == clone_val(&st_opts)
            && !format!("{loc_dir:?}{pol:?}{st_opts:?}").is_empty(),
        "PPX location and bridge option traits",
    )?;

    let env_json = r#"{
      "source": "let a = 1\nlet b = 2",
      "locations": [
        {"line": 0, "file": "gen0.ml"},
        {"line": 2, "file": "gen2.ml", "source_line": 25},
        {"line": 9, "file": "tail.ml"}
      ]
    }"#;
    let decoded = decode_ppx_output_payload(Path::new("u.ml"), env_json)?;
    check(
        decoded.contains("# 1 \"gen0.ml\"\nlet a = 1")
            && decoded.contains("# 25 \"gen2.ml\"\nlet b = 2")
            && decoded.contains("# 9 \"tail.ml\""),
        "JSON locations directive splicing",
    )?;

    check(
        parse_ppx_cookie("olang-fc1", " library-name = \"my_lib\" ")?
            == (String::from("library-name"), String::from("\"my_lib\"")),
        "valid parse_ppx_cookie",
    )?;
    for bad_cookie in ["no_eq", "=val", "key=", "bad key=1"] {
        check(
            parse_ppx_cookie("olang-fc1", bad_cookie).is_err(),
            "invalid cookie rejected",
        )?;
    }

    for bad_args in [
        vec![String::from("--cookie")],
        vec![
            String::from("--cookie"),
            String::from("bad"),
            String::from("a.ml"),
        ],
        vec![String::from("--cookie=bad"), String::from("a.ml")],
    ] {
        check(
            Fc1Command::parse(&bad_args).is_err(),
            "bad --cookie CLI rejected",
        )?;
    }

    let fs = InMemoryFs::new();
    fs.write_bytes(
        Path::new("/ck/lib.ml"),
        b"type t = A | B [@@deriving eq, ord]\nlet ok = equal A A && compare A B < 0\n",
    )?;
    let cmd = Fc1Command::parse(&[
        String::from("--cookie"),
        String::from("library-name=\"my_lib\""),
        String::from("--cookie=version=1"),
        String::from("-emit-llvm-dialect"),
        String::from("/ck/lib.ml"),
    ])?;
    let mut be = MeliorBackend::new();
    let exec = execute_fc1_with_ports(&cmd, &fs, &OSProcessRunner, &mut be)?;
    check(
        exec.stdout.contains("llvm.func") && exec.stderr.is_empty(),
        "--cookie + built-in [@@deriving] lowered end-to-end",
    )
}

/// Covers `detect_binary_ast_magic`, policy/bridge resolvers, and `convert_binary_ast_to_source*`.
///
/// # Errors
/// Returns [`OlangError`] on unexpected test outcomes.
fn exercise_binary_magic_and_ast_conversion_helpers() -> OlangResult<()> {
    check(
        detect_binary_ast_magic(b"Caml1999M035\x00\x01") == Some(PpxSyntaxKind::Implementation)
            && detect_binary_ast_magic(b"Caml1999N035\x00\x01") == Some(PpxSyntaxKind::Interface)
            && detect_binary_ast_magic(b"Caml1999Q035").is_none()
            && detect_binary_ast_magic(b"let x = 1").is_none()
            && detect_binary_ast_magic(b"").is_none(),
        "detect_binary_ast_magic",
    )?;
    check(
        resolve_ppx_binary_bridge_policy(Some("1")) == PpxBinaryBridgePolicy::ForceBinaryBridge
            && resolve_ppx_binary_bridge_policy(Some(" TRUE "))
                == PpxBinaryBridgePolicy::ForceBinaryBridge
            && resolve_ppx_binary_bridge_policy(Some("0")) == PpxBinaryBridgePolicy::AutoDetect
            && resolve_ppx_binary_bridge_policy(None) == PpxBinaryBridgePolicy::AutoDetect,
        "resolve_ppx_binary_bridge_policy",
    )?;
    check(
        resolve_ocaml_ast_bridge_cmd(None)? == vec![String::from("ocamlc")]
            && resolve_ocaml_ast_bridge_cmd(Some("   "))? == vec![String::from("ocamlc")]
            && resolve_ocaml_ast_bridge_cmd(Some("mock-ocamlc -rectypes"))?
                == vec![String::from("mock-ocamlc"), String::from("-rectypes")]
            && resolve_ocaml_ast_bridge_cmd(Some("'unclosed")).is_err(),
        "resolve_ocaml_ast_bridge_cmd",
    )?;
    check(
        is_binary_ast_magic_rejection("Error: Ast_io.Not_a_binary_ast")
            && is_binary_ast_magic_rejection("File is a source file, expected a binary AST")
            && !is_binary_ast_magic_rejection("Error: Syntax error"),
        "is_binary_ast_magic_rejection",
    )?;

    let fs = InMemoryFs::new();
    let runner = RecordedProcessRunner::new();
    let impl_file = Path::new("/bin_ast/unit\"q.ml");
    let intf_file = Path::new("/bin_ast/unit.mli");

    push_proc(&runner, 0, b"let x = 42\n", b"");
    let s1 = convert_binary_ast_to_source_with_bridge(
        impl_file,
        PpxSyntaxKind::Implementation,
        b"Caml1999M035payload",
        Some("mock-ocamlc -I /inc"),
        &fs,
        &runner,
    )?;
    push_proc(&runner, 0, b"# 1 \"kept.ml\"\nlet x = 9\n", b"");
    let s2 = convert_binary_ast_to_source(
        impl_file,
        PpxSyntaxKind::Implementation,
        b"Caml1999M035payload",
        &fs,
        &runner,
    )?;
    push_proc(&runner, 0, b"   ", b"val x : int\n");
    let s3 = convert_binary_ast_to_source_with_bridge(
        intf_file,
        PpxSyntaxKind::Interface,
        b"Caml1999N035payload",
        None,
        &fs,
        &runner,
    )?;
    check(
        s1.starts_with("# 1 \"/bin_ast/unit'q.ml\"\nlet x = 42")
            && s2.starts_with("# 1 \"kept.ml\"")
            && s3.contains("val x : int"),
        "convert_binary_ast_to_source stdout, # header, and stderr fallback",
    )?;

    exercise_convert_binary_ast_error_paths(&fs, &runner, impl_file)
}

/// Exercises all failure branches in [`convert_binary_ast_to_source_with_bridge`].
///
/// # Arguments
/// * `fs` - [`InMemoryFs`] test double.
/// * `runner` - [`RecordedProcessRunner`] queue.
/// * `impl_file` - Logical `.ml` path.
///
/// # Errors
/// Returns [`OlangError`] if any expected error path succeeds.
fn exercise_convert_binary_ast_error_paths(
    fs: &InMemoryFs,
    runner: &RecordedProcessRunner,
    impl_file: &Path,
) -> OlangResult<()> {
    let k = PpxSyntaxKind::Implementation;
    check(
        convert_binary_ast_to_source_with_bridge(
            impl_file,
            k,
            b"Caml1999M",
            Some("'bad"),
            fs,
            runner,
        )
        .is_err(),
        "bad bridge cmd rejected",
    )?;
    runner.push_response(Err(OlangError::CliUsage {
        tool: "ocamlc",
        message: String::from("spawn err"),
    }));
    check(
        convert_binary_ast_to_source_with_bridge(impl_file, k, b"Caml1999M", None, fs, runner)
            .is_err(),
        "runner spawn error",
    )?;
    push_proc(runner, 2, b"", b"corrupt binary ast");
    check(
        convert_binary_ast_to_source_with_bridge(impl_file, k, b"Caml1999M", None, fs, runner)
            .is_err(),
        "non-zero exit UTF-8 stderr",
    )?;
    push_proc(runner, 2, b"", &[0xFF]);
    check(
        convert_binary_ast_to_source_with_bridge(impl_file, k, b"Caml1999M", None, fs, runner)
            .is_err(),
        "non-zero exit non-UTF-8 stderr",
    )?;
    push_proc(runner, 0, &[0xFF], b"");
    check(
        convert_binary_ast_to_source_with_bridge(impl_file, k, b"Caml1999M", None, fs, runner)
            .is_err(),
        "zero exit non-UTF-8 stdout",
    )?;
    push_proc(runner, 0, b"", &[0xFF]);
    check(
        convert_binary_ast_to_source_with_bridge(impl_file, k, b"Caml1999M", None, fs, runner)
            .is_err(),
        "zero exit non-UTF-8 fallback stderr",
    )?;

    let pid = current_process_nonce();
    let fail_f = Path::new("/bin_fail/u.ml");
    fs.inject_io_failure(format!("/bin_fail/.olang_bin_ast_{pid}.ml"));
    check(
        convert_binary_ast_to_source_with_bridge(fail_f, k, b"Caml1999M", None, fs, runner)
            .is_err(),
        "staged binary AST write failure",
    )
}

/// Covers `--as-ppx` binary-AST output/fallback, `ForceBinaryBridge`, cookie deduplication, and `load_filtered_source_with_cookies`.
///
/// # Errors
/// Returns [`OlangError`] on unexpected test outcomes.
fn exercise_as_ppx_binary_bridge_and_filtered_loader() -> OlangResult<()> {
    let fs = InMemoryFs::new();
    let runner = RecordedProcessRunner::new();
    let fp_ml = Path::new("/bridge/m.ml");
    let fp_mli = Path::new("/bridge/m.mli");
    let pid = current_process_nonce();
    let out0_ml = PathBuf::from(format!("/bridge/.olang_ppx_out_{pid}_0.ml"));
    let cookies = vec![
        (String::from("library-name"), String::from("'my_lib'")),
        (String::from("pre"), String::from("1")),
        (String::from("eqk"), String::from("2")),
    ];
    let ppx_as = [String::from("my_ppx --as-ppx pre=9 --cookie=eqk=8")];

    // 1. AutoDetect --as-ppx producing binary Caml1999M035 output file -> converted via bridge:
    fs.write_bytes(&out0_ml, b"Caml1999M035\x00\x99")?;
    push_proc(&runner, 0, b"", b"");
    push_proc(&runner, 0, b"", b"let bridged = 101\n");
    let auto_bin = run_ppx_pipeline_with_cookies(
        fp_ml,
        PpxSyntaxKind::Implementation,
        "let bridged = 1",
        &ppx_as,
        &cookies,
        PpxInputOrigin::DirectSourceFile,
        (&fs, &runner),
    )?;
    check(
        auto_bin.contains("let bridged = 101") && runner.calls().len() == 2,
        "AutoDetect --as-ppx binary Caml1999M035 output bridged",
    )?;

    // 2. AutoDetect --as-ppx rejecting text magic -> automatic retry via ocamlc -ppx bridge:
    push_proc(&runner, 1, b"", b"Ast_io.Not_a_binary_ast");
    push_proc(&runner, 0, b"let retried = 202\n", b"");
    let retried = run_ppx_pipeline_with_options(
        fp_ml,
        PpxSyntaxKind::Implementation,
        "let retried = 1",
        &ppx_as,
        PpxInputOrigin::DirectSourceFile,
        PpxStageOptions {
            cookies: &cookies,
            bridge_policy: PpxBinaryBridgePolicy::AutoDetect,
            bridge_override: Some("mock-ocamlc -g"),
        },
        (&fs, &runner),
    )?;
    check(
        retried.contains("let retried = 202"),
        "AutoDetect magic-rejection fallback to bridge succeeded",
    )?;

    exercise_force_bridge_and_loader_branches(&fs, &runner, fp_ml, fp_mli, &out0_ml)
}

/// Covers `ForceBinaryBridge`, staged I/O faults, and `load_filtered_source_with_cookies` binary/UTF-8 inputs.
///
/// # Arguments
/// * `fs` - [`InMemoryFs`] test double.
/// * `runner` - [`RecordedProcessRunner`] queue.
/// * `fp_ml` - `.ml` test path.
/// * `fp_mli` - `.mli` test path.
/// * `out0_ml` - `--as-ppx` stage-0 output path.
///
/// # Errors
/// Returns [`OlangError`] on unexpected test outcomes.
fn exercise_force_bridge_and_loader_branches(
    fs: &InMemoryFs,
    runner: &RecordedProcessRunner,
    fp_ml: &Path,
    fp_mli: &Path,
    out0_ml: &Path,
) -> OlangResult<()> {
    let as_ppx = [String::from("drv --as-ppx")];
    let plain_ppx = [String::from("drv_stdout")];
    let force_opts = PpxStageOptions {
        cookies: &[],
        bridge_policy: PpxBinaryBridgePolicy::ForceBinaryBridge,
        bridge_override: Some("mock-ocamlc -g"),
    };

    // ForceBinaryBridge on .ml, .mli, and non-as-ppx stdout filter:
    push_proc(runner, 0, b"let f = 1\n", b"");
    push_proc(runner, 0, b"val f : int\n", b"");
    push_proc(runner, 0, b"let plain = 2\n", b"");
    check(
        run_ppx_pipeline_with_options(
            fp_ml,
            PpxSyntaxKind::Implementation,
            "let f = 0",
            &as_ppx,
            PpxInputOrigin::DirectSourceFile,
            force_opts,
            (fs, runner),
        )?
        .contains("let f = 1")
            && run_ppx_pipeline_with_options(
                fp_mli,
                PpxSyntaxKind::Interface,
                "val f : int",
                &as_ppx,
                PpxInputOrigin::DirectSourceFile,
                force_opts,
                (fs, runner),
            )?
            .contains("val f : int")
            && run_ppx_pipeline_with_options(
                fp_ml,
                PpxSyntaxKind::Implementation,
                "let plain = 0",
                &plain_ppx,
                PpxInputOrigin::DirectSourceFile,
                force_opts,
                (fs, runner),
            )?
            .contains("let plain = 2"),
        "ForceBinaryBridge .ml, .mli, and non-as-ppx stdout modes",
    )?;

    exercise_ppx_bridge_and_loader_error_branches(fs, runner, fp_ml, out0_ml)
}

/// Exercises remaining error branches in `ForceBinaryBridge` and `--as-ppx` direct stages.
///
/// # Arguments
/// * `fs` - [`InMemoryFs`] test double.
/// * `runner` - [`RecordedProcessRunner`] queue.
/// * `fp_ml` - `.ml` test path.
/// * `out0_ml` - `--as-ppx` stage-0 output path.
///
/// # Errors
/// Returns [`OlangError`] if any expected branch behaves unexpectedly.
fn exercise_ppx_bridge_and_loader_error_branches(
    fs: &InMemoryFs,
    runner: &RecordedProcessRunner,
    fp_ml: &Path,
    out0_ml: &Path,
) -> OlangResult<()> {
    let k_ml = PpxSyntaxKind::Implementation;
    let o_dir = PpxInputOrigin::DirectSourceFile;
    let as_ppx = [String::from("drv --as-ppx")];
    let force_bad_cmd = PpxStageOptions {
        cookies: &[],
        bridge_policy: PpxBinaryBridgePolicy::ForceBinaryBridge,
        bridge_override: Some("'unterminated"),
    };
    check(
        run_ppx_pipeline_with_options(
            fp_ml,
            k_ml,
            "let x = 1",
            &as_ppx,
            o_dir,
            force_bad_cmd,
            (fs, runner),
        )
        .is_err(),
        "ForceBinaryBridge bad bridge cmd",
    )?;

    let force_ok = PpxStageOptions {
        cookies: &[],
        bridge_policy: PpxBinaryBridgePolicy::ForceBinaryBridge,
        bridge_override: None,
    };
    runner.push_response(Err(OlangError::CliUsage {
        tool: "ocamlc",
        message: String::from("bridge spawn err"),
    }));
    push_proc(runner, 1, b"", b"bridge exit err");
    push_proc(runner, 1, b"", &[0xFF]);
    push_proc(runner, 0, &[0xFF], b"");
    for _ in 0..4 {
        check(
            run_ppx_pipeline_with_options(
                fp_ml,
                k_ml,
                "let x = 1",
                &as_ppx,
                o_dir,
                force_ok,
                (fs, runner),
            )
            .is_err(),
            "ForceBinaryBridge subprocess/utf8 failures",
        )?;
    }

    push_proc(runner, 1, b"", b"Ast_io.Not_a_binary_ast");
    push_proc(runner, 1, b"", b"bridge also failed");
    check(
        run_ppx_pipeline_with_cookies(fp_ml, k_ml, "let x = 1", &as_ppx, &[], o_dir, (fs, runner))
            .is_err(),
        "AutoDetect magic-rejection fallback bridge failure",
    )?;
    fs.write_bytes(out0_ml, b"Caml1999M035\x00")?;
    push_proc(runner, 0, b"", b"");
    push_proc(runner, 1, b"", b"dsource failed");
    check(
        run_ppx_pipeline_with_cookies(fp_ml, k_ml, "let x = 1", &as_ppx, &[], o_dir, (fs, runner))
            .is_err(),
        "AutoDetect binary output dsource failure",
    )?;
    exercise_as_ppx_io_and_binary_loader_errors(fs, runner, fp_ml, out0_ml)
}

/// Exercises `--as-ppx` file/UTF-8/JSON faults and [`load_filtered_source_with_cookies`] binary-input paths.
///
/// # Arguments
/// * `fs` - [`InMemoryFs`] test double.
/// * `runner` - [`RecordedProcessRunner`] queue.
/// * `fp_ml` - `.ml` test path.
/// * `out0_ml` - `--as-ppx` stage-0 output path.
///
/// # Errors
/// Returns [`OlangError`] if any expected branch behaves unexpectedly.
fn exercise_as_ppx_io_and_binary_loader_errors(
    fs: &InMemoryFs,
    runner: &RecordedProcessRunner,
    fp_ml: &Path,
    out0_ml: &Path,
) -> OlangResult<()> {
    let k_ml = PpxSyntaxKind::Implementation;
    let o_dir = PpxInputOrigin::DirectSourceFile;
    let as_ppx = [String::from("drv --as-ppx")];
    push_proc(runner, 1, b"", &[0xFF]);
    check(
        run_ppx_pipeline_with_cookies(fp_ml, k_ml, "let x = 1", &as_ppx, &[], o_dir, (fs, runner))
            .is_err(),
        "--as-ppx non-UTF-8 stderr",
    )?;
    fs.write_bytes(out0_ml, &[0xFF, 0xFE])?;
    push_proc(runner, 0, b"", b"");
    check(
        run_ppx_pipeline_with_cookies(fp_ml, k_ml, "let x = 1", &as_ppx, &[], o_dir, (fs, runner))
            .is_err(),
        "--as-ppx non-UTF-8 output file",
    )?;
    fs.write_bytes(out0_ml, b"{\"source\": 99}")?;
    push_proc(runner, 0, b"", b"");
    check(
        run_ppx_pipeline_with_cookies(fp_ml, k_ml, "let x = 1", &as_ppx, &[], o_dir, (fs, runner))
            .is_err(),
        "--as-ppx malformed JSON output file",
    )?;
    fs.write_bytes(out0_ml, b"let x = 2")?;
    fs.inject_io_failure(out0_ml);
    push_proc(runner, 0, b"", b"");
    check(
        run_ppx_pipeline_with_cookies(fp_ml, k_ml, "let x = 1", &as_ppx, &[], o_dir, (fs, runner))
            .is_err(),
        "--as-ppx output file read I/O failure",
    )?;

    let pid = current_process_nonce();
    let io_f = Path::new("/io_in/m.ml");
    fs.inject_io_failure(format!("/io_in/.olang_ppx_in_{pid}_0.ml"));
    check(
        run_ppx_pipeline_with_cookies(io_f, k_ml, "let x = 1", &as_ppx, &[], o_dir, (fs, runner))
            .is_err(),
        "staged input write I/O failure",
    )?;
    exercise_binary_source_file_loading(fs, runner)
}

/// Exercises [`load_filtered_source_with_cookies`] on `Caml1999M035`, `Caml1999N035`, and non-UTF-8 files.
///
/// # Arguments
/// * `fs` - [`InMemoryFs`] test double.
/// * `runner` - [`RecordedProcessRunner`] queue.
///
/// # Errors
/// Returns [`OlangError`] on unexpected test outcomes.
fn exercise_binary_source_file_loading(
    fs: &InMemoryFs,
    runner: &RecordedProcessRunner,
) -> OlangResult<()> {
    let k_ml = PpxSyntaxKind::Implementation;
    let bin_ml = Path::new("/load_bin/a.ml");
    let bin_mli = Path::new("/load_bin/a.mli");
    let bad_utf8 = Path::new("/load_bin/bad.ml");
    fs.write_bytes(bin_ml, b"Caml1999M035\x01\x02")?;
    fs.write_bytes(bin_mli, b"Caml1999N035\x01\x02")?;
    fs.write_bytes(bad_utf8, &[0xFF, 0xFE, 0xFD])?;

    push_proc(runner, 0, b"type t = A [@@deriving eq]\n", b"");
    let loaded_ml = load_filtered_source_with_cookies(
        bin_ml,
        k_ml,
        None,
        &[],
        &[(String::from("library-name"), String::from("\"demo\""))],
        fs,
        runner,
    )?;
    push_proc(runner, 0, b"type t = A [@@deriving eq]\n", b"");
    let loaded_mli =
        load_filtered_source(bin_mli, PpxSyntaxKind::Interface, None, &[], fs, runner)?;
    push_proc(runner, 1, b"", b"bad bin ast");
    check(
        loaded_ml.contains("let rec equal")
            && loaded_ml.contains("__olang_ppx_cookie_library_name")
            && loaded_mli.contains("val equal")
            && load_filtered_source(bin_ml, k_ml, None, &[], fs, runner).is_err()
            && load_filtered_source(bad_utf8, k_ml, None, &[], fs, runner).is_err(),
        "load_filtered_source_with_cookies binary AST, deriving, and error branches",
    )
}

/// Covers remaining `deriving.rs` branches: `ModPath::Dot`, explicit GADT tuple vars, empty `[@@deriving]`,
/// `Stdlib.<non-option>`, parameterized `[@@deriving make]` + `.mli` `[@default]`, unary `result`, and empty closed poly-variant arms.
///
/// # Errors
/// Returns [`OlangError`] if `.ml` or `.mli` built-in deriving expansion fails.
#[test]
fn deriving_remaining_branches_and_closures_covered() -> OlangResult<()> {
    let impl_source = r"
type empty_deriving = int [@@immediate] [@@deriving]
type nested_mod_ref = A.B.t [@@deriving show]
type stdlib_non_opt = Stdlib.int [@@deriving show]
type _ exp_tuple_gadt =
  | ExpTup : type a. (a * int) -> a exp_tuple_gadt
[@@deriving show]
type 'a param_make_rec = {
  pm_x : 'a;
  pm_y : int [@default 7];
} [@@deriving make]
type 'a result = OneRes of 'a [@@deriving show, eq, ord, hash, sexp_of_lite, yojson_of_lite]
type unary_res_use = int result [@@deriving show, eq, ord, hash, sexp_of_lite, yojson_of_lite]
type 'a closed_empty_pv = [ 'a ] [@@deriving show, hash, sexp_of_lite, yojson_of_lite]
";
    let expanded_impl = expand_builtin_deriving(
        Path::new("deriving_extra.ml"),
        PpxSyntaxKind::Implementation,
        impl_source,
        &[],
    )?;
    let intf_source = r"
type 'a param_make_rec = {
  pm_x : 'a;
  pm_y : int [@default 7];
} [@@deriving make]
";
    let expanded_intf = expand_builtin_deriving(
        Path::new("deriving_extra.mli"),
        PpxSyntaxKind::Interface,
        intf_source,
        &[],
    )?;
    check(
        expanded_impl.contains("A.B.pp")
            && expanded_impl.contains("make_param_make_rec")
            && expanded_intf.contains("?pm_y:")
            && expanded_intf.contains("unit ->"),
        "all remaining deriving.rs branches and closures expanded as expected",
    )
}
