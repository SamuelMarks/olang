// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Comprehensive AST, parser, and canonical unparser coverage tests for `olang-syntax`.

use std::fmt::Debug;
use std::path::Path;

use olang_error::{OlangError, OlangResult};
use olang_syntax::{
    ast::{
        ArrayKind, AstArena, AttrPayload, AttrStyle, BoolLit, ClosedFlag, Constant, CustomIndexOp,
        DirectionFlag, Expr, ImplementationUnit, IndexBracket, IndexOpAccess, IndexOpArity,
        InjectivityFlag, InterfaceUnit, ModPath, MutableFlag, OverrideFlag, PolyVariantKind,
        PresenceFlag, PrivateFlag, QualIdent, RecFlag, RecordExprField, StructItem, Variance,
        VirtualFlag,
    },
    doc_ir::{
        DEFAULT_FORMAT_MARGIN, DEFAULT_INDENT_WIDTH, DocIR, DocstringFormatPolicy, FormatProfile,
        FormatStyleConfig, render_doc_ir,
    },
    format::{
        format_implementation_with_comments, format_interface_with_comments,
        format_ocaml_source_preserving_comments, format_ocaml_source_with_config,
    },
    parser::{parse_implementation, parse_interface},
    source_map::SourceMap,
    unparse::{
        parse_and_unparse_implementation, parse_and_unparse_interface, unparse_implementation,
        unparse_interface,
    },
};
use olang_types::{
    compiler::{
        ClassExprId, ClassTypeId, ExprId, LowerIdent, ModExprId, ModTypeId, OperatorIdent, PatId,
        SigItemId, StructItemId, TypeExprId, UpperIdent,
    },
    span::{ByteOffset, SourceSpan},
};

/// Non-panicking assertion helper.
///
/// # Arguments
/// * `cond` - Condition expected to hold.
/// * `msg` - Diagnostic message on failure.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `cond` is `false`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "parser_unparse_coverage",
            message: msg.to_owned(),
        })
    }
}

/// Clones any [`Clone`] value without triggering `clippy::clone_on_copy`.
///
/// # Arguments
/// * `val` - Value to clone.
///
/// # Returns
/// Cloned value.
fn clone_val<T: Clone>(val: &T) -> T {
    val.clone()
}

/// Exercises `Clone`, `Debug`, and `PartialEq` (`==` and `!=`) on a two-distinct-value pair.
///
/// # Arguments
/// * `a` - First enum variant.
/// * `b` - Distinct enum variant.
/// * `label` - Failure label.
///
/// # Errors
/// Returns [`OlangError`] if clone/eq/debug invariants fail.
fn check_enum_traits<T: Clone + Copy + Debug + PartialEq + Eq>(
    a: T,
    b: T,
    label: &str,
) -> OlangResult<()> {
    let a_cloned = clone_val(&a);
    let b_copy = b;
    check(
        a == a_cloned && a != b_copy && !format!("{a:?}{b:?}").is_empty(),
        label,
    )
}

/// Verifies `.ml` `parse -> unparse -> parse -> unparse` idempotence and `Clone`/`Debug` on the AST.
///
/// # Arguments
/// * `name` - Virtual `.ml` file name.
/// * `src` - OCaml 5.5.2 implementation snippet.
///
/// # Errors
/// Returns [`OlangError`] on parse failure or idempotence mismatch.
fn verify_ml_roundtrip(name: &str, src: &str) -> OlangResult<()> {
    let path = Path::new(name);
    let unit = parse_implementation(path, src)?;
    let cloned = ImplementationUnit::clone(&unit);
    check(!format!("{cloned:?}").is_empty(), name)?;
    let u1 = unparse_implementation(&cloned)?;
    let u2 = parse_and_unparse_implementation(path, &u1)?;
    check(u1 == u2, &format!("ml roundtrip mismatch in {name}"))
}

/// Verifies `.mli` `parse -> unparse -> parse -> unparse` idempotence and `Clone`/`Debug` on the AST.
///
/// # Arguments
/// * `name` - Virtual `.mli` file name.
/// * `src` - OCaml 5.5.2 interface snippet.
///
/// # Errors
/// Returns [`OlangError`] on parse failure or idempotence mismatch.
fn verify_mli_roundtrip(name: &str, src: &str) -> OlangResult<()> {
    let path = Path::new(name);
    let unit = parse_interface(path, src)?;
    let cloned = InterfaceUnit::clone(&unit);
    check(!format!("{cloned:?}").is_empty(), name)?;
    let u1 = unparse_interface(&cloned)?;
    let u2 = parse_and_unparse_interface(path, &u1)?;
    check(u1 == u2, &format!("mli roundtrip mismatch in {name}"))
}

/// Exercises all 15 AST flag enums and `AstArena` out-of-bounds error handling across all 9 IDs.
///
/// # Errors
/// Returns [`OlangError`] on unexpected test results.
#[test]
fn ast_flag_enums_and_arena_out_of_bounds_errors_covered() -> OlangResult<()> {
    check_enum_traits(BoolLit::False, BoolLit::True, "BoolLit")?;
    check_enum_traits(RecFlag::NonRecursive, RecFlag::Recursive, "RecFlag")?;
    check_enum_traits(MutableFlag::Immutable, MutableFlag::Mutable, "MutableFlag")?;
    check_enum_traits(PrivateFlag::Public, PrivateFlag::Private, "PrivateFlag")?;
    check_enum_traits(VirtualFlag::Concrete, VirtualFlag::Virtual, "VirtualFlag")?;
    check_enum_traits(OverrideFlag::Fresh, OverrideFlag::Override, "OverrideFlag")?;
    check_enum_traits(ClosedFlag::Closed, ClosedFlag::Open, "ClosedFlag")?;
    check_enum_traits(DirectionFlag::Upto, DirectionFlag::Downto, "DirectionFlag")?;
    check_enum_traits(Variance::Invariant, Variance::Covariant, "Variance1")?;
    check_enum_traits(Variance::Covariant, Variance::Contravariant, "Variance2")?;
    check_enum_traits(Variance::Contravariant, Variance::Bivariant, "Variance3")?;
    check_enum_traits(
        InjectivityFlag::NonInjective,
        InjectivityFlag::Injective,
        "InjectivityFlag",
    )?;
    check_enum_traits(
        ArrayKind::MutableOrInferred,
        ArrayKind::ImmutableIarray,
        "ArrayKind",
    )?;
    check_enum_traits(
        PolyVariantKind::Exact,
        PolyVariantKind::Open,
        "PolyVariantKind1",
    )?;
    check_enum_traits(
        PolyVariantKind::Open,
        PolyVariantKind::Closed,
        "PolyVariantKind2",
    )?;
    check_enum_traits(PresenceFlag::Absent, PresenceFlag::Present, "PresenceFlag")?;
    check_enum_traits(AttrStyle::ItemAt, AttrStyle::DeclAtAt, "AttrStyle1")?;
    check_enum_traits(AttrStyle::DeclAtAt, AttrStyle::FloatingAtAtAt, "AttrStyle2")?;
    check_enum_traits(IndexBracket::Paren, IndexBracket::Bracket, "IndexBracket1")?;
    check_enum_traits(IndexBracket::Bracket, IndexBracket::Brace, "IndexBracket2")?;
    check_enum_traits(
        IndexOpArity::Single,
        IndexOpArity::MultiIndex,
        "IndexOpArity",
    )?;
    check_enum_traits(IndexOpAccess::Get, IndexOpAccess::Set, "IndexOpAccess")?;
    check_enum_traits(
        FormatProfile::Default,
        FormatProfile::Janestreet,
        "FormatProfile",
    )?;
    check_enum_traits(
        DocstringFormatPolicy::NormalizeWhitespace,
        DocstringFormatPolicy::PreserveRaw,
        "DocstringFormatPolicy",
    )?;
    let custom_op = CustomIndexOp {
        op: Some(OperatorIdent::new("%")?),
        bracket: IndexBracket::Bracket,
        arity: IndexOpArity::MultiIndex,
        access: IndexOpAccess::Set,
    };
    check(
        custom_op == clone_val(&custom_op)
            && custom_op.canonical_name() == ".%[;..]<-"
            && !format!("{custom_op:?}").is_empty(),
        "CustomIndexOp canonical_name and traits",
    )?;

    let arena = AstArena::default();
    let arena_clone = AstArena::clone(&arena);
    check(!format!("{arena_clone:?}").is_empty(), "AstArena default")?;
    check(arena.get(ExprId::new(0)).is_err(), "ExprId oob")?;
    check(arena.get(PatId::new(0)).is_err(), "PatId oob")?;
    check(arena.get(TypeExprId::new(0)).is_err(), "TypeExprId oob")?;
    check(arena.get(ModExprId::new(0)).is_err(), "ModExprId oob")?;
    check(arena.get(ModTypeId::new(0)).is_err(), "ModTypeId oob")?;
    check(arena.get(ClassExprId::new(0)).is_err(), "ClassExprId oob")?;
    check(arena.get(ClassTypeId::new(0)).is_err(), "ClassTypeId oob")?;
    check(arena.get(StructItemId::new(0)).is_err(), "StructItemId oob")?;
    check(arena.get(SigItemId::new(0)).is_err(), "SigItemId oob")?;

    let bad_ml = ImplementationUnit {
        arena: AstArena::new(),
        items: vec![StructItemId::new(99)],
    };
    let bad_mli = InterfaceUnit {
        arena: AstArena::new(),
        items: vec![SigItemId::new(99)],
    };
    let empty_sm = SourceMap::new(Path::new("oob.ml"), "");
    check(unparse_implementation(&bad_ml).is_err(), "unparse ml oob")?;
    check(unparse_interface(&bad_mli).is_err(), "unparse mli oob")?;
    check(
        format_implementation_with_comments(None, &bad_ml, &[], &empty_sm).is_err(),
        "format ml oob",
    )?;
    check(
        format_interface_with_comments(None, &bad_mli, &[], &empty_sm).is_err(),
        "format mli oob",
    )
}

/// Exercises every `TypeExpr`, `TypeDecl`, `TypeExtension`, `ExceptionDecl`, and `ExternalDecl` form.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn types_declarations_extensions_and_ffi_roundtrip() -> OlangResult<()> {
    let src = r#"
[@@@ocaml.warning "-32"]
[@@@MyUpperAttr]
[@@@ocaml.module]
[@@@bare_floating]
[@@@typed_floating: int]
[%%item_ext]
[%%item_ext_val 42] [@@on_ext]
[%%item_ext_ty: string]

type abstract_t
type ('a, 'b, 'c) tri_t = 'a * 'b * 'c
type nonrec alias_t = _ * 'a * (x:int * y:string * bool)
type arrows = ~x:int -> ?y:string -> z:bool -> (int -> string)
type mod_arrow55 = (module M : S) -> M.t -> M.u
type ctors = int list * (int, string) M.N.result * (int, string, bool) tri_t * F(A)(B).t * #cls * 'a #cls * (int, bool) #M.cls
type attributed_ty = (float [@unboxed]) -> (int) [@untagged] -> unit
type obj_empty = <>
type obj_spaces = < >
type obj_nested_empty = < <> >
type obj_closed = < m1 : int; m2 : 'a 'b. 'a -> 'b >
type obj_open = < base_row; m3 : unit; .. >
type obj_only_dots = < .. >
type rec_alias = 'a list as 'a
type rec_alias_attr = ('a list as 'a [@alias_attr])
type poly_paren = ('a 'b. 'a -> 'b)
type pv_exact = [ `A | `B of int & string | `Obj of <> | base_pv ]
type pv_open = [> `Open1 | `Open2 of int ]
type pv_closed = [< `C1 of & int & bool | `C2 > `C1 `C2 ]
type pv_empty = [ ]
type pkg1 = (module S)
type pkg2 = (module M.N.S with type t = int and type M.u = string)

type (+'a, -'b, !'c, +!'d, -!'e, !+'f, !-'g, + !'h, - !'i, ! +'j, ! -'k, _) variance_params = unit
type !'a_1' inj_single_param = 'a_1'
type 'foo_1' primed_param = 'foo_1'
type 'a'' double_primed_param = 'a''
type[@type_attr] nonrec[@nonrec_attr] attr_t1 = int and[@and_attr] attr_t2 = string
type[@ext_lead_attr] exn += AttrExt of int
{%%quoted_item_ext|raw item payload|}
{%%quoted_delim_ext λ|utf8 payload|λ}
type priv_alias = private int
type open_ext = ..
type priv_open_ext = private ..
type ext_nominal55 = external "c_custom_handle\n"
type rec_decl = {
  f_imm : int;
  mutable f_at : int [@atomic] [@@decl_on_field];
  f_poly : 'x. 'x -> 'x
}
type priv_rec = private { pf : int }
type manifest_priv = orig_t = private { pf2 : int }
type manifest_pub = orig_t = { pf3 : int }
type adt_t =
  | C0
  | C1 of int * string
  | CRec of { ix : int } [@ctor_attr]
type priv_adt = private A1 | A2 of int
type _ gadt_t =
  | GNull : int gadt_t
  | GPoly : 'a 'b. 'a * 'b -> ('a * 'b) gadt_t
  | GCurried : int -> bool -> string gadt_t
  | GInline : { gx : int } -> int gadt_t
type 'a constrained_t = 'a list constraint 'a = int constraint 'a = int [@@unboxed]
type mutual1 = int and 'a mutual2 = 'a

type 'a M.ext_path += private | ExtA of 'a | ExtB : int M.ext_path [@@ext_attr]
type exn += PubExt of string

exception ExBare
exception ExTuple of int * bool
exception ExInline of { msg : string }
exception ExGadt : int -> exn
exception ExAlias = M.N.Sub.OrigEx [@@ex_attr]

external c_prim : (float [@unboxed]) -> (int [@untagged]) = "bc_fn" "nat_fn" [@@noalloc]
external ( |+> ) : int -> int -> int = {|raw_c_symbol|}
"#;
    verify_ml_roundtrip("types_full.ml", src)
}

/// Exercises every `Pattern`, `FuncParam`, `LetTypeConstraint`, and OCaml 5.3/5.4/5.5 pattern construct.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn patterns_params_and_constraints_roundtrip() -> OlangResult<()> {
    let src = r#"
let ( + ) a b = a
let ( = ) = ( = )
let ( := ) = ( := )
let ( += ) x = x
let ( mod ) = ( mod )
let ( land ) = ( land )
let ( lor ) = ( lor )
let ( lxor ) = ( lxor )
let ( lsl ) = ( lsl )
let ( lsr ) = ( lsr )
let ( asr ) = ( asr )
let ( or ) = ( or )
let ( ! ) x = x

let test_pats x =
  match x with
  | _ -> 0
  | v as v2 -> v2
  | 0 | -42 | +42 | 1l | 2L | 3n -> 1
  | -1.5 | +2.5 -> 2
  | 'a' | '\'' | '"' | '\\' | '\n' | '\r' | '\t' | '\b' | '\x01' -> 3
  | "str'\"\\\n\r\t\b\x00" | {|raw|} | {d|delimited|d} -> 4
  | true | false | () -> 5
  | '0' .. '9' | -5 .. +5 -> 6
  | (a, b) -> a + b
  | (~only_x:a) -> a
  | (~x:a, ~y, c) -> a + y + c
  | (~x:a, ~y, ..) -> a + y
  | [] | [_; _] | _ :: _ | (_ :: _) :: _ -> 7
  | None | Some None | Some -1 | Some +1 | Some (-1.5) | M.N.Pack (type a b) (x, y) -> 8
  | `Alpha | `Beta (_, _) -> 9
  | { M.f1 = p1; f2 : int = p2; f3 : 'a. 'a -> 'a; f4; f5 as f5_a; _ } -> p1 + p2 + f4 + f5_a
  | { only_field = 1 } -> 10
  | { _ } -> 11
  | [||] | [| _; _ |] | [|::|] | [|: _; _ :|] -> 12
  | (p : int) -> p
  | #my_row | #M.row -> 13
  | lazy (Some z) -> z
  | (module M) -> 14
  | (module _ : S with type t = int) -> 15
  | M.(a, b) -> a + b
  | M.() -> 0
  | M.N.[a; b] -> a + b
  | M.[| a; b |] -> a + b
  | M.{ f1 = a; _ } -> a
  | effect (Ping n), k when n > 0 -> n
  | exception ExBare -> 16
  | _ -> .

let params_fn
    (type a b)
    (module M : S)
    (module _ : S)
    (poly_f : 'x 'y. 'x -> 'y -> 'x)
    ~pun
    ~lbl:p1
    ~(tp)
    ~(tp_ty : int)
    ?opun
    ?olbl:p2
    ?olbl_def:(p3 = 10)
    ?olbl_ty:(p4 : int)
    ?olbl_both:(p5 : int = 20)
    ?(oq)
    ?(oq_def = 30)
    ?(oq_ty : int = 40)
    : int = pun + p1

let c_simple : int = 1
let c_poly : 'a 'b. 'a -> 'b -> 'a = fun a _ -> a
let c_loc : type a b. a -> b -> a = fun a _ -> a
let c_coerce :> obj_t = x
let c_both : sub_t :> sup_t = x
let ( let* ) m f = f m
let a, b = 1, 2
"#;
    verify_ml_roundtrip("patterns_full.ml", src)
}

/// Exercises every `Expr`, `LocalDeclItem` (5.5), `IndexBracket`, `ObjectBody`, and operator level.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn expressions_operators_objects_and_ocaml55_locals_roundtrip() -> OlangResult<()> {
    let src = r#"
;;
1 + 2 [@@eval_attr] ;;
let open M in 1 [@@top_local_attr] ;;
let x = 1 in x [@@top_let_attr] ;;

let expr_suite r arr str ba obj packed =
  let[@inline] a = 1 and[@inline] b = 2 in
  let rec[@inline] loop n = if n = 0 then 0 else loop (n - 1) in
  let* v1 = m1 and+ f_op p : int = m2 and* (u, v) = m3 in
  let type local_t = int in
  let nonrec type local_nt = int in
  let module LM (X : S) : R = M in
  let module type LMT = sig val z : int end in
  let module type LMT_Abs in
  let class lc = object end in
  let class type lct = object end in
  let exception LocalEx of int in
  let open M in
  let open! M in
  let fn1 = fun x ~y ?z : int -> x in
  let fn_op = fun ( + ) -> ( + ) 1 2 in
  let fn_arr = fun g : (int -> int) -> g in
  let fn2 = function | 0 -> 1 | n -> n in
  let call_res = f a ~lbl:1 ~b ?opt:2 ?z ~neg:~-1 in
  let call_attr = f ~b [@app_attr] in
  let tried = try call_res + call_attr + fn_op ( + ) with | LocalEx n -> n | _ -> 0 in
  let tup1 = (~solo:1) in
  let tup = (tup1, ~x:2, ~a, ~k:if true then 3 else 4, fun w -> w) in
  let lst = [1; 2] @ (1 :: 2 :: []) @ ((1 :: []) :: []) in
  let arrs = ([||], [| 1; 2 |], [|::|], [|: 1; 2 :|]) in
  let rec1 = { M.fa = 1; fb : int = 2; M.fc : int; a } in
  let rec2 = { rec1 with fa = 9 } in
  let _ = rec2.M.fa in
  rec2.fa <- 10;
  let _ = (arr.(0), str.[0], ba.{0, 1}, arr.%(0), arr.%[0], ba.%{0, 1}, arr.!+(0)) in
  arr.(0) <- 1;
  str.[0] <- 'z';
  ba.{0, 1} <- 5;
  let loc = [%atomic.loc r.f_at] in
  if true then ();
  let cond_v = if true then 1 else 2 in
  let unit_b = begin end in
  let seq_b = begin ignore unit_b; cond_v; end in
  while false do () done;
  for i = 0 to 2 do ignore i done;
  for _ = 2 downto 0 do () done;
  let casts = ((1 : int), (obj :> t1), (obj : t0 :> t1)) in
  let mcall = obj#ping in
  let inst = new M.my_cls in
  let imm1 = object (self)
    inherit! [int] base_cls 1 as super
    val! mutable virtual vx : int
    val virtual mutable vy : int
    val vz = 0
    method! private virtual vm : int
    method virtual private vm2 : int
    method m_act p : int = vz <- p; {< >}; {< vz = p; a >}
    initializer ()
    constraint 'a = int
  end in
  let imm2 = object (self : 'self) end in
  let pk1 = (module M) in
  let pk2 = (module M : S with type t = int) in
  let _ = (assert true, lazy 42, [%e0], [%e1 99], [%e2: int], (a [@expr_attr])) in
  let ops =
    (-1) + (-. 1.0) + (+1) + (+. 1.0) + (~- 1) + (~-. 1.0) + (~+ 1) + (~+. 1.0);
    r := !r;
    let b_ops = (true || false) or (true && false) & (1 = 2) && (1 != 2) in
    let n_ops = ("a" ^ "b", 2 ** 3, 9 * 3 / 2 % 2 + 4 - 1) in
    let kw_ops = (7 mod 3) land (1 lor 2) lxor (1 lsl 2) lsr 1 asr 1 in
    let open_rhs = 1 + let z = 2 in z in
    (M.(), M.(a + b), M.[a; b], M.[| a; b |], M.{ fa = 1 }, M.{< vz = 1 >}, M.begin a; b end, M.N.( + ), M.N.Ctor, Ctor 1, `Tag, `Tag 1, b_ops, n_ops, kw_ops, open_rhs, 2 ** 3 #+ 4 ## 5)
  in
  let ppx_and_attrs =
    let%lwt lx = 1 and%lwt ly = 2 in
    let%ext open M in
    let f_ppx = fun%lwt[@fun_a] z -> z in
    let fn_ppx = function%lwt[@fn_a] | 0 -> 1 | n -> n in
    let m_ppx = match%lwt[@match_a] lx with | 0 -> ly | n -> n in
    let t_ppx = try%lwt[@try_a] m_ppx with | _ -> 0 in
    let i_ppx = if%lwt[@if_a] true then t_ppx else 0 in
    let b1 = begin%b_ext end in
    let b2 = begin%b_ext[@b_a] i_ppx end in
    let b3 = begin[@b_unit_a] end in
    let q_ext = {%sql|SELECT 1|} in
    let q_utf8 = {λ|hello|λ} in
    (f_ppx, fn_ppx, b1, b2, b3, q_ext, q_utf8)
  in
  (tried, tup, lst, arrs, loc, seq_b, casts, mcall, inst, imm1, imm2, pk1, pk2, ops, ppx_and_attrs)
"#;
    verify_ml_roundtrip("exprs_full.ml", src)
}

/// Exercises every module, functor, class, class-type, and `.mli` `SigItem` construct.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn modules_functors_classes_and_interfaces_roundtrip() -> OlangResult<()> {
    let impl_source = r"
module Empty = struct end
module[@mod_lead_attr] AttrMod = Empty
module%ppx_m PpxMod = Empty
module%ppx_mt type PpxMT = sig end
module%ppx_mr rec PpxRA : sig end = struct end
module[@mt_lead1] type[@mt_lead2] AttrMT = sig end
module[@mr_lead1] rec[@mr_lead2] AttrRA : sig end = struct end and[@mr_and] AttrRB : sig end = struct end
let%ppx_top ppx_v = 1 and%ppx_top ppx_v2 = 2
let%ppx_top_in ppx_x = 1 in ppx_x
let%ppx_top_open open Empty in 1
module _ = Empty
module FunM () (X : S) (_ : S) : R = functor () (Y : S) -> (Empty : S)
module AppM = FunM () (Empty) ((val packed)) ((val packed : S with type t = int)) ((Empty))
module rec RecA : sig val x : int end = struct ;; let x = 1 ;; end [@@rec_attr]
  and RecB : M.N.S = Empty

module type UpperS = sig end [@@mt_attr]
module type lower_s =
  (UpperS)
    with type ('a, 'b) M.t = private int
    and type u = int
    and type v := string
    and module Sub = M.N
    and module Sub2 := F(A)
module type OfEmpty = module type of Empty
module type FunSig1 = functor () (X : S) -> R
module type FunSig2 = () -> (X : S) -> (_ : S) -> S1 -> S2
module type AbsMT

open Empty [@@open_attr]
open! Empty
include Empty [@@inc_attr]

class virtual ['a, +'b] c1 x ?y : ct0 =
  let lv1 = 1 and lv2 = 2 in
  let rec lf z = lf z in
  fun w ->
    (([int, string] M.base_c 1 ~lbl:2 ?opt:3) :
      object ('self)
        inherit ct0
        val mutable virtual iv1 : int
        val virtual mutable iv2 : int
        method private virtual mv1 : 'x. 'x -> 'x
        method virtual private mv2 : int
        constraint 'a = int
      end) [@@cls_attr]
and c2 = (c1)

class type virtual ['a, 'b] ct1 =
  ?opt:int -> lbl:string -> int * bool -> int list -> int -> [int, bool] M.other_ct [@@ct_attr]
and ct2 = M.plain_ct
";
    verify_ml_roundtrip("modules_classes.ml", impl_source)?;

    let intf_source = r#"
;;
[@@@sig_floating "doc"]
[%%sig_ext: int] [@@sig_ext_attr]

val v_id : int [@@val_attr]
val[@val_post_attr] v_post : int
val ( + ) : int -> int -> int
external ext_s : int -> int = "c_s"

type t1 = int and t2 = string
type nonrec t3 = t1
type exn += SigExt of int
exception SigExn of string

module SubM () (X : S) : S [@@m_attr]
module[@m_post] SubPost : S
module _ : S
module AliasM = M.N.Target
module rec SRecA : S and SRecB : M.S
module[@sr_post1] rec[@sr_post2] SRecC : S
module type SubS = sig val k : int end [@@ms_attr]
module[@ms_post1] type[@ms_post2] SubSPost = sig end
module type lower_abs

open M.N [@@so_attr]
open! F(A)
include S [@@si_attr]

class virtual ['a] sc1 : object val x : int end and sc2 : sc1
class type virtual ['a] sct1 = object method m : int end and sct2 = sct1
"#;
    verify_mli_roundtrip("interface_full.mli", intf_source)
}

/// Exercises negative syntax-error diagnostics across types, patterns, expressions, and modules.
///
/// # Errors
/// Returns [`OlangError`] if any invalid OCaml snippet unexpectedly parses.
#[test]
fn parser_rejects_malformed_constructs_cleanly() -> OlangResult<()> {
    let bad_ml = [
        "let x : = 1",
        "class c : ct",
        "let _ = match x with | effect E -> 0",
        "let f : type a -> a = fun x -> x",
        "type _ t = C : { x : int }",
        "let type t = int 42",
        "exception 42",
        "exception E = M.x",
        "exception BadOf of int +",
        "open !+ M",
        "let _ = let* x = 1 let* y = 2 in x",
        "let _ = * 1",
        "let _ = { r with }",
        "let _ = fun x : int + -> x",
        "let _ = fun x : lbl:int",
        "let _ = fun x : int * bool + -> x",
        "type t = int as 42",
        "type t = x:int",
        "type t = (+) a",
        "type (int) t = int",
        "type !* 'a t = 'a",
        "type ! * 'a t = 'a",
        "type + !* 'a t = 'a",
        "type ('a, *) t = 'a",
        "type ('a, !* 'b) t = 'a",
        "let% 42 = 1",
        "type t = < m : int +",
        "type t = [< `A + ]",
        "type t = [ `A of int + ]",
        "type M.t = int",
        "type t = external \"\"",
        "type t = external 42",
        "type t = external \"\\xff\"",
        "type t = {}",
        "type _ t = Bad : int * string",
        "type _ t = Bad : int -> string * bool",
        "module type S = T with val x = 1",
        "let 1 .. = 2",
        "let + 'a' = 1",
        "let Some + 'a' = x",
        "let Some * 1 = x",
        "let _ = match x with | * -> 0",
        "let {} = 1",
        "let ( + = 1",
        "let ()",
        "let [@42] x = 1",
        "let [@a.] x = 1",
        "let type exn += Bad in 1",
        "let _ = for i = 1 step 2 do () done",
        "let _ = (1 + 2) <- 3",
        "let _ = a.M",
        "type _ t = C : type a -> int t",
        "let ( .9 ) = 1",
        "let ( .%( ] ) = 1",
        "let ( .%() + ) = 1",
        "let _ = a.%x",
        "let _ = ;",
        "let _ = {}",
        "let _ = [%atomic.loc 42]",
        "let _ = object 42 end",
        "module type 42",
        "val x : int",
    ];
    let p_ml = Path::new("bad.ml");
    for snippet in &bad_ml {
        check(parse_implementation(p_ml, snippet).is_err(), snippet)?;
    }

    let bad_mli = [
        "let x = 1",
        "class type ct = object 42 end",
        "class type ct = M.Bad",
        "class type ct = c + d",
        "val 42 : int",
        "module M ? S",
    ];
    let p_mli = Path::new("bad.mli");
    for snippet in &bad_mli {
        check(parse_interface(p_mli, snippet).is_err(), snippet)?;
    }
    Ok(())
}

/// Exercises `format_ocaml_source_preserving_comments` across shebangs, `.ml`/`.mli`, comments, and errors.
///
/// # Errors
/// Returns [`OlangError`] if comment preservation, idempotence, or error diagnostics fail.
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
/// Returns [`OlangError`] on parse/unparse or AST assertion failure.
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
/// Returns [`OlangError`] if any expected AST node is absent.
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
/// Returns [`OlangError`] on parse/unparse failure.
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
/// Returns [`OlangError`] on layout or configuration failure.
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
/// Returns [`OlangError`] on unexpected rendering output.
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
/// Returns [`OlangError`] on layout or idempotence failure.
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
/// Returns [`OlangError`] on formatting or idempotence failure.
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
/// Returns [`OlangError`] on formatting, parsing, or idempotence failure.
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
/// Returns [`OlangError`] on parse or format failure.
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
/// Returns [`OlangError`] if any roundtrip or trait assertion fails.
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
