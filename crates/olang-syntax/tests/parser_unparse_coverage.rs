// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Comprehensive AST, parser, and canonical unparser coverage tests for `olang-syntax`.

use std::fmt::Debug;
use std::path::Path;

use olang_error::{OlangError, OlangResult};
use olang_syntax::{
    ast::{
        ArrayKind, AstArena, AttrStyle, BoolLit, ClosedFlag, DirectionFlag, ImplementationUnit,
        IndexBracket, InjectivityFlag, InterfaceUnit, MutableFlag, OverrideFlag, PolyVariantKind,
        PresenceFlag, PrivateFlag, RecFlag, Variance, VirtualFlag,
    },
    format::{
        format_implementation_with_comments, format_interface_with_comments,
        format_ocaml_source_preserving_comments,
    },
    parser::{parse_implementation, parse_interface},
    source_map::SourceMap,
    unparse::{
        parse_and_unparse_implementation, parse_and_unparse_interface, unparse_implementation,
        unparse_interface,
    },
};
use olang_types::compiler::{
    ClassExprId, ClassTypeId, ExprId, ModExprId, ModTypeId, PatId, SigItemId, StructItemId,
    TypeExprId,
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
            && f1.contains("let a = ( + ) 1 2;; (* trailing on a *)\n")
            && f1.contains("(* inside c *)\nlet c = 4;; (* trailing on c *)\n")
            && f1.ends_with("(* Footer comment *)\n"),
        "ml formatter preserves shebang and all comment positions idempotently",
    )?;

    let intf_src = "(** Interface doc *)\nval x : int (* x doc *)\n(* end mli *)\n";
    let intf_path = Path::new("api.mli");
    let mf1 = format_ocaml_source_preserving_comments(intf_path, intf_src)?;
    let mf2 = format_ocaml_source_preserving_comments(intf_path, &mf1)?;
    check(
        mf1 == mf2
            && mf1.contains("(** Interface doc *)\n")
            && mf1.contains("val x : int;; (* x doc *)\n")
            && mf1.ends_with("(* end mli *)\n"),
        "mli formatter preserves comments idempotently",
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
