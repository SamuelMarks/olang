// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Classes, subtyping, recursive modules, checker expressions, and first-class package coverage.

use super::final_rows_and_unify::{check, dummy_site, run_impl};
use olang_error::OlangResult;
use olang_sema::SemaConfig;
use olang_sema::auto_open_pervasive_stdlib;
use olang_sema::check_implementation;
use olang_sema::checker::TypeChecker;
use olang_sema::checker::peel_arrow_codomain;
use olang_sema::classes::check_subtype;
use olang_sema::modules::check_sig_subsumption;
use olang_sema::modules::check_struct_items;
use olang_sema::modules::refine_unpacked_package_sig;
use olang_sema::modules::terminal_mod_name;
use olang_sema::resolve::LexicalEnv;
use olang_sema::resolve::SymbolTable;
use olang_sema::resolve::bootstrap_prelude;
use olang_sema::types::ClassInfo;
use olang_sema::types::ModuleSigBody;
use olang_sema::types::ObjMethodEntry;
use olang_sema::types::ObjRowId;
use olang_sema::types::ObjRowState;
use olang_sema::types::PolyRowId;
use olang_sema::types::PolyRowState;
use olang_sema::types::PolyTagSpec;
use olang_sema::types::PrimTy;
use olang_sema::types::SemFunctorParam;
use olang_sema::types::SemSig;
use olang_sema::types::SemTypeKind;
use olang_sema::types::SigOrderedItem;
use olang_sema::types::SkolemOrigin;
use olang_sema::types::Ty;
use olang_sema::types::TypeArena;
use olang_sema::types::TypeDeclInfo;
use olang_sema::types::TypeId;
use olang_sema::types::TypeScheme;
use olang_sema::types::UnboxedFlag;
use olang_sema::types::builtin_stamps;
use olang_sema::unify::UnifyMode;
use olang_sema::unify::unify;
use olang_syntax::ast::ClosedFlag;
use olang_syntax::ast::InjectivityFlag;
use olang_syntax::ast::ModPath;
use olang_syntax::ast::ParamLabel;
use olang_syntax::ast::PolyVariantKind;
use olang_syntax::ast::PresenceFlag;
use olang_syntax::ast::PrivateFlag;
use olang_syntax::ast::Variance;
use olang_syntax::ast::VirtualFlag;
use olang_syntax::parser::parse_implementation_with_source_map;
use olang_types::compiler::LabelIdent;
use olang_types::compiler::StampId;
use olang_types::compiler::TypeLevel;
use olang_types::compiler::UpperIdent;
use olang_types::span::ByteOffset;
use olang_types::span::SourceSpan;
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::path::Path;

/// Verifies class declarations, method inheritance visibility, and `:>` subtyping branches.
///
/// # Errors
/// Propagates unexpected semantic errors.
#[test]
pub(super) fn classes_and_subtyping_branches() -> OlangResult<()> {
    let src = r"
class [_] anon_cls = object method m = 1 end
class type [_] anon_ct = object method m : int end
class c_nt (type a) (x : int) = object
  inherit anon_cls
  method private m = x
  method n (type b) (y : int) : int = x + y
  method f_loc : type c. c -> c = fun z -> z
end
class virtual vc_coerce = object
  method virtual g_coerce : < a : int; b : int > :> < a : int >
end
type 'a sub_al = < a : 'a; b : int >
type 'a sup_al = < a : 'a >
let c_left (x : int sub_al) = (x :> < a : int >)
let c_right = (object method a = 1 method b = 2 end :> int sup_al)
type nom = NomA
let c_same_nom = (NomA :> nom)
type -'a contra_box = CB
let c_contra = (CB : < a : int > contra_box :> < a : int; b : int > contra_box)
let c_inv = (ref 1 :> int ref)
let c_open_pv = ((`A : [ `A | `B ]) :> [> `A ])
";
    run_impl(src)?;

    let cls_errs = [
        "class virtual vc = object method m = 1 end let _ = new vc",
        "type a = A type b = B let _ = (A :> b)",
        "let _ = ((1, 2) :> int * int * int)",
        "let _ = ((~x:1, 2) :> y:int * int)",
        "let _ = ((fun ~x:a -> a) :> int -> int)",
        "let _ = ([1] :> int option)",
    ];
    for c in cls_errs {
        check(run_impl(c).is_err(), c)?;
    }

    let mut arena = TypeArena::new();
    let site = dummy_site();
    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));
    check_subtype(&mut arena, int_ty, int_ty, &site)?;

    let mut priv_sup_m = BTreeMap::new();
    priv_sup_m.insert(
        String::from("secret"),
        ObjMethodEntry {
            ty: int_ty,
            visibility: PrivateFlag::Private,
        },
    );
    let (_, obj_empty) = arena.alloc_obj_row(ObjRowState {
        methods: BTreeMap::new(),
        open_flag: ClosedFlag::Closed,
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    let (_, obj_priv_sup) = arena.alloc_obj_row(ObjRowState {
        methods: priv_sup_m,
        open_flag: ClosedFlag::Closed,
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    check_subtype(&mut arena, obj_empty, obj_priv_sup, &site)?;

    let l1 = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::LIST,
        display_name: String::from("list"),
        args: vec![int_ty],
    });
    let l2 = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::LIST,
        display_name: String::from("list"),
        args: vec![int_ty, int_ty],
    });
    check(
        check_subtype(&mut arena, l1, l2, &site).is_err(),
        "list arity",
    )
}

/// Verifies module signatures, functors, `with` constraints, and `module rec` Tarjan SCC paths.
///
/// # Errors
/// Propagates unexpected semantic errors.
#[test]
pub(super) fn modules_signatures_and_tarjan_branches() -> OlangResult<()> {
    let src = r"
module IdF (X : sig end) = struct end
open IdF
module type S_OPEN = sig open IdF end
module type F_SIG = functor () -> sig end
module type S_INC = sig include F_SIG end
module AnonArg (_ : sig type t end) = struct end

module type S_WITH = sig
  type 'a t
  type _ u
  type _ w
  module Other : sig end
  module Sub : sig type t type only_old end
  module FSub : functor () -> sig end
end
module Target = struct type t = int type extra = bool end
module TargetF () = struct end
module type S_W1 = S_WITH with type 'a t = 'a list
module type S_W2 = S_WITH with type _ u = int and type _ w := bool
module type S_W3 = S_WITH with module Sub := Target and module FSub := TargetF

module PolySig : sig val id : 'a -> 'a end = struct let id x = x end
module MultiAbs : sig type a type b end = struct type a = int type b = bool end
module ParamSealed : sig type 'a t end = struct type 'a t = 'a list end
module GenMulti () = struct type a = int type b = bool end
module GM = GenMulti ()
module GenParam () = struct type 'a box = 'a list end
module GP = GenParam ()

module Curried (A : sig type t end) (B : sig type u end) = struct type r = A.t * B.u end
module CA = Curried (struct type t = int end)

module ApplyHO (F : F_SIG) = struct type t = int end
module RHO = ApplyHO (functor () -> struct end)

module ParamHolder = struct type 'a p = 'a list end
module MakeP (X : sig type p end) = struct type out = X.p end
module RP = MakeP (struct type p = int end)

module type S_UNIT = sig end
module type RICH = sig
  type t
  val f : (module S : S_UNIT) -> t
  val p : ('a. 'a -> t) list
  val pv : [ `N | `S of t | `C of t & int ]
  val lst : t list
end
module SealedRich : RICH = struct
  type t = int
  let f (module S : S_UNIT) = 0
  let p = []
  let pv = (`N : [ `N | `S of int | `C of int & int ])
  let lst = [1]
end
";
    run_impl(src)?;

    check(
        run_impl("module BadMan : sig type t = int end = struct type t end").is_err(),
        "expected manifest mismatch",
    )?;
    let mp_apply = ModPath::Apply(
        Box::new(ModPath::Ident(UpperIdent::new("F")?)),
        Box::new(ModPath::Ident(UpperIdent::new("Arg")?)),
    );
    check(terminal_mod_name(&mp_apply) == "F", "expected terminal F")?;

    check_rec_modules_and_ghost_stamps()
}

/// Covers `module rec` dependency walker arms and unregistered `StampId` module helpers.
///
/// # Errors
/// Propagates unexpected errors.
pub(super) fn check_rec_modules_and_ghost_stamps() -> OlangResult<()> {
    let rec_src = r"
module Ext = struct
  let v = 1
  module Sub = struct let w = 2 end
end
module IdExt (X : sig val v : int end) = struct let z = X.v end
module GenUnit () = struct let u = 0 end
module type PKG_S = sig val k : int end
let pkg_val = (module struct let k = 1 end : PKG_S)
type _ g_unit = GUnit : unit g_unit | GInt : int g_unit

module rec RF : functor () -> sig end = functor () -> struct end
and A : sig val f : unit g_unit -> int end = struct
  module UseRF = RF ()
  module InnerF (X : sig end) = struct
    module NestedInFunctor = struct end
    let y = B.g 1
  end
  module InnerM = GenUnit ()
  module InnerApp = IdExt (Ext)
  module Unp = (val pkg_val : PKG_S)
  include struct let inc_v = Ext.v end
  open Ext
  ;; B.g 0
  let () =
    let helper x = B.g x in
    let plain = Ext.Sub.w in
    let _ = (helper 1, plain) in
    ()
  let f : unit g_unit -> int = function
    | GUnit -> B.g 0
    | _ -> .
end
and B : sig val g : int -> int end = (struct
  let g x = if x <= 0 then 0 else A.f GUnit
end : sig val g : int -> int end)
";
    run_impl(rec_src)?;

    let sub_src = r"
module M : GHOST_SIG = struct type ghost = int end
module F (X : GHOST_SIG) = struct end
module MakeG () : GHOST_SIG = struct type ghost = int end
module RG = MakeG ()
type use_qual_ghost = GMod.ghost
module TakeGhost (X : sig type ghost end) = struct type res = X.ghost end
module RTake = TakeGhost (GMod)
type ghost_t += GhostCtor
let use_ghost (v : ghost_t) = v.missing
";
    let (parsed, sm) = parse_implementation_with_source_map(Path::new("ghost_mod.ml"), sub_src)?;
    let mut arena = TypeArena::new();
    let mut env = LexicalEnv::new();
    let mut syms = SymbolTable::new();
    bootstrap_prelude(&mut arena, &mut env);

    let mut gbody = ModuleSigBody::default();
    gbody
        .types
        .insert(String::from("ghost"), StampId::new(9999));
    let gsig = arena.alloc_sig(SemSig::Structure(Box::new(gbody)));
    let gmod_st = arena.fresh_stamp();
    env.insert_mod_type("GHOST_SIG", gsig, None);
    env.insert_module("GMod", gmod_st, gsig, None);
    env.insert_type("ghost_t", StampId::new(9999), None);

    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));
    let fn_sig = arena.alloc_sig(SemSig::Functor {
        param: SemFunctorParam::Unit,
        result: gsig,
    });
    let _ = refine_unpacked_package_sig(&mut arena, fn_sig, &[(String::from("x"), int_ty)])?;
    let _ = refine_unpacked_package_sig(&mut arena, gsig, &[(String::from("unknown"), int_ty)])?;

    let mut tc = TypeChecker::new(&parsed.arena, &sm, &mut arena, &mut env, &mut syms);
    let zspan = SourceSpan::from_ordered(ByteOffset::new(0), 0);
    let _ = check_sig_subsumption(&mut tc, gsig, gsig, zspan)?;
    for &item in &parsed.items {
        let _ = check_struct_items(&mut tc, &[item]);
    }
    Ok(())
}

/// Verifies expression, pattern, GADT declaration, and `let rec` safety branches in `checker.rs`.
///
/// # Errors
/// Propagates unexpected semantic errors.
#[test]
pub(super) fn checker_expressions_patterns_and_let_rec_branches() -> OlangResult<()> {
    let valid = r#"
type opt_arrow = ?x:int -> int -> int
class ['a] pcls (x : 'a) = object method get = x end
type use_pcls = int #pcls
type base_obj = < a : int >
type ext_obj = < base_obj ; b : bool >
type non_obj_inh = < int ; b : bool >
type non_pv_inh = [ int | `A ]
type 'a shadow_poly = { pf : 'a. 'a -> 'a; keep : 'a }
let use_pf (r : int shadow_poly) = (r.pf 1, r.pf "ok")

module type S_PACK = sig val x : int end
module type S_TWO = sig type a type b end
type pkg_two = (module S_TWO with type b = bool and type a = int)
let obj_mod_params = object
  method m1 (module M : S_PACK) = M.x
  method m2 (module _ : S_PACK) = 0
  method m3 : int = 42
end

type 'a r_base = { rx : 'a; ry : int }
type 'a r_alias = 'a r_base
let proj_alias (v : int r_alias) = v.rx
let destruct_rec { rx; ry = y_val } = rx + y_val

let iarr_pat (a : int iarray) = match a with [|: x :|] -> x | _ -> 0
module IdF_Pat (X : sig end) = struct end
let open_functor_pat x = match x with IdF_Pat.(y) -> y
let unp1 p = match p with (module M : S_PACK) -> M.x
let unp2 p = match p with (module _ : S_PACK) -> 0
type ir_t = IR of { a : int }
let ir_alias = function IR ({ a } as _whole) -> a
let ir_val = IR { a = 42 }

let rec _ = fun x -> x
let anon_mod_fn (module _ : S_PACK) = 42
let annot_fun = fun (x : int) : int -> x
let neg_ident = let n = 5 in - n
let opt_f ?(a = 1) ~b c = a + b + c
let partial_opt = opt_f ~b:2
let trail_opt x ?(y = 0) = x + y
let erased_trail = trail_opt 10

type rgb = Rgb of int * int * int
let color = Rgb (1, 2, 3)

type _ exp_g = Explicit : 'a. 'a -> 'a exp_g
type 'a open_t = ..
type 'a open_t += BoxOpen of 'a
type _ open_t += WildOpen
type _ alias_g = AG : (int as 'a) -> 'a alias_g
type _ wild_g = WG : _ wild_g
module type S_EMPTY = sig type t end
type _ rich_g =
  RG : (('a -> 'a) * ((module M : S_EMPTY) -> 'b) * < m : 'c; pm : 'h. 'h -> 'i > * [ `N | `S of 'd | `C of 'e & 'f ] * (module S_EMPTY with type t = 'g)) rich_g

let ext_seed = 7
let id_fn z = z
module QualSeed = struct let q = 7 end
let rec rec_with_param x = if x <= 0 then 0 else rec_with_param (x - 1)
let rec (ra, rb) = (1, 2)
let rec r_ext = ext_seed
let rec r_qual_id = QualSeed.q
let rec r_cons = 1 :: r_cons
let rec r_clean = id_fn 42
let rec r_qual_app = id_fn QualSeed.q
type r_pun_t = { self_f : int; other_f : int }
let self_f = 10
let rec r_pun = { self_f; other_f = 20 }
"#;
    run_impl(valid)?;

    check_checker_error_and_helper_branches()
}

/// Covers remaining error diagnostics and helper edge branches in `checker.rs`.
///
/// # Errors
/// Propagates unexpected errors.
pub(super) fn check_checker_error_and_helper_branches() -> OlangResult<()> {
    let err_cases = [
        "let _ = match (1, \"hi\") with (x, _) | (_, x) -> x",
        "type ex = Ex : 'a -> ex let _ = fun (Ex x) -> x",
        "type ex = Ex : 'a -> ex let bad_ex (Ex x) = x",
        "type ex = Ex : 'a -> ex let bad_loc (Ex x) : type a. _ = x",
        "type abs_t type r = { rx : int } let f (v : abs_t) = v.rx",
        "let bad p = match p with (module M) -> 0",
        "let _ = (fun x -> x : int)",
        "let _ = (fun ~a:x -> x : b:int -> int)",
        "let _ = ((module struct end) : int)",
        "let _ = ((function 0 -> 1 | _ -> 2) : int)",
        "let req_f ~a ~b = a + b let _ = req_f 10",
        "let req_f ~a = a + 1 let _ = req_f ~wrong:10",
        "let _ = ((1, 2) : int * int * int)",
        "type _ bad_g = BadG : int",
        "let rec bad = bad",
        "let id z = z let rec bad_cons = (id bad_cons) :: []",
        "let id z = z let rec bad_tup = (1, id bad_tup)",
        "type r = { a : r } let id z = z let rec bad_r = { a = id bad_r }",
        "let rec bad_app = bad_app 1",
        "[%%custom_item]",
        "let ext_expr = [%my_ext]",
    ];
    for c in err_cases {
        check(run_impl(c).is_err(), c)?;
    }

    let src = "let a = weird_opt ~x:1 let b = list_opt ~x:[1] let _ = new semi_vc";
    let (parsed, sm) = parse_implementation_with_source_map(Path::new("weird_opt.ml"), src)?;
    let mut arena = TypeArena::new();
    let mut env = LexicalEnv::new();
    let mut syms = SymbolTable::new();
    bootstrap_prelude(&mut arena, &mut env);

    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));
    check(
        peel_arrow_codomain(&arena, int_ty, 2)? == int_ty,
        "peel int",
    )?;

    let lbl_x = LabelIdent::new("x")?;
    let weird_arr = arena.alloc(Ty::Arrow {
        label: ParamLabel::Optional(lbl_x.clone()),
        domain: int_ty,
        codomain: int_ty,
    });
    let int_list = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::LIST,
        display_name: String::from("list"),
        args: vec![int_ty],
    });
    let list_arr = arena.alloc(Ty::Arrow {
        label: ParamLabel::Optional(lbl_x),
        domain: int_list,
        codomain: int_ty,
    });
    env.insert_value("weird_opt", TypeScheme::mono(weird_arr), None);
    env.insert_value("list_opt", TypeScheme::mono(list_arr), None);

    let cls_st = arena.fresh_stamp();
    let (_, obj_ty) = arena.alloc_obj_row(ObjRowState {
        methods: BTreeMap::new(),
        open_flag: ClosedFlag::Closed,
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    env.insert_class(
        ClassInfo {
            name: String::from("semi_vc"),
            stamp: cls_st,
            virtual_flag: VirtualFlag::Concrete,
            type_params: Vec::new(),
            constructor_ty: obj_ty,
            public_methods: BTreeMap::new(),
            private_methods: BTreeMap::new(),
            virtual_members: BTreeSet::from([String::from("vm")]),
            inst_vars: BTreeMap::new(),
        },
        None,
    );

    let mut tc = TypeChecker::new(&parsed.arena, &sm, &mut arena, &mut env, &mut syms);
    if let [it0, it1, it2] = parsed.items.as_slice() {
        let _ = check_struct_items(&mut tc, &[*it0, *it1])?;
        check(
            check_struct_items(&mut tc, &[*it2]).is_err(),
            "expected semi_vc virtual error",
        )?;
    }
    Ok(())
}

/// Covers 100% of branches in `apply_package_constraints_to_sig`, `check_pack_module_expr`,
/// and `unify_package_types` (including `$anon` left/right, functor sigs, missing members, and manifest checks).
///
/// # Errors
/// Propagates unexpected semantic or arena failures.
#[test]
pub(super) fn package_constraints_and_anon_unification_all_branches_covered() -> OlangResult<()> {
    let ok_src = r"
module type S = sig
  type a
  type other
  val x : a
end
module M : S with type a = int = struct
  type a = int
  type other = string
  let x = 42
end
let p1 = (module M : S with type a = int)
let p2 : (module S with type a = int) = (module M)
let use_both () =
  let raw1 = (module M) in
  let raw2 = (module M) in
  let k1 : (module S with type a = int) = raw1 in
  let eq_left = fun (q : (module S with type a = int)) -> if true then q else raw2 in
  let (module U : S with type a = int) = eq_left k1 in
  U.x
";
    let typed = check_implementation(Path::new("pkg_ok.ml"), ok_src, &SemaConfig::default(), None)?;
    let cmi_txt = olang_sema::emit_verified_cmi(
        &typed,
        Path::new("pkg_ok.ml"),
        &SemaConfig::default(),
        None,
    )?;
    check(
        cmi_txt.contains("type a = int"),
        "with type a = int preserved in canonical .ocmi signature",
    )?;

    let bad_pack_explicit = r#"
module type S = sig type a val x : a end
module M = struct type a = string let x = "no" end
let bad = (module M : S with type a = int)
"#;
    let bad_pack_expected = r#"
module type S = sig type a val x : a end
module M = struct type a = string let x = "no" end
let bad : (module S with type a = int) = (module M)
"#;
    for bad_src in [bad_pack_explicit, bad_pack_expected] {
        check(
            check_implementation(
                Path::new("pkg_bad.ml"),
                bad_src,
                &SemaConfig::default(),
                None,
            )
            .is_err(),
            "incompatible with type constraint on packed module rejected",
        )?;
    }

    verify_synthetic_package_unify_branches()
}

/// Exercises synthetic `TypeArena` branches of `apply_package_constraints_to_sig` and `unify_package_types`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if any expected error branch unexpectedly succeeds.
pub(super) fn verify_synthetic_package_unify_branches() -> OlangResult<()> {
    let mut arena = TypeArena::new();
    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));
    let str_ty = arena.alloc(Ty::Prim(PrimTy::String));

    let empty_sig = arena.alloc_sig(SemSig::Structure(Box::default()));
    let func_sig = arena.alloc_sig(SemSig::Functor {
        param: SemFunctorParam::Unit,
        result: empty_sig,
    });
    let unchanged = olang_sema::modules::apply_package_constraints_to_sig(
        &mut arena,
        func_sig,
        &[(String::from("a"), int_ty)],
    )?;
    check(unchanged == func_sig, "functor sig returned unchanged")?;

    let st_a = arena.fresh_stamp();
    arena.register_type_decl(TypeDeclInfo {
        stamp: st_a,
        display_name: String::from("a"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: None,
        kind: SemTypeKind::Abstract,
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let mut targ_body = ModuleSigBody::default();
    targ_body.types.insert(String::from("a"), st_a);
    targ_body
        .ordered_items
        .push(SigOrderedItem::Type(String::from("a"), st_a));
    targ_body
        .ordered_items
        .push(SigOrderedItem::Type(String::from("b"), st_a));
    targ_body
        .ordered_items
        .push(SigOrderedItem::Value(String::from("v")));
    targ_body.values.insert(
        String::from("v"),
        olang_sema::types::SigValueEntry {
            scheme: TypeScheme::mono(int_ty),
            symbol_id: None,
        },
    );
    let targ_sig = arena.alloc_sig(SemSig::Structure(Box::new(targ_body)));
    let _ = olang_sema::modules::apply_package_constraints_to_sig(
        &mut arena,
        targ_sig,
        &[(String::from("missing"), int_ty)],
    )?;

    let pkg_s = arena.alloc(Ty::Package {
        sig_name: String::from("S"),
        sig_id: targ_sig,
        constraints: vec![(String::from("a"), int_ty)],
    });
    let pkg_t = arena.alloc(Ty::Package {
        sig_name: String::from("T"),
        sig_id: empty_sig,
        constraints: Vec::new(),
    });
    let pkg_anon_func = arena.alloc(Ty::Package {
        sig_name: String::from("$anon"),
        sig_id: func_sig,
        constraints: Vec::new(),
    });
    let pkg_anon_missing_ty = arena.alloc(Ty::Package {
        sig_name: String::from("$anon"),
        sig_id: empty_sig,
        constraints: Vec::new(),
    });

    verify_synthetic_package_unify_rejections(
        &mut arena,
        (pkg_s, pkg_t, pkg_anon_func, pkg_anon_missing_ty, empty_sig),
        int_ty,
        str_ty,
    )
}

/// Checks rejection cases across `$anon` and constrained package types in `unify_package_types`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `candidates` - Tuple `(pkg_s, pkg_t, pkg_anon_func, pkg_anon_missing_ty, empty_sig)`.
/// * `int_ty` - `int` [`TypeId`].
/// * `str_ty` - `string` [`TypeId`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] if any expected error branch fails to trigger.
pub(super) fn verify_synthetic_package_unify_rejections(
    arena: &mut TypeArena,
    candidates: (TypeId, TypeId, TypeId, TypeId, olang_sema::types::SigId),
    int_ty: TypeId,
    str_ty: TypeId,
) -> OlangResult<()> {
    let (pkg_s, pkg_t, pkg_anon_func, pkg_anon_missing_ty, _empty_sig) = candidates;
    let site = dummy_site();
    let st_abs = arena.fresh_stamp();
    arena.register_type_decl(TypeDeclInfo {
        stamp: st_abs,
        display_name: String::from("M.a"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: None,
        kind: SemTypeKind::Abstract,
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let mut body_abs = ModuleSigBody::default();
    body_abs.types.insert(String::from("a"), st_abs);
    let sig_abs = arena.alloc_sig(SemSig::Structure(Box::new(body_abs)));
    let pkg_anon_abs = arena.alloc(Ty::Package {
        sig_name: String::from("$anon"),
        sig_id: sig_abs,
        constraints: Vec::new(),
    });
    let st_man_int = arena.fresh_stamp();
    arena.register_type_decl(TypeDeclInfo {
        stamp: st_man_int,
        display_name: String::from("M.a"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: Some(int_ty),
        kind: SemTypeKind::Alias(int_ty),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let mut body_missing_val = ModuleSigBody::default();
    body_missing_val.types.insert(String::from("a"), st_man_int);
    let sig_missing_val = arena.alloc_sig(SemSig::Structure(Box::new(body_missing_val.clone())));
    let pkg_anon_missing_val = arena.alloc(Ty::Package {
        sig_name: String::from("$anon"),
        sig_id: sig_missing_val,
        constraints: Vec::new(),
    });

    body_missing_val.values.insert(
        String::from("v"),
        olang_sema::types::SigValueEntry {
            scheme: TypeScheme::mono(str_ty),
            symbol_id: None,
        },
    );
    let sig_bad_val = arena.alloc_sig(SemSig::Structure(Box::new(body_missing_val)));
    let pkg_anon_bad_val = arena.alloc(Ty::Package {
        sig_name: String::from("$anon"),
        sig_id: sig_bad_val,
        constraints: Vec::new(),
    });

    for bad_cand in [
        pkg_t,
        pkg_anon_func,
        pkg_anon_missing_ty,
        pkg_anon_abs,
        pkg_anon_missing_val,
        pkg_anon_bad_val,
    ] {
        check(
            unify(arena, bad_cand, pkg_s, UnifyMode::Standard, &site).is_err(),
            "invalid package unification rejected",
        )?;
    }
    check(
        unify(arena, pkg_s, pkg_anon_bad_val, UnifyMode::Standard, &site).is_err()
            && unify(
                arena,
                pkg_anon_abs,
                pkg_anon_missing_val,
                UnifyMode::Standard,
                &site,
            )
            .is_err(),
        "rhs $anon and dual $anon mismatch rejected",
    )?;
    Ok(())
}

/// Registers a simple [`TypeDeclInfo`] on `arena` and appends it to `body` for signature-formatting tests.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `body` - Target [`ModuleSigBody`].
/// * `name` - Type declaration identifier.
/// * `manifest` - Optional manifest [`TypeId`].
/// * `kind` - [`SemTypeKind`].
///
/// # Returns
/// Freshly registered [`StampId`].
pub(super) fn register_sig_type_item(
    arena: &mut TypeArena,
    body: &mut ModuleSigBody,
    name: &str,
    manifest: Option<TypeId>,
    kind: SemTypeKind,
) -> StampId {
    let st = arena.fresh_stamp();
    arena.register_type_decl(TypeDeclInfo {
        stamp: st,
        display_name: name.to_owned(),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest,
        kind,
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    body.types.insert(name.to_owned(), st);
    body.ordered_items
        .push(SigOrderedItem::Type(name.to_owned(), st));
    st
}

/// Covers remaining branches in `lib.rs`, `types.rs`, `unify.rs`, and `format_gadt.rs`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on unexpected semantic failures.
#[test]
pub(super) fn lib_types_unify_and_format_gadt_remaining_branches() -> OlangResult<()> {
    let mut arena = TypeArena::new();
    let mut env = LexicalEnv::new();
    let empty_sig = arena.alloc_sig(SemSig::Structure(Box::default()));
    let fn_sig = arena.alloc_sig(SemSig::Functor {
        param: SemFunctorParam::Unit,
        result: empty_sig,
    });
    env.insert_module("Stdlib", arena.fresh_stamp(), fn_sig, None);
    auto_open_pervasive_stdlib("Other", &arena, &mut env);

    let float_ty = arena.alloc(Ty::Prim(PrimTy::Float));
    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));
    let (tv_a, _) = arena.fresh_var(TypeLevel::new(1));
    let st_param = arena.fresh_stamp();
    arena.register_type_decl(TypeDeclInfo {
        stamp: st_param,
        display_name: String::from("param_float"),
        param_vars: vec![tv_a],
        variances: vec![Variance::Invariant],
        injectivities: vec![InjectivityFlag::NonInjective],
        manifest: Some(float_ty),
        kind: SemTypeKind::Alias(float_ty),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let st_zero = arena.fresh_stamp();
    arena.register_type_decl(TypeDeclInfo {
        stamp: st_zero,
        display_name: String::from("zero_float"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: Some(float_ty),
        kind: SemTypeKind::Alias(float_ty),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let ty_param = arena.alloc(Ty::Constr {
        stamp: st_param,
        display_name: String::from("param_float"),
        args: Vec::new(),
    });
    let ty_extra_args = arena.alloc(Ty::Constr {
        stamp: st_zero,
        display_name: String::from("zero_float"),
        args: vec![int_ty],
    });
    check(
        !arena.is_concrete_float(ty_param)? && !arena.is_concrete_float(ty_extra_args)?,
        "parameterized or over-applied manifest-float aliases are not concrete float",
    )?;

    let (_, sk_poly) =
        arena.fresh_skolem_at_level("p", 1, TypeLevel::new(1), SkolemOrigin::PolyCheck);
    let (_, sk_exist) =
        arena.fresh_skolem_at_level("e", 1, TypeLevel::new(1), SkolemOrigin::Existential);
    unify(
        &mut arena,
        sk_poly,
        sk_exist,
        UnifyMode::GadtEquation,
        &dummy_site(),
    )?;

    run_impl(
        r#"
        module CamlinternalFormatBasics = struct
          type ('a, 'b, 'c, 'd, 'e, 'f) format6
        end
        type ('a, 'b, 'c, 'd) format4 =
          ('a, 'b, 'c, 'c, 'c, 'd) CamlinternalFormatBasics.format6
        type ('a, 'b, 'c) format = ('a, 'b, 'c, 'c) format4
        external sprintf : ('a, unit, string) format -> 'a = "caml_sprintf"
        let meta_s : string = sprintf "%(%d%)" "%d" 7
        "#,
    )
}

/// Builds a composite tuple [`TypeId`] containing `ModArrow`, conjunctive/shared/OOB `PolyVariant`,
/// closed/open/shared/OOB `Object`, and constrained `Package` members referencing `target_ty`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `int_ty` - Built-in `int` [`TypeId`].
/// * `target_ty` - Forward-referenced [`TypeId`].
///
/// # Returns
/// Composite [`TypeId`] exercising every arm of `collect_ty_referenced_stamps`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if identifier construction fails.
pub(super) fn build_cmi_stamp_collector_tuple(
    arena: &mut TypeArena,
    int_ty: TypeId,
    target_ty: TypeId,
) -> OlangResult<TypeId> {
    let empty_sig = arena.alloc_sig(SemSig::Structure(Box::default()));
    let param_stamp = arena.fresh_stamp();
    let mod_arrow_ty = arena.alloc(Ty::ModArrow {
        param_name: Some(UpperIdent::new("M")?),
        param_stamp,
        sig_id: empty_sig,
        codomain: target_ty,
    });
    let mut pv_tags = BTreeMap::new();
    pv_tags.insert(
        String::from("Conj"),
        PolyTagSpec::Conjunctive {
            empty_present: PresenceFlag::Absent,
            payloads: vec![int_ty, target_ty],
        },
    );
    let (pr_id, pv1) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Closed,
        tags: pv_tags,
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::new(0),
    });
    let pv2 = arena.alloc(Ty::PolyVariant(pr_id));
    let pv_oob = arena.alloc(Ty::PolyVariant(PolyRowId::new(999_999)));

    let mut obj_methods = BTreeMap::new();
    obj_methods.insert(
        String::from("m"),
        ObjMethodEntry {
            ty: int_ty,
            visibility: PrivateFlag::Public,
        },
    );
    let (or_closed, obj1) = arena.alloc_obj_row(ObjRowState {
        open_flag: ClosedFlag::Closed,
        methods: obj_methods.clone(),
        row_tail: None,
        link: None,
        level: TypeLevel::new(0),
    });
    let (_, obj3) = arena.alloc_obj_row(ObjRowState {
        open_flag: ClosedFlag::Open,
        methods: obj_methods,
        row_tail: Some(target_ty),
        link: None,
        level: TypeLevel::new(0),
    });
    let obj2 = arena.alloc(Ty::Object(or_closed));
    let obj_oob = arena.alloc(Ty::Object(ObjRowId::new(999_999)));
    let pkg_ty = arena.alloc(Ty::Package {
        sig_name: String::from("S"),
        sig_id: empty_sig,
        constraints: vec![(String::from("t"), target_ty)],
    });
    Ok(arena.alloc(Ty::Tuple(vec![
        (None, mod_arrow_ty),
        (None, pv1),
        (None, pv2),
        (None, pv_oob),
        (None, obj1),
        (None, obj2),
        (None, obj3),
        (None, obj_oob),
        (None, pkg_ty),
    ])))
}
